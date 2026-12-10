"""The objective of a video rollout: DiffusionART's regression with the matching direction of every sample.

``objective_fsdp`` runs the phases of ``directions.GroupDirections`` on every rank with the exchanges between them
(pair partners, the bandwidths, the cross-prompt table), builds the update windows, shares their items and pads them.
``objective_single`` is the same on one process.
"""

from dataclasses import dataclass

import torch

from ...algorithms import art_loss
from ...training.objectives import ARTObjective, _indices
from ..metrics import reduce_metrics
from .directions import GroupDirections, prepare
from .settings import parse
from .windows import WindowObjective, pad_windows, share_windows, window_items


@dataclass
class VideoObjective(ARTObjective):
    """ARTObjective on cached velocities, with the optional velocity penalty and flow-matching term per item."""

    penalty: object = None   # penalty.VelocityPenalty (or its stand-in for shared items)
    data: object = None      # flow_matching.FlowMatchingTerm

    def __call__(self, items):
        rows, slots, steps = _indices(items, self.cache)
        state = self.cache.states[rows, slots].to(self.device)
        sigma = self.cache.sigmas[steps].to(self.device)
        velocity = self.predict(state, sigma, rows.to(self.device))
        old = self.cache.old_velocities[rows, slots].to(self.device)
        dt = (self.cache.sigmas[steps + 1] - self.cache.sigmas[steps]).to(self.device)
        shape = (-1,) + (1,) * (state.ndim - 1)
        terms = art_loss(
            velocity,
            old,
            sigma,
            self.row_directions[rows].to(self.device),
            self.row_magnitudes[rows].to(self.device),
            state=state,
            ode_velocity_coefficient=dt,
            current_ode_mean=state + dt.reshape(shape) * velocity,
            old_ode_mean=state + dt.reshape(shape) * old,
            restore_anchor_mask=self.row_anchors[rows].to(self.device),
            **self.options,
        )
        loss = terms["per_item_loss"]
        if self.penalty is not None:
            loss = loss + self.penalty.penalty(velocity, old, state, sigma, rows, slots, dt)
        if self.data is not None:
            loss = loss + self.data.penalty(rows, slots, sigma)
        return loss


def group_split(c, world):
    """Twice as many ranks as prompts and an even number of samples: every group lives on a pair of ranks."""
    return int(world) >= 2 and int(world) == 2 * c.sampling.prompts_per_rollout and c.sampling.samples_per_prompt % 2 == 0


def updates_per_rollout(c):
    return c.algorithm.options.get("updates_per_rollout", 2)


def build(c, settings, prepared, cache, predict, device, *, selected, world, rank, round_index, split=False,
          penalty=None, data=None):
    """The objective of this rank and its items of every update (local)."""
    # the directions are at unit root mean square over each group already: the loss must not rescale them
    options = {**c.algorithm.options["loss"], "direction_normalization": "none"}
    objective = VideoObjective(cache, predict, prepared.directions, prepared.magnitudes, prepared.anchors, device,
                               options=options, penalty=penalty, data=data)
    n = len(cache.endpoints)
    k = n if split else c.sampling.samples_per_prompt
    windows = window_items(selected, prepared.trained, train_steps=settings.train_steps, p=n // k, k=k, world=world,
                           rank=rank, round_index=round_index, updates=updates_per_rollout(c), split=split)
    return WindowObjective(objective, restore=prepared.restore, split_guidance=settings.split_guidance), windows


def pair_exchange(payload, device):
    """This rank's payload to its pair partner (rank ^ 1) and the partner's back, one flat buffer per dtype. NCCL:
    point to point (the all-token features are gigabytes per rank); other backends: an all_gather read at the partner."""
    import torch.distributed as dist

    world, rank = dist.get_world_size(), dist.get_rank()
    partner_rank = rank ^ 1
    p2p = "nccl" in str(dist.get_backend())
    out = {}
    for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        keys = sorted(key for key, value in payload.items() if value.dtype == dtype)
        if not keys:
            continue
        flat = torch.cat([payload[key].reshape(-1) for key in keys]).to(device).contiguous()
        if p2p:
            received = torch.empty_like(flat)
            ops = [dist.P2POp(dist.isend, flat, partner_rank), dist.P2POp(dist.irecv, received, partner_rank)]
            for request in dist.batch_isend_irecv(ops):
                request.wait()
            partner = received.cpu()
        else:
            gathered = [torch.empty_like(flat) for _ in range(world)]
            dist.all_gather(gathered, flat)
            partner = gathered[partner_rank].cpu()
        offset = 0
        for key in keys:
            size = payload[key].numel()
            out[key] = partner[offset:offset + size].reshape(payload[key].shape)
            offset += size
    return out


def cross_gather(session, prep, *, split):
    """A collective: the pooled latents of every sample of the rollout with the prompt of each, for the cross-prompt
    term."""
    import torch.distributed as dist

    own = session.local("cross-prompt features", prep.cross_features).to(session.device).contiguous()
    world = session.identity.world_size
    gathered = [torch.empty_like(own) for _ in range(world)]
    dist.all_gather(gathered, own)
    table = torch.cat([part.cpu() for part in gathered])
    ranks = torch.arange(world).repeat_interleave(own.shape[0])
    groups = ranks // 2 if split else ranks * prep.p + torch.arange(own.shape[0]).repeat(world) // prep.k
    session.local("cross-prompt table", lambda: prep.receive_cross(table, groups))


def agree_bandwidths(session, prep):
    """A collective: the bandwidths of this rollout, the median over the ranks of their estimates per entry."""
    import torch.distributed as dist

    own = session.local("bandwidth estimates", prep.bandwidth_estimates)
    keys = [entry.key for entry in prep.entries if entry.stream == "video" or entry.pooled]
    per_rank = {}
    if keys:
        vector = torch.tensor([own[key] for key in keys], dtype=torch.float64, device=session.device)
        received = [torch.empty_like(vector) for _ in range(session.identity.world_size)]
        dist.all_gather(received, vector)
        table = torch.stack(received).cpu()
        per_rank = {key: table[:, i].tolist() for i, key in enumerate(keys)}
    session.local("bandwidths", lambda: prep.set_bandwidths(own, per_rank))


def objective_single(c, parts, cache, predict, scores, plan, *, attempt, device, state_dir=None):
    """One process: ``(objective or None, windows, metrics)``."""
    settings = parse(c.algorithm.options)
    if settings.video_entries:
        parts.adapter.transformer.eval()
    prepared = prepare(c, settings, cache, scores.weighted, parts.adapter, device, round_index=attempt, predict=predict,
                       model=parts.adapter.transformer, state_dir=state_dir)
    if not prepared.has_training_signal:
        return None, (), reduce_metrics(prepared.metrics, device)
    objective, windows = build(c, settings, prepared, cache, predict, device, selected=plan[1], world=1, rank=0,
                               round_index=attempt)
    parts.adapter.transformer.train()
    padded, window_metrics = pad_windows(windows, device)
    return objective, tuple(zip(padded, window_metrics)), reduce_metrics(prepared.metrics, device)


def objective_fsdp(session, c, parts, cache, predict, scores, plan, *, attempt, model, global_scores, penalty=None,
                   data=None, backend=None, round_rows=None, state_dir=None):
    """Every rank: ``(status, objective, windows, metrics)`` with status ``train`` or ``inactive`` (no group of the
    rollout carries a direction or an anchor)."""
    import torch.distributed as dist

    rank, world = session.identity.rank, session.identity.world_size
    device = session.device
    settings = parse(c.algorithm.options)
    split = group_split(c, world)
    prep = session.local("FlowRDM setup", lambda: GroupDirections(
        c, settings, cache, scores.weighted, parts.adapter, device, round_index=attempt, rank=rank, world=world,
        split=split, global_rewards=global_scores.weighted, predict=predict, model=model, state_dir=state_dir))

    def exchange(payload):
        return pair_exchange(payload, device) if split else None

    def release():
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if prep.video:   # model forwards: outside session.local, the same count on every rank
        parts.adapter.transformer.eval()
        release()
        prep.video_features()
    partner = exchange(session.local("FlowRDM features", prep.features))
    session.local("FlowRDM group features", lambda: prep.receive_features(partner))
    if settings.cross_prompt is not None:
        cross_gather(session, prep, split=split)
    if settings.kernel == "gaussian":
        agree_bandwidths(session, prep)
    payload = session.local("FlowRDM witness", prep.witness)
    if prep.video:
        release()
        prep.video_pull_backs()
        payload = session.local("FlowRDM entry sums", prep.entry_sums)
    partner = exchange(payload)
    payload = session.local("FlowRDM families", lambda: prep.families(partner))
    partner = exchange(payload)
    if prep.video:
        payload = session.local("FlowRDM combination", lambda: prep.combine(partner))
        partner = exchange(payload)
    prepared = session.local("FlowRDM group scale", lambda: prep.finish(partner))
    flag = session.local("FlowRDM activity", lambda: torch.tensor(int(prepared.has_training_signal), dtype=torch.int32,
                                                                  device=device))
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    if not int(flag):
        return "inactive", None, (), reduce_metrics(prepared.metrics, device)
    objective, windows = session.local("FlowRDM windows", lambda: build(
        c, settings, prepared, cache, predict, device, selected=plan[1], world=world, rank=rank, round_index=attempt,
        split=split, penalty=penalty, data=data))
    parts.adapter.transformer.train()
    metrics = reduce_metrics(prepared.metrics, device)
    moved = None
    if settings.share_windows and world > 1:
        windows, moved = share_windows(session, c, parts, backend, objective, windows, round_rows=round_rows, split=split)
    padded, window_metrics = pad_windows(windows, device)
    if moved is not None:
        for entry, count in zip(window_metrics, moved):
            entry["flowrdm/window_shared"] = count
    return "train", objective, tuple(zip(padded, window_metrics)), metrics
