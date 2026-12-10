"""Matching directions of one rollout on one rank of a video run.

A rank holds whole prompt groups, or, when the number of ranks is twice the number of prompts, one half of one group:
ranks ``2g`` and ``2g + 1`` hold samples ``[0, K / 2)`` and ``[K / 2, K)`` of prompt ``g`` (the layout of the paper's
runs). Everything that is defined per group uses all ``K`` samples: the two ranks of a pair exchange what the other
needs between the phases below, so the result equals the one of a rank that holds the whole group.

    video_features    hidden states of the samples for the video-stream entries (model forwards, the same count on
                      every rank)
    features          -> payload for the partner: the final latents and the video-stream features
    receive_features  features of every entry for the whole group
    [bandwidths]      Gaussian kernel: the median within-group feature distance times the multiplier, re-estimated
                      every rollout; the median over the ranks, the flattened latent keeps the estimate of its group
    witness           centered weights, DiffusionART's statistics, the feature-space direction of every sample and entry
    video_pull_backs  vector-Jacobian products through the transformer (the same count on every rank)
    entry_sums        -> payload: sums of squares of this rank's video-stream directions
    families          latent family (transposes of the poolings) and video family, each entry at unit root mean square
                      over the group; the cross-prompt term; -> payload: sums of the video family
    combine           (both families) each family at unit root mean square over the group, weighted mean
                      -> payload: sums of the direction
    finish            the group at unit root mean square, the cross-prompt term added, anchors

``flowrdm`` supplies the centered weights, the witness gradient of the latent entries, the bandwidth and the
normalization. The video-stream entries have up to 10^8 features per sample, so their kernel sums run in single
precision on the GPU (``video_witness``, ``video_median_bandwidth``); ``tests/test_flowrdm_video.py`` checks both
against the package.
"""

import json
import math
import os
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from flowrdm import centered_weights, median_bandwidth, normalize_group_rms, regularized_weights, witness_gradient

from ...algorithms import art_scalar_covariance
from ..directions import no_tf32
from ..metrics import Metrics
from .representation import (BlockTap, block_module, block_prefix, feature_noise, latent_features, latent_pull_back,
                             match_spectrum, remove_frame_mean, smooth, token_features, token_grid, token_pull_back)

_STATE = {"cross_prompt": {}}  # per state directory: the reference distance of the cross-prompt term


def reset_state():
    _STATE["cross_prompt"].clear()


@dataclass
class Prepared:
    directions: torch.Tensor   # (n, C, T, h, w) float64, unit root mean square over each group; 0 without a direction
    anchors: torch.Tensor      # (n,) bool: trained samples whose target is the cached velocity itself
    magnitudes: torch.Tensor   # (n,) DiffusionART's step magnitude of the sample's group
    trained: torch.Tensor | None   # (n,) bool: the samples that are trained (None = all)
    metrics: Metrics
    restore: bool = False      # algorithm.options.restore_zero_signal

    @property
    def has_guidance(self):
        rms = self.directions.flatten(1).square().mean(1).sqrt()
        return bool(((self.magnitudes > 0) & (rms > 0)).any())

    @property
    def has_training_signal(self):
        return self.has_guidance or (self.restore and bool(self.anchors.any()))


def metric_names(settings):
    names = {"flowrdm/groups_active/count", "flowrdm/samples_directed/count", "flowrdm/seconds_features",
             "flowrdm/seconds_pull_back", "flowrdm/pull_backs/count"}
    names |= {f"flowrdm/groups_directed/{key}" for key in settings.keys}
    names |= {f"flowrdm/discrepancy/{key}" for key in settings.keys}
    if settings.cross_prompt is not None:
        names |= {"flowrdm/cross_prompt_distance", "flowrdm/cross_prompt_weight"}
    return names


def train_sample_mask(per_group, group_count, samples_per_group, *, round_index, group_id):
    """Boolean mask over the samples (sample = group * K + j) with ``per_group`` trained samples in every group,
    ``per_group / 2`` drawn uniformly in each half of the group, so both ranks of a pair train the same number. The
    draw is seeded by the rollout and the first group, and both ranks of a pair draw the same mask."""
    k = samples_per_group
    if type(per_group) is not int or not 2 <= per_group <= k or per_group % 2 or k % 2:
        raise ValueError(f"train_samples_per_group must be an even number in [2, {k}] for an even number of samples")
    generator = torch.Generator().manual_seed(9_000_011 * int(round_index) + 7_919 * int(group_id) + 13)
    mask = torch.zeros(group_count * k, dtype=torch.bool)
    size, take = k // 2, per_group // 2
    for group in range(group_count):
        for half in range(2):
            mask[group * k + half * size + torch.randperm(size, generator=generator)[:take]] = True
    return mask


@torch.no_grad()
def video_median_bandwidth(features, groups, group_count, *, multiplier=1.0, device="cpu"):
    """``flowrdm.median_bandwidth`` for features (n, D) of any float dtype on the CPU, with the within-group distances
    in single precision on ``device``."""
    g = groups.reshape(-1).long()
    values = []
    for group in range(group_count):
        rows = (g == group).nonzero(as_tuple=True)[0]
        if len(rows) < 2:
            continue
        x = features[rows].to(device, torch.float32)
        d = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
        i, j = torch.triu_indices(len(rows), len(rows), 1)
        values.append(d[i, j].cpu())
        del x
    if not values:
        raise ValueError("no group has two samples")
    h = float(torch.cat(values).median()) * float(multiplier)
    if not h > 0:
        raise ValueError("degenerate bandwidth")
    return h


@torch.no_grad()
def video_witness(features, alpha, groups, group_count, *, bandwidth, device="cpu", regularization=0.0):
    """``flowrdm.witness_gradient`` with the Gaussian kernel for features (n, D) on the CPU: the kernel sums run in
    single precision on ``device``, the regularized weights are solved in double precision. Returns the directions
    (n, D) float32 on the CPU and ``alpha^T K alpha`` per group in float64."""
    if bandwidth is None or not float(bandwidth) > 0:
        raise ValueError("the Gaussian kernel needs a positive bandwidth")
    g = groups.reshape(-1).long()
    a = alpha.detach().float().reshape(-1)
    d = torch.zeros(features.shape, dtype=torch.float32)
    mmd2 = torch.zeros(group_count, dtype=torch.float64)
    h2 = float(bandwidth) ** 2
    for group in range(group_count):
        rows = (g == group).nonzero(as_tuple=True)[0]
        if len(rows) == 0:
            continue
        w = a[rows].to(device)
        if not bool((w != 0).any()):
            continue
        x = features[rows].to(device, torch.float32)
        k = torch.exp(-torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist").square() / (2 * h2))
        weights = regularized_weights(k.double(), w.double(), regularization).to(k.dtype) if regularization > 0 else w
        kw = k * weights[None, :]
        d[rows] = ((kw @ x - kw.sum(1, keepdim=True) * x) / h2).cpu()
        mmd2[group] = float(w.double() @ k.double() @ w.double())
        del x
    return d, mmd2


def _where_groups(d, keep):
    """``d`` with the samples outside ``keep`` zeroed."""
    if bool(keep.all()):
        return d
    return torch.where(keep[:, None], d, 0.0)


@contextmanager
def frozen_parameters(model):
    """Parameters frozen inside: under FSDP every unit then reshards right after its vector-Jacobian product."""
    params = [] if model is None else [p for p in model.parameters() if p.requires_grad]
    for param in params:
        param.requires_grad_(False)
    try:
        yield params
    finally:
        for param in params:
            param.requires_grad_(True)


@contextmanager
def pull_back_numerics(precision, device_type="cuda"):
    """Numerics of the vector-Jacobian products: ``bf16`` = the rollout's closure (bf16 autocast inside it) with TF32
    matmuls off; ``tf32`` = autocast off, single-precision weights and activations, TF32 matmuls on."""
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = precision == "tf32"
    try:
        if precision == "bf16":
            yield
        else:
            with torch.autocast(device_type, enabled=False):
                yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def conditional_branch(predict):
    """The policy closure without classifier-free guidance: a backend that batches the two guidance branches attaches
    ``conditional``, so a block tap sees one hidden state per sample."""
    return getattr(predict, "conditional", predict)


def full_precision(predict):
    """The closure's single-precision variant (``video_stream.precision: tf32``)."""
    variant = getattr(predict, "full_precision", None)
    if variant is None:
        raise ValueError("video_stream.precision tf32 needs a policy closure with a full_precision variant")
    return variant


def _world_max(values):
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
    return values


class GroupDirections:
    """The phases of the module docstring for one rank. Every phase but ``video_features`` and ``video_pull_backs`` is
    local; the distributed runner runs the exchanges between them (``objective.py``)."""

    def __init__(self, c, settings, cache, rewards, adapter, device, *, round_index, rank, world=1, split=False,
                 global_rewards=None, predict=None, model=None, state_dir=None):
        self.c, self.s, self.entries = c, settings, settings.entries
        self.cache, self.adapter, self.device = cache, adapter, device
        self.predict, self.model, self.state_dir = predict, model, state_dir
        self.video = settings.video_entries
        if self.video and predict is None:
            raise ValueError("video-stream entries need the policy closure")
        self.pull_backs, self.local_features = 0, {}
        self.round, self.rank, self.world, self.split = int(round_index), int(rank), int(world), bool(split)
        self.restore = bool(c.algorithm.options.get("restore_zero_signal", False))
        self.k = c.sampling.samples_per_prompt
        self.n = n = len(cache.endpoints)
        local_rewards = rewards.detach().float().cpu().reshape(-1)
        if self.split:
            if 2 * n != self.k or self.world % 2:
                raise ValueError("a split group holds K / 2 samples per rank on an even number of ranks")
            self.half, self.group_id = self.rank % 2, self.rank // 2
            table = global_rewards.detach().float().cpu().reshape(self.world, n)
            if not torch.allclose(table[self.rank], local_rewards, rtol=0, atol=1e-6):
                raise ValueError("the gathered rewards disagree with this rank's rewards")
            # both ranks of a pair use the same gathered values
            self.rewards = torch.cat([table[2 * self.group_id], table[2 * self.group_id + 1]])
            self.p, self.offset = 1, self.half * n
        else:
            if n % self.k:
                raise ValueError("a rank holds whole prompt groups")
            self.half, self.group_id = 0, self.rank
            self.rewards, self.p, self.offset = local_rewards, n // self.k, 0
        self.g = torch.arange(self.p).repeat_interleave(self.k)   # group of every sample of this rank's groups
        self.local = torch.arange(self.offset, self.offset + n)   # this rank's samples among them
        self.metrics = Metrics(metric_names(settings))
        self.group_metrics = not self.split or self.half == 0     # per-group metrics once per group
        self.weight = {entry.key: float(entry.weight) for entry in self.entries}
        self.seconds = {"features": 0.0, "pull_back": 0.0}
        self.bandwidth = None
        self.cross = None if settings.cross_prompt is None else settings.cross_prompt.entry
        self.cross_table, self.cross_groups, self.cross_base, self.repulsion, self.cross_weight = None, None, 0, None, 0.0

    def _join(self, local, partner):
        return torch.cat([local, partner] if self.half == 0 else [partner, local])

    # ---- video-stream features (the model forwards contain collectives: outside session.local) -----------------------
    def _token_grid(self):
        config = getattr(getattr(self.adapter, "transformer", None), "config", None)
        patch = getattr(config, "patch_size", None) if config is not None else None
        if patch is None:
            patch = getattr(config, "latent_patch_size", 1) if config is not None else 1
        patch_t = getattr(config, "patch_size_t", 1) if config is not None else 1
        return token_grid(tuple(self.cache.endpoints.shape[1:]), patch, patch_t)

    def _tap(self, module):
        return BlockTap(module, select=getattr(self.adapter, "video_tokens", None))

    def _levels(self):
        pairs = sorted({(entry.block, entry.noise_level) for entry in self.video})
        return pairs, sorted({level for _, level in pairs})

    def _transformer(self):
        return self.model if self.model is not None else self.adapter.transformer

    def video_features(self):
        """Hidden states of this rank's samples for every (block, noise level): ``(1 - t) x + t eps`` through the model
        without gradient, pooled per entry. All-token features are kept in bf16 on the CPU, pooled ones in fp32."""
        if not self.video:
            return
        started = time.perf_counter()
        grid = self._token_grid()
        end = self.cache.endpoints.detach()
        pairs, levels = self._levels()
        predict = conditional_branch(self.predict)
        chunk = self.s.video_stream.feature_chunk
        with torch.no_grad():
            for block, level in pairs:
                eps = feature_noise(levels.index(level), end.shape[1:])
                entries = [entry for entry in self.video if entry.block == block and entry.noise_level == level]
                tap = self._tap(block_module(self._transformer(), block))
                try:
                    with block_prefix(self._transformer(), block):
                        parts = {entry.key: [] for entry in entries}
                        for a in range(0, len(end), chunk):
                            rows = torch.arange(a, min(a + chunk, len(end)))
                            x = ((1.0 - level) * end[rows].float() + level * eps[None]).to(self.device)
                            sigma = torch.full((len(rows),), float(level), device=self.device, dtype=torch.float32)
                            tap.hidden = None
                            predict(x, sigma, rows.to(self.device))
                            hidden = tap.hidden
                            if hidden is None:
                                raise RuntimeError(f"block {block}: the forward hook captured no hidden states")
                            hidden = hidden.detach().reshape(len(rows), -1, hidden.shape[-1])
                            for entry in entries:
                                feature = token_features(entry, hidden.float(), grid)
                                parts[entry.key].append(feature.to("cpu", torch.float32 if entry.pooled else torch.bfloat16))
                            del hidden
                        for key, chunks in parts.items():
                            self.local_features[key] = torch.cat(chunks)
                finally:
                    tap.close()
        self.seconds["features"] += time.perf_counter() - started

    # ---- features of the whole group ---------------------------------------------------------------------------------
    def features(self):
        if not self.split:
            return {}
        payload = {f"feature/{key}": value for key, value in self.local_features.items()}
        payload["endpoints"] = self.cache.endpoints.detach().float().reshape(self.n, -1)
        return payload

    def receive_features(self, partner=None):
        local = self.cache.endpoints.detach().float().cpu()
        if self.split:
            self.endpoints = self._join(local, partner["endpoints"].reshape(local.shape))
            self.feats = {key: self._join(value, partner[f"feature/{key}"].reshape(value.shape))
                          for key, value in self.local_features.items()}
        else:
            self.endpoints, self.feats = local, dict(self.local_features)
        for entry in self.s.latent_entries:
            self.feats[entry.key] = latent_features(entry, self.endpoints)

    def bandwidth_estimates(self):
        """This rank's bandwidth per entry: the multiplier times the median within-group distance of its groups."""
        out = {}
        for entry in self.entries:
            if entry.stream == "video":
                out[entry.key] = video_median_bandwidth(self.feats[entry.key], self.g, self.p,
                                                        multiplier=self.s.bandwidth_multiplier, device=self.device)
            else:
                out[entry.key] = median_bandwidth(self.feats[entry.key], self.g, self.p, multiplier=self.s.bandwidth_multiplier)
        return out

    def set_bandwidths(self, own, per_rank):
        """The bandwidths of this rollout: per entry the median over the ranks of their estimates (``per_rank[key]``);
        the flattened latent keeps this rank's estimate."""
        chosen = {}
        for entry in self.entries:
            if entry.stream == "latent" and not entry.pooled:
                chosen[entry.key] = float(own[entry.key])
                continue
            values = [float(value) for value in per_rank[entry.key]]
            if not values or not all(math.isfinite(value) and value > 0 for value in values):
                raise ValueError(f"degenerate bandwidths for {entry.key}")
            chosen[entry.key] = float(statistics.median(values))
        self.bandwidth = chosen
        return chosen

    # ---- weights, DiffusionART statistics, feature-space directions ------------------------------------------------
    def witness(self):
        with no_tf32():
            return self._witness()

    def _witness(self):
        s = self.s
        gaussian = s.kernel == "gaussian"
        if gaussian and self.bandwidth is None:
            raise ValueError("the bandwidths of the rollout must be set before the witness")
        stats = art_scalar_covariance(self.endpoints, self.rewards, self.g, self.p,
                                      **{"zero_signal_mode": "exact", **self.c.algorithm.options["covariance"]})
        self.art_directions = stats["group_directions"][self.g].float()[self.local]
        self.magnitudes = stats["group_guidance_magnitudes"][self.g].float()[self.local]
        self.train_full = (train_sample_mask(s.train_samples_per_group, self.p, self.k, round_index=self.round,
                                             group_id=self.group_id) if s.train_samples_per_group else None)
        self.train_local = None if self.train_full is None else self.train_full[self.local]
        if self.split and self.train_local is not None and int(self.train_local.sum()) != s.train_samples_per_group // 2:
            raise RuntimeError("a rank of a pair must hold half of the trained samples of its group")
        self.alpha, self.active = centered_weights(self.rewards, self.g, self.p, scale="mad")
        self.feature_directions, self.directed = {}, {}
        n_active = int(self.active.sum())
        for entry in self.entries:
            key = entry.key
            if entry.stream == "video":
                d, mmd2 = video_witness(self.feats[key], self.alpha, self.g, self.p, bandwidth=self.bandwidth[key],
                                        device=self.device, regularization=s.witness_regularization)
            else:
                d, mmd2 = witness_gradient(self.feats[key], self.alpha, self.g, self.p, kernel=s.kernel,
                                           bandwidth=self.bandwidth[key] if gaussian else None,
                                           regularization=s.witness_regularization)
            directed = (mmd2 > 0) & self.active
            self.feature_directions[key], self.directed[key] = _where_groups(d, directed[self.g]), directed
            if n_active and self.group_metrics:
                self.metrics.add(f"flowrdm/groups_directed/{key}", float(directed.sum()) / n_active)
                self.metrics.add(f"flowrdm/discrepancy/{key}", float(mmd2[self.active].mean()))
        self.members, self.rows_of, self.pulled = {}, {}, {}
        for group in range(self.p):
            members = (self.g == group).nonzero(as_tuple=True)[0]
            if self.train_full is not None:
                members = members[self.train_full[members]]   # the trained samples of the group (on both ranks)
            self.members[group] = members
            mine = members[(members >= self.offset) & (members < self.offset + self.n)]
            self.rows_of[group] = mine - self.offset          # this rank's trained samples of the group (local index)
            self.pulled[group] = {}
        return None if self.video else self.entry_sums()

    def _live(self, group):
        return bool(self.active[group]) and any(bool(self.directed[entry.key][group]) for entry in self.entries)

    # ---- pull-back of the video-stream entries (model forwards and backwards: outside session.local) ---------------
    def video_pull_backs(self):
        """One vector-Jacobian product per trained sample and block through the model at the re-noised sample. The
        feature-space direction of every directed entry at that block becomes a cotangent on the hidden states (all
        tokens: reshaped; pooled: the transpose of the pooling), one copy of the sample per entry and noise level in one
        batch; the gradient with respect to the re-noised sample times ``1 - t`` is the direction on the latent. The
        velocity output joins the call with a zero cotangent so that the hooks of an FSDP root fire. Every rank runs
        the largest number of products of any rank and the largest batch at each index, padding with zero cotangents,
        so that the collectives inside the model stay aligned."""
        import torch.distributed as dist

        if not self.video:
            return
        started = time.perf_counter()
        stream = self.s.video_stream
        grid = self._token_grid()
        end = self.cache.endpoints.detach()
        shape = tuple(end.shape[1:])
        pairs, levels = self._levels()
        blocks = sorted({block for block, _ in pairs})
        jobs = []   # (group, sample, block, [(noise level, entries), ...]): one product each
        for group in range(self.p):
            rows = self.rows_of[group]
            if not self._live(group) or not len(rows):
                continue
            for r in rows.tolist():
                for block in blocks:
                    parts = []
                    for level in [lv for bl, lv in pairs if bl == block]:
                        entries = [entry for entry in self.video if entry.block == block and entry.noise_level == level
                                   and bool(self.directed[entry.key][group]) and self.weight[entry.key] > 0]
                        if entries:
                            parts.append((level, entries))
                    if parts:
                        jobs.append((group, r, block, parts))
        distributed = dist.is_available() and dist.is_initialized()
        total = int(_world_max(torch.tensor([len(jobs)], dtype=torch.int64, device=self.device)))
        sizes = torch.zeros(max(total, 1), dtype=torch.int64, device=self.device)   # copies per product
        for b, job in enumerate(jobs):
            sizes[b] = sum(len(entries) for _, entries in job[3])
        sizes = [max(1, int(n)) for n in _world_max(sizes).tolist()]
        branch = conditional_branch(self.predict)
        step_predict = branch if stream.precision == "bf16" else full_precision(branch)
        model = self.model if self.model is not None else getattr(self.adapter, "transformer", None)
        tapped = self._transformer()
        results = {}
        with frozen_parameters(model), pull_back_numerics(stream.precision, torch.device(self.device).type):
            for b in range(total):
                real = b < len(jobs)
                if real:
                    group, r, block, parts = jobs[b]
                else:   # padding: the same forward and backward with a zero cotangent
                    group, r, block, parts = 0, 0, pairs[0][0], [(pairs[0][1], [])]
                xs, sigmas, copies = [], [], []   # copies: (noise level, entry or None) per batch element
                for level, entries in parts:
                    eps = feature_noise(levels.index(level), shape)
                    m = max(1, len(entries))
                    x0 = ((1.0 - level) * end[r].float() + level * eps).to(self.device)
                    xs.append(x0[None].expand(m, *shape))
                    sigmas.extend([float(level)] * m)
                    copies.extend([(level, entry) for entry in entries] or [(level, None)])
                pad = sizes[b] - len(sigmas)
                if pad > 0:
                    xs.append(xs[-1][:1].expand(pad, *shape))
                    copies.extend([(copies[-1][0], None)] * pad)
                    sigmas.extend([sigmas[-1]] * pad)
                x = torch.cat(xs).clone().requires_grad_(True)
                sigma = torch.tensor(sigmas, device=self.device, dtype=torch.float32)
                row_index = torch.full((len(sigmas),), int(r), dtype=torch.long, device=self.device)
                tap = self._tap(block_module(tapped, block))
                try:
                    with block_prefix(tapped, block), torch.enable_grad():
                        state = x.clone()   # a non-leaf copy: FSDP registers multi-grad hooks on the inputs of its units
                        tap.hidden = None
                        v = step_predict(state, sigma, row_index)
                        hidden = tap.hidden
                        if hidden is None:
                            raise RuntimeError(f"block {block}: the forward hook captured no hidden states")
                        hidden = hidden.reshape(len(sigmas), -1, hidden.shape[-1])
                        width = hidden.shape[-1]
                        cotangent = torch.zeros_like(hidden)
                        for i, (level, entry) in enumerate(copies):
                            if entry is None:
                                continue
                            d = self.feature_directions[entry.key][self.offset + r].to(hidden.device, torch.float32)[None]
                            part = token_pull_back(entry, d, grid, width) if entry.pooled else d.reshape(1, -1, width)
                            cotangent[i] = part[0].to(hidden.dtype)
                        (grad,) = torch.autograd.grad([hidden, v], x, grad_outputs=[cotangent, torch.zeros_like(v)])
                finally:
                    tap.close()
                flag = torch.tensor([int(bool(torch.isfinite(grad).all()))], dtype=torch.int32, device=self.device)
                if distributed:
                    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                if not int(flag):
                    raise FloatingPointError("non-finite vector-Jacobian product on at least one rank")
                self.pull_backs += 1
                if real:
                    g = grad.detach().double().cpu()
                    for i, (level, entry) in enumerate(copies):
                        if entry is not None:
                            results.setdefault((group, entry.key), {})[int(r)] = g[i] * (1.0 - float(level))
                del grad, v, hidden, x, state
        for (group, key), by_row in results.items():
            self.pulled[group][key] = torch.stack([by_row[int(r)] for r in self.rows_of[group].tolist() if int(r) in by_row])
        self.seconds["pull_back"] += time.perf_counter() - started

    def entry_sums(self):
        """Pair exchange: per entry the sum of squares of this rank's video-stream directions (NaN: non-finite) and its
        number of trained samples."""
        if not self.split:
            return {}
        sums = []
        for entry in self.entries:
            part = self.pulled[0].get(entry.key)
            sums.append(0.0 if part is None else float(part.square().sum()) if bool(torch.isfinite(part).all()) else float("nan"))
        self.sums_local = torch.tensor(sums, dtype=torch.float64)
        return {"ss": self.sums_local, "rows": torch.tensor([float(len(self.rows_of[0]))], dtype=torch.float64)}

    # ---- cross-prompt term -------------------------------------------------------------------------------------------
    def _world_group(self, group):
        return self.group_id if self.split else self.rank * self.p + group

    def cross_features(self):
        """(n, D) pooled latents of this rank's samples for the cross-prompt table."""
        return latent_features(self.cross, self.cache.endpoints.detach().float().cpu())

    def receive_cross(self, table, groups, base=None):
        """The pooled latents of every sample of the rollout (rank-major) with the prompt of each; ``base`` is the
        table index of the first sample of this rank's groups."""
        table = table.detach().float().cpu().reshape(-1, table.shape[-1])
        groups = groups.detach().long().cpu().reshape(-1)
        rows = 2 * self.n if self.split else self.n
        if len(table) != len(groups) or len(table) < rows:
            raise ValueError("cross-prompt table: one prompt per sample, every sample of the rollout")
        self.cross_table, self.cross_groups = table, groups
        self.cross_base = (2 * self.group_id * self.n if self.split else self.rank * self.n) if base is None else int(base)

    def _cross_reference(self, distance):
        """The median distance between prompts at the first rollout of the run, kept in the state directory."""
        cache = _STATE["cross_prompt"]
        name = str(self.state_dir)
        if name in cache:
            return cache[name]
        path = Path(self.state_dir) / "cross_prompt.json" if self.state_dir else None
        value = None
        if path is not None and path.exists():   # a resumed run: the value of its first rollout
            try:
                value = float(json.loads(path.read_text())["reference_distance"])
            except (OSError, ValueError, KeyError):   # another rank is writing; every rank computes the same statistic
                value = None
        if value is None:
            value = float(distance)
            if path is not None and self.rank == 0 and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps({"reference_distance": value, "round": self.round}))
                os.replace(temporary, path)
        cache[name] = value
        return value

    def _cross_directions(self):
        """For every trained sample the mean over the samples of the other prompts of ``kappa(f_i, f_j) (f_i - f_j)`` in
        the pooled latent (Gaussian kernel at the median distance between prompts), pulled back by the transpose of
        the pooling, at unit root mean square over the trained samples of the group. Its weight is the configured one
        times the relative decrease of the median distance between prompts since the first rollout."""
        cross = self.s.cross_prompt
        if cross is None:
            return
        if self.cross_table is None:
            raise RuntimeError("the cross-prompt table was not received")
        table, tg = self.cross_table, self.cross_groups
        dist = torch.cdist(table, table, compute_mode="donot_use_mm_for_euclid_dist")
        between = dist[tg[:, None] != tg[None, :]]
        h = float(between.median()) if between.numel() else 0.0
        if not h > 0:
            return
        reference = self._cross_reference(h)
        gain = min(1.0, max(0.0, (reference - h) / reference)) if reference > 0 else 0.0
        self.cross_weight = cross.weight * gain
        if self.group_metrics:
            self.metrics.add("flowrdm/cross_prompt_distance", h)
            self.metrics.add("flowrdm/cross_prompt_weight", self.cross_weight)
        if not self.cross_weight > 0:
            return
        shape = tuple(self.cache.endpoints.shape[1:])
        self.repulsion = torch.zeros((self.n, *shape), dtype=torch.float64)
        for group in range(self.p):
            rows, members = self.rows_of[group], self.members[group]
            if not len(rows) or not bool(self.active[group]):
                continue
            others = table[tg != self._world_group(group)]
            if not len(others):
                continue
            f = table[self.cross_base + members]
            diff = f[:, None, :] - others[None, :, :]
            kernel = torch.exp(-diff.square().sum(-1) / (2.0 * h * h))
            field = (kernel[..., None] * diff).sum(1) / len(others)
            part = latent_pull_back(self.cross, field.double(), shape)
            rms = part.square().mean().sqrt()
            if not bool(torch.isfinite(part).all()) or not float(rms) > 0:
                continue
            self.repulsion[rows] = part[self._positions(group, rows)] / rms

    def _cross_sums(self, d, trained):
        """(3,) sums over the trained samples with a direction of the per-sample means of d R, R^2 and d^2 (R the
        cross-prompt term): the energy of the mixed direction of a pair."""
        if self.repulsion is None:
            return torch.zeros(3, dtype=torch.float64)
        on = trained & (d.flatten(1).abs().amax(1) > 0)
        if not bool(on.any()):
            return torch.zeros(3, dtype=torch.float64)
        a, b = d[on].flatten(1).double(), self.repulsion[on].flatten(1)
        return torch.stack([(a * b).mean(1).sum(), b.square().mean(1).sum(), a.square().mean(1).sum()])

    def _add_cross(self, final, trained, g):
        """Whole groups on this rank: add the weighted cross-prompt term and bring every group back to unit root mean
        square over its trained samples."""
        if not self.cross_weight > 0 or self.repulsion is None:
            return final
        on = trained & (final.flatten(1).abs().amax(1) > 0)
        if not bool(on.any()):
            return final
        mixed = final.clone()
        mixed[on] = final[on] + self.cross_weight * self.repulsion[on]
        subset = trained.nonzero(as_tuple=True)[0]
        mixed[subset] = normalize_group_rms(mixed[subset], g[subset], self.p, self.active)[0]
        return mixed

    def _add_cross_split(self, final, trained, partner, scale, count):
        """A pair: the same with the energy of the mixed direction from the exchanged sums of both ranks."""
        weight = self.cross_weight
        if not weight > 0 or self.repulsion is None or not float(scale) > 0 or not count:
            return final
        on = trained & (final.flatten(1).abs().amax(1) > 0)
        dot, sq, e = (float(v) for v in self._cross_sums(final * float(scale), trained) + partner["cross"].double())
        energy = e / (scale * scale) + 2.0 * weight * dot / scale + weight * weight * sq
        if not energy > 0 or not bool(on.any()):
            return final
        mixed = final.clone()
        mixed[on] = (final[on] + weight * self.repulsion[on]) / math.sqrt(energy / count)
        return mixed

    # ---- the two families ------------------------------------------------------------------------------------------
    def families(self, partner=None):
        with no_tf32():
            return self._families(partner)

    def _families(self, partner):
        d = torch.zeros(self.cache.endpoints.shape, dtype=torch.float64)
        self._cross_directions()
        self.rows_done = 0
        both = bool(self.video)
        if both:
            self.raw = None
            self.family = {"latent": torch.zeros_like(d), "video": torch.zeros_like(d)}
            self.family_ss = torch.zeros(self.p, dtype=torch.float64)      # video family: sum of squares on this rank
            self.family_rows = torch.zeros(self.p, dtype=torch.float64)    # video family: samples pulled back on this rank
            self.family_used = torch.zeros((self.p, 2), dtype=torch.float64)   # per group: summed weights of the entries used
        for group in range(self.p):
            rows = self.rows_of[group]
            if not len(rows) or not self._live(group):
                continue
            if both:
                self._both_families(group, rows, partner)
                continue
            part, _ = self._latent_family(group, self._positions(group, rows))
            if part is not None:
                d[rows] = part
                self.rows_done += len(rows)
        if both:
            return {"family_ss": self.family_ss, "family_rows": self.family_rows} if self.split else {}
        self.raw = d
        return self._direction_sums(d)

    def _positions(self, group, rows):
        """Positions of this rank's ``rows`` among the trained samples of the group."""
        position = {int(m): i for i, m in enumerate(self.members[group].tolist())}
        return torch.tensor([position[self.offset + int(r)] for r in rows.tolist()], dtype=torch.long)

    def _latent_family(self, group, pick=None):
        """The latent entries of a group: the transpose of each pooling applied to its feature-space directions, at
        unit root mean square over the trained samples of the group, weighted mean over the directed entries. Returns
        the direction of the samples at positions ``pick`` (None: every trained sample of the group), or None, and the
        summed weights of the entries used. Every rank holds the features of the whole group, so no exchange is needed."""
        members = self.members[group]
        combined, used = None, 0.0
        for entry in self.s.latent_entries:
            if not bool(self.directed[entry.key][group]) or self.weight[entry.key] <= 0:
                continue
            part = latent_pull_back(entry, self.feature_directions[entry.key][members].double(), self.cache.endpoints.shape[1:])
            rms = part.square().mean().sqrt()
            if not bool(torch.isfinite(part).all()) or not float(rms) > 0:
                continue
            term = self.weight[entry.key] * (part if pick is None else part[pick]) / rms
            combined = term if combined is None else combined + term
            used += self.weight[entry.key]
        return (None if combined is None else combined / used), used

    def _video_family(self, group, rows, partner):
        """The video-stream entries of a group on this rank's ``rows``: each entry at unit root mean square over the
        trained samples of the group (a pair: the sums of both ranks), weighted mean over the entries."""
        combined, used = None, 0.0
        for index, entry in enumerate(self.entries):
            part = self.pulled[group].get(entry.key)
            if part is None:
                continue
            if self.split:
                total = float(self.sums_local[index] + partner["ss"][index])
                count = len(rows) + int(partner["rows"][0])
            else:
                total = float(part.square().sum()) if bool(torch.isfinite(part).all()) else float("nan")
                count = len(rows)
            rms = math.sqrt(total / (count * part[0].numel())) if math.isfinite(total) else 0
            if not rms > 0:
                continue
            term = self.weight[entry.key] * part / rms
            combined = term if combined is None else combined + term
            used += self.weight[entry.key]
        return (None if combined is None else combined / used), used

    def _video_filters(self, part, rows):
        """The direction of the video family on the latent after the configured filters."""
        stream = self.s.video_stream
        out = smooth(part, stream.smooth)
        if out.ndim == 5 and stream.match_spectrum:
            art = self.art_directions[rows].double()
            if art.shape == out.shape:
                out = match_spectrum(out, smooth(art, stream.smooth))
        return remove_frame_mean(out) if stream.remove_frame_mean else out

    def _both_families(self, group, rows, partner):
        latent, used_latent = self._latent_family(group)
        if latent is not None:
            rms = latent.square().mean().sqrt()
            if bool(torch.isfinite(latent).all()) and float(rms) > 0:
                self.family["latent"][rows] = latent[self._positions(group, rows)] / rms
                self.family_used[group, 0] = used_latent
        video, used_video = self._video_family(group, rows, partner)
        if video is not None:
            self.family["video"][rows] = self._video_filters(video, rows)
            self.family_ss[group] = self.family["video"][rows].square().sum()
            self.family_rows[group] = float(len(rows))
            self.family_used[group, 1] = used_video

    def combine(self, partner=None):
        with no_tf32():
            return self._combine(partner)

    def _combine(self, partner):
        """The video family at unit root mean square over the trained samples of the group (a pair: both ranks' sums;
        the latent family was scaled in ``families``), then per sample the mean of the two families weighted by the
        summed weights of their entries used in the group. A sample without one family takes the other alone."""
        hat_l, raw_v = self.family["latent"], self.family["video"]
        hat_v = torch.zeros_like(raw_v)
        weights = torch.zeros((len(hat_l), 2), dtype=torch.float64)
        ss, count = self.family_ss, self.family_rows
        if self.split:
            ss, count = ss + partner["family_ss"].double(), count + partner["family_rows"].double()
        size = raw_v[0].numel()
        for group in range(self.p):
            rows, total, n = self.rows_of[group], float(ss[group]), float(count[group])
            weights[rows] = self.family_used[group]
            if not len(rows) or not n > 0 or not math.isfinite(total):
                continue
            rms = math.sqrt(total / (n * size))
            if rms > 0:
                hat_v[rows] = raw_v[rows] / rms
        on_l = hat_l.flatten(1).abs().amax(1) > 0
        on_v = hat_v.flatten(1).abs().amax(1) > 0
        both, only_l, only_v = on_l & on_v, on_l & ~on_v, on_v & ~on_l
        final = torch.zeros_like(hat_l)
        w_l, w_v = (weights[both, i].reshape(-1, *([1] * (hat_l.ndim - 1))) for i in (0, 1))
        final[both] = (w_l * hat_l[both] + w_v * hat_v[both]) / (w_l + w_v)
        final[only_l] = hat_l[only_l]
        final[only_v] = hat_v[only_v]
        self.rows_done = int((on_l | on_v).sum())
        self.raw = final
        return self._direction_sums(final)

    def _direction_sums(self, d):
        """Pair exchange: this rank's sums of the direction for the group's root mean square."""
        if not self.split:
            return {}
        trained = torch.zeros(self.n, dtype=torch.bool)
        trained[self.rows_of[0]] = True
        energy = torch.where(trained, d.flatten(1).square().mean(1), 0.0)
        return {"energy": energy.sum().reshape(1), "count": trained.sum().double().reshape(1),
                "cross": self._cross_sums(d, trained)}

    # ---- unit root mean square per group, anchors ----------------------------------------------------------------
    def finish(self, partner=None):
        with no_tf32():
            return self._finish(partner)

    def _finish(self, partner):
        d, g = self.raw, self.g[self.local]
        if not self.split:
            trained = torch.ones(self.n, dtype=torch.bool) if self.train_local is None else self.train_local
            subset = trained.nonzero(as_tuple=True)[0]
            final = torch.zeros_like(d)
            final[subset] = normalize_group_rms(d[subset], g[subset], self.p, self.active)[0]
            final = self._add_cross(final, trained, g)
            rms = final.flatten(1).square().mean(1).sqrt()
            anchors = self.active[g] & (rms == 0) & trained
        else:
            trained = torch.zeros(self.n, dtype=torch.bool)
            trained[self.rows_of[0]] = True
            count = float(trained.sum()) + float(partner["count"][0])
            energy = float(d.flatten(1).square().mean(1)[trained].sum()) + float(partner["energy"][0])
            scale = math.sqrt(energy / count) if count else 0.0
            ok = bool(self.active[0]) and scale > 1e-12
            final = torch.where((trained & ok)[:, None].reshape(-1, *([1] * (d.ndim - 1))), d / (scale if ok else 1.0), 0.0)
            if ok:
                final = self._add_cross_split(final, trained, partner, scale, count)
            rms = final.flatten(1).square().mean(1).sqrt()
            anchors = bool(self.active[0]) & (rms == 0) & trained
        if self.restore:
            # restore_zero_signal: the trained samples of a group without a direction or without a step magnitude are
            # regressed toward the cached velocity
            anchors = anchors | ((~self.active[g].bool() | ~(self.magnitudes > 0)) & trained)
        if self.group_metrics:
            self.metrics.add("flowrdm/groups_active/count", float(self.active.sum()))
        self.metrics.add("flowrdm/samples_directed/count", float(self.rows_done))
        self.metrics.add("flowrdm/seconds_features", self.seconds["features"])
        self.metrics.add("flowrdm/seconds_pull_back", self.seconds["pull_back"])
        self.metrics.add("flowrdm/pull_backs/count", float(self.pull_backs))
        return Prepared(final, anchors, self.magnitudes, self.train_local, self.metrics, restore=self.restore)


def prepare(c, settings, cache, rewards, adapter, device, *, round_index, rank=0, predict=None, model=None, state_dir=None):
    """Every phase on one process (one rank that holds whole groups)."""
    prep = GroupDirections(c, settings, cache, rewards, adapter, device, round_index=round_index, rank=rank,
                           predict=predict, model=model, state_dir=state_dir)
    prep.video_features()
    prep.features()
    prep.receive_features()
    if settings.cross_prompt is not None:
        prep.receive_cross(prep.cross_features(), prep.rank * prep.p + prep.g, base=0)
    if settings.kernel == "gaussian":
        own = prep.bandwidth_estimates()
        prep.set_bandwidths(own, {key: [value] for key, value in own.items()})
    prep.witness()
    prep.video_pull_backs()
    prep.entry_sums()
    prep.families()
    if prep.video:
        prep.combine()
    return prep.finish()
