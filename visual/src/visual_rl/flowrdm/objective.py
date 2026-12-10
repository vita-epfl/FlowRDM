"""The training objective and the update windows of a FlowRDM rollout.

FlowRDM trains with DiffusionART's regression (``algorithms/art.py``: time-weighted velocity loss, trust-region mask,
anchors). ``art_update`` replaces the group direction of that regression by the matching direction of every sample and
builds the update windows: whole prompt groups per window, optionally only some sampler steps and some samples of a group.
"""

from dataclasses import dataclass

import torch

from ..algorithms import art_loss
from ..training.objectives import ARTObjective, _indices, disjoint_windows
from . import forward_process, mean_token_kl
from .adjoint import adjoint_directions
from .directions import no_tf32, prepare, train_sample_mask
from .settings import parse


@dataclass
class FlowRDMObjective(ARTObjective):
    """ARTObjective with one direction per sample (or per sample and sampler step) and the optional mean-token KL term."""

    step_directions: torch.Tensor | None = None  # (N, S, C, H, W): replaces the per-sample direction at every item
    mean_token_kl: object = None                 # mean_token_kl.MeanTokenKL, added under the item's loss weight
    mean_token_kl_value: float = 0.0             # mean of the term over the last microbatch
    prepared: object = None                      # directions.Prepared of the rollout (metrics)

    def __call__(self, items):
        # ARTObjective.__call__ with the direction lookup and the KL term added
        rows, slots, steps = _indices(items, self.cache)
        state = self.cache.states[rows, slots].to(self.device)
        sigma = self.cache.sigmas[steps].to(self.device)
        velocity = self.predict(state, sigma, rows.to(self.device))
        old = self.cache.old_velocities[rows, slots].to(self.device)
        dt = (self.cache.sigmas[steps + 1] - self.cache.sigmas[steps]).to(self.device)
        shape = (-1,) + (1,) * (state.ndim - 1)
        current_mean = state + dt.reshape(shape) * (velocity.float() if self.reconstruct_from_mean else velocity)
        old_mean = state + dt.reshape(shape) * old
        if self.reconstruct_from_mean or self.reconstruct_old_from_mean:
            if (dt.abs() < 1e-8).any():
                raise ValueError("ART mean reconstruction requires non-degenerate ODE steps")
            old_mean = self.cache.old_means[rows, slots].to(self.device)
            if self.reconstruct_from_mean:
                velocity = (current_mean - state) / dt.reshape(shape)
            old = (old_mean - state) / dt.reshape(shape)
        directions = (self.row_directions[rows].to(self.device) if self.step_directions is None
                      else self.step_directions[rows, slots].to(self.device))
        terms = art_loss(
            velocity,
            old,
            sigma,
            directions,
            self.row_magnitudes[rows].to(self.device),
            state=state,
            ode_velocity_coefficient=dt,
            current_ode_mean=current_mean,
            old_ode_mean=old_mean,
            restore_anchor_mask=self.row_anchors[rows].to(self.device),
            **self.options,
        )
        if self.mean_token_kl is None:
            return terms["per_item_loss"]
        space = self.options.get("loss_space", "velocity_linear_sigma")
        weight = sigma.float() if space == "velocity_linear_sigma" else torch.ones_like(sigma, dtype=torch.float32)
        term = self.mean_token_kl(state, sigma, velocity)
        self.mean_token_kl_value = float(term.detach().mean())
        return terms["per_item_loss"] + weight * term


@dataclass
class PaddedObjective(FlowRDMObjective):
    """The objective of a rank that holds one prompt group and therefore trains in one of the rollout's update windows.

    Every rank must run the same number of microbatches in every window, so in the other windows the rank replays its
    own items with loss weight 0 and denominator 0: its gradient is exactly zero and, because the update divides by the
    global denominator, the update equals the one over the active ranks' items. The runner sets ``window_index`` before
    every window."""

    active_window: int = 0
    window_index: int = 0

    @property
    def padded(self):
        return self.window_index != self.active_window

    def denominator(self, items):
        return 0.0 if self.padded else float(len(items))

    def __call__(self, items):
        losses = super().__call__(items)
        return losses * 0.0 if self.padded else losses


def check_layout(c, *, local_prompts, world_size):
    """A rank's prompt groups must fill the update windows: whole groups per window, or one group per rank."""
    updates = c.algorithm.options.get("updates_per_rollout", 2)
    if local_prompts % updates and not (local_prompts == 1 and world_size % updates == 0):
        raise ValueError(f"FlowRDM puts whole prompt groups into its {updates} update windows: the prompts of one rank "
                         f"({local_prompts}) must divide by {updates}, or every rank holds one prompt and the number of ranks "
                         f"({world_size}) divides by {updates}")
    if local_prompts % updates and parse(c.algorithm.options).gradient_path == "forward_process":
        raise ValueError("gradient_path forward_process needs the prompts of one rank to divide by updates_per_rollout")


def art_update(c, cache, predict, stats, rewards, groups, p, k, selected, generator, device, *, round_index=0, rank=0):
    """``(objective, windows)`` of a rollout: the FlowRDM branch of the image runner's ART update.

    ``stats`` is DiffusionART's covariance statistics of the rollout (its step magnitudes are kept) and ``rewards`` the
    scores that define them."""
    settings = parse(c.algorithm.options)
    flux = c.model.name == "flux"
    trained = None
    if settings.train_samples_per_group:
        trained = train_sample_mask(settings.train_samples_per_group, p, k, round_index=round_index, rank=rank)
    prepared = prepare(settings, cache.endpoints, rewards, groups, p, predict.adapter, predict, device,
                       state_dir=f"{c.runtime.output_dir}/flowrdm", rank=rank, trained=trained)
    if settings.gradient_path == "adjoint":
        import time

        started, info = time.perf_counter(), {}
        with no_tf32():
            prepared.step_directions = adjoint_directions(
                predict, cache, prepared.directions.float().cpu(), device, chunk=settings.adjoint_chunk or int(c.sampling.microbatch),
                precision=settings.adjoint_precision, samples=None if trained is None else trained.nonzero(as_tuple=True)[0], stats=info)
        prepared.metrics.add("flowrdm/seconds_adjoint", time.perf_counter() - started)
        prepared.metrics.add("flowrdm/adjoint_replay_error", info["replay_error"])
        prepared.metrics.add("flowrdm/adjoint_fp32_fallbacks/count", float(info["fp32_fallbacks"]))
    updates = c.algorithm.options.get("updates_per_rollout", 2)
    pad = bool(p % updates)
    objective = (PaddedObjective if pad else FlowRDMObjective)(
        cache,
        predict,
        prepared.directions,
        stats["group_guidance_magnitudes"][groups],
        prepared.anchors | torch.full((p * k,), c.algorithm.options["restore_zero_signal"], dtype=torch.bool),
        device,
        # the directions are already at unit root mean square over each group: the loss must not rescale samples
        options={**c.algorithm.options["loss"], "direction_normalization": "none"},
        # FLUX reconstructs the reference velocity from the cached step mean, which holds for deterministic steps only
        reconstruct_from_mean=flux and not settings.sampler_noise,
        step_directions=prepared.step_directions,
        mean_token_kl=mean_token_kl.load(c) if settings.mean_token_kl else None,
        prepared=prepared,
        **({"active_window": rank % updates} if pad else {}),
    )
    if settings.gradient_path == "forward_process":
        objective = forward_process.build(objective, microbatch=c.training.microbatch, device=device, seed=c.seed,
                                          round_index=round_index, rank=rank)
    # whole prompt groups per window: a seeded permutation of the groups, each expanded to its samples
    order = [group * k + j for group in torch.randperm(p, generator=generator, device=device).cpu().tolist() for j in range(k)]
    if trained is not None:
        order = [row for row in order if bool(trained[row])]
    if pad:  # the rank's one group in every window; PaddedObjective weights all but its own window by 0
        whole = tuple((order[row], slot) for row, slot in disjoint_windows(len(order), len(selected), updates=1)[0])
        windows = (whole,) * updates
    else:
        windows = tuple(tuple((order[row], slot) for row, slot in window)
                        for window in disjoint_windows(len(order), len(selected), updates=updates))
    if settings.train_steps:
        keep = {slot for slot, step in enumerate(selected) if step in set(settings.train_steps)}
        windows = tuple(tuple(item for item in window if item[1] in keep) for window in windows)
    return objective, windows
