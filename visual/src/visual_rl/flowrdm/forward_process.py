"""The forward-process variant of the gradient path: regression on re-noised final samples.

The matching direction ``g`` is trained through re-noised copies of the final sample, the training distribution of
DiffusionNFT, in place of the cached sampler states. Per sample and per sampler step ``n`` (one item per step, so the
update windows are unchanged), with a fresh noise ``eps`` and the noise level ``t_n`` of the sampler grid:

    s = (1 - t_n) x + t_n eps          the re-noised state
    target = v_old(s) - eta g          v_old the pre-update policy at s, computed here without gradient

The loss is DiffusionART's (time weight, trust-region mask with the grid step as reference, anchors).
"""

from dataclasses import dataclass

import torch

from ..algorithms import art_loss
from ..training.objectives import ARTObjective, _indices


def _private_generator(device, seed, round_index, rank):
    generator = torch.Generator(device=device)
    generator.manual_seed((int(seed) * 1_000_003 + int(round_index) * 7_919 + int(rank) * 104_729 + 12) % (2**63 - 1))
    return generator


@dataclass
class ForwardProcessObjective(ARTObjective):
    """ARTObjective whose (sample, slot) items are re-noised final samples; slot = a sampler step of the grid."""

    states: torch.Tensor | None = None    # (N, S, C, H, W) re-noised states
    sigmas: torch.Tensor | None = None    # (N, S) noise level per item
    dsigma: torch.Tensor | None = None    # (N, S) the sampler's step at that noise level (negative)
    old: torch.Tensor | None = None       # (N, S, C, H, W) v_old at the states
    push: torch.Tensor | None = None      # (N, S, C, H, W) eta g; zero for anchors
    prepared: object = None               # directions.Prepared of the rollout (metrics)

    def __call__(self, items):
        rows, slots, _ = _indices(items, self.cache)
        state = self.states[rows, slots].to(self.device)
        sigma = self.sigmas[rows, slots].to(self.device)
        velocity = self.predict(state, sigma, rows.to(self.device))
        old = self.old[rows, slots].to(self.device)
        dt = self.dsigma[rows, slots].to(self.device)
        shape = (-1,) + (1,) * (state.ndim - 1)
        # the push already carries the step size: the loss sees magnitude 1 (directed samples) or 0 (anchors)
        magnitude = (self.row_magnitudes[rows].to(self.device) > 0).float()
        terms = art_loss(
            velocity,
            old,
            sigma,
            self.push[rows, slots].to(self.device),
            magnitude,
            state=state,
            ode_velocity_coefficient=dt,
            current_ode_mean=state + dt.reshape(shape) * velocity,
            old_ode_mean=state + dt.reshape(shape) * old,
            restore_anchor_mask=self.row_anchors[rows].to(self.device),
            **{**self.options, "direction_normalization": "none"},
        )
        return terms["per_item_loss"]


@torch.no_grad()
def build(objective, *, microbatch, device, seed, round_index=0, rank=0):
    """The ForwardProcessObjective for a prepared ARTObjective (directions, magnitudes and anchors of the rollout).

    ``microbatch`` bounds the old-policy forwards; ``seed`` / ``round_index`` / ``rank`` seed the private generator of
    the slot order and the noise, so the sampling and window random streams are untouched."""
    if type(microbatch) is not int or microbatch < 1:
        raise ValueError("microbatch must be a positive integer")
    cache, predict = objective.cache, objective.predict
    samples = cache.endpoints.detach().float().cpu()
    n, count = len(samples), len(cache.selected)
    if cache.step_indices is not None:
        raise ValueError("the forward process needs one slot order for all samples")
    directions = objective.row_directions.detach().float().cpu()
    magnitudes = objective.row_magnitudes.detach().float().cpu().reshape(-1)
    if directions.shape != samples.shape or magnitudes.shape != (n,):
        raise ValueError("one direction and one magnitude per sample")
    directed = (magnitudes > 0) & (directions.flatten(1).square().sum(1) > 0)
    extra = (1,) * (samples.ndim - 1)
    displacement = directions * (magnitudes * directed.float()).reshape(-1, *extra)
    grid = cache.sigmas.detach().float().cpu()
    steps = torch.tensor(cache.selected, dtype=torch.long)
    if int(steps.max()) + 1 >= len(grid):
        raise ValueError("every trained sampler step needs a next noise level on the grid")
    generator = _private_generator(device, seed, round_index, rank)
    order = torch.stack([torch.randperm(count, generator=generator, device=device).cpu() for _ in range(n)])
    step_of = steps[order]
    sigma = grid[step_of]                       # (N, S): every noise level of the grid once per sample
    dsigma = grid[step_of + 1] - grid[step_of]  # (N, S), negative
    if not bool(((sigma > 0) & (sigma <= 1)).all()) or not bool((dsigma < 0).all()):
        raise ValueError("re-noising needs noise levels in (0, 1] and a decreasing sampler grid")
    level = sigma.reshape(n, count, *extra)
    states = torch.empty((n, count, *samples.shape[1:]), dtype=torch.float32)
    for i in range(n):  # one noise draw per (sample, slot) from the private generator
        noise = torch.randn((count, *samples.shape[1:]), generator=generator, device=device, dtype=torch.float32).cpu()
        states[i] = (1 - level[i]) * samples[i] + level[i] * noise
    flat_states = states.reshape(n * count, *samples.shape[1:])
    flat_rows = torch.arange(n).repeat_interleave(count)
    flat_sigma = sigma.reshape(-1)
    old = torch.empty_like(flat_states)
    for start in range(0, n * count, microbatch):
        stop = start + microbatch
        old[start:stop] = predict(flat_states[start:stop].to(device), flat_sigma[start:stop].to(device),
                                  flat_rows[start:stop].to(device)).detach().float().cpu()
    old = old.reshape(states.shape)
    push = displacement[:, None].expand_as(old).clone() * directed.float().reshape(n, 1, *extra)
    if not torch.isfinite(push).all() or not torch.isfinite(old).all():
        raise ValueError("non-finite old-policy prediction in the forward-process preparation")
    return ForwardProcessObjective(
        cache, predict, objective.row_directions, objective.row_magnitudes, objective.row_anchors, objective.device,
        options=objective.options, reconstruct_from_mean=False, reconstruct_old_from_mean=False,
        states=states, sigmas=sigma, dsigma=dsigma, old=old, push=push, prepared=getattr(objective, "prepared", None),
    )
