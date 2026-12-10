"""The network update: regression toward shifted velocity targets (paper, Sec. 3.5, Eq. 7)."""

import torch


def regression_loss(velocity, old_velocity, directions, times, *, step_size=1.0, time_weight=True, trust_region=None):
    """Per-item loss ``t * mean((v_theta - (v_old - eta * g))^2)`` at cached points of the sampling trajectories.

    Sampling integrates the velocity from ``t = 1`` (noise) down to ``t = 0`` (data), so a velocity lowered by
    ``eta * g`` at every point moves the sample by about ``eta * g``.

    Args:
        velocity: ``(B, ...)`` prediction of the network being trained at the cached points.
        old_velocity: ``(B, ...)`` velocity of the model that sampled the round, at the same points (no gradient).
        directions: ``(B, ...)`` matching direction of the sample that each point belongs to (no gradient).
        times: ``(B,)`` noise level ``t_n`` of each point.
        step_size: ``eta``.
        time_weight: weight each point by its noise level.
        trust_region: if set, drop the points whose prediction has moved from ``old_velocity`` by this mean squared
            amount or more and would move further away from it. The image experiments use the mask of DiffusionART,
            a KL bound against a reference sampler (``visual/src/visual_rl/algorithms/art.py``).

    Returns:
        ``(B,)`` losses; average them over the items of an update.
    """
    v = velocity.float()
    old = old_velocity.detach().to(v)
    target = old - float(step_size) * directions.detach().to(v)
    residual = target - v
    loss = residual.square().flatten(1).mean(1)
    if time_weight:
        loss = times.to(v).reshape(-1) * loss
    if trust_region is not None:
        movement = (v - old).detach()
        moved = movement.square().flatten(1).mean(1) >= float(trust_region)
        outward = (movement * residual.detach()).flatten(1).mean(1) > 0
        loss = torch.where(moved & outward, torch.zeros_like(loss), loss)
    return loss
