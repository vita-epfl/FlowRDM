"""Pieces of the policy update of the motion tracking experiment (paper, App. F), as functions on tensors.

The flow time of the released policies runs from 1 (noise) to 0 (action): a sampler step is ``x <- x + v dt`` with
``dt = -1 / S``. Lowering the velocity by ``d`` at every step therefore moves the sampled action by ``+d``, the
convention of ``flowrdm.regression_loss``.
"""

import torch


@torch.no_grad()
def sample_with_cached_step(velocity, noise, steps, step_index=None):
    """Euler sampler from ``t = 1`` to ``t = 0`` that keeps one step of every sampling trajectory.

    Args:
        velocity: ``velocity(x, t)`` for a batch of sampler states ``x`` ``(R, A)`` and one time ``t`` (0-dim tensor).
        noise: ``(R, A)`` initial noise.
        steps: number of sampler steps ``S``.
        step_index: ``(R,)`` the step to cache for each row, in ``[0, S)``; ``None`` caches nothing.

    Returns:
        the samples ``(R, A)`` and, with ``step_index``, the sampler state and the velocity at the cached step, each
        ``(R, A)`` (``None`` otherwise).
    """
    times = torch.linspace(1.0, 0.0, steps + 1, device=noise.device)
    x = noise.clone()
    cached_state = torch.zeros_like(x) if step_index is not None else None
    cached_velocity = torch.zeros_like(x) if step_index is not None else None
    for i in range(steps):
        v = velocity(x, times[i])
        if step_index is not None:
            rows = step_index == i
            cached_state[rows] = x[rows]
            cached_velocity[rows] = v[rows]
        x = x + v * (times[i + 1] - times[i])
    return x, cached_state, cached_velocity


@torch.no_grad()
def advantage_with_trace(returns, values, dones, gamma, trace, new_trace):
    """Generalized advantage estimates with trace ``new_trace`` from stored estimates with trace ``trace``.

    The stored estimate is ``A_t = returns_t - values_t`` with ``A_t = delta_t + gamma trace (1 - done_t) A_{t+1}``
    and ``A = delta`` at the last step. The TD errors ``delta_t`` are recovered from it and summed again with
    ``new_trace``. All arguments ``(T, E, 1)``; time-outs cut the trace like terminations, as in the stored estimate.
    """
    advantage = returns - values
    alive = 1.0 - dones.float()
    delta = advantage.clone()
    delta[:-1] = advantage[:-1] - gamma * trace * alive[:-1] * advantage[1:]
    out = torch.zeros_like(advantage)
    running = torch.zeros_like(advantage[0])
    for t in reversed(range(advantage.shape[0])):
        running = delta[t] + gamma * new_trace * alive[t] * running
        out[t] = running
    return out


def trajectory_correction(velocity, states, times, shift):
    """``(1 - t) J shift`` with ``J`` the Jacobian of ``velocity`` in the sampler state, by one Jacobian-vector product.

    A velocity lowered by ``shift`` at a cached state moves the action by ``shift`` only if the rest of the trajectory
    moves with it. A trajectory that ends at ``action + shift`` passes through ``x_t + (1 - t) shift``, and to first
    order the velocity there is ``v(x_t, t) + (1 - t) J shift``. The regression is made at the cached state ``x_t``, so
    this term is added to the requested change (paper, Sec. 3.5 and App. F).

    Args:
        velocity: ``velocity(x)`` at the fixed times of the rows.
        states: ``(R, A)`` cached sampler states ``x_t``.
        times: ``(R,)`` their flow times.
        shift: ``(R, A)`` requested change of the samples, in sampler units.

    Returns:
        ``(R, A)`` without gradient.
    """
    tangent = (1.0 - times).unsqueeze(-1) * shift
    _, correction = torch.func.jvp(velocity, (states,), (tangent,))
    return correction.detach()


def scaled_regression_loss(velocity, target, scale, weights):
    """Weighted mean over the rows of ``mean_j (v - target)_j^2 / scale_j``.

    ``scale`` ``(A,)`` is the mean squared requested velocity change per action dimension, so the loss is 1 before
    the first step of every iteration and ends at the share of the request that was not fitted. It equals the mean of
    ``flowrdm.regression_loss`` without the noise-level weight on velocities divided by ``sqrt(scale)``.

    Args:
        velocity: ``(R, A)`` prediction at the cached states.
        target: ``(R, A)`` velocity targets (no gradient).
        scale: ``(A,)``.
        weights: ``(R, 1)`` row weights; rows of held-out states have weight 0.
    """
    return (weights * (velocity - target).pow(2) / scale).sum() / (weights.sum().clamp_min(1.0) * velocity.shape[-1])


def adapt_step_size(step_size, measured, target, *, gain=0.5, max_factor=1.25, bounds=(0.03, 30.0)):
    """Step size of the next iteration from the change measured at the held-out states.

    ``measured`` is the root-mean-square change of the held-out samples, drawn again with the same noise after the
    update, in units of their spread. The step size is multiplied by ``(target / measured) ** gain``, limited to
    ``[1 / max_factor, max_factor]``, and kept inside ``bounds``.
    """
    factor = (target / max(measured, 1e-6)) ** gain
    factor = min(max_factor, max(1.0 / max_factor, factor))
    return float(min(bounds[1], max(bounds[0], step_size * factor)))
