"""Losses of the driving experiment: FlowRDM and the methods it is compared with (paper, Sec. 5.3 and App. F).

Conventions of the policy. The flow time ``t`` is the data fraction: ``x_t = t x + (1 - t) eps``, the velocity target
of flow matching is ``x - eps``, and the sampler integrates the velocity forward from ``t = 0`` (noise) to ``t = 1``
(the action), so raising the velocity by ``g`` moves the sample by about ``g``. The noise level is ``sigma = 1 - t``.
``flowrdm.regression_loss`` is written for a sampler that integrates backward; it is called on the negated velocities.

Every function returns one loss per row ``(B,)``; a training step averages it over the rows of the update. Velocities
are ``(B, 64, 2)``: 64 steps of acceleration and curvature in normalized units.
"""

import torch

import flowrdm


def _per_row(x):
    return x.flatten(1).mean(1)


def reference_sampler_kl(velocity, old_velocity, sigma, dsigma, *, reference_noise=0.8):
    """Trust-region statistic of DiffusionART: the KL divergence between one step of a reference stochastic sampler
    under the two velocities, ``coef^2 mean((v - v_old)^2) / (2 std^2)``.

    The reference sampler has noise level ``reference_noise``. Its step from noise level ``sigma`` over ``dsigma`` has
    standard deviation ``reference_noise`` at the first step and ``sqrt(reference_noise^2 sigma / (1 - sigma) dsigma)``
    afterwards, and the velocity enters its mean with the coefficient ``dsigma`` at the first step and
    ``dsigma (1 + reference_noise^2 / 2)`` afterwards.
    """
    moved = _per_row((velocity - old_velocity) ** 2)
    first = sigma >= 1.0 - 1e-5
    std = torch.where(first, torch.full_like(sigma, reference_noise),
                      (reference_noise**2 * sigma / (1.0 - sigma).clamp(min=1e-5) * dsigma).clamp(min=0.0).sqrt())
    coef = torch.where(first, dsigma, dsigma * (1.0 + 0.5 * reference_noise**2))
    return coef**2 * moved / (2.0 * (std**2).clamp(min=1e-10))


def flowrdm_loss(velocity, old_velocity, directions, t, dt, *, step_size=1.0, trust_region=1e-5, reference_noise=0.8):
    """Regression toward the velocity of the base policy shifted along the group direction (paper, Eq. 7).

    ``sigma mean((v_old + eta g - v)^2)`` at one cached state of the plan's sampling chain. A row whose velocity has
    left the trust region, ``reference_sampler_kl >= trust_region``, and would move further away from ``v_old``
    contributes zero, as in DiffusionART. Rows without a direction contribute zero.

    Args:
        velocity: prediction of the expert being trained at the cached states.
        old_velocity: velocity of the base policy at the same states.
        directions: ``(B, 64, 2)`` unit-RMS direction of the group of each row.
        t: ``(B,)`` data fraction of the cached states.
        dt: ``(B,)`` step of the sampling chain at these states.
    """
    v, old = velocity.float(), old_velocity.detach().float()
    g = directions.detach().float()
    sigma = (1.0 - t.float()).clamp(min=0.0, max=1.0)
    loss = flowrdm.regression_loss(-v, -old, g, sigma, step_size=step_size)
    with torch.no_grad():
        residual = old + step_size * g - v
        outward = _per_row((v - old) * residual) > 0
        energy = reference_sampler_kl(v, old, sigma, dt.float().clamp(min=1e-6), reference_noise=reference_noise)
        active = (_per_row(g**2) > 0) & (sigma > 0)
        keep = active & ~((energy >= trust_region) & outward)
    return torch.where(keep, loss, torch.zeros_like(loss))


def flow_matching_loss(velocity, target, noise):
    """Flow matching toward a target plan: ``mean((target - noise - v)^2)`` at ``x_t = t target + (1 - t) noise``.

    The ablations "Passing plans only" (the target is the passing plan itself) and "Recorded trajectory as target".
    """
    return _per_row((target - noise - velocity.float()) ** 2)


def nft_loss(velocity, old_velocity, target_velocity, rewards, *, beta=1.0):
    """DiffusionNFT with the binary reward as the optimality label, on fresh noise.

    ``target_velocity = x - eps`` is the flow-matching target of the row's own plan. A passing plan fits the implicit
    positive policy ``beta v + (1 - beta) v_old`` to it, a failing plan the implicit negative policy
    ``(1 + beta) v_old - beta v``.
    """
    v, old, u = velocity.float(), old_velocity.detach().float(), target_velocity.float()
    r = rewards.float()
    positive = _per_row((beta * v + (1.0 - beta) * old - u) ** 2)
    negative = _per_row(((1.0 + beta) * old - beta * v - u) ** 2)
    return r * positive + (1.0 - r) * negative


def flow_grpo_loss(velocity, old_velocity, state, next_state, t, dt, advantages, *, noise_level=0.7, clip_range=1e-4,
                   kl_weight=0.04, sigma_max=0.9):
    """Flow-GRPO: clipped policy gradient on one stored transition of the plan's stochastic sampling chain.

    The transition of the sampler from ``state`` at noise level ``sigma`` is Gaussian with standard deviation
    ``std sqrt(dt)``, ``std = noise_level sqrt(sigma / (1 - min(sigma, sigma_max)))``, and mean
    ``x (1 - std^2 dt / (2 sigma)) + v (1 + std^2 (1 - sigma) / (2 sigma)) dt``. The log-probability is averaged over
    the action dimensions, and the old log-probability comes from the base policy at the same state.
    """
    v, old = velocity.float(), old_velocity.detach().float()
    shape = (-1,) + (1,) * (v.dim() - 1)
    sigma = (1.0 - t.float()).clamp(min=1e-6, max=1.0).view(shape)
    step = dt.float().clamp(min=1e-6).view(shape)
    std = torch.sqrt(sigma / (1.0 - sigma.clamp(max=sigma_max))) * noise_level
    velocity_coef = (1.0 + std**2 * (1.0 - sigma) / (2.0 * sigma)) * step
    state_coef = 1.0 - std**2 / (2.0 * sigma) * step
    variance = std**2 * step
    old_mean = state.float() * state_coef + old * velocity_coef
    new_mean = state.float() * state_coef + v * velocity_coef
    log_ratio = _per_row(((next_state.float() - old_mean) ** 2 - (next_state.float() - new_mean) ** 2) / (2.0 * variance))
    ratio = torch.exp(log_ratio)
    advantage = advantages.float()
    policy = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(min=1.0 - clip_range, max=1.0 + clip_range))
    kl = _per_row((new_mean - old_mean) ** 2) / (2.0 * std.view(-1) ** 2)
    return policy + kl_weight * kl


def fpo_loss(velocity, old_velocity, target_velocity, advantages, *, clip=0.01, huber_delta=1.0):
    """FPO++ in the configuration of its authors for fine-tuning with sparse rewards: a per-sample ratio and the
    symmetric trust region of PPO.

    The ratio is the exponential of the difference between the flow-matching losses of the base policy and of the
    current policy on one noise level and noise sample, with the Huber loss averaged over the action dimensions and
    summed over the 64 steps.
    """
    def huber(error):
        size = error.abs()
        return torch.where(size <= huber_delta, error**2, 2.0 * huber_delta * size - huber_delta**2)

    u = target_velocity.float()
    new = huber(velocity.float() - u).mean(dim=-1).sum(dim=-1)
    old = huber(old_velocity.detach().float() - u).mean(dim=-1).sum(dim=-1)
    ratio = torch.exp(old - new)
    advantage = advantages.float()
    return torch.maximum(-advantage * ratio, -advantage * ratio.clamp(min=1.0 - clip, max=1.0 + clip))
