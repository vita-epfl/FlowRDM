"""Samplers of the flow-matching expert (paper, App. F): the stochastic sampler that forms the groups, with its chain
cached for training, and the deterministic sampler of the evaluation.

The flow time ``t`` is the data fraction, from 0 (noise) to 1 (the action).
"""

import math

import torch


@torch.no_grad()
def sample_group(velocity, noise, *, steps=10, noise_level=0.7, generator=None):
    """Stochastic sampler; returns the sampling chain of every plan.

    A step from ``t`` to ``t + dt`` at noise level ``sigma = 1 - t``:

        std  = noise_level sqrt(sigma / (1 - min(sigma, sigma_max))),      sigma_max = 1 - dt
        mean = x (1 - std^2 dt / (2 sigma)) + v (1 + std^2 (1 - sigma) / (2 sigma)) dt
        x'   = mean + std sqrt(dt) xi

    This is the transition whose likelihood ``losses.flow_grpo_loss`` evaluates.

    Args:
        velocity: ``velocity(x, t)`` of the expert for one conditioning, ``x`` ``(K, 64, 2)`` and ``t`` ``(K,)``.
        noise: ``(K, 64, 2)`` initial noise.

    Returns:
        ``chain`` ``(K, steps + 1, 64, 2)`` with the noise first and the action last, and ``times`` ``(steps + 1,)``.
    """
    times = torch.linspace(0.0, 1.0, steps + 1)
    sigma_max = 1.0 - float(times[1])
    x, chain = noise, [noise]
    for i in range(steps):
        t, dt = float(times[i]), float(times[i + 1] - times[i])
        sigma = 1.0 - t
        v = velocity(x, torch.full((len(x),), t, device=x.device)).float()
        std = math.sqrt(sigma / (1.0 - min(sigma, sigma_max))) * noise_level
        mean = x * (1.0 - std**2 / (2.0 * sigma) * dt) + v * (1.0 + std**2 * (1.0 - sigma) / (2.0 * sigma)) * dt
        x = mean + std * math.sqrt(dt) * torch.randn(x.shape, generator=generator, device=x.device)
        chain.append(x)
    return torch.stack(chain, 1), times


@torch.no_grad()
def sample_plan(velocity, noise, *, steps=10):
    """Deterministic Euler sampler from the given initial noise (the evaluation scales the noise by its temperature)."""
    times = torch.linspace(0.0, 1.0, steps + 1)
    x = noise
    for i in range(steps):
        x = x + float(times[i + 1] - times[i]) * velocity(x, torch.full((len(x),), float(times[i]), device=x.device)).float()
    return x
