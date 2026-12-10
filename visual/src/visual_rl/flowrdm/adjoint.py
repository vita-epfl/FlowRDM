"""The adjoint variant of the gradient path (paper, App. E): the matching direction carried to every sampler state.

With ``lambda`` set to ``g_i`` at the final sample, one input vector-Jacobian product per sampler step gives

    lambda_n = (d x_{n+1} / d x_n)^T lambda_{n+1} = a_n lambda_{n+1} + b_n (d v / d x_n)^T lambda_{n+1},

where step ``n`` reads ``x_{n+1} = a_n x_n + b_n v(x_n, t_n) + noise``. The velocity target of step ``n`` uses
``lambda_{n+1}``, rescaled to the root mean square of ``g_i``, in place of ``g_i``.
"""

from dataclasses import fields, replace

import torch


def _input_vjp(predict, x, sigma, rows, lam):
    with torch.enable_grad():
        v = predict(x, sigma, rows).float()
        (vjp,) = torch.autograd.grad(v, x, grad_outputs=lam)
    return v.detach(), vjp.float()


class fp32_policy:
    """Run a ConditionedImagePolicy without autocast and with fp32 conditioning tensors (restored on exit)."""

    def __init__(self, predict):
        self.predict = predict

    def __enter__(self):
        p = self.predict
        self.saved = (getattr(p, "autocast_dtype", None), getattr(p, "conditioning", None))
        cond = self.saved[1]
        fp32_cond = None
        if cond is not None:  # build the fp32 copy first: a failure here leaves the policy untouched
            values = {}
            for f in fields(cond):
                value = getattr(cond, f.name)
                values[f.name] = value.float() if torch.is_tensor(value) and value.is_floating_point() else value
            fp32_cond = replace(cond, **values)
        p.autocast_dtype = None
        if fp32_cond is not None:
            p.conditioning = fp32_cond
        return p

    def __exit__(self, *exc):
        p = self.predict
        p.autocast_dtype = self.saved[0]
        if self.saved[1] is not None:
            p.conditioning = self.saved[1]
        return False


class tf32_on:
    """TF32 matmuls inside (restored on exit): fp32-range vector-Jacobian products at tensor-core speed."""

    def __enter__(self):
        self.saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.saved
        return False


def step_coefficients(cache):
    """``(a_n, b_n)`` with ``x_{n+1} = a_n x_n + b_n v(x_n, t_n) + noise`` for every cached step.

    Deterministic (Euler) step: ``a = 1``, ``b = t_{n+1} - t_n``. Stochastic step of Flow-GRPO with noise level ``s`` and
    a fixed innovation: ``a = 1 + D^2 dt / (2 t)``, ``b = (1 + D^2 (1 - t) / (2 t)) dt`` with ``D^2 = s^2 t / (1 - t)``.
    The innovation does not depend on ``x_n``, so it does not enter the recursion."""
    steps = len(cache.sigmas) - 1
    stochastic = set(cache.stochastic or ())
    if stochastic and cache.transition_kind != "sde":
        raise ValueError("the adjoint supports deterministic steps and Flow-GRPO 'sde' steps")
    out = []
    for n in range(steps):
        t, nxt = float(cache.sigmas[n]), float(cache.sigmas[n + 1])
        dt = nxt - t
        if n not in stochastic:
            out.append((1.0, dt))
            continue
        guard = t if t < 1 else float(cache.sigmas[1])
        d2 = float(cache.noise_level) ** 2 * t / (1 - guard)
        out.append((1 + d2 * dt / (2 * t), (1 + d2 * (1 - t) / (2 * t)) * dt))
    return out


def adjoint_directions(predict, cache, directions, device, *, chunk, precision="autocast", samples=None, stats=None):
    """Per-(sample, step) directions ``(N, S, C, H, W)`` float32 CPU along the cached trajectories.

    ``predict`` must be the policy that sampled the rollout (call this before any update). ``out[:, n]`` is the
    direction for the velocity of step ``n``, rescaled to the root mean square of the sample's direction; samples
    without a direction get zero. Samples are processed in blocks of ``chunk``: with the sampling microbatch these are
    the rollout's own batches, so the recomputed velocities reproduce the cached ones. ``samples`` (indices) restricts
    the pass to these samples, packed into blocks. ``precision``: ``autocast`` (the training dtype, with an fp32 redo
    of a non-finite product), ``tf32`` (fp32 activations, TF32 matmuls) or ``fp32``.
    ``stats`` receives the largest deviation of the recomputed velocities from the cached ones and the fp32 redo count.
    """
    steps = len(cache.sigmas) - 1
    if cache.step_indices is not None or tuple(cache.selected) != tuple(range(steps)):
        raise ValueError("the adjoint needs every step of the trajectory cached")
    if tuple(directions.shape) != tuple(cache.endpoints.shape):
        raise ValueError("one direction per cached sample is required")
    coefficients = step_coefficients(cache)
    count = len(directions)
    out = torch.zeros((count, steps, *directions.shape[1:]), dtype=torch.float32)
    live = directions.flatten(1).abs().sum(1) > 0
    deviation = torch.zeros((), device=device)
    fallbacks = 0
    blocks = ([torch.arange(start, min(start + chunk, count)) for start in range(0, count, chunk)] if samples is None
              else [torch.as_tensor(samples, dtype=torch.long)[i:i + chunk] for i in range(0, len(samples), chunk)])
    for rows in blocks:
        if not bool(live[rows].any()):
            continue
        lam = torch.where(live[rows].reshape(-1, *([1] * (directions.ndim - 1))), directions[rows], 0.0).to(device=device, dtype=torch.float32)
        out[rows, steps - 1] = lam.cpu()
        for n in range(steps - 1, 0, -1):
            x = cache.states[rows, n].to(device=device, dtype=torch.float32).requires_grad_(True)
            sigma = cache.sigmas[n].to(device=device, dtype=torch.float32).expand(len(rows))
            if precision == "fp32":
                with fp32_policy(predict):
                    v, vjp = _input_vjp(predict, x, sigma, rows.to(device), lam)
            else:
                if precision == "tf32":
                    with fp32_policy(predict), tf32_on():
                        v, vjp = _input_vjp(predict, x, sigma, rows.to(device), lam)
                else:
                    v, vjp = _input_vjp(predict, x, sigma, rows.to(device), lam)
                if not bool(torch.isfinite(vjp).all()):  # low-precision overflow: redo this step in fp32
                    with fp32_policy(predict):
                        v, vjp = _input_vjp(predict, x.detach().requires_grad_(True), sigma, rows.to(device), lam)
                    fallbacks += 1
            if not bool(torch.isfinite(vjp).all()):
                raise FloatingPointError("non-finite adjoint vector-Jacobian product")
            old = cache.old_velocities[rows, n].to(device=device, dtype=torch.float32)
            deviation = torch.maximum(deviation, (v - old).abs().max())
            a, b = coefficients[n]
            lam = a * lam + b * vjp
            out[rows, n - 1] = lam.detach().cpu()
    reference = directions.flatten(1).square().mean(1).sqrt()
    current = out.flatten(2).square().mean(2).sqrt()
    out = out * torch.where(current > 0, reference[:, None] / current.clamp_min(1e-30), 0.0).reshape(*current.shape, *([1] * (directions.ndim - 1)))
    if stats is not None:
        stats["replay_error"] = float(deviation)
        stats["fp32_fallbacks"] = fallbacks
    return out
