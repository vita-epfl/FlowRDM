"""The KL term on the mean token of the denoised estimate (FLUX.1-dev recipe; paper, App. F).

The mean token of a latent is, per channel, the mean over all 2 x 2 tokens of the four positions inside a token:
``D = 4 C`` numbers. The mean tokens of base-model samples have mean ``m`` and covariance ``S``. Every trained state adds
to its squared error, under the state's own loss weight,

    c / (D t^2) * (mu - m)^T S^-1 (mu - m)

where ``mu`` is the mean token of the denoised estimate ``x_t - t v_theta`` and ``c`` is the largest variance of the
part of the base mean tokens that differs between the four positions inside a token.
"""

import json
import time
from dataclasses import replace
from pathlib import Path

import torch

CALIBRATION_FILE = "mean_token.json"
CALIBRATION_SAMPLES = 1536
_cache = {}


def mean_tokens(latents):
    """``(n, 4 C)`` float64 mean tokens of latents ``(n, C, H, W)`` (H and W even)."""
    x = latents.float()
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).mean((2, 4)).reshape(n, c * 4).double()


def mean_token_statistics(tokens, positions=4):
    """``{"mean", "covariance", "chance", "samples"}`` of the mean tokens ``(n, D)`` of base-model samples.

    ``chance`` is the largest eigenvalue of the covariance restricted to the intra-token pattern, the part of a mean
    token that is left when each channel's mean over the four positions is taken out."""
    x = tokens.double()
    count, dim = x.shape if x.ndim == 2 else (0, 0)
    if x.ndim != 2 or count <= dim or positions < 2 or dim % positions:
        raise ValueError("the statistics need [n, D] mean tokens of more samples than D, D a multiple of the positions inside a token")
    covariance = torch.cov(x.T)
    channel = torch.kron(torch.eye(dim // positions, dtype=torch.float64), torch.full((positions, positions), 1.0 / positions, dtype=torch.float64))
    pattern = torch.eye(dim, dtype=torch.float64) - channel
    chance = float(torch.linalg.eigvalsh(pattern @ covariance @ pattern)[-1])
    return {"mean": x.mean(0).tolist(), "covariance": covariance.tolist(), "chance": chance, "samples": count}


class MeanTokenKL:
    """Per-item term ``c / (D t^2) * (mu - m)^T S^-1 (mu - m)``, evaluated in float64 along the principal axes of ``S``
    (the weights ``c / variance`` span several orders of magnitude)."""

    def __init__(self, mean, covariance, chance):
        mean = torch.as_tensor(mean, dtype=torch.float64).reshape(-1)
        covariance = torch.as_tensor(covariance, dtype=torch.float64)
        chance = float(chance)
        if covariance.shape != (len(mean), len(mean)) or len(mean) % 4 or not torch.isfinite(covariance).all() or not chance > 0:
            raise ValueError("the term needs a [4 C] base mean token, its finite [4 C, 4 C] covariance and a positive chance level")
        variance, axes = torch.linalg.eigh((covariance + covariance.T) / 2)
        if not variance[0] > 0:
            raise ValueError("the term needs a positive definite covariance (more base samples than 4 C)")
        self.mean, self.axes, self.weight = mean, axes, chance / variance

    @classmethod
    def from_statistics(cls, statistics):
        return cls(statistics["mean"], statistics["covariance"], statistics["chance"])

    def __call__(self, state, sigma, velocity):
        s = sigma.reshape(-1).float().to(velocity.device)
        s = s.expand(len(state)) if s.numel() == 1 else s
        if (s <= 0).any():
            raise ValueError("the mean-token term needs a positive noise level")
        estimate = state.float() - s.reshape(-1, 1, 1, 1) * velocity.float()
        token = mean_tokens(estimate)
        along = (token - self.mean.to(token.device)) @ self.axes.to(token.device)
        return ((along.square() * self.weight.to(token.device)).sum(1) / (token.shape[1] * s.double().square())).float()


def calibration_path(c):
    return Path(c.runtime.output_dir) / "flowrdm" / CALIBRATION_FILE


def load(c):
    """The term of this run from its calibration file."""
    path = calibration_path(c)
    if not path.exists():
        raise ValueError(f"mean_token_kl: {path} is missing (the calibration runs before the first update)")
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _cache:
        _cache.clear()
        _cache[key] = MeanTokenKL.from_statistics(json.loads(path.read_text()))
    return _cache[key]


def calibrate(c, parts, dataset, *, rank=0, world=1, timeout=1800):
    """Mean-token statistics of base-model samples, measured once before any update.

    The ranks together sample the first ``CALIBRATION_SAMPLES`` evaluation prompts (all of them if the set is smaller;
    rank ``r`` takes the rows ``r``, ``r + world``, ...) with the evaluation sampler and seeds and write the mean tokens of
    the final latents to ``<output_dir>/flowrdm/mean_token/rank-XXXXX.pt``. Rank 0 joins the parts into the calibration
    file; every rank returns when that file is there."""
    from ..backends import sd3
    from ..training.rollout import collect_rollout

    path = calibration_path(c)
    parts_dir = path.parent / "mean_token"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ce = replace(c, seed=c.seed if c.evaluation.seed is None else c.evaluation.seed,
                 sampling=replace(c.sampling, height=c.evaluation.height or c.sampling.height,
                                  width=c.evaluation.width or c.sampling.width))
    flux = ce.model.name == "flux"
    steps = ce.evaluation.sampling_steps or ce.sampling.steps
    schedule = sd3._schedule(ce, steps)
    device = next(parts.adapter.trainable_module.parameters()).device
    total = min(len(dataset.rows), CALIBRATION_SAMPLES)
    dim = 4 * ce.model.options["latent_channels"]
    if total <= dim:  # the same on every rank: no rank waits for a file that cannot be written
        raise ValueError(f"mean-token calibration needs more than {dim} evaluation prompts (the set has {len(dataset.rows)})")
    indices = list(range(rank, total, world))
    tokens = [torch.zeros(0, dim, dtype=torch.float64)]
    with torch.no_grad():
        for start in range(0, len(indices), ce.sampling.microbatch):
            batch = indices[start:start + ce.sampling.microbatch]
            predict = sd3._predict(ce, parts, [dataset.rows[i].text for i in batch], 1)
            noise = torch.cat([
                torch.randn(sd3._noise_shape(ce, 1), generator=torch.Generator(device=device).manual_seed(ce.seed + i), device=device,
                            dtype=torch.bfloat16 if flux and ce.training.precision == "bf16" else torch.float32)
                for i in batch])
            cache = collect_rollout(predict.rollout if flux else predict, noise, schedule, selected=(steps - 1,),
                                    microbatch=ce.sampling.microbatch, preserve_state_dtype=flux)
            tokens.append(mean_tokens(cache.endpoints).cpu())
    part = parts_dir / f"rank-{rank:05d}.pt"
    temporary = part.with_suffix(".pt.tmp")
    torch.save({"mean_tokens": torch.cat(tokens)}, temporary)
    temporary.replace(part)
    deadline = time.time() + timeout
    if rank == 0:
        files = [parts_dir / f"rank-{r:05d}.pt" for r in range(world)]
        while not all(f.exists() for f in files):
            if time.time() > deadline:
                missing = [f.name for f in files if not f.exists()]
                raise RuntimeError(f"mean-token calibration: {len(missing)} rank parts missing after {timeout} s ({missing[:4]})")
            time.sleep(2)
        loaded = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
        statistics = mean_token_statistics(torch.cat([x["mean_tokens"] for x in loaded]))
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(statistics))
        temporary.replace(path)
    while not path.exists():
        if time.time() > deadline:
            raise RuntimeError(f"rank {rank}: no calibration file {path} after {timeout} s")
        time.sleep(2)
