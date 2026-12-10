"""FlowRDM in the image runner: text-to-image post-training of SD3.5-Medium and FLUX.1-dev.

A run is a DiffusionART run with an ``algorithm.options.flowrdm`` block (``settings.py``). The block replaces the group
direction of DiffusionART's regression by the matching direction of every sample (``directions.py``, built on the
``flowrdm`` package at the repository root) and sets the training loop of the paper's runs: a stochastic sampler, whole
prompt groups per update window, and the optional parts of the recipes (``objective.py``).

The image runners (``backends/sd3.py``, ``backends/image_ddp.py``) call the functions below.
"""

import torch

from ..config import ConfigError
from .directions import Prepared, prepare, train_sample_mask
from .metrics import Metrics, reduce_metrics
from .objective import FlowRDMObjective, PaddedObjective, art_update, check_layout
from .selection import GroupSelectionStream
from .settings import Entry, Settings, parse

__all__ = [
    "Entry", "FlowRDMObjective", "GroupSelectionStream", "Metrics", "PaddedObjective", "Prepared", "Settings", "art_update",
    "check_layout", "enabled", "parse", "prepare", "reduce_metrics", "release_cuda_cache", "rollout_kwargs",
    "rollout_metrics", "train_sample_mask", "validate", "window_metrics",
]


def enabled(c):
    return c.algorithm.name == "diffusionart" and "flowrdm" in c.algorithm.options


def validate(c):
    """Checks of a config with a ``flowrdm`` block (called by the image runner's ``validate_config``)."""
    try:
        settings = parse(c.algorithm.options)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid flowrdm settings: {exc}") from exc
    a, s = c.algorithm.options, c.sampling.options
    flux = c.model.name == "flux"
    if getattr(c.training, "timestep_selection", "configured") != "configured":
        raise ConfigError("flowrdm trains the configured sampling.options.train_timesteps (training.timestep_selection: configured)")
    cached = list(s.get("train_timesteps", []))
    if settings.gradient_path == "adjoint" and cached != list(range(c.sampling.steps)):
        raise ConfigError("gradient_path adjoint needs train_timesteps = every sampling step")
    if settings.train_steps and any(step not in cached for step in settings.train_steps):
        raise ConfigError("flowrdm.train_steps must be sampler steps from sampling.options.train_timesteps")
    if settings.gradient_path == "forward_process" and (settings.train_steps or settings.mean_token_kl):
        raise ConfigError("gradient_path forward_process trains every noise level of the sampler grid on re-noised samples: "
                          "it does not combine with flowrdm.train_steps or flowrdm.mean_token_kl")
    if any(entry.stream == "image" for entry in settings.entries) and c.sampling.height != c.sampling.width:
        raise ConfigError("image-stream entries read a square token map: sampling.height must equal sampling.width")
    if settings.train_samples_per_group > c.sampling.samples_per_prompt:
        raise ConfigError("flowrdm.train_samples_per_group must not exceed samples_per_prompt")
    if settings.transformer_entries and c.model.options["finetune"].get("mode") != "lora":
        raise ConfigError("transformer entries read the frozen base weights and need LoRA fine-tuning")
    if flux and any(entry.stream == "text" and entry.tokens != "all" for entry in settings.entries):
        raise ConfigError("FLUX's text stream holds T5 tokens only: use tokens: all")
    if settings.group_selection and c.runtime.distributed != "ddp":
        raise ConfigError("flowrdm.group_selection is implemented by the distributed image runner (runtime.distributed: ddp)")
    if settings.mean_token_kl:
        if not flux or c.runtime.distributed != "ddp":
            raise ConfigError("flowrdm.mean_token_kl is implemented for FLUX with runtime.distributed: ddp")
        if a.get("loss", {}).get("loss_space", "velocity_linear_sigma") == "x0":
            raise ConfigError("flowrdm.mean_token_kl is derived for the velocity loss spaces")
        if not c.evaluation.enabled:
            raise ConfigError("flowrdm.mean_token_kl calibrates on the evaluation prompts: enable the evaluation (manifest and cadence)")
    return settings


def rollout_kwargs(c, sigmas, noise, generator):
    """Arguments of ``collect_rollout`` for the stochastic training sampler (Flow-GRPO steps with fixed innovations)."""
    settings = parse(c.algorithm.options) if enabled(c) else None
    if settings is None or not settings.sampler_noise:
        return {}
    count = len(sigmas) - 1
    return dict(stochastic=tuple(range(count)), transition_kind="sde", likelihood="gaussian", noise_level=float(settings.sampler_noise),
                innovations={i: torch.randn(noise.shape, generator=generator, device=noise.device, dtype=noise.dtype) for i in range(count)})


def rollout_metrics(objective, device):
    """Metrics of the rollout's directions, summed over the ranks (a collective in distributed runs)."""
    prepared = getattr(objective, "prepared", None)
    return {} if prepared is None else reduce_metrics(prepared.metrics, device)


def window_metrics(objective, items):
    """Metrics of one update window on this rank."""
    out = {"flowrdm/window_items": float(len(items))}
    if getattr(objective, "mean_token_kl", None) is not None:
        out["flowrdm/mean_token_kl"] = float(objective.mean_token_kl_value)
    return out


def release_cuda_cache():
    """Hand cached-but-free CUDA blocks back to the driver: the reward worker is a separate process on the same GPU."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
