"""Wan2.2-TI2V-5B text-to-video adapter on the Diffusers classes.

WanTransformer3DModel (48 latent channels, patch (1, 2, 2), umT5 text cross-attention, no image branch) and
AutoencoderKLWan (z_dim 48, 4 x 16 x 16 compression). The flow-matching convention is that of the other adapters:
``x_sigma = (1 - sigma) x0 + sigma eps``, ``v = eps - x0``, timestep = ``timestep_scale * sigma``. The model is not
guidance-distilled: with ``cfg_scale`` the adapter applies classifier-free guidance inside ``predict_velocity``
(conditional and unconditional rows in one doubled batch); ``None`` is the conditional velocity alone.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .base import (
    VelocityAdapter,
    batch_tensor,
    check_component_config,
    checked_velocity,
    guidance_scale,
    positive,
    sigma_batch,
    validate_latents,
)


@dataclass(frozen=True)
class Wan22Config:
    latents_mean: tuple[float, ...]
    latents_std: tuple[float, ...]
    temporal_compression: int = 4
    spatial_compression: int = 16
    timestep_scale: float = 1000.0
    cfg_scale: float | None = 5.0

    def __post_init__(self):
        object.__setattr__(self, "latents_mean", tuple(float(v) for v in self.latents_mean))
        object.__setattr__(self, "latents_std", tuple(float(v) for v in self.latents_std))
        if not self.latents_mean or len(self.latents_mean) != len(self.latents_std):
            raise ValueError("Wan2.2 requires one mean and std per latent channel")
        if any(not math.isfinite(v) for v in self.latents_mean):
            raise ValueError("latents_mean must be finite")
        for value in self.latents_std:
            positive(value, "latents_std")
        for name in ("temporal_compression", "spatial_compression"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        positive(self.timestep_scale, "timestep_scale")
        guidance_scale(self.cfg_scale)
        if self.cfg_scale is not None and self.cfg_scale <= 1.0:
            raise ValueError("cfg_scale must exceed 1 (use None for the conditional velocity alone)")

    @property
    def latent_channels(self):
        return len(self.latents_mean)


@dataclass(frozen=True)
class Wan22Conditioning:
    prompt_embeds: Tensor                           # (B, L, 4096): umT5 states, zero-padded to L (512)
    negative_prompt_embeds: Tensor | None = None    # (B, L, 4096) when the adapter applies CFG


class Wan22Adapter(VelocityAdapter):
    def __init__(self, transformer, vae, config: Wan22Config):
        check_component_config(transformer, in_channels=config.latent_channels, out_channels=config.latent_channels)
        model_config = getattr(transformer, "config", None)
        if model_config is not None and getattr(model_config, "image_dim", None) is not None:
            raise ValueError("Wan2.2 T2V requires a transformer without the CLIP image branch")
        check_component_config(vae, z_dim=config.latent_channels, latents_mean=config.latents_mean,
                               latents_std=config.latents_std)
        super().__init__(transformer, vae)
        self.config = config

    def predict_velocity(self, latents, sigma, conditioning: Wan22Conditioning, *, guided=True):
        """The velocity: with cfg_scale the classifier-free combination of the conditional and negative-prompt
        branches, batched as [conditional, unconditional] in one transformer call. ``guided=False`` runs the conditional
        branch alone (no negative prompt needed): FlowRDM reads the hidden states of the conditional network."""
        config, c = self.config, conditioning
        validate_latents(latents, 5, config.latent_channels)
        batch_tensor(c.prompt_embeds, latents, "prompt_embeds", 3)
        cfg = config.cfg_scale is not None and guided
        hidden = latents
        t = sigma_batch(sigma, latents) * config.timestep_scale
        prompt = c.prompt_embeds
        if cfg:
            batch_tensor(c.negative_prompt_embeds, latents, "negative_prompt_embeds", 3)
            if c.negative_prompt_embeds.shape != prompt.shape:
                raise ValueError("positive and negative prompt shapes must match")
            hidden, t = torch.cat([hidden, hidden]), torch.cat([t, t])
            prompt = torch.cat([prompt, c.negative_prompt_embeds])
        output = self.transformer(hidden_states=hidden, timestep=t, encoder_hidden_states=prompt, return_dict=False)[0]
        expected_batch = latents.shape[0] * (2 if cfg else 1)
        if output.shape != (expected_batch, *latents.shape[1:]):
            raise ValueError("Wan2.2 velocity must match the latent shape over the full CFG batch")
        if cfg:
            conditional, unconditional = output.float().chunk(2)
            output = unconditional + config.cfg_scale * (conditional - unconditional)
        return checked_velocity(output, latents)

    def to_vae_latents(self, latents):
        validate_latents(latents, 5, self.config.latent_channels)
        dtype = torch.float64 if latents.dtype == torch.float64 else torch.float32
        mean = torch.tensor(self.config.latents_mean, device=latents.device, dtype=dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.config.latents_std, device=latents.device, dtype=dtype).view(1, -1, 1, 1, 1)
        return latents.to(dtype) * std + mean
