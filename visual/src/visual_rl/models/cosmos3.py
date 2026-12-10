"""Cosmos3 video-to-video adapter on the diffusers classes (Cosmos3-Nano and Cosmos3-Super).

Cosmos3 is a mixture of transformers: a causal text tower and a bidirectional generation tower share the attention of
every layer. ``Cosmos3OmniTransformer`` consumes one packed sequence per sample: the token ids of the prompt followed
by the 2 x 2 patchified vision latents, first ``cond_latent_frames`` clean latent frames of the input video and then
the noisy frames that the model generates. Timesteps are attached to the noisy frames only, and the velocity at the
conditioning positions is zero.

The state of the training lifecycle is the generated part alone, ``(B, 48, T_gen, H / 16, W / 16)``. The adapter
prepends the cached conditioning latents of the sample's input, runs the transformer once per sample and returns the
velocity of the generated frames. What is static about an input (text segment, positions, token indexes) is built once
per rollout by ``Cosmos3Packer`` and shared by every sample of the input.

Flow-matching convention as the Wan2.2 adapter: ``x_sigma = (1 - sigma) x0 + sigma eps``, ``v = eps - x0``; the
transformer's timestep is ``sigma * 1000``. With ``cfg_scale`` the negative-prompt sequence runs as a second forward
and the two velocities are combined in single precision as the pipeline does; ``guided=False`` is the conditional
branch alone.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .base import (
    VelocityAdapter,
    check_component_config,
    checked_velocity,
    guidance_scale,
    positive,
    sigma_batch,
    validate_latents,
)

LATENT_CHANNELS, TEMPORAL, SPATIAL, PATCH = 48, 4, 16, 2
# the fields of a static pack that the transformer reads; vision_tokens and vision_timesteps are added per forward
PACK_KEYS = ("input_ids", "text_indexes", "und_len", "position_ids", "sequence_length", "vision_token_shapes",
             "vision_sequence_indexes", "vision_mse_loss_indexes", "vision_noisy_frame_indexes", "num_noisy_vision_tokens")


@dataclass(frozen=True)
class Cosmos3Config:
    latents_mean: tuple[float, ...]
    latents_std: tuple[float, ...]
    temporal_compression: int = TEMPORAL
    spatial_compression: int = SPATIAL
    timestep_scale: float = 1000.0
    cfg_scale: float | None = 3.0
    cond_latent_frames: int = 18          # clean latent frames of the input: 18 = 1 + 17 x 4 = 69 pixel frames

    def __post_init__(self):
        object.__setattr__(self, "latents_mean", tuple(float(v) for v in self.latents_mean))
        object.__setattr__(self, "latents_std", tuple(float(v) for v in self.latents_std))
        if len(self.latents_mean) != LATENT_CHANNELS or len(self.latents_std) != LATENT_CHANNELS:
            raise ValueError("Cosmos3 requires one mean and std per latent channel (48)")
        if any(not math.isfinite(v) for v in self.latents_mean):
            raise ValueError("latents_mean must be finite")
        for value in self.latents_std:
            positive(value, "latents_std")
        for name in ("temporal_compression", "spatial_compression", "cond_latent_frames"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        positive(self.timestep_scale, "timestep_scale")
        guidance_scale(self.cfg_scale)
        if self.cfg_scale is not None and self.cfg_scale <= 1.0:
            raise ValueError("cfg_scale must exceed 1 (use None for the conditional velocity alone)")

    @property
    def latent_channels(self):
        return LATENT_CHANNELS


@dataclass
class Cosmos3RowPack:
    """Everything static about one input at one geometry: the clean conditioning latents and the packed conditional and
    unconditional sequences (``uncond`` is None without classifier-free guidance)."""
    sample_id: str
    cond_latents: Tensor                  # (48, cond_latent_frames, h, w), normalized, on the device
    cond: dict
    uncond: dict | None = None

    def __post_init__(self):
        if self.cond_latents.ndim != 4 or self.cond_latents.shape[0] != LATENT_CHANNELS:
            raise ValueError("conditioning latents must be (48, T_cond, h, w)")
        for pack in (self.cond, self.uncond):
            if pack is not None and set(PACK_KEYS) - set(pack):
                raise ValueError(f"static pack misses {sorted(set(PACK_KEYS) - set(pack))}")


@dataclass(frozen=True)
class Cosmos3Conditioning:
    packs: tuple                          # one Cosmos3RowPack per latent row of the batch


class Cosmos3Packer:
    """The pipeline's prompt tokenization and sequence packing, without its denoising loop. Holds a
    ``Cosmos3OmniPipeline`` built from the adapter's components: ``tokenize_prompt``, ``prepare_latents`` (conditioning
    clip -> clean latents) and the static segment builders (they read only the transformer's config, so the pipeline may
    keep the unwrapped module while FSDP owns the trainable one)."""

    def __init__(self, pipeline):
        self.pipe = pipeline

    def tokenize(self, prompt, negative, *, num_frames, height, width, fps):
        """(conditional ids, unconditional ids) with the diffusers pipeline's formatting of the prompt."""
        return self.pipe.tokenize_prompt(prompt, negative, num_frames=num_frames, height=height, width=width, fps=fps)

    @torch.no_grad()
    def encode_conditioning(self, frames, *, num_frames, height, width, fps, cond_latent_frames, device):
        """PIL frames of the input video -> (clean latents (48, T_cond, h, w) fp32 on the CPU, fps_vision), by the
        pipeline's ``prepare_latents`` with ``condition_video_keep="last"``: the last 1 + 4 (T_cond - 1) frames of the
        clip, resized to the geometry and encoded by the VAE."""
        out = self.pipe.prepare_latents(video=frames, condition_frame_indexes_vision=list(range(cond_latent_frames)),
                                        condition_video_keep="last", num_frames=num_frames, height=height, width=width,
                                        fps=fps, generator=torch.Generator(device="cpu").manual_seed(0), device=device,
                                        dtype=torch.float32)
        latents, fps_vision, mask = out[0], out[3], out[5]
        if int(mask[:, 0, 0].sum().item()) != cond_latent_frames or int(mask[:cond_latent_frames, 0, 0].sum().item()) != cond_latent_frames:
            raise ValueError("the conditioning mask does not cover exactly the leading cond_latent_frames")
        return latents[0, :, :cond_latent_frames].float().cpu().contiguous(), float(fps_vision)

    def static_pack(self, input_ids, *, latent_shape, fps_vision, cond_latent_frames, device):
        """Static pack of one prompt at one geometry: text segment, vision segment and joint positions."""
        pipe = self.pipe
        text = pipe._prepare_text_segment(list(input_ids), device=device)
        probe = torch.zeros((1, *latent_shape), device="cpu")   # only its shape is read
        vision = pipe._prepare_vision_segment(input_vision_tokens=probe, has_image_condition=True,
                                              mrope_offset=text["vision_start_temporal_offset"], vision_fps=fps_vision,
                                              curr=text["und_len"], device=device,
                                              condition_frame_indexes=list(range(cond_latent_frames)))
        pack = {**text, **vision, "position_ids": torch.cat([text["text_mrope_ids"], vision["vision_mrope_ids"]], dim=1),
                "sequence_length": text["und_len"] + vision["num_vision_tokens"]}
        return {key: pack[key] for key in PACK_KEYS}


class Cosmos3Adapter(VelocityAdapter):
    def __init__(self, transformer, vae, packer: Cosmos3Packer, config: Cosmos3Config):
        check_component_config(transformer, latent_channel=config.latent_channels, latent_patch_size=PATCH)
        check_component_config(vae, z_dim=config.latent_channels, latents_mean=config.latents_mean,
                               latents_std=config.latents_std)
        super().__init__(transformer, vae)
        self.config = config
        self.packer = packer
        self.deferred_branches = None   # split guidance: a list while the loss of an update item is built

    def _forward(self, pack, full, timesteps):
        self._frames = int(full.shape[2])            # T_cond + T_gen of this sample (video_tokens)
        preds, _, _ = self.transformer(
            input_ids=pack["input_ids"], text_indexes=pack["text_indexes"], position_ids=pack["position_ids"],
            und_len=pack["und_len"], sequence_length=pack["sequence_length"], vision_tokens=[full],
            vision_token_shapes=pack["vision_token_shapes"], vision_sequence_indexes=pack["vision_sequence_indexes"],
            vision_mse_loss_indexes=pack["vision_mse_loss_indexes"], vision_timesteps=timesteps,
            vision_noisy_frame_indexes=pack["vision_noisy_frame_indexes"], return_dict=False)
        return preds[0][0, :, self.config.cond_latent_frames:]      # (48, T_gen, h, w)

    def video_tokens(self, output):
        """The hidden states that FlowRDM reads at a decoder layer (``flowrdm.video.representation.BlockTap``). The
        layer returns (text stream, generation stream); the generation stream holds the vision tokens of the one sample
        of this forward, (T x H' x W', width) in (t, h, w) order with the clean conditioning frames first. Returns the
        tokens of the generated frames, (T_gen x H' x W', width)."""
        gen = output[1]
        frames = getattr(self, "_frames", None)
        if frames is None or gen.ndim != 2 or gen.shape[0] % frames:
            raise ValueError("the generation stream does not split into the vision frames of the sample")
        per_frame = gen.shape[0] // frames
        return gen[self.config.cond_latent_frames * per_frame:]

    def predict_velocity(self, latents, sigma, conditioning: Cosmos3Conditioning, *, guided=True):
        """Velocity of the generated frames, one packed forward per sample (two with classifier-free guidance)."""
        config = self.config
        validate_latents(latents, 5, config.latent_channels)
        packs = conditioning.packs
        if len(packs) != latents.shape[0]:
            raise ValueError("one Cosmos3RowPack per sample is required")
        cfg = config.cfg_scale is not None and guided
        sig = sigma_batch(sigma, latents)
        outputs = []
        for b, pack in enumerate(packs):
            cond = pack.cond_latents
            if cond.shape[1:] != (config.cond_latent_frames, *latents.shape[3:]) or cond.device != latents.device:
                raise ValueError("conditioning latents must match the state's geometry and device")
            if cfg and pack.uncond is None:
                raise ValueError("classifier-free guidance needs the negative-prompt pack")
            full = torch.cat([cond.to(latents.dtype), latents[b]], dim=1).unsqueeze(0)
            t = torch.full((pack.cond["num_noisy_vision_tokens"],), float(sig[b]) * config.timestep_scale,
                           device=latents.device, dtype=torch.float32)
            if cfg and self.deferred_branches is not None and torch.is_grad_enabled():
                # split guidance (flowrdm.split_guidance): one graded forward per backward. With both guidance
                # branches in one backward every FSDP unit keeps its gathered parameters and their gradient until
                # the second branch has reached it, which does not fit Cosmos3-Super. Here the unconditional branch
                # enters as a value, the conditional one carries the graph, and the guided velocity keeps its
                # gradient; ``run_deferred_branches`` (after the caller's backward) then runs the unconditional
                # branch graded and backpropagates (1 - cfg) times that gradient through it. v = cfg v_c +
                # (1 - cfg) v_u, so the two backward passes add up to the gradient of the joint one.
                with torch.no_grad():
                    unconditional = self._forward(pack.uncond, full, t)
                velocity = self._forward(pack.cond, full, t)
                velocity = unconditional.float() + config.cfg_scale * (velocity.float() - unconditional.float())
                velocity.retain_grad()
                device_type = latents.device.type
                self.deferred_branches.append((pack, full, t, velocity, torch.is_autocast_enabled(device_type),
                                               torch.get_autocast_dtype(device_type)))
                outputs.append(velocity)
                continue
            velocity = self._forward(pack.cond, full, t)
            if cfg:
                unconditional = self._forward(pack.uncond, full, t)
                velocity = unconditional.float() + config.cfg_scale * (velocity.float() - unconditional.float())
            outputs.append(velocity)
        return checked_velocity(torch.stack(outputs), latents)

    def run_deferred_branches(self):
        """The unconditional branches of the guided velocities recorded since ``deferred_branches`` was set (split
        guidance): each runs graded under the autocast of its recording and receives (1 - cfg) x the gradient its guided
        velocity got in the caller's backward (zero when the loss of the item did not reach it: the pass still runs,
        so the collectives of the FSDP ranks stay aligned). Returns the number of branches."""
        pending, self.deferred_branches = self.deferred_branches, None
        for pack, full, t, guided, autocast, dtype in pending or ():
            seed = guided.grad if guided.grad is not None else torch.zeros_like(guided)
            with torch.autocast(full.device.type, dtype=dtype, enabled=autocast):
                unconditional = self._forward(pack.uncond, full, t)
            (unconditional.float() * ((1.0 - self.config.cfg_scale) * seed)).sum().backward()
        return len(pending or ())

    def to_vae_latents(self, latents):
        """Normalized latents -> the VAE's coordinates (the pipeline's z_raw = latents / inv_std + mean)."""
        validate_latents(latents, 5, self.config.latent_channels)
        dtype = torch.float64 if latents.dtype == torch.float64 else torch.float32
        mean = torch.tensor(self.config.latents_mean, device=latents.device, dtype=dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.config.latents_std, device=latents.device, dtype=dtype).view(1, -1, 1, 1, 1)
        return latents.to(dtype) * std + mean

    def full_latents(self, pack: Cosmos3RowPack, generated):
        """(48, T_gen, h, w) generated latents -> (1, 48, T_cond + T_gen, h, w) with the clean conditioning frames of
        the input in front: what the VAE decodes."""
        if generated.ndim != 4 or generated.shape[0] != self.config.latent_channels:
            raise ValueError("generated latents must be (48, T_gen, h, w)")
        return torch.cat([pack.cond_latents.to(generated.device, generated.dtype), generated], dim=1).unsqueeze(0)
