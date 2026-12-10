"""Wan2.2-TI2V-5B text-to-video on the training lifecycle of the Hunyuan backend.

Rollouts, the objectives (FlowRDM, DiffusionART, DiffusionNFT, Flow-GRPO-Fast), evaluation, checkpoints and the FSDP
runner come from ``backends/hunyuan.py`` and ``backends/hunyuan_fsdp.py``. This module owns what differs: the Wan2.2
adapter with classifier-free guidance inside it (``model.options.cfg_scale``), the 48-channel latent with 4 x 16 x 16
compression, the cached umT5 conditioning (``models/wan22_assets.py``), the UniPC sampler of the Wan release for
rollouts and evaluation, and the decode-and-score loop.

Optional ``model.options``:

    cfg_scale        guidance scale applied by the adapter; null = the conditional velocity alone
    rollout_sampler  unipc = the rollouts of training use the release's sampler (sampling.steps steps, flow shift
                     sampling.options.shift) and every state and guided velocity is cached for FlowRDM; euler
                     (default) = the lifecycle's Euler rollouts
    fp32_stream      the precision split of the release's code (models/wan22_assets.fp32_stream)
    noise_fp32       draw the initial noise in single precision, as the release does; the lifecycle draws it in bf16,
                     which is not a standard normal (truncated at |z| = 3.33, standard deviation 0.9926)
    mp4_crf          H.264 constant rate factor of every encoded video; default 25, the release saves at 10
    decode_batch     videos per VAE decode
    decode_bf16      decode under bf16 autocast (default: single precision)
    mp4_workers      threads that encode the videos while the GPU decodes the next ones; 0 = in the main thread

``reward.name: video_multi`` adds HPSv3 on frames to the three scores of VideoReward (``rewards/video_multi.py``);
``reward.options``: backbone, hpsv3 (HPSv3.safetensors), hpsv3_base (a Qwen2-VL-7B directory), norm
({component: [mean, standard deviation]}), and optionally frames and top_fraction.
"""

import functools
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import torch

from ..config import ConfigError
from ..flowrdm import video as flowrdm_video
from ..models.hunyuan_assets import load_reward
from ..models.wan22 import Wan22Conditioning
from ..models.wan22_assets import cached_conditioning, cached_negative, load_adapter
from ..rewards.precision import reward_tf32_off
from ..training import video_grpo
from ..training.timesteps import art_training_positions
from ..training.video_grpo import ALGORITHMS as VIDEO_GRPO
from . import hunyuan

MODEL_NAME = "wan22_t2v"
LATENT_CHANNELS, TEMPORAL, SPATIAL, PATCH = 48, 4, 16, 2
OPTIONAL_KEYS = ("decode_batch", "mp4_workers", "decode_bf16", "fp32_stream", "rollout_sampler", "mp4_crf", "noise_fp32")
MULTI_REQUIRED, MULTI_OPTIONAL = ("backbone", "hpsv3", "hpsv3_base", "norm"), ("frames", "top_fraction")


def _opt_int(c, key, default=1, minimum=1):
    value = c.model.options.get(key, default)
    if isinstance(value, bool) or type(value) is not int or value < minimum:
        raise ConfigError(f"Wan2.2 model.options.{key} must be an integer >= {minimum}")
    return value


def _opt_bool(c, key, default=False):
    value = c.model.options.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"Wan2.2 model.options.{key} must be true or false")
    return value


def _validate_multi_reward(c):
    from ..rewards.video_multi import COMPONENTS

    options = c.reward.options
    if not set(MULTI_REQUIRED) <= set(options) <= set(MULTI_REQUIRED + MULTI_OPTIONAL):
        raise ConfigError(f"video_multi reward.options: {', '.join(MULTI_REQUIRED)} (optional: {', '.join(MULTI_OPTIONAL)})")
    norm = options["norm"]
    if not isinstance(norm, dict) or set(norm) != set(COMPONENTS):
        raise ConfigError(f"video_multi reward.options.norm must name exactly {', '.join(COMPONENTS)}")
    for key, value in norm.items():
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)
                or value[1] <= 0):
            raise ConfigError(f"video_multi norm.{key} must be [mean, standard deviation] with a positive deviation")
    if c.reward.normalization != "fixed":
        raise ConfigError("video_multi is a fixed-normalized reward (reward.normalization: fixed)")
    for key in ("hpsv3", "hpsv3_base"):
        if not os.path.exists(str(options[key])):
            raise ConfigError(f"video_multi reward.options.{key} must be an existing path")
    return COMPONENTS


def validate_config(c):
    extra = ("cfg_scale", *(key for key in OPTIONAL_KEYS if key in c.model.options))
    if c.reward.name == "video_multi":
        components = _validate_multi_reward(c)
        hunyuan.validate_config(c, model_name=MODEL_NAME, task="t2v", extra_model_keys=extra, reward_name="video_multi",
                                reward_option_keys=tuple(sorted(c.reward.options)), reward_weight_keys=components)
    else:
        hunyuan.validate_config(c, model_name=MODEL_NAME, task="t2v", extra_model_keys=extra)
    _opt_int(c, "decode_batch")
    _opt_int(c, "mp4_workers", 0, minimum=0)
    for key in ("decode_bf16", "fp32_stream", "noise_fp32"):
        _opt_bool(c, key)
    if not _opt_int(c, "mp4_crf", 25, minimum=0) <= 51:
        raise ConfigError("Wan2.2 model.options.mp4_crf must be an integer in [0, 51]")
    rollout = c.model.options.get("rollout_sampler", "euler")
    if rollout not in ("euler", "unipc"):
        raise ConfigError("Wan2.2 model.options.rollout_sampler must be euler or unipc")
    if rollout == "unipc" and not flowrdm_video.enabled(c):
        raise ConfigError("rollout_sampler unipc is the deterministic rollout of FlowRDM (algorithm.options.flowrdm)")
    cfg = c.model.options.get("cfg_scale")
    if cfg is not None and (isinstance(cfg, bool) or not isinstance(cfg, (int, float)) or not math.isfinite(cfg) or cfg < 1):
        raise ConfigError("Wan2.2 cfg_scale must be null or a finite number >= 1 (1 = the conditional velocity alone)")
    if c.algorithm.name == "refl":
        raise ConfigError("ReFL is not integrated for Wan2.2")
    for value in (c.sampling.height, c.sampling.width, c.evaluation.height or c.sampling.height,
                  c.evaluation.width or c.sampling.width):
        if value % (SPATIAL * PATCH):
            raise ConfigError("Wan2.2 dimensions must divide by 32 (16x VAE compression, 2x2 patches)")
    if c.sampling.frames < 5 or (c.sampling.frames - 1) % TEMPORAL:
        raise ConfigError("Wan2.2 frames must have the form 4n+1")


@dataclass
class Components:
    adapter: object
    scorer: object


load_datasets = hunyuan.load_datasets
updates_per_rollout = hunyuan.updates_per_rollout
evaluation_endpoint = hunyuan.evaluation_endpoint
prepare_objective = hunyuan.prepare_objective


def _unipc(c, shift):
    from diffusers import UniPCMultistepScheduler

    template = UniPCMultistepScheduler.from_pretrained(str(c.model.checkpoint), subfolder="scheduler", local_files_only=True)
    return UniPCMultistepScheduler.from_config(template.config, flow_shift=float(shift))


@torch.no_grad()
def evaluation_endpoint_unipc(c, predict, noise, steps, shift, device):
    """The sampler of the Wan release (``evaluation.sampler: unipc``): diffusers UniPCMultistepScheduler from the
    checkpoint's scheduler config with ``flow_shift = shift``, driven by the adapter's velocity as the Wan pipeline
    drives the transformer: latents in single precision, the model input in the training dtype, classifier-free
    guidance inside ``predict``. Returns the final sample on the CPU."""
    scheduler = _unipc(c, shift)
    scheduler.set_timesteps(int(steps), device=device)
    model_dtype = torch.bfloat16 if c.training.precision == "bf16" else torch.float32
    state = noise.to(device, torch.float32)
    rows = torch.arange(len(noise), device=device)
    scale = float(scheduler.config.num_train_timesteps)
    for t in scheduler.timesteps:
        sigma = (t.to(device, torch.float32) / scale).expand(len(noise))
        velocity = predict(state.to(model_dtype), sigma, rows).float()
        state = scheduler.step(velocity, t, state, return_dict=False)[0]
        if not torch.isfinite(state).all():
            raise ValueError("nonfinite Wan2.2 UniPC evaluation state")
    return state.detach().cpu()


@torch.no_grad()
def collect_training_unipc(c, parts, predict, plan, device):
    """The rollout cache of FlowRDM from the release's sampler (``rollout_sampler: unipc``): the recurrence of
    ``evaluation_endpoint_unipc`` with the state and the guided velocity of every step kept (slot = step). The
    objective reads the states, their velocities, the noise levels and the final samples; none of them depends on how
    the next state was produced. The fields of likelihood replay, which a multistep deterministic sampler does not
    have, are zero views without memory."""
    from ..training.rollout import Rollout

    parts.adapter.transformer.eval()
    noise = plan[0]
    steps, shift = int(c.sampling.steps), float(c.sampling.options["shift"])
    model_dtype = torch.bfloat16 if c.training.precision == "bf16" else torch.float32
    rows, shape, microbatch = len(noise), tuple(noise.shape[1:]), int(c.sampling.microbatch)
    states = torch.empty((rows, steps, *shape), dtype=torch.float32)
    velocities = torch.empty((rows, steps, *shape), dtype=torch.float32)
    endpoints = torch.empty((rows, *shape), dtype=torch.float32)
    scale, times = None, None
    for start in range(0, rows, microbatch):
        end = min(start + microbatch, rows)
        scheduler = _unipc(c, shift)   # the multistep history belongs to one batch
        scheduler.set_timesteps(steps, device=device)
        scale, times = float(scheduler.config.num_train_timesteps), scheduler.timesteps
        state = noise[start:end].to(device, torch.float32)
        index = torch.arange(start, end, device=device)
        for i, t in enumerate(times):
            sigma = (t.to(device, torch.float32) / scale).expand(end - start)
            velocity = predict(state.to(model_dtype), sigma, index).float()
            states[start:end, i].copy_(state)
            velocities[start:end, i].copy_(velocity)
            state = scheduler.step(velocity, t, state, return_dict=False)[0]
            if not torch.isfinite(state).all():
                raise ValueError("nonfinite Wan2.2 UniPC rollout state")
        endpoints[start:end].copy_(state)
    sigmas = torch.cat([times.detach().float().cpu() / scale, torch.zeros(1)])
    unused = torch.zeros((1,) * (2 + len(shape)), dtype=torch.float32).expand(rows, steps, *shape)
    return Rollout(endpoints, tuple(range(steps)), sigmas, states, velocities, unused, None, unused,
                   torch.zeros((rows, steps), dtype=torch.float32), (), "ode", "gaussian", 0.0)


def collect_training(c, parts, predict, plan, sigmas, device):
    if c.model.options.get("rollout_sampler", "euler") == "unipc":
        return collect_training_unipc(c, parts, predict, plan, device)
    return hunyuan.collect_training(c, parts, predict, plan, sigmas, device)


def load_base_adapter(c, device):
    """The frozen base model of the FlowRDM velocity penalty: the snapshot's transformer loaded as the trained one."""
    return load_adapter(c, device)


def _load_scorer(c):
    if c.reward.name != "video_multi":
        return load_reward(c)
    from ..rewards.hpsv3_frames import HPSv3Frames
    from ..rewards.video_multi import VIDEO_ALIGN, MultiVideoReward

    options = c.reward.options
    # VideoReward with its three raw scores; the weights and the normalization of the composite are applied on top
    raw = replace(c, reward=replace(c.reward, weights=dict.fromkeys(VIDEO_ALIGN, 1.0), normalization="raw"))
    return MultiVideoReward(load_reward(raw), HPSv3Frames(options["hpsv3"], options["hpsv3_base"]), weights=c.reward.weights,
                            norm=options["norm"], frames=options.get("frames", 8),
                            top_fraction=options.get("top_fraction", 0.3), source=f"video_multi@{c.reward.revision}")


def load_components(c, device):
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = c.model.options["allow_tf32"]
    parts = Components(load_adapter(c, device), _load_scorer(c))
    if device.type == "cuda":   # the VAE and the reward models stay on the GPU
        parts.adapter.vae.to(device)
        parts.scorer.to(device)
    return parts


def _shape(c, rows, *, evaluation=False):
    h = (c.evaluation.height or c.sampling.height) if evaluation else c.sampling.height
    w = (c.evaluation.width or c.sampling.width) if evaluation else c.sampling.width
    return rows, LATENT_CHANNELS, (c.sampling.frames - 1) // TEMPORAL + 1, h // SPATIAL, w // SPATIAL


def _predict(c, parts, rows, manifest, repeats, device, *, attempt=0, rank=0, evaluation=False):
    revision = str(c.model.revision)
    embed = cached_conditioning(rows, manifest, revision=revision).repeat_interleave(repeats, 0)
    negative = None
    if parts.adapter.config.cfg_scale is not None:
        negative = cached_negative(manifest, revision=revision)[None].expand(embed.shape[0], -1, -1)

    def condition(indices, dtype=None):
        positive = embed[indices].to(device) if dtype is None else embed[indices].to(device, dtype)
        if negative is None:
            return Wan22Conditioning(positive)
        neg = negative[indices].to(device) if dtype is None else negative[indices].to(device, dtype)
        return Wan22Conditioning(positive, neg)

    def predict(state, times, indices):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=c.training.precision == "bf16"):
            return parts.adapter.predict_velocity(state, times, condition(indices.cpu()))

    def full_precision(state, times, indices):
        with torch.autocast(device.type, enabled=False):
            return parts.adapter.predict_velocity(state.float(), times, condition(indices.cpu(), torch.float32))

    # the conditional branch alone: the video-stream entries of FlowRDM read the hidden states of the conditional
    # network; the guided closure would run a [conditional, unconditional] batch
    def conditional(state, times, indices):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=c.training.precision == "bf16"):
            return parts.adapter.predict_velocity(state, times, Wan22Conditioning(embed[indices.cpu()].to(device)),
                                                  guided=False)

    def conditional_full_precision(state, times, indices):
        with torch.autocast(device.type, enabled=False):
            return parts.adapter.predict_velocity(state.float(), times,
                                                  Wan22Conditioning(embed[indices.cpu()].to(device, torch.float32)),
                                                  guided=False)

    conditional.full_precision = conditional_full_precision
    predict.full_precision = full_precision
    predict.conditional = conditional
    return predict


def _noise_dtype(c):
    if _opt_bool(c, "noise_fp32"):
        return torch.float32
    return torch.bfloat16 if c.training.precision == "bf16" else torch.float32


def evaluation_noise(c, seed):
    """The initial noise of one evaluation prompt."""
    return torch.randn(_shape(c, 1, evaluation=True), generator=torch.Generator().manual_seed(seed),
                       dtype=torch.float32 if _opt_bool(c, "noise_fp32") else torch.bfloat16)


def _rollout_inputs(c, attempt, rank=0):
    generator = torch.Generator(device="cpu").manual_seed((c.seed + 1_000_003 * attempt + 10_007 * rank) % (2**63 - 1))
    rows = c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt
    noise = torch.randn(_shape(c, rows), generator=generator, dtype=_noise_dtype(c))
    if c.training.timestep_selection != "configured":
        selected = art_training_positions(c.training, (), seed=c.seed, attempt=attempt)
        return noise, torch.tensor(selected, dtype=torch.long).repeat(rows, 1)
    pool = torch.tensor(c.sampling.options["train_timestep_pool"])
    selected = torch.stack([pool[torch.randperm(len(pool), generator=generator)[:c.sampling.options["train_timestep_count"]]]
                            for _ in range(rows)])
    return noise, selected


def training_inputs(c, attempt, rank=0):
    if c.algorithm.name in VIDEO_GRPO:
        return video_grpo.inputs(c, _shape(c, c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt),
                                 attempt=attempt, rank=rank)
    noise, selected = _rollout_inputs(c, attempt, rank)
    return noise, selected, None


def score_videos(c, parts, endpoints, prompts, directory, device, *, evaluation=False, decode_bf16=False):
    """Decode with the Wan VAE, write MP4s at sampling.fps and score them. With ``mp4_workers`` the CPU side of every
    video (quantization, raw file, encoding with a full decode check) runs in threads while the GPU decodes the next
    videos; the bytes are the same. The reward models run with TF32 off."""
    directory.mkdir(parents=True, exist_ok=False)
    pending = []
    vae = parts.adapter.vae.to(device).eval()
    expected = _shape(c, 1, evaluation=evaluation)
    decode_batch = _opt_int(c, "decode_batch")
    workers = _opt_int(c, "mp4_workers", 0, minimum=0)
    bf16 = (decode_bf16 or _opt_bool(c, "decode_bf16")) and c.training.precision == "bf16"
    encode = functools.partial(hunyuan.encode_video, fps=c.sampling.fps, ffmpeg=c.model.options["ffmpeg"],
                               ffprobe=c.model.options["ffprobe"], crf=_opt_int(c, "mp4_crf", 25, minimum=0))
    with torch.no_grad(), ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        for start in range(0, len(endpoints), decode_batch):
            chunk = endpoints[start:start + decode_batch]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                raw = parts.adapter.to_vae_latents(chunk.to(device))
                decoded = hunyuan.checked_vae_decode(vae, raw).clamp(-1, 1)
            if decoded.shape != (len(chunk), 3, c.sampling.frames, expected[-2] * SPATIAL, expected[-1] * SPATIAL):
                raise ValueError("Wan2.2 VAE output differs from the configured video geometry")
            for offset in range(len(chunk)):
                video = decoded[offset].permute(1, 0, 2, 3)
                target = directory / f"{start + offset:06d}.mp4"
                pending.append(pool.submit(encode, video.cpu(), target) if workers else encode(video, target))
            del raw, decoded
        paths = [item.result() if workers else item for item in pending]
        if device.type == "cuda":
            torch.cuda.empty_cache()
        with reward_tf32_off():
            scores = parts.scorer.to(device).eval().score_paths(paths, prompts)
    return paths, scores


def evaluate(c, parts, dataset, step, root, device, *, backend=None):
    return hunyuan.evaluate(c, parts, dataset, step, root, device, backend=sys.modules[__name__])


def run(c, *, resume=None, backend=None, resume_rewind=False, evaluate_only=False):
    return hunyuan.run(c, resume=resume, backend=sys.modules[__name__], resume_rewind=resume_rewind,
                       evaluate_only=evaluate_only)
