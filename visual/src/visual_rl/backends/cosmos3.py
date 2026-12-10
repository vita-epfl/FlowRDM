"""Cosmos3 video-to-video (world model) on the training lifecycle of the Hunyuan backend.

Rollouts, the FlowRDM objective, checkpoints and the FSDP runner come from ``backends/hunyuan.py`` and
``backends/hunyuan_fsdp.py``. This module owns what differs for Cosmos3-Nano and Cosmos3-Super:

* the state is the generated latent frames alone, ``(B, 48, T_gen, H / 16, W / 16)`` with
  ``T_gen = (frames - 1) / 4 + 1 - cond_latent_frames``;
* ``_predict`` builds the static packs of the rollout's inputs once (``models/cosmos3.Cosmos3Packer``) from the
  cached conditioning (token ids and clean latents of the input video) and runs the packed-sequence adapter with
  classifier-free guidance ``model.options.cfg_scale``;
* decoding prepends the conditioning latents and decodes every frame; the reward (``rewards/physics.py``) reads the
  generated frames after an H.264 round trip;
* ``create_flow_matching`` loads stored samples of the base model for the flow-matching term of the test-time runs;
* after every checkpoint the transformer is written as a diffusers model directory (``<run>/export/step-N``), which
  the inference code released with Cosmos3 loads for the benchmark (``video/world_model``).

``model.options``: finetune, gradient_checkpointing, ffmpeg, ffprobe, allow_tf32, cfg_scale, cond_latent_frames, and
optionally decode_batch, decode_bf16, mp4_workers and masters_on_device (cast the weights to single precision on the
GPU; needed for Cosmos3-Super). ``reward.name: physics``; ``reward.checkpoint`` is the directory of the reference and
``reward.options`` holds manifest and optionally threshold.
"""

import functools
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch

from ..config import ConfigError
from ..flowrdm.video.flow_matching import FlowMatchingTerm
from ..models.cosmos3 import LATENT_CHANNELS, SPATIAL, TEMPORAL, Cosmos3Conditioning
from ..models.cosmos3_assets import cached_conditioning, geometry, latent_frames, load_adapter, row_pack
from ..training.timesteps import art_training_positions
from ..training.video_grpo import ALGORITHMS as VIDEO_GRPO
from . import hunyuan

MODEL_NAME = "cosmos3"
OPTIONAL_KEYS = ("decode_batch", "mp4_workers", "decode_bf16", "masters_on_device")


def _opt_int(c, key, default=1, minimum=1):
    value = c.model.options.get(key, default)
    if isinstance(value, bool) or type(value) is not int or value < minimum:
        raise ConfigError(f"Cosmos3 model.options.{key} must be an integer >= {minimum}")
    return value


def _opt_bool(c, key, default=False):
    value = c.model.options.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"Cosmos3 model.options.{key} must be true or false")
    return value


def cond_frames(c):
    return int(c.model.options.get("cond_latent_frames", 18))


def trim_frames(c):
    """Leading decoded frames that the reward does not see: the frames of the input video."""
    return (cond_frames(c) - 1) * TEMPORAL + 1


def validate_config(c):
    from ..rewards.physics import COMPONENTS

    extra = ("cfg_scale", "cond_latent_frames", *(key for key in OPTIONAL_KEYS if key in c.model.options))
    if c.reward.name != "physics" or len(c.reward.weights) != 1 or next(iter(c.reward.weights)) not in COMPONENTS:
        raise ConfigError(f"Cosmos3 trains with reward.name physics and one component of {COMPONENTS}")
    if not {"manifest"} <= set(c.reward.options) <= {"manifest", "threshold"}:
        raise ConfigError("physics reward.options: manifest (required) and threshold")
    hunyuan.validate_config(c, model_name=MODEL_NAME, task="t2v", extra_model_keys=extra,
                            required_model_keys=("finetune", "gradient_checkpointing", "ffmpeg", "ffprobe", "allow_tf32"),
                            reward_name="physics", reward_option_keys=tuple(sorted(c.reward.options)),
                            reward_weight_keys=tuple(c.reward.weights))
    threshold = c.reward.options.get("threshold", 10)
    if type(threshold) is not int or not 1 <= threshold <= 254:
        raise ConfigError("reward.options.threshold must be an integer in [1, 254]")
    for value in (c.reward.checkpoint, c.reward.options["manifest"]):
        if not isinstance(value, str) or not os.path.exists(value):
            raise ConfigError(f"the physics reward needs an existing reference directory and manifest (got {value!r})")
    if next(iter(c.reward.weights.values())) <= 0:
        raise ConfigError("the physics reward needs a positive weight")
    _opt_int(c, "decode_batch")
    _opt_int(c, "mp4_workers", 0, minimum=0)
    _opt_bool(c, "decode_bf16")
    _opt_bool(c, "masters_on_device")
    cfg = c.model.options.get("cfg_scale")
    if cfg is not None and (isinstance(cfg, bool) or not isinstance(cfg, (int, float)) or not math.isfinite(cfg) or cfg < 1):
        raise ConfigError("Cosmos3 cfg_scale must be null or a finite number >= 1 (1 = the conditional velocity alone)")
    if type(c.model.options.get("cond_latent_frames", 18)) is not int or cond_frames(c) < 1:
        raise ConfigError("Cosmos3 cond_latent_frames must be a positive integer")
    if c.algorithm.name in ("refl", "diffusionnft", *VIDEO_GRPO):
        raise ConfigError("Cosmos3 video-to-video integrates diffusionart (DiffusionART and FlowRDM)")
    for value in (c.sampling.height, c.sampling.width, c.evaluation.height or c.sampling.height,
                  c.evaluation.width or c.sampling.width):
        if value % SPATIAL:
            raise ConfigError("Cosmos3 dimensions must divide by 16 (the VAE compression)")
    if c.sampling.frames < 5 or (c.sampling.frames - 1) % TEMPORAL or latent_frames(c.sampling.frames) <= cond_frames(c):
        raise ConfigError("Cosmos3 frames must have the form 4n+1 with more latent frames than cond_latent_frames")
    if abs(float(c.sampling.fps) - 24.0) > 1e-6:
        raise ConfigError("Cosmos3 video-to-video runs at the 24 fps of the clips")
    if c.reward.normalization != "raw":
        raise ConfigError("the physics reward is a raw score in [0, 1] (reward.normalization: raw)")
    if c.evaluation.enabled and (c.evaluation.height or c.sampling.height, c.evaluation.width or c.sampling.width) != (c.sampling.height, c.sampling.width):
        raise ConfigError("Cosmos3 conditioning is cached at one geometry: evaluation must use the sampling geometry")


@dataclass
class Components:
    adapter: object
    scorer: object
    packs: dict = field(default_factory=dict)   # prompt -> Cosmos3RowPack of the inputs conditioned last


load_datasets = hunyuan.load_datasets
updates_per_rollout = hunyuan.updates_per_rollout
evaluation_endpoint = hunyuan.evaluation_endpoint
prepare_objective = hunyuan.prepare_objective
collect_training = hunyuan.collect_training


@torch.no_grad()
def evaluation_endpoint_unipc(c, predict, noise, steps, shift, device):
    """The sampler of the Cosmos3 release (``evaluation.sampler: unipc``): diffusers UniPCMultistepScheduler from the
    snapshot's scheduler config with ``flow_shift = shift`` and no Karras sigmas, driven by the adapter's guided
    velocity of the generated frames."""
    from diffusers import UniPCMultistepScheduler

    scheduler = UniPCMultistepScheduler.from_pretrained(str(c.model.checkpoint), subfolder="scheduler", local_files_only=True)
    scheduler = UniPCMultistepScheduler.from_config(scheduler.config, flow_shift=float(shift), use_karras_sigmas=False)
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
            raise ValueError("nonfinite Cosmos3 UniPC evaluation state")
    return state.detach().cpu()


def load_components(c, device):
    from ..rewards.physics import PhysicsReward

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = c.model.options["allow_tf32"]
    scorer = PhysicsReward(weights=c.reward.weights, reference=c.reward.checkpoint, manifest=c.reward.options["manifest"],
                           threshold=c.reward.options.get("threshold", 10),
                           workers=_opt_int(c, "mp4_workers", 0, minimum=0) or 8)
    parts = Components(load_adapter(c, device), scorer)
    if device.type == "cuda":
        parts.adapter.vae.to(device)
    return parts


def load_base_adapter(c, device):
    """The frozen base model of the FlowRDM velocity penalty: the snapshot's transformer loaded as the trained one."""
    return load_adapter(c, device)


def _shape(c, rows, *, evaluation=False):
    h = (c.evaluation.height or c.sampling.height) if evaluation else c.sampling.height
    w = (c.evaluation.width or c.sampling.width) if evaluation else c.sampling.width
    return rows, LATENT_CHANNELS, latent_frames(c.sampling.frames) - cond_frames(c), h // SPATIAL, w // SPATIAL


def _predict(c, parts, rows, manifest, repeats, device, *, attempt=0, rank=0, evaluation=False):
    """The static packs of ``rows`` once; the closures index them by sample."""
    geo = geometry(c, evaluation=evaluation)
    cfg = parts.adapter.config.cfg_scale is not None
    records = cached_conditioning(rows, manifest, revision=str(c.model.revision), geo=geo, cond_latent_frames=cond_frames(c))
    packs = [row_pack(parts.adapter, record, geo=geo, device=device, cfg=cfg) for record in records]
    for row, pack in zip(rows, packs):
        parts.packs[row.text] = pack   # score_videos finds the conditioning latents of a prompt here
    if repeats < 1:
        raise ValueError("repeats must be positive")

    def condition(indices):
        return Cosmos3Conditioning(tuple(packs[i // repeats] for i in indices.tolist()))

    def predict(state, times, indices):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=c.training.precision == "bf16"):
            return parts.adapter.predict_velocity(state, times, condition(indices.cpu()))

    def full_precision(state, times, indices):
        with torch.autocast(device.type, enabled=False):
            return parts.adapter.predict_velocity(state.float(), times, condition(indices.cpu()))

    def conditional(state, times, indices):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=c.training.precision == "bf16"):
            return parts.adapter.predict_velocity(state, times, condition(indices.cpu()), guided=False)

    def conditional_full_precision(state, times, indices):
        with torch.autocast(device.type, enabled=False):
            return parts.adapter.predict_velocity(state.float(), times, condition(indices.cpu()), guided=False)

    conditional.full_precision = conditional_full_precision
    predict.full_precision = full_precision
    predict.conditional = conditional
    predict.adapter = parts.adapter   # flowrdm.split_guidance: the objective arms the adapter's deferred branches
    return predict


def training_inputs(c, attempt, rank=0):
    """(initial noise of the generated frames, the sampler steps drawn for every sample, None)."""
    generator = torch.Generator(device="cpu").manual_seed((c.seed + 1_000_003 * attempt + 10_007 * rank) % (2**63 - 1))
    rows = c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt
    noise = torch.randn(_shape(c, rows), generator=generator,
                        dtype=torch.bfloat16 if c.training.precision == "bf16" else torch.float32)
    if c.training.timestep_selection != "configured":
        selected = art_training_positions(c.training, (), seed=c.seed, attempt=attempt)
        return noise, torch.tensor(selected, dtype=torch.long).repeat(rows, 1), None
    pool = torch.tensor(c.sampling.options["train_timestep_pool"])
    selected = torch.stack([pool[torch.randperm(len(pool), generator=generator)[:c.sampling.options["train_timestep_count"]]]
                            for _ in range(rows)])
    return noise, selected, None


def _quantize(frames):
    """TCHW float in [-1, 1] -> uint8 TCHW, the quantization of the MP4 encoder."""
    return ((frames.float().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)


def score_videos(c, parts, endpoints, prompts, directory, device, *, evaluation=False, decode_bf16=False):
    """Decode the full video of every sample (conditioning latents and generated latents) and score the generated
    frames after an H.264 round trip. MP4s are written for the evaluation only."""
    from ..models.base import checked_vae_decode
    from ..rewards.physics import roundtrip_mp4

    directory.mkdir(parents=True, exist_ok=False)
    vae = parts.adapter.vae.to(device).eval()
    decode_batch = _opt_int(c, "decode_batch")
    workers = _opt_int(c, "mp4_workers", 0, minimum=0)
    bf16 = (decode_bf16 or _opt_bool(c, "decode_bf16")) and c.training.precision == "bf16"
    trim = trim_frames(c)
    expected = _shape(c, 1, evaluation=evaluation)
    encode = functools.partial(hunyuan.encode_video, fps=c.sampling.fps, ffmpeg=c.model.options["ffmpeg"],
                               ffprobe=c.model.options["ffprobe"])
    roundtrip = functools.partial(roundtrip_mp4, fps=int(round(c.sampling.fps)), crf=18, directory=directory)
    if len(prompts) != len(endpoints):
        raise ValueError("one prompt per sample is required")
    clips, pending, paths = [], [], []
    with torch.no_grad(), ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        for start in range(0, len(endpoints), decode_batch):
            chunk = endpoints[start:start + decode_batch]
            full = torch.cat([parts.adapter.full_latents(parts.packs[prompts[start + i]], chunk[i].to(device))
                              for i in range(len(chunk))])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                raw = parts.adapter.to_vae_latents(full)
                decoded = checked_vae_decode(vae, raw).clamp(-1, 1)
            if decoded.shape != (len(chunk), 3, c.sampling.frames, expected[-2] * SPATIAL, expected[-1] * SPATIAL):
                raise ValueError("Cosmos3 VAE output differs from the configured video geometry")
            for offset in range(len(chunk)):
                video = decoded[offset].permute(1, 0, 2, 3)[trim:]   # the generated frames
                clips.append(_quantize(video).cpu())
                if evaluation:
                    target = directory / f"{start + offset:06d}.mp4"
                    pending.append(pool.submit(encode, video.cpu(), target) if workers else encode(video, target))
                else:
                    paths.append(None)
            del raw, decoded, full
        if evaluation:
            paths = [item.result() if workers else item for item in pending]
        if device.type == "cuda":
            torch.cuda.empty_cache()
        clips = list(pool.map(roundtrip, clips)) if workers else [roundtrip(clip) for clip in clips]
        scores = parts.scorer.to(device).eval().score_frames(clips, list(prompts))
    return paths, scores


def evaluate(c, parts, dataset, step, root, device, *, backend=None):
    return hunyuan.evaluate(c, parts, dataset, step, root, device, backend=sys.modules[__name__])


# ------------------------------------------------------------------------------------- flow-matching term (test time)
class Cosmos3FlowMatching(FlowMatchingTerm):
    """The flow-matching term on stored samples of the base model (generated latent frames (n, 48, T_gen, h, w) in
    bf16), each under the conditioning of the input that it was generated for."""

    def __init__(self, settings, latents, rows, packs, adapter, device, *, bf16=True, seed=0):
        super().__init__(settings, device, seed=seed)
        if latents.ndim != 5 or len(rows) != len(latents) or not len(rows):
            raise ValueError("stored samples: (n, C, T, H, W) latents and n rows")
        self.samples, self.rows, self.packs, self.adapter, self.bf16 = latents, list(rows), packs, adapter, bool(bf16)
        self.count, self.shape = len(self.rows), tuple(latents.shape[1:])

    def latents(self, idx):
        return self.samples[idx].to(self.device, torch.float32)

    def velocity(self, x, sigma, idx):
        conditioning = Cosmos3Conditioning(tuple(self.packs[self.rows[i].sample_id] for i in idx.tolist()))
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            return self.adapter.predict_velocity(x.to(torch.bfloat16 if self.bf16 else torch.float32), sigma, conditioning,
                                                 guided=False)


def create_flow_matching(c, settings, adapter, device, *, rank, world):
    """Rank ``rank`` reads shard ``rank mod shards`` of the stored samples (``settings.path``: manifest.json with
    shards, revision, geometry, cond_latent_frames and the conditioned training manifest; shard-NNN.json with the
    rows; samples-NNN.safetensors with the latents; written by ``video/world_model/sample_cache.py``)."""
    from safetensors.torch import load_file

    root = Path(settings.path)
    manifest = json.loads((root / "manifest.json").read_text())
    shards = manifest.get("shards")
    if type(shards) is not int or shards < 1:
        raise ValueError("the manifest.json of the stored samples needs a positive shards count")
    geo, cond = geometry(c), adapter.config.cond_latent_frames
    if str(manifest.get("revision")) != str(c.model.revision):
        raise ValueError("the stored samples were generated for another model revision")
    stored = manifest.get("geometry", {})
    if any(int(stored.get(k, -1)) != int(geo[k]) for k in ("height", "width", "num_frames")) or int(manifest.get("cond_latent_frames", -1)) != int(cond):
        raise ValueError("the geometry of the stored samples differs from the run's sampling geometry")
    shard = int(rank) % shards
    info = json.loads((root / f"shard-{shard:03d}.json").read_text())
    latents = load_file(str(root / f"samples-{shard:03d}.safetensors"))["latents"]
    rows = [SimpleNamespace(sample_id=r["sample_id"], text=r["prompt"]) for r in info["rows"]]
    # the conditioning of the samples' inputs comes from the conditioned training manifest that the cache names
    conditioned = {}
    for line in open(manifest["manifest"]):
        if line.strip():
            row = json.loads(line)
            conditioned[row["sample_id"]] = SimpleNamespace(sample_id=row["sample_id"], text=row["prompt"],
                                                            metadata=row.get("metadata"))
    missing = sorted({row.sample_id for row in rows} - set(conditioned))
    if missing:
        raise ValueError(f"stored samples without a row of the conditioned manifest: {missing[:3]} ({len(missing)})")
    for row in rows:
        if row.text != conditioned[row.sample_id].text:
            raise ValueError(f"the prompt of a stored sample differs from the conditioned manifest: {row.sample_id}")
    inputs = [conditioned[sample_id] for sample_id in sorted({row.sample_id for row in rows})]
    records = cached_conditioning(inputs, manifest["manifest"], revision=c.model.revision, geo=geo, cond_latent_frames=cond)
    packs = {record["sample_id"]: row_pack(adapter, record, geo=geo, device=device, cfg=False) for record in records}
    return Cosmos3FlowMatching(settings, latents, rows, packs, adapter, device, bf16=c.training.precision == "bf16", seed=c.seed)


# ---------------------------------------------------------------------------------------- export for other inference
def export_transformer(model, snapshot, target, *, shard_bytes=5 * 2**30):
    """The full weights of an FSDP-wrapped transformer -> ``target``/transformer as bf16 safetensors shards with the
    snapshot's transformer config; the other components of the snapshot are linked, so ``target`` loads as a diffusers
    model directory. A collective: every rank calls, rank 0 writes."""
    import torch.distributed as dist
    from safetensors.torch import save_file
    from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

    rank = dist.get_rank() if dist.is_initialized() else 0
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        state = model.state_dict()
    if rank != 0:
        return None
    target = Path(target)
    out = target / "transformer"
    out.mkdir(parents=True, exist_ok=False)
    clean = {}
    for key in list(state):   # each single-precision tensor is released as its bf16 copy is made
        value = state.pop(key)
        name = key.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
        clean[name] = value.detach().to(torch.bfloat16).contiguous()
        del value
    del state
    reference = json.loads((Path(snapshot) / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    if set(clean) != set(reference):
        raise ValueError(f"exported parameter names differ from the snapshot: {sorted(set(clean) ^ set(reference))[:5]}")
    shards, current, size = [], {}, 0
    for name in sorted(clean):
        n = clean[name].numel() * 2
        if current and size + n > shard_bytes:
            shards.append(current)
            current, size = {}, 0
        current[name] = clean[name]
        size += n
    if current:
        shards.append(current)
    weight_map = {}
    for i, shard in enumerate(shards):
        file = f"diffusion_pytorch_model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(out / file), metadata={"format": "pt"})
        weight_map.update({name: file for name in shard})
    (out / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": sum(v.numel() * 2 for v in clean.values())}, "weight_map": weight_map}, indent=1))
    (out / "config.json").write_bytes((Path(snapshot) / "transformer" / "config.json").read_bytes())
    for entry in Path(snapshot).iterdir():
        if entry.name != "transformer" and not (target / entry.name).exists():
            (target / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    return str(target)


def on_checkpoint(session, c, parts, model, step, root):
    """After every FSDP checkpoint: the transformer as a model directory for the benchmark's inference."""
    target = Path(root) / "export" / f"step-{step:09d}"
    if session.identity.rank == 0 and target.exists():
        raise FileExistsError(target)
    export_transformer(model, str(c.model.checkpoint), target)


def run(c, *, resume=None, backend=None, resume_rewind=False, evaluate_only=False):
    return hunyuan.run(c, resume=resume, backend=sys.modules[__name__], resume_rewind=resume_rewind,
                       evaluate_only=evaluate_only)
