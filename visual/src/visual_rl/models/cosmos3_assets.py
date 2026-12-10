"""Cosmos3 assets: diffusers components, cached video-to-video conditioning, the conditioning job.

The diffusers snapshot of nvidia/Cosmos3-Nano or nvidia/Cosmos3-Super (transformer, the Wan2.2 VAE, text tokenizer,
scheduler) is loaded from a local directory; ``model.revision`` is the snapshot identity that every conditioning file
records. The conditioning of an input (``prepare_conditioning``) is its prompt and the snapshot's negative prompt,
tokenized with the pipeline's templates at the training geometry, and the clean latents of the input video (the VAE
encoding of its last 1 + 4 (T_cond - 1) frames), stored per input as ``conditioning-NNNNNN.safetensors`` next to the
manifest.

    python -m visual_rl.models.cosmos3_assets --manifest clips.jsonl --sha256 <sha256> --model-root <snapshot> \\
        --revision <revision> --output <directory> --num-frames 117 --cond-latent-frames 6

Every row of the source manifest names its input video in ``metadata.clip``: ``{path, sha256}``, the path relative to
the manifest.
"""

import hashlib
import json
from pathlib import Path

import torch

from ..evaluation.manifest import file_sha256
from .cosmos3 import LATENT_CHANNELS, SPATIAL, TEMPORAL, Cosmos3Adapter, Cosmos3Config, Cosmos3Packer, Cosmos3RowPack
from .finetune import FineTuneConfig, prepare_policy

CONDITIONING_KEY = "cosmos3_conditioning"
CLIP_KEY = "clip"
NEGATIVE_FILE = "assets/negative_prompt.json"   # inside the snapshot


def prompt_sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def cfg_scale_of(options):
    """model.options.cfg_scale -> the adapter's cfg_scale (None or <= 1: the conditional velocity alone)."""
    value = options.get("cfg_scale")
    if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) <= 1.0):
        return None
    return float(value)


def negative_prompt(model_root):
    """The negative prompt of the snapshot, serialized as its JSON object."""
    return json.dumps(json.load(open(Path(model_root) / NEGATIVE_FILE)))


def geometry(c, *, evaluation=False):
    h = (c.evaluation.height or c.sampling.height) if evaluation else c.sampling.height
    w = (c.evaluation.width or c.sampling.width) if evaluation else c.sampling.width
    return dict(height=int(h), width=int(w), num_frames=int(c.sampling.frames), fps=float(c.sampling.fps))


def latent_frames(num_frames):
    return (int(num_frames) - 1) // TEMPORAL + 1


def read_frames(path):
    """Video -> list of RGB PIL frames."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        return [frame.to_image().convert("RGB") for frame in container.decode(stream)]


def patch_fsdp_dtype_lookup(transformer):
    """``Cosmos3OmniTransformer.forward`` reads ``next(self.time_embedder.parameters()).dtype``. Under FSDP without
    use_orig_params the parameters of the embedder are de-registered, the iterator is empty and the forward raises
    StopIteration. The embedder gets a subclass whose ``parameters()`` falls back to its ``linear_1.weight`` when the
    registry is empty; nothing else of the module changes. Idempotent."""
    embedder = transformer.time_embedder
    base = type(embedder)
    if getattr(base, "_fsdp_dtype_patch", False):
        return

    class _Patched(base):
        _fsdp_dtype_patch = True

        def parameters(self, recurse=True):
            found = False
            for parameter in super().parameters(recurse):
                found = True
                yield parameter
            if not found:
                weight = getattr(getattr(self, "linear_1", None), "weight", None)
                if weight is not None:
                    yield weight

    _Patched.__name__, _Patched.__qualname__, _Patched.__module__ = base.__name__, base.__qualname__, base.__module__
    embedder.__class__ = _Patched


def load_pipeline(model_root, transformer, vae):
    """The pipeline as the helper object of the packer (the snapshot's tokenizer and scheduler, no safety checker)."""
    from diffusers import Cosmos3OmniPipeline

    return Cosmos3OmniPipeline.from_pretrained(str(model_root), transformer=transformer, vae=vae,
                                               enable_safety_checker=False, local_files_only=True)


def load_adapter(c, device):
    """The transformer (bf16 snapshot -> single-precision masters, as every video adapter), the single-precision VAE
    and the packer. Under FSDP the transformer stays on the CPU for the wrapper, unless ``masters_on_device``: the
    bf16 snapshot then moves to the GPU first and is cast there, because the single-precision masters of the four
    ranks of a node do not fit the node's memory together for Cosmos3-Super."""
    from diffusers import AutoencoderKLWan, Cosmos3OmniTransformer

    root = str(c.model.checkpoint)
    transformer = Cosmos3OmniTransformer.from_pretrained(root, subfolder="transformer", torch_dtype=torch.bfloat16,
                                                         local_files_only=True)
    patch_fsdp_dtype_lookup(transformer)
    if c.model.options["gradient_checkpointing"] and c.runtime.distributed != "fsdp":
        transformer.enable_gradient_checkpointing()   # under FSDP wrap_video_policy sets activation checkpointing
    if c.model.options.get("masters_on_device", False) and torch.device(device).type == "cuda":
        transformer.to(device)
    transformer = prepare_policy(transformer, FineTuneConfig(**c.model.options["finetune"]))
    vae = AutoencoderKLWan.from_pretrained(root, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    config = Cosmos3Config(latents_mean=vae.config.latents_mean, latents_std=vae.config.latents_std,
                           temporal_compression=int(vae.config.scale_factor_temporal),
                           spatial_compression=int(vae.config.scale_factor_spatial),
                           cfg_scale=cfg_scale_of(c.model.options),
                           cond_latent_frames=int(c.model.options.get("cond_latent_frames", 18)))
    adapter = Cosmos3Adapter(transformer, vae, Cosmos3Packer(load_pipeline(root, transformer, vae)), config).eval()
    if c.runtime.distributed != "fsdp":
        adapter.transformer.to(device)
    return adapter


# ------------------------------------------------------------------------------------------------------ conditioning
def _record_metadata(row, *, revision, geo, cond_latent_frames, fps_vision, negative):
    return {"sample_id": row.sample_id, "prompt_sha256": prompt_sha256(row.text), "negative_sha256": prompt_sha256(negative),
            "model_revision": str(revision), "height": str(geo["height"]), "width": str(geo["width"]),
            "num_frames": str(geo["num_frames"]), "fps": repr(float(geo["fps"])), "fps_vision": repr(float(fps_vision)),
            "cond_latent_frames": str(cond_latent_frames)}


def _read(path, *, row, revision, geo, cond_latent_frames):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as tensors:
        meta = tensors.metadata() or {}
        expected = {"sample_id": row.sample_id, "prompt_sha256": prompt_sha256(row.text), "model_revision": str(revision),
                    "height": str(geo["height"]), "width": str(geo["width"]), "num_frames": str(geo["num_frames"]),
                    "cond_latent_frames": str(cond_latent_frames)}
        if any(meta.get(key) != value for key, value in expected.items()) or set(tensors.keys()) != {"cond_ids", "uncond_ids", "cond_latents"}:
            raise ValueError(f"conditioning identity or geometry differs: {path.name}")
        latents = tensors.get_tensor("cond_latents")
        t = latent_frames(geo["num_frames"])
        if latents.shape != (LATENT_CHANNELS, cond_latent_frames, geo["height"] // SPATIAL, geo["width"] // SPATIAL) or cond_latent_frames >= t:
            raise ValueError(f"conditioning latents geometry differs: {path.name}")
        if not torch.isfinite(latents.float()).all():
            raise ValueError("conditioning latents must be finite")
        return {"sample_id": row.sample_id, "prompt": row.text, "cond_ids": tensors.get_tensor("cond_ids").tolist(),
                "uncond_ids": tensors.get_tensor("uncond_ids").tolist(), "cond_latents": latents,
                "fps_vision": float(meta["fps_vision"])}


def cached_conditioning(rows, manifest, *, revision, geo, cond_latent_frames):
    """The conditioning records of ``rows`` from the files that the manifest names (hash-checked)."""
    records = []
    for row in rows:
        entry = (row.metadata or {}).get(CONDITIONING_KEY)
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError("prepare Cosmos3 conditioning before training")
        path = Path(manifest).resolve().parent / entry["path"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"conditioning hash differs: {row.sample_id}")
        records.append(_read(path, row=row, revision=revision, geo=geo, cond_latent_frames=cond_latent_frames))
    return records


def row_pack(adapter: Cosmos3Adapter, record, *, geo, device, cfg):
    """Record -> Cosmos3RowPack at the geometry on the device (the unconditional pack only with guidance)."""
    config = adapter.config
    shape = (LATENT_CHANNELS, latent_frames(geo["num_frames"]), geo["height"] // SPATIAL, geo["width"] // SPATIAL)

    def build(ids):
        return adapter.packer.static_pack(ids, latent_shape=shape, fps_vision=record["fps_vision"],
                                          cond_latent_frames=config.cond_latent_frames, device=device)

    return Cosmos3RowPack(record["sample_id"], record["cond_latents"].to(device, torch.float32), build(record["cond_ids"]),
                          build(record["uncond_ids"]) if cfg else None)


def prepare_conditioning(dataset, *, source_manifest, model_root, revision, output, geo, cond_latent_frames=18, device="cuda"):
    """Write <output>/conditioning-NNNNNN.safetensors and the manifest prompts.jsonl, whose rows carry the entry."""
    from diffusers import AutoencoderKLWan, Cosmos3OmniTransformer
    from safetensors.torch import save_file

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    model_root = Path(model_root).resolve(strict=True)
    source_dir = Path(source_manifest).resolve().parent
    # the packer needs the config of the transformer and the VAE only; the bf16 weights stay on the CPU
    transformer = Cosmos3OmniTransformer.from_pretrained(str(model_root), subfolder="transformer", torch_dtype=torch.bfloat16,
                                                         local_files_only=True)
    vae = AutoencoderKLWan.from_pretrained(str(model_root), subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(device)
    packer = Cosmos3Packer(load_pipeline(model_root, transformer, vae))
    negative = negative_prompt(model_root)
    records = []
    for index, row in enumerate(dataset.rows):
        clip = (row.metadata or {}).get(CLIP_KEY)
        if not isinstance(clip, dict) or set(clip) != {"path", "sha256"}:
            raise ValueError(f"row {row.sample_id} needs metadata.clip {{path, sha256}}")
        clip_path = source_dir / clip["path"]
        if file_sha256(clip_path) != clip["sha256"]:
            raise ValueError(f"input video hash differs: {row.sample_id}")
        cond_ids, uncond_ids = packer.tokenize(row.text, negative, num_frames=geo["num_frames"], height=geo["height"],
                                               width=geo["width"], fps=geo["fps"])
        latents, fps_vision = packer.encode_conditioning(read_frames(clip_path), num_frames=geo["num_frames"],
                                                         height=geo["height"], width=geo["width"], fps=geo["fps"],
                                                         cond_latent_frames=cond_latent_frames, device=device)
        path = output / f"conditioning-{index:06d}.safetensors"
        save_file({"cond_ids": torch.tensor(cond_ids, dtype=torch.int64), "uncond_ids": torch.tensor(uncond_ids, dtype=torch.int64),
                   "cond_latents": latents.to(torch.bfloat16).contiguous()}, str(path),
                  metadata=_record_metadata(row, revision=revision, geo=geo, cond_latent_frames=cond_latent_frames,
                                            fps_vision=fps_vision, negative=negative))
        records.append({"sample_id": row.sample_id, "prompt": row.text,
                        "metadata": {**(row.metadata or {}), CONDITIONING_KEY: {"path": path.name, "sha256": file_sha256(path)}}})
    manifest = output / "prompts.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in records))
    return {"manifest": str(manifest), "sha256": file_sha256(manifest), "source_manifest": str(source_manifest),
            "rows": len(records), "model_revision": str(revision), "geometry": geo, "cond_latent_frames": cond_latent_frames}


def main():
    import argparse

    from ..data import PromptDataset

    parser = argparse.ArgumentParser(description="Prepare Cosmos3 video-to-video conditioning (token ids and clean latents)")
    for option in ("manifest", "sha256", "model-root", "revision", "output"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--num-frames", type=int, default=189)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--cond-latent-frames", type=int, default=18)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    dataset = PromptDataset.load(args.manifest, expected_sha256=args.sha256, task="t2v")
    geo = dict(height=args.height, width=args.width, num_frames=args.num_frames, fps=args.fps)
    print(json.dumps(prepare_conditioning(dataset, source_manifest=args.manifest, model_root=args.model_root,
                                          revision=args.revision, output=args.output, geo=geo,
                                          cond_latent_frames=args.cond_latent_frames, device=args.device), sort_keys=True))


if __name__ == "__main__":
    main()
