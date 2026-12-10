"""Wan2.2-TI2V-5B assets: Diffusers components, cached umT5 conditioning, the conditioning job.

The Diffusers snapshot (Wan-AI/Wan2.2-TI2V-5B-Diffusers) is loaded from a local directory; ``model.revision`` is the
snapshot identity that every conditioning file records. Conditioning is the pipeline's umT5-xxl encoding (at most 512
tokens; the states of the valid tokens are stored in bf16 per prompt and zero-padded to 512 on load). The negative
prompt of the Wan release is encoded once per output directory (``negative.safetensors``) for classifier-free
guidance.

    python -m visual_rl.models.wan22_assets --manifest prompts.jsonl --sha256 <sha256> --model-root <snapshot> \
        --revision <revision> --output <directory>
"""

import hashlib
import json
from pathlib import Path

import torch

from .finetune import FineTuneConfig, prepare_policy
from ..evaluation.manifest import file_sha256
from .wan22 import Wan22Adapter, Wan22Config

CONDITIONING_KEY = "wan22_conditioning"
NEGATIVE_FILE = "negative.safetensors"
MAX_TOKENS = 512
TEXT_DIM = 4096
# the negative prompt of the Wan release
WAN_NEGATIVE_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
                       "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
                       "三条腿，背景人很多，倒着走")


def prompt_sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def cfg_scale_of(options):
    """model.options.cfg_scale -> the adapter's cfg_scale (None / <= 1 = conditional velocity alone)."""
    value = options.get("cfg_scale")
    if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) <= 1.0):
        return None
    return float(value)


def patch_fsdp_dtype_lookup():
    """diffusers' WanTimeTextImageEmbedding.forward reads ``next(iter(self.time_embedder.parameters())).dtype``. Under
    FSDP without use_orig_params the parameters of the inner modules are de-registered (the views of the flat parameter
    are plain attributes), so the iterator is empty and the forward raises StopIteration. The patch takes the dtype from
    the embedder's first linear weight and leaves the rest of the forward unchanged. Idempotent."""
    from diffusers.models.transformers import transformer_wan as tw

    cls = tw.WanTimeTextImageEmbedding
    if getattr(cls, "_fsdp_dtype_patch", False):
        return
    original = cls.forward

    def forward(self, timestep, encoder_hidden_states, encoder_hidden_states_image=None, timestep_seq_len=None):
        timestep = self.timesteps_proj(timestep)
        if timestep_seq_len is not None:
            timestep = timestep.unflatten(0, (-1, timestep_seq_len))
        weight = getattr(getattr(self.time_embedder, "linear_1", None), "weight", None)
        time_embedder_dtype = weight.dtype if weight is not None else next(iter(self.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
        timestep_proj = self.time_proj(self.act_fn(temb))
        encoder_hidden_states = self.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)
        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image

    forward._original = original
    cls.forward = forward
    cls._fsdp_dtype_patch = True


def fp32_stream(transformer, *, embedder=True):
    """The precision of the Wan release's own code under bf16 autocast (``model.options.fp32_stream``). That code keeps
    the token stream between the blocks, the timestep embedding and every modulation in single precision and runs only
    the attention and MLP internals in bf16. The diffusers blocks compute those sums in single precision too but cast
    the result back to the dtype of the stream, which under autocast is the bf16 that the patch embedding returns. Two
    hooks restore the release's arithmetic: the output of the patch embedding is cast to single precision (every block
    then keeps the stream there), and with ``embedder`` the condition embedder (timestep MLP, text projection) runs
    with autocast off. Idempotent."""
    if getattr(transformer, "_fp32_stream", False):
        return transformer
    transformer.patch_embedding.register_forward_hook(lambda module, inputs, output: output.float())
    if embedder:
        module = transformer.condition_embedder
        original = module.forward

        def forward(timestep, encoder_hidden_states, *args, **kwargs):
            with torch.autocast(encoder_hidden_states.device.type, enabled=False):
                return original(timestep, encoder_hidden_states.float(), *args, **kwargs)

        module.forward = forward
    transformer._fp32_stream = True
    return transformer


def load_adapter(c, device):
    from diffusers import AutoencoderKLWan, WanTransformer3DModel

    patch_fsdp_dtype_lookup()
    common = dict(local_files_only=True, torch_dtype=torch.float32)
    transformer = WanTransformer3DModel.from_pretrained(c.model.checkpoint, subfolder="transformer", **common)
    if c.model.options.get("fp32_stream", False):
        fp32_stream(transformer)
    if c.model.options["gradient_checkpointing"] and c.runtime.distributed != "fsdp":
        transformer.enable_gradient_checkpointing()   # under FSDP wrap_video_policy sets activation checkpointing
    transformer = prepare_policy(transformer, FineTuneConfig(**c.model.options["finetune"]))
    vae = AutoencoderKLWan.from_pretrained(c.model.checkpoint, subfolder="vae", **common)
    config = Wan22Config(latents_mean=vae.config.latents_mean, latents_std=vae.config.latents_std,
                         temporal_compression=int(vae.config.scale_factor_temporal),
                         spatial_compression=int(vae.config.scale_factor_spatial), cfg_scale=cfg_scale_of(c.model.options))
    adapter = Wan22Adapter(transformer, vae, config).eval()
    if c.runtime.distributed != "fsdp":
        adapter.transformer.to(device)
    return adapter


def _pad(embed):
    if embed.ndim != 2 or embed.shape[1] != TEXT_DIM or not 1 <= embed.shape[0] <= MAX_TOKENS:
        raise ValueError("Wan2.2 conditioning must be (tokens <= 512, 4096)")
    if not embed.is_floating_point() or not torch.isfinite(embed.float()).all():
        raise ValueError("Wan2.2 conditioning must be finite floating point")
    if embed.shape[0] == MAX_TOKENS:
        return embed
    return torch.cat([embed, embed.new_zeros(MAX_TOKENS - embed.shape[0], embed.shape[1])])


def _read(path, *, prompt, revision):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as tensors:
        metadata = tensors.metadata() or {}
        if (metadata.get("prompt_sha256") != prompt_sha256(prompt) or metadata.get("model_revision") != str(revision)
                or set(tensors.keys()) != {"prompt_embeds"}):
            raise ValueError(f"conditioning prompt / model identity differs: {path.name}")
        return _pad(tensors.get_tensor("prompt_embeds"))


def cached_conditioning(rows, manifest, *, revision):
    """(B, 512, 4096) umT5 states of ``rows`` from the files the manifest names (hash-checked), stored dtype (bf16)."""
    embeds = []
    for row in rows:
        entry = (row.metadata or {}).get(CONDITIONING_KEY)
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError("prepare Wan2.2 conditioning before training")
        path = Path(manifest).resolve().parent / entry["path"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"conditioning hash differs: {row.sample_id}")
        embeds.append(_read(path, prompt=row.text, revision=revision))
    return torch.stack(embeds)


def cached_negative(manifest, *, revision):
    """(512, 4096) states of the release's negative prompt, stored next to the manifest."""
    return _read(Path(manifest).resolve().parent / NEGATIVE_FILE, prompt=WAN_NEGATIVE_PROMPT, revision=revision)


def encode_prompts(encoder, tokenizer, prompts, device):
    """The Wan pipeline's text encoding: clean, tokenize to 512 with a mask, keep the states of the valid tokens (bf16,
    CPU)."""
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean

    cleaned = [prompt_clean(p) for p in prompts]
    inputs = tokenizer(cleaned, padding="max_length", max_length=MAX_TOKENS, truncation=True, add_special_tokens=True,
                       return_attention_mask=True, return_tensors="pt")
    ids, mask = inputs.input_ids.to(device), inputs.attention_mask.to(device)
    with torch.no_grad():
        hidden = encoder(ids, mask).last_hidden_state
    lengths = mask.gt(0).sum(dim=1).tolist()
    return [hidden[i, :n].to(torch.bfloat16).contiguous().cpu() for i, n in enumerate(lengths)]


def prepare_conditioning(dataset, *, source_manifest, model_root, revision, output, device="cuda", batch=16):
    """Write <output>/conditioning-NNNNNN.safetensors, negative.safetensors and the manifest prompts.jsonl."""
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, UMT5EncoderModel

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    model_root = str(Path(model_root).resolve(strict=True))
    tokenizer = AutoTokenizer.from_pretrained(model_root, subfolder="tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(model_root, subfolder="text_encoder", torch_dtype=torch.bfloat16,
                                               local_files_only=True).to(device).requires_grad_(False).eval()

    def write(path, embed, text):
        save_file({"prompt_embeds": embed}, str(path),
                  metadata={"prompt_sha256": prompt_sha256(text), "model_revision": str(revision), "tokens": str(embed.shape[0])})

    records = []
    for first in range(0, len(dataset.rows), batch):
        rows = dataset.rows[first:first + batch]
        embeds = encode_prompts(encoder, tokenizer, [row.text for row in rows], device)
        for offset, (row, embed) in enumerate(zip(rows, embeds)):
            path = output / f"conditioning-{first + offset:06d}.safetensors"
            write(path, embed, row.text)
            records.append({"sample_id": row.sample_id, "prompt": row.text,
                            "metadata": {**(row.metadata or {}), CONDITIONING_KEY: {"path": path.name, "sha256": file_sha256(path)}}})
    write(output / NEGATIVE_FILE, encode_prompts(encoder, tokenizer, [WAN_NEGATIVE_PROMPT], device)[0], WAN_NEGATIVE_PROMPT)
    manifest = output / "prompts.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in records))
    return {"manifest": str(manifest), "sha256": file_sha256(manifest), "source_manifest": str(source_manifest),
            "rows": len(records), "model_revision": str(revision)}


def main():
    import argparse

    from ..data import PromptDataset

    parser = argparse.ArgumentParser(description="Prepare Wan2.2 umT5 text conditioning")
    for option in ("manifest", "sha256", "model-root", "revision", "output"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=16, help="prompts per encoder forward")
    args = parser.parse_args()
    dataset = PromptDataset.load(args.manifest, expected_sha256=args.sha256, task="t2v")
    print(json.dumps(prepare_conditioning(dataset, source_manifest=args.manifest, model_root=args.model_root,
        revision=args.revision, output=args.output, device=args.device, batch=args.batch), sort_keys=True))


if __name__ == "__main__":
    main()
