#!/usr/bin/env python3
"""Images from a released FlowRDM adapter, or from the base model, with the sampler of the paper's evaluations.

    python scripts/flowrdm/generate.py --weights weights/sd3_multireward_flowrdm --prompt "a photo of two pizzas" --output samples/flowrdm
    python scripts/flowrdm/generate.py --model sd3 --prompt "a photo of two pizzas" --output samples/base        # the base model

The adapter (a folder with adapter_config.json and adapter_model.safetensors, see scripts/flowrdm/weights.py) is attached
to the transformer of its base model with PEFT, and the images come from the diffusers pipeline of that model with the
settings of the evaluations: 512 x 512, T5 length 128, and
    SD3.5-Medium   40 steps, guidance scale 1 (no classifier-free guidance), float16
    FLUX.1-dev     28 steps, guidance scale 3.5 (the embedded guidance of the model), bfloat16
Image i of the call uses noise seeded with --seed + i, so base model and adapter get the same noise for the same prompt.
The numbers of the paper come from the evaluation of the trainer (scripts/flowrdm/evaluate.sh), whose sampler has the same
settings; the two do not draw the noise in the same way, so their images differ.

The base model is --base, else the environment variable SD3_MODEL / FLUX_MODEL (a snapshot directory, as in the env file
of the launchers), else the Hugging Face repository at the revision the adapters were trained on. Needs torch, diffusers
and peft; the base models are gated on Hugging Face (`hf auth login`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

FAMILIES = {
    "sd3": {"transformer": "SD3Transformer2DModel", "pipeline": "StableDiffusion3Pipeline", "env": "SD3_MODEL",
            "repository": "stabilityai/stable-diffusion-3.5-medium", "revision": "b940f670f0eda2d07fbb75229e779da1ad11eb80",
            "steps": 40, "guidance_scale": 1.0, "dtype": "float16"},
    "flux": {"transformer": "FluxTransformer2DModel", "pipeline": "FluxPipeline", "env": "FLUX_MODEL",
             "repository": "black-forest-labs/FLUX.1-dev", "revision": "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21",
             "steps": 28, "guidance_scale": 3.5, "dtype": "bfloat16"},
}
SIZE, MAX_SEQUENCE_LENGTH = 512, 128


def family_of(weights, model=None):
    """sd3 or flux: from the base class that the adapter's config records, which must agree with --model when given."""
    if weights is None:
        if model is None:
            raise SystemExit("generate: pass --weights, or --model sd3 | flux for the base model")
        return model
    try:
        config = json.loads((Path(weights) / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"generate: {weights} is not an adapter folder: {exc}") from exc
    recorded = (config.get("auto_mapping") or {}).get("base_model_class")
    found = next((name for name, family in FAMILIES.items() if family["transformer"] == recorded), None)
    if found is None and model is None:
        raise SystemExit(f"generate: the adapter records the base class {recorded!r}; pass --model sd3 | flux")
    if found is not None and model is not None and found != model:
        raise SystemExit(f"generate: the adapter is of {found}, --model says {model}")
    return found or model


def read_prompts(prompts, file):
    rows = list(prompts or ())
    if file:
        for line in Path(file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if file.endswith(".jsonl"):
                line = json.loads(line)["prompt"]
            rows.append(line)
    if not rows:
        raise SystemExit("generate: pass --prompt (repeatable) or --prompts FILE (one prompt per line, or JSON lines with 'prompt')")
    return rows


def load_pipeline(family, base, revision, weights, dtype, device):
    """The diffusers pipeline of the base model; with `weights`, its transformer carries the adapter."""
    import diffusers
    import torch

    transformer = getattr(diffusers, family["transformer"]).from_pretrained(
        base, subfolder="transformer", revision=revision, torch_dtype=getattr(torch, dtype))
    if weights is not None:
        from peft import PeftModel

        # attached, not merged: the LoRA tensors stay in float32 next to the half-precision base weights, as in training
        transformer = PeftModel.from_pretrained(transformer, str(weights))
    pipeline = getattr(diffusers, family["pipeline"]).from_pretrained(
        base, revision=revision, transformer=transformer.eval(), torch_dtype=getattr(torch, dtype))
    pipeline.set_progress_bar_config(disable=True)
    return pipeline.to(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", help="adapter folder; omit for the base model")
    parser.add_argument("--model", choices=sorted(FAMILIES), help="base model family (read from the adapter when --weights is given)")
    parser.add_argument("--base", help="base model: a snapshot directory or a Hugging Face repository")
    parser.add_argument("--prompt", action="append", help="a prompt; repeat for more")
    parser.add_argument("--prompts", help="file of prompts: one per line, or JSON lines with a 'prompt' field")
    parser.add_argument("--samples", type=int, default=1, help="images per prompt")
    parser.add_argument("--output", required=True, help="directory for <row>.png and generation.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, help="sampler steps (default: 40 for SD3.5-Medium, 28 for FLUX.1-dev)")
    parser.add_argument("--guidance-scale", type=float, help="default: 1 for SD3.5-Medium, 3.5 for FLUX.1-dev")
    parser.add_argument("--height", type=int, default=SIZE)
    parser.add_argument("--width", type=int, default=SIZE)
    parser.add_argument("--max-sequence-length", type=int, default=MAX_SEQUENCE_LENGTH, help="T5 tokens")
    parser.add_argument("--batch", type=int, default=4, help="images per pipeline call")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), help="default: the family's on cuda, float32 on cpu")
    args = parser.parse_args(argv)
    if args.samples < 1 or args.batch < 1:
        parser.error("need samples >= 1 and batch >= 1")
    name = family_of(args.weights, args.model)
    family = FAMILIES[name]
    prompts = read_prompts(args.prompt, args.prompts)
    base = args.base or os.environ.get(family["env"]) or family["repository"]
    revision = None if Path(base).is_dir() else family["revision"]
    dtype = args.dtype or (family["dtype"] if args.device.startswith("cuda") else "float32")
    steps = args.steps or family["steps"]
    guidance = family["guidance_scale"] if args.guidance_scale is None else args.guidance_scale

    import torch

    pipeline = load_pipeline(family, base, revision, args.weights, dtype, args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [(prompt, sample) for prompt in prompts for sample in range(args.samples)]
    records = []
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start + args.batch]
        generators = [torch.Generator(device=args.device).manual_seed(args.seed + start + i) for i in range(len(batch))]
        with torch.no_grad():
            images = pipeline(prompt=[prompt for prompt, _ in batch], height=args.height, width=args.width,
                              num_inference_steps=steps, guidance_scale=guidance, generator=generators,
                              max_sequence_length=args.max_sequence_length).images
        for i, ((prompt, sample), image) in enumerate(zip(batch, images)):
            file = f"{start + i:05d}.png"
            image.save(output / file)
            records.append({"file": file, "prompt": prompt, "sample": sample, "seed": args.seed + start + i})
    record = {"model": name, "base": base, "base_revision": revision,  # None: a local snapshot directory
              "weights": str(Path(args.weights).resolve()) if args.weights else None, "steps": steps, "guidance_scale": guidance,
              "height": args.height, "width": args.width, "max_sequence_length": args.max_sequence_length, "dtype": dtype,
              "images": records}
    (output / "generation.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"{len(records)} images of {name}{' with ' + Path(args.weights).name if args.weights else ' (base model)'} in {output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
