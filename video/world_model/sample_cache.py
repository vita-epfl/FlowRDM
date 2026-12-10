"""Stored samples of the base model for the flow-matching term of the test-time runs.

Input: the latents that ``generate_diffusers.py --save-latents`` keeps (``<run>/latents/<sample_id>.safetensors``, the
full normalized latents ``(1, 48, T, H / 16, W / 16)`` of a continuation), one run per sampling seed.

    python sample_cache.py --runs <run seed 0> <run seed 1> <run seed 2> <run seed 3> \
        --manifest <conditioned prompts.jsonl> --revision <model revision> --out <dir> [--shards 32]

Output (read by ``visual_rl.backends.cosmos3.create_flow_matching``): ``manifest.json`` (shards, count, revision, the
conditioned manifest, geometry, cond_latent_frames, sampler), ``shard-NNN.json`` (rows: sample_id, prompt, index,
source) and ``samples-NNN.safetensors`` with ``latents`` ``(n, 48, T_gen, h, w)`` in bf16: the generated latent frames,
without the clean frames of the input. Sample ``i`` goes to shard ``i mod shards``; a training rank reads the shard
``rank mod shards``. Every sample's ``sample_id`` must be a row of ``--manifest``, whose conditioning the term uses.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SAMPLER_KEYS = ("steps", "guidance", "shift", "height", "width", "num_frames", "cond_latents")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--manifest", required=True, help="the conditioned training manifest")
    parser.add_argument("--out", required=True)
    parser.add_argument("--revision", required=True, help="revision of the model snapshot (model.revision of the recipe)")
    parser.add_argument("--shards", type=int, default=32)
    parser.add_argument("--cond-latent-frames", type=int, default=18)
    args = parser.parse_args()
    prompts = {}
    for line in open(args.manifest):
        if line.strip():
            row = json.loads(line)
            prompts[row["sample_id"]] = row["prompt"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    samples, reference = [], None
    for run in args.runs:
        files = sorted(Path(run, "latents").glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no latents in {run}")
        for file in files:
            if file.stem not in prompts:
                raise KeyError(f"{file.stem} is not a row of {args.manifest}")
            with safe_open(str(file), framework="pt", device="cpu") as handle:
                meta = handle.metadata()
                latents = handle.get_tensor("latents")
            key = {name: meta[name] for name in SAMPLER_KEYS}
            if reference is None:
                reference = key
            elif key != reference:
                raise ValueError(f"{file}: sampler or geometry differs from the first sample: {key} vs {reference}")
            if int(meta["cond_latents"]) != args.cond_latent_frames:
                raise ValueError("cond_latents of the run differs from --cond-latent-frames")
            if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[1] != 48:
                raise ValueError(f"{file}: unexpected latent shape {tuple(latents.shape)}")
            samples.append({"sample_id": file.stem, "prompt": prompts[file.stem],
                            "source": f"{Path(run).name}:seed{meta['seed']}",
                            "latents": latents[0, :, args.cond_latent_frames:].to(torch.bfloat16).contiguous()})
    shape = tuple(samples[0]["latents"].shape)
    if any(tuple(sample["latents"].shape) != shape for sample in samples):
        raise ValueError("the samples differ in shape")
    for shard in range(args.shards):
        mine = samples[shard::args.shards]
        if not mine:
            raise ValueError("more shards than samples")
        save_file({"latents": torch.stack([sample["latents"] for sample in mine])},
                  str(out / f"samples-{shard:03d}.safetensors"), metadata={"shape": str(list(shape)), "count": str(len(mine))})
        (out / f"shard-{shard:03d}.json").write_text(json.dumps({
            "shard": shard, "count": len(mine), "revision": args.revision,
            "rows": [{"sample_id": sample["sample_id"], "prompt": sample["prompt"], "index": shard + i * args.shards,
                      "source": sample["source"]} for i, sample in enumerate(mine)]}))
    manifest = {"shards": args.shards, "count": len(samples), "revision": args.revision,
                "manifest": str(Path(args.manifest).resolve()),
                "geometry": {"height": int(reference["height"]), "width": int(reference["width"]),
                             "num_frames": int(reference["num_frames"]), "fps": 24.0},
                "cond_latent_frames": args.cond_latent_frames, "latent_shape": list(shape), "source_runs": args.runs,
                "sampler": {"name": "unipc", "steps": int(reference["steps"]), "guidance": float(reference["guidance"]),
                            "shift": float(reference["shift"])}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
