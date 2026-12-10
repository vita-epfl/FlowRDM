"""Input files of the inference code released with Cosmos3 (``python -m cosmos_framework.scripts.inference``,
cosmos-framework at commit e40831f) for the Physics-IQ items, with the settings of the benchmark's Cosmos3 entries.

One JSON row per item: video-to-video at 1280 x 720 and 24 fps, 189 frames, conditioned on 18 latent frames (the last
69 frames of the 72-frame conditioning clip), UniPC with 50 steps, guidance 3 at every step, shift 4.75. The prompt is
the upsampled JSON prompt of ``descriptions.csv``, passed as it is: the framework writes duration, fps and resolution
into it and builds the negative prompt itself.

    python released_inputs.py --descriptions <descriptions.csv> --clips <24 fps take-1 conditioning clips> \
        --out <dir> --seed 0 --shards <generating processes> [--done <dir of staged 5 s clips>]

Rows are written round-robin into ``shard-NNN.jsonl``, one file per generating process; items whose staged clip exists
under ``--done`` are left out, so a rerun resumes.
"""

import argparse
import csv
import json
from pathlib import Path

from generate_diffusers import COND_LATENTS, GUIDANCE, NUM_FRAMES, SHIFT, STEPS, conditioning_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--descriptions", required=True)
    parser.add_argument("--clips", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--done", default="")
    parser.add_argument("--ids", default="", help="comma-separated four-digit item ids (a subset)")
    args = parser.parse_args()
    ids = set(filter(None, args.ids.split(",")))
    rows = []
    for row in csv.DictReader(open(args.descriptions)):
        if "_take-1_" not in row["scenario"]:
            continue
        name = row["generated_video_name"][:-4]
        if ids and name[:4] not in ids:
            continue
        if args.done and (Path(args.done) / row["generated_video_name"]).exists():
            continue
        clip = conditioning_clip(args.clips, row["scenario"])
        if not clip.is_file():
            raise FileNotFoundError(clip)
        rows.append({
            "name": name, "model_mode": "video2video", "prompt": row["description"], "vision_path": str(clip),
            "condition_frame_indexes_vision": list(range(COND_LATENTS)), "condition_video_keep": "last",
            "aspect_ratio": "16,9", "resolution": "720", "fps": 24, "num_frames": NUM_FRAMES,
            "num_steps": STEPS, "guidance": GUIDANCE, "guidance_interval": [0, 1000], "shift": SHIFT,
            "sigma_max": 80.0, "seed": args.seed,
        })
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for shard in range(args.shards):
        (out / f"shard-{shard:03d}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows[shard::args.shards]))
    print(json.dumps({"rows": len(rows), "shards": args.shards, "out": str(out), "seed": args.seed}))


if __name__ == "__main__":
    main()
