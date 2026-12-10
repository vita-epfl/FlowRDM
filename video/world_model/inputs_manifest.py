"""Source manifest of the test-time runs: the 198 Physics-IQ items (take 1), one row each.

A row holds the item's upsampled prompt of the benchmark's Cosmos3 entry (the structured JSON, serialized as the
sampler does) and its 24 fps conditioning clip (``metadata.clip`` with a path relative to the manifest and the
SHA-256), plus the item's id, view and scene.

    python inputs_manifest.py --descriptions <descriptions.csv> --clips <24 fps take-1 conditioning clips> --out <prompts_src.jsonl>

``python -m visual_rl.models.cosmos3_assets`` turns the source manifest into the conditioned manifest that the recipes
name (token ids and clean clip latents for every row).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from generate_diffusers import conditioning_clip, rows_to_generate


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--descriptions", required=True)
    parser.add_argument("--clips", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ids", default="", help="comma-separated four-digit item ids (a subset)")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows_to_generate(args.descriptions, args.ids):
        name = row["generated_video_name"]                     # 0001_perspective-left_trimmed-x.mp4
        clip = conditioning_clip(args.clips, row["scenario"])
        if not clip.is_file():
            raise FileNotFoundError(clip)
        stem = name[:-4]
        item, rest = stem.split("_", 1)
        view, scene = rest.split("_", 1)
        lines.append({"sample_id": stem, "prompt": json.dumps(json.loads(row["description"])),
                      "metadata": {"clip": {"path": os.path.relpath(clip, out.parent), "sha256": sha256(clip)},
                                   "scenario": row["scenario"], "generated_video_name": name, "case": item, "view": view,
                                   "scene": scene}})
    out.write_text("".join(json.dumps(line, ensure_ascii=True) + "\n" for line in lines))
    print(json.dumps({"manifest": str(out), "rows": len(lines), "sha256": sha256(out)}))


if __name__ == "__main__":
    main()
