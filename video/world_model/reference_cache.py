"""References of the physics reward (``visual/src/visual_rl/rewards/physics.py``), one ``<sample_id>.npz`` per input.

``continuation``  the ground-truth continuation of an input: its motion masks (bit-packed), its frames at the
                  evaluator's working geometry and the four physical variances that the benchmark's score divides by.
                  Written by ``simulated_clips.py`` through ``write_continuation``.
``agreement``     the motion masks of several samples of the base model for the same input (the test-time runs):

    python reference_cache.py agreement --manifest <conditioned prompts.jsonl> --out <dir> \
        --samples <run seed 0> <run seed 1> <run seed 2> <run seed 3> [--procs 16]

    where every ``<run>`` holds ``<sample_id>.mp4``, the generated continuation of an input.

The masks are those of the reward (the evaluator's generator at 960 x 540, threshold 10), computed on the decoded
frames of the MP4 files. ``manifest.json`` records the threshold and the geometry; the reward refuses a reference made
with other values.
"""

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

THRESHOLD = 10


def write_continuation(directory, sample_id, video, var, *, masks=None, threshold=THRESHOLD):
    """uint8 ``[T, 3, H, W]`` frames of a continuation (as the reward will see a sample: after an H.264 round trip)
    and its variances ``{st, spatial, weighted, mse}`` -> ``<directory>/<sample_id>.npz``. ``masks``: the motion masks
    of ``video`` if the caller has them. Returns the masks."""
    from visual_rl.rewards.physics import TARGET, VAR_KEYS, motion_masks, small_frames

    if masks is None:
        masks = motion_masks(video, threshold, TARGET)
    stack = masks[None]
    target = Path(directory) / f"{sample_id}.npz"
    temporary = f"{target}.tmp{os.getpid()}.npz"
    np.savez(temporary, packed=np.packbits(stack, axis=-1), shape=np.array(stack.shape, dtype=np.int64),
             frames=small_frames(video), var=np.array([var[key] for key in VAR_KEYS], dtype=np.float64))
    os.replace(temporary, target)
    return masks


def write_manifest(directory, *, kind, count, threshold=THRESHOLD, **fields):
    from visual_rl.rewards.physics import TARGET

    document = {"kind": kind, "threshold": threshold, "target": list(TARGET), "count": count, **fields}
    (Path(directory) / "manifest.json").write_text(json.dumps(document, indent=1))


def _agreement(job):
    sample_id, paths, threshold, out = job
    from visual_rl.rewards.physics import TARGET, motion_masks, read_video_uint8

    target = Path(out) / f"{sample_id}.npz"
    if target.exists():
        return sample_id, 0.0
    start = time.perf_counter()
    stack = np.stack([motion_masks(read_video_uint8(path), threshold, TARGET) for path in paths])   # (R, T, h, w) bool
    temporary = f"{target}.tmp{os.getpid()}.npz"
    np.savez(temporary, packed=np.packbits(stack, axis=-1), shape=np.array(stack.shape, dtype=np.int64))
    os.replace(temporary, target)
    return sample_id, time.perf_counter() - start


def agreement(manifest, samples, out, *, threshold=THRESHOLD, procs=16):
    rows = [json.loads(line) for line in open(manifest) if line.strip()]
    os.makedirs(out, exist_ok=True)
    jobs = []
    for row in rows:
        paths = [str(Path(run) / f"{row['sample_id']}.mp4") for run in samples]
        missing = [path for path in paths if not os.path.exists(path)]
        if missing:
            raise SystemExit(f"missing samples of the base model: {missing[:3]}")
        jobs.append((row["sample_id"], paths, threshold, out))
    if procs <= 1:   # in this process, without workers
        for job in jobs:
            _agreement(job)
    else:
        with Pool(procs) as pool:
            for done, (sample_id, seconds) in enumerate(pool.imap_unordered(_agreement, jobs), 1):
                if done % 20 == 0:
                    print(f"[{done}/{len(jobs)}] {sample_id} ({seconds:.1f} s)", flush=True)
    write_manifest(out, kind="agreement", count=len(jobs), threshold=threshold, samples_per_input=len(samples))
    print(f"{len(jobs)} inputs x {len(samples)} samples -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("agreement")
    sub.add_argument("--manifest", required=True, help="the conditioned training manifest (one row per input)")
    sub.add_argument("--samples", nargs="+", required=True, help="one directory of <sample_id>.mp4 per sampling seed")
    sub.add_argument("--out", required=True)
    sub.add_argument("--procs", type=int, default=16)
    args = parser.parse_args()
    agreement(args.manifest, args.samples, args.out, procs=args.procs)


if __name__ == "__main__":
    main()
