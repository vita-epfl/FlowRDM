"""The training set of the world-model runs: clips, source manifest and continuation references from the simulated
physical interaction scenes released with Cosmos3 (``nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes``:
1920 x 1080, 30 fps, 150 frames, four fixed cameras per simulation run).

For a selected (run, camera):

  frames     the first 117 frames at 24 fps (source frame ``round(1.25 k)``), cropped to a fixed 16:9 window around the
             motion footprint (at most 1.5 x zoom) and resized to 1280 x 720: 21 input frames (6 latent frames) and 96
             frames of continuation (24 latent frames)
  clips/     ``<sample_id>.mp4``, the 21 input frames (what the conditioning cache encodes)
  full/      ``<sample_id>.mp4``, all 117 frames
  truth/     ``<sample_id>.npz``, the continuation reference of the physics reward, made from the 96 continuation
             frames as the trainer treats a generated sample (H.264 round trip, then motion masks and 960 x 540
             frames). A simulation has one take, so the variances of the benchmark's score are constants (``VAR``).
  prompts_src.{train,val}.jsonl   rows ``{sample_id, prompt, metadata{clip{path, sha256}, family, run, camera, split,
             area, crop, zoom}}`` with a template prompt built from the data set's caption; ``clip_prompts.py``
             replaces the prompts.

Selection, per scene family: runs in the order of the shards; every camera that does not look straight down; a clip is
kept if the motion mask of its continuation covers between 0.5 % and 18 % of the frame. The first ``--train`` kept
clips are the training clips, the next ``--val`` are set aside. ``--settled`` further training clips per family show a
scene at rest: the tail of a run whose last 21 frames have no motion mask, with the 21 frames before the last 24 as
input and those last 24 frames played forward and backward as the continuation; runs that the moving clips do not use
come first, one clip per run.

The set of the paper (336 training clips from 173 runs, shard 00000 of each family):

    python simulated_clips.py --source <data set> --out <dir> --runs 100 --train 80 --val 6 --settled 4 --settled-val 1 \
        --families bowling dominoes billiards objects_falling rolling_ramp_obstruct towers \
        --train-per-family objects_falling=24 rolling_ramp_obstruct=24 towers=24
"""

import argparse
import hashlib
import io
import json
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from reference_cache import THRESHOLD, write_continuation, write_manifest

FRAMES, COND, GEOMETRY = 117, 21, (1280, 720)
VAR = {"st": 0.71239, "spatial": 0.68560, "weighted": 0.54757, "mse": 0.00081}
TOP_DOWN = ("overhead", "topdown", "top_down", "top")
AREA = (0.005, 0.18)      # share of the frame that the continuation's motion mask covers
TAIL, LOOP = 45, 24       # a clip at rest: the run's last 45 frames at 24 fps = 21 input frames + 24 looped frames
STATE = {"out": None}     # the output directory of the pool workers


def crop_box(footprint, width, height, zoom=1.5, margin=1.35):
    """Motion footprint ``(h, w)`` bool -> ``(x0, y0, w, h)`` in source pixels: a 16:9 window around the middle 98 % of
    the footprint with a margin, at least ``1 / zoom`` of the frame; None when hardly anything moves."""
    ys, xs = np.nonzero(footprint)
    if len(xs) < 50:
        return None
    sx, sy = width / footprint.shape[1], height / footprint.shape[0]
    x_lo, x_hi = np.percentile(xs, [1, 99]) * sx
    y_lo, y_hi = np.percentile(ys, [1, 99]) * sy
    w = min(max((x_hi - x_lo) * margin, (y_hi - y_lo) * margin * 16 / 9, width / zoom), width)
    h = w * 9 / 16
    x0 = min(max((x_lo + x_hi) / 2 - w / 2, 0), width - w)
    y0 = min(max((y_lo + y_hi) / 2 - h / 2, 0), height - h)
    return int(round(x0)), int(round(y0)), int(round(w)), int(round(h))


def encode(frames, path, crf):
    import av

    with av.open(str(path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=24, options={"crf": str(crf), "preset": "medium"})
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def template_prompt(caption):
    """A prompt with the keys of the benchmark's upsampled prompts, filled from the data set's caption and from what
    holds for every clip (fixed camera, 1280 x 720, 24 fps, 4 s)."""
    still = "Static locked-off camera with no pan, tilt, zoom, shake, or reframing."
    return json.dumps({
        "temporal_caption": caption,
        "audio_description": "Quiet room tone with the contact and rolling sounds of the objects; no speech or music.",
        "subjects": [],
        "background_setting": "",
        "lighting": {"conditions": "", "direction": "", "shadows": "", "illumination_effect": ""},
        "aesthetics": {"composition": "", "color_scheme": "", "mood_atmosphere": ""},
        "cinematography": {"camera_motion": still, "framing": "", "camera_angle": "", "lens_and_focus": ""},
        "style_medium": "Photorealistic rendering of a rigid-body physics simulation with real-time motion.",
        "artistic_style": "Unembellished observational recording of a simple physical experiment.",
        "context": caption,
        "actions": [{"time": "0:00-0:04", "description": caption}],
        "text_and_signage_elements": [],
        "segments": [{"segment_index": 0, "time_range": "0:00-0:04", "description": caption, "key_changes": ""}],
        "transitions": [],
        "resolution": {"W": GEOMETRY[0], "H": GEOMETRY[1]},
        "aspect_ratio": "16,9",
        "duration": "0:04",
        "fps": 24,
    }, ensure_ascii=True)


def finish(sample_id, frames, family, run, camera, caption, bounds, extra):
    """117 frames at 720p -> the clip, the full clip and the reference on disk and the manifest row; ``(None, note)``
    when the motion area of the continuation is outside ``bounds``."""
    import torch
    from visual_rl.rewards.physics import TARGET, motion_masks, roundtrip_mp4

    out = STATE["out"]
    video = torch.from_numpy(frames[COND:]).permute(0, 3, 1, 2).contiguous()
    video = roundtrip_mp4(video, fps=24, crf=18, directory=str(out / ".tmp"))
    masks = motion_masks(video, THRESHOLD, TARGET)                          # (96, 540, 960) bool
    area = float(masks.any(axis=0).mean())
    if not bounds[0] <= area <= bounds[1]:
        return None, f"{sample_id}: continuation motion area {area:.4f} outside {list(bounds)}"
    clip = out / "clips" / f"{sample_id}.mp4"
    encode(frames[:COND], clip, 10)
    encode(frames, out / "full" / f"{sample_id}.mp4", 16)
    write_continuation(out / "truth", sample_id, video, VAR, masks=masks)
    return {"sample_id": sample_id, "prompt": template_prompt(caption),
            "metadata": {"clip": {"path": f"clips/{sample_id}.mp4", "sha256": hashlib.sha256(clip.read_bytes()).hexdigest()},
                         "family": family, "run": run, "camera": camera, "area": round(area, 5), **extra}}, None


def one(job):
    """``(sample_id, family, run, camera, (tar, offset, size), caption)`` -> (manifest row or None, note, row of the
    clip at rest or None)."""
    sample_id, family, run, camera, (path, offset, size), caption = job
    import av
    import cv2
    import torch
    from visual_rl.rewards.physics import TARGET, motion_masks

    with open(path, "rb") as handle:   # the video stays in the tar until a worker reads it
        handle.seek(offset)
        blob = handle.read(size)
    picks = [int(round(1.25 * k)) for k in range(FRAMES)]
    with av.open(io.BytesIO(blob)) as container:
        source = [frame.to_ndarray(format="rgb24") for frame in container.decode(container.streams.video[0])]
    if len(source) <= picks[-1]:
        return None, f"{sample_id}: short clip", None
    height, width = source[0].shape[:2]

    def window(indices, box):
        if box is None:
            return np.stack([cv2.resize(source[i], GEOMETRY, interpolation=cv2.INTER_AREA) for i in indices])
        x0, y0, w, h = box
        return np.stack([cv2.resize(source[i][y0:y0 + h, x0:x0 + w], GEOMETRY, interpolation=cv2.INTER_AREA) for i in indices])

    wide = window(picks, None)
    footprint = motion_masks(torch.from_numpy(wide).permute(0, 3, 1, 2).contiguous(), THRESHOLD, TARGET)[1:].any(axis=0)
    box = crop_box(footprint, width, height)
    if box is None:
        return None, f"{sample_id}: no motion footprint to crop to", None
    extra = {"crop": list(box), "zoom": round(width / box[2], 3)}
    row, note = finish(sample_id, window(picks, box), family, run, camera, caption, AREA, extra)
    settled = None
    if len(source) >= 150:
        last = len(source) - 1
        tail = window([last - int(round(1.25 * (TAIL - 1 - k))) for k in range(TAIL)], box)
        masks = motion_masks(torch.from_numpy(tail).permute(0, 3, 1, 2).contiguous(), THRESHOLD, TARGET)
        if not masks[TAIL - 21:].any():                                     # nothing moves in the last 21 frames
            loop = tail[TAIL - LOOP:]
            continuation = np.concatenate([loop, loop[::-1]] * 2)           # 96 frames, forward and backward twice
            rest = caption + " By this point of the recording everything has come to rest and nothing moves any more."
            settled, _ = finish(sample_id + "-settled", np.concatenate([tail[:COND], continuation]), family, run, camera,
                                rest, (0.0, 0.0005), {**extra, "settled": True})
    return row, note, settled


def _init(out):
    STATE["out"] = Path(out)


def candidates(source, family, limit):
    """The jobs of the first ``limit`` runs of a family, shards in index order (a video shard holds 100 runs, a caption
    shard 1 000): every camera that does not look straight down and has a caption."""
    runs, jobs = {}, []
    for videos in sorted((source / f"videos/{family}").glob(f"videos-{family}-*.tar")):
        if len(runs) >= limit:
            break
        with tarfile.open(videos) as tar:
            for member in tar:
                name = member.name
                if not (member.isfile() and name.endswith(".mp4")) or "_per_clip" in name:
                    continue
                run, camera = name[:-4].split("/")
                if camera.lower() in TOP_DOWN:
                    continue
                if run not in runs:
                    if len(runs) >= limit:
                        break
                    runs[run] = []
                runs[run].append((camera, (str(videos), member.offset_data, member.size)))
    need, captions = {f"{run}/{camera}" for run, cameras in runs.items() for camera, _ in cameras}, {}
    for shard in sorted((source / f"captions/{family}").glob(f"captions-{family}-*.tar")):
        if need <= captions.keys():
            break
        with tarfile.open(shard) as tar:
            for member in tar:
                name = member.name
                if member.isfile() and name.endswith(".json") and name[:-5] in need:
                    first = next(iter(json.load(tar.extractfile(member)).values()))
                    text = first["long"] if isinstance(first, dict) else None
                    if text:
                        captions[name[:-5]] = " ".join(text.split())
    if need - captions.keys():
        print(f"{family}: {len(need - captions.keys())} of {len(need)} views have no caption on disk", flush=True)
    for run, cameras in runs.items():
        for camera, blob in sorted(cameras):
            caption = captions.get(f"{run}/{camera}")
            if caption:
                jobs.append((f"sdg-{family}-{run.split('_', 1)[1]}-{camera}", family, run, camera, blob, caption))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="the data set: videos/<family>/*.tar and captions/<family>/*.tar")
    parser.add_argument("--out", required=True)
    parser.add_argument("--families", nargs="+", required=True)
    parser.add_argument("--runs", type=int, default=100, help="runs read per family (the first ones, shards in index order)")
    parser.add_argument("--train", type=int, default=80)
    parser.add_argument("--train-per-family", nargs="*", default=[], help="family=N in place of --train")
    parser.add_argument("--val", type=int, default=6)
    parser.add_argument("--settled", type=int, default=4, help="per family: training clips of a scene at rest")
    parser.add_argument("--settled-val", type=int, default=1, help="per family: the same among the clips set aside")
    parser.add_argument("--procs", type=int, default=24)
    args = parser.parse_args()
    source, out = Path(args.source), Path(args.out)
    quota = dict(item.split("=") for item in args.train_per_family)
    for sub in ("clips", "full", "truth", ".tmp"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "val": []}
    for family in args.families:
        start = time.time()
        jobs = candidates(source, family, args.runs)
        kept, dropped, rest = [], [], []
        with Pool(args.procs, initializer=_init, initargs=(str(out),)) as pool:
            for row, note, settled in pool.imap(one, jobs):
                (kept if row else dropped).append(row or note)
                if settled:
                    rest.append(settled)
        count = int(quota.get(family, args.train))
        train, val = kept[:count], kept[count: count + args.val]
        used = {row["metadata"]["run"] for row in train + val}
        rest.sort(key=lambda row: row["metadata"]["run"] in used)   # runs that the moving clips do not use come first
        seen, unique = set(), []
        for row in rest:                                            # one clip at rest per run
            if row["metadata"]["run"] not in seen:
                seen.add(row["metadata"]["run"])
                unique.append(row)
        train += unique[:args.settled]
        val += unique[args.settled: args.settled + args.settled_val]
        for split, items in (("train", train), ("val", val)):
            for row in items:
                row["metadata"]["split"] = split
            rows[split] += items
        print(f"{family}: {len(jobs)} candidates, {len(kept)} kept, {len(dropped)} dropped, train {len(train)}, val {len(val)}, "
              f"{time.time() - start:.0f} s", flush=True)
    for split, items in rows.items():
        (out / f"prompts_src.{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in items))
    selected = {row["sample_id"] for items in rows.values() for row in items}
    for sub, extension in (("clips", ".mp4"), ("full", ".mp4"), ("truth", ".npz")):   # files of clips that were not selected
        extra = [path.name for path in (out / sub).iterdir() if path.name[: -len(extension)] not in selected]
        if extra:
            (out / f"unused_{sub}.txt").write_text("\n".join(sorted(extra)) + "\n")
    write_manifest(out / "truth", kind="continuation", count=len(selected), frames=FRAMES - COND, var=VAR,
                   geometry={"frames": FRAMES, "cond_frames": COND, "fps": 24, "size": list(GEOMETRY)},
                   area_bounds=list(AREA), runs_read=args.runs, settled=[args.settled, args.settled_val])
    print(f"train {len(rows['train'])} clips, val {len(rows['val'])} clips -> {out}")


if __name__ == "__main__":
    main()
