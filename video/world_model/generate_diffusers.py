"""Physics-IQ continuations (video-to-video) with the Cosmos3 pipeline of the diffusers library, one process per GPU.

The recipe of the benchmark's Cosmos3 entries: 1280 x 720 at 24 fps, 189 generated frames from the last 69 frames
(18 latent frames) of the three-second input clip, UniPC with 50 steps, guidance 3 at every step, shift 4.75, the
upsampled prompts of those entries (``descriptions.csv``) and the negative prompt of the model snapshot. The first 69
output frames are dropped and the following 120 frames (5 s) are scored.

This sampler produces the samples of the base model that the test-time runs use (their motion masks are the reference
of the reward, ``reference_cache.py agreement``; their latents feed the flow-matching term, ``sample_cache.py``, with
``--save-latents``) and the scores of the test-time table. ``--model`` is a snapshot of Cosmos3 or the export of a
training run (``<run>/export/step-N``).

    srun --ntasks-per-node=<GPUs> python generate_diffusers.py --model <snapshot> --descriptions <descriptions.csv> \
        --cond-videos <24 fps take-1 conditioning clips> --out <dir> --seed 42 [--save-latents]

Outputs under ``--out``: ``5s/<generated_video_name>`` (the 120 scored frames, libx264 crf 18), ``full/<name>`` (all
frames), ``latents/<stem>.safetensors`` with ``--save-latents``, ``meta/rank-XXX.jsonl``. Rows whose 5 s file exists
are skipped, so a rerun resumes. Rows are split round-robin over the tasks of the Slurm step; every video starts from
a CPU generator seeded with ``--seed``.
"""

import argparse
import csv
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch

SCORED_FRAMES = 120
NUM_FRAMES, TRIM, COND_LATENTS = 189, 69, 18
STEPS, GUIDANCE, SHIFT = 50, 3.0, 4.75
HEIGHT, WIDTH, FPS, CRF = 720, 1280, 24, 18


def rows_to_generate(descriptions, ids=""):
    """The take-1 rows of ``descriptions.csv`` in the order of their output names (optionally a subset of item ids)."""
    with open(descriptions, newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if "_take-1_" in row["scenario"]]
    rows.sort(key=lambda row: row["generated_video_name"])
    if ids:
        wanted = {item.zfill(4) for item in ids.split(",")}
        rows = [row for row in rows if row["generated_video_name"][:4] in wanted]
    return rows


def conditioning_clip(directory, scenario):
    """0001_perspective-left_take-1_trimmed-x.mp4 -> <dir>/0001_conditioning-videos_24FPS_perspective-left_take-1_trimmed-x.mp4"""
    item, rest = scenario[:-4].split("_", 1)
    return Path(directory) / f"{item}_conditioning-videos_24FPS_{rest}.mp4"


def read_frames(path):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        return [frame.to_image().convert("RGB") for frame in container.decode(stream)]


def to_uint8(video):
    video = np.asarray(video.float().cpu().numpy() if isinstance(video, torch.Tensor) else video)
    if video.dtype != np.uint8:
        video = (np.clip(video, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return video


def encode(frames, path, fps=FPS, crf=CRF):
    """uint8 ``[T, H, W, 3]`` -> H.264 MP4 (yuv420p), written atomically."""
    import av

    temporary = path.with_name(path.name + ".part")
    with av.open(str(temporary), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps, options={"crf": str(crf), "preset": "medium"})
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Cosmos3 snapshot or the export of a run (model_index.json)")
    parser.add_argument("--descriptions", required=True, help="descriptions.csv of the benchmark's Cosmos3 entry")
    parser.add_argument("--cond-videos", required=True, help="directory of the 24 fps take-1 conditioning clips")
    parser.add_argument("--negative", default="", help="negative prompt JSON (default: <model>/assets/negative_prompt.json)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ids", default="", help="comma-separated four-digit item ids (a subset)")
    parser.add_argument("--stagger", type=float, default=20.0, help="seconds between the model loads of a node's tasks")
    parser.add_argument("--save-latents", action="store_true", help="also store the final normalized latents (bf16)")
    args = parser.parse_args()
    negative_path = args.negative or os.path.join(args.model, "assets", "negative_prompt.json")

    rank, world = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    out = Path(args.out)
    for sub in ("5s", "full", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    mine = rows_to_generate(args.descriptions, args.ids)[rank::world]
    todo = [row for row in mine if not (out / "5s" / row["generated_video_name"]).exists()]
    log = open(out / "meta" / f"rank-{rank:03d}.jsonl", "a")

    def emit(**record):
        record.update(rank=rank, host=socket.gethostname(), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"[generate rank {rank}] {json.dumps(record)}", flush=True)

    emit(event="start", rows=len(mine), todo=len(todo), seed=args.seed, steps=STEPS, guidance=GUIDANCE, shift=SHIFT,
         num_frames=NUM_FRAMES, trim=TRIM, canvas=f"{WIDTH}x{HEIGHT}", cond_latents=COND_LATENTS, negative=negative_path)
    if not todo:
        return
    time.sleep(args.stagger * int(os.environ.get("SLURM_LOCALID", 0)))

    from diffusers import Cosmos3OmniPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    start = time.time()
    pipe = Cosmos3OmniPipeline.from_pretrained(args.model, dtype=torch.bfloat16, enable_safety_checker=False,
                                               local_files_only=True)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=SHIFT, use_karras_sigmas=False)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    negative = json.dumps(json.load(open(negative_path)))
    emit(event="loaded", seconds=round(time.time() - start, 1), diffusers=__import__("diffusers").__version__)

    for row in todo:
        name = row["generated_video_name"]
        prompt = json.dumps(json.loads(row["description"]))   # the upsampled JSON prompt, serialized
        clip = read_frames(conditioning_clip(args.cond_videos, row["scenario"]))
        kwargs = dict(prompt=prompt, negative_prompt=negative, num_frames=NUM_FRAMES, height=HEIGHT, width=WIDTH,
                      fps=float(FPS), num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                      generator=torch.Generator(device="cpu").manual_seed(args.seed),
                      output_type="latent" if args.save_latents else "np", enable_safety_check=False,
                      add_duration_template=True, add_resolution_template=True,
                      video=clip, condition_frame_indexes_vision=list(range(COND_LATENTS)), condition_video_keep="last")
        start = time.time()
        result = pipe(**kwargs)
        if args.save_latents:   # the pipeline's own decoding applied to the kept normalized latents
            from safetensors.torch import save_file

            latents = result.video
            with torch.no_grad():
                dtype = pipe.vae.dtype
                mean = pipe._vae_latents_mean.to(device=latents.device, dtype=dtype).view(1, -1, 1, 1, 1)
                inv_std = pipe._vae_latents_inv_std.to(device=latents.device, dtype=dtype).view(1, -1, 1, 1, 1)
                decoded = pipe.vae.decode(latents.to(dtype) / inv_std + mean).sample.to(latents.dtype)
                video = pipe.video_processor.postprocess_video(decoded, output_type="np")[0]
            (out / "latents").mkdir(exist_ok=True)
            save_file({"latents": latents.detach().to(torch.bfloat16).cpu().contiguous()},
                      str(out / "latents" / (Path(name).stem + ".safetensors")),
                      metadata={"name": name, "seed": str(args.seed), "steps": str(STEPS), "guidance": str(GUIDANCE),
                                "shift": str(SHIFT), "height": str(HEIGHT), "width": str(WIDTH),
                                "num_frames": str(NUM_FRAMES), "cond_latents": str(COND_LATENTS),
                                "shape": str(list(latents.shape))})
            del decoded
        else:
            video = result.video
        frames = to_uint8(video)
        if frames.shape[0] < TRIM + SCORED_FRAMES:
            raise RuntimeError(f"{name}: {frames.shape[0]} frames generated, {TRIM + SCORED_FRAMES} needed")
        encode(frames, out / "full" / name)
        encode(frames[TRIM: TRIM + SCORED_FRAMES], out / "5s" / name)
        emit(event="video", name=name, frames=int(frames.shape[0]), seconds=round(time.time() - start, 1))
    emit(event="done")


if __name__ == "__main__":
    main()
