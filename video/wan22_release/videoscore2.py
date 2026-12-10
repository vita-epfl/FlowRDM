"""VideoScore2 on the videos of ``generate_released.py``: 1 to 5 for visual quality, text-to-video alignment and
physical / common-sense consistency. It is not part of the reward.

Follows the reference inference of VideoScore2: its query, frames at 2 fps through qwen-vl-utils, generation with
temperature 0.7 and up to 1 024 new tokens (the rationale comes before the scores). Recorded per video and dimension:
``hard`` (the generated integer), ``soft`` (the reference's soft score) and ``exp``, the expected score under the
normalised probabilities of the tokens "1" to "5" at the score position, which the paper reports. The model is loaded
once in single precision, and the sampling seed is set per video (``1000 * seed + row index``), so a rerun reproduces
the file.

    python videoscore2.py score --model <VideoScore2 snapshot> --prompts prompts.jsonl --videos <dir> --seeds 0 1 \
        --out scores.jsonl [--seed 0] [--shard I --shards N]
    python videoscore2.py summary --model-scores scores.jsonl --base-scores base_a.jsonl [base_b.jsonl]

``summary`` prints the mean ``exp`` score of both sides and the paired gain with its 95 % bootstrap interval; several
files of a side are readings of the same videos with different judge seeds and are averaged per video (the paper's
base-model scores are the mean of two readings).
"""

import argparse
import json
import os
import random
import re
import statistics
import time
from string import Template

QUERY = Template("""
    You are an expert for evaluating AI-generated videos from three dimensions:
    (1) visual quality – clarity, smoothness, artifacts;
    (2) text-to-video alignment – fidelity to the prompt;
    (3) physical/common-sense consistency – naturalness and physics plausibility.

    Video prompt: $t2v_prompt

    Please output in this format:
    visual quality: <v_score>;
    text-to-video alignment: <t_score>,
    physical/common-sense consistency: <p_score>
    """)
# Name and pattern of the label of a score line. The label is matched at its last occurrence in the answer: the
# rationale before the scores uses the same words as headings, and the final lines come either as the template's
# "visual quality: 4" or with the query's gloss in between.
DIMENSIONS = (("visual", r"visual quality[^:\n]*:"), ("align", r"text-to-video alignment[^:\n]*:"),
              ("physical", r"physical/common-sense consistency[^:\n]*:"))


def read_video_fallback():
    """``torchvision.io.read_video`` for whole clips with PyAV, where torchvision no longer has it."""
    import numpy as np
    import torch
    import torchvision.io as tio

    if hasattr(tio, "read_video"):
        return
    import av

    def read_video(filename, start_pts=0, end_pts=None, pts_unit="pts", output_format="THWC"):
        if start_pts not in (0, 0.0) or end_pts is not None:
            raise NotImplementedError("whole-video reads only")
        info = {}
        with av.open(str(filename), metadata_errors="ignore") as container:
            stream = container.streams.video[0]
            frames = [frame.to_rgb().to_ndarray() for frame in container.decode(stream)]
            if stream.average_rate is not None:
                info["video_fps"] = float(stream.average_rate)
        video = torch.as_tensor(np.stack(frames))
        if output_format == "TCHW":
            video = video.permute(0, 3, 1, 2)
        return video, torch.empty((0,)), info

    tio.read_video = read_video


def score_position(pattern, tokenizer, ids):
    """(index of the generated token that is the score digit after the label's last occurrence, that digit), or
    (-1, None)."""
    text = tokenizer.decode(ids, skip_special_tokens=False)
    matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
    if not matches:
        return -1, None
    digit = re.match(r"\s*([1-5])\b", text[matches[-1].end():])
    if not digit:
        return -1, None
    target = text[:matches[-1].end() + digit.end(1)]
    for index in range(len(ids)):
        if tokenizer.decode(ids[:index + 1], skip_special_tokens=False) == target:
            return index, int(digit.group(1))
    return -1, int(digit.group(1))


def readings(logits, tokenizer):
    """(soft score, expected score) from the logits at the score position."""
    import numpy as np
    import torch

    log_probabilities = torch.log_softmax(logits.float(), dim=-1)
    probabilities = []
    for score in range(1, 6):
        token = tokenizer.encode(str(score), add_special_tokens=False)
        probabilities.append(float(log_probabilities[token[0]].exp()) if len(token) == 1 else 0.0)
    total = sum(probabilities)
    if total <= 0:
        return None, None
    best = int(np.argmax(probabilities))
    return (round((best + 1) * probabilities[best] / total, 4),
            round(sum((score + 1) * p for score, p in enumerate(probabilities)) / total, 4))


def command_score(args):
    import torch

    read_video_fallback()
    from qwen_vl_utils import process_vision_info
    from transformers import AutoModelForVision2Seq, AutoProcessor

    prompts = {row["id"]: row["prompt"] for row in map(json.loads, open(args.prompts))}
    jobs = [(f"{key}_s{seed}", f"{args.videos}/{key}_s{seed}.mp4", seed, prompt) for key, prompt in prompts.items() for seed in args.seeds]
    jobs = list(enumerate(jobs))[args.shard::args.shards]
    out = args.out if args.shards == 1 else f"{args.out}.shard{args.shard}of{args.shards}"
    done = {json.loads(line)["key"] for line in open(out)} if os.path.exists(out) else set()
    todo = [(index, job) for index, job in jobs if job[0] not in done and os.path.exists(job[1])]
    print(f"[videoscore2] shard {args.shard}/{args.shards}: {len(todo)} of {len(jobs)} to do -> {out}", flush=True)
    if not todo:
        return
    model = AutoModelForVision2Seq.from_pretrained(args.model, torch_dtype=torch.float32, attn_implementation="sdpa").to("cuda").eval()
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    start = time.time()
    with open(out, "a") as handle:
        for index, (key, path, seed, prompt) in todo:
            messages = [{"role": "user", "content": [{"type": "video", "video": path, "fps": 2.0},
                                                     {"type": "text", "text": QUERY.substitute(t2v_prompt=prompt)}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info(messages)
            inputs = processor(text=[text], images=images, videos=videos, fps=2.0, padding=True, return_tensors="pt").to("cuda")
            torch.manual_seed(1000 * args.seed + index)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=1024, output_scores=True, return_dict_in_generate=True,
                                           do_sample=True, temperature=0.7)
            ids = generated.sequences[0, inputs["input_ids"].shape[1]:].tolist()
            answer = processor.batch_decode(generated.sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)[0]
            row = {"key": key, "seed": seed, "answer": answer, "tokens": len(ids)}
            for name, pattern in DIMENSIONS:
                position, hard = score_position(pattern, tokenizer, ids)
                soft, expected = readings(generated.scores[position][0], tokenizer) if position >= 0 else (None, None)
                row[name] = {"hard": hard, "soft": soft, "exp": expected}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
    print(f"[videoscore2] {len(todo)} videos in {time.time() - start:.0f} s", flush=True)


def load_scores(files):
    """key -> {dimension: mean ``exp`` over the readings} for the videos with all three scores."""
    out = {}
    for path in files:
        for row in map(json.loads, open(path)):
            if all(row.get(name) and row[name].get("exp") is not None for name, _ in DIMENSIONS):
                out.setdefault(row["key"], []).append({name: row[name]["exp"] for name, _ in DIMENSIONS})
    return {key: {name: statistics.mean(reading[name] for reading in rows) for name, _ in DIMENSIONS} for key, rows in out.items()}


def bootstrap_interval(values, resamples=10000):
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def command_summary(args):
    model, base = load_scores(args.model_scores), load_scores(args.base_scores)
    keys = sorted(set(model) & set(base))
    print(f"{len(keys)} videos of both sides")
    for name, _ in DIMENSIONS:
        gain = [model[key][name] - base[key][name] for key in keys]
        low, high = bootstrap_interval(gain)
        print(f"  {name:9s} base {statistics.mean(base[key][name] for key in keys):.2f}  model {statistics.mean(model[key][name] for key in keys):.2f}"
              f"  gain {statistics.mean(gain):+.2f} [{low:+.2f}, {high:+.2f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("score")
    sub.add_argument("--model", required=True)
    sub.add_argument("--prompts", required=True)
    sub.add_argument("--videos", required=True)
    sub.add_argument("--out", required=True)
    sub.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    sub.add_argument("--seed", type=int, default=0, help="sampling seed of the judge")
    sub.add_argument("--shard", type=int, default=0)
    sub.add_argument("--shards", type=int, default=1)
    sub = commands.add_parser("summary")
    sub.add_argument("--model-scores", nargs="+", required=True)
    sub.add_argument("--base-scores", nargs="+", required=True)
    args = parser.parse_args()
    {"score": command_score, "summary": command_summary}[args.command](args)


if __name__ == "__main__":
    main()
