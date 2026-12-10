"""Blind pairwise preference between two models' videos of the same prompt, judged by a vision-language model.

A pair is shown as two contact sheets (12 frames each, evenly spaced, in time order, three rows of four frames of 640
pixels width) labelled only "Video A" and "Video B"; which model is A is drawn for each pair from a seeded generator
and undone in the output. The judge answers A, B or tie for visual quality, motion, text alignment and the overall
preference. It is called through the Codex command-line client, one ``codex exec`` per pair in a read-only sandbox
with the answer constrained to a JSON schema; the paper's judge is GPT-6-Astra.

    python judge.py pairs --x <run or dir> --y <run or dir> ... --out pairs.jsonl      (see ``pairs`` below)
    python judge.py judge --pairs pairs.jsonl --out answers.jsonl [--workers 4]
    python judge.py summary answers.jsonl [answers.jsonl ...]

``pairs`` writes ``{"key", "prompt", "x", "y"}`` per line, where ``x`` and ``y`` are MP4 files, from either
  --prompts P.jsonl --x DIR --y DIR --seeds 0 1    videos ``<id>_s<seed>.mp4`` of ``generate_released.py`` (same prompt
                                                   and seed), or
  --x RUN --x-step N --y RUN --y-step N            the evaluations of two training runs (``<run>/evaluation/step-N``;
                                                   an evaluation uses one fixed noise per prompt).
``judge`` skips finished pairs on a rerun. ``summary`` prints, per criterion, wins of x and of y, the share of pairs
won by x with a tie as half, and its 95 % bootstrap interval over the pairs (10 000 resamples).
"""

import argparse
import glob
import json
import os
import random
import statistics
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CRITERIA = ("visual_quality", "motion", "alignment", "overall")
INSTRUCTION = """You are comparing two AI-generated videos made for the same text prompt.

Image 1 is a contact sheet of Video A and image 2 is a contact sheet of Video B. Each sheet shows 12 frames of its
5-second video in time order, left to right and top to bottom (first frame top-left, last frame bottom-right).

Text prompt given to the video model:
"{prompt}"

Compare the two videos and decide, for each criterion, which one is better ("A" or "B"), or "tie" only if you
genuinely cannot separate them:
- visual_quality: image quality within the frames: sharpness and fine detail, lighting and colour, and the absence of
  artifacts (smearing, garbled textures, deformed faces / hands / limbs / objects, duplicated or melting parts).
- motion: what the frame sequence shows over time: do subjects and objects keep their identity and shape, does the
  motion make physical sense, do things appear or vanish without cause? A video in which nothing moves although the
  prompt describes motion is worse on this criterion than one with plausible motion.
- alignment: how faithfully the video shows what the prompt asks for (subjects, attributes, action, setting, style).
- overall: which video a careful viewer would prefer, all things considered.
Look closely at faces, hands, text and the moving parts before deciding. Answer with the JSON object only.
"""
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": [*CRITERIA, "notes"],
    "properties": {**{key: {"type": "string", "enum": ["A", "B", "tie"]} for key in CRITERIA},
                   "notes": {"type": "string", "description": "One or two sentences: the decisive differences."}},
}


def contact_sheet(video, out, columns=4, rows=3, width=640):
    """``columns x rows`` frames of the video, evenly spaced, as one JPEG."""
    if out.exists():
        return out
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
    ffprobe = os.environ.get("FFPROBE", "ffprobe")
    count = columns * rows
    frames = int(subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                 "stream=nb_read_packets", "-of", "csv=p=0", str(video)], check=True, capture_output=True,
                                text=True).stdout.strip().rstrip(","))
    step = (frames - 1) // (count - 1)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-vf",
                    f"select='not(mod(n\\,{step}))',scale={width}:-1,tile={columns}x{rows}:nb_frames={count}",
                    "-frames:v", "1", "-q:v", "3", str(out)], check=True, capture_output=True)
    return out


def evaluation(run, step):
    """sample_id -> {path, prompt} of the latest evaluation of a run at ``step``."""
    run = os.path.abspath(run)
    found = sorted(glob.glob(f"{run}/evaluation/step-{int(step):09d}/*/manifest.json"), key=os.path.getmtime)
    if not found:
        raise SystemExit(f"no evaluation at step {step} in {run}")
    return {sample["sample_id"]: {"path": f"{run}/{sample['path']}", "prompt": sample["prompt"]}
            for sample in json.load(open(found[-1]))["samples"]}


def command_pairs(args):
    if args.prompts:
        prompts = {row["id"]: row["prompt"] for row in map(json.loads, open(args.prompts))}
        lines = [{"key": f"{key}_s{seed}", "prompt": prompt, "x": f"{args.x}/{key}_s{seed}.mp4", "y": f"{args.y}/{key}_s{seed}.mp4"}
                 for key, prompt in prompts.items() for seed in args.seeds]
    else:
        x, y = evaluation(args.x, args.x_step), evaluation(args.y, args.y_step)
        lines = [{"key": key, "prompt": x[key]["prompt"], "x": x[key]["path"], "y": y[key]["path"]} for key in sorted(set(x) & set(y))]
    missing = [line[side] for line in lines for side in ("x", "y") if not os.path.exists(line[side])]
    if missing:
        raise SystemExit(f"{len(missing)} videos are missing, e.g. {missing[0]}")
    Path(args.out).write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    print(f"{len(lines)} pairs -> {args.out}")


def judge_one(args, row, work, schema):
    rng = random.Random(f"{args.seed}:{row['key']}")
    a_is = rng.choice(["x", "y"])
    b_is = "y" if a_is == "x" else "x"
    result = {"key": row["key"], "a_is": a_is, "model": args.model}
    try:
        images = [contact_sheet(row[a_is], work / f"{row['key']}_{a_is}.jpg"), contact_sheet(row[b_is], work / f"{row['key']}_{b_is}.jpg")]
    except Exception as error:  # noqa: BLE001
        result["error"] = f"sheet: {error}"
        return result
    last = work / f"{row['key']}.last"
    command = ["codex", "exec", "-m", args.model, "--skip-git-repo-check", "-s", "read-only", "--ephemeral", "--color", "never",
               "--output-schema", str(schema), "--output-last-message", str(last)]
    for path in images:
        command += ["-i", str(path)]
    for attempt in range(1, args.retries + 2):
        start = time.time()
        try:
            if last.exists():
                last.unlink()
            process = subprocess.run(command, cwd=work, input=INSTRUCTION.format(prompt=row["prompt"].strip()), capture_output=True,
                                     text=True, timeout=args.timeout)
            text = last.read_text().strip() if last.exists() else ""
            if not text:
                text = process.stdout.strip().splitlines()[-1] if process.stdout.strip() else ""
            answers = json.loads(text[text.find("{"):text.rfind("}") + 1])
            result.pop("error", None)
            result.update(answers=answers, seconds=round(time.time() - start, 1), attempt=attempt)
            for key in CRITERIA:
                result[key] = {"A": a_is, "B": b_is, "tie": "tie"}[answers[key]]
            return result
        except Exception as error:  # noqa: BLE001 - recorded, then retried
            result.update(error=f"{type(error).__name__}: {str(error)[:300]}", seconds=round(time.time() - start, 1), attempt=attempt)
            time.sleep(min(60, 10 * attempt))
    return result


def command_judge(args):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["key"] for line in open(out) if '"answers"' in line} if out.exists() else set()
    rows = [row for row in map(json.loads, open(args.pairs)) if row["key"] not in done]
    print(f"[judge] {args.model}: {len(done)} done, {len(rows)} to do, {args.workers} workers", flush=True)
    work = Path(tempfile.mkdtemp(prefix="judge_"))
    schema = work / "schema.json"
    schema.write_text(json.dumps(SCHEMA, indent=1))
    lock, good, bad = threading.Lock(), 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out, "a") as handle:
        for future in as_completed([pool.submit(judge_one, args, row, work, schema) for row in rows]):
            result = future.result()
            with lock:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                good, bad = good + ("answers" in result), bad + ("answers" not in result)
    print(f"[judge] {good} judged, {bad} failed -> {out}", flush=True)


def preference(rows, criterion, resamples=10000):
    """(wins of x, wins of y, ties, share of x with a tie as half, 95 % bootstrap interval)."""
    wins = [1.0 if row[criterion] == "x" else 0.0 if row[criterion] == "y" else 0.5 for row in rows]
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(wins, k=len(wins))) for _ in range(resamples))
    return wins.count(1.0), wins.count(0.0), wins.count(0.5), statistics.mean(wins), means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def command_summary(args):
    for path in args.files:
        rows = [row for row in map(json.loads, open(path)) if "answers" in row]
        cells = []
        for criterion in ("overall", "visual_quality", "motion", "alignment"):
            x, y, ties, rate, low, high = preference(rows, criterion)
            cells.append(f"{criterion} {x}:{y}:{ties} {100 * rate:.0f} [{100 * low:.0f}, {100 * high:.0f}]")
        print(f"{Path(path).name} ({len(rows)} pairs): " + " | ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("pairs")
    sub.add_argument("--x", required=True)
    sub.add_argument("--y", required=True)
    sub.add_argument("--out", required=True)
    sub.add_argument("--prompts", default="")
    sub.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    sub.add_argument("--x-step", type=int, default=0)
    sub.add_argument("--y-step", type=int, default=0)
    sub = commands.add_parser("judge")
    sub.add_argument("--pairs", required=True)
    sub.add_argument("--out", required=True)
    sub.add_argument("--model", default="gpt-6-astra")
    sub.add_argument("--workers", type=int, default=4)
    sub.add_argument("--timeout", type=int, default=600)
    sub.add_argument("--retries", type=int, default=1)
    sub.add_argument("--seed", type=int, default=0, help="seed of the A / B assignment")
    sub = commands.add_parser("summary")
    sub.add_argument("files", nargs="+")
    args = parser.parse_args()
    {"pairs": command_pairs, "judge": command_judge, "summary": command_summary}[args.command](args)


if __name__ == "__main__":
    main()
