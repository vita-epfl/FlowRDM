"""Prompts of the simulated clips in the format of the benchmark's upsampled prompts, written by a vision-language model.

For every clip of ``simulated_clips.py`` the model gets three images made from ``full/<sample_id>.mp4`` and the data
set's caption:

  1  the input clip, four frames in time order (the last one is the state at 0:00)
  2  the frame at 0:00 in full resolution
  3  the continuation, eight frames at 0.5 s steps

and two prompts of the benchmark's Cosmos3 entry as examples of the format (one with a collision, one where nothing
moves; ``--examples`` is the source manifest of ``inputs_manifest.py``). The model is called through the Codex
command-line client, one ``codex exec`` per clip in a read-only sandbox and an empty working directory; the paper's
prompts were written by GPT-6-Astra.

    python clip_prompts.py --data <clip set> --examples <prompts_src.jsonl of the benchmark's items> [--workers 6] [--apply]

Output: ``<data>/prompts_upsampled.jsonl``, one line per clip ``{sample_id, prompt, seconds}``; finished clips are
skipped on a rerun. ``--apply`` writes ``prompts_src.{train,val}.up.jsonl``, the rows of the source manifests with the
new prompts, once every clip has one.
"""

import argparse
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

EXAMPLES = ("0198_perspective-right_trimmed-weight-protects-duck", "0061_perspective-left_trimmed-duck-static")
KEYS = ("temporal_caption", "audio_description", "subjects", "background_setting", "lighting", "aesthetics", "cinematography",
        "style_medium", "artistic_style", "context", "actions", "text_and_signage_elements", "segments", "transitions",
        "resolution", "aspect_ratio", "duration", "fps")
COND, FRAMES, SECONDS = 21, 117, 4      # input frames, frames of a clip, seconds of the continuation
LIMIT = 12000                           # characters; the benchmark's prompts have 5 140 to 11 845

INSTRUCTION = """You write the text prompt for a video world model that continues a short conditioning clip. The prompt is one JSON
object in exactly the format of the two examples at the end: the same keys, the same nesting, the same level of detail and
the same matter-of-fact tone. It describes the continuation only, which starts at 0:00 (the last conditioning frame) and
lasts {seconds} seconds.

Images:
1. The conditioning clip: four frames in time order; the last one is the state at 0:00.
2. The frame at 0:00 in full resolution.
3. What really happens next: eight frames of the continuation at equal steps, each labelled with its time.

A caption of the whole recording from the data set (it may be loose or partly wrong; the images decide):
"{caption}"

Rules:
- Describe what is visible and what really happens in the continuation, starting from the state at 0:00. Motion that is
  already under way at 0:00 continues; say which objects stay where they are; if nothing moves, say so.
- "actions" and "segments" cover 0:00-0:0{seconds} without gaps in one to four steps that follow the events; time ranges use
  whole seconds, written as in the examples ("0:00-0:01", "0:01-0:0{seconds}").
- "subjects": at most four entries, the objects that matter for the motion, each with its position at 0:00 and what it
  does; a group of similar bystanders is one entry. One short clause per field, as in the examples.
- Length is part of the format: the whole object has 6,500 to 9,000 characters (the examples have 9,400 and 5,700).
  Rough budget: each subject entry up to 800 characters, "background_setting" 350, "lighting" 450, "aesthetics" 500,
  "cinematography" 600, "actions" 900 and "segments" 1,300 in total.
- The camera is fixed. Fixed values: "resolution": {{"W": 1280, "H": 720}}, "aspect_ratio": "16,9", "duration": "0:0{seconds}", "fps": 24.
- Describe the picture as it looks. Do not mention images, frames, labels, a contact sheet, the caption or the examples.
- Answer with the JSON object only.

Example 1:
{example1}

Example 2:
{example2}
"""


class TooLong(ValueError):
    """An answer longer than any prompt of the benchmark; the retry tells the model its length."""

    def __init__(self, length):
        super().__init__(f"prompt of {length} characters, longer than any prompt of the benchmark")
        self.length = length


def frames_of(path):
    import av

    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(container.streams.video[0])]


def tile(frame, label, size=(640, 360)):
    import cv2

    out = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (150, 28), (0, 0, 0), -1)
    cv2.putText(out, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def images(full, work, sample_id):
    """The three images of a clip as PNG files in ``work``."""
    import cv2

    frames = frames_of(full)
    if len(frames) != FRAMES:
        raise ValueError(f"{full}: {len(frames)} frames")
    last = COND - 1
    cond = np.concatenate([tile(frames[i], f"{(i - last) / 24:+.2f} s") for i in (0, last // 3, 2 * last // 3, last)], axis=1)
    step = (FRAMES - COND) // 8
    picks = [last + step * k for k in range(1, 9)]
    cont = np.concatenate([np.concatenate([tile(frames[i], f"{(i - last) / 24:.2f} s") for i in picks[r * 4:r * 4 + 4]], axis=1)
                           for r in range(2)], axis=0)
    paths = []
    for name, image in (("cond", cond), ("start", frames[COND - 1]), ("cont", cont)):
        path = work / f"{sample_id}.{name}.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        paths.append(path)
    return paths


def check(text):
    """The model's answer -> the prompt (a JSON string with the keys of the format and the fixed values)."""
    obj = json.loads(text[text.find("{"):text.rfind("}") + 1])
    missing = [key for key in KEYS if key not in obj]
    if missing:
        raise ValueError(f"missing keys {missing}")
    if not (isinstance(obj["subjects"], list) and obj["subjects"] and all(isinstance(s, dict) for s in obj["subjects"])):
        raise ValueError("subjects must be a non-empty list of objects")
    for key in ("actions", "segments"):
        if not (isinstance(obj[key], list) and obj[key] and all(isinstance(a, dict) and a.get("description") for a in obj[key])):
            raise ValueError(f"{key} must be a non-empty list with descriptions")
    if not (isinstance(obj["temporal_caption"], str) and len(obj["temporal_caption"]) > 40):
        raise ValueError("temporal_caption too short")
    obj.update(resolution={"W": 1280, "H": 720}, aspect_ratio="16,9", duration=f"0:0{SECONDS}", fps=24)
    out = json.dumps({key: obj[key] for key in KEYS}, ensure_ascii=True)
    if len(out) > LIMIT:
        raise TooLong(len(out))
    return out


def one(args, row, examples, work):
    sample_id = row["sample_id"]
    caption = json.loads(row["prompt"])["temporal_caption"]
    result = {"sample_id": sample_id, "model": args.model}
    try:
        paths = images(args.data / "full" / f"{sample_id}.mp4", work, sample_id)
    except Exception as error:  # noqa: BLE001
        return {**result, "error": f"images: {error}"}
    last = work / f"{sample_id}.last"
    command = ["codex", "exec", "-m", args.model, "--skip-git-repo-check", "-s", "read-only", "--ephemeral", "--color", "never",
               "--output-last-message", str(last)]
    for path in paths:
        command += ["-i", str(path)]
    instruction = INSTRUCTION.format(caption=caption, example1=examples[0], example2=examples[1], seconds=SECONDS)
    note = ""
    for attempt in range(1, args.retries + 2):
        start = time.time()
        process = None
        try:
            if last.exists():
                last.unlink()
            process = subprocess.run(command, cwd=work, input=instruction + note, capture_output=True, text=True, timeout=args.timeout)
            text = last.read_text().strip() if last.exists() else process.stdout.strip()
            return {**result, "prompt": check(text), "seconds": round(time.time() - start, 1), "attempt": attempt}
        except TooLong as error:
            result.update(error=str(error), seconds=round(time.time() - start, 1), attempt=attempt)
            note = (f"\nA first draft for this clip had {error.length} characters, which is too long. Write at most 8,500 characters: "
                    "at most three subjects, one short clause per field, two or three steps in \"actions\" and \"segments\".\n")
        except Exception as error:  # noqa: BLE001 - recorded, then retried
            result.update(error=f"{type(error).__name__}: {str(error)[:300]}", seconds=round(time.time() - start, 1), attempt=attempt)
            if process is not None and process.stderr.strip():
                result["stderr"] = process.stderr.strip()[-300:]
            time.sleep(min(60, 10 * attempt))
    return result


def read_rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="the clip set of simulated_clips.py")
    parser.add_argument("--examples", required=True, help="source manifest of the benchmark's items (inputs_manifest.py)")
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="clips in this call (0: all)")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    out = args.data / "prompts_upsampled.jsonl"
    benchmark = {row["sample_id"]: row["prompt"] for row in read_rows(args.examples)}
    examples = [json.dumps(json.loads(benchmark[name]), ensure_ascii=True) for name in EXAMPLES]
    todo = {split: read_rows(args.data / f"prompts_src.{split}.jsonl") for split in ("train", "val")}
    done = {}
    if out.exists():
        for row in read_rows(out):
            if "prompt" in row:
                done[row["sample_id"]] = row["prompt"]
    cases = [row for split in ("train", "val") for row in todo[split] if row["sample_id"] not in done]
    if args.limit:
        cases = cases[:args.limit]
    print(f"{len(done)} clips done, {len(cases)} to do, {args.workers} workers", flush=True)
    lock, start, failed = threading.Lock(), time.time(), 0
    with tempfile.TemporaryDirectory(prefix="clip_prompts_") as temporary:
        work = Path(temporary)
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(one, args, row, examples, work) for row in cases]
            for index, future in enumerate(as_completed(futures), 1):
                result = future.result()
                with lock, open(out, "a") as handle:
                    handle.write(json.dumps(result, ensure_ascii=True) + "\n")
                if "prompt" in result:
                    done[result["sample_id"]] = result["prompt"]
                else:
                    failed += 1
                if index % 10 == 0 or index == len(futures):
                    print(f"  {index}/{len(futures)} ({failed} failed) after {time.time() - start:.0f} s", flush=True)
    if args.apply:
        missing = [row["sample_id"] for split in todo for row in todo[split] if row["sample_id"] not in done]
        if missing:
            raise SystemExit(f"{len(missing)} clips without a prompt (first: {missing[0]}); rerun")
        for split, items in todo.items():
            for row in items:
                row["metadata"]["prompt_style"] = f"benchmark format by {args.model}"
                row["prompt"] = done[row["sample_id"]]
            (args.data / f"prompts_src.{split}.up.jsonl").write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in items))
        lengths = sorted(len(row["prompt"]) for items in todo.values() for row in items)
        print(f"applied: {len(lengths)} prompts, characters median {lengths[len(lengths) // 2]} min {lengths[0]} max {lengths[-1]}")


if __name__ == "__main__":
    main()
