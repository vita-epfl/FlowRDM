"""Prompts of the Wan2.2 release-setting runs: Movie Gen Video Bench through the prompt extension of the Wan2.2 release.

``split``     the benchmark's 1 003 prompts (``MovieGenVideoBenchWithTag.csv``) into the 128 evaluation prompts
              (``evaluation_rows.txt``) and the 875 training prompts; a row is ``{id: mgb<row>, prompt, concept,
              motion_level}``.

    python prompts.py split --benchmark <MovieGenVideoBenchWithTag.csv> --out <dir>

``extend``    the prompt extension that ``generate.py --use_prompt_extend --prompt_extend_method local_qwen
              --prompt_extend_target_lang en`` of the release performs: Qwen2.5-14B-Instruct with the release's English
              system prompt for text-to-video and ``generate(max_new_tokens=512)`` under the model's own generation
              config. Prompts run in left-padded batches with a seeded sampler (``seed + shard``); an empty answer
              falls back to the raw prompt, as in the release. The paper's prompts: four shards, batch 8, seed 0.

    python prompts.py extend --wan22 <checkout of Wan2.2> --model <Qwen2.5-14B-Instruct> --src raw.jsonl --out ext.jsonl \
        [--shard I --shards N]        # with N > 1 the output is ext.jsonl.shard<I>of<N>; concatenate in order

``manifest``  extended rows -> the source manifest of ``python -m visual_rl.models.wan22_assets`` (rows ``{sample_id,
              prompt, metadata{raw_prompt, concept, motion_level}}``), which caches the text conditioning and writes
              the manifest that the recipes name.

    python prompts.py manifest --src ext.jsonl --out prompts_src.jsonl
"""

import argparse
import csv
import json
import os
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent


def evaluation_rows():
    rows = []
    for line in (HERE / "evaluation_rows.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            rows += [int(item) for item in line.split()]
    return rows


def split(args):
    with open(args.benchmark, newline="") as handle:
        rows = [{"id": f"mgb{index:04d}", "prompt": row["prompt"], "concept": row["concept"], "motion_level": row["motion_level"]}
                for index, row in enumerate(csv.DictReader(handle))]
    held_out = set(evaluation_rows())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in (("evaluation_raw.jsonl", [row for index, row in enumerate(rows) if index in held_out]),
                        ("train_raw.jsonl", [row for index, row in enumerate(rows) if index not in held_out])):
        (out / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items))
        print(f"{len(items)} prompts -> {out / name}")


def system_prompt(wan22):
    """The release's English system prompt for text-to-video, from its constants file alone."""
    for name in ("wan", "wan.utils"):
        package = types.ModuleType(name)
        package.__path__ = [f"{wan22}/{name.replace('.', '/')}"]
        sys.modules[name] = package
    from wan.utils.system_prompt import T2V_A14B_EN_SYS_PROMPT

    return T2V_A14B_EN_SYS_PROMPT


def extend(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in open(args.src) if line.strip()][args.shard::args.shards]
    out = args.out if args.shards == 1 else f"{args.out}.shard{args.shard}of{args.shards}"
    done = {row["id"] for row in map(json.loads, open(out))} if os.path.exists(out) else set()
    todo = [row for row in rows if row["id"] not in done]
    print(f"[extend] shard {args.shard}/{args.shards}: {len(todo)} of {len(rows)} to do -> {out}", flush=True)
    if not todo:
        return
    system = system_prompt(args.wan22)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", attn_implementation="sdpa").to("cuda").eval()
    torch.manual_seed(args.seed + args.shard)
    start = time.time()
    with open(out, "a") as handle:
        for first in range(0, len(todo), args.batch):
            chunk = todo[first:first + args.batch]
            texts = [tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": row["prompt"]}],
                                                   tokenize=False, add_generation_prompt=True) for row in chunk]
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=512)
            answers = tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for row, answer in zip(chunk, answers):
                answer = " ".join(answer.split())
                handle.write(json.dumps(dict(row, raw_prompt=row["prompt"], prompt=answer or row["prompt"], extended=bool(answer)),
                                        ensure_ascii=False) + "\n")
            handle.flush()
    print(f"[extend] {len(todo)} prompts in {time.time() - start:.0f} s", flush=True)


def manifest(args):
    rows = [json.loads(line) for line in open(args.src) if line.strip()]
    lines = [{"sample_id": row["id"], "prompt": row["prompt"],
              "metadata": {"raw_prompt": row["raw_prompt"], "concept": row["concept"], "motion_level": row["motion_level"]}}
             for row in rows]
    Path(args.out).write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    print(f"{len(lines)} rows -> {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("split")
    sub.add_argument("--benchmark", required=True)
    sub.add_argument("--out", required=True)
    sub = commands.add_parser("extend")
    sub.add_argument("--wan22", required=True)
    sub.add_argument("--model", required=True)
    sub.add_argument("--src", required=True)
    sub.add_argument("--out", required=True)
    sub.add_argument("--shard", type=int, default=0)
    sub.add_argument("--shards", type=int, default=1)
    sub.add_argument("--batch", type=int, default=8)
    sub.add_argument("--seed", type=int, default=0)
    sub = commands.add_parser("manifest")
    sub.add_argument("--src", required=True)
    sub.add_argument("--out", required=True)
    args = parser.parse_args()
    {"split": split, "extend": extend, "manifest": manifest}[args.command](args)


if __name__ == "__main__":
    main()
