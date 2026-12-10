"""Evaluation curves of the Wan2.2 VideoReward runs against training GPU hours, and the paired comparisons of the paper.

    python curves.py FlowRDM=<run> DiffusionART=<run> Flow-GRPO-Fast=<run> DiffusionNFT=<run> [--budget 200] [--csv curves.csv]

A ``<run>`` is the trainer's output directory (``metrics.jsonl``, ``evaluation/step-N/``). Printed per method: every
evaluation (updates, training GPU hours, reward, VQ, MQ, TA; means over the evaluation prompts), the cost of an
update, and the last evaluation within the budget, which is the method's row of the paper's table. Against
DiffusionART, paired over the prompts (an evaluation uses one noise seed, so a prompt has the same initial noise in
every run; 95 % bootstrap interval, 10 000 resamples): at equal compute (the first DiffusionART evaluation with at
least 98 % of the method's GPU hours) and, for FlowRDM, at equal updates; and the GPU hours at which FlowRDM's curve
passes DiffusionART's last reward within the budget.

Reward = 0.2 VQ + 0.1 MQ + 0.7 TA on the fixed-normalized VideoReward scores. Training GPU hours = the trainer's
``cost/training_seconds`` (sampling, decoding, scoring and updates; evaluations are not counted) times the number of
GPUs. The first update after a resume also carries the loading of the checkpoint: an increment above three times the
median increment of a rollout's first update is replaced by that median.
"""

import argparse
import csv
import glob
import json
import os
import random

WEIGHTS = {"VQ": 0.2, "MQ": 0.1, "TA": 0.7}


def reward(scores):
    return sum(WEIGHTS[key] * scores[key] for key in WEIGHTS)


def evaluation_samples(run, step):
    """sample_id -> fixed-normalized scores of the evaluation at ``step``."""
    out = {}
    for directory in sorted(glob.glob(os.path.join(run, "evaluation", f"step-{step:09d}", "*"))):
        if not os.path.exists(os.path.join(directory, "manifest.json")):
            continue
        for path in sorted(glob.glob(os.path.join(directory, "rank-*.json"))):
            for sample in json.load(open(path)).get("samples", []):
                out[sample["sample_id"]] = sample["scores"]["fixed_normalized"]
    return out


def load_run(run, every=20):
    rows = [json.loads(line) for line in open(os.path.join(run, "metrics.jsonl")) if line.strip()]
    by_step = {row["train/optimizer_step"]: row for row in rows if "train/optimizer_step" in row}
    steps = sorted(by_step)
    gpus = by_step[steps[-1]]["cost/gpu_count"]
    increments = [(step, by_step[step]["cost/training_seconds"] - (by_step[step - 1]["cost/training_seconds"] if step - 1 in by_step else 0.0))
                  for step in steps]
    first_updates = sorted(value for step, value in increments if step % 2 == 1 and value > 0)
    median = first_updates[len(first_updates) // 2] if first_updates else None
    total, gpu_hours = 0.0, {0: 0.0}
    for step, value in increments:
        if median is not None and value > 3 * median:
            value = median
        total += value
        gpu_hours[step] = total * gpus / 3600
    evaluations = {}
    for directory in sorted(glob.glob(os.path.join(run, "evaluation", "step-*"))):
        step = int(directory.rsplit("-", 1)[1])
        samples = evaluation_samples(run, step) if step % every == 0 else None
        if samples:
            evaluations[step] = {"samples": samples, "reward": sum(reward(v) for v in samples.values()) / len(samples),
                                 **{key: sum(v[key] for v in samples.values()) / len(samples) for key in WEIGHTS},
                                 "gpu_hours": gpu_hours[step]}
    rounds = sorted(by_step[step + 2]["cost/training_seconds"] - by_step[step]["cost/training_seconds"]
                    for step in steps if step % 2 == 1 and step + 2 in by_step)
    rounds = [value for value in rounds if value > 0]
    per_update = rounds[len(rounds) // 2] * gpus / 3600 / 2 if rounds else None
    return {"evaluations": evaluations, "gpus": gpus, "gpu_hours_per_update": per_update}


def bootstrap_interval(differences, resamples=10000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def paired(a, b):
    """Mean difference a minus b of the reward over the shared prompts, with its interval."""
    ids = sorted(set(a) & set(b))
    differences = [reward(a[i]) - reward(b[i]) for i in ids]
    low, high = bootstrap_interval(differences)
    return sum(differences) / len(differences), low, high


def last_in_budget(run, budget):
    return max(step for step, e in run["evaluations"].items() if e["gpu_hours"] <= budget * 1.05)


def crossing(run, level):
    """GPU hours at which the curve of ``run`` first reaches ``level`` (linear between evaluations)."""
    points = sorted((e["gpu_hours"], e["reward"]) for e in run["evaluations"].values())
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y0 < level <= y1:
            return x0 + (level - y0) / (y1 - y0) * (x1 - x0)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="METHOD=RUN_DIR; the comparisons need a DiffusionART entry")
    parser.add_argument("--budget", type=float, default=200.0, help="training GPU hours shown")
    parser.add_argument("--every", type=int, default=20, help="evaluations at multiples of this many updates are read")
    parser.add_argument("--csv", default="")
    args = parser.parse_args()
    runs = {}
    for entry in args.runs:
        method, directory = entry.split("=", 1)
        runs[method] = load_run(directory, args.every)
    table = []
    for method, run in runs.items():
        print(f"{method}: {run['gpus']} GPUs, {run['gpu_hours_per_update']:.2f} GPU hours per update")
        for step, e in sorted(run["evaluations"].items()):
            shown = e["gpu_hours"] <= args.budget * 1.05
            table.append([method, run["gpus"], step, f"{e['gpu_hours']:.1f}", f"{e['reward']:.4f}", f"{e['VQ']:.4f}", f"{e['MQ']:.4f}",
                          f"{e['TA']:.4f}", len(e["samples"]), "yes" if shown else "no"])
            if shown:
                print(f"  {step:4d} updates {e['gpu_hours']:6.1f} GPU h  reward {e['reward']:+.3f}  VQ {e['VQ']:+.2f}  MQ {e['MQ']:+.2f}  TA {e['TA']:+.2f}")
    print(f"\nlast evaluation within {args.budget:.0f} training GPU hours:")
    for method, run in runs.items():
        step = last_in_budget(run, args.budget)
        e = run["evaluations"][step]
        print(f"  {method:16s} {step:4d} updates  VQ {e['VQ']:+.2f}  MQ {e['MQ']:+.2f}  TA {e['TA']:+.2f}  reward {e['reward']:+.2f}")
    if "DiffusionART" in runs:
        art = runs["DiffusionART"]
        for method, run in runs.items():
            if method == "DiffusionART":
                continue
            step = last_in_budget(run, args.budget)
            hours = run["evaluations"][step]["gpu_hours"]
            matches = [s for s, e in art["evaluations"].items() if s > 0 and e["gpu_hours"] >= 0.98 * hours]
            if matches:
                mean, low, high = paired(run["evaluations"][step]["samples"], art["evaluations"][min(matches)]["samples"])
                print(f"{method} at {step} updates minus DiffusionART at {min(matches)} (equal compute): {mean:+.3f} [{low:+.3f}, {high:+.3f}]")
            if method == "FlowRDM" and step in art["evaluations"]:
                mean, low, high = paired(run["evaluations"][step]["samples"], art["evaluations"][step]["samples"])
                print(f"{method} minus DiffusionART after {step} updates each: {mean:+.3f} [{low:+.3f}, {high:+.3f}]")
        if "FlowRDM" in runs:
            level = art["evaluations"][last_in_budget(art, args.budget)]["reward"]
            hours = crossing(runs["FlowRDM"], level)
            if hours is not None:
                print(f"FlowRDM passes DiffusionART's last reward ({level:+.3f}) after {hours:.0f} training GPU hours")
    if args.csv:
        with open(args.csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["method", "gpus", "updates", "gpu_hours", "reward", "vq", "mq", "ta", "n_prompts", "shown"])
            writer.writerows(table)


if __name__ == "__main__":
    main()
