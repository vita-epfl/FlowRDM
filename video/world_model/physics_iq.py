"""Physics-IQ (Verified) numbers of the paper from the outputs of the official evaluator.

A run is one set of 198 generated continuations, scored by ``physiq/run_physics_iq.py`` of the benchmark under an
evaluation name. Per item (scenario and view) the Verified score is the benchmark's own (``IQTable``): each of the
four metrics divided by the item's physical variance (the pixel error inverted), clipped to [0, 1], averaged, times
100; the mean over the items of a run is the run's reported score.

``table``      the four-run protocol: the Verified score of each run of a model, their mean and standard deviation, the
               four component scores averaged over the runs, and paired differences between models (per item the mean
               over the runs of each model, 95 % bootstrap interval over the items). The first model is the base.

    python physics_iq.py table --benchmark <checkout> --results <evaluator output folder> --descriptions <descriptions.csv> \
        "Cosmos3-Nano=nano-base-s{seed}" "FlowRDM=nano-flowrdm-s{seed}" --seeds 0 1 2 3 [--pair FlowRDM DiffusionART]

``best-of-n``  one of N samples per item without ground truth: the sample that agrees most with the other samples of
               the item. The four metrics are computed between every pair of samples at 960 x 540; per sample and
               metric the mean over the other samples; per metric the rank among the N (a smaller pixel error ranks
               higher, ties share the average rank); the sample with the largest sum of the four ranks is picked. The
               selection reads the generated videos and the evaluator's masks of them, and nothing else of the
               benchmark's data; the evaluator's results are read after it, to print the score of the picked set.
               ``--pick-out`` copies the picked videos into a folder for the official evaluator, whose score is the
               number to report.

    python physics_iq.py best-of-n --benchmark <checkout> --data <physics-IQ-benchmark-verified> --results <folder> \
        --inputs <folder of the evaluator's input folders> --descriptions <descriptions.csv> --runs <name> ... \
        --out picks.json [--pick-out <dir>] [--procs 12]     # a process holds the N samples of an item: about 8 GB for N = 8

A model's entry is ``LABEL=PATTERN`` with ``{seed}`` in the pattern, or ``LABEL=NAME[,NAME...]`` with the runs to
average (the test-time table averages two training runs at one sampling seed); a run name is the evaluation name given
to the evaluator. Ties go to the run named first (the paper lists the sampling seeds 42, 0, ..., 6).
"""

import argparse
import csv
import json
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

VIEWS = ["perspective-left", "perspective-center", "perspective-right"]
METRICS = ("spatial_iou_v1", "spatiotemporal_iou_v1", "weighted_spatial_iou_v1", "v1_mse")
PARTS = {"ST": "spatiotemporal_iou_v1", "S": "spatial_iou_v1", "WS": "weighted_spatial_iou_v1", "MSE": "v1_mse"}
GEOMETRY = (960, 540)   # best of N: width and height of the compared frames, a quarter of the benchmark's 3840 x 2160
FRAMES = 120            # the five scored seconds


def item_names(descriptions):
    """(scene file, view) -> item name (the stem of the generated video) from the descriptions CSV."""
    out = {}
    for row in csv.DictReader(open(descriptions)):
        if "_take-1_" not in row["scenario"]:
            continue
        name = row["generated_video_name"][:-4]
        _, rest = name.split("_", 1)
        view, scene = rest.split("_", 1)
        out[(scene + ".mp4", view)] = name
    return out


def run_scores(csv_path, names):
    """A run's metrics CSV -> (official Verified score, item -> {final, the four component scores}), all scores times
    100."""
    from physiq.calculate_iq_score_stable import IQTable, clip

    table = IQTable.from_csv(str(csv_path))
    frame = table.df
    scores = clip(table.compute_scores_scenario_by_view())           # rows: scenario-major, view-minor
    official = float(table.get_output_dict()["final_score_view"]) * 100
    items = {}
    for s in range(len(frame)):
        for v, view in enumerate(VIEWS):
            row = scores.iloc[s * len(VIEWS) + v]
            items[names[(frame["scenario"].iloc[s], view)]] = {
                "final": 100 * float(row["final_arithmetic"]), **{metric: 100 * float(row[f"{metric}_score"]) for metric in METRICS}}
    return official, items


def results_csv(results, name):
    path = Path(results) / "physics-IQ-benchmark-verified" / "results" / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"no results for {name}: {path}")
    return path


def bootstrap_interval(values, n=10000, seed=0):
    """95 % interval of the mean of ``values`` under resampling."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ----------------------------------------------------------------------------------------------- four-run table
def four_run_table(models, seeds, loader):
    """``models``: [(label, pattern)]; ``loader(name)`` -> (official, items). Returns (table, per-item run means)."""
    table, per_item = {}, {}
    for label, pattern in models:
        names = [pattern.format(seed=seed) for seed in seeds] if "{seed}" in pattern else pattern.split(",")
        runs = [loader(name) for name in names]
        items = sorted(runs[0][1])
        scores = np.array([np.mean([run[1][name]["final"] for name in items]) for run in runs])
        parts = {key: float(np.mean([[run[1][name][metric] for name in items] for run in runs])) for key, metric in PARTS.items()}
        per_item[label] = np.array([[run[1][name]["final"] for name in items] for run in runs]).mean(0)
        table[label] = {"runs": [float(run[0]) for run in runs], "mean": float(scores.mean()),
                        "sd": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0, "parts": parts, "items": len(items)}
    return table, per_item


def command_table(args):
    names = item_names(args.descriptions)
    models = [model.split("=", 1) for model in args.models]
    table, per_item = four_run_table(models, args.seeds, lambda name: run_scores(results_csv(args.results, name), names))
    print(f"seeds {' '.join(args.seeds)}; {table[models[0][0]]['items']} items; components: {' '.join(PARTS)}")
    for label, _ in models:
        row = table[label]
        print(f"{label:34s} " + " ".join(f"{row['parts'][key]:5.1f}" for key in PARTS) + f"   {row['mean']:.2f} +- {row['sd']:.2f}   runs "
              + " / ".join(f"{value:.2f}" for value in row["runs"]))
    base = models[0][0]
    for a, b in [(label, base) for label, _ in models[1:]] + list(zip(args.pair[0::2], args.pair[1::2])):
        difference = per_item[a] - per_item[b]
        low, high = bootstrap_interval(difference)
        print(f"  {a} minus {b}: {difference.mean():+.2f} [{low:+.2f}, {high:+.2f}]")
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=1))


# ------------------------------------------------------------------------------------------------- best of N
def load_samples(name, runs, data, inputs):
    """The N samples of an item at ``GEOMETRY``, cut to the shortest: the masks that the evaluator cached for each run
    (it derives them from the generated video alone) and the frames in [0, 1]."""
    from physiq.calculate_and_write_metrics_to_csv import load_and_resize_video

    item, rest = name.split("_", 1)
    view, scene = rest.split("_", 1)
    masks, frames = [], []
    for run in runs:
        mask_path = Path(data) / "video-masks/generated" / run / "24FPS" / f"{item}_video-masks_24FPS_{view}_take-1_{scene}.mp4"
        masks.append(load_and_resize_video(str(mask_path), 0, FRAMES, GEOMETRY, normalize=False)[:, :, :, 0] > 127)
        video = load_and_resize_video(str(Path(inputs) / run / f"{name}.mp4"), 0, FRAMES, GEOMETRY, normalize=False)
        frames.append(video.astype(np.float32) / 255.0)
    count = min(mask.shape[0] for mask in masks)
    return [mask[:count] for mask in masks], [frame[:count] for frame in frames]


def pairwise_item(job):
    """The four metrics between every pair of samples of an item, metric x sample x sample (NaN on the diagonal), in
    the order spatiotemporal, spatial, weighted spatial, pixel error. Reads the generated videos and their masks."""
    name, runs, data, inputs, benchmark = job
    if benchmark not in sys.path:   # a worker started without the parent's module path
        sys.path.insert(0, benchmark)
    from physiq.calculate_and_write_metrics_to_csv import (compute_weighted_spatial_iou, spatial_binary_masks,
                                                           spatiotemporal_iou_per_frame, weighted_spatial_mask)

    masks, frames = load_samples(name, runs, data, inputs)
    spatial = [spatial_binary_masks(mask) for mask in masks]
    weighted = [weighted_spatial_mask(mask) for mask in masks]
    out = np.full((4, len(runs), len(runs)), np.nan)
    for a in range(len(runs)):
        for b in range(a + 1, len(runs)):
            out[0, a, b] = out[0, b, a] = float(np.mean(spatiotemporal_iou_per_frame(masks[a], masks[b])))
            out[1, a, b] = out[1, b, a] = float(spatiotemporal_iou_per_frame(spatial[a][None], spatial[b][None])[0])
            out[2, a, b] = float(compute_weighted_spatial_iou(weighted[a], weighted[b]))   # not symmetric
            out[2, b, a] = float(compute_weighted_spatial_iou(weighted[b], weighted[a]))
            out[3, a, b] = out[3, b, a] = float(((frames[a] - frames[b]) ** 2).mean())
    return name, out


def ranks(values):
    """Ranks 1..N of the values: the larger value has the higher rank, equal values share the average rank."""
    values = np.asarray(values, dtype=float)
    rank = np.empty(len(values))
    rank[np.argsort(values, kind="stable")] = np.arange(1, len(values) + 1)
    for value in np.unique(values):
        same = values == value
        rank[same] = rank[same].mean()
    return rank


def rank_sum(matrices):
    """The sum of the four ranks of every sample from the pairwise metrics of an item (``pairwise_item``)."""
    mean = np.nanmean(matrices, axis=2)          # metric x sample: the mean over the other samples
    return ranks(mean[0]) + ranks(mean[1]) + ranks(mean[2]) + ranks(-mean[3])


def rank_sum_item(job):
    name, matrices = pairwise_item(job)
    return name, rank_sum(matrices).tolist()


def pick(values):
    """Index of the sample with the largest value; the first one on a tie."""
    return max(range(len(values)), key=lambda index: values[index])


def command_best_of_n(args):
    names = item_names(args.descriptions)
    items = sorted(names.values())
    jobs = [(name, args.runs, args.data, args.inputs, os.path.abspath(args.benchmark)) for name in items]
    with Pool(args.procs) as pool:      # the selection: made before a file of the evaluator's results is opened
        sums = dict(pool.imap_unordered(rank_sum_item, jobs, chunksize=2))
    picks = {name: args.runs[pick(sums[name])] for name in items}
    official, per_run = {}, {}
    for run in args.runs:
        official[run], per_run[run] = run_scores(results_csv(args.results, run), names)
        print(f"{run:44s} {official[run]:6.2f}")
    scores = np.array([official[run] for run in args.runs])
    print(f"Verified over {len(scores)} runs: mean {scores.mean():.2f}, sd {scores.std(ddof=1) if len(scores) > 1 else 0:.2f}")
    picked = np.array([per_run[picks[name]][name]["final"] for name in items])
    mean = np.array([[per_run[run][name]["final"] for run in args.runs] for name in items]).mean(1)
    low, high = bootstrap_interval(picked - mean, n=4000)
    print(f"pick of {len(args.runs)}: {picked.mean():.2f} over {len(items)} items "
          f"({picked.mean() - mean.mean():+.2f} [{low:+.2f}, {high:+.2f}] over the mean of the samples)")
    record = {"runs": args.runs, "official_verified": official, "rank_sums": {name: sums[name] for name in items},
              "picks": picks, "picked_verified": float(picked.mean())}
    Path(args.out).write_text(json.dumps(record, indent=1))
    if args.pick_out:
        target = Path(args.pick_out) / "5s"
        target.mkdir(parents=True)
        for name, run in picks.items():
            shutil.copyfile(Path(args.inputs) / run / f"{name}.mp4", target / f"{name}.mp4")
        print(f"{len(picks)} picked videos -> {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("table", "best-of-n"))
    parser.add_argument("models", nargs="*", help="table: LABEL=PATTERN with {seed}, or LABEL=NAME[,NAME...]")
    parser.add_argument("--benchmark", required=True, help="checkout of the Physics-IQ benchmark (its physiq package)")
    parser.add_argument("--results", required=True, help="the evaluator's output folder")
    parser.add_argument("--descriptions", required=True)
    parser.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3"])
    parser.add_argument("--pair", nargs="*", default=[], help="table: LABEL_A LABEL_B [...]: A minus B")
    parser.add_argument("--runs", nargs="+", default=[], help="best-of-n: evaluation names of the N runs")
    parser.add_argument("--data", help="best-of-n: the benchmark's data folder (physics-IQ-benchmark-verified)")
    parser.add_argument("--inputs", help="best-of-n: folder that holds the evaluator's input folder of every run")
    parser.add_argument("--out", default="")
    parser.add_argument("--pick-out", default="")
    parser.add_argument("--procs", type=int, default=12)
    args = parser.parse_intermixed_args()   # the models may follow the options
    sys.path.insert(0, os.path.abspath(args.benchmark))
    if args.command == "table":
        if not args.models:
            parser.error("table needs LABEL=PATTERN entries")
        command_table(args)
    else:
        if len(args.runs) < 2 or not (args.data and args.inputs and args.out):
            parser.error("best-of-n needs --runs (two or more), --data, --inputs and --out")
        command_best_of_n(args)


if __name__ == "__main__":
    main()
