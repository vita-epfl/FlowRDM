"""The weights of the paper's runs: download, check and load.

The folder ``robot/`` of the weight repository on the Hugging Face Hub holds run folders as the recipes write them, so a downloaded file is where
the recipes read it:

    tracking/<motion>_<method>_s<seed>/model_<iteration>.pt
        read by ``recipes/tracking.sh evaluate <motion> <method> <seed>``
    manipulation/<task>_<method>_s<seed>/checkpoints/step_<steps>/policy/{config.json, model.safetensors}
        read by ``recipes/manipulation_evaluate.sh <task> <method> <seed>``
    manifest.json
        every file with its size, sha256, motion or task, method, seed, iteration, environment steps and the
        evaluation stored for it

    python robot/weights.py list     [filters]                  the files of the repository that match
    python robot/weights.py download [filters] [--runs DIR]     into DIR (default: $RUNS); every file is checked
    python robot/weights.py check    [filters] [--runs DIR]     the files already in DIR against the manifest

    filters: --part tracking|manipulation  --motion <file name>  --task <name>  --method flowrdm|fpo|ppo
             --seed <n>  --iteration <n>

A run of the same motion or task, method and seed has files of the same names. ``download`` lists the files that
exist and are not the files of the repository and downloads nothing; ``--replace`` overwrites them. The Hub client
keeps its bookkeeping in ``DIR/.cache/huggingface``.

In Python (with ``robot/`` on the path), ``tracking_checkpoint`` reads a tracking checkpoint and ``manipulation_policy``
builds a manipulation policy with the classes of fpo-control; it follows ``load_policy`` of
``manipulation_experiments/eval_checkpoint.py`` of amazon-far/fpo-control at commit 8f460e4.

The repository is private: log in on an account that has access (``hf auth login``, with older versions of
huggingface_hub ``huggingface-cli login``) or set ``HF_TOKEN``. ``FLOWRDM_ROBOT_WEIGHTS`` or ``--repository`` names
another repository with this folder. Downloading needs the package ``huggingface_hub``.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPOSITORY = os.environ.get("FLOWRDM_ROBOT_WEIGHTS", "epfl-vita/flowrdm-weights")
FOLDER = "robot"          # the folder of this part in the repository, which holds the weights of every part
FILTERS = {"part": str, "motion": str, "task": str, "method": str, "seed": int, "iteration": int}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(repository=REPOSITORY, revision=None):
    """The entries of ``manifest.json`` of the weight repository, one per file."""
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(repository, f"{FOLDER}/manifest.json", revision=revision)).read_text())["files"]


def select(files, **filters):
    """The entries whose fields equal the given filters; a filter that is ``None`` matches every entry."""
    unknown = set(filters) - set(FILTERS)
    if unknown:
        raise ValueError(f"unknown filter {sorted(unknown)}; the filters are {sorted(FILTERS)}")
    wanted = {name: value for name, value in filters.items() if value is not None}
    return [entry for entry in files if all(entry.get(name) == value for name, value in wanted.items())]


def difference(entry, runs):
    """What is wrong with the file of ``entry`` under ``runs``, or ``None`` if it is the file of the manifest."""
    path = Path(runs) / entry["path"]
    if not path.is_file():
        return "missing"
    if path.stat().st_size != entry["bytes"]:
        return f"{path.stat().st_size} bytes instead of {entry['bytes']}"
    if sha256(path) != entry["sha256"]:
        return "sha256 differs"
    return None


def hub_file(repository, name, directory, revision=None):
    """Download the file ``name`` of this part's folder of the repository to ``directory/name``."""
    from huggingface_hub import hf_hub_download

    source = Path(hf_hub_download(repository, f"{FOLDER}/{name}", revision=revision, local_dir=directory))
    target = Path(directory) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, target)
    try:
        os.removedirs(source.parent)             # the emptied folders FOLDER/... under the directory
    except OSError:
        pass
    return target


def download(files, runs, repository=REPOSITORY, revision=None, fetch=None, replace=False):
    """Download the entries into ``runs`` and check each file against the manifest. A file that is already there and
    equal is kept. Files that are there and differ, such as the checkpoints of an own run of the same name, raise
    ``FileExistsError`` before anything is downloaded, unless ``replace`` is set, which removes them first.
    ``fetch(path in the repository)`` replaces the download from the Hub. Returns the local paths."""
    if fetch is None:
        def fetch(name):
            hub_file(repository, name, runs, revision)

    problems = {entry["path"]: difference(entry, runs) for entry in files}
    differing = [f"{Path(runs) / path} ({problem})" for path, problem in problems.items() if problem not in (None, "missing")]
    if differing and not replace:
        raise FileExistsError("these files exist and are not the files of the weight repository:\n  " + "\n  ".join(differing) +
                              "\ndownload into another run directory (--runs) or overwrite them with --replace")
    for entry in files:
        path = Path(runs) / entry["path"]
        if problems[entry["path"]] is None:
            continue
        if problems[entry["path"]] != "missing":
            path.unlink()
        fetch(entry["path"])
        problem = difference(entry, runs)
        if problem is not None:
            raise RuntimeError(f"{entry['path']}: {problem} after the download")
    return [Path(runs) / entry["path"] for entry in files]


def tracking_checkpoint(path, device="cpu"):
    """A tracking checkpoint as the runner wrote it, a dictionary with

    ``model_state_dict``                  actor and critic. In a checkpoint of a flow policy (FlowRDM, FPO++) from
                                          iteration 500 on, the actor entries are the exponential moving average of
                                          the trained actor: the weights that the evaluation uses.
    ``obs_norm_state_dict``,              running statistics of the policy and critic observations
    ``privileged_obs_norm_state_dict``
    ``iter``                              the iteration
    ``optimizer_state_dict``,             the training state; ``ema_state_dict`` holds the same average as the actor
    ``ema_state_dict`` (flow policies)    entries and is not applied again

    Only tensors and plain values are read. ``isaaclab/evaluate.py`` and ``isaaclab/evaluate_ppo.py`` load the first
    three into the released runner."""
    import torch

    return torch.load(path, map_location=device, weights_only=True)


def manipulation_policy(folder, device="cuda"):
    """The policy saved in ``folder`` (``.../checkpoints/step_<steps>``, holding ``policy/config.json`` and
    ``policy/model.safetensors``) as a ``FlowMatchingPolicy`` of fpo-control, whose ``manipulation_experiments`` folder
    has to be on the path. It follows ``load_policy`` of the released ``eval_checkpoint.py`` without a weight average:
    fine-tuning keeps none, the file holds the trained network and the normalization statistics, and the
    configuration records the chunk of 16 actions and the 10 sampler steps of the runs.

    The policy is returned as ``load_policy`` returns it: in training mode, and with a weight-average object that the
    constructor builds from the initial weights and that is not loaded (``enable_ema`` must not be called). To play
    it, call ``eval()``, ``init_action_buffers(<number of environments>)`` and ``reset()`` before the first
    ``select_action(observation, zero_sampling=True)``, as ``manipulation/evaluate.py`` and the released loops do."""
    from safetensors.torch import load_file
    from src.flow_model import FlowMatchingPolicy
    from src.flow_model_config import FlowMatchingConfig

    policy_dir = Path(folder) / "policy"
    settings = json.loads((policy_dir / "config.json").read_text())
    for name in ("type", "normalization_mapping"):
        settings.pop(name)
    config = FlowMatchingConfig(**settings)
    config.image_features = [name for name in config.input_features if "image" in name]
    config.state_features = [name for name in config.input_features if "state" in name or "pos" in name]
    policy = FlowMatchingPolicy(config, dataset_stats=None)
    policy.load_state_dict(load_file(str(policy_dir / "model.safetensors"), device=device), strict=True)
    return policy.to(device)


def describe(entry):
    """One line of ``list``: the path and the evaluation stored for the file."""
    line = f"{entry['path']}  {entry['bytes'] / 1e6:.1f} MB"
    if "evaluation" in entry and entry["evaluation"]["mean_return"] is not None:
        line += f"  return {entry['evaluation']['mean_return']:.2f}"
    if "success_rate_in_training" in entry:
        line += f"  success rate {entry['success_rate_in_training']['value']:.3f}"
    if "note" in entry:
        line += f"  ({entry['note']})"
    return line


def main(argv=None):
    parser = argparse.ArgumentParser(description="The weights of the paper's runs of the robot experiments.")
    parser.add_argument("action", choices=["list", "download", "check"])
    parser.add_argument("--repository", default=REPOSITORY, help="Weight repository on the Hugging Face Hub.")
    parser.add_argument("--revision", default=None, help="Commit, branch or tag of the weight repository.")
    parser.add_argument("--runs", default=os.environ.get("RUNS"), help="Run directory of the recipes (default: $RUNS).")
    parser.add_argument("--replace", action="store_true", help="download: overwrite a file that exists and differs.")
    for name, kind in FILTERS.items():
        parser.add_argument(f"--{name}", type=kind, default=None)
    args = parser.parse_args(argv)
    files = select(read_manifest(args.repository, args.revision), **{name: getattr(args, name) for name in FILTERS})
    if not files:
        parser.error("no file of the repository matches the filters")
    if args.action == "list":
        for entry in files:
            print(describe(entry))
        print(f"{len(files)} files, {sum(entry['bytes'] for entry in files) / 1e9:.2f} GB")
        return 0
    if not args.runs:
        parser.error("give --runs or set RUNS")
    if args.action == "download":
        try:
            download(files, args.runs, args.repository, args.revision, replace=args.replace)
        except FileExistsError as error:
            print(error)
            return 1
        print(f"{len(files)} files in {args.runs}, each equal to the manifest")
        return 0
    wrong = [(entry["path"], problem) for entry in files if (problem := difference(entry, args.runs)) is not None]
    for path, problem in wrong:
        print(f"{path}: {problem}")
    print(f"{len(files) - len(wrong)} of {len(files)} files equal the manifest")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
