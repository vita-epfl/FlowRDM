"""Released adapters in the trainer: load one into the policy of its recipe and repeat a training run's evaluation on it.

    python -m visual_rl.flowrdm.released --config configs/flowrdm/sd3_multireward_flowrdm.yaml \
        --weights /abs/weights/sd3_multireward_flowrdm --output-dir /abs/outputs/eval_sd3_multireward_flowrdm/run

The evaluation is the one a training run performs every 50 updates (``backends/sd3.py``, ``evaluate``): the rows of the
recipe's evaluation manifest, its deterministic sampler, noise seeded per row, its rewards. The output has the files of
a training run: ``evaluation/step-<update>/adapter/`` with one image per row, ``manifest.json`` and ``summary.json``.

A training run on N GPUs evaluates the rows ``r, r + N, ...`` on GPU ``r``. ``--shards N`` splits the rows the same way,
so that every row is batched with the rows it was batched with in the run; ``--worker i --workers n`` evaluates the
shards ``i, i + n, ...`` in this process (``scripts/flowrdm/evaluate.sh`` starts one worker per GPU), and
``--publish-only`` merges the finished shards. Shards that are already complete are kept, so a stopped evaluation
continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from ..config import ConfigError, load_config

DIRECTORY = "adapter"  # evaluation/step-<update>/adapter: a training run names this folder by a random id
WEIGHTS = "adapter_model.safetensors"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def stored_record(folder):
    """The entry of the adapter in the manifest that ``scripts/flowrdm/weights.py`` puts next to the folders, after
    checking the folder's files against it; None when there is no manifest (an adapter exported from an own run)."""
    folder = Path(folder)
    path = folder.parent / "manifest.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entry = manifest.get("weights", {}).get(folder.name)
    if entry is None:
        return None
    for record in manifest.get("files", []):
        if record.get("weights") != folder.name:
            continue
        file = folder.parent / record["path"]
        if not file.is_file() or file.stat().st_size != record["bytes"] or _sha256(file) != record["sha256"]:
            raise ValueError(f"{file} differs from the manifest {path}: download it again")
    return entry


def load_adapter(policy, folder, *, revision=None):
    """Put the LoRA tensors of an adapter folder into ``policy`` and return their number.

    ``policy`` is the PEFT model that ``models.finetune.prepare_policy`` builds for a recipe; ``folder`` holds
    ``adapter_config.json`` and ``adapter_model.safetensors`` as ``visual_rl.export`` writes them. The adapter must be
    the recipe's LoRA: the same rank, scale and target modules, the base revision ``revision`` when given, and exactly
    the LoRA tensors of the policy by name, shape and type. Nothing is merged; the base weights are not touched.
    """
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    folder = Path(folder)
    live = getattr(policy, "peft_config", {}).get("default")
    if live is None:
        raise ValueError("the policy has no LoRA: an adapter loads into a recipe with model.options.finetune.mode lora")
    try:
        config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        state = load_file(folder / WEIGHTS)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{folder} is not an adapter folder (adapter_config.json, {WEIGHTS}): {exc}") from exc
    theirs = (config.get("peft_type"), config.get("r"), config.get("lora_alpha"), sorted(config.get("target_modules") or ()),
              bool(config.get("use_rslora")), bool(config.get("use_dora")), config.get("bias", "none"),
              bool(config.get("rank_pattern")), bool(config.get("alpha_pattern")))
    ours = ("LORA", live.r, live.lora_alpha, sorted(live.target_modules), bool(live.use_rslora), bool(live.use_dora),
            live.bias, False, False)
    if theirs != ours:
        raise ValueError(f"the adapter is not the LoRA of this recipe: adapter {theirs}, recipe {ours}")
    if revision is not None and config.get("revision") not in (None, revision):
        raise ValueError(f"the adapter was trained on base revision {config.get('revision')}, the recipe names {revision}")
    expected = get_peft_model_state_dict(policy)
    if state.keys() != expected.keys():
        missing, extra = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
        raise ValueError(f"the adapter's tensors are not the policy's LoRA tensors: missing {missing[:2]}, unknown {extra[:2]}")
    for name, tensor in state.items():
        if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
            raise ValueError(f"adapter tensor {name}: {tuple(tensor.shape)} {tensor.dtype}, the policy has "
                             f"{tuple(expected[name].shape)} {expected[name].dtype}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"adapter tensor {name} has non-finite values")
    set_peft_model_state_dict(policy, state)
    loaded = get_peft_model_state_dict(policy)
    if any(not torch.equal(loaded[name].cpu(), tensor) for name, tensor in state.items()):
        raise ValueError("the policy does not hold the adapter's tensors after loading")
    return len(state)


def _shard_file(directory, shard):
    return directory / f"rank-{shard:05d}.json"


def _shard_done(directory, shard, indices):
    try:
        payload = json.loads(_shard_file(directory, shard).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return payload.get("indices") == list(indices) and len(payload.get("samples", ())) == len(indices)


def _dataset(c):
    from ..data import PromptDataset
    from ..rewards.image_factory import validate_reward_prompts

    if not c.evaluation.manifest:
        raise ConfigError("the recipe has no evaluation manifest")
    dataset = PromptDataset.load(c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i")
    validate_reward_prompts(c.reward, [row.text for row in dataset.rows], metadata=[row.metadata for row in dataset.rows])
    return dataset


def evaluate_shards(c, weights, *, step, shards=1, selected=None):
    """Evaluate the shards ``selected`` (default: all ``shards``) of the recipe's evaluation rows with the adapter.

    Shard ``s`` holds the rows ``s, s + shards, ...`` and writes ``rank-<s>.json`` with its samples, as rank ``s`` of a
    training run on ``shards`` GPUs does. Returns the evaluation directory.
    """
    from ..backends import sd3
    from ..training.checkpoint import _atomic_json
    from ..training.image_contracts import tf32_policy

    sd3.validate_config(c)
    if c.algorithm.name != "diffusionart":
        raise ConfigError("adapter evaluation covers the DiffusionART and FlowRDM recipes (algorithm.name: diffusionart)")
    if type(shards) is not int or shards < 1:
        raise ValueError("shards must be a positive integer")
    selected = tuple(range(shards)) if selected is None else tuple(selected)
    if len(set(selected)) != len(selected) or any(type(s) is not int or not 0 <= s < shards for s in selected):
        raise ValueError("selected shards must be distinct integers below shards")
    dataset = _dataset(c)
    root = Path(c.runtime.output_dir)
    directory = root / "evaluation" / f"step-{step:09d}" / DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    rows = len(dataset.rows)
    pending = [s for s in selected if not _shard_done(directory, s, range(s, rows, shards))]
    if not pending:
        return directory
    with ExitStack() as resources:
        resources.enter_context(tf32_policy(c.training.allow_tf32))
        torch.manual_seed(c.seed)
        random.seed(c.seed)
        np.random.seed(c.seed)
        parts = sd3.load_components(c)
        for scorer in parts.scorer.modules():
            close = getattr(scorer, "close", None)
            if callable(close):
                resources.callback(close)
        load_adapter(parts.adapter.trainable_module, weights, revision=c.model.revision)
        for shard in pending:
            indices = tuple(range(shard, rows, shards))
            samples = sd3.evaluate(c, parts, dataset, step, root, indices=indices, directory=directory, publish=False)
            _atomic_json(_shard_file(directory, shard),
                         {"samples": [sample.to_dict() for sample in samples], "indices": list(indices)})
    return directory


def publish(c, *, step, shards=1):
    """Merge the shards into the evaluation manifest and summary of a training run; return the summary."""
    from ..backends import sd3
    from ..evaluation import SampleRecord

    dataset = _dataset(c)
    root = Path(c.runtime.output_dir)
    directory = root / "evaluation" / f"step-{step:09d}" / DIRECTORY
    seed = c.seed if c.evaluation.seed is None else c.evaluation.seed
    indexed = {}
    for shard in range(shards):
        expected = list(range(shard, len(dataset.rows), shards))
        try:
            payload = json.loads(_shard_file(directory, shard).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"shard {shard} of {shards} is not evaluated yet ({_shard_file(directory, shard)})") from exc
        if payload["indices"] != expected or len(payload["samples"]) != len(expected):
            raise ValueError(f"shard {shard} was evaluated with another number of shards")
        for index, value in zip(expected, payload["samples"]):
            sample = SampleRecord.from_dict(value)
            row = dataset.rows[index]
            if (sample.sample_id != row.sample_id or sample.prompt != row.text or sample.seed != seed + index
                    or sample.optimizer_step != step):
                raise ValueError(f"shard {shard}: row {index} belongs to another evaluation")
            indexed[index] = sample
    return sd3._publish_evaluation(c, dataset, step, root, directory, [indexed[index] for index in range(len(dataset.rows))])


def compare(summary, stored):
    """Lines that put the evaluation next to the one the training run stored (the manifest's ``evaluation`` entry)."""
    pairs = [("reward", summary["eval/reward"], (stored or {}).get("reward"))]
    for space in ("raw", "fixed_normalized"):
        for key in sorted(k for k in summary if k.startswith(f"eval/reward/{space}/")):
            name = key.rsplit("/", 1)[1]
            pairs.append((f"{space}/{name}", summary[key], ((stored or {}).get(space) or {}).get(name)))
    lines = []
    for label, value, reference in pairs:
        line = f"{label:28s} {value:10.4f}"
        if reference is not None:
            line += f"   training run {reference:10.4f}   difference {value - reference:+.4f}"
        lines.append(line)
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="the recipe the adapter was trained with")
    parser.add_argument("--weights", required=True, help="adapter folder (adapter_config.json, adapter_model.safetensors)")
    parser.add_argument("--output-dir", required=True, help="output directory, as runtime.output_dir of a training run")
    parser.add_argument("--step", type=int, help="update of the adapter, for the names of the output (default: the "
                        "manifest's optimizer_step, else 0)")
    parser.add_argument("--shards", type=int, default=1, help="split of the evaluation rows = GPUs of the training run")
    parser.add_argument("--worker", type=int, help="evaluate the shards worker, worker + workers, ... and do not merge")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--publish-only", action="store_true", help="merge the finished shards")
    parser.add_argument("--prepare-only", action="store_true", help="prepare the recipe's assets, check the adapter's files")
    args = parser.parse_args(argv)
    if args.shards < 1 or args.workers < 1 or (args.worker is not None and not 0 <= args.worker < args.workers):
        parser.error("need shards >= 1 and 0 <= worker < workers")
    try:
        from ..prepare_assets import plan_environment, prepare_assets, validate_bindings

        overrides = {"runtime": {"output_dir": args.output_dir}}
        plan = plan_environment(args.config)
        c = load_config(args.config, overrides)
        validate_bindings(c, plan)
        if args.worker is None and not args.publish_only:  # one process prepares; workers find the assets in place
            prepare_assets(plan)
            c = load_config(args.config, overrides)
            validate_bindings(c, plan)
        stored = stored_record(args.weights)
        step = args.step if args.step is not None else (stored or {}).get("optimizer_step", 0)
        if args.prepare_only:
            print(json.dumps({"prepared": True, "name": c.name, "weights": str(Path(args.weights).resolve()),
                              "in_manifest": stored is not None, "step": step}, sort_keys=True))
            return 0
        if not args.publish_only:
            selected = None if args.worker is None else range(args.worker, args.shards, args.workers)
            evaluate_shards(c, args.weights, step=step, shards=args.shards, selected=selected)
        if args.worker is not None:
            return 0
        summary = publish(c, step=step, shards=args.shards)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"released: {exc}", file=sys.stderr)
        return 2
    print(f"{Path(args.weights).name} at update {step}: {summary['eval/samples']} images, {summary['manifest']}")
    print("\n".join(compare(summary, (stored or {}).get("evaluation"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
