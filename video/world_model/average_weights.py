"""Uniform average of the transformer weights of several exported runs, as a new diffusers model directory.

    python average_weights.py OUT EXPORT [EXPORT ...]

An ``EXPORT`` is the directory that a training run writes after a checkpoint (``<run>/export/step-N``). Every entry
of the first export other than ``transformer/`` is linked into ``OUT`` (the exports share the snapshot's VAE, text
encoder, tokenizers and configs); the transformer shards are averaged tensor by tensor in single precision and written
in each tensor's own dtype with the same shard layout, so ``OUT`` loads like an export. The averaged models of the
paper are the three runs of a model (FlowRDM, FlowRDM on latents alone, DiffusionART) after their last update.
"""

import argparse
import json
import os
import shutil
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "diffusion_pytorch_model.safetensors.index.json"


def average(out, inputs):
    if len(inputs) < 2:
        sys.exit("need at least two exports")
    weight = 1.0 / len(inputs)
    indexes = [json.load(open(os.path.join(directory, "transformer", INDEX))) for directory in inputs]
    for directory, index in zip(inputs[1:], indexes[1:]):
        if index["weight_map"] != indexes[0]["weight_map"]:
            sys.exit(f"the shard layout of {directory} differs from {inputs[0]}")
    shards = sorted(set(indexes[0]["weight_map"].values()))

    first = inputs[0]
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(first):
        if name == "transformer":
            continue
        source, target = os.path.join(first, name), os.path.join(out, name)
        if not os.path.lexists(target):
            os.symlink(os.readlink(source) if os.path.islink(source) else os.path.abspath(source), target)
    transformer = os.path.join(out, "transformer")
    os.makedirs(transformer, exist_ok=True)
    for shard in shards:
        if os.path.exists(os.path.join(transformer, shard)):
            sys.exit(f"refusing to overwrite {os.path.join(transformer, shard)}")
    shutil.copy(os.path.join(first, "transformer", "config.json"), transformer)
    shutil.copy(os.path.join(first, "transformer", INDEX), transformer)

    print(f"[average] {len(inputs)} exports, {len(shards)} shards -> {out}", flush=True)
    for shard in shards:
        start = time.time()
        files = [safe_open(os.path.join(directory, "transformer", shard), framework="pt") for directory in inputs]
        result = {}
        for key in files[0].keys():
            total, dtype = None, None
            for file in files:
                tensor = file.get_tensor(key)
                if total is None:
                    dtype, total = tensor.dtype, tensor.float() * weight
                else:
                    total.add_(tensor.float(), alpha=weight)
            result[key] = total.to(dtype)
        save_file(result, os.path.join(transformer, shard), metadata={"format": "pt"})
        print(f"[average] {shard}: {len(result)} tensors, {time.time() - start:.0f} s", flush=True)
    json.dump({"inputs": [os.path.abspath(directory) for directory in inputs]}, open(os.path.join(out, "average.json"), "w"), indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()
    average(args.out, args.inputs)


if __name__ == "__main__":
    main()
