"""The transformer of a trained Wan2.2 run as a state dict that the inference code released with Wan2.2 loads.

``merge``     full transformer weights from an FSDP checkpoint of the trainer (``<run>/checkpoints/step-N-*``). The
              checkpoint holds, per rank, its slice of the flat parameter of every FSDP unit: one unit for each
              transformer block and one for everything else. The slices are put back at their offsets and every flat
              parameter is cut into the unit's parameters in registration order (the tail is sharding padding). The
              result is checked against the released weights: a wrong order or offset shows as tensors uncorrelated
              with the release, a post-trained model stays near it. Output: single precision, Diffusers names.

    python export_weights.py merge <checkpoint dir> merged.safetensors --snapshot <Wan2.2-TI2V-5B-Diffusers>

``rename``    Diffusers names -> the names of the release's ``WanModel`` with ``name_map.json`` (for
              ``generate_released.py --weights``).

    python export_weights.py rename merged.safetensors released_names.safetensors

``name-map``  rebuilds ``name_map.json`` from the two released checkpoints: every tensor of the Diffusers snapshot is
              matched to the tensor of the release with the same shape and values. A complete one-to-one match also
              shows that the two releases hold the same weights.

    python export_weights.py name-map --snapshot <Wan2.2-TI2V-5B-Diffusers> --release <Wan2.2-TI2V-5B> name_map.json

``merge`` and ``name-map`` run on a CPU and need about 45 GB of memory.
"""

import argparse
import glob
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

NAME_MAP = Path(__file__).resolve().parent / "name_map.json"


def merge(args):
    from accelerate import init_empty_weights
    from diffusers import WanTransformer3DModel

    snapshot = f"{args.snapshot}/transformer"
    with init_empty_weights():
        model = WanTransformer3DModel.from_config(WanTransformer3DModel.load_config(snapshot))
    units = {"_flat_param": [(name, tuple(p.shape)) for name, p in model.named_parameters() if not name.startswith("blocks.")]}
    for index, block in enumerate(model.blocks):
        units[f"blocks.{index}._flat_param"] = [(f"blocks.{index}.{name}", tuple(p.shape)) for name, p in block.named_parameters()]
    files = sorted(glob.glob(f"{args.checkpoint}/rank-*.pt"))
    flat, filled = {}, {}
    for path in files:
        state = torch.load(path, map_location="cpu", weights_only=True)
        for name, entry in state["model"]["entries"].items():
            if entry["kind"] != "sharded":
                raise SystemExit(f"unexpected entry kind for {name}")
            meta = entry["metadata"]
            if name not in flat:
                flat[name] = torch.empty(meta["size"][0], dtype=torch.float32)
                filled[name] = 0
            for (offsets, sizes, _), tensor in zip(meta["local"], entry["tensors"]):
                flat[name][offsets[0]:offsets[0] + sizes[0]] = tensor.float()
                filled[name] += sizes[0]
        del state
    if set(flat) != set(units) or any(filled[key] != flat[key].numel() for key in flat):
        raise SystemExit(f"units differ or are incomplete: {sorted(set(flat) ^ set(units))[:4]}")
    weights = {}
    for unit, parameters in units.items():
        cursor = 0
        for name, shape in parameters:
            count = int(torch.tensor(shape).prod()) if shape else 1
            weights[name] = flat[unit][cursor:cursor + count].reshape(shape).clone()
            cursor += count
        padding = flat[unit].numel() - cursor
        if padding < 0 or padding >= len(files) or (padding and float(flat[unit][cursor:].abs().max()) != 0.0):
            raise SystemExit(f"{unit}: {cursor} parameter elements against a flat size of {flat[unit].numel()}")
    del flat
    base = {}
    for path in sorted(glob.glob(f"{snapshot}/diffusion_pytorch_model-*.safetensors")):
        base.update(load_file(path))
    if set(base) != set(weights):
        raise SystemExit(f"parameter names differ from the release: {sorted(set(base) ^ set(weights))[:4]}")
    cosines = torch.tensor([float(torch.nn.functional.cosine_similarity(value.flatten(), base[name].float().flatten(), dim=0))
                            for name, value in weights.items()])
    distance = sum(float((weights[key] - base[key].float()).square().sum()) for key in weights) ** 0.5
    norm = sum(float(base[key].float().square().sum()) for key in weights) ** 0.5
    print(f"{len(files)} ranks, {len(weights)} tensors; relative distance to the released weights {distance / norm:.3e}, "
          f"smallest cosine of a tensor {cosines.min():.6f}")
    if cosines.min() < 0.9:
        raise SystemExit("some tensors are not near the release: the reassembly is wrong; nothing written")
    save_file(weights, args.out, metadata={"format": "pt"})
    print(f"-> {args.out}")


def rename(args):
    names = json.load(open(NAME_MAP))
    state = load_file(args.weights)
    missing, extra = sorted(set(names) - set(state)), sorted(set(state) - set(names))
    if missing or extra:
        raise SystemExit(f"the weights differ from the released transformer: missing {missing[:4]}, extra {extra[:4]}")
    save_file({names[key]: value for key, value in state.items()}, args.out)
    print(f"{len(state)} tensors -> {args.out}")


def name_map(args):
    def table(pattern):
        out = {}
        for path in sorted(glob.glob(pattern)):
            for key, value in load_file(path).items():
                out[key] = (tuple(value.shape), hashlib.sha256(value.to(torch.float32).contiguous().numpy().tobytes()).hexdigest())
        return out

    release = table(f"{args.release}/diffusion_pytorch_model-*.safetensors")
    snapshot = table(f"{args.snapshot}/transformer/diffusion_pytorch_model-*.safetensors")
    by_value = {}
    for key, signature in release.items():
        by_value.setdefault(signature, []).append(key)
    mapping, unmatched, ambiguous = {}, [], []
    for key, signature in snapshot.items():
        found = by_value.get(signature, [])
        if len(found) == 1:
            mapping[key] = found[0]
        else:
            (ambiguous if found else unmatched).append(key)
    print(f"matched one-to-one {len(mapping)}, unmatched {len(unmatched)}, ambiguous {len(ambiguous)}; "
          f"{len(set(mapping.values()))} of {len(release)} tensors of the release used")
    if unmatched or ambiguous or len(set(mapping.values())) != len(release):
        raise SystemExit("the match is not one-to-one; nothing written")
    json.dump(mapping, open(args.out, "w"), indent=0, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("merge")
    sub.add_argument("checkpoint")
    sub.add_argument("out")
    sub.add_argument("--snapshot", required=True)
    sub = commands.add_parser("rename")
    sub.add_argument("weights")
    sub.add_argument("out")
    sub = commands.add_parser("name-map")
    sub.add_argument("out")
    sub.add_argument("--snapshot", required=True)
    sub.add_argument("--release", required=True)
    args = parser.parse_args()
    {"merge": merge, "rename": rename, "name-map": name_map}[args.command](args)


if __name__ == "__main__":
    main()
