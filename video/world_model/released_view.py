"""A view of an exported transformer (a run's export or a weight average) that the loader of the inference code
released with Cosmos3 reads (cosmos-framework at commit e40831f).

That loader reads the diffusers layout through the root index ``model.safetensors.index.json`` first and fills in
from ``transformer/diffusion_pytorch_model.safetensors.index.json``. An export links the snapshot's root index, which
names the snapshot's transformer shards; the export's own transformer folder has other shard names. The view is a new
directory of links to every entry of the export (entries that the export lacks come from the snapshot) with one real
file: a root index whose transformer entries are those of the export's transformer index. Nothing in the export or in
the snapshot is written.

    python released_view.py EXPORT OUT --base <Cosmos3 snapshot>

Before anything is created: the transformer keys of the snapshot's root index must be the keys of the export's
transformer index, and every shard named there must exist and hold the keys that the index assigns to it.
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

ROOT_INDEX = "model.safetensors.index.json"
TRANSFORMER_INDEX = "diffusion_pytorch_model.safetensors.index.json"


def header_keys(path):
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        return set(json.loads(handle.read(length))) - {"__metadata__"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export")
    parser.add_argument("out")
    parser.add_argument("--base", required=True, help="the Cosmos3 snapshot that the export was trained from")
    args = parser.parse_args()
    source, out, base = Path(args.export).resolve(), Path(args.out), Path(args.base).resolve()
    if out.exists():
        sys.exit(f"{out} exists")
    root = json.loads((base / ROOT_INDEX).read_text())
    own = json.loads((source / "transformer" / TRANSFORMER_INDEX).read_text())["weight_map"]
    base_transformer = {key for key, value in root["weight_map"].items() if value.startswith("transformer/")}
    if base_transformer != set(own):
        sys.exit(f"key sets differ: {len(base_transformer - set(own))} only in the snapshot's root index, "
                 f"{len(set(own) - base_transformer)} only in {source}/transformer")
    by_shard = {}
    for key, shard in own.items():
        by_shard.setdefault(shard, set()).add(key)
    for shard, keys in sorted(by_shard.items()):
        path = source / "transformer" / shard
        if not path.is_file():
            sys.exit(f"missing shard {path}")
        lost = keys - header_keys(path)
        if lost:
            sys.exit(f"{path}: {len(lost)} indexed keys are not in the file, e.g. {sorted(lost)[:2]}")
    root["weight_map"] = {key: (f"transformer/{own[key]}" if value.startswith("transformer/") else value)
                          for key, value in root["weight_map"].items()}
    out.mkdir(parents=True)
    entries = {path.name: path for path in base.iterdir()}
    entries.update({path.name: path for path in source.iterdir()})   # the export's own entries win
    entries.pop(ROOT_INDEX)
    for name, target in sorted(entries.items()):
        os.symlink(target, out / name)
    (out / ROOT_INDEX).write_text(json.dumps(root, indent=2))
    for value in set(root["weight_map"].values()):
        if not (out / value).is_file():
            sys.exit(f"the view names a file that does not resolve: {out / value}")
    print(json.dumps({"out": str(out), "keys": len(root["weight_map"]), "transformer_keys": len(own), "shards": len(by_shard)}))


if __name__ == "__main__":
    main()
