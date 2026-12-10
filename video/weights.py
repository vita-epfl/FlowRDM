"""The post-trained video models of the paper: list them, download them, check a download.

The weights are in the folder ``video/`` of a Hugging Face model repository; the ``manifest.json`` of the folder is ``weights.json`` of this folder: per
model its base model with the revision it was trained from, the recipe and the licence, and every file with its size
and sha256. The repository is ``REPOSITORY``; ``--repo`` or the environment variable ``FLOWRDM_VIDEO_WEIGHTS`` names
another one with this folder (``<owner>/<name>``). It is private: huggingface_hub reads the access token from its usual places
(``hf auth login``, ``HF_TOKEN``).

    python weights.py list
    python weights.py download wan22_release cosmos3_nano cosmos3_super --out <weights> [--repo <owner>/<name>] [--revision <commit>]
    python weights.py check wan22_release cosmos3_nano cosmos3_super --out <weights>

``download`` writes ``<weights>/<path in the repository>`` and compares every file with the size and sha256 of
``weights.json``; a file that is already there and equal is not fetched again. ``check`` makes the same comparison
without the network. Both exit with 1 when a file is missing or differs.

| Model | Files under ``<weights>`` | Used by |
|---|---|---|
| ``wan22_release`` | ``wan22_release/flowrdm.safetensors`` (the transformer under the parameter names of the Wan2.2 release), ``wan22_release/evaluation_prompts.jsonl`` | ``wan22_release/evaluate.sh``, ``generate_released.py --weights`` |
| ``cosmos3_nano`` | ``cosmos3_nano/averaged/transformer/`` (the layout of the base model's ``transformer`` folder) | ``world_model/evaluate.sh``, ``released_view.py`` |
| ``cosmos3_super`` | ``cosmos3_super/averaged/transformer/`` (the same layout, 25 shards, 128 GB) | ``world_model/evaluate.sh``, ``released_view.py`` |
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

MANIFEST = Path(__file__).with_name("weights.json")
REPOSITORY = "epfl-vita/flowrdm-weights"
FOLDER = "video"          # the folder of this part in the repository, which holds the weights of every part
REPOSITORY_VARIABLE = "FLOWRDM_VIDEO_WEIGHTS"


def manifest(path=MANIFEST):
    data = json.loads(Path(path).read_text())
    if data["format"] != 1:
        sys.exit(f"{path}: format {data['format']}, this script reads format 1")
    return data


def files(data, models):
    """The file entries of the named models, in the order of the manifest."""
    unknown = [name for name in models if name not in data["models"]]
    if unknown:
        sys.exit(f"unknown model {', '.join(unknown)}; the manifest has {', '.join(data['models'])}")
    return [entry for entry in data["files"] if entry["model"] in models]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def difference(root, entry):
    """None when ``root/<path>`` is the file of the entry, otherwise what differs."""
    path = Path(root) / entry["path"]
    if not path.is_file():
        return "missing"
    size = path.stat().st_size
    if size != entry["bytes"]:
        return f"{size} bytes, the manifest has {entry['bytes']}"
    if sha256(path) != entry["sha256"]:
        return "sha256 differs from the manifest"
    return None


def check(root, entries):
    """Print one line per file that is missing or differs; the number of such files."""
    bad = 0
    for entry in entries:
        problem = difference(root, entry)
        if problem:
            bad += 1
            print(f"[weights] {entry['path']}: {problem}", flush=True)
    total = sum(entry["bytes"] for entry in entries)
    print(f"[weights] {len(entries) - bad} of {len(entries)} files ({total / 1e9:.1f} GB) under {root} equal the manifest", flush=True)
    return bad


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


def download(root, entries, repository, revision=None, fetch=None):
    """Fetch the files that ``root`` does not hold yet and compare each with the manifest; the number that differ.
    ``fetch(repository, path, root, revision)`` replaces the download from the Hub."""
    fetch = fetch or hub_file
    bad = 0
    for entry in entries:
        if difference(root, entry) is None:
            print(f"[weights] {entry['path']}: already there", flush=True)
            continue
        print(f"[weights] {entry['path']}: {entry['bytes'] / 1e9:.2f} GB from {repository}", flush=True)
        fetch(repository, entry["path"], str(root), revision)
        problem = difference(root, entry)
        if problem:
            bad += 1
            print(f"[weights] {entry['path']}: {problem}", flush=True)
    print(f"[weights] {len(entries) - bad} of {len(entries)} files under {root} equal the manifest", flush=True)
    return bad


def listing(data):
    for name, model in data["models"].items():
        entries = files(data, [name])
        total = sum(entry["bytes"] for entry in entries)
        base = model["base"]
        print(f"{name}: {len(entries)} files, {total / 1e9:.1f} GB")
        print(f"  {model['description']}")
        print(f"  paper: {model['paper']}")
        print(f"  recipe: {model['recipe']} ({model['updates']} updates)")
        print(f"  base model: {base['repository']} at revision {base['revision']}; licence: {model['license']}")
        for entry in entries:
            print(f"  {entry['bytes']:>14,d}  {entry['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("download", "check"):
        command = commands.add_parser(name)
        command.add_argument("models", nargs="+")
        command.add_argument("--out", required=True, help="the folder that holds, or receives, the files")
    fetching = commands.choices["download"]
    fetching.add_argument("--repo", "--repository", default=os.environ.get(REPOSITORY_VARIABLE) or REPOSITORY,
                          help=f"default: ${REPOSITORY_VARIABLE}, else {REPOSITORY}")
    fetching.add_argument("--revision", default=None, help="a commit of the weights repository (default: its main branch)")
    args = parser.parse_args()
    data = manifest()
    if args.command == "list":
        listing(data)
        return
    entries = files(data, args.models)
    if args.command == "check":
        sys.exit(1 if check(args.out, entries) else 0)
    if not args.repo:
        sys.exit(f"name the weights repository with --repo or ${REPOSITORY_VARIABLE}")
    os.makedirs(args.out, exist_ok=True)
    sys.exit(1 if download(args.out, entries, args.repo, args.revision) else 0)


if __name__ == "__main__":
    main()
