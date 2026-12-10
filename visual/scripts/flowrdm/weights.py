#!/usr/bin/env python3
"""The released text-to-image weights of FlowRDM: list them, download them, check a download.

    python scripts/flowrdm/weights.py list
    python scripts/flowrdm/weights.py download sd3_multireward_flowrdm        # one or more names, or --all
    python scripts/flowrdm/weights.py check                                   # the folders in --dir against the manifest

The weights are LoRA adapters of the SD3.5-Medium and FLUX.1-dev transformers in the PEFT format, one folder per recipe of
configs/flowrdm/, in the folder image/ of the Hugging Face model repository REPOSITORY (override: --repository or the variable
FLOWRDM_IMAGE_WEIGHTS). The manifest.json of that folder holds, per adapter, the recipe, the base model revision, the
sampler of the evaluation and the evaluation that the training run stored, and per file the size and the SHA256. A download
goes to <dir>/<name>/ (default dir: ./weights) with the manifest next to the folders, and every file is checked against
the manifest. The script needs huggingface_hub only. The repository is private: log in first (`hf auth login`) or set
HF_TOKEN.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath

REPOSITORY = "epfl-vita/flowrdm-weights"
FOLDER = "image"          # the folder of this part in the repository, which holds the weights of every part
MANIFEST = "manifest.json"


class WeightsError(RuntimeError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path):
    """The manifest as a dictionary, after checking its form: format 1, adapters by name, files with relative paths."""
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WeightsError(f"cannot read the manifest {path}: {exc}") from exc
    if (not isinstance(manifest, dict) or manifest.get("format") != 1 or not isinstance(manifest.get("weights"), dict)
            or not isinstance(manifest.get("files"), list)):
        raise WeightsError(f"{path} is not a weights manifest of format 1")
    for name in manifest["weights"]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise WeightsError(f"invalid adapter name in the manifest: {name!r}")
    for record in manifest["files"]:
        path_ = record.get("path") if isinstance(record, dict) else None
        parts = PurePosixPath(path_).parts if isinstance(path_, str) else ()
        if (len(parts) != 2 or parts[0] != record.get("weights") or parts[0] not in manifest["weights"] or ".." in parts
                or type(record.get("bytes")) is not int or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256")))):
            raise WeightsError(f"invalid file record in the manifest: {record!r}")
    for name in manifest["weights"]:
        if not files_of(manifest, name):
            raise WeightsError(f"the manifest lists no file for {name}")
    return manifest


def files_of(manifest, name):
    return [record for record in manifest["files"] if record["weights"] == name]


def check_file(path, record):
    path = Path(path)
    if not path.is_file():
        raise WeightsError(f"missing file: {path}")
    if path.stat().st_size != record["bytes"]:
        raise WeightsError(f"{path}: {path.stat().st_size} bytes, the manifest has {record['bytes']}")
    if sha256(path) != record["sha256"]:
        raise WeightsError(f"{path}: SHA256 differs from the manifest")


def select(manifest, names, everything=False):
    available = ", ".join(manifest["weights"])
    if everything:
        return list(manifest["weights"])
    if not names:
        raise WeightsError(f"name an adapter or pass --all; the manifest has: {available}")
    unknown = [name for name in names if name not in manifest["weights"]]
    if unknown:
        raise WeightsError(f"unknown adapter {', '.join(unknown)}; the manifest has: {available}")
    return list(dict.fromkeys(names))


def hub_file(repository, name, directory, revision=None):
    """Download the file `name` of this part's folder of the repository to `directory`/`name`."""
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


def hub_fetch(repository, revision=None):
    """fetch(filename, directory) from one commit of the repository, so that the manifest and the files belong together."""
    from huggingface_hub import HfApi, hf_hub_download

    commit = HfApi().repo_info(repository, repo_type="model", revision=revision).sha

    def fetch(name, directory=None):
        if directory is None:
            return Path(hf_hub_download(repository, f"{FOLDER}/{name}", revision=commit))
        return hub_file(repository, name, directory, commit)

    return fetch, commit


def download(names, directory, fetch, *, everything=False):
    """Download the adapters `names` into `directory`, check every file, and return {name: folder}."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(fetch(MANIFEST, directory))
    folders = {}
    for name in select(manifest, names, everything):
        for record in files_of(manifest, name):
            fetch(record["path"], directory)
            check_file(directory / record["path"], record)
        folders[name] = directory / name
    return folders


def check(directory, names=()):
    """Check the downloaded adapters in `directory` (all of them, or `names`) against its manifest; return their names."""
    directory = Path(directory)
    manifest = read_manifest(directory / MANIFEST)
    present = [name for name in manifest["weights"] if (directory / name).is_dir()]
    chosen = select(manifest, names) if names else present
    for name in chosen:
        for record in files_of(manifest, name):
            check_file(directory / record["path"], record)
    return chosen


def describe(manifest):
    """One line per adapter: name, base model, updates, size, and the evaluation stored by the training run."""
    lines = []
    for name, entry in manifest["weights"].items():
        size = sum(record["bytes"] for record in files_of(manifest, name)) / 2**20
        stored = entry.get("evaluation", {})
        raw = stored.get("raw", {})
        scores = f"reward {stored['reward']:.4f}" if "reward" in stored else ""
        if len(raw) > 1:
            scores += " (" + ", ".join(f"{key} {value:.4g}" for key, value in raw.items()) + ")"
        base = entry.get("base", {})
        lines.append(f"{name:32s} {base.get('repository', '?')}@{str(base.get('revision', ''))[:8]}  "
                     f"update {entry.get('optimizer_step', '?')}  {size:6.1f} MiB  {scores}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("list", "download", "check"))
    parser.add_argument("names", nargs="*", help="adapter names (the stems of the recipes in configs/flowrdm/)")
    parser.add_argument("--all", action="store_true", help="download: every adapter of the repository")
    parser.add_argument("--dir", default="weights", help="where the adapters are or go (default: ./weights)")
    parser.add_argument("--repository", default=os.environ.get("FLOWRDM_IMAGE_WEIGHTS", REPOSITORY))
    parser.add_argument("--revision", help="branch, tag or commit of the repository (default: its main branch)")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            for name in check(args.dir, args.names):
                print(f"{name}: files equal the manifest")
            return 0
        try:
            fetch, commit = hub_fetch(args.repository, args.revision)
            if args.command == "list":
                print(f"{args.repository} at {commit}")
                print("\n".join(describe(read_manifest(fetch(MANIFEST)))))
                return 0
            folders = download(args.names, args.dir, fetch, everything=args.all)
        except WeightsError:
            raise
        except Exception as exc:  # huggingface_hub raises its own error types; say what usually helps
            raise WeightsError(f"cannot read {args.repository}: {type(exc).__name__}: {exc}\n"
                               "The repository is private: log in with `hf auth login` or set HF_TOKEN.") from exc
        for name, folder in folders.items():
            print(f"{name}: {folder.resolve()} (checked against the manifest of commit {commit})")
        return 0
    except WeightsError as exc:
        print(f"weights: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
