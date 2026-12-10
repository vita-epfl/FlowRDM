"""Post-trained weights of the public Alpamayo2-Edge: build a checkpoint directory and load it.

The public checkpoint ``nvidia/Alpamayo2-Edge`` stores its weights in two shards. ``00001.safetensors`` holds the 237
tensors of the flow-matching trajectory expert and six tensors of the backbone. The folder ``driving/`` of the weight repository holds, for every
post-trained checkpoint, this shard with the expert tensors post-trained and the six others as in the base. Put in the
place of the base's shard it gives a checkpoint in the public layout, which the released loader and the AlpaSim driver
read unchanged.

    python -m flowrdm_driving.public_base --name posttrained_seeds43-45 --out /path/to/checkpoints
    # -> /path/to/checkpoints/posttrained_seeds43-45, every file checked against the manifest of the weight repository

    from flowrdm_driving import public_base
    directory = public_base.assemble("posttrained_seeds43-45", "/path/to/checkpoints")
    model = public_base.load(directory)          # needs the package of https://github.com/NVlabs/alpamayo2-edge

The weight repository is private: log in on an account that has access (``hf auth login``, with older versions of
huggingface_hub ``huggingface-cli login``) or set ``HF_TOKEN``. ``FLOWRDM_DRIVING_WEIGHTS`` or ``--weights`` names
another repository with the folder ``driving/``. Downloading needs the package ``huggingface_hub``.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

BASE = "nvidia/Alpamayo2-Edge"
BASE_REVISION = "b92b6aa326bd3e2235db28f248ad5a30b5890e64"
WEIGHTS = os.environ.get("FLOWRDM_DRIVING_WEIGHTS", "epfl-vita/flowrdm-weights")
FOLDER = "driving"        # the folder of this part in the repository, which holds the weights of every part
SHARD = "00001.safetensors"
NAMES = ("posttrained_seeds43-45", "posttrained_seeds46-48", "heldout_seeds43-45", "heldout_seeds46-48")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def hub_file(repository, name, revision=None):
    """Local path of a file of a repository on the Hugging Face Hub, downloaded into the cache if it is not there."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repository, name, revision=revision)


def in_place(target, expected):
    """Whether ``target`` is a file of its own (no symbolic link) with the sha256 ``expected``."""
    target = Path(target)
    return target.is_file() and not target.is_symlink() and sha256(target) == expected


def place(source, target, expected):
    """Put ``source`` at ``target`` after checking its sha256; a file that differs is not placed. A weight shard
    (``*.safetensors``) becomes a hard link to the source where the file system allows it, so the gigabytes of the Hub
    cache are not stored twice; every other file, and a shard that cannot be linked, is copied."""
    target = Path(target)
    scratch = target.with_name(target.name + ".part")
    scratch.unlink(missing_ok=True)
    linked = False
    if target.suffix == ".safetensors":
        try:
            os.link(os.path.realpath(source), scratch)
            linked = True
        except OSError:
            pass
    if not linked:
        shutil.copyfile(source, scratch)
    if sha256(scratch) != expected:
        scratch.unlink()
        raise RuntimeError(f"{target.name}: sha256 differs from the manifest of the weight repository")
    os.replace(scratch, target)


def assemble(name, out, *, weights=WEIGHTS, revision=None, fetch=None):
    """Build ``out/name``: the files of the base at the revision that the weight repository records, with the
    post-trained shard ``name`` in the place of the base's. The directory holds files, no symbolic links, so it can be
    mounted alone (the AlpaSim driver runs in a container); its two weight shards are hard links to the Hub cache
    where the file system allows it. Every file is checked against the sha256 of the manifest, and a file that is
    already in place and equal is kept without a download. ``fetch(repository, file, revision)`` returns the local
    path of a file and replaces ``hub_file``, the download from the Hub. Returns the directory."""
    fetch = fetch or hub_file
    manifest = json.loads(Path(fetch(weights, f"{FOLDER}/manifest.json", revision)).read_text())
    shards = {entry["path"]: entry for entry in manifest["files"]}
    if f"{name}/{SHARD}" not in shards:
        known = sorted(path.split("/")[0] for path in shards if path.endswith("/" + SHARD))
        raise ValueError(f"the weight repository has no checkpoint {name!r}; it has {known}")
    base = manifest["base"]
    if (base["repository"], base["revision"]) != (BASE, BASE_REVISION):
        raise RuntimeError(f"the weights were made for {base['repository']} at {base['revision']}, "
                           f"this code expects {BASE} at {BASE_REVISION}")
    directory = Path(out) / name
    directory.mkdir(parents=True, exist_ok=True)
    sources = {file: (base["repository"], file, base["revision"], recorded["sha256"]) for file, recorded in base["files"].items()}
    sources[SHARD] = (weights, f"{FOLDER}/{name}/{SHARD}", revision, shards[f"{name}/{SHARD}"]["sha256"])
    for file, (repository, path, at, expected) in sources.items():
        if not in_place(directory / file, expected):
            place(fetch(repository, path, at), directory / file, expected)
    return directory


def load(directory, device="cuda"):
    """The policy of a checkpoint directory, loaded by ``alpamayo2_edge.checkpoint.load_model`` of the released code as
    the AlpaSim driver loads it: bfloat16, every tensor of the checkpoint required and none unexpected."""
    if not Path(directory).is_dir():     # the released loader would take the string for a repository of the Hub
        raise FileNotFoundError(f"{directory} is not a checkpoint directory")
    from alpamayo2_edge.checkpoint import load_model

    return load_model(str(directory), device=device, dtype="bfloat16", attn_implementation="sdpa")[0]


def expert_tensors(directory):
    """The tensors of the flow-matching trajectory expert of a checkpoint directory, by their names in the policy
    (``expert.*``): the part that post-training changes."""
    from safetensors.torch import load_file

    return {name: tensor for name, tensor in load_file(str(Path(directory) / SHARD)).items() if name.startswith("expert.")}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a checkpoint directory of a post-trained Alpamayo2-Edge.")
    parser.add_argument("--name", required=True, help=f"Checkpoint of the weight repository: {', '.join(NAMES)}.")
    parser.add_argument("--out", required=True, help="Folder in which the checkpoint directory <name> is built.")
    parser.add_argument("--weights", default=WEIGHTS, help="Weight repository on the Hugging Face Hub.")
    parser.add_argument("--revision", default=None, help="Commit, branch or tag of the weight repository.")
    parser.add_argument("--load", action="store_true", help="Load the policy once with the released loader.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    directory = assemble(args.name, args.out, weights=args.weights, revision=args.revision)
    manifest = json.loads(Path(hub_file(args.weights, f"{FOLDER}/manifest.json", args.revision)).read_text())
    other = sorted(p.name for p in directory.iterdir() if p.name not in manifest["base"]["files"])
    print(f"{directory}: {len(manifest['base']['files'])} files, each equal to the manifest" +
          (f"; not of the checkpoint: {other}" if other else ""))
    if args.load:
        model = load(directory, args.device)
        expert = sum(p.numel() for name, p in model.named_parameters() if name.startswith("expert."))
        print(f"loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.3f}B parameters, {expert / 1e6:.1f}M of them in the expert")


if __name__ == "__main__":
    main()
