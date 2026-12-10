"""Checkpoint directories of the post-trained public policy: assembly from base and weight repository (CPU, no network)."""

import json
import os
import sys
import types

import pytest
import torch

from flowrdm_driving import public_base

BASE_FILES = {"00000.safetensors": b"backbone", "00001.safetensors": b"base expert shard", "config.json": b"{}",
              "model.safetensors.index.json": b"{\"weight_map\": {}}", "LICENSE": b"licence text"}
SHARDS = {"posttrained_seeds43-45": b"post-trained shard A", "heldout_seeds43-45": b"post-trained shard B"}


def hub(tmp_path):
    """A base repository and a weight repository on disk, and a ``fetch`` that serves both and records what it served."""
    base, weights = tmp_path / "base", tmp_path / "weights"
    base.mkdir()
    for name, data in BASE_FILES.items():
        (base / name).write_bytes(data)
    files = []
    for name, data in SHARDS.items():
        (weights / name).mkdir(parents=True)
        (weights / name / public_base.SHARD).write_bytes(data)
        files.append({"path": f"{name}/{public_base.SHARD}", "bytes": len(data),
                      "sha256": public_base.sha256(weights / name / public_base.SHARD)})
    base_files = {name: {"bytes": len(data), "sha256": public_base.sha256(base / name)} for name, data in BASE_FILES.items()}
    manifest = {"base": {"repository": public_base.BASE, "revision": public_base.BASE_REVISION, "files": base_files},
                "files": files}
    (weights / "manifest.json").write_text(json.dumps(manifest))
    served = []

    def fetch(repository, name, revision):
        served.append((repository, name, revision))
        if repository == public_base.BASE:
            return str(base / name)
        assert name.startswith("driving/")                            # the part's folder of the repository
        return str(weights / name[len("driving/"):])

    return base, weights, fetch, served


def test_a_checkpoint_directory_is_the_base_with_the_post_trained_shard_in_place(tmp_path):
    base, weights, fetch, served = hub(tmp_path)
    directory = public_base.assemble("posttrained_seeds43-45", tmp_path / "out", weights="weights", fetch=fetch)
    assert directory == tmp_path / "out" / "posttrained_seeds43-45"
    assert sorted(p.name for p in directory.iterdir()) == sorted(BASE_FILES)
    for name, data in BASE_FILES.items():
        expected = SHARDS["posttrained_seeds43-45"] if name == public_base.SHARD else data
        assert (directory / name).read_bytes() == expected
        assert not (directory / name).is_symlink()
    assert ("weights", "driving/posttrained_seeds43-45/00001.safetensors", None) in served
    assert (public_base.BASE, "00000.safetensors", public_base.BASE_REVISION) in served   # the base at the recorded revision
    assert (public_base.BASE, public_base.SHARD, public_base.BASE_REVISION) not in served  # the base's own shard is not fetched

    count = len(served)                                               # built again: only the manifest is read
    assert public_base.assemble("posttrained_seeds43-45", tmp_path / "out", weights="weights", fetch=fetch) == directory
    assert served[count:] == [("weights", "driving/manifest.json", None)]
    (directory / "config.json").write_bytes(b"{\"edited\": 1}")         # a changed file is fetched and replaced
    public_base.assemble("posttrained_seeds43-45", tmp_path / "out", weights="weights", fetch=fetch)
    assert (directory / "config.json").read_bytes() == BASE_FILES["config.json"]
    assert (base / "config.json").read_bytes() == BASE_FILES["config.json"]   # the source was a copy, not this file
    other = public_base.assemble("heldout_seeds43-45", tmp_path / "out", weights="weights", fetch=fetch)
    assert (other / public_base.SHARD).read_bytes() == SHARDS["heldout_seeds43-45"]


def test_a_file_that_differs_from_the_manifest_is_refused_and_not_placed(tmp_path):
    base, weights, fetch, _ = hub(tmp_path)
    directory = tmp_path / "out" / "posttrained_seeds43-45"
    (base / "config.json").write_bytes(b"{\"changed\": true}")
    with pytest.raises(RuntimeError, match="config.json: sha256 differs"):
        public_base.assemble("posttrained_seeds43-45", tmp_path / "out", weights="weights", fetch=fetch)
    assert not (directory / "config.json").exists() and not list(directory.glob("*.part"))
    (base / "config.json").write_bytes(BASE_FILES["config.json"])
    (weights / "posttrained_seeds43-45" / public_base.SHARD).write_bytes(b"another shard")
    with pytest.raises(RuntimeError, match="00001.safetensors: sha256 differs"):
        public_base.assemble("posttrained_seeds43-45", tmp_path / "other", weights="weights", fetch=fetch)
    assert not (tmp_path / "other" / "posttrained_seeds43-45" / public_base.SHARD).exists()


def test_an_unknown_checkpoint_or_another_base_is_refused(tmp_path):
    _, weights, fetch, _ = hub(tmp_path)
    with pytest.raises(ValueError, match="heldout_seeds43-45"):          # the message lists the checkpoints that exist
        public_base.assemble("posttrained_seeds40-42", tmp_path / "out", weights="weights", fetch=fetch)
    manifest = json.loads((weights / "manifest.json").read_text())
    manifest["base"]["revision"] = "0" * 40
    (weights / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="this code expects"):
        public_base.assemble("posttrained_seeds43-45", tmp_path / "out", weights="weights", fetch=fetch)


def test_a_weight_shard_is_linked_where_possible_and_every_other_file_is_copied(tmp_path, monkeypatch):
    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshots" / "revision"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"content")
    for name in ("00000.safetensors", "config.json"):                 # the Hub cache serves relative symbolic links to its blobs
        os.symlink(os.path.join("..", "..", "blobs", "abc"), snapshot / name)
    digest = public_base.sha256(blobs / "abc")
    out = tmp_path / "out"
    out.mkdir()

    public_base.place(snapshot / "00000.safetensors", out / "00000.safetensors", digest)
    public_base.place(snapshot / "config.json", out / "config.json", digest)
    for name in ("00000.safetensors", "config.json"):
        assert not (out / name).is_symlink() and (out / name).read_bytes() == b"content"
    assert os.stat(out / "00000.safetensors").st_ino == os.stat(blobs / "abc").st_ino     # a hard link to the blob
    assert os.stat(out / "config.json").st_ino != os.stat(blobs / "abc").st_ino           # a copy
    (snapshot / "00000.safetensors").unlink()                         # the directory does not depend on the snapshot
    assert (out / "00000.safetensors").read_bytes() == b"content"

    def no_link(*_):
        raise OSError("links are not allowed here")

    monkeypatch.setattr(os, "link", no_link)
    public_base.place(blobs / "abc", out / "00001.safetensors", digest)
    assert (out / "00001.safetensors").read_bytes() == b"content"
    assert os.stat(out / "00001.safetensors").st_ino != os.stat(blobs / "abc").st_ino


def test_a_link_in_the_directory_becomes_a_file_and_the_command_names_what_is_not_of_the_checkpoint(tmp_path, monkeypatch, capsys):
    base, weights, fetch, _ = hub(tmp_path)
    directory = tmp_path / "out" / "posttrained_seeds43-45"
    directory.mkdir(parents=True)
    os.symlink(base / "config.json", directory / "config.json")       # the right content, as a link that leaves the directory
    (directory / "notes.txt").write_text("left here by someone")
    monkeypatch.setattr(public_base, "hub_file", fetch)                # the command reads the Hub through this function
    public_base.main(["--name", "posttrained_seeds43-45", "--out", str(tmp_path / "out"), "--weights", "weights"])
    assert not (directory / "config.json").is_symlink() and (directory / "config.json").read_bytes() == BASE_FILES["config.json"]
    out = capsys.readouterr().out
    assert f"{len(BASE_FILES)} files, each equal to the manifest" in out and "not of the checkpoint: ['notes.txt']" in out


def test_loading_needs_a_directory_and_uses_the_released_loader(tmp_path, monkeypatch):
    calls = []

    def load_model(path, **settings):
        calls.append((path, settings))
        return "policy", {"missing_keys": []}

    monkeypatch.setitem(sys.modules, "alpamayo2_edge", types.ModuleType("alpamayo2_edge"))
    monkeypatch.setitem(sys.modules, "alpamayo2_edge.checkpoint", types.SimpleNamespace(load_model=load_model))
    with pytest.raises(FileNotFoundError):                             # the released loader would ask the Hub for this name
        public_base.load("checkpoints/posttrained_seeds43-45")
    assert public_base.load(tmp_path, device="cpu") == "policy"
    assert calls == [(str(tmp_path), {"device": "cpu", "dtype": "bfloat16", "attn_implementation": "sdpa"})]


def test_the_expert_tensors_are_the_expert_entries_of_the_shard(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    tensors = {"expert.action_in_proj.weight": torch.ones(2, 3), "expert.expert.layers.0.weight": torch.zeros(4),
               "vlm.lm_head.weight": torch.full((5,), 2.0)}
    safetensors.save_file(tensors, str(tmp_path / public_base.SHARD))
    expert = public_base.expert_tensors(tmp_path)
    assert sorted(expert) == ["expert.action_in_proj.weight", "expert.expert.layers.0.weight"]
    assert torch.equal(expert["expert.action_in_proj.weight"], torch.ones(2, 3))
