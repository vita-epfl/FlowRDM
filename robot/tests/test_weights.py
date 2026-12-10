"""The weights of the paper's runs: selection, download with its check against the manifest, the two loaders and the
evaluation of a saved manipulation policy (CPU, no network)."""

import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

ROBOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROBOT), str(ROBOT / "manipulation")]
sys.modules.pop("weights", None)  # video/ has a module of this name; a run over both parts imports each from its folder
import weights  # noqa: E402


def repository(tmp_path):
    """A small weight repository on disk: three tracking checkpoints and one manipulation policy, with their manifest."""
    root = tmp_path / "repository"
    content = {
        "tracking/walk1_subject1_flowrdm_s0/model_1000.pt": b"a" * 10,
        "tracking/walk1_subject1_flowrdm_s0/model_1500.pt": b"b" * 20,
        "tracking/walk1_subject1_ppo_s1/model_3000.pt": b"c" * 30,
        "manipulation/can_flowrdm_s0/checkpoints/step_4800000/policy/model.safetensors": b"d" * 40,
    }
    files = []
    for name, data in content.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
        part, run = name.split("/")[:2]
        subject, method, seed = run.rsplit("_", 2)
        entry = {"path": name, "bytes": len(data), "sha256": weights.sha256(root / name), "part": part, "method": method,
                 "seed": int(seed[1:]), "motion" if part == "tracking" else "task": subject}
        if part == "tracking":
            entry["iteration"] = int(name.rsplit("_", 1)[1].split(".")[0])
            entry["evaluation"] = {"mean_return": 40.0 + len(data)}
        else:
            entry["success_rate_in_training"] = {"episodes": 200, "value": 0.99}
        files.append(entry)
    return root, files


def test_the_filters_select_entries_by_their_fields(tmp_path):
    _, files = repository(tmp_path)
    assert len(weights.select(files)) == 4
    assert [e["iteration"] for e in weights.select(files, part="tracking", method="flowrdm", seed=0)] == [1000, 1500]
    assert [e["path"] for e in weights.select(files, motion="walk1_subject1", iteration=3000)] == [files[2]["path"]]
    assert [e["task"] for e in weights.select(files, part="manipulation", method="flowrdm", task="can")] == ["can"]
    assert weights.select(files, method="fpo") == []
    with pytest.raises(ValueError):
        weights.select(files, clip="walk")


def test_a_download_is_checked_against_the_manifest_and_an_equal_file_is_kept(tmp_path):
    root, files = repository(tmp_path)
    runs = tmp_path / "runs"
    fetched = []

    def fetch(name):
        fetched.append(name)
        (runs / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, runs / name)

    paths = weights.download(files, runs, fetch=fetch)
    assert [p.relative_to(runs).as_posix() for p in paths] == [e["path"] for e in files]
    assert fetched == [e["path"] for e in files]
    assert all(weights.difference(e, runs) is None for e in files)

    weights.download(files, runs, fetch=fetch)                       # everything is there and equal: nothing is fetched
    assert len(fetched) == 4

    (root / files[0]["path"]).write_bytes(b"y" * 10)                 # the repository delivers a file that is not the manifest's
    (runs / files[0]["path"]).unlink()
    with pytest.raises(RuntimeError, match="sha256 differs after the download"):
        weights.download(files, runs, fetch=fetch)


def test_a_file_of_the_same_name_is_kept_unless_it_is_to_be_replaced(tmp_path):
    root, files = repository(tmp_path)
    runs = tmp_path / "runs"
    own = [runs / files[1]["path"], runs / files[2]["path"]]         # checkpoints of own runs with the names of two files of the repository
    for path in own:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x" * 20)
    fetched = []

    def fetch(name):                                                 # like the Hub client, it keeps a file that is there
        fetched.append(name)
        if not (runs / name).exists():
            (runs / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, runs / name)

    with pytest.raises(FileExistsError) as refusal:
        weights.download(files, runs, fetch=fetch)
    assert "model_1500.pt (sha256 differs)" in str(refusal.value) and "model_3000.pt (20 bytes instead of 30)" in str(refusal.value)
    assert fetched == [] and all(path.read_bytes() == b"x" * 20 for path in own)   # nothing was downloaded beside them

    weights.download(files, runs, fetch=fetch, replace=True)
    assert [path.read_bytes() for path in own] == [b"b" * 20, b"c" * 30] and len(fetched) == 4


def test_the_command_downloads_from_the_hub_into_the_run_directory(tmp_path, monkeypatch, capsys):
    root, files = repository(tmp_path)
    (root / "manifest.json").write_text(json.dumps({"files": files}))
    calls = []

    def hf_hub_download(repo, name, revision=None, local_dir=None):   # stand-in for the Hub client
        calls.append((repo, name, revision, local_dir))
        assert name.startswith("robot/")                              # the part's folder of the repository
        if local_dir is None:
            return str(root / name[len("robot/"):])
        (Path(local_dir) / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name[len("robot/"):], Path(local_dir) / name)
        return str(Path(local_dir) / name)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    runs = tmp_path / "runs"
    arguments = ["--runs", str(runs), "--repository", "owner/weights", "--revision", "abc", "--method", "ppo"]
    assert weights.main(["download", *arguments]) == 0
    assert calls == [("owner/weights", "robot/manifest.json", "abc", None), ("owner/weights", "robot/" + files[2]["path"], "abc", str(runs))]
    assert not (runs / "robot").exists()                              # the file is at its path of the recipes
    assert weights.difference(files[2], runs) is None and "1 files in" in capsys.readouterr().out

    (runs / files[2]["path"]).write_bytes(b"own checkpoint of this name")
    assert weights.main(["download", *arguments]) == 1               # refused, with the reason
    assert "--replace" in capsys.readouterr().out
    assert weights.main(["download", *arguments, "--replace"]) == 0
    assert weights.difference(files[2], runs) is None


def test_check_reports_missing_and_changed_files(tmp_path, monkeypatch, capsys):
    root, files = repository(tmp_path)
    monkeypatch.setattr(weights, "read_manifest", lambda repository, revision: files)
    assert weights.main(["check", "--runs", str(root)]) == 0
    (root / files[0]["path"]).unlink()
    (root / files[2]["path"]).write_bytes(b"c" * 31)
    assert weights.main(["check", "--runs", str(root), "--part", "tracking"]) == 1
    out = capsys.readouterr().out
    assert f"{files[0]['path']}: missing" in out and f"{files[2]['path']}: 31 bytes instead of 30" in out
    assert "1 of 3 files equal the manifest" in out
    assert weights.main(["list", "--method", "ppo"]) == 0
    assert "return 70.00" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        weights.main(["check", "--runs", str(root), "--method", "fpo"])   # no file matches


def test_a_tracking_checkpoint_is_read_as_tensors_and_plain_values(tmp_path):
    actor = nn.Sequential(nn.Linear(3, 4), nn.ELU(), nn.Linear(4, 2))
    saved = {"model_state_dict": {f"actor.{k}": v for k, v in actor.state_dict().items()},
             "obs_norm_state_dict": {"_mean": torch.zeros(1, 3), "_var": torch.ones(1, 3), "_std": torch.ones(1, 3),
                                     "count": torch.tensor(5)},
             "optimizer_state_dict": {"state": {}, "param_groups": [{"lr": 1e-4}]}, "iter": 1500, "infos": None}
    torch.save(saved, tmp_path / "model_1500.pt")
    loaded = weights.tracking_checkpoint(tmp_path / "model_1500.pt")
    assert loaded["iter"] == 1500 and loaded["infos"] is None
    assert all(torch.equal(loaded["model_state_dict"][k], v) for k, v in saved["model_state_dict"].items())
    assert torch.equal(loaded["obs_norm_state_dict"]["count"], torch.tensor(5))

    torch.save({"model_state_dict": actor}, tmp_path / "module.pt")   # a pickled object is refused
    with pytest.raises(Exception):
        weights.tracking_checkpoint(tmp_path / "module.pt")


class FlowMatchingConfig:                            # stand-ins with the interface of fpo-control's classes
    def __init__(self, **settings):
        self.__dict__.update(settings)


class FlowMatchingPolicy(nn.Module):
    def __init__(self, config, dataset_stats=None):
        super().__init__()
        assert dataset_stats is None
        self.config = config
        self.model = nn.Linear(config.horizon, 2)
        self.buffers_for = None

    def init_action_buffers(self, environments):
        self.buffers_for = environments


def fpo_control(monkeypatch):
    monkeypatch.setitem(sys.modules, "src", types.ModuleType("src"))
    monkeypatch.setitem(sys.modules, "src.flow_model", types.SimpleNamespace(FlowMatchingPolicy=FlowMatchingPolicy))
    monkeypatch.setitem(sys.modules, "src.flow_model_config", types.SimpleNamespace(FlowMatchingConfig=FlowMatchingConfig))


def saved_policy(folder):
    safetensors = pytest.importorskip("safetensors.torch")
    (folder / "policy").mkdir(parents=True)
    settings = {"type": "flowmatching", "normalization_mapping": {"ACTION": "MEAN_STD"}, "horizon": 16, "n_action_steps": 16,
                "sampling_steps": 10, "input_features": ["action", "observation.state", "observation.images.agentview", "robot0_eef_pos"]}
    (folder / "policy" / "config.json").write_text(json.dumps(settings))
    trained = nn.Linear(16, 2)
    safetensors.save_file({f"model.{k}": v for k, v in trained.state_dict().items()}, str(folder / "policy" / "model.safetensors"))
    return trained, safetensors


def test_the_manipulation_policy_is_built_from_its_configuration_and_loaded_strictly(tmp_path, monkeypatch):
    fpo_control(monkeypatch)
    folder = tmp_path / "checkpoints" / "step_4800000"
    trained, safetensors = saved_policy(folder)

    policy = weights.manipulation_policy(folder, device="cpu")
    assert torch.equal(policy.model.weight, trained.weight) and torch.equal(policy.model.bias, trained.bias)
    assert not hasattr(policy.config, "type") and not hasattr(policy.config, "normalization_mapping")
    assert (policy.config.n_action_steps, policy.config.sampling_steps) == (16, 10)
    assert policy.config.image_features == ["observation.images.agentview"]
    assert policy.config.state_features == ["observation.state", "robot0_eef_pos"]

    safetensors.save_file({"model.weight": trained.weight}, str(folder / "policy" / "model.safetensors"))   # a tensor is missing
    with pytest.raises(RuntimeError):
        weights.manipulation_policy(folder, device="cpu")


def test_the_evaluation_plays_a_saved_policy_as_the_training_loop_does(tmp_path, monkeypatch):
    fpo_control(monkeypatch)
    folder = tmp_path / "run" / "checkpoints" / "step_4800000"
    saved_policy(folder)
    made, played = {}, {}

    class Environments:
        closed = False

        def close(self):
            self.closed = True

    def create_vectorized_env(**settings):
        made.update(settings)
        made["environments"] = Environments()
        return made["environments"]

    def _run_rollouts(**settings):                                    # 9 successes among the first 10 finished episodes
        played.update(settings)
        return 0.9, settings["save_dir"] / "eval_step_4800000.mp4", 50.0, 9, 10

    monkeypatch.setitem(sys.modules, "src.dexmg_env", types.SimpleNamespace(create_vectorized_env=create_vectorized_env))
    monkeypatch.setitem(sys.modules, "finetune_online_rl", types.SimpleNamespace(_run_rollouts=_run_rollouts))
    monkeypatch.setitem(sys.modules, "weights", weights)             # evaluate.py imports it when it is called
    spec = importlib.util.spec_from_file_location("manipulation_evaluate", ROBOT / "manipulation" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    out = tmp_path / "run" / "evaluation" / "step_4800000"
    result = module.evaluate(folder, "Can", 10, out)
    assert (made["env_name"], made["num_envs"], made["camera_size"], made["expected_image_keys"]) == ("Can", 30, 84, ["agentview"])
    assert played["policy"].buffers_for == 30 and played["env"] is made["environments"] and made["environments"].closed
    assert (played["num_episodes"], played["zero_sampling"], played["global_step"], played["task"]) == (10, True, 4800000, "Can")
    assert (result["successes"], result["episodes"], result["success_rate"]) == (9, 10, 0.9)
    assert json.loads((out / "evaluation.json").read_text()) == result
