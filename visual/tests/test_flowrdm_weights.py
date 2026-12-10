"""Released adapters: the download script, loading an adapter into a recipe's policy, the evaluation and the generator."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from test_sd3_text import real_pipeline  # noqa: F401 -- tiny text encoders and tokenizers of an SD3 pipeline

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "flowrdm"


def script(name):
    spec = importlib.util.spec_from_file_location(f"flowrdm_script_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


# --------------------------------------------------------------------------------------------------- the download script
def repository(root, names=("alpha", "beta")):
    """A folder laid out like the weight repository: <name>/ with two files each, and manifest.json."""
    manifest = {"format": 1, "part": "image", "weights": {}, "files": []}
    for i, name in enumerate(names):
        (root / name).mkdir(parents=True)
        (root / name / "adapter_model.safetensors").write_bytes(bytes([i]) * (100 + i))
        (root / name / "adapter_config.json").write_text(json.dumps({"r": 2}))
        manifest["weights"][name] = {"base": {"repository": "org/base", "revision": "0123456789abcdef"}, "optimizer_step": 500,
                                     "evaluation": {"reward": 3.0 + i, "raw": {"geneval": 0.9, "pickscore": 24.0}}}
        for file in ("adapter_model.safetensors", "adapter_config.json"):
            data = (root / name / file).read_bytes()
            manifest["files"].append({"path": f"{name}/{file}", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                                      "part": "image", "weights": name})
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def copy_from(root):
    def fetch(filename, directory=None):
        if directory is None:
            return root / filename
        target = Path(directory) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / filename, target)
        return target

    return fetch


def test_download_checks_every_file_against_the_manifest(tmp_path, capsys):
    weights = script("weights")
    remote, local = tmp_path / "remote", tmp_path / "local"
    manifest = repository(remote)
    folders = weights.download(["beta"], local, copy_from(remote))
    assert folders == {"beta": local / "beta"} and not (local / "alpha").exists()
    assert (local / "beta/adapter_model.safetensors").read_bytes() == (remote / "beta/adapter_model.safetensors").read_bytes()
    assert weights.check(local) == ["beta"] and weights.main(["check", "--dir", str(local)]) == 0
    assert sorted(weights.download([], local, copy_from(remote), everything=True)) == ["alpha", "beta"]
    lines = weights.describe(manifest)
    assert len(lines) == 2 and "org/base@01234567" in lines[0] and "reward 3.0000" in lines[0] and "pickscore 24" in lines[0]

    with pytest.raises(weights.WeightsError, match="unknown adapter gamma"):
        weights.download(["gamma"], local, copy_from(remote))
    with pytest.raises(weights.WeightsError, match="name an adapter"):
        weights.download([], local, copy_from(remote))
    (local / "beta/adapter_model.safetensors").write_bytes(b"\x07" * 101)  # same size, other content
    with pytest.raises(weights.WeightsError, match="SHA256 differs"):
        weights.check(local, ["beta"])
    assert weights.main(["check", "--dir", str(local)]) == 1 and "SHA256 differs" in capsys.readouterr().err
    (remote / "alpha/adapter_config.json").write_text("{}")  # a file of the repository that the manifest does not describe
    with pytest.raises(weights.WeightsError, match="bytes, the manifest has"):
        weights.download(["alpha"], tmp_path / "other", copy_from(remote))


@pytest.mark.parametrize("change", [
    lambda m: m.update(format=2),
    lambda m: m["files"][0].update(path="../alpha/adapter_model.safetensors"),
    lambda m: m["files"][0].update(path="alpha/sub/adapter_model.safetensors"),
    lambda m: m["files"][0].update(weights="beta"),
    lambda m: m["files"][0].update(sha256="abc"),
    lambda m: m["weights"].update({"../up": {}}),
    lambda m: m["weights"].update({"gamma": {}}),
])
def test_a_malformed_manifest_is_rejected(tmp_path, change):
    weights = script("weights")
    manifest = repository(tmp_path / "remote")
    change(manifest)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(weights.WeightsError):
        weights.read_manifest(tmp_path / "manifest.json")


# ------------------------------------------------------------------------------------------- an adapter into a policy
def tiny_policy(seed, **finetune):
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from visual_rl.models.finetune import FineTuneConfig, prepare_policy

    torch.manual_seed(seed)
    base = diffusers.SD3Transformer2DModel(
        sample_size=4, patch_size=2, in_channels=2, out_channels=2, num_layers=1, attention_head_dim=8,
        num_attention_heads=2, joint_attention_dim=12, caption_projection_dim=16, pooled_projection_dim=8, pos_embed_max_size=4)
    options = {"mode": "lora", "rank": 2, "alpha": 4, "target_modules": ("to_q", "to_v"), **finetune}
    return prepare_policy(base, FineTuneConfig(**options)).eval()


def lora_state(policy):
    return {name: value.detach().clone() for name, value in policy.state_dict().items() if "lora_" in name}


def test_load_adapter_puts_exactly_the_adapters_tensors_into_the_policy(tmp_path):
    from visual_rl.flowrdm.released import load_adapter

    trained = tiny_policy(0)
    with torch.no_grad():
        for name, parameter in trained.named_parameters():
            if "lora_" in name:
                parameter.normal_()
    trained.peft_config["default"].revision = "revision-a"
    trained.save_pretrained(tmp_path / "adapter", safe_serialization=True)
    fresh = tiny_policy(0)
    base_before = {name: value.clone() for name, value in fresh.state_dict().items() if "lora_" not in name}
    assert load_adapter(fresh, tmp_path / "adapter", revision="revision-a") == len(lora_state(trained)) > 0
    for name, value in lora_state(trained).items():
        torch.testing.assert_close(fresh.state_dict()[name], value, rtol=0, atol=0)
    for name, value in base_before.items():
        torch.testing.assert_close(fresh.state_dict()[name], value, rtol=0, atol=0)

    with pytest.raises(ValueError, match="base revision revision-a"):
        load_adapter(tiny_policy(0), tmp_path / "adapter", revision="revision-b")
    for other in ({"rank": 4}, {"alpha": 8}, {"target_modules": ("to_q", "to_k")}):
        with pytest.raises(ValueError, match="not the LoRA of this recipe"):
            load_adapter(tiny_policy(0, **other), tmp_path / "adapter")
    with pytest.raises(ValueError, match="has no LoRA"):
        load_adapter(torch.nn.Linear(2, 2), tmp_path / "adapter")
    with pytest.raises(ValueError, match="not an adapter folder"):
        load_adapter(tiny_policy(0), tmp_path / "missing")

    from safetensors.torch import load_file, save_file

    state = load_file(tmp_path / "adapter/adapter_model.safetensors")
    name = sorted(state)[0]
    for label, broken, message in (
            ("dropped", {k: v for k, v in state.items() if k != name}, "not the policy's LoRA tensors"),
            ("nan", {**state, name: torch.full_like(state[name], float("nan"))}, "non-finite"),
            ("half", {**state, name: state[name].half()}, "the policy has")):
        folder = tmp_path / label
        folder.mkdir()
        shutil.copyfile(tmp_path / "adapter/adapter_config.json", folder / "adapter_config.json")
        save_file(broken, folder / "adapter_model.safetensors")
        with pytest.raises(ValueError, match=message):
            load_adapter(tiny_policy(0), folder)


# ---------------------------------------------------------------------- the evaluation of a training run on its adapter
def samples_of(root, step):
    (path,) = (root / "evaluation" / f"step-{step:09d}").glob("*/manifest.json")
    manifest = json.loads(path.read_text())
    summary = json.loads((path.parent / "summary.json").read_text())
    return {sample["sample_id"]: sample for sample in manifest["samples"]}, summary


def test_adapter_evaluation_is_the_evaluation_of_the_training_run(tmp_path, monkeypatch, capsys):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from test_flowrdm import RUN_BLOCK, lora_parts, run_config

    from visual_rl.backends import sd3
    from visual_rl.config import load_config
    from visual_rl.flowrdm import directions as fd
    from visual_rl.flowrdm import released

    for key, value in (("features", None), ("owner", None), ("bandwidth", {})):
        monkeypatch.setitem(fd._STATE, key, value)
    path = run_config(tmp_path, RUN_BLOCK)
    content = yaml.safe_load(path.read_text())
    content["evaluation"]["every_updates"] = 2
    path.write_text(yaml.safe_dump(content))
    built = []

    def capture(c):
        built.append(lora_parts(c))
        return built[-1]

    monkeypatch.setattr(sd3, "load_components", capture)
    sd3.run(load_config(path))  # four updates, evaluated after the last one
    reference, reference_summary = samples_of(tmp_path / "run", 4)
    before, _ = samples_of(tmp_path / "run", 0)
    assert any(reference[key]["scores"]["weighted"] != before[key]["scores"]["weighted"] for key in reference)  # training moved it

    weights = tmp_path / "weights" / "tiny"
    weights.parent.mkdir()
    built[-1].adapter.transformer.save_pretrained(weights, safe_serialization=True)  # the trained LoRA, as visual_rl.export writes it
    data = (weights / "adapter_model.safetensors").read_bytes()
    record = {"path": "tiny/adapter_model.safetensors", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "weights": "tiny"}
    stored = {"optimizer_step": 4, "evaluation": {"reward": reference_summary["eval/reward"]}}
    (weights.parent / "manifest.json").write_text(json.dumps({"format": 1, "weights": {"tiny": stored}, "files": [record]}))

    for shards, tolerance in ((1, 0.0), (2, 1e-5)):  # one shard batches the rows as the single-device run did
        root = tmp_path / f"eval{shards}"
        c = load_config(path, {"runtime": {"output_dir": str(root)}})
        with pytest.raises(ValueError, match="not evaluated yet"):
            released.publish(c, step=4, shards=shards)
        directory = released.evaluate_shards(c, weights, step=4, shards=shards)
        assert directory == root / "evaluation/step-000000004/adapter"
        summary = released.publish(c, step=4, shards=shards)
        ours, stored_summary = samples_of(root, 4)
        assert summary["eval/reward"] == stored_summary["eval/reward"] and summary["eval/samples"] == len(reference) == 4
        assert summary["eval/reward"] == pytest.approx(reference_summary["eval/reward"], abs=tolerance)
        for key, sample in reference.items():
            assert ours[key]["seed"] == sample["seed"] and ours[key]["prompt"] == sample["prompt"]
            assert ours[key]["scores"]["weighted"] == pytest.approx(sample["scores"]["weighted"], abs=tolerance)
            assert (root / ours[key]["path"]).is_file()
    loads = len(built)
    assert released.evaluate_shards(c, weights, step=4, shards=2) == directory and len(built) == loads  # finished shards are kept
    with pytest.raises(ValueError, match="another number of shards"):
        released.publish(c, step=4, shards=1)

    # the command line: one worker per shard, then the merge, with the stored evaluation next to the new one
    arguments = ["--config", str(path), "--weights", str(weights), "--output-dir", str(tmp_path / "cli"), "--shards", "2"]
    monkeypatch.setenv("VISUAL_RL_ASSET_ROOT", str(tmp_path / "assets"))
    assert released.main([*arguments, "--prepare-only"]) == 0
    assert json.loads(capsys.readouterr().out) == {"prepared": True, "name": "sd3-native-test", "weights": str(weights),
                                                    "in_manifest": True, "step": 4}
    for worker in (0, 1):
        assert released.main([*arguments, "--worker", str(worker), "--workers", "2"]) == 0
    assert released.main([*arguments, "--publish-only"]) == 0
    out = capsys.readouterr().out
    assert "tiny at update 4: 4 images" in out and "training run" in out and "difference" in out
    assert samples_of(tmp_path / "cli", 4)[1]["eval/reward"] == pytest.approx(reference_summary["eval/reward"], abs=1e-5)

    (weights / "adapter_model.safetensors").write_bytes(data[:-1] + bytes([data[-1] ^ 1]))  # a damaged download is not evaluated
    assert released.main([*arguments, "--publish-only"]) == 2 and "differs from the manifest" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------------- the generator
def test_generate_draws_with_the_adapter_attached(tmp_path, real_pipeline):  # noqa: F811
    diffusers = pytest.importorskip("diffusers")
    peft = pytest.importorskip("peft")
    generate = script("generate")
    torch.manual_seed(5)
    pipeline = real_pipeline
    pipeline.register_modules(
        transformer=diffusers.SD3Transformer2DModel(
            sample_size=4, patch_size=2, in_channels=2, out_channels=2, num_layers=1, attention_head_dim=8,
            num_attention_heads=2, joint_attention_dim=24, caption_projection_dim=16, pooled_projection_dim=10, pos_embed_max_size=4),
        vae=diffusers.AutoencoderKL(
            in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",),
            block_out_channels=(8,), layers_per_block=1, latent_channels=2, norm_num_groups=4, sample_size=4,
            scaling_factor=2.0, shift_factor=0.25))
    base = tmp_path / "base"
    pipeline.save_pretrained(base)
    policy = peft.get_peft_model(
        diffusers.SD3Transformer2DModel.from_pretrained(base, subfolder="transformer"),
        peft.LoraConfig(r=2, lora_alpha=4, target_modules=["to_q", "to_v"], init_lora_weights="gaussian"))
    with torch.no_grad():
        for name, parameter in policy.named_parameters():
            if "lora_" in name:
                parameter.normal_(std=2.0)
    policy.save_pretrained(tmp_path / "adapter", safe_serialization=True)

    common = ["--base", str(base), "--prompt", "red cube", "--prompt", "blue sphere", "--samples", "2", "--device", "cpu",
              "--steps", "2", "--height", "4", "--width", "4", "--max-sequence-length", "5", "--batch", "3"]
    assert generate.main(["--weights", str(tmp_path / "adapter"), "--output", str(tmp_path / "tuned"), *common]) == 0
    assert generate.main(["--model", "sd3", "--output", str(tmp_path / "plain"), *common]) == 0
    record = json.loads((tmp_path / "tuned/generation.json").read_text())
    assert [(r["prompt"], r["sample"], r["seed"]) for r in record["images"]] == [
        ("red cube", 0, 42), ("red cube", 1, 43), ("blue sphere", 0, 44), ("blue sphere", 1, 45)]
    assert record["model"] == "sd3" and record["steps"] == 2 and record["guidance_scale"] == 1.0 and record["dtype"] == "float32"
    assert json.loads((tmp_path / "plain/generation.json").read_text())["weights"] is None

    from PIL import Image

    def pixels(folder, row):
        return torch.tensor(list(Image.open(tmp_path / folder / f"{row:05d}.png").tobytes()), dtype=torch.int16)

    # the reference: the same pipeline with the adapter attached and not merged, the noise of row 2
    attached = diffusers.StableDiffusion3Pipeline.from_pretrained(base, transformer=policy)
    attached.set_progress_bar_config(disable=True)
    reference = attached(prompt=["blue sphere"], height=4, width=4, num_inference_steps=2, guidance_scale=1.0, max_sequence_length=5,
                         generator=[torch.Generator().manual_seed(44)]).images[0]
    reference = torch.tensor(list(reference.tobytes()), dtype=torch.int16)
    assert (pixels("tuned", 2) - reference).abs().max() == 0
    assert (pixels("plain", 2) - reference).abs().max() > 1            # the base model draws another image
    with pytest.raises(SystemExit, match="--model says flux"):
        generate.main(["--weights", str(tmp_path / "adapter"), "--model", "flux", "--output", str(tmp_path / "x"), *common])
    with pytest.raises(SystemExit, match="pass --weights"):
        generate.main(["--output", str(tmp_path / "x"), *common])
