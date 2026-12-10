"""Tests of the tools of the video part (CPU, seconds). Run from the repository root:

    PYTHONPATH=visual/src python -m pytest video/tests
"""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

VIDEO = Path(__file__).resolve().parents[1]
for folder in ("world_model", "wan22_release", "wan22", "."):
    sys.path.insert(0, str(VIDEO / folder))

import average_weights  # noqa: E402
import clip_prompts  # noqa: E402
import curves  # noqa: E402
import export_weights  # noqa: E402
import generate_diffusers  # noqa: E402
import judge  # noqa: E402
import physics_iq  # noqa: E402
import prompts  # noqa: E402
import sdpa_attention  # noqa: E402
import simulated_clips  # noqa: E402
import videoscore2  # noqa: E402

sys.modules.pop("weights", None)  # robot/ has a module of this name; a run over both parts imports each from its folder
import weights  # noqa: E402

INDEX = "diffusion_pytorch_model.safetensors.index.json"


def run_tool(path, *args):
    return subprocess.run([sys.executable, str(path), *map(str, args)], check=True, capture_output=True, text=True).stdout


# --------------------------------------------------------------------------------------------------- world model
def test_the_rank_sum_pick_ranks_each_metric_among_the_samples_and_takes_the_largest_sum():
    assert physics_iq.ranks([0.3, 0.9, 0.3, 0.1]).tolist() == [2.5, 4.0, 2.5, 1.0]
    assert physics_iq.pick([0.2, 0.9, 0.5]) == 1 and physics_iq.pick([0.7, 0.7, 0.1]) == 0

    def pairs(values):   # {(a, b): value} -> sample x sample, both directions, NaN on the diagonal
        matrix = np.full((3, 3), np.nan)
        for (a, b), value in values.items():
            matrix[a, b] = matrix[b, a] = value
        return matrix

    near = pairs({(0, 1): 0.8, (1, 2): 0.8, (0, 2): 0.2})            # the second sample is close to both others
    error = pairs({(0, 1): 0.01, (1, 2): 0.01, (0, 2): 0.05})
    sums = physics_iq.rank_sum(np.stack([near, near, near, error]))
    assert sums.tolist() == [6.0, 12.0, 6.0] and physics_iq.pick(sums.tolist()) == 1
    flat = pairs({(0, 1): 0.5, (1, 2): 0.5, (0, 2): 0.5})
    assert physics_iq.pick(physics_iq.rank_sum(np.stack([flat] * 4)).tolist()) == 0   # a tie goes to the first sample
    # ranks, not sizes: the first sample leads three metrics by a hair and has by far the largest pixel error
    lead = pairs({(0, 1): 0.52, (0, 2): 0.52, (1, 2): 0.50})         # means 0.52, 0.51, 0.51
    far = pairs({(0, 1): 0.9, (0, 2): 0.9, (1, 2): 0.01})            # means 0.9, 0.455, 0.455: the first is the worst
    assert physics_iq.rank_sum(np.stack([lead, lead, lead, far])).tolist() == [10.0, 7.0, 7.0]


def test_the_four_run_table_averages_runs_and_pairs_models_over_items():
    items = [f"item{i}" for i in range(40)]
    rng = np.random.default_rng(0)

    def run(offset):
        scores = {name: {"final": 50 + offset + rng.normal(), **{metric: 40 + offset for metric in physics_iq.METRICS}} for name in items}
        return float(np.mean([v["final"] for v in scores.values()])), scores

    stored = {f"{model}-s{seed}": run(offset) for model, offset in (("base", 0.0), ("ours", 5.0)) for seed in "0123"}
    table, per_item = physics_iq.four_run_table([("base", "base-s{seed}"), ("ours", "ours-s{seed}"), ("one", "ours-s0,ours-s1")],
                                                list("0123"), stored.__getitem__)
    assert table["ours"]["mean"] == pytest.approx(np.mean([stored[f"ours-s{s}"][0] for s in "0123"]))
    assert table["ours"]["sd"] == pytest.approx(np.std([stored[f"ours-s{s}"][0] for s in "0123"], ddof=1))
    assert table["ours"]["parts"]["ST"] == pytest.approx(45.0) and len(table["one"]["runs"]) == 2
    low, high = physics_iq.bootstrap_interval(per_item["ours"] - per_item["base"])
    assert 4.0 < low < 5.0 < high < 6.0


def _export(root, name, seed):
    generator = torch.Generator().manual_seed(seed)
    folder = root / name / "transformer"
    folder.mkdir(parents=True)
    (root / name / "model_index.json").write_text("{}")
    weights = {"a.safetensors": {"x.weight": torch.randn(4, 3, generator=generator).to(torch.bfloat16)},
               "b.safetensors": {"y.bias": torch.randn(5, generator=generator)}}
    for shard, tensors in weights.items():
        save_file(tensors, str(folder / shard))
    (folder / INDEX).write_text(json.dumps({"weight_map": {key: shard for shard, tensors in weights.items() for key in tensors}}))
    (folder / "config.json").write_text("{}")
    return {key: value for tensors in weights.values() for key, value in tensors.items()}


def test_the_weight_average_is_the_uniform_mean_in_each_tensors_own_dtype(tmp_path):
    members = [_export(tmp_path, f"run{i}", i) for i in range(3)]
    average_weights.average(str(tmp_path / "out"), [str(tmp_path / f"run{i}") for i in range(3)])
    merged = {**load_file(str(tmp_path / "out/transformer/a.safetensors")), **load_file(str(tmp_path / "out/transformer/b.safetensors"))}
    for key in members[0]:
        expected = sum(member[key].float() for member in members) / 3
        assert merged[key].dtype == members[0][key].dtype
        assert torch.allclose(merged[key].float(), expected, atol=1e-2 if merged[key].dtype == torch.bfloat16 else 1e-6)
    assert (tmp_path / "out/model_index.json").is_symlink()
    with pytest.raises(SystemExit):
        average_weights.average(str(tmp_path / "out"), [str(tmp_path / f"run{i}") for i in range(3)])   # no overwrite


def test_the_view_for_the_released_loader_names_the_exports_own_shards(tmp_path):
    _export(tmp_path, "export", 0)
    base = tmp_path / "snapshot"
    (base / "vision_encoder").mkdir(parents=True)
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "x.weight": "transformer/old-1.safetensors", "y.bias": "transformer/old-2.safetensors", "v.w": "vision_encoder/model.safetensors"}}))
    save_file({"v.w": torch.zeros(1)}, str(base / "vision_encoder/model.safetensors"))
    run_tool(VIDEO / "world_model/released_view.py", tmp_path / "export", tmp_path / "view", "--base", base)
    root = json.loads((tmp_path / "view/model.safetensors.index.json").read_text())["weight_map"]
    assert root == {"x.weight": "transformer/a.safetensors", "y.bias": "transformer/b.safetensors", "v.w": "vision_encoder/model.safetensors"}
    assert (tmp_path / "view/transformer").is_symlink() and not (tmp_path / "view/model.safetensors.index.json").is_symlink()


def test_the_stored_samples_keep_the_generated_latent_frames_in_shards(tmp_path):
    rows = [{"sample_id": f"clip{i}", "prompt": f"p{i}"} for i in range(3)]
    (tmp_path / "prompts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    meta = {"steps": "50", "guidance": "3.0", "shift": "4.75", "height": "64", "width": "64", "num_frames": "9", "cond_latents": "1"}
    latents = {}
    for seed in range(2):
        (tmp_path / f"run{seed}/latents").mkdir(parents=True)
        for row in rows:
            value = torch.randn(1, 48, 3, 4, 4, generator=torch.Generator().manual_seed(seed * 10 + int(row["sample_id"][-1])))
            latents[(seed, row["sample_id"])] = value
            save_file({"latents": value.to(torch.bfloat16)}, str(tmp_path / f"run{seed}/latents/{row['sample_id']}.safetensors"),
                      metadata={**meta, "seed": str(seed)})
    run_tool(VIDEO / "world_model/sample_cache.py", "--runs", tmp_path / "run0", tmp_path / "run1", "--manifest", tmp_path / "prompts.jsonl",
             "--revision", "r1", "--out", tmp_path / "cache", "--shards", 2, "--cond-latent-frames", 1)
    manifest = json.loads((tmp_path / "cache/manifest.json").read_text())
    assert manifest["count"] == 6 and manifest["latent_shape"] == [48, 2, 4, 4] and manifest["revision"] == "r1"
    shard = json.loads((tmp_path / "cache/shard-001.json").read_text())
    stored = load_file(str(tmp_path / "cache/samples-001.safetensors"))["latents"]
    assert [row["index"] for row in shard["rows"]] == [1, 3, 5] and stored.shape == (3, 48, 2, 4, 4)
    first = shard["rows"][0]
    seed = int(first["source"].split("seed")[1])
    assert torch.equal(stored[0], latents[(seed, first["sample_id"])][0, :, 1:].to(torch.bfloat16))


def test_inputs_of_both_samplers_come_from_the_take_one_rows_of_the_descriptions(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    with open(tmp_path / "descriptions.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ["scenario", "generated_video_name", "description"])
        writer.writeheader()
        for item, view, take in (("0002", "perspective-left", 1), ("0001", "perspective-center", 1), ("0001", "perspective-center", 2)):
            scenario = f"{item}_{view}_take-{take}_trimmed-ball.mp4"
            writer.writerow({"scenario": scenario, "generated_video_name": f"{item}_{view}_trimmed-ball.mp4", "description": json.dumps({"k": item})})
            generate_diffusers.conditioning_clip(clips, scenario).write_bytes(scenario.encode())
    rows = generate_diffusers.rows_to_generate(tmp_path / "descriptions.csv")
    assert [row["generated_video_name"][:4] for row in rows] == ["0001", "0002"]
    assert len(generate_diffusers.rows_to_generate(tmp_path / "descriptions.csv", "2")) == 1
    run_tool(VIDEO / "world_model/inputs_manifest.py", "--descriptions", tmp_path / "descriptions.csv", "--clips", clips, "--out", tmp_path / "set/prompts_src.jsonl")
    source = [json.loads(line) for line in open(tmp_path / "set/prompts_src.jsonl")]
    assert source[0]["sample_id"] == "0001_perspective-center_trimmed-ball" and source[0]["metadata"]["clip"]["path"].startswith("../clips/")
    run_tool(VIDEO / "world_model/released_inputs.py", "--descriptions", tmp_path / "descriptions.csv", "--clips", clips, "--out", tmp_path / "in",
             "--seed", 3, "--shards", 2)
    row = json.loads((tmp_path / "in/shard-001.jsonl").read_text())   # the rows keep the order of the descriptions
    assert row["name"] == source[0]["sample_id"] and row["seed"] == 3 and row["num_frames"] == 189 and len(row["condition_frame_indexes_vision"]) == 18


def test_the_crop_window_is_sixteen_by_nine_inside_the_frame_and_the_template_has_the_prompt_keys():
    footprint = np.zeros((540, 960), bool)
    footprint[300:340, 100:260] = True
    x0, y0, w, h = simulated_clips.crop_box(footprint, 1920, 1080)
    assert w / h == pytest.approx(16 / 9, rel=1e-2) and w == 1280 and 0 <= x0 and x0 + w <= 1920 and 0 <= y0 and y0 + h <= 1080
    assert simulated_clips.crop_box(np.zeros((540, 960), bool), 1920, 1080) is None
    assert tuple(json.loads(simulated_clips.template_prompt("a ball rolls"))) == clip_prompts.KEYS


def test_a_written_prompt_is_checked_and_gets_the_fixed_values():
    answer = {key: "" for key in clip_prompts.KEYS}
    answer.update(subjects=[{"name": "ball"}], actions=[{"description": "rolls"}], segments=[{"description": "rolls"}],
                  temporal_caption="A red ball rolls down the ramp and hits the block at the bottom.", fps=30)
    prompt = json.loads(clip_prompts.check("Here it is: " + json.dumps(answer)))
    assert prompt["fps"] == 24 and prompt["duration"] == "0:04" and prompt["resolution"] == {"W": 1280, "H": 720}
    with pytest.raises(ValueError):
        clip_prompts.check(json.dumps({**answer, "subjects": []}))
    with pytest.raises(clip_prompts.TooLong):
        clip_prompts.check(json.dumps({**answer, "context": "x" * clip_prompts.LIMIT}))


def test_the_references_of_the_physics_reward_are_read_back_by_the_reward(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("av")
    import reference_cache
    from visual_rl.rewards.physics import PhysicsReward, roundtrip_mp4

    def clip(offset):
        frames = torch.zeros(12, 3, 90, 160, dtype=torch.uint8)
        for t in range(12):
            frames[t, :, 30:50, 10 + offset + 8 * t:30 + offset + 8 * t] = 220
        return roundtrip_mp4(frames, fps=24, crf=18, directory=str(tmp_path))

    moving, other = clip(0), clip(40)
    manifest = tmp_path / "prompts.jsonl"
    manifest.write_text(json.dumps({"sample_id": "clip-a", "prompt": "a block slides"}) + "\n")
    (tmp_path / "truth").mkdir()
    reference_cache.write_continuation(tmp_path / "truth", "clip-a", moving, simulated_clips.VAR)
    reference_cache.write_manifest(tmp_path / "truth", kind="continuation", count=1)
    reward = PhysicsReward(weights={"continuation": 1.0}, reference=tmp_path / "truth", manifest=manifest, workers=1)
    scores = reward.score_frames([moving, other], ["a block slides"] * 2).weighted
    assert float(scores[0]) == pytest.approx(1.0) and float(scores[1]) < 0.6
    for seed, video in enumerate((moving, other)):
        (tmp_path / f"s{seed}").mkdir()
        generate_diffusers.encode(video.permute(0, 2, 3, 1).numpy(), tmp_path / f"s{seed}/clip-a.mp4")
    reference_cache.agreement(str(manifest), [str(tmp_path / "s0"), str(tmp_path / "s1")], str(tmp_path / "masks"), procs=1)
    stored = np.load(tmp_path / "masks/clip-a.npz")
    assert tuple(stored["shape"]) == (2, 12, 540, 960)
    agreement = PhysicsReward(weights={"agreement": 1.0}, reference=tmp_path / "masks", manifest=manifest, workers=1)
    assert 0.3 < float(agreement.score_frames([moving], ["a block slides"]).weighted[0]) < 0.9


# ----------------------------------------------------------------------------------------------- Wan2.2 release
def test_the_evaluation_prompts_are_128_rows_of_the_benchmark(tmp_path):
    rows = prompts.evaluation_rows()
    assert len(rows) == len(set(rows)) == 128 and rows == sorted(rows) and 0 <= rows[0] and rows[-1] < 1003
    with open(tmp_path / "benchmark.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ["prompt", "concept", "motion_level"])
        writer.writeheader()
        writer.writerows({"prompt": f"prompt {i}", "concept": "scene", "motion_level": "low"} for i in range(1003))
    run_tool(VIDEO / "wan22_release/prompts.py", "split", "--benchmark", tmp_path / "benchmark.csv", "--out", tmp_path)
    held_out = [json.loads(line) for line in open(tmp_path / "evaluation_raw.jsonl")]
    train = [json.loads(line) for line in open(tmp_path / "train_raw.jsonl")]
    assert [row["id"] for row in held_out] == [f"mgb{i:04d}" for i in rows] and len(train) == 875
    assert not {row["id"] for row in held_out} & {row["id"] for row in train}


def test_the_name_map_is_one_to_one_and_renames_a_state_dict(tmp_path, monkeypatch):
    names = json.loads(export_weights.NAME_MAP.read_text())
    assert len(names) == len(set(names.values())) == 825
    state = {key: torch.full((1,), float(index)) for index, key in enumerate(names)}
    save_file(state, str(tmp_path / "merged.safetensors"))
    run_tool(VIDEO / "wan22_release/export_weights.py", "rename", tmp_path / "merged.safetensors", tmp_path / "renamed.safetensors")
    renamed = load_file(str(tmp_path / "renamed.safetensors"))
    assert set(renamed) == set(names.values()) and all(torch.equal(renamed[names[key]], state[key]) for key in names)
    save_file({key: state[key] for key in list(state)[:-1]}, str(tmp_path / "short.safetensors"))
    with pytest.raises(subprocess.CalledProcessError):
        run_tool(VIDEO / "wan22_release/export_weights.py", "rename", tmp_path / "short.safetensors", tmp_path / "x.safetensors")


def test_the_preference_counts_a_tie_as_half_and_pairs_two_evaluations_by_prompt(tmp_path):
    rows = [{"overall": "x"}] * 6 + [{"overall": "y"}] * 2 + [{"overall": "tie"}] * 2
    x, y, ties, rate, low, high = judge.preference(rows, "overall", resamples=2000)
    assert (x, y, ties) == (6, 2, 2) and rate == pytest.approx(0.7) and low < 0.7 < high
    for run, step in (("a", 24), ("b", 24)):
        folder = tmp_path / run / "evaluation" / f"step-{step:09d}" / "id"
        folder.mkdir(parents=True)
        samples = [{"sample_id": f"p{i}", "prompt": f"prompt {i}", "path": f"evaluation/step-{step:09d}/id/p{i}.mp4"} for i in range(3)]
        for sample in samples:
            (tmp_path / run / sample["path"]).write_bytes(b"")
        (folder / "manifest.json").write_text(json.dumps({"samples": samples}))
    run_tool(VIDEO / "wan22_release/judge.py", "pairs", "--x", tmp_path / "a", "--x-step", 24, "--y", tmp_path / "b", "--y-step", 24,
             "--out", tmp_path / "pairs.jsonl")
    pairs = [json.loads(line) for line in open(tmp_path / "pairs.jsonl")]
    assert [pair["key"] for pair in pairs] == ["p0", "p1", "p2"] and pairs[0]["x"].endswith("a/evaluation/step-000000024/id/p0.mp4")
    assert set(judge.SCHEMA["required"]) == {*judge.CRITERIA, "notes"}


def test_the_score_position_is_the_digit_after_the_last_label():
    class Tokenizer:   # one token per character
        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i) for i in ids)

    text = "Visual Quality Analysis: fine.\nvisual quality: 4;\ntext-to-video alignment: 3,\n"
    ids = [ord(c) for c in text]
    position, digit = videoscore2.score_position(videoscore2.DIMENSIONS[0][1], Tokenizer(), ids)
    assert digit == 4 and text[position] == "4"
    assert videoscore2.score_position(videoscore2.DIMENSIONS[2][1], Tokenizer(), ids) == (-1, None)



def test_the_attention_stand_in_attends_within_each_packed_sequence_and_leaves_an_installed_package(monkeypatch):
    torch.manual_seed(0)
    heads, dim, q_lengths, k_lengths = 2, 4, [3, 5], [4, 2]
    q, k, v = (torch.randn(sum(lengths), heads, dim, dtype=torch.float64) for lengths in (q_lengths, k_lengths, k_lengths))
    starts = lambda lengths: torch.tensor([0, *np.cumsum(lengths)], dtype=torch.int32)  # noqa: E731
    out = sdpa_attention.flash_attn_varlen_func(q, k, v, starts(q_lengths), starts(k_lengths), max(q_lengths), max(k_lengths),
                                                dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
                                                deterministic=False)
    assert out.shape == q.shape
    q0, k0 = 0, 0
    for q_length, k_length in zip(q_lengths, k_lengths):
        for head in range(heads):
            weights_ = torch.softmax(q[q0:q0 + q_length, head] @ k[k0:k0 + k_length, head].T / dim ** 0.5, dim=-1)
            assert torch.allclose(out[q0:q0 + q_length, head], weights_ @ v[k0:k0 + k_length, head], atol=1e-12)
        q0, k0 = q0 + q_length, k0 + k_length
    with pytest.raises(NotImplementedError):
        sdpa_attention.flash_attn_varlen_func(q, k, v, starts(q_lengths), starts(k_lengths), causal=True)

    installed = object()
    monkeypatch.setitem(sys.modules, "flash_attn", installed)
    assert sdpa_attention.install() is False and sys.modules["flash_attn"] is installed
    monkeypatch.delitem(sys.modules, "flash_attn")
    monkeypatch.setattr(sdpa_attention.importlib.util, "find_spec", lambda name: None)
    assert sdpa_attention.install() is True
    assert sys.modules["flash_attn"].flash_attn_varlen_func is sdpa_attention.flash_attn_varlen_func
    assert sys.modules["flash_attn"].__spec__.name == "flash_attn"
    monkeypatch.delitem(sys.modules, "flash_attn")


# ------------------------------------------------------------------------------------------- Wan2.2 VideoReward
def _run(root, per_update, rewards, resume_at=None):
    """A run directory with two updates per rollout and an evaluation every 20 updates."""
    root.mkdir(parents=True)
    seconds, lines = 0.0, []
    for step in range(1, max(rewards) + 1):
        seconds += (2 * per_update * 0.9 if step % 2 else 2 * per_update * 0.1) + (5000.0 if step == resume_at else 0.0)
        lines.append({"train/optimizer_step": step, "cost/training_seconds": seconds, "cost/gpu_count": 64})
    (root / "metrics.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    for step, value in rewards.items():
        folder = root / "evaluation" / f"step-{step:09d}" / "id"
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text("{}")
        samples = [{"sample_id": f"p{i}", "scores": {"fixed_normalized": {"VQ": value + 0.01 * i, "MQ": value, "TA": value}}} for i in range(10)]
        (folder / "rank-000.json").write_text(json.dumps({"samples": samples}))


def test_curves_count_training_gpu_hours_without_the_checkpoint_load_and_pair_by_prompt(tmp_path):
    _run(tmp_path / "ours", 60.0, {0: -1.0, 20: 0.0, 40: 0.6}, resume_at=21)
    _run(tmp_path / "art", 30.0, {0: -1.0, 20: -0.5, 40: 0.0, 60: 0.2, 80: 0.3})
    ours, art = curves.load_run(str(tmp_path / "ours")), curves.load_run(str(tmp_path / "art"))
    assert ours["gpu_hours_per_update"] == pytest.approx(60.0 * 64 / 3600)
    assert ours["evaluations"][40]["gpu_hours"] == pytest.approx(40 * 60.0 * 64 / 3600)   # the 5 000 s of the resume are not counted
    assert ours["evaluations"][40]["reward"] == pytest.approx(0.6 + 0.2 * 0.045)
    mean, low, high = curves.paired(ours["evaluations"][40]["samples"], art["evaluations"][80]["samples"])
    assert mean == pytest.approx(0.3) and low == pytest.approx(0.3) and high == pytest.approx(0.3)
    assert curves.last_in_budget(art, 32.0) == 60 and curves.last_in_budget(art, 30.0) == 40
    level = art["evaluations"][80]["reward"]
    assert curves.crossing(ours, level) == pytest.approx(ours["evaluations"][20]["gpu_hours"] * (1 + (level - 0.009) / 0.6), rel=1e-6)


# ----------------------------------------------------------------------------------------------- released weights
def test_the_pinned_manifest_lists_each_file_once_with_its_size_and_sha256():
    data = weights.manifest()
    paths = [entry["path"] for entry in data["files"]]
    assert len(paths) == len(set(paths)) and {entry["model"] for entry in data["files"]} == set(data["models"])
    assert all(entry["bytes"] > 0 and re.fullmatch("[0-9a-f]{64}", entry["sha256"]) for entry in data["files"])
    assert all(re.fullmatch("[0-9a-f]{40}", model["base"]["revision"]) for model in data["models"].values())
    # the files that the two evaluation scripts read
    assert {"wan22_release/flowrdm.safetensors", "wan22_release/evaluation_prompts.jsonl"} <= set(paths)
    transformer = "cosmos3_nano/averaged/transformer/"
    assert transformer + INDEX in paths and len([path for path in paths if path.startswith(transformer + "diffusion_pytorch_model-")]) == 6
    transformer = "cosmos3_super/averaged/transformer/"
    assert transformer + INDEX in paths and len([path for path in paths if path.startswith(transformer + "diffusion_pytorch_model-")]) == 25


def test_a_download_fetches_what_is_missing_and_a_changed_file_fails_the_check(tmp_path):
    remote, root = tmp_path / "remote", tmp_path / "weights"
    content = {"a/model.safetensors": b"weights" * 100, "a/prompts.jsonl": b"{}\n", "b/transformer/config.json": b"{}"}
    entries = []
    for path, value in content.items():
        (remote / path).parent.mkdir(parents=True, exist_ok=True)
        (remote / path).write_bytes(value)
        entries.append({"path": path, "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest(), "model": path[0]})
    data = {"format": 1, "models": {"a": {}, "b": {}}, "files": entries}
    fetched = []

    def fetch(repository, filename, local_dir, revision):
        fetched.append(filename)
        (Path(local_dir) / filename).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(remote / filename, Path(local_dir) / filename)

    only_a = weights.files(data, ["a"])
    assert [entry["path"] for entry in only_a] == ["a/model.safetensors", "a/prompts.jsonl"]
    assert weights.check(root, only_a) == 2                                                    # nothing there yet
    assert weights.download(root, only_a, "owner/name", fetch=fetch) == 0 and fetched == [entry["path"] for entry in only_a]
    assert weights.download(root, only_a, "owner/name", fetch=fetch) == 0 and len(fetched) == 2   # in place: not fetched again
    assert weights.check(root, only_a) == 0 and not (root / "b").exists()
    (root / "a/prompts.jsonl").write_bytes(b"[]\n")                                            # same size, other content
    assert weights.difference(root, only_a[1]) == "sha256 differs from the manifest" and weights.check(root, only_a) == 1
    assert weights.download(root, only_a, "owner/name", fetch=fetch) == 0 and fetched[2:] == ["a/prompts.jsonl"]
    (remote / "a/prompts.jsonl").write_bytes(b"[]\n")                                          # the repository holds another file
    (root / "a/prompts.jsonl").unlink()
    assert weights.download(root, only_a, "owner/name", fetch=fetch) == 1
    with pytest.raises(SystemExit):
        weights.files(data, ["c"])


def test_the_release_evaluation_samples_both_models_on_every_gpu_and_pairs_them(tmp_path):
    """``wan22_release/evaluate.sh`` with a stand-in for the Wan2.2 release: a model of one weight, and a video file
    that holds the weight, the seed and the GPU of the process."""
    release = tmp_path / "Wan2.2" / "wan"
    (release / "utils").mkdir(parents=True)
    (release / "configs.py").write_text(
        "from types import SimpleNamespace\n"
        "WAN_CONFIGS = {'ti2v-5B': SimpleNamespace(frame_num=5, sample_steps=2, sample_shift=5.0, sample_guide_scale=5.0, sample_fps=24)}\n"
        "SIZE_CONFIGS = {'1280*704': (1280, 704)}\nMAX_AREA_CONFIGS = {'1280*704': 1280 * 704}\n")
    (release / "textimage2video.py").write_text(
        "import os\nimport torch\n\n\n"
        "class WanTI2V:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.model = torch.nn.Linear(1, 1, bias=False)\n"
        "        torch.nn.init.zeros_(self.model.weight)\n\n"
        "    def generate(self, prompt, seed, **kwargs):\n"
        "        return torch.tensor([float(self.model.weight), float(seed), float(os.environ['CUDA_VISIBLE_DEVICES'])])\n")
    (release / "utils" / "utils.py").write_text(
        "def save_video(tensor, save_file, **kwargs):\n"
        "    open(save_file, 'w').write(' '.join(str(int(value)) for value in tensor[0]))\n")
    folder = tmp_path / "weights" / "wan22_release"
    folder.mkdir(parents=True)
    save_file({"weight": torch.full((1, 1), 3.0)}, str(folder / "flowrdm.safetensors"))
    (folder / "evaluation_prompts.jsonl").write_text("".join(json.dumps({"id": f"p{i}", "prompt": f"prompt {i}"}) + "\n" for i in range(3)))
    out = tmp_path / "out"
    env = dict(os.environ, WAN22_CODE=str(tmp_path / "Wan2.2"), WAN22_CHECKPOINT="unused", WEIGHTS=str(folder), OUT=str(out),
               GPUS="0 1", PYTHON=sys.executable)
    env.pop("VIDEOSCORE2", None)
    for _ in range(2):   # the second start finds every video in place
        subprocess.run(["bash", str(VIDEO / "wan22_release/evaluate.sh")], check=True, capture_output=True, text=True, env=env)
    jobs = [(f"p{i}", seed) for i in range(3) for seed in (0, 1)]
    for name, weight in (("base", 0), ("flowrdm", 3)):
        assert sorted(os.listdir(out / name)) == sorted(f"{key}_s{seed}.mp4" for key, seed in jobs)
        for index, (key, seed) in enumerate(jobs):   # the jobs go round-robin over the two GPUs
            assert (out / name / f"{key}_s{seed}.mp4").read_text() == f"{weight} {seed} {index % 2}"
    log = open(out / "logs/generate-flowrdm-gpu1.log").read()
    assert "shard 1/2: 3 of 3 to do" in log and "shard 1/2: 0 of 3 to do" in log
    pairs = [json.loads(line) for line in open(out / "pairs.jsonl")]
    assert [pair["key"] for pair in pairs] == [f"{key}_s{seed}" for key, seed in jobs]
    assert pairs[0]["x"] == f"{out}/flowrdm/p0_s0.mp4" and pairs[0]["y"] == f"{out}/base/p0_s0.mp4" and pairs[0]["prompt"] == "prompt 0"


def test_the_world_model_evaluation_names_a_missing_setting():
    subprocess.run(["bash", "-n", str(VIDEO / "world_model/evaluate.sh")], check=True)
    env = {key: value for key, value in os.environ.items() if key != "NAME"}
    result = subprocess.run(["bash", str(VIDEO / "world_model/evaluate.sh")], capture_output=True, text=True, env=env)
    assert result.returncode != 0 and "NAME" in result.stderr
