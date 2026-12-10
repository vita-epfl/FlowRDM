"""FlowRDM in the image runner: settings, transformer features, directions, gradient paths, selection, KL term, tiny runs."""

import json
import math
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
import yaml

from visual_rl import flowrdm
from visual_rl.algorithms import art_scalar_covariance
from visual_rl.flowrdm import directions as fd
from visual_rl.flowrdm.adjoint import adjoint_directions
from visual_rl.flowrdm.features import TransformerFeatures, entry_feature
from visual_rl.flowrdm.mean_token_kl import MeanTokenKL, mean_token_statistics, mean_tokens
from visual_rl.flowrdm.settings import Entry

CPU = torch.device("cpu")
TEXT = {"stream": "text", "block": 1, "noise_level": 0.5, "layer_norm": True}
IMAGE = {"stream": "image", "block": 2, "noise_level": 0.25, "grid": 2}
BLOCK = {"representation": [TEXT, IMAGE, {"stream": "latent", "weight": 0.5}], "kernel": "gaussian", "bandwidth_multiplier": 0.5}


# ---------------------------------------------------------------------------------------------------------------- settings
def test_settings_parse_and_entry_keys():
    assert flowrdm.parse({}) is None
    settings = flowrdm.parse({"flowrdm": {**BLOCK, "sampler_noise": 0.7, "train_steps": [0, 1], "group_selection": True}})
    assert settings.keys == ("text1@50n", "image2@25_g2", "latent")
    assert [entry.weight for entry in settings.entries] == [1.0, 1.0, 0.5]
    assert settings.gradient_path == "states" and settings.field == "mmd" and settings.train_steps == (0, 1)
    clip = flowrdm.parse({"flowrdm": {"representation": [{"stream": "text", "block": 6, "noise_level": 0.65, "tokens": "clip"}], "kernel": "linear"}})
    assert clip.keys == ("text6@65_clip",)


@pytest.mark.parametrize("bad", [
    {"kernel": "laplace"}, {"field": "ot"}, {"gradient_path": "bptt"}, {"unknown": 1}, {"sampler_noise": 1.5},
    {"representation": []}, {"representation": [TEXT, TEXT]}, {"representation": [{"stream": "pixels"}]},
    {"representation": [{"stream": "text", "block": 1, "noise_level": 0.123}]}, {"representation": [{"stream": "image", "block": 1, "noise_level": 0.5, "tokens": "clip"}]},
    {"representation": [{"stream": "latent", "weight": 0}]}, {"train_steps": [0, 0]}, {"train_samples_per_group": -1}, {"group_selection": 1},
])
def test_settings_rejected(bad):
    with pytest.raises(ValueError):
        flowrdm.parse({"flowrdm": {**BLOCK, **bad}})


def test_gaussian_kernel_needs_its_bandwidth_multiplier():
    block = {key: value for key, value in BLOCK.items() if key != "bandwidth_multiplier"}
    with pytest.raises(ValueError):
        flowrdm.parse({"flowrdm": block})
    assert flowrdm.parse({"flowrdm": {**block, "kernel": "linear"}}).kernel == "linear"


# ------------------------------------------------------------------------------------------- features of a tiny transformer
def tiny(seed=0):
    from diffusers import SD3Transformer2DModel

    torch.manual_seed(seed)
    return SD3Transformer2DModel(sample_size=16, patch_size=2, in_channels=16, num_layers=4, attention_head_dim=8, num_attention_heads=4,
                                 joint_attention_dim=24, caption_projection_dim=32, pooled_projection_dim=16, out_channels=16,
                                 pos_embed_max_size=16).eval().requires_grad_(False)


def with_lora(model):
    from peft import LoraConfig, get_peft_model

    peft = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=["to_q", "to_k", "to_v"]))
    for name, p in peft.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.3)  # a non-trivial adapter: "adapter off" is observable
    return peft


def inputs(n=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 16, 16, 16, generator=g), torch.randn(n, 10, 24, generator=g), torch.randn(n, 16, generator=g)


ENTRIES = [Entry("image", 1.0, block=1, noise_level=0.5, grid=4), Entry("text", 1.0, block=2, noise_level=0.5, layer_norm=True),
           Entry("text", 1.0, block=1, noise_level=0.25, reduce="mean"), Entry("image", 1.0, block=3, noise_level=0.25, layer_norm=True)]


def test_features_use_the_base_weights_and_restore_the_model():
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    base = tiny()
    reference = TransformerFeatures(tiny(), CPU, autocast=False, require_adapter=False)
    peft = with_lora(base)
    peft.get_base_model().gradient_checkpointing = True
    provider = TransformerFeatures(peft, CPU, autocast=False)
    x, pe, pp = inputs()
    features = provider.features(x, pe, pp, ENTRIES)
    expected = reference.features(x, pe, pp, ENTRIES)
    assert features["image1@50_g4"].shape == (5, 32 * 16) and features["text1@25_mean"].shape == (5, 32)
    for key in features:
        torch.testing.assert_close(features[key], expected[key])
    assert peft.get_base_model().gradient_checkpointing is True
    assert not any(block._forward_hooks for block in peft.get_base_model().transformer_blocks)
    with pytest.raises(ValueError):
        TransformerFeatures(tiny(), CPU)  # a policy without an adapter has no frozen base to read
    with pytest.raises(ValueError):
        provider.features(x, pe, pp, [Entry("image", block=9, noise_level=0.5)])


def test_pull_back_is_the_gradient_of_the_weighted_features_and_stops_early():
    pytest.importorskip("diffusers")
    model = tiny()
    provider = TransformerFeatures(model, CPU, autocast=False, require_adapter=False, pull_back_chunk=2)
    x, pe, pp = inputs()
    g = torch.Generator().manual_seed(3)
    features = provider.features(x, pe, pp, ENTRIES[:3])
    d = {key: torch.randn(value.shape, generator=g) for key, value in features.items()}
    calls = []
    handle = model.transformer_blocks[3].register_forward_hook(lambda *args: calls.append(1))
    try:
        pulled = provider.pull_back(x, pe, pp, d, ENTRIES[:3])
    finally:
        handle.remove()
    assert not calls  # the deepest entry reads block 2: block 3 never runs
    leaf = x.clone().requires_grad_(True)
    total = 0.0
    for entry in ENTRIES[:3]:
        store = {}
        handles = [block.register_forward_hook(lambda m, i, o, b=b: store.update({("image", b): o[1], ("text", b): o[0]}))
                   for b, block in enumerate(model.transformer_blocks)]
        eps = provider._eps(entry.noise_level, x.shape[1:])
        model(hidden_states=(1 - entry.noise_level) * leaf + entry.noise_level * eps,
              timestep=torch.full((len(x),), entry.noise_level * 1000.0), encoder_hidden_states=pe, pooled_projections=pp, return_dict=False)
        for h in handles:
            h.remove()
        total = total + (entry_feature(store, entry) * d[entry.key]).sum()
    (expected,) = torch.autograd.grad(total, leaf)
    torch.testing.assert_close(pulled.float(), expected, rtol=1e-4, atol=1e-5)
    each = provider.pull_back_each(x, pe, pp, d, ENTRIES[:3])  # one product per entry: they add up to the joint one
    assert set(each) == {entry.key for entry in ENTRIES[:3]}
    torch.testing.assert_close(sum(each.values()).float(), expected, rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------------------------------------------------------- directions
class StubFeatures:
    """Linear features of the flattened latent: the pull-back is the transpose."""

    def __init__(self, dim=6, seed=5, gain=None):
        self.matrix = {}
        self.seed, self.dim, self.gain = seed, dim, gain or {}

    def _matrix(self, key, width):
        if key not in self.matrix:
            self.matrix[key] = torch.randn(self.dim, width, generator=torch.Generator().manual_seed(self.seed + len(self.matrix))) / math.sqrt(width)
        return self.matrix[key]

    def features(self, samples, prompt_embeds, pooled, entries):
        flat = samples.float().flatten(1)
        return {entry.key: flat @ self._matrix(entry.key, flat.shape[1]).T for entry in entries}

    def pull_back_each(self, samples, prompt_embeds, pooled, feature_directions, entries):
        return {entry.key: (self.gain.get(entry.key, 1.0) * feature_directions[entry.key].float()
                            @ self._matrix(entry.key, samples[0].numel())).reshape(samples.shape).double() for entry in entries}

    def pull_back(self, samples, prompt_embeds, pooled, feature_directions, entries):
        return sum(self.pull_back_each(samples, prompt_embeds, pooled, feature_directions, entries).values())


def problem(seed=0, p=4, k=6):
    g = torch.Generator().manual_seed(seed)
    samples = torch.randn(p * k, 4, 8, 8, generator=g)
    rewards = torch.rand(p * k, generator=g).round(decimals=2)
    groups = torch.arange(p).repeat_interleave(k)
    rewards[groups == p - 1] = 0.5  # a group with equal rewards
    predict = SimpleNamespace(conditioning=SimpleNamespace(prompt_embeds=torch.zeros(p * k, 3, 5), pooled_prompt_embeds=torch.zeros(p * k, 4)))
    return samples, rewards, groups, p, k, predict


@pytest.fixture
def stub(monkeypatch):
    provider = StubFeatures()
    monkeypatch.setitem(fd._STATE, "features", provider)
    monkeypatch.setitem(fd._STATE, "owner", None)
    monkeypatch.setitem(fd._STATE, "bandwidth", {})
    return provider


def test_directions_have_unit_rms_per_group_and_skip_groups_with_equal_rewards(stub, tmp_path, monkeypatch):
    samples, rewards, groups, p, k, predict = problem()
    settings = flowrdm.parse({"flowrdm": BLOCK})
    out = flowrdm.prepare(settings, samples, rewards, groups, p, None, predict, CPU, state_dir=tmp_path, rank=3)
    for group in range(p - 1):
        assert abs(float(out.directions[groups == group].square().mean()) - 1.0) < 1e-5
    assert float(out.directions[groups == p - 1].abs().max()) == 0.0 and not bool(out.anchors.any())
    metrics = out.metrics.finalize()
    assert metrics["flowrdm/groups_active/count"] == p - 1 and metrics["flowrdm/samples_directed/count"] == (p - 1) * k
    stored = json.loads((tmp_path / "bandwidth-rank00003.json").read_text())
    assert set(stored) == set(settings.keys) and all(value > 0 for value in stored.values())
    again = flowrdm.prepare(settings, samples + 5.0, rewards, groups, p, None, predict, CPU, state_dir=tmp_path, rank=3)
    assert fd._STATE["bandwidth"][str(tmp_path / "bandwidth-rank00003.json")] == stored  # fixed at the first rollout
    monkeypatch.setitem(fd._STATE, "bandwidth", {})  # a new process of the same run reads the stored bandwidths
    resumed = flowrdm.prepare(settings, samples + 5.0, rewards, groups, p, None, predict, CPU, state_dir=tmp_path, rank=3)
    torch.testing.assert_close(resumed.directions, again.directions, rtol=0, atol=0)


def test_normalize_entries_scales_every_transformer_entry_on_its_own(stub):
    samples, rewards, groups, p, k, predict = problem()
    block = {"representation": [TEXT, IMAGE], "kernel": "gaussian", "bandwidth_multiplier": 0.5}
    joint, each = flowrdm.parse({"flowrdm": block}), flowrdm.parse({"flowrdm": {**block, "normalize_entries": True}})
    base = {mode: flowrdm.prepare(settings, samples, rewards, groups, p, None, predict, CPU).directions
            for mode, settings in (("joint", joint), ("each", each))}
    stub.gain = {"text1@50n": 40.0}  # one entry's pull-back forty times longer
    scaled = {mode: flowrdm.prepare(settings, samples, rewards, groups, p, None, predict, CPU).directions
              for mode, settings in (("joint", joint), ("each", each))}
    torch.testing.assert_close(scaled["each"], base["each"], rtol=1e-5, atol=1e-6)  # each entry at unit length: no change
    assert float((scaled["joint"] - base["joint"]).abs().max()) > 0.1                 # summed cotangents: that entry dominates
    for group in range(p - 1):
        assert abs(float(base["each"][groups == group].square().mean()) - 1.0) < 1e-5


def test_latent_entry_with_the_linear_kernel_is_diffusionart_group_direction(stub):
    samples, rewards, groups, p, k, predict = problem()
    settings = flowrdm.parse({"flowrdm": {"representation": [{"stream": "latent"}], "kernel": "linear"}})
    out = flowrdm.prepare(settings, samples, rewards, groups, p, None, predict, CPU)
    stats = art_scalar_covariance(samples, rewards, groups, p, reduction="unbiased", direction_mode="historical",
                                  scale_mode="unit_normalized_covariance", guidance_gain=1, zero_signal_mode="exact")
    art = stats["group_directions"][groups].float()
    for group in range(p - 1):
        rows = groups == group
        cosine = torch.nn.functional.cosine_similarity(out.directions[rows].flatten(1), art[rows].flatten(1), dim=1)
        assert float(cosine.min()) > 1 - 1e-5  # Proposition 1: the same direction for every sample of the group


def test_only_the_trained_samples_get_a_direction(stub):
    samples, rewards, groups, p, k, predict = problem()
    settings = flowrdm.parse({"flowrdm": BLOCK})
    trained = flowrdm.train_sample_mask(3, p, k, round_index=2, rank=1)
    assert trained.reshape(p, k).sum(1).tolist() == [3] * p
    assert torch.equal(trained, flowrdm.train_sample_mask(3, p, k, round_index=2, rank=1))
    assert not torch.equal(trained, flowrdm.train_sample_mask(3, p, k, round_index=3, rank=1))
    out = flowrdm.prepare(settings, samples, rewards, groups, p, None, predict, CPU, trained=trained)
    directed = out.directions.flatten(1).abs().sum(1) > 0
    assert torch.equal(directed, trained & (groups != p - 1))
    for group in range(p - 1):
        rows = (groups == group) & trained
        assert abs(float(out.directions[rows].square().mean()) - 1.0) < 1e-5


# --------------------------------------------------------------------------------------------------------------- adjoint
@pytest.mark.parametrize("stochastic", [False, True])
def test_adjoint_directions_are_the_gradient_through_the_sampler(stochastic):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(7, 16), torch.nn.Tanh(), torch.nn.Linear(16, 6)).double()

    def predict(x, sigma, rows):
        return net(torch.cat([x.flatten(1).double(), sigma.reshape(-1, 1).double()], 1)).reshape(x.shape)

    n, steps, level = 4, 3, 0.7
    sigmas = torch.tensor([1.0, 0.7, 0.35, 0.0], dtype=torch.float64)
    noise = [torch.randn(n, 6, 1, 1, dtype=torch.float64) for _ in range(steps)]
    x0 = torch.randn(n, 6, 1, 1, dtype=torch.float64, requires_grad=True)

    def chain(x):
        states, velocities = [], []
        for i in range(steps):
            t, dt = float(sigmas[i]), float(sigmas[i + 1] - sigmas[i])
            v = predict(x, sigmas[i].expand(n), None)
            states.append(x)
            velocities.append(v)
            if stochastic:
                guard = t if t < 1 else float(sigmas[1])
                d2 = level**2 * t / (1 - guard)
                x = x * (1 + d2 * dt / (2 * t)) + v * (1 + d2 * (1 - t) / (2 * t)) * dt + math.sqrt(d2 * -dt) * noise[i]
            else:
                x = x + dt * v
        return x, states, velocities

    end, states, velocities = chain(x0)
    g = torch.randn(n, 6, 1, 1, dtype=torch.float64)
    grads = torch.autograd.grad((end * g).sum(), states[1:])  # d <g, x_end> / d x_n for n = 1, 2
    cache = SimpleNamespace(sigmas=sigmas.float(), states=torch.stack([s.detach() for s in states], 1).float(),
                            old_velocities=torch.stack([v.detach() for v in velocities], 1).float(), endpoints=end.detach().float(),
                            selected=tuple(range(steps)), step_indices=None, stochastic=tuple(range(steps)) if stochastic else (),
                            transition_kind="sde", noise_level=level)
    stats = {}
    out = adjoint_directions(predict, cache, g.float(), CPU, chunk=2, precision="fp32", stats=stats)
    assert out.shape == (n, steps, 6, 1, 1) and stats["replay_error"] < 1e-5
    rms = g.flatten(1).square().mean(1).sqrt()
    torch.testing.assert_close(out[:, steps - 1], g.float(), rtol=1e-5, atol=1e-6)
    for index, grad in enumerate(grads):  # the direction of step n is the adjoint state at x_{n+1}, rescaled to RMS(g)
        expected = grad * (rms / grad.flatten(1).square().mean(1).sqrt()).reshape(-1, 1, 1, 1)
        torch.testing.assert_close(out[:, index].double(), expected, rtol=1e-3, atol=1e-4)


# ------------------------------------------------------------------------------------------------------- group selection
class FakeStream:
    def __init__(self, count=40):
        self.dataset = SimpleNamespace(rows=[SimpleNamespace(text=str(i)) for i in range(count)])
        self.cursor = 0

    def take(self, n):
        rows = [self.dataset.rows[(self.cursor + i) % len(self.dataset.rows)] for i in range(n)]
        self.cursor += n
        return tuple(rows)

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]


def test_carry_stream_reuses_the_slots_of_equal_reward_groups():
    stream = flowrdm.GroupSelectionStream(FakeStream(), world_size=4, samples_per_prompt=3)
    first = stream.take(8)
    assert [row.text for row in first] == [str(i) for i in range(8)] and not any(stream.carried)
    rewards = torch.zeros(8, 3)
    rewards[1] = torch.tensor([1.0, 0.0, 0.0])
    rewards[5] = torch.tensor([1.0, 1.0, 0.0])
    metrics = stream.observe(rewards.reshape(-1), round_index=1)
    assert metrics["selection/next"] == 2 and sorted(stream.pending) == [1, 5]
    state = stream.state_dict()
    second = stream.take(8)
    carried = [row.text for row, flag in zip(second, stream.carried) if flag]
    assert sorted(carried) == ["1", "5"] and sum(stream.carried) == 2
    # carried prompt j sits on rank (j + rollouts taken) % world, group j // world: ranks 1 and 2 after one rollout
    assert [slot // 2 for slot, flag in enumerate(stream.carried) if flag] == [1, 2]
    fresh = [row.text for row, flag in zip(second, stream.carried) if not flag]
    assert set(fresh) <= {str(i) for i in range(8, 16)}
    restored = flowrdm.GroupSelectionStream(FakeStream(), world_size=4, samples_per_prompt=3)
    restored.load_state_dict(state)
    assert [row.text for row in restored.take(8)] == [row.text for row in second]
    all_active = torch.rand(24, generator=torch.Generator().manual_seed(0))
    assert stream.observe(all_active, round_index=2)["selection/next"] == 0  # every group has unequal rewards: nothing carried


# ---------------------------------------------------------------------------------------------------------- mean-token KL
def test_mean_token_term_matches_the_dense_formula():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(200, 2, 4, 4, generator=g) * torch.tensor([1.0, 0.2]).reshape(1, 2, 1, 1)
    statistics = mean_token_statistics(mean_tokens(base))
    assert statistics["samples"] == 200 and statistics["chance"] > 0
    term = MeanTokenKL.from_statistics(statistics)
    state, velocity = torch.randn(3, 2, 4, 4, generator=g), torch.randn(3, 2, 4, 4, generator=g)
    sigma = torch.tensor([0.9, 0.5, 0.2])
    mu = mean_tokens(state - sigma.reshape(-1, 1, 1, 1) * velocity)
    delta = mu - torch.tensor(statistics["mean"], dtype=torch.float64)
    inverse = torch.linalg.inv(torch.tensor(statistics["covariance"], dtype=torch.float64))
    expected = statistics["chance"] / (8 * sigma.double().square()) * torch.einsum("ni,ij,nj->n", delta, inverse, delta)
    torch.testing.assert_close(term(state, sigma, velocity).double(), expected, rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError):
        mean_token_statistics(mean_tokens(base[:8]))  # not more samples than numbers in a token


# ----------------------------------------------------------------------------------------------------------- tiny runs
def lora_parts(c):
    from test_sd3_runner import tiny_parts

    from visual_rl.models.finetune import FineTuneConfig, prepare_policy

    parts = tiny_parts(replace(c, model=replace(c.model, options={**c.model.options, "finetune": {"mode": "full"}})))
    parts.adapter.transformer = prepare_policy(parts.adapter.transformer, FineTuneConfig(**c.model.options["finetune"]))
    return parts


def run_config(tmp_path, block, **sampling):
    from test_sd3_runner import config_file

    path = config_file(tmp_path)
    content = yaml.safe_load(path.read_text())
    content["model"]["options"]["finetune"] = {"mode": "lora", "rank": 2, "alpha": 4, "target_modules": ["to_q", "to_k", "to_v"]}
    content["algorithm"]["options"]["flowrdm"] = block
    content["sampling"].update(samples_per_prompt=4, microbatch=4, **sampling)
    content["evaluation"]["every_updates"] = 0
    path.write_text(yaml.safe_dump(content))
    return path


RUN_BLOCK = {"representation": [{"stream": "image", "block": 0, "noise_level": 0.5, "grid": 2}, {"stream": "latent"}],
             "kernel": "gaussian", "bandwidth_multiplier": 0.5, "sampler_noise": 0.7, "train_steps": [0], "train_samples_per_group": 2}


def test_single_device_run_trains_whole_groups_per_window(tmp_path, monkeypatch):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from visual_rl.backends import sd3
    from visual_rl.config import ConfigError, load_config

    monkeypatch.setitem(fd._STATE, "features", None)
    monkeypatch.setitem(fd._STATE, "owner", None)
    monkeypatch.setitem(fd._STATE, "bandwidth", {})
    monkeypatch.setattr(sd3, "load_components", lora_parts)
    windows = []
    update = flowrdm.art_update

    def capture(*args, **kwargs):
        objective, built = update(*args, **kwargs)
        windows.append(built)
        return objective, built

    monkeypatch.setattr(flowrdm, "art_update", capture)
    config = load_config(run_config(tmp_path, RUN_BLOCK))
    sd3.run(config)
    root = tmp_path / "run"
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert [row["train/optimizer_step"] for row in rows] == [1, 2, 3, 4]
    assert all(row["flowrdm/window_items"] == 2 and row["flowrdm/samples_directed/count"] == 4 for row in rows)
    assert (root / "flowrdm" / "bandwidth-rank00000.json").exists()
    for first, second in windows:  # 2 prompts x 4 samples: one whole group (its 2 trained samples, sampler step 0) per window
        groups = [{row // 4 for row, _ in window} for window in (first, second)]
        assert all(len(g) == 1 for g in groups) and groups[0] != groups[1]
        assert {slot for window in (first, second) for _, slot in window} == {0}
    with pytest.raises(ConfigError):  # one prompt on a single device: its group cannot fill two windows
        sd3.run(load_config(run_config(tmp_path, RUN_BLOCK, prompts_per_rollout=1), {"runtime": {"output_dir": str(tmp_path / "one")}}))
    with pytest.raises(ConfigError):  # the forward process trains every noise level: no subset of sampler steps
        sd3.validate_config(load_config(run_config(tmp_path, {**RUN_BLOCK, "gradient_path": "forward_process"})))


def ddp_worker(rank, path, root):
    import os

    from visual_rl.backends import image_ddp, sd3
    from visual_rl.train import main

    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2", VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS="60")
    sd3.load_components = lora_parts
    session, counter = image_ddp.distributed_session, [0]

    def file_session(*args, **kwargs):
        counter[0] += 1
        return session(*args, **kwargs, init_method=f"file://{root}/rendezvous-{counter[0]}")

    image_ddp.distributed_session = file_session
    assert main(["--config", path]) == 0
    chunked = str(root) + "/chunked"  # the same run in two jobs: 2 updates, then resume to 4
    assert main(["--config", path, "--output-dir", chunked, "--max-updates", "2"]) == 0
    assert main(["--config", path, "--output-dir", chunked, "--resume", "latest", "--max-updates", "4"]) == 0


def final_weights(root):
    latest = json.loads((root / "checkpoints/latest.json").read_text())
    return torch.load((root / "checkpoints" / latest["manifest"]).parent / "shared.pt", weights_only=True)["model"]


def test_two_rank_run_with_one_group_per_rank_and_group_selection(tmp_path):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    block = {**RUN_BLOCK, "group_selection": True}
    path = run_config(tmp_path, block)  # 2 prompts over 2 ranks: each rank trains in one of the two windows
    content = yaml.safe_load(path.read_text())
    content["runtime"]["distributed"] = "ddp"
    path.write_text(yaml.safe_dump(content))
    ctx = mp.spawn(ddp_worker, args=(str(path), str(tmp_path)), nprocs=2, join=False)
    deadline = time.monotonic() + 480
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("two-rank FlowRDM run exceeded 480 s")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    root = tmp_path / "run"
    assert json.loads((root / "status.json").read_text())["optimizer_steps"] == 4
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert [row["train/optimizer_step"] for row in rows] == [1, 2, 3, 4]
    assert all(row["flowrdm/groups_active/count"] == 2 and "selection/next" in row for row in rows)
    assert sorted(p.name for p in (root / "flowrdm").glob("bandwidth-rank*.json")) == ["bandwidth-rank00000.json", "bandwidth-rank00001.json"]
    straight, resumed = final_weights(root), final_weights(tmp_path / "chunked")
    for name, tensor in straight.items():  # a resumed run keeps its bandwidths, its prompt stream and its random streams
        torch.testing.assert_close(resumed[name], tensor, rtol=0, atol=0)
