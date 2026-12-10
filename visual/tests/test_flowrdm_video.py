"""Tests of the video part of FlowRDM (CPU, about a minute).

Representation: the poolings and their transposes, the block prefix, the filters. Method: the single-precision witness
and bandwidth of the video-stream entries against the ``flowrdm`` package. Group formation: the trained samples, the
update windows, their sharing; a group split over a pair of ranks against the group on one rank. The regularizers and
the physics reward. One toy run through the trainer on a single process, and one under FSDP with split groups.
"""

import hashlib
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
import yaml
from torch import nn

import flowrdm
from visual_rl.algorithms import art_scalar_covariance
from visual_rl.flowrdm.video import directions, flow_matching, penalty, representation, settings, windows
from visual_rl.flowrdm.video.settings import Entry

CPU = torch.device("cpu")
LATENT3 = [{"stream": "latent"}, {"stream": "latent", "grid": 6, "segments": 4}, {"stream": "latent", "grid": 6, "segments": 1}]
VIDEO2 = [{"stream": "video", "block": 2, "noise_level": 0.5}, {"stream": "video", "block": 2, "noise_level": 0.9, "grid": 3, "segments": 4}]
GAUSS = {"kernel": "gaussian", "bandwidth_multiplier": 0.5, "witness_regularization": 3.0}


# ------------------------------------------------------------------------------------------------------------ stubs
class Block(nn.Module):
    def __init__(self, width, seed):
        super().__init__()
        self.lin = nn.Linear(width, width)
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=generator) * 0.3)

    def forward(self, h, temb):
        return h + 0.5 * torch.tanh(self.lin(h) + temb)


class Transformer(nn.Module):
    """Three nonlinear blocks on per-position tokens; the call signature of the Hunyuan transformer."""

    def __init__(self, channels=16, width=8, seed=0):
        super().__init__()
        self.config = SimpleNamespace(in_channels=channels, out_channels=channels)
        self.inp, self.time, self.out = nn.Linear(channels, width), nn.Linear(2, width), nn.Linear(width, channels)
        self.blocks = nn.ModuleList(Block(width, seed + 1 + i) for i in range(3))
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for module in (self.inp, self.time, self.out):
                for p in module.parameters():
                    p.copy_(torch.randn(p.shape, generator=generator) * 0.3)

    def forward(self, hidden_states, encoder_hidden_states=None, timestep=None, guidance=None, encoder_attention_mask=None,
                return_dict=False, **kwargs):
        x = hidden_states.permute(0, 2, 3, 4, 1)
        cond = (torch.zeros(len(x), dtype=x.dtype) if encoder_hidden_states is None
                else encoder_hidden_states.to(x.dtype).flatten(1).mean(1))
        temb = self.time(torch.cat([(timestep.to(x.dtype) / 1000)[:, None], cond[:, None]], 1))[:, None, None, None, :]
        h = self.inp(x)
        for block in self.blocks:
            h = block(h, temb)
        return (self.out(h).permute(0, 4, 1, 2, 3).contiguous(),)


def closure(model, conditions):
    def predict(state, sigma, rows):
        return model(state, conditions[rows.cpu()].to(state.dtype), sigma.reshape(-1).to(state.dtype) * 1000)[0]

    predict.full_precision = predict
    return predict


def config(k, flow, **options):
    return SimpleNamespace(
        algorithm=SimpleNamespace(options={"covariance": {}, "restore_zero_signal": True, "flowrdm": flow, **options}),
        sampling=SimpleNamespace(samples_per_prompt=k))


def rollout(groups, k, seed=0):
    generator = torch.Generator().manual_seed(seed)
    endpoints = torch.randn(groups * k, 16, 4, 6, 6, generator=generator)
    rewards = torch.randn(groups * k, generator=generator)
    return endpoints, rewards


# --------------------------------------------------------------------------------------------------------- settings
def test_settings_parse_the_block_and_reject_what_they_do_not_know():
    block = {"representation": LATENT3 + VIDEO2, **GAUSS, "train_steps": [0, 1], "train_samples_per_group": 4,
             "video_stream": {"precision": "bf16", "smooth": 4, "match_spectrum": True}, "share_windows": True,
             "cross_prompt": {"weight": 0.5, "grid": 6, "segments": 4}, "velocity_penalty": {"target": 0.12, "weight": 1.0}}
    s = settings.parse({"flowrdm": block})
    assert s.keys == ("latent", "latent_g6s4", "latent_g6s1", "video2@50", "video2@90_g3s4")
    assert len(s.latent_entries) == 3 and len(s.video_entries) == 2 and s.video_stream.smooth == 4
    assert s.cross_prompt.entry == Entry("latent", 1.0, 6, 4) and s.velocity_penalty.factor == 1.5
    assert settings.parse({}) is None
    for bad in ({**block, "unknown": 1}, {**block, "kernel": "rbf"}, {**block, "train_samples_per_group": 3},
                {"representation": LATENT3, "kernel": "linear", "bandwidth_multiplier": 0.5},
                {"representation": [{"stream": "latent", "grid": 6}], "kernel": "linear"},
                {"representation": LATENT3 + LATENT3[:1], "kernel": "linear"},
                {"representation": LATENT3, **GAUSS, "video_stream": {"smooth": 4}}):
        with pytest.raises(ValueError):
            settings.parse({"flowrdm": bad})


# --------------------------------------------------------------------------------------------------- representation
def test_latent_and_token_pull_backs_are_the_transposes_of_the_poolings():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(3, 16, 4, 6, 6, generator=generator, dtype=torch.float64)
    for raw in LATENT3:
        entry = settings._entry(raw)
        f = representation.latent_features(entry, x)
        d = torch.randn(f.shape, generator=generator, dtype=torch.float64)
        back = representation.latent_pull_back(entry, d, x.shape[1:])
        assert torch.allclose((f * d).sum(), (x * back).sum())
    assert representation.latent_features(settings._entry(LATENT3[1]), x).shape == (3, 16 * 4 * 36)
    grid = representation.token_grid((48, 21, 30, 52), [1, 2, 2])
    assert grid == (21, 15, 26) and representation.token_grid((48, 30, 45, 80), 2) == (30, 23, 40)
    hidden = torch.randn(2, 4 * 6 * 6, 8, generator=generator, dtype=torch.float64)
    entry = settings._entry(VIDEO2[1])
    f = representation.token_features(entry, hidden, (4, 6, 6))
    d = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    assert torch.allclose((f * d).sum(), (hidden * representation.token_pull_back(entry, d, (4, 6, 6), 8)).sum())
    assert representation.token_features(settings._entry(VIDEO2[0]), hidden, (4, 6, 6)).shape == (2, 144 * 8)


def test_the_block_prefix_gives_the_hidden_states_of_the_full_forward():
    model = Transformer()
    x, t = torch.randn(2, 16, 4, 6, 6), torch.tensor([500.0, 900.0])
    tap = representation.BlockTap(representation.block_module(model, 2))
    model(x, None, t)
    full = tap.hidden.clone()
    with representation.block_prefix(model, 2):
        assert len(model.blocks) == 2
        model(x, None, t)
    tap.close()
    assert len(model.blocks) == 3 and torch.equal(tap.hidden, full)
    with pytest.raises(ValueError):
        representation.block_module(model, 4)


def test_filters_keep_constants_remove_frame_means_and_match_band_energies():
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(2, 4, 3, 12, 12, generator=generator, dtype=torch.float64)
    assert torch.allclose(representation.smooth(torch.ones_like(x), 4), torch.ones_like(x))
    smoothed = representation.smooth(x, 4)
    assert smoothed.square().sum() < 0.5 * x.square().sum()
    assert torch.allclose(representation.remove_frame_mean(x).mean((3, 4)), torch.zeros(2, 4, 3, dtype=torch.float64), atol=1e-12)
    matched = representation.match_spectrum(x, smoothed)
    share = lambda e: e / e.sum(1, keepdim=True)   # noqa: E731
    assert torch.allclose(matched.square().flatten(1).sum(1), x.square().flatten(1).sum(1))
    target, got = share(representation.band_spectrum(smoothed)[2]), share(representation.band_spectrum(matched)[2])
    unclipped = (share(representation.band_spectrum(x)[2]) * representation.BAND_MAX_GAIN ** 2 > target) & (target > 1e-3)
    assert torch.allclose(got[unclipped] / got[unclipped].sum(), target[unclipped] / target[unclipped].sum(), rtol=0.05)
    zero = torch.zeros_like(x)
    assert torch.equal(representation.match_spectrum(zero, x), zero)


# ------------------------------------------------------------------------- the method against the flowrdm package
@pytest.mark.parametrize("regularization", [0.0, 3.0])
def test_the_single_precision_witness_and_bandwidth_equal_the_package(regularization):
    generator = torch.Generator().manual_seed(3)
    features = torch.randn(16, 40, generator=generator)
    rewards = torch.randn(16, generator=generator)
    groups = torch.arange(2).repeat_interleave(8)
    alpha, _ = flowrdm.centered_weights(rewards, groups, 2)
    h = flowrdm.median_bandwidth(features, groups, 2, multiplier=0.5)
    assert directions.video_median_bandwidth(features, groups, 2, multiplier=0.5) == pytest.approx(h, rel=1e-6)
    d, mmd2 = directions.video_witness(features, alpha, groups, 2, bandwidth=h, regularization=regularization)
    reference, reference_mmd2 = flowrdm.witness_gradient(features, alpha, groups, 2, kernel="gaussian", bandwidth=h,
                                                         regularization=regularization)
    assert torch.allclose(d.double(), reference, rtol=1e-4, atol=1e-6) and torch.allclose(mmd2, reference_mmd2, rtol=1e-5)


def test_the_linear_kernel_on_the_latent_gives_the_group_direction_of_diffusionart():
    endpoints, rewards = rollout(2, 8)
    c = config(8, {"representation": [{"stream": "latent"}], "kernel": "linear"})
    cache = SimpleNamespace(endpoints=endpoints)
    prepared = directions.prepare(c, settings.parse(c.algorithm.options), cache, rewards, None, CPU, round_index=1)
    groups = torch.arange(2).repeat_interleave(8)
    stats = art_scalar_covariance(endpoints, rewards, groups, 2, zero_signal_mode="exact")
    art = stats["group_directions"][groups].double()
    art = art / art.flatten(1).square().mean(1).sqrt().reshape(-1, 1, 1, 1, 1)
    assert torch.allclose(prepared.directions, art, atol=1e-6)
    assert prepared.directions.flatten(1).square().mean(1).sqrt() == pytest.approx(torch.ones(16))
    assert not prepared.anchors.any() and prepared.has_guidance


# ---------------------------------------------------------------------------------------------- group formation
def test_trained_samples_are_drawn_per_half_group_and_per_group_identity():
    mask = directions.train_sample_mask(4, 3, 8, round_index=5, group_id=2)
    assert mask.reshape(3, 2, 4).sum(2).eq(2).all()
    assert torch.equal(mask, directions.train_sample_mask(4, 3, 8, round_index=5, group_id=2))
    assert not torch.equal(mask, directions.train_sample_mask(4, 3, 8, round_index=6, group_id=2))
    with pytest.raises(ValueError):
        directions.train_sample_mask(3, 1, 8, round_index=0, group_id=0)


def test_update_windows_hold_whole_groups_and_both_ranks_of_a_pair():
    world = 16
    per_rank = [windows.window_groups(1, world=world, rank=r, round_index=3, updates=4, split=True) for r in range(world)]
    for r in range(0, world, 2):
        assert per_rank[r] == per_rank[r + 1] and sum(len(w) for w in per_rank[r]) == 1
    assert [sum(len(per_rank[r][w]) for r in range(world)) for w in range(4)] == [4, 4, 4, 4]
    whole = windows.window_groups(4, world=2, rank=1, round_index=3, updates=2)
    assert sorted(whole[0] + whole[1]) == [0, 1, 2, 3] and len(whole[0]) == 2
    selected = torch.tensor([[0, 3, 5], [1, 2, 4], [0, 1, 2], [3, 4, 5]])
    trained = torch.tensor([True, False, True, True])
    items = windows.window_items(selected, trained, train_steps=(0, 1, 2), p=2, k=2, world=1, rank=0, round_index=1, updates=2)
    assert sorted(item for window in items for item in window) == [(0, 0), (2, 0), (2, 1), (2, 2)]
    padded, metrics = windows.pad_windows([[(0, 0)], [(2, 0), (2, 1)]], CPU)
    assert [len(w) for w, _ in padded] == [1, 2] and metrics[1]["flowrdm/window_padding"] == 0.0


def test_the_share_plan_evens_out_the_items_of_an_update():
    for counts in ([26, 26, 0, 0], [26, 27, 0, 0, 0, 0, 0, 0], [5, 0, 9, 1, 0, 0], [3, 3, 3], [0, 0, 7]):
        after = list(counts)
        for source, destination, n in windows.share_plan(counts):
            assert n > 0 and counts[source] > counts[destination]
            after[source] -= n
            after[destination] += n
        base = sum(counts) // len(counts)
        assert sum(after) == sum(counts) and min(after) >= base and max(after) <= base + 1
    assert windows.share_plan([4, 4, 4, 4]) == []


def _split_directions(flow, endpoints, rewards, model, conditions, k):
    """Two groups on four ranks, each rank with half a group: the phases with the exchanges done by hand."""
    c = config(k, flow)
    s = settings.parse(c.algorithm.options)
    n = k // 2
    table = rewards.reshape(4, n)
    ranks = []
    for rank in range(4):
        rows = slice(rank * n, (rank + 1) * n)
        cache = SimpleNamespace(endpoints=endpoints[rows])
        predict = closure(model, conditions[rows])
        ranks.append(directions.GroupDirections(c, s, cache, rewards[rows], SimpleNamespace(transformer=model), CPU,
                                                round_index=2, rank=rank, world=4, split=True, global_rewards=table,
                                                predict=predict, model=model))

    def exchange(payloads):
        return [payloads[rank ^ 1] for rank in range(4)]

    for g in ranks:
        g.video_features()
    partner = exchange([g.features() for g in ranks])
    for g, p in zip(ranks, partner):
        g.receive_features(p)
    if s.cross_prompt is not None:
        cross = torch.cat([g.cross_features() for g in ranks])
        for g in ranks:
            g.receive_cross(cross, torch.arange(4).repeat_interleave(n) // 2)
    if s.kernel == "gaussian":
        own = [g.bandwidth_estimates() for g in ranks]
        for g, estimate in zip(ranks, own):
            g.set_bandwidths(estimate, {key: [o[key] for o in own] for key in estimate})
    payloads = [g.witness() for g in ranks]
    if s.video_entries:
        for g in ranks:
            g.video_pull_backs()
        payloads = [g.entry_sums() for g in ranks]
    partner = exchange(payloads)
    partner = exchange([g.families(p) for g, p in zip(ranks, partner)])
    if s.video_entries:
        partner = exchange([g.combine(p) for g, p in zip(ranks, partner)])
    return [g.finish(p) for g, p in zip(ranks, partner)]


def _whole_directions(flow, endpoints, rewards, model, conditions, k):
    """The same two groups on two ranks, each rank with one whole group."""
    c = config(k, flow)
    s = settings.parse(c.algorithm.options)
    ranks = []
    for rank in range(2):
        rows = slice(rank * k, (rank + 1) * k)
        cache = SimpleNamespace(endpoints=endpoints[rows])
        ranks.append(directions.GroupDirections(c, s, cache, rewards[rows], SimpleNamespace(transformer=model), CPU,
                                                round_index=2, rank=rank, world=2, predict=closure(model, conditions[rows]),
                                                model=model))
    for g in ranks:
        g.video_features()
        g.features()
        g.receive_features()
    if s.cross_prompt is not None:
        cross = torch.cat([g.cross_features() for g in ranks])
        for g in ranks:
            g.receive_cross(cross, torch.arange(2).repeat_interleave(k))
    if s.kernel == "gaussian":
        own = [g.bandwidth_estimates() for g in ranks]
        for g, estimate in zip(ranks, own):
            g.set_bandwidths(estimate, {key: [o[key] for o in own] for key in estimate})
    out = []
    for g in ranks:
        g.witness()
        g.video_pull_backs()
        g.entry_sums()
        g.families()
        if s.video_entries:
            g.combine()
        out.append(g.finish())
    return out


@pytest.mark.parametrize("name", ["latent", "both families", "cross-prompt"])
def test_a_group_split_over_a_pair_of_ranks_gets_the_directions_of_the_group_on_one_rank(name, tmp_path):
    flow = {"latent": {"representation": LATENT3, **GAUSS, "train_samples_per_group": 4},
            "both families": {"representation": LATENT3 + VIDEO2, **GAUSS, "train_samples_per_group": 4,
                              "video_stream": {"precision": "tf32", "smooth": 2, "match_spectrum": True, "remove_frame_mean": True}},
            "cross-prompt": {"representation": LATENT3, **GAUSS, "train_samples_per_group": 4,
                             "cross_prompt": {"weight": 0.5, "grid": 6, "segments": 4}}}[name]
    k = 8
    endpoints, rewards = rollout(2, k, seed=4)
    model = Transformer().eval()
    conditions = torch.arange(2).repeat_interleave(k).float()[:, None, None].expand(-1, 2, 3)
    directions.reset_state()
    directions._STATE["cross_prompt"]["None"] = 1e3   # the prompts count as closer than at the first rollout: the term is on
    split = _split_directions(flow, endpoints, rewards, model, conditions, k)
    whole = _whole_directions(flow, endpoints, rewards, model, conditions, k)
    directions.reset_state()
    a = torch.cat([p.directions for p in split])
    b = torch.cat([p.directions for p in whole])
    assert torch.allclose(a, b, rtol=1e-9, atol=1e-12)
    trained = torch.cat([p.trained for p in whole])
    assert trained.sum() == 8 and bool((b[trained].flatten(1).abs().amax(1) > 0).all()) and not b[~trained].any()
    assert torch.equal(torch.cat([p.anchors for p in split]), torch.cat([p.anchors for p in whole]))
    for group in range(2):
        rows = trained & (torch.arange(2 * k) // k == group)
        assert float(b[rows].flatten(1).square().mean()) == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------- regularizers
def test_the_velocity_penalty_measures_the_deviation_and_adapts_its_weight(tmp_path):
    s = settings.VelocityPenalty(weight=1.0, target=0.12, weight_min=0.05, weight_max=64.0, factor=1.5)
    generator = torch.Generator().manual_seed(5)
    old = torch.randn(4, 3, 2, 2, 2, 2, generator=generator)
    cache = SimpleNamespace(old_velocities=old)
    unit = penalty.deviation_units(cache)
    assert unit.shape == (3,) and torch.allclose(unit, (old - old.mean(0, keepdim=True)).flatten(2).square().mean((0, 2)).sqrt())
    term = penalty.VelocityPenalty(s, state_dir=tmp_path)
    for shift, expected in ((0.0, 1.0 / 1.5), (1.0, 1.0), (1.0, 1.5)):
        term.begin_round(cache, lambda state, sigma, rows, shift=shift: old[rows, 0] + shift * unit[0])
        rows, slots = torch.arange(4), torch.zeros(4, dtype=torch.long)
        sigma = torch.full((4,), 0.5)
        velocity = old[:, 0] + 0.1
        value = term.penalty(velocity, old[:, 0], None, sigma, rows, slots, None)
        assert torch.allclose(value, term.weight * 0.5 * (velocity - old[:, 0] - shift * unit[0]).square().flatten(1).mean(1))
        metrics = term.end_round(CPU)
        assert metrics["flowrdm/penalty_deviation"] == pytest.approx(abs(shift), abs=1e-5)
        assert term.weight == pytest.approx(expected) or shift == 1.0
    assert penalty.VelocityPenalty(s, state_dir=tmp_path).weight == term.weight   # a resumed run continues with the weight


def test_the_flow_matching_term_is_the_weighted_loss_on_stored_samples_at_the_items_noise_level():
    class Term(flow_matching.FlowMatchingTerm):
        count, shape = 5, (2, 3)

        def latents(self, idx):
            return torch.arange(5.0)[idx].reshape(-1, 1, 1).expand(-1, 2, 3)

        def velocity(self, x, sigma, idx):
            return torch.zeros_like(x)

    term = Term(flow_matching.parse({"flow_matching": {"path": "samples", "weight": 0.01, "every": 2}}), CPU, seed=7)
    term.begin_round(3)
    rows, slots, sigma = torch.tensor([0, 1, 2]), torch.tensor([1, 1, 2]), torch.tensor([0.9, 0.5, 0.2])
    value = term.penalty(rows, slots, sigma)
    idx, eps = term.sample(rows[:2], slots[:2], (2, 3))
    expected = 0.01 * (eps - term.latents(idx)).square().flatten(1).mean(1) * (3 / 2)
    assert torch.allclose(value[:2], expected) and float(value[2]) == 0.0
    assert torch.equal(term.penalty(rows, slots, sigma), value)   # an item sees the same sample and noise again
    assert term.pop_metrics()["train/flow_matching_items/count"] == 4.0
    with pytest.raises(ValueError):
        flow_matching.parse({"flow_matching": {"path": "samples"}})


def test_the_physics_reward_scores_a_continuation_and_the_agreement_with_reference_samples(tmp_path):
    cv2 = pytest.importorskip("cv2")   # noqa: F841
    import numpy as np

    from visual_rl.rewards import physics

    def clip(offset):
        frames = torch.zeros(12, 3, 90, 160, dtype=torch.uint8)
        for t in range(12):
            frames[t, :, 30:50, 10 + offset + 8 * t:30 + offset + 8 * t] = 220
        return frames

    moving, other, still = clip(0), clip(40), torch.zeros(12, 3, 90, 160, dtype=torch.uint8)
    masks = {name: physics.motion_masks(video) for name, video in (("moving", moving), ("other", other), ("still", still))}
    assert masks["moving"].shape == (12, 540, 960) and masks["moving"].any() and not masks["still"].any()
    assert physics.agreement_score(masks["moving"], [masks["moving"]]) == pytest.approx(1.0)
    assert physics.agreement_score(masks["still"], [masks["still"]]) == pytest.approx(1.0)
    assert physics.agreement_score(masks["moving"], [masks["other"], masks["still"]]) < 0.5
    var = {"st": 0.7, "spatial": 0.7, "weighted": 0.5, "mse": 0.001}
    frames = physics.small_frames(moving)
    assert physics.continuation_score(masks["moving"], frames, masks["moving"], frames, var) == pytest.approx(1.0)
    assert physics.continuation_score(masks["other"], physics.small_frames(other), masks["moving"], frames, var) < 0.6
    for kind, directory in (("continuation", tmp_path / "truth"), ("agreement", tmp_path / "samples")):
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps({"threshold": 10, "target": list(physics.TARGET)}))
        stack = masks["moving"][None] if kind == "continuation" else np.stack([masks["moving"], masks["other"]])
        extra = {"frames": frames, "var": np.array([var[key] for key in physics.VAR_KEYS])} if kind == "continuation" else {}
        np.savez(directory / "clip-a.npz", packed=np.packbits(stack, axis=-1), shape=np.array(stack.shape), **extra)
    manifest = tmp_path / "prompts.jsonl"
    manifest.write_text(json.dumps({"sample_id": "clip-a", "prompt": "a block slides"}) + "\n")
    truth = physics.PhysicsReward(weights={"continuation": 1.0}, reference=tmp_path / "truth", manifest=manifest, workers=2)
    scores = truth.score_frames([moving, other], ["a block slides"] * 2)
    assert float(scores.weighted[0]) == pytest.approx(1.0) and float(scores.weighted[1]) < 0.6
    agreement = physics.PhysicsReward(weights={"agreement": 1.0}, reference=tmp_path / "samples", manifest=manifest, workers=2)
    assert 0.4 < float(agreement.score_frames([moving], ["a block slides"]).weighted[0]) < 0.8
    with pytest.raises(ValueError):
        physics.PhysicsReward(weights={"continuation": 1.0, "agreement": 1.0}, reference=tmp_path / "truth", manifest=manifest)


# ------------------------------------------------------------------------------------------------- toy runs
def _toy_config(root, *, prompts, k, distributed, flow, updates=2):
    from safetensors.torch import save_file

    from visual_rl.evaluation.manifest import file_sha256
    from visual_rl.models.hunyuan_assets import NATIVE_REVISION

    root.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(max(2, prompts)):
        text = f"scene {i}"
        tensor = root / f"embedding-{i}.safetensors"
        save_file({"prompt_embeds": torch.ones(5, 4) * (i + 1), "attention_mask": torch.ones(4)}, str(tensor),
                  metadata={"prompt_sha256": hashlib.sha256(text.encode()).hexdigest(), "native_revision": NATIVE_REVISION})
        records.append({"sample_id": str(i), "prompt": text,
                        "metadata": {"hunyuan_conditioning": {"path": tensor.name, "sha256": file_sha256(tensor)}}})
    manifest = root / "prompts.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    options = {"covariance": {}, "loss": {"direction_normalization": "rms"}, "restore_zero_signal": True,
               "flowrdm": {**flow, "train_steps": [0, 1, 2, 3]}}
    if updates != 2:
        options["updates_per_rollout"] = updates
    document = {
        "name": "toy-flowrdm-video", "task": "t2v", "seed": 17, "algorithm": {"name": "diffusionart", "options": options},
        "model": {"name": "hunyuan_public", "checkpoint": "injected", "revision": "test", "options": {
            "native_root": "injected", "finetune": {"mode": "full"}, "gradient_checkpointing": True, "ffmpeg": "ffmpeg",
            "ffprobe": "ffprobe", "allow_tf32": False}},
        "reward": {"name": "video_reward", "checkpoint": "injected", "revision": "test", "normalization": "raw",
                   "weights": {"VQ": .2, "MQ": .1, "TA": .7}, "options": {"backbone": "injected"}},
        "data": {"manifest": str(manifest), "sha256": file_sha256(manifest), "shuffle": True},
        "sampling": {"steps": 6, "prompts_per_rollout": prompts, "samples_per_prompt": k, "microbatch": 2, "height": 48,
                     "width": 48, "frames": 13, "fps": 8, "guidance_scale": 1,
                     "options": {"shift": 5., "train_timestep_count": 3, "train_timestep_pool": [0, 1, 2, 3, 4]}},
        "training": {"max_updates": 2 * updates, "microbatch": 1, "learning_rate": .001, "precision": "bf16"},
        "evaluation": {"every_updates": 0, "fps": 8, "reward_fps": 4, "height": 48, "width": 48},
        "runtime": {"output_dir": str(root / "run"), "device": "cpu", "distributed": distributed, "checkpoint_every": 0}}
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


def _stub_trainer(root=None):
    """The trainer with a tiny transformer and a reward on the final latents in place of the model and the scorer."""
    from visual_rl.backends import hunyuan, hunyuan_fsdp
    from visual_rl.models.hunyuan import HunyuanVideoAdapter
    from visual_rl.rewards.scalar import weighted_score
    from visual_rl.training.sharding import wrap_video_policy

    vae = SimpleNamespace(config=SimpleNamespace(scaling_factor=0.476986, latent_channels=16))

    def adapter(c, device):
        return HunyuanVideoAdapter(Transformer(seed=3), nn.Identity()).to(device).eval()

    def scores(backend, c, parts, endpoints, *args, **kwargs):
        flat = endpoints.detach().float().flatten(1).cpu()
        w = torch.randn(flat.shape[1], generator=torch.Generator().manual_seed(1234)) / flat.shape[1] ** 0.5
        x = torch.tanh(flat @ w)
        return weighted_score({"VQ": x, "MQ": x * .5, "TA": x * .25}, {"VQ": .2, "MQ": .1, "TA": .7}, space="raw")

    del vae
    hunyuan.load_components = lambda c, device: hunyuan.Components(adapter(c, device), None)
    hunyuan.load_adapter = adapter
    hunyuan.score_training_videos = scores
    hunyuan_fsdp.wrap_policy = lambda c, parts, session: wrap_video_policy(
        parts.adapter.trainable_module, device=session.device, block_types=(Block,), activation_checkpointing=True)
    if root is not None:
        original = hunyuan_fsdp.distributed_session
        hunyuan_fsdp.distributed_session = lambda *args, **kwargs: original(*args, **kwargs, init_method=f"file://{root}/rendezvous")


def _rows(root):
    return [json.loads(line) for line in (root / "run" / "metrics.jsonl").read_text().splitlines()]


def test_a_toy_run_on_one_process_trains_with_both_families_and_the_cross_prompt_term(tmp_path, monkeypatch):
    from visual_rl.backends import hunyuan, hunyuan_fsdp
    from visual_rl.train import main

    for module, names in ((hunyuan, ("load_components", "load_adapter", "score_training_videos")), (hunyuan_fsdp, ("wrap_policy",))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    _stub_trainer()
    flow = {"representation": LATENT3 + VIDEO2, **GAUSS, "train_samples_per_group": 2,
            "video_stream": {"precision": "tf32", "smooth": 2}, "cross_prompt": {"weight": 0.5, "grid": 6, "segments": 4}}
    path = _toy_config(tmp_path, prompts=2, k=4, distributed="none", flow=flow)
    directions.reset_state()
    assert main(["--config", str(path)]) == 0
    rows = _rows(tmp_path)
    assert [row["train/optimizer_step"] for row in rows] == [1, 2, 3, 4]
    assert all(row["flowrdm/groups_active/count"] == 2 and row["flowrdm/pull_backs/count"] == 4 for row in rows)
    assert all(row["flowrdm/window_items"] > 0 and row["flowrdm/window_padding"] == 0 for row in rows)
    assert (tmp_path / "run" / "flowrdm" / "cross_prompt.json").exists()


def _fsdp_worker(rank, root, world):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world),
                      VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS="120")
    torch.set_num_threads(1)
    import torch.distributed as dist

    from visual_rl.train import main

    try:
        _stub_trainer(root)
        code = main(["--config", f"{root}/config.yaml"])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    if code != 0:
        raise SystemExit(code)


def test_a_toy_run_under_fsdp_with_split_groups_shares_windows_and_holds_the_penalty(tmp_path):
    flow = {"representation": LATENT3 + VIDEO2, **GAUSS, "train_samples_per_group": 4, "share_windows": True,
            "video_stream": {"precision": "bf16", "smooth": 2, "match_spectrum": True, "remove_frame_mean": True},
            "velocity_penalty": {"target": 0.12, "weight": 1.0}}
    _toy_config(tmp_path, prompts=2, k=8, distributed="fsdp", flow=flow)
    mp.spawn(_fsdp_worker, args=(str(tmp_path), 4), nprocs=4, join=True)
    rows = _rows(tmp_path)
    assert [row["train/optimizer_step"] for row in rows] == [1, 2, 3, 4]
    assert json.loads((tmp_path / "run" / "run.json").read_text())["samples_per_prompt"] == 4
    assert all(row["flowrdm/window_shared"] > 0 and row["system/dp_world_size"] == 4 for row in rows)
    assert rows[-1]["flowrdm/penalty_weight"] == 1.0 and rows[-1]["flowrdm/penalty_weight_next"] == pytest.approx(1.0 / 1.5)
    assert json.loads((tmp_path / "run" / "flowrdm" / "velocity_penalty.json").read_text())["round"] == 2
