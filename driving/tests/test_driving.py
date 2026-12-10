"""The driving-specific parts of the round: each test states one property that the paper uses."""

import json
import math

import pytest
import torch

import flowrdm
import flowrdm_driving as fd
from flowrdm_driving import toy


def straight_route(length=200):
    s = torch.arange(-30, length + 1, dtype=torch.float64)
    return torch.stack([s, torch.zeros_like(s)], 1)


def group(plans=12, seed=0):
    generator = torch.Generator().manual_seed(seed)
    actions = torch.randn(plans, 64, 2, generator=generator, dtype=torch.float64)
    features = torch.randn(plans, 16, generator=generator, dtype=torch.float64)
    rewards = (torch.rand(plans, generator=generator) < 0.4).double()
    rewards[0], rewards[1] = 1.0, 0.0  # both outcomes
    return actions, features, rewards, torch.zeros(plans, dtype=torch.long)


# ---- representation ---------------------------------------------------------------------------------------------------

def test_frenet_coordinates_on_a_straight_route_are_the_shifted_cartesian_ones():
    points = torch.tensor([[0.0, 0.0], [12.5, 1.5], [40.2, -2.0]], dtype=torch.float64)
    s, d = fd.project(points, straight_route(), 30.0, 300.0)
    torch.testing.assert_close(s, points[:, 0] + 30.0)
    torch.testing.assert_close(d, points[:, 1])  # left positive


def test_frenet_coordinates_on_an_arc_are_arc_length_and_radial_offset():
    radius = 80.0
    route = toy.route_polyline(1.0 / radius)  # turns left; the centre of the circle is at (0, radius)
    angle = torch.tensor([0.1, 0.3, 0.5], dtype=torch.float64)
    offset = torch.tensor([1.0, -0.7, 0.2], dtype=torch.float64)  # toward the centre is left
    points = torch.stack([(radius - offset) * angle.sin(), radius - (radius - offset) * angle.cos()], 1)
    s, d = fd.project(points, route, 30.0, 300.0)
    torch.testing.assert_close(s - 30.0, radius * angle, atol=0.01, rtol=0)  # the polyline has one point per metre
    torch.testing.assert_close(d, offset, atol=0.01, rtol=0)


def test_the_arc_window_keeps_a_point_on_the_pass_of_the_route_that_the_vehicle_is_on():
    out = torch.stack([torch.arange(0.0, 101.0, dtype=torch.float64), torch.zeros(101, dtype=torch.float64)], 1)
    back = torch.stack([torch.arange(100.0, -1.0, -1.0, dtype=torch.float64), torch.full((101,), 2.0, dtype=torch.float64)], 1)
    route = torch.cat([out, back])  # drives out along y = 0 and returns along y = 2
    point = torch.tensor([[20.0, 1.2]], dtype=torch.float64)  # nearer to the return pass
    s_out, d_out = fd.project(point, route, 10.0, 50.0)  # the vehicle is on the way out
    assert abs(float(s_out) - 20.0) < 1e-9 and abs(float(d_out) - 1.2) < 1e-9
    s_back, d_back = fd.project(point, route, 190.0, 50.0)  # the vehicle is on the way back
    assert float(s_back) > 150.0 and abs(float(d_back) - 0.8) < 1e-9


def test_frenet_features_are_scaled_arc_lengths_then_lateral_offsets_at_the_eight_horizons():
    generator = torch.Generator().manual_seed(1)
    plans = torch.cumsum(torch.rand(3, 64, 2, generator=generator, dtype=torch.float64) * torch.tensor([1.0, 0.05]), 1)
    route = straight_route()
    features = fd.frenet_features(plans, route, fd.ego_arc(route, 30.0), arc_scale=0.776)
    index = [4, 9, 14, 19, 29, 39, 49, 63]  # 0.5, 1, 1.5, 2, 3, 4, 5 and 6.4 s at 10 Hz
    assert features.shape == (3, 16)
    torch.testing.assert_close(features[:, :8], 0.776 * plans[:, index, 0])
    torch.testing.assert_close(features[:, 8:], plans[:, index, 1])
    torch.testing.assert_close(fd.cartesian_features(plans), plans[:, index].reshape(3, 16))


def test_the_arc_scale_equalizes_the_spread_of_arc_length_and_lateral_offset_at_the_last_horizon():
    generator = torch.Generator().manual_seed(2)
    features = torch.randn(40, 16, generator=generator, dtype=torch.float64) * torch.linspace(1.0, 4.0, 16)
    groups = torch.arange(5).repeat_interleave(8)
    scale = fd.arc_scale(features, groups, 5)
    scaled = features.clone()
    scaled[:, :8] *= scale
    from flowrdm_driving.frenet import pooled_within_std
    std = pooled_within_std(scaled, groups, 5)
    assert abs(float(std[7] - std[15])) < 1e-9


# ---- groups and rewards -----------------------------------------------------------------------------------------------

def test_a_replay_is_safe_failing_or_left_out():
    safe = dict(collision=False, road_departure=False, corridor_exit=False)
    assert fd.replay_outcome(**safe, plan_arc_m=58.0, recorded_arc_m=60.0) == "safe"
    assert fd.replay_outcome(**safe, plan_arc_m=1.0, recorded_arc_m=2.0) == "safe"       # both parked
    assert fd.replay_outcome(**safe, plan_arc_m=20.0, recorded_arc_m=60.0) == "stall"
    assert fd.replay_outcome(**safe, plan_arc_m=40.0, recorded_arc_m=60.0) is None        # neither safe nor stalled
    assert fd.replay_outcome(collision=True, road_departure=False, corridor_exit=False, plan_arc_m=58.0, recorded_arc_m=60.0) == "collision"
    assert fd.replay_outcome(**safe, plan_arc_m=58.0, recorded_arc_m=60.0, valid=False) is None
    assert fd.replay_outcome(**safe, plan_arc_m=10.0, recorded_arc_m=0.0) is None         # no recorded progress to compare with


def test_a_safe_plan_passes_when_it_keeps_the_recorded_progress():
    outcomes = ["safe", "safe", "collision", "stall", None, "corridor_exit"]
    rewards = fd.plan_rewards(outcomes, [0.97, 0.85, 1.0, 0.3, 0.9, 1.0])
    assert rewards[0] == 1 and math.isnan(float(rewards[1]))  # the slower safe plan is left out
    assert rewards[2] == 0 and rewards[3] == 0 and rewards[5] == 0 and math.isnan(float(rewards[4]))
    slow = fd.plan_rewards(["safe", "safe", "road_departure"], [0.9, 0.85, 1.0])
    assert slow.tolist() == [1.0, 1.0, 0.0]  # no plan keeps 95%: every safe plan passes


def test_group_selection_keeps_the_states_with_both_outcomes():
    nan = float("nan")
    assert fd.has_both_outcomes(torch.tensor([1.0, 0.0, nan]))
    assert not fd.has_both_outcomes(torch.tensor([1.0, 1.0, nan]))
    assert not fd.has_both_outcomes(torch.tensor([0.0, 0.0, 0.0]))
    assert not fd.has_both_outcomes(torch.tensor([nan, nan]))
    generator = torch.Generator().manual_seed(0)
    for _ in range(50):  # the groups that carry a direction are the groups with both outcomes
        rewards = (torch.rand(6, generator=generator) < 0.3).double()
        rewards[torch.rand(6, generator=generator) < 0.2] = nan
        scored = rewards[~torch.isnan(rewards)]
        assert fd.has_both_outcomes(rewards) == bool((scored == 1).any() and (scored == 0).any())


def test_advantages_are_group_centred_rewards_over_the_overall_deviation():
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 0.0])
    groups = torch.tensor([0, 0, 0, 1, 1, 1])
    advantage = fd.centered_advantages(rewards, groups, 2)
    torch.testing.assert_close(advantage, (rewards.double() - torch.tensor([1 / 3] * 3 + [2 / 3] * 3, dtype=torch.float64)) / (0.5 + 1e-4))


# ---- directions -------------------------------------------------------------------------------------------------------

def unit_rms_covariance(values, actions):
    covariance = torch.tensordot(values - values.mean(), actions - actions.mean(0), dims=([0], [0])) / (len(values) - 1)
    return covariance / covariance.pow(2).mean().sqrt()


def test_the_linear_witness_is_the_projection_on_the_mean_feature_difference_of_passing_and_failing_plans():
    actions, features, rewards, groups = group()
    directions, active = fd.group_directions(actions, rewards, groups, 1, features=features, kernel="linear")
    passing = rewards > 0.5
    witness = features @ (features[passing].mean(0) - features[~passing].mean(0))
    expected = unit_rms_covariance(witness, actions)  # Eq. (6), rescaled to unit root mean square
    assert bool(active[0])
    torch.testing.assert_close(directions, expected.expand_as(directions), atol=1e-10, rtol=1e-8)
    assert abs(float(directions[0].pow(2).mean()) - 1.0) < 1e-12


def test_the_gaussian_witness_is_the_kernel_mean_of_passing_minus_failing_plans():
    actions, features, rewards, groups = group()
    bandwidth = 3.0
    directions, _ = fd.group_directions(actions, rewards, groups, 1, features=features, kernel="gaussian", bandwidth=bandwidth)
    passing = rewards > 0.5
    kernel = torch.exp(-torch.cdist(features, features).square() / (2 * bandwidth**2))
    witness = kernel[:, passing].mean(1) - kernel[:, ~passing].mean(1)
    torch.testing.assert_close(directions, unit_rms_covariance(witness, actions).expand_as(directions), atol=1e-10, rtol=1e-8)


def test_rewards_as_witness_give_the_linear_kernel_direction_on_the_actions():
    actions, _, rewards, groups = group()
    directions, _ = fd.group_directions(actions, rewards, groups, 1, rewards_as_witness=True)
    alpha, active = flowrdm.centered_weights(rewards, groups, 1)
    linear, _ = flowrdm.witness_gradient(actions, alpha, groups, 1, kernel="linear")  # sum_k alpha_k x_k (Prop. 1)
    linear, _ = flowrdm.normalize_group_rms(linear.reshape(actions.shape), groups, 1, active)
    torch.testing.assert_close(directions, linear, atol=1e-10, rtol=1e-8)


def test_a_group_with_one_outcome_has_no_direction():
    actions, features, _, groups = group()
    directions, active = fd.group_directions(actions, torch.ones(len(actions), dtype=torch.float64), groups, 1, features=features)
    assert not bool(active[0]) and float(directions.abs().max()) == 0.0


def test_the_bandwidth_is_a_multiple_of_the_median_feature_distance():
    _, features, _, groups = group()
    distances = torch.cdist(features, features)[torch.triu_indices(len(features), len(features), 1).unbind()]
    assert abs(fd.feature_bandwidth(features, groups, 1) - 0.6 * float(distances.median())) < 1e-9


# ---- losses -----------------------------------------------------------------------------------------------------------

def velocities(rows=6, seed=3):
    generator = torch.Generator().manual_seed(seed)
    old = torch.randn(rows, 64, 2, generator=generator)
    g = torch.randn(rows, 64, 2, generator=generator)
    g = g / g.flatten(1).pow(2).mean(1).sqrt()[:, None, None]
    t = torch.tensor([0.0, 0.1, 0.3, 0.5, 0.7, 0.9])[:rows]
    return old, g, t, torch.full((rows,), 0.1)


def test_at_the_base_policy_the_flowrdm_loss_is_the_noise_level():
    old, g, t, dt = velocities()
    loss = fd.flowrdm_loss(old.clone(), old, g, t, dt)
    torch.testing.assert_close(loss, 1.0 - t)  # sigma mean(g^2) with a unit-RMS direction; no row is outside the trust region


def test_the_flowrdm_loss_fits_the_velocity_of_the_base_policy_plus_the_direction():
    old, g, t, dt = velocities()
    velocity = (old + 0.002 * torch.randn_like(old)).requires_grad_(True)
    loss = fd.flowrdm_loss(velocity, old, g, t, dt, trust_region=1e9)
    torch.testing.assert_close(loss, (1.0 - t) * (old + g - velocity).pow(2).flatten(1).mean(1))
    assert float(fd.flowrdm_loss(old + g, old, g, t, dt, trust_region=1e9).abs().max()) < 1e-10


def test_the_trust_region_drops_the_rows_that_have_left_it_and_still_move_away():
    old, g, t, dt = velocities()
    inside, outside, beyond = old + 0.001 * g, old + 0.05 * g, old + 1.5 * g
    assert bool((fd.flowrdm_loss(inside, old, g, t, dt) > 0).all())
    assert float(fd.flowrdm_loss(outside, old, g, t, dt).abs().max()) == 0.0
    assert bool((fd.flowrdm_loss(beyond, old, g, t, dt) > 0).all())  # past the target: the regression pulls it back


def test_the_trust_region_statistic_is_the_kl_of_one_reference_sampler_step():
    old = torch.zeros(2, 64, 2)
    velocity = torch.full((2, 64, 2), 0.02)
    sigma, dsigma, noise = torch.tensor([1.0, 0.7]), torch.tensor([0.1, 0.1]), 0.8
    kl = fd.reference_sampler_kl(velocity, old, sigma, dsigma, reference_noise=noise)
    first = (0.1 * 0.02) ** 2 / (2 * noise**2)  # mean shift dsigma |dv| against standard deviation reference_noise
    later = (0.1 * (1 + noise**2 / 2) * 0.02) ** 2 / (2 * noise**2 * 0.7 / 0.3 * 0.1)
    torch.testing.assert_close(kl, torch.tensor([first, later]), rtol=1e-5, atol=0)


def test_nft_fits_the_plan_from_passing_rows_and_its_mirror_image_from_failing_rows():
    old, _, _, _ = velocities()
    generator = torch.Generator().manual_seed(4)
    velocity, target = torch.randn(old.shape, generator=generator), torch.randn(old.shape, generator=generator)
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    loss = fd.nft_loss(velocity, old, target, rewards)
    positive = (velocity - target).pow(2).flatten(1).mean(1)
    negative = (2 * old - velocity - target).pow(2).flatten(1).mean(1)
    torch.testing.assert_close(loss, torch.where(rewards > 0.5, positive, negative))


def test_the_flow_grpo_ratio_is_the_likelihood_ratio_of_the_stored_sampler_transition():
    generator = torch.Generator().manual_seed(5)
    rows, noise_level, steps = 4, 0.7, 10

    def old_field(x, t):
        return -0.5 * x

    def new_field(x, t):
        return -0.5 * x + 0.01

    chain, times = fd.sample_group(old_field, torch.randn(rows, 64, 2, generator=generator), steps=steps, noise_level=noise_level,
                                   generator=generator)
    j = 3
    state, nxt = chain[:, j], chain[:, j + 1]
    t, dt = torch.full((rows,), float(times[j])), torch.full((rows,), float(times[j + 1] - times[j]))
    sigma, step = 1.0 - float(times[j]), float(times[j + 1] - times[j])
    std = noise_level * math.sqrt(sigma / (1.0 - min(sigma, 1.0 - 1.0 / steps)))

    def log_probability(field):
        mean = state * (1.0 - std**2 / (2.0 * sigma) * step) + field(state, t) * (1.0 + std**2 * (1.0 - sigma) / (2.0 * sigma)) * step
        return torch.distributions.Normal(mean, std * math.sqrt(step)).log_prob(nxt).flatten(1).mean(1)

    ratio = torch.exp(log_probability(new_field) - log_probability(old_field))
    advantage = torch.tensor([1.0, -1.0, 0.5, -0.5])
    loss = fd.flow_grpo_loss(new_field(state, t), old_field(state, t), state, nxt, t, dt, advantage, noise_level=noise_level,
                             clip_range=1e9, kl_weight=0.0)
    torch.testing.assert_close(loss, -advantage * ratio, rtol=1e-4, atol=1e-6)
    same = fd.flow_grpo_loss(old_field(state, t), old_field(state, t), state, nxt, t, dt, advantage, noise_level=noise_level)
    torch.testing.assert_close(same, -advantage)  # ratio 1 and no KL at the base policy


def test_the_fpo_ratio_compares_the_flow_matching_losses_of_the_base_and_the_current_policy():
    old, _, _, _ = velocities()
    generator = torch.Generator().manual_seed(6)
    velocity, target = old + 0.01 * torch.randn(old.shape, generator=generator), torch.randn(old.shape, generator=generator)
    advantage = torch.tensor([1.0, -1.0, 2.0, -2.0, 0.5, -0.5])

    def cfm(v):
        error = (v - target).abs()
        return torch.where(error <= 1.0, error**2, 2.0 * error - 1.0).mean(-1).sum(-1)

    ratio = torch.exp(cfm(old) - cfm(velocity))
    loss = fd.fpo_loss(velocity, old, target, advantage, clip=0.01)
    torch.testing.assert_close(loss, torch.maximum(-advantage * ratio, -advantage * ratio.clamp(0.99, 1.01)))
    torch.testing.assert_close(fd.fpo_loss(old, old, target, advantage), -advantage)


def test_flow_matching_fits_the_velocity_from_the_noise_to_the_target_plan():
    generator = torch.Generator().manual_seed(7)
    target, noise = torch.randn(3, 64, 2, generator=generator), torch.randn(3, 64, 2, generator=generator)
    assert float(fd.flow_matching_loss(target - noise, target, noise).abs().max()) == 0.0


# ---- rows, schedule, metrics ------------------------------------------------------------------------------------------

def test_one_pass_is_101_updates_with_a_warm_up_from_zero_and_a_cosine():
    rates = [fd.learning_rate(update, 101, 4e-4) for update in range(101)]
    assert rates[0] == 0.0 and abs(rates[1] - 4e-4 / 3) < 1e-12 and abs(rates[2] - 8e-4 / 3) < 1e-12 and rates[3] == 4e-4
    assert all(a >= b for a, b in zip(rates[3:], rates[4:])) and abs(rates[-1] - 4.1e-6) < 1e-7
    plan = fd.update_rows(25662, 101, 256, seed=44)
    first_pass = [row for update in plan for row in update][:25662]
    assert sorted(first_pass) == list(range(25662))  # every scored plan once before any repeats
    assert plan == fd.update_rows(25662, 101, 256, seed=44) and plan != fd.update_rows(25662, 101, 256, seed=45)


def test_every_row_is_trained_at_one_cached_state_and_fresh_noise_is_fixed_per_row():
    states = [fd.cached_state_index(row, 10) for row in range(1000)]
    assert states[:12] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1] and set(states) == set(range(10))
    t, noise = fd.fresh_noise(44, 7)
    again_t, again_noise = fd.fresh_noise(44, 7)
    assert t == again_t and bool((noise == again_noise).all()) and 0.0 <= t < 0.999 and noise.shape == (64, 2)
    assert fd.fresh_noise(44, 8)[0] != t


def test_the_scenario_score_and_the_distance_per_at_fault_event():
    clean = dict(at_fault_collision=False, road_departure=False, corridor_exit=False)
    assert fd.scenario_score(**clean, progress=0.4) == 0.5
    assert fd.scenario_score(**clean, progress=0.9) == 1.0
    assert fd.scenario_score(at_fault_collision=False, road_departure=True, corridor_exit=False, progress=1.0) == 0.0
    rollouts = [
        dict(score=1.0, distance_m=300.0, road_departure=False, at_fault_collision=False, rear_end_collision=False),
        dict(score=0.0, distance_m=120.0, road_departure=True, at_fault_collision=False, rear_end_collision=False),
        dict(score=0.0, distance_m=80.0, road_departure=True, at_fault_collision=True, rear_end_collision=False),
        dict(score=0.5, distance_m=500.0, road_departure=False, at_fault_collision=False, rear_end_collision=True),
    ]
    summary = fd.summarize(rollouts)
    assert summary["score"] == 0.375 and summary["km_per_at_fault_event"] == 0.5  # 1 km over 2 scenarios with an at-fault event
    assert (summary["road_departure"], summary["at_fault_collision"], summary["rear_end_collision"]) == (2, 1, 1)


# ---- the whole round at toy size --------------------------------------------------------------------------------------

@pytest.mark.parametrize("method,target", [("nft", "plan"), ("flow_grpo", "plan"), ("fpo", "plan"), ("flow_matching", "plan"),
                                           ("flow_matching", "recorded")])
def test_every_compared_method_trains_on_the_toy_library(tmp_path, method, target):
    from flowrdm_driving.train import Recipe, train

    torch.manual_seed(0)
    policy = toy.Policy(toy.World(8, 0))
    toy.pretrain(policy, steps=200)
    library = str(tmp_path / "library")
    assert toy.build_library(policy, library) >= 4
    before = [p.detach().clone() for p in policy.expert_parameters()]
    recipe = Recipe(method=method, target=target, updates=4, rows_per_update=8, learning_rate=1.0e-5)
    train(policy, library, recipe, str(tmp_path / "run"), 0)
    log = [json.loads(line) for line in open(tmp_path / "run" / "train_log.jsonl")]
    assert len(log) == 4 and all(math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) for row in log)
    assert any(bool((p != q).any()) for p, q in zip(policy.expert_parameters(), before))
    if method in ("flow_grpo", "fpo"):  # at the base policy the ratio is 1: the loss is minus the mean advantage of the rows
        from flowrdm_driving.train import Library

        rows = Library(library, recipe, 0)
        first = fd.update_rows(len(rows.rows), recipe.updates, recipe.rows_per_update, 0)[0]
        assert abs(log[0]["loss"] + float(rows.advantages[first].mean())) < 1e-5 and log[0]["velocity_change_rms"] == 0.0


def test_flow_matching_trains_toward_the_plan_encoded_again_where_the_library_has_it(tmp_path):
    import os

    import numpy as np

    from flowrdm_driving.train import Library, Recipe

    torch.manual_seed(0)
    policy = toy.Policy(toy.World(8, 0))
    toy.pretrain(policy, steps=200)
    library = str(tmp_path / "library")
    toy.build_library(policy, library)
    recipe = Recipe(method="flow_matching", target="plan", updates=4, rows_per_update=8)
    rows = Library(library, recipe, 0)
    state, plan = rows.rows[0]
    path = os.path.join(library, "groups", state + ".npz")
    group = dict(np.load(path))
    sampled = torch.from_numpy(group["chain"][plan, -1]).float()
    torch.testing.assert_close(rows.item(0, torch.Generator().manual_seed(0))["target"], sampled)  # no field: the sampled action
    group["plan_action"] = group["chain"][:, -1] + 0.25
    np.savez(path, **group)
    item = Library(library, recipe, 0).item(0, torch.Generator().manual_seed(0))
    torch.testing.assert_close(item["target"], sampled + 0.25)
    torch.testing.assert_close(item["x"], item["t"] * item["target"] + (1.0 - item["t"]) * item["noise"])


def test_the_recipes_load_and_their_directions_build_on_the_toy_library(tmp_path):
    from pathlib import Path

    from flowrdm_driving import build_directions
    from flowrdm_driving.train import Recipe

    recipes = {path.stem: Recipe.load(str(path)) for path in sorted((Path(__file__).resolve().parents[1] / "recipes").glob("*.yaml"))}
    assert len(recipes) == 9 and all(recipe.updates == 101 and recipe.rows_per_update == 256 for recipe in recipes.values())
    assert {name: recipe.method for name, recipe in recipes.items()} == {
        "flowrdm": "flowrdm", "gaussian_kernel": "flowrdm", "cartesian_waypoints": "flowrdm", "rewards_as_witness": "flowrdm",
        "passing_plans_only": "flow_matching", "recorded_trajectory_target": "flow_matching", "nft": "nft", "flow_grpo": "flow_grpo",
        "fpo": "fpo"}
    assert recipes["fpo"].learning_rate == 1.0e-5 and recipes["flowrdm"].learning_rate == 4.0e-4

    torch.manual_seed(0)
    policy = toy.Policy(toy.World(8, 0))
    toy.pretrain(policy, steps=200)
    library = str(tmp_path / "library")
    kept = toy.build_library(policy, library)
    scales = build_directions.fit_scales(library)
    assert scales["arc_scale"] > 0 and scales["bandwidth"] > 0
    built = {
        "frenet_linear": build_directions.build(library, "frenet_linear", arc_scale=scales["arc_scale"]),
        "frenet_gaussian": build_directions.build(library, "frenet_gaussian", kernel="gaussian", arc_scale=scales["arc_scale"],
                                                  bandwidth=scales["bandwidth"]),
        "cartesian_linear": build_directions.build(library, "cartesian_linear", features="cartesian"),
        "rewards": build_directions.build(library, "rewards", rewards_as_witness=True),
    }
    for name in ("flowrdm", "gaussian_kernel", "cartesian_waypoints", "rewards_as_witness"):  # every recipe finds its directions
        folder = recipes[name].directions
        assert built[folder] == {"states": kept, "active": kept, "directions": f"{library}/directions/{folder}"}
    import numpy as np

    state = sorted((tmp_path / "library" / "groups").glob("*.npz"))[0].name
    directions = {name: np.load(tmp_path / "library" / "directions" / name / state)["direction"] for name in built}
    assert all(abs(float((d**2).mean()) - 1.0) < 1e-5 for d in directions.values())  # unit root mean square
    assert not np.allclose(directions["frenet_linear"], directions["rewards"])


def test_a_recipe_with_an_unknown_key_or_value_is_rejected(tmp_path):
    from flowrdm_driving.train import Recipe

    path = tmp_path / "recipe.yaml"
    path.write_text("method: flowrdm\ndirections: frenet_linear\nlearning_rate: 4.0e-4\n")
    assert Recipe.load(str(path)).learning_rate == 4.0e-4
    path.write_text("method: flowrdm\ndirections: frenet_linear\nlearning_rate: 1e-5\nupdates: 4\n")  # YAML reads 1e-5 as text
    recipe = Recipe.load(str(path))
    assert recipe.learning_rate == 1.0e-5 and recipe.updates == 4
    for text in ("method: flowrdm\ndirections: frenet_linear\ngain: 1.0\n",   # unknown key
                 "method: flowrdm\n",                                          # no directions
                 "method: flow_matching\ntarget: recorded_trajectory\n",       # unknown target
                 "method: nft\nlearning_rate: fast\n"):                        # not a number
        path.write_text(text)
        with pytest.raises(ValueError):
            Recipe.load(str(path))


def test_a_library_without_rows_is_rejected():
    with pytest.raises(ValueError):
        fd.update_rows(0, 101, 256, 44)


def test_one_round_on_the_toy_world_raises_the_share_of_passing_plans(tmp_path):
    result = toy.run(str(tmp_path), states=32)
    assert result["states_with_both_outcomes"] >= 16
    assert result["passing_share_post_trained"] > result["passing_share_base"] + 0.03
    log = [json.loads(line) for line in open(tmp_path / "run" / "train_log.jsonl")]
    assert len(log) == 100 and log[0]["learning_rate"] == 0.0 and log[0]["velocity_change_rms"] == 0.0
    assert log[0]["loss"] > 0 and log[-1]["zero_loss_share"] > 0.5  # by the end most rows have reached the trust region
