"""The method as tensor functions: each test states one property that the paper uses."""

import pytest
import torch

import flowrdm


def problem(groups=3, k=6, dim=5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(groups * k, dim, generator=generator, dtype=torch.float64)
    rewards = torch.rand(groups * k, generator=generator, dtype=torch.float64)
    index = torch.arange(groups).repeat_interleave(k)
    return features, rewards, index, groups, k


def test_centered_weights_sum_to_zero_and_follow_the_centered_reward():
    _, rewards, index, groups, k = problem()
    alpha, active = flowrdm.centered_weights(rewards, index, groups)
    assert bool(active.all())
    for group in range(groups):
        a, r = alpha[index == group], rewards[index == group]
        assert abs(float(a.sum())) < 1e-12
        centered = r - r.mean()
        torch.testing.assert_close(a, centered / ((k - 1) * centered.abs().mean()))  # App. C


def test_a_group_with_equal_rewards_is_inactive():
    _, rewards, index, groups, _ = problem()
    rewards[index == 1] = 0.5
    alpha, active = flowrdm.centered_weights(rewards, index, groups)
    assert active.tolist() == [True, False, True]
    assert float(alpha[index == 1].abs().max()) == 0.0


@pytest.mark.parametrize("scale", ["count", "none"])
def test_weight_scales_differ_by_a_positive_factor_per_group(scale):
    _, rewards, index, groups, _ = problem()
    mad, _ = flowrdm.centered_weights(rewards, index, groups)
    other, _ = flowrdm.centered_weights(rewards, index, groups, scale=scale)
    for group in range(groups):
        ratio = other[index == group] / mad[index == group]
        assert float(ratio.min()) > 0 and float(ratio.max() - ratio.min()) < 1e-9


@pytest.mark.parametrize("kernel,bandwidth", [("gaussian", 1.7), ("linear", None)])
def test_the_direction_is_the_gradient_of_the_witness_function(kernel, bandwidth):
    features, rewards, index, groups, _ = problem()
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    d, mmd2 = flowrdm.witness_gradient(features, alpha, index, groups, kernel=kernel, bandwidth=bandwidth)
    for group in range(groups):
        rows = (index == group).nonzero(as_tuple=True)[0]
        atoms, weights = features[rows], alpha[rows]
        for i in rows.tolist():
            point = features[i].clone().requires_grad_(True)
            values = atoms @ point if kernel == "linear" else torch.exp(-(atoms - point).square().sum(1) / (2 * bandwidth**2))
            (grad,) = torch.autograd.grad((weights * values).sum(), point)  # u(f) = sum_k alpha_k kappa(f, f_k), Eq. (9)
            torch.testing.assert_close(d[i], grad, atol=1e-10, rtol=1e-8)
        kernel_values = flowrdm.kernel_matrix(atoms, kernel, bandwidth)
        torch.testing.assert_close(mmd2[group], weights @ kernel_values @ weights)


def test_the_direction_descends_the_mmd_to_the_fixed_reward_weighted_group():
    features, rewards, index, groups, k = problem(groups=1)
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    d, _ = flowrdm.witness_gradient(features, alpha, index, groups, kernel="gaussian", bandwidth=1.3)
    moving = features.clone().requires_grad_(True)
    target, target_weights = features.detach(), 1.0 / k + alpha  # the reward-weighted group, held fixed

    def gram(a, b):
        return torch.exp(-torch.cdist(a, b).square() / (2 * 1.3**2))

    uniform = torch.full((k,), 1.0 / k, dtype=torch.float64)
    mmd = uniform @ gram(moving, moving) @ uniform - 2 * uniform @ gram(moving, target) @ target_weights
    (grad,) = torch.autograd.grad(mmd, moving)
    torch.testing.assert_close(d, -grad * k / 2, atol=1e-10, rtol=1e-8)  # Eq. (4): d_i is proportional to -grad_i D


def test_the_regularized_witness_is_the_kernel_ridge_regression_of_the_centered_rewards():
    features, rewards, index, groups, k = problem()
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    bandwidth, lam = 1.7, 3.0
    d, _ = flowrdm.witness_gradient(features, alpha, index, groups, kernel="gaussian", bandwidth=bandwidth, regularization=lam)
    u = flowrdm.witness_values(features, alpha, index, groups, kernel="gaussian", bandwidth=bandwidth, regularization=lam)
    eye = torch.eye(k, dtype=torch.float64)
    for group in range(groups):
        rows = (index == group).nonzero(as_tuple=True)[0]
        atoms, weights = features[rows], alpha[rows]
        gram = flowrdm.kernel_matrix(atoms, "gaussian", bandwidth)
        beta = flowrdm.regularized_weights(gram, weights, lam)
        torch.testing.assert_close((gram / k + (lam / k) * eye) @ beta, weights)  # (K / n + lambda I) beta = alpha
        torch.testing.assert_close(u[rows], gram @ beta)
        for i in rows.tolist():
            point = features[i].clone().requires_grad_(True)
            values = torch.exp(-(atoms - point).square().sum(1) / (2 * bandwidth**2))
            (grad,) = torch.autograd.grad((beta * values).sum(), point)
            torch.testing.assert_close(d[i], grad, atol=1e-10, rtol=1e-8)
        # a large lambda gives the MMD witness up to its scale; a small one interpolates n alpha at the samples
        torch.testing.assert_close(flowrdm.regularized_weights(gram, weights, 1e9) * 1e9 / k, weights, rtol=1e-6, atol=1e-12)
        torch.testing.assert_close(gram @ flowrdm.regularized_weights(gram, weights, 1e-9), k * weights, rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError):
        flowrdm.witness_gradient(features, alpha, index, groups, kernel="linear", regularization=lam)


def test_linear_kernel_on_the_samples_is_the_mean_matching_direction_of_diffusionart():
    samples, rewards, index, groups, _ = problem()
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    d, _ = flowrdm.witness_gradient(samples, alpha, index, groups, kernel="linear")
    for group in range(groups):
        rows = index == group
        covariance = (alpha[rows][:, None] * samples[rows]).sum(0)  # sum_k alpha_k x_k (Prop. 1)
        torch.testing.assert_close(d[rows], covariance.expand_as(d[rows]))


def test_gaussian_kernel_tends_to_the_linear_direction_as_the_bandwidth_grows():
    samples, rewards, index, groups, _ = problem()
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    linear, _ = flowrdm.witness_gradient(samples, alpha, index, groups, kernel="linear")
    wide, _ = flowrdm.witness_gradient(samples, alpha, index, groups, kernel="gaussian", bandwidth=1e4)
    cosine = torch.nn.functional.cosine_similarity(wide, linear, dim=1)
    assert float(cosine.min()) > 1 - 1e-6


def test_a_local_kernel_moves_a_sample_toward_its_better_neighbour():
    features = torch.tensor([[0.0], [1.0], [10.0], [11.0]], dtype=torch.float64)
    rewards = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    index = torch.zeros(4, dtype=torch.long)
    alpha, _ = flowrdm.centered_weights(rewards, index, 1)
    d, _ = flowrdm.witness_gradient(features, alpha, index, 1, kernel="gaussian", bandwidth=1.0)
    assert float(d[0]) > 0 and float(d[3]) < 0  # each low-reward sample moves toward the high-reward sample next to it
    shared, _ = flowrdm.witness_gradient(features, alpha, index, 1, kernel="linear")
    assert float(shared.abs().max()) < 1e-12    # the group mean of the rewarded samples equals that of the others: no linear direction


def test_drifting_field_is_scale_free_in_the_weights_and_separates_the_two_sides():
    features, rewards, index, groups, _ = problem()
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    d, strength = flowrdm.drifting_field(features, alpha, index, groups)
    scaled, _ = flowrdm.drifting_field(features, 7.0 * alpha, index, groups)
    torch.testing.assert_close(d, scaled)
    assert bool((strength > 0).all()) and bool(torch.isfinite(d).all())
    line = torch.tensor([[0.0], [0.2], [3.0], [3.2]], dtype=torch.float64)
    weights = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=torch.float64)
    field, _ = flowrdm.drifting_field(line, weights, torch.zeros(4, dtype=torch.long), 1)
    assert float(field[0]) > 0 and float(field[1]) > 0  # the below-mean samples move toward the above-mean ones


def test_pull_back_is_the_vector_jacobian_product():
    generator = torch.Generator().manual_seed(1)
    matrix = torch.randn(7, 4, generator=generator, dtype=torch.float64)
    samples = torch.randn(5, 4, generator=generator, dtype=torch.float64)
    d = torch.randn(5, 7, generator=generator, dtype=torch.float64)
    g = flowrdm.pull_back(lambda x: torch.tanh(x @ matrix.T), samples, d)
    expected = ((1 - torch.tanh(samples @ matrix.T).square()) * d) @ matrix
    torch.testing.assert_close(g, expected)


def test_group_direction_is_the_covariance_of_witness_values_and_samples():
    samples, rewards, index, groups, _ = problem()
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    u = flowrdm.witness_values(samples, alpha, index, groups, kernel="gaussian", bandwidth=2.0)
    g = flowrdm.group_direction(u, samples, index, groups)
    for group in range(groups):
        rows = index == group
        expected = ((u[rows] - u[rows].mean())[:, None] * (samples[rows] - samples[rows].mean(0))).sum(0)  # Eq. (6)
        torch.testing.assert_close(g[rows], expected.expand_as(g[rows]))


def test_group_normalisation_gives_unit_root_mean_square_and_keeps_relative_lengths():
    directions, _, index, groups, _ = problem()
    active = torch.tensor([True, False, True])
    out, scale = flowrdm.normalize_group_rms(directions, index, groups, active)
    for group in (0, 2):
        rows = index == group
        assert abs(float(out[rows].square().mean()) - 1.0) < 1e-12
        torch.testing.assert_close(out[rows] * scale[group], directions[rows])
    assert float(out[index == 1].abs().max()) == 0.0 and float(scale[1]) == 0.0


def test_regression_loss_moves_the_velocity_against_the_direction():
    generator = torch.Generator().manual_seed(2)
    old = torch.randn(4, 3, 2, generator=generator)
    g = torch.randn(4, 3, 2, generator=generator)
    times = torch.tensor([0.9, 0.5, 0.3, 0.1])
    velocity = old.clone().requires_grad_(True)
    loss = flowrdm.regression_loss(velocity, old, g, times, step_size=0.5)
    (grad,) = torch.autograd.grad(loss.sum(), velocity)
    torch.testing.assert_close(grad, 2 * 0.5 * times[:, None, None] * g / 6)  # descent lowers v along g, weighted by t
    torch.testing.assert_close(loss, times * (0.5 * g).square().flatten(1).mean(1))
    at_target = flowrdm.regression_loss(old - 0.5 * g, old, g, times, step_size=0.5)
    assert float(at_target.abs().max()) < 1e-12


def test_trust_region_drops_points_that_have_left_and_keep_moving_away():
    old = torch.zeros(3, 4)
    g = torch.ones(3, 4)
    velocity = torch.stack([torch.zeros(4), -0.5 * torch.ones(4), -3.0 * torch.ones(4)])
    times = torch.ones(3)
    loss = flowrdm.regression_loss(velocity, old, g, times, step_size=1.0, trust_region=0.2)
    assert float(loss[0]) > 0      # has not moved
    assert float(loss[1]) == 0.0   # moved by 0.25 >= 0.2 and the target lies further out: dropped
    assert float(loss[2]) > 0      # overshot the target: the residual points back, kept


def test_group_selection_fills_the_slots_of_equal_groups_with_unequal_ones():
    groups, k = 6, 4
    rewards = torch.zeros(groups, k)
    rewards[0] = torch.tensor([1.0, 1.0, 0.0, 0.0])  # balanced
    rewards[2] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # one sample differs
    active, balance = flowrdm.group_balance(rewards, groups, k)
    assert active.tolist() == [True, False, True, False, False, False]
    assert abs(float(balance[0]) - 4.0) < 1e-12 and abs(float(balance[2]) - 2.25 / 0.75) < 1e-12
    ranking, count = flowrdm.select_groups(rewards, groups, k, generator=torch.Generator().manual_seed(0))
    assert count == 2 and sorted(ranking) == [0, 2]
    rewards[1:] = rewards[0]
    _, count = flowrdm.select_groups(rewards, groups, k, generator=torch.Generator().manual_seed(0))
    assert count == 0  # every group is active: nothing is carried over


@pytest.mark.parametrize("kernel,bandwidth", [("gaussian", 1.7), ("linear", None)])
def test_the_witness_gradient_at_the_groups_own_features_is_the_direction(kernel, bandwidth):
    features, rewards, index, groups, _ = problem(groups=1)
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    d, _ = flowrdm.witness_gradient(features, alpha, index, groups, kernel=kernel, bandwidth=bandwidth)
    at = flowrdm.witness_gradient_at(features, features, alpha, kernel=kernel, bandwidth=bandwidth)
    torch.testing.assert_close(at, d, atol=1e-12, rtol=1e-10)


def test_the_quadratic_kernel_direction_is_the_gradient_of_its_witness_function():
    features, rewards, index, groups, _ = problem(groups=1)
    alpha, _ = flowrdm.centered_weights(rewards, index, groups)
    generator = torch.Generator().manual_seed(3)
    points = torch.randn(4, features.shape[1], generator=generator, dtype=torch.float64)  # not samples of the group
    weight = torch.rand(features.shape[1], generator=generator, dtype=torch.float64)
    d = flowrdm.witness_gradient_at(points, features, alpha, kernel="quadratic", quadratic_weight=weight)
    for i in range(len(points)):
        point = points[i].clone().requires_grad_(True)
        values = features @ point + (weight * features.square()) @ point.square()  # kappa(p, f_k) = sum_j p_j f_kj + w_j p_j^2 f_kj^2
        (grad,) = torch.autograd.grad((alpha * values).sum(), point)
        torch.testing.assert_close(d[i], grad, atol=1e-10, rtol=1e-8)


def test_the_quadratic_kernel_moves_the_mean_and_the_spread_of_a_held_out_sample():
    # A group of K points: one scored sample with weight A and K - 1 samples with weight -A / (K - 1). The features are
    # centered at the group mean m, and w = c / (2 var) with the group variance per dimension. A held-out point p gets
    # A (x_e - mean of the others) + c A q (p - m),  q = K / (K - 1) ((x_e - m)^2 / var - 1)      (App. F, robot control)
    generator = torch.Generator().manual_seed(4)
    k, dim, advantage, c = 8, 5, 0.7, 0.5
    group = torch.randn(k, dim, generator=generator, dtype=torch.float64)
    point = torch.randn(1, dim, generator=generator, dtype=torch.float64)
    alpha = torch.full((k,), -advantage / (k - 1), dtype=torch.float64)
    alpha[0] = advantage
    mean, var = group.mean(0), group.var(0, unbiased=False)
    d = flowrdm.witness_gradient_at(point - mean, group - mean, alpha, kernel="quadratic", quadratic_weight=c / (2 * var))
    q = k / (k - 1) * ((group[0] - mean).square() / var - 1)
    expected = advantage * (group[0] - group[1:].mean(0)) + c * advantage * q * (point[0] - mean)
    torch.testing.assert_close(d[0], expected, atol=1e-10, rtol=1e-8)
