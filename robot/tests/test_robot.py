"""The robot-specific parts of the round: each test states one property that the paper uses."""

import pytest
import torch

import flowrdm
import flowrdm_robot


def states(count=5, samples=8, dim=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    executed = torch.randn(count, dim, generator=generator, dtype=torch.float64)
    drawn = torch.randn(count, samples, dim, generator=generator, dtype=torch.float64)
    rewards = torch.randn(count, generator=generator, dtype=torch.float64)
    return executed, drawn, rewards


def test_scored_sample_weights_are_the_centered_weights_of_a_group_with_one_reward():
    count, reward = 9, 0.7
    rewards = torch.zeros(count, dtype=torch.float64)
    rewards[0] = reward
    centered, active = flowrdm.centered_weights(rewards, torch.zeros(count, dtype=torch.long), 1, scale="none")
    assert bool(active.all())
    torch.testing.assert_close(flowrdm_robot.scored_sample_weights(reward, count), centered * count / (count - 1))


def test_chunk_direction_is_the_linear_witness_gradient_of_the_group():
    generator = torch.Generator().manual_seed(1)
    count, others, horizon, dim = 4, 8, 16, 7
    executed = torch.randn(count, horizon, dim, generator=generator, dtype=torch.float64)
    drawn = torch.randn(count, others, horizon, dim, generator=generator, dtype=torch.float64)
    rewards = torch.randn(count, generator=generator, dtype=torch.float64)
    g = flowrdm_robot.chunk_direction(executed, drawn, rewards)
    for n in range(count):
        group = torch.cat([executed[n : n + 1], drawn[n]]).flatten(1)  # the executed chunk first
        alpha = flowrdm_robot.scored_sample_weights(rewards[n], others + 1)
        d, _ = flowrdm.witness_gradient(group, alpha, torch.zeros(others + 1, dtype=torch.long), 1, kernel="linear")
        torch.testing.assert_close(d, g[n].flatten().expand_as(d))  # the same direction for every sample of the group (Prop. 1)


@pytest.mark.parametrize("coefficient", [0.5, 0.0625])
def test_held_out_directions_are_the_quadratic_witness_gradient_at_the_held_out_sample(coefficient):
    executed, drawn, rewards = states()
    generator = torch.Generator().manual_seed(2)
    points = drawn + 0.1 * torch.randn(drawn.shape, generator=generator, dtype=torch.float64)  # samples with the action perturbation
    g = flowrdm_robot.held_out_directions(executed, drawn, rewards, spread_coefficient=coefficient, group_points=points)
    count, samples, _ = drawn.shape
    for n in range(count):
        for k in range(samples):
            others = torch.cat([points[n, :k], points[n, k + 1 :]])
            group = torch.cat([executed[n : n + 1], others])  # K points: the executed action and the other K - 1 samples
            mean, variance = group.mean(0), group.var(0, unbiased=False)
            alpha = flowrdm_robot.scored_sample_weights(rewards[n], samples)
            d = flowrdm.witness_gradient_at(drawn[n, k : k + 1] - mean, group - mean, alpha, kernel="quadratic",
                                            quadratic_weight=coefficient / (2 * variance))
            torch.testing.assert_close(g[n, k], d[0], atol=1e-10, rtol=1e-8)


def test_held_out_direction_without_the_spread_term_moves_every_sample_along_the_executed_action():
    executed, drawn, rewards = states()
    g = flowrdm_robot.held_out_directions(executed, drawn, rewards, spread_coefficient=0.0)
    samples = drawn.shape[1]
    leave_one_out_mean = (drawn.sum(1, keepdim=True) - drawn) / (samples - 1)
    torch.testing.assert_close(g, rewards.view(-1, 1, 1) * (executed.unsqueeze(1) - leave_one_out_mean))


def test_the_spread_term_widens_the_dimensions_where_a_rewarded_action_lies_far_from_the_group():
    drawn = torch.tensor([[[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]]], dtype=torch.float64)
    executed = torch.tensor([[4.0, 0.0]], dtype=torch.float64)  # far from the group in dimension 0, at its mean in dimension 1
    _, spread = flowrdm_robot.held_out_parts(executed, drawn, torch.ones(1, dtype=torch.float64))
    mean = (executed.unsqueeze(1) + drawn.sum(1, keepdim=True) - drawn) / drawn.shape[1]
    outward = spread * (drawn - mean)
    assert bool((outward[..., 0] > 0).all())  # away from the group mean
    assert bool((outward[..., 1] < 0).all())  # toward it


def test_the_sampler_integrates_from_noise_and_caches_the_requested_step():
    generator = torch.Generator().manual_seed(3)
    matrix = 0.3 * torch.randn(3, 3, generator=generator, dtype=torch.float64)
    noise = torch.randn(6, 3, generator=generator, dtype=torch.float64)
    steps = 4

    def velocity(x, t):
        return x @ matrix.T + t

    step_index = torch.tensor([0, 1, 2, 3, 0, 2])
    sample, state, cached = flowrdm_robot.sample_with_cached_step(velocity, noise, steps, step_index)
    times = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    x, trajectory = noise.clone(), []
    for i in range(steps):
        trajectory.append(x)
        x = x + velocity(x, times[i]) * (times[i + 1] - times[i])
    torch.testing.assert_close(sample, x)
    for row, i in enumerate(step_index.tolist()):
        torch.testing.assert_close(state[row], trajectory[i][row])
        torch.testing.assert_close(cached[row], velocity(trajectory[i], times[i])[row])


def test_advantage_with_trace_equals_the_estimate_computed_from_the_rewards():
    generator = torch.Generator().manual_seed(4)
    length, envs, gamma, trace, new_trace = 12, 3, 0.99, 0.95, 0.9
    rewards = torch.randn(length, envs, 1, generator=generator, dtype=torch.float64)
    values = torch.randn(length + 1, envs, 1, generator=generator, dtype=torch.float64)
    dones = (torch.rand(length, envs, 1, generator=generator) < 0.2).float()

    def estimate(lam):
        out, running = torch.zeros_like(rewards), torch.zeros(envs, 1, dtype=torch.float64)
        for t in reversed(range(length)):
            alive = 1.0 - dones[t]
            delta = rewards[t] + gamma * alive * values[t + 1] - values[t]
            running = delta + gamma * lam * alive * running
            out[t] = running
        return out

    stored = estimate(trace)
    recomputed = flowrdm_robot.advantage_with_trace(stored + values[:-1], values[:-1], dones, gamma, trace, new_trace)
    torch.testing.assert_close(recomputed, estimate(new_trace), atol=1e-10, rtol=1e-8)
    same = flowrdm_robot.advantage_with_trace(stored + values[:-1], values[:-1], dones, gamma, trace, trace)
    torch.testing.assert_close(same, stored, atol=1e-10, rtol=1e-8)


def test_trajectory_correction_is_the_jacobian_times_the_remaining_displacement():
    generator = torch.Generator().manual_seed(5)
    net = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double()
    x = torch.randn(5, 3, generator=generator, dtype=torch.float64)
    t = torch.rand(5, generator=generator, dtype=torch.float64)
    shift = torch.randn(5, 3, generator=generator, dtype=torch.float64)
    correction = flowrdm_robot.trajectory_correction(net, x, t, shift)
    for row in range(5):
        jacobian = torch.autograd.functional.jacobian(net, x[row])
        torch.testing.assert_close(correction[row], (1 - t[row]) * jacobian @ shift[row], atol=1e-10, rtol=1e-8)


def test_with_the_correction_a_linear_field_carries_the_whole_shift_to_the_action():
    # v(x) = M x. If the new field meets the target v(x_t) - d - (1 - t) M d at the old states and keeps the Jacobian M, the
    # trajectory from the same noise is x_t + (1 - t) d at every sampler time and ends at the old action plus d.
    generator = torch.Generator().manual_seed(6)
    matrix = 0.5 * torch.randn(3, 3, generator=generator, dtype=torch.float64)
    noise = torch.randn(1, 3, generator=generator, dtype=torch.float64)
    d = torch.randn(1, 3, generator=generator, dtype=torch.float64)
    steps = 20
    times = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    x, moved = noise.clone(), noise.clone()
    for i in range(steps):
        dt = times[i + 1] - times[i]
        t = times[i].reshape(1)
        target = x @ matrix.T - d - flowrdm_robot.trajectory_correction(lambda y: y @ matrix.T, x, t, d)
        moved = moved + (target + (moved - x) @ matrix.T) * dt  # the new field at the moved state: its value at x plus M (moved - x)
        x = x + (x @ matrix.T) * dt
    torch.testing.assert_close(moved, x + d, atol=1e-9, rtol=0)


def test_scaled_regression_loss_is_the_package_loss_on_scaled_velocities():
    generator = torch.Generator().manual_seed(7)
    velocity = torch.randn(12, 5, generator=generator, dtype=torch.float64)
    old = torch.randn(12, 5, generator=generator, dtype=torch.float64)
    shift = torch.randn(12, 5, generator=generator, dtype=torch.float64)
    weights = (torch.rand(12, 1, generator=generator) < 0.8).double()
    scale = shift.pow(2).mean(0)
    loss = flowrdm_robot.scaled_regression_loss(velocity, old - shift, scale, weights)
    root = scale.sqrt()
    per_row = flowrdm.regression_loss(velocity / root, old / root, shift / root, torch.ones(12), time_weight=False)
    torch.testing.assert_close(loss, (weights[:, 0] * per_row.double()).sum() / weights.sum(), atol=1e-6, rtol=1e-5)
    at_old = flowrdm_robot.scaled_regression_loss(old, old - shift, scale, torch.ones(12, 1, dtype=torch.float64))
    assert abs(float(at_old) - 1.0) < 1e-12  # 1 before the first step: nothing of the request is fitted yet


def test_the_step_size_follows_the_measured_change_within_its_limits():
    assert flowrdm_robot.adapt_step_size(1.0, 0.03, 0.03) == 1.0
    assert abs(flowrdm_robot.adapt_step_size(1.0, 0.04, 0.03) - (0.03 / 0.04) ** 0.5) < 1e-12
    assert flowrdm_robot.adapt_step_size(1.0, 0.3, 0.03) == 0.8    # at most a factor 1.25 per iteration
    assert flowrdm_robot.adapt_step_size(1.0, 0.003, 0.03) == 1.25
    assert flowrdm_robot.adapt_step_size(29.0, 0.003, 0.03) == 30.0
    assert flowrdm_robot.adapt_step_size(0.031, 0.3, 0.03) == 0.03
