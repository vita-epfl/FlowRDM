"""The parts of the training loops that run without a simulator: the manipulation hooks on a stub policy and the
helpers of the Isaac Lab scripts."""

import collections
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import flowrdm_robot

ROBOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROBOT / "manipulation"), str(ROBOT / "isaaclab")]
import common  # noqa: E402
import flowrdm_hooks  # noqa: E402

HORIZON, DIM, ENVS = 16, 4, 3


class Model(nn.Module):
    """The interface of the released flow model: a velocity network, a time encoder and an observation encoder."""

    action_dim = DIM

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(HORIZON * DIM + 6 + 5, 32), nn.SiLU(), nn.Linear(32, HORIZON * DIM))
        self.time = nn.Linear(1, 6)
        self.obs = nn.Linear(3, 5)

    def diffusion_step_encoder(self, t):
        return self.time(t.unsqueeze(-1))

    def encode_observations(self, batch):
        return self.obs(batch["observation.state"])

    def forward(self, x, embedding, cond):
        return self.net(torch.cat([x.flatten(1), embedding, cond], 1)).view(x.shape)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Model()
        self.config = types.SimpleNamespace(horizon=HORIZON, sampling_steps=5, actor_scale=1.0, mlp_output_scale=1.0,
                                            transported_clip_value=None, n_action_steps=HORIZON)
        self.num_envs = ENVS
        self.action_buffers = [collections.deque() for _ in range(ENVS)]
        self.mdp_x_t_path_buffers = [collections.deque() for _ in range(ENVS)]
        self.released_calls = 0

    def get_schedule(self, device):
        return torch.linspace(1.0, 0.0, self.config.sampling_steps + 1, device=device)

    def normalize_inputs(self, batch):
        return dict(batch)

    def normalize_targets(self, batch):
        return {"action": batch["action"] / 2.0}

    def unnormalize_outputs(self, batch):
        return {"action": batch["action"] * 2.0}

    def select_action(self, obs, sde_sampling=False):
        self.released_calls += 1
        return "released"


def rollout(count=40, seed=0):
    generator = torch.Generator().manual_seed(seed)
    obs_state = torch.randn(count, HORIZON, 3, generator=generator)
    actions = torch.randn(count, HORIZON, DIM, generator=generator)
    advantages = torch.randn(count, HORIZON, generator=generator)
    dones = torch.zeros(count, HORIZON)
    dones[3, 5] = 1.0   # an episode ends inside chunk 3
    dones[7, 0] = 1.0   # a mark at the first step refers to the step before the chunk: chunk 7 keeps its group
    return obs_state, actions, advantages, dones


def test_without_a_step_size_the_hooks_leave_the_released_loop_unchanged():
    policy, hook = Policy(), flowrdm_hooks.FlowRDM(None, 1.0, 0, 0, "cpu")
    assert hook.select_action(policy, {"observation.state": torch.zeros(ENVS, 3)}, False) == "released" and policy.released_calls == 1
    invalid = torch.ones(4, 2)
    hook.start_iteration(invalid)
    assert bool((invalid == 1).all())
    hook.form_groups(policy, {}, *rollout(), True)
    loss = torch.tensor(0.3)
    assert hook.policy_term(loss) is loss and hook.groups is None
    hook.add_gradient(policy, np.arange(8))
    assert all(p.grad is None for p in policy.parameters())


def test_the_hooks_refuse_a_setting_they_are_not_written_for():
    cfg = types.SimpleNamespace(gradient_accumulation_steps=1, loss_mode="fpo")
    policy_config = types.SimpleNamespace(flow_network_output_param="u", n_action_steps=HORIZON, horizon=HORIZON)
    hook = flowrdm_hooks.FlowRDM(0.6, 0.3, 0, 0, "cpu")
    hook.require_supported(cfg, policy_config, 1)
    with pytest.raises(ValueError, match="one process"):
        hook.require_supported(cfg, policy_config, 4)
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        hook.require_supported(types.SimpleNamespace(gradient_accumulation_steps=2, loss_mode="fpo"), policy_config, 1)
    with pytest.raises(ValueError, match="horizon"):
        hook.require_supported(cfg, types.SimpleNamespace(flow_network_output_param="u", n_action_steps=8, horizon=HORIZON), 1)
    flowrdm_hooks.FlowRDM(None, 1.0, 0, 0, "cpu").require_supported(cfg, policy_config, 4)  # FPO++ runs as released


def test_the_rollout_samples_whole_chunks_from_scaled_noise():
    torch.manual_seed(0)
    policy, hook = Policy(), flowrdm_hooks.FlowRDM(0.6, 0.3, 0, 0, "cpu")
    obs = {"observation.state": torch.randn(ENVS, 3)}
    torch.manual_seed(1)
    action, path = hook.select_action(policy, obs, False)
    torch.manual_seed(1)
    noise = 0.3 * torch.randn(ENVS, HORIZON, DIM)
    cond = policy.model.encode_observations(obs)
    with torch.no_grad():
        x, _, _, _ = flowrdm_hooks.sample_chunks(policy, cond, noise)
    torch.testing.assert_close(action, 2.0 * x[:, 0])  # the first action of each chunk, in action units
    assert path.shape == (ENVS, policy.config.sampling_steps, DIM)
    assert all(len(buffer) == HORIZON - 1 for buffer in policy.action_buffers)  # the rest of the chunk waits in the buffer
    invalid = torch.ones(4, 2)
    hook.start_iteration(invalid)
    assert float(invalid.abs().max()) == 0.0  # the marks of earlier iterations are cleared


def test_groups_are_formed_at_the_chunks_inside_one_episode_and_direct_along_the_executed_chunk():
    torch.manual_seed(0)
    policy, hook = Policy(), flowrdm_hooks.FlowRDM(0.6, 0.3, 0, 0, "cpu")
    obs_state, actions, advantages, dones = rollout()
    hook.form_groups(policy, {}, obs_state, actions, advantages, dones, True)
    groups, position = hook.groups, hook.groups["position"]
    assert int((position >= 0).sum()) == 39 and int(position[3]) == -1 and int(position[7]) >= 0
    index = torch.nonzero(position >= 0).squeeze(1)
    order = index[torch.argsort(position[index])]  # chunk of every group
    rewards = advantages[order, 0]
    rewards = ((rewards - rewards.mean()) / rewards.std()).clamp(-3, 3)  # standardized over the groups, clipped
    chunks = groups["states"][:, :, -1] + groups["velocities"][:, :, -1] * (0.0 - float(groups["times"][-1]))  # last sampler step
    expected = flowrdm_robot.chunk_direction(actions[order] / 2.0, chunks, rewards)
    torch.testing.assert_close(groups["direction"], expected, atol=1e-6, rtol=1e-5)
    assert abs(groups["scale"] - 0.2 / float((0.6 * expected).pow(2).mean())) < 1e-4 * groups["scale"]
    assert groups["states"].shape == (39, 8, policy.config.sampling_steps, HORIZON, DIM)
    hook.form_groups(policy, {}, obs_state, actions, advantages, dones, False)
    assert not hook.active  # an iteration that trains only the critic


def test_the_policy_gradient_is_the_scaled_gradient_of_the_regression_toward_the_shifted_velocity():
    torch.manual_seed(0)
    policy, hook = Policy(), flowrdm_hooks.FlowRDM(0.6, 0.3, 0, 0, "cpu")
    hook.form_groups(policy, {}, *rollout(), True)
    assert float(hook.policy_term(torch.tensor(0.3))) == 0.0  # the surrogate of FPO++ is removed
    minibatch = np.arange(0, 40, 2)
    state = hook.generator.get_state()
    hook.add_gradient(policy, minibatch)
    gradients = [None if p.grad is None else p.grad.clone() for p in policy.parameters()]

    hook.generator.set_state(state)
    groups = hook.groups
    chosen = groups["position"][torch.from_numpy(minibatch)]
    chosen = chosen[chosen >= 0]
    step = torch.randint(0, policy.config.sampling_steps, (len(chosen), 8), generator=hook.generator)
    loss, kept = 0.0, 0
    for row, group in enumerate(chosen.tolist()):
        if not bool(groups["keep"][group]):
            continue  # a held-out group has no policy term
        for k in range(8):
            j = int(step[row, k])
            x, old = groups["states"][group, k, j][None], groups["velocities"][group, k, j][None]
            v = flowrdm_hooks.velocity(policy, groups["cond"][group][None], x, groups["times"][j].reshape(1))
            loss = loss + (v - (old - 0.6 * groups["direction"][group][None])).pow(2).mean()
            kept += 1
    expected = torch.autograd.grad(groups["scale"] * loss / kept, [p for p in policy.parameters()], allow_unused=True)
    for got, want in zip(gradients, expected):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, atol=1e-7, rtol=1e-4)


def test_success_rates_average_the_evaluations_of_the_last_forty_percent(tmp_path):
    sys.path.insert(0, str(ROBOT / "manipulation"))
    import success_rates

    log = tmp_path / "train.log"
    lines = [f"INFO | [iteration {i:>6d}] global eval SR: {50 + i / 2:.1f}% | global episodes: 200 | rollout: 1.00s"
             for i in (1, 10, 20, 30, 40, 50)]
    log.write_text("\n".join(["noise", *lines, "[iter 3/48] SR: 99.00%"]) + "\n")
    rates = success_rates.evaluations(str(log))
    assert rates == {1: 0.505, 10: 0.55, 20: 0.6, 30: 0.65, 40: 0.7, 50: 0.75}
    mean, count = success_rates.window_mean(rates, 50)
    assert count == 2 and abs(mean - 0.725) < 1e-12  # iterations 40 and 50 lie in (30, 50]


def test_configuration_overrides_and_checkpoint_selection(tmp_path):
    arguments = ["agent.save_interval=1000", "env.commands.motion.motion_file=/m/walk.npz", "--headless", "seed=3"]
    agent, env = common.config_overrides(arguments)
    assert agent == {"save_interval": 1000} and env == {"commands": {"motion": {"motion_file": "/m/walk.npz"}}}
    target = types.SimpleNamespace(algorithm=types.SimpleNamespace(clip=0.2), device="cpu")
    common.set_overrides(["agent.algorithm.clip=0.1", "agent.device=cuda:0"], target, types.SimpleNamespace())
    assert target.algorithm.clip == 0.1 and target.device == "cuda:0"
    with pytest.raises(KeyError):
        common.set_overrides(["agent.unknown=1"], target, types.SimpleNamespace())
    for iteration in (0, 500, 1000, 1499):
        (tmp_path / f"model_{iteration}.pt").write_bytes(b"")
    assert [it for it, _ in common.checkpoints(str(tmp_path), every=500, first=500)] == [500, 1000]
    assert [it for it, _ in common.checkpoints(str(tmp_path), every=500)] == [0, 500, 1000]
    (tmp_path / "DONE").write_text("")
    assert [it for it, _ in common.checkpoints(str(tmp_path), every=500)] == [0, 500, 1000, 1499]  # the last one of a finished run
    out = tmp_path / "evaluation.jsonl"
    out.write_text(json.dumps({"it": 500}) + "\n")
    assert common.evaluated(str(out)) == {500} and common.evaluated(str(tmp_path / "missing.jsonl")) == set()


def test_a_continued_run_drops_the_metric_lines_it_trains_again(tmp_path):
    common.drop_metrics_from(str(tmp_path), 3)  # no file yet
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text("".join(json.dumps({"it": it, "Train/mean_reward": float(it)}) + "\n" for it in range(6)))
    common.drop_metrics_from(str(tmp_path), 3)
    assert [json.loads(line)["it"] for line in metrics.read_text().splitlines()] == [0, 1, 2]
    common.drop_metrics_from(str(tmp_path), 3)
    assert len(metrics.read_text().splitlines()) == 3
