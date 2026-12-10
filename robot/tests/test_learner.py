"""``isaaclab/flowrdm_algorithm.FlowRDM``, the learner of the tracking recipe, at toy size on a CPU.

The released learner, flow policy and rollout storage need Isaac Lab. The stand-ins below have the attributes that
``FlowRDM.update`` reads, and the task has one step: reward ``-|a - target(s)|^2``.
"""

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

import flowrdm_robot

ISAACLAB = Path(__file__).resolve().parents[1] / "isaaclab"
OBS, ACTIONS = 3, 2


class ReleasedLearner:
    """Stand-in for ``isaaclab_fpo.algorithms.FPO``: the settings and the optimizer of the released learner."""

    def __init__(self, policy, cfg, device="cpu", multi_gpu_cfg=None):
        self.policy, self.device, self.storage = policy, device, None
        self.gamma, self.lam = 0.99, 0.95
        self.num_learning_epochs, self.num_mini_batches = 4, 4
        self.value_loss_coef, self.use_clipped_value_loss, self.clip_param, self.max_grad_norm = 1.0, True, 0.2, 1.0
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["learning_rate"])
        self.update_counter = self.tot_timesteps = 0


class Policy(nn.Module):
    """Stand-in for the released flow policy: a velocity network on (observation, time embedding, sampler state) and a critic."""

    sampling_steps, num_actions, actor_scale, mlp_output_scale = 6, ACTIONS, 1.0, 1.0

    def __init__(self, action_perturb_std):
        super().__init__()
        self.action_perturb_std = action_perturb_std
        self.actor = nn.Sequential(nn.Linear(OBS + 3 + ACTIONS, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, ACTIONS))
        self.critic = nn.Sequential(nn.Linear(OBS, 64), nn.SiLU(), nn.Linear(64, 1))

    def _embed_timestep(self, t):
        return torch.cat([t, torch.sin(4.0 * t), torch.cos(4.0 * t)], dim=-1)

    def evaluate(self, obs):
        return self.critic(obs)


class Storage:
    privileged_observations = None

    def __init__(self, **tensors):
        self.__dict__.update(tensors)
        self.cleared = False

    def clear(self):
        self.cleared = True


@pytest.fixture()
def algorithm(monkeypatch):
    """``flowrdm_algorithm`` imported with the stand-in for the released learner."""
    package, algorithms = types.ModuleType("isaaclab_fpo"), types.ModuleType("isaaclab_fpo.algorithms")
    algorithms.FPO, package.algorithms = ReleasedLearner, algorithms
    monkeypatch.setitem(sys.modules, "isaaclab_fpo", package)
    monkeypatch.setitem(sys.modules, "isaaclab_fpo.algorithms", algorithms)
    monkeypatch.syspath_prepend(str(ISAACLAB))
    sys.modules.pop("flowrdm_algorithm", None)
    yield importlib.import_module("flowrdm_algorithm")
    sys.modules.pop("flowrdm_algorithm", None)


def collect(learner, target_map, steps, envs, episode_ends=1.0):
    """A rollout of the one-step task in the form of the released storage; returns the mean reward."""
    policy = learner.policy
    obs = torch.randn(steps * envs, OBS)
    with torch.no_grad():
        action, _, _ = flowrdm_robot.sample_with_cached_step(learner._velocity_at(obs), torch.randn(steps * envs, ACTIONS),
                                                             policy.sampling_steps)
        action = policy.actor_scale * action + policy.action_perturb_std * torch.randn_like(action)
        reward = -(action - obs @ target_map.T).pow(2).sum(1, keepdim=True)
        value = policy.evaluate(obs)
    advantage = reward - value
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)  # standardized over the rollout, as released
    shape = (steps, envs)
    learner.storage = Storage(observations=obs.view(*shape, OBS), actions=action.view(*shape, ACTIONS), values=value.view(*shape, 1),
                              returns=reward.view(*shape, 1), advantages=advantage.view(*shape, 1),
                              dones=(torch.rand(*shape, 1) < episode_ends).float())
    return float(reward.mean())


def test_the_learner_improves_a_policy_trained_from_scratch_on_a_one_step_task(algorithm):
    torch.manual_seed(0)
    target_map = torch.randn(ACTIONS, OBS)
    settings = algorithm.FlowRDMCfg(spread_coefficient=0.5, reward_clip=3.0, shift_target=0.2, held_out_states=64)
    learner = algorithm.FlowRDM(Policy(action_perturb_std=0.05), {"learning_rate": 1e-3}, flowrdm=settings)
    mean_rewards, step_sizes = [], []
    for _ in range(60):
        mean_rewards.append(collect(learner, target_map, steps=2, envs=256))
        result = learner.update()
        assert learner.storage.cleared
        step_sizes.append(result["metrics"]["flowrdm_step_size"])
    assert sum(mean_rewards[-3:]) / 3 > 0.1 * sum(mean_rewards[:3]) / 3  # rewards are negative: the squared error falls tenfold
    metrics = result["metrics"]
    assert set(metrics) >= {"flowrdm_step_size", "flowrdm_shift_ratio", "flowrdm_spread", "flowrdm_requested_rms",
                            "flowrdm_realized_rms", "flowrdm_fit", "flowrdm_reward_clipped"}
    assert all(torch.isfinite(torch.tensor(float(value))) for value in [*metrics.values(), result["surrogate_loss"], result["value_loss"]])
    assert 0.0 < metrics["flowrdm_fit"] < 1.0  # share of the requested change that the last minibatch has not fitted
    assert step_sizes[0] == 1.0 and len(set(step_sizes)) > 1 and all(0.03 <= eta <= 30.0 for eta in step_sizes)
    assert learner.update_counter == 60


def advantage_estimate(delta, dones, gamma, trace):
    """Generalized advantage estimate from the TD errors: ``A_t = delta_t + gamma trace (1 - done_t) A_{t+1}``."""
    out, running = torch.zeros_like(delta), torch.zeros_like(delta[0])
    for t in reversed(range(len(delta))):
        running = delta[t] + gamma * trace * (1.0 - dones[t]) * running
        out[t] = running
    return out


def test_the_reward_trace_of_the_learner_recomputes_the_advantages(algorithm):
    """``reward_trace`` gives the update of a storage whose advantages were estimated with that trace."""
    generator = torch.Generator().manual_seed(1)
    steps, envs = 8, 64
    observations = torch.randn(steps, envs, OBS, generator=generator)
    actions = torch.randn(steps, envs, ACTIONS, generator=generator)
    values = torch.randn(steps, envs, 1, generator=generator)
    delta = torch.randn(steps, envs, 1, generator=generator)
    dones = (torch.rand(steps, envs, 1, generator=generator) < 0.2).float()

    def trained_actor(reward_trace, stored_advantages):
        torch.manual_seed(0)
        settings = algorithm.FlowRDMCfg(spread_coefficient=0.0625, reward_clip=1.0, reward_trace=reward_trace, shift_target=0.06,
                                        held_out_states=64)
        learner = algorithm.FlowRDM(Policy(action_perturb_std=0.1), {"learning_rate": 1e-3}, flowrdm=settings)
        stored = (stored_advantages - stored_advantages.mean()) / (stored_advantages.std() + 1e-8)
        learner.storage = Storage(observations=observations, actions=actions, values=values, advantages=stored, dones=dones,
                                  returns=values + advantage_estimate(delta, dones, learner.gamma, learner.lam))
        learner.update()
        return torch.cat([p.detach().flatten() for p in learner.policy.actor.parameters()])

    released = advantage_estimate(delta, dones, 0.99, 0.95)  # the trace of the stand-in learner
    shorter = advantage_estimate(delta, dones, 0.99, 0.9)
    with_trace = trained_actor(0.9, released)
    torch.testing.assert_close(with_trace, trained_actor(None, shorter), atol=1e-4, rtol=0)
    assert float((with_trace - trained_actor(None, released)).abs().max()) > 1e-3
