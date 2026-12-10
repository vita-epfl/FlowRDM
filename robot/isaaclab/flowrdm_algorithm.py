"""FlowRDM as the policy update of the released FPO++ learner (Isaac Lab motion tracking).

``FlowRDM`` subclasses ``isaaclab_fpo.algorithms.FPO`` of amazon-far/fpo-control and overrides ``update``. The rollout,
the generalized advantage estimate, the value loss, the optimizer, the EMA and the checkpoint format stay the released
ones. One update (paper, App. F, "Humanoid motion tracking"):

    1. Groups. At every stored state the policy that collected the rollout draws ``samples`` actions from new noise.
       One step of each sampling trajectory, drawn uniformly, is cached with its velocity.
    2. Directions. The reward of a state is the advantage estimate of its executed action, standardized over the
       iteration and clipped at ``reward_clip``. Every sample gets the two terms of ``flowrdm_robot.held_out_parts``
       (their sum is ``held_out_directions``) in action units; the directions are not rescaled per group.
    3. Targets. The velocity at the cached step is regressed toward ``v_old - eta g - (1 - t) J eta g``
       (``flowrdm_robot.trajectory_correction``), with the squared error divided per action dimension by the mean
       squared change that is asked for. The value loss is added as released.
    4. Step size. ``held_out_states`` states carry no policy loss. After the update their samples are drawn again
       with the same noise, and ``eta`` follows ``flowrdm_robot.adapt_step_size`` so that their root-mean-square
       change approaches ``shift_target`` times the spread of the samples.
"""

from __future__ import annotations

import dataclasses

import torch
from isaaclab_fpo.algorithms import FPO

from flowrdm_robot import (adapt_step_size, advantage_with_trace, held_out_parts, sample_with_cached_step, scaled_regression_loss,
                           trajectory_correction)


@dataclasses.dataclass
class FlowRDMCfg:
    samples: int = 8                   # actions drawn per state in addition to the executed one
    step_size: float = 1.0             # eta of the first iteration
    spread_coefficient: float = 0.5    # coefficient of the second term of the direction (the tracking recipe sets 1/16)
    reward_clip: float = 3.0           # clip of the standardized advantage (the tracking recipe sets 1)
    reward_trace: float | None = None  # lambda of the advantage used as the reward; None: the learner's (tracking: 0.9)
    shift_target: float = 0.03         # change at the held-out states over the spread of the samples (the tracking recipe sets 0.06)
    held_out_states: int = 2048


class FlowRDM(FPO):
    def __init__(self, policy, cfg, device="cpu", multi_gpu_cfg=None, flowrdm: FlowRDMCfg | None = None):
        super().__init__(policy, cfg, device=device, multi_gpu_cfg=multi_gpu_cfg)
        self.flowrdm = flowrdm or FlowRDMCfg()
        self.step_size = float(self.flowrdm.step_size)

    def _velocity(self, obs, x, t):
        """Velocity of the policy at sampler states ``x`` ``(R, A)`` and times ``t`` ``(R,)``."""
        policy = self.policy
        return policy.mlp_output_scale * policy.actor(torch.cat([obs, policy._embed_timestep(t.unsqueeze(-1)), x], dim=-1))

    def _velocity_at(self, obs):
        """``velocity(x, t)`` at one time for all rows, the form of the released sampler."""
        policy = self.policy

        def velocity(x, t):
            embedding = policy._embed_timestep(t.reshape(1, 1)).expand(obs.shape[0], -1)
            return policy.mlp_output_scale * policy.actor(torch.cat([obs, embedding, x], dim=-1))

        return velocity

    def update(self, obs_normalizer=None, privileged_obs_normalizer=None):
        storage, policy, cfg = self.storage, self.policy, self.flowrdm
        K, S, A = cfg.samples, policy.sampling_steps, policy.num_actions
        obs = storage.observations.flatten(0, 1)
        critic_obs = storage.privileged_observations.flatten(0, 1) if storage.privileged_observations is not None else obs
        actions = storage.actions.flatten(0, 1)
        values = storage.values.flatten(0, 1)
        returns = storage.returns.flatten(0, 1)
        advantages = storage.advantages.flatten(0, 1).squeeze(-1)  # standardized over the rollout by the released learner
        N = obs.shape[0]
        scale = float(policy.actor_scale)  # action = scale * sampler output
        if cfg.reward_trace is not None:
            with torch.no_grad():
                advantages = advantage_with_trace(storage.returns, storage.values, storage.dones, float(self.gamma), float(self.lam),
                                                  float(cfg.reward_trace)).flatten(0, 1).squeeze(-1)
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 1. groups: K samples per state from the policy that collected the rollout, one cached step per sample
        policy.eval()
        noise = torch.randn(N, K, A, device=self.device)
        step_index = torch.randint(0, S, (N, K), device=self.device)
        samples = torch.empty(N, K, A, device=self.device)
        states = torch.empty(N, K, A, device=self.device)
        old_velocity = torch.empty(N, K, A, device=self.device)
        rows = max(1, 400_000 // K)
        for lo in range(0, N, rows):
            hi = min(N, lo + rows)
            o = obs[lo:hi].repeat_interleave(K, 0)
            x, s, v = sample_with_cached_step(self._velocity_at(o), noise[lo:hi].reshape(-1, A), S, step_index[lo:hi].reshape(-1))
            samples[lo:hi], states[lo:hi], old_velocity[lo:hi] = x.view(-1, K, A), s.view(-1, K, A), v.view(-1, K, A)
        policy.train()

        # 2. directions, in action units; the groups are formed from samples with the action perturbation of the rollout
        with torch.no_grad():
            rewards = advantages.clamp(-cfg.reward_clip, cfg.reward_clip)
            sampled_actions = scale * samples
            perturbation = float(policy.action_perturb_std)
            group_points = sampled_actions + perturbation * torch.randn_like(sampled_actions) if perturbation > 0 else sampled_actions
            mean_part, spread_part = held_out_parts(actions, sampled_actions, rewards, group_points)
            requested = self.step_size * mean_part + (self.step_size * cfg.spread_coefficient) * spread_part  # eta g
            shift = requested / scale  # sampler units
            times = torch.linspace(1.0, 0.0, S + 1, device=self.device)[step_index]

        # 3. velocity targets with the trajectory correction
        correction = torch.empty_like(shift)
        for lo in range(0, N, rows):
            hi = min(N, lo + rows)
            o = obs[lo:hi].repeat_interleave(K, 0)
            t = times[lo:hi].reshape(-1)
            correction[lo:hi] = trajectory_correction(lambda x: self._velocity(o, x, t), states[lo:hi].reshape(-1, A), t,
                                                      shift[lo:hi].reshape(-1, A)).view(-1, K, A)
        shift = shift + correction
        with torch.no_grad():
            target = old_velocity - shift
            loss_scale = shift.pow(2).mean((0, 1)).clamp_min(1e-12)
            held_out = torch.randperm(N, device=self.device)[: max(1, min(cfg.held_out_states, N // 2))]
            row_weight = torch.ones(N, device=self.device)
            row_weight[held_out] = 0.0

        # regression and the released value loss
        epochs, batches = self.num_learning_epochs, self.num_mini_batches
        batch = N // batches
        permutation = torch.randperm(batches * batch, device=self.device)  # one partition for all epochs, as released
        mean_policy_loss = mean_value_loss = policy_loss_value = 0.0
        grad_norms = []
        for _ in range(epochs):
            for i in range(batches):
                idx = permutation[i * batch : (i + 1) * batch]
                o = obs[idx].repeat_interleave(K, 0)
                velocity = self._velocity(o, states[idx].reshape(-1, A), times[idx].reshape(-1))
                weights = row_weight[idx].repeat_interleave(K, 0).unsqueeze(-1)
                policy_loss = scaled_regression_loss(velocity, target[idx].reshape(-1, A), loss_scale, weights)
                value = policy.evaluate(critic_obs[idx])
                if self.use_clipped_value_loss:
                    clipped = values[idx] + (value - values[idx]).clamp(-self.clip_param, self.clip_param)
                    value_loss = torch.max((value - returns[idx]).pow(2), (clipped - returns[idx]).pow(2)).mean()
                else:
                    value_loss = (returns[idx] - value).pow(2).mean()
                loss = policy_loss + self.value_loss_coef * value_loss
                self.optimizer.zero_grad()
                loss.backward()
                grad_norms.append(torch.nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm).item())
                self.optimizer.step()
                policy_loss_value = policy_loss.item()
                mean_policy_loss += policy_loss_value
                mean_value_loss += value_loss.item()
        updates = epochs * batches

        # 4. step size from the change of the held-out samples: same noise, policy after the update
        with torch.no_grad():
            policy.eval()
            o = obs[held_out].repeat_interleave(K, 0)
            new_samples, _, _ = sample_with_cached_step(self._velocity_at(o), noise[held_out].reshape(-1, A), S)
            policy.train()
            moved = (new_samples.view(-1, K, A) - samples[held_out]) * scale
            spread = samples[held_out].std(dim=1).mean().item() * scale
            realized = moved.pow(2).mean().sqrt().item()
            shift_ratio = realized / max(spread, 1e-8)
            step_size_used = self.step_size
            self.step_size = adapt_step_size(self.step_size, shift_ratio, cfg.shift_target)

        storage.clear()
        self.update_counter += 1
        self.tot_timesteps += 1
        metrics = {
            "flowrdm_step_size": step_size_used,
            "flowrdm_shift_ratio": shift_ratio,  # change of the held-out samples over their spread
            "flowrdm_spread": spread,  # standard deviation over the samples of a state, mean over the held-out states and dimensions
            "flowrdm_requested_rms": requested.pow(2).mean().sqrt().item(),  # eta g, action units
            "flowrdm_realized_rms": realized,
            "flowrdm_fit": policy_loss_value,  # scaled regression loss of the last minibatch (1 = nothing fitted)
            "flowrdm_reward_clipped": (advantages.abs() > cfg.reward_clip).float().mean().item(),
            "mean_grad_norm_before_clip": sum(grad_norms) / len(grad_norms),
        }
        return {"surrogate_loss": mean_policy_loss / updates, "value_loss": mean_value_loss / updates, "metrics": metrics}
