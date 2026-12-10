"""FlowRDM as the policy term of the released FPO++ fine-tuning loop (manipulation; paper, Sec. 5.4 and App. F).

``apply_flowrdm.py`` adds two options and five calls of the ``FlowRDM`` object to ``finetune_online_rl.py`` of
amazon-far/fpo-control. With ``--flowrdm_step_size`` set, an iteration of the released loop changes as follows; base
policies, critic network, discount, gradient clipping and optimizer stay the released ones.

    rollout       the sampler starts from ``--flowrdm_noise_scale`` times the released initial noise (``select_action``).
    groups        after the advantages are computed: at the state of every executed chunk that does not end an episode
                  before its last action, eight further chunks are drawn with the sampler of the policy and their
                  sampling trajectories are cached. The reward of the executed chunk is the generalized advantage
                  estimate of its first step, standardized over the iteration and clipped at 3; the other eight receive
                  zero. The direction of the group is ``flowrdm_robot.chunk_direction``, in normalized action units and
                  without rescaling per group (``form_groups``).
    policy loss   the clipped surrogate of FPO++ is removed (``policy_term``). For every minibatch the velocity at one
                  cached point per drawn chunk is regressed toward the cached velocity shifted against ``eta g``
                  (``flowrdm.regression_loss`` without the noise-level weight), and its gradient is added to the actor
                  with the factor 0.2 over the mean squared velocity change that is asked for (``add_gradient``). A
                  held-out tenth of the groups has no policy term, and the first iteration trains only the critic.
    value loss    the marks of steps after an episode end, which the value loss leaves out, are cleared at the start
                  of every iteration (``start_iteration``); the released loop keeps the marks of earlier iterations.

Without the option every call returns what the released code computes, so the same script runs FPO++. The update is
written for the setting of the recipes, which ``require_supported`` checks: one process, no gradient accumulation, the
FPO++ loss mode, a network that predicts the velocity, and chunks that are executed whole.

``FlowRDM.select_action`` and ``sampler_steps`` follow ``select_action`` and ``predict_action_chunk`` of
``src/flow_model.py`` of amazon-far/fpo-control at commit 8f460e4, so that the buffers of the released policy are
filled as the released loop expects.

``FLOWRDM_SOFT_RESET=1`` in the environment makes robosuite keep the compiled simulation between episodes
(``hard_reset=False``): an episode reset then only resets the simulation state and samples the object placement
again, which shortens the rollouts. The switch is applied when this module is imported, so the environment processes
apply it too.
"""

import os

import numpy as np
import torch

import flowrdm
from flowrdm_robot import chunk_direction

SAMPLES = 8          # chunks drawn per state in addition to the executed one
REWARD_CLIP = 3.0    # clip of the standardized advantage
HELD_OUT = 0.1       # share of the groups without a policy term
LOSS_SCALE = 0.2     # the loss is this times the squared error over the mean squared velocity change asked for

if os.environ.get("FLOWRDM_SOFT_RESET", "0") == "1":
    import robosuite

    _make = robosuite.make

    def _make_with_soft_reset(*args, **kwargs):
        kwargs.setdefault("hard_reset", False)
        return _make(*args, **kwargs)

    robosuite.make = _make_with_soft_reset


def velocity(policy, cond, x, t):
    """Velocity of the policy at sampler states ``x`` ``(N, H, D)``, times ``t`` ``(N,)`` and observation embeddings ``cond``."""
    config = policy.config
    embedding = policy.model.diffusion_step_encoder(t.reshape(-1, 1, 1)).reshape(len(x), -1)
    v = config.mlp_output_scale * policy.model(x, embedding, cond)
    if config.transported_clip_value is not None:
        v = v.clamp(-config.transported_clip_value, config.transported_clip_value)
    return v


def sampler_steps(policy, cond, noise):
    """The Euler sampler of the policy from the given initial noise ``(N, H, D)``: for every step the sampler state
    before the step, its velocity, and the state after the step."""
    config = policy.config
    schedule = policy.get_schedule(cond.device)
    x = noise.clone()
    for i in range(config.sampling_steps):
        embedding = policy.model.diffusion_step_encoder(schedule[i].reshape(1)).expand(len(x), -1)
        v = config.mlp_output_scale * policy.model(x, embedding, cond)
        if config.transported_clip_value is not None:
            v = v.clamp(-config.transported_clip_value, config.transported_clip_value)
        before, x = x, x + v * (schedule[i + 1] - schedule[i])
        yield before, v, x


@torch.no_grad()
def sample_chunks(policy, cond, noise):
    """Sample with cached trajectories: the sampler output ``(N, H, D)`` (times ``actor_scale`` it is the normalized
    chunk), the sampler state before every step and its velocity ``(N, S, H, D)``, and the times of the steps ``(S,)``."""
    states, velocities = [], []
    for before, v, x in sampler_steps(policy, cond, noise):
        states.append(before)
        velocities.append(v)
    return x, torch.stack(states, 1), torch.stack(velocities, 1), policy.get_schedule(cond.device)[: policy.config.sampling_steps].clone()


class FlowRDM:
    def __init__(self, step_size, noise_scale, seed, rank, device):
        self.step_size, self.noise_scale, self.device = step_size, float(noise_scale), device
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(12345 + 1000 * int(seed) + int(rank))  # the groups have their own random stream
        self.groups, self.active = None, False

    @property
    def enabled(self):
        return self.step_size is not None

    def require_supported(self, cfg, policy_config, processes):
        """Raise unless the run has the setting that the update is written for (see the module docstring)."""
        if not self.enabled:
            return
        required = {
            "one process": processes == 1,
            "gradient_accumulation_steps 1": cfg.gradient_accumulation_steps == 1,
            "loss_mode fpo": cfg.loss_mode == "fpo",
            "a network that predicts the velocity (flow_network_output_param u)": policy_config.flow_network_output_param == "u",
            "n_action_steps equal to the horizon of the policy": policy_config.n_action_steps == policy_config.horizon,
        }
        missing = [name for name, met in required.items() if not met]
        if missing:
            raise ValueError("--flowrdm_step_size needs " + "; ".join(missing))

    # ---- rollout -----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def select_action(self, policy, obs, sde_sampling):
        """The released ``select_action`` with the sampler started from scaled noise: one action per environment and
        the sampler path of its chunk; a new chunk is sampled for the environments whose buffer is empty."""
        if not self.enabled:
            return policy.select_action(obs, sde_sampling=sde_sampling)
        policy.eval()
        config = policy.config
        need = [env for env in range(policy.num_envs) if len(policy.action_buffers[env]) == 0]
        if need:
            batch = policy.normalize_inputs({key: value[need] for key, value in obs.items()})
            cond = policy.model.encode_observations(batch)
            noise = torch.randn((len(need), config.horizon, policy.model.action_dim), device=cond.device)
            path = [x for _, _, x in sampler_steps(policy, cond, noise if self.noise_scale == 1.0 else self.noise_scale * noise)]
            chunks = policy.unnormalize_outputs({"action": config.actor_scale * path[-1]})["action"][:, : config.n_action_steps]
            path = torch.stack(path, 1)[:, :, : config.n_action_steps]
            for i, env in enumerate(need):
                policy.action_buffers[env].extend(chunks[i])
                policy.mdp_x_t_path_buffers[env].extend(path[i].transpose(0, 1))
        actions = [policy.action_buffers[env].popleft() for env in range(policy.num_envs)]
        paths = [policy.mdp_x_t_path_buffers[env].popleft() for env in range(policy.num_envs)]
        return torch.stack(actions), torch.stack(paths)

    # ---- value loss --------------------------------------------------------------------------------------------------
    def start_iteration(self, invalid_steps):
        if self.enabled:
            invalid_steps.zero_()

    # ---- groups ------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def form_groups(self, policy, obs_images, obs_state, actions, advantages, dones, train_policy):
        """Groups, rewards and directions of one iteration.

        Args:
            obs_images, obs_state: observations of every step of every chunk, ``(N, n_action_steps, ...)``.
            actions: ``(N, n_action_steps, D)`` executed chunks.
            advantages, dones: ``(N, n_action_steps)``.
            train_policy: false in the iterations that train only the critic.
        """
        self.active = False
        if not self.enabled:
            return
        device, config = self.device, policy.config
        embeddings = []
        for start in range(0, len(actions), 1024):  # embedding of the first observation of each chunk
            batch = {key: value[start : start + 1024, 0].to(device) for key, value in obs_images.items()}
            batch["observation.state"] = obs_state[start : start + 1024, 0].to(device)
            embeddings.append(policy.model.encode_observations(policy.normalize_inputs(batch)))
        embeddings = torch.cat(embeddings, 0)
        executed = policy.normalize_targets({"action": actions.to(device)})["action"]
        inside_episode = (dones[:, 1:] == 0).all(dim=1).to(device)
        index = torch.nonzero(inside_episode).squeeze(1)
        index = index[torch.randperm(index.numel(), device=device, generator=self.generator)]
        cond = embeddings[index]
        count, horizon, dim = len(index), config.horizon, policy.model.action_dim
        noise = torch.randn((count * SAMPLES, horizon, dim), device=device, generator=self.generator) * self.noise_scale
        x, states, velocities, times = sample_chunks(policy, cond.repeat_interleave(SAMPLES, 0), noise)
        chunks = (config.actor_scale * x).view(count, SAMPLES, horizon, dim)
        held_out = torch.rand((count,), device=device, generator=self.generator) < HELD_OUT
        rewards = advantages[:, 0].to(device)[index]
        rewards = ((rewards - rewards.mean()) / rewards.std().clamp_min(1e-8)).clamp(-REWARD_CLIP, REWARD_CLIP)
        direction = chunk_direction(executed[index], chunks, rewards) / float(config.actor_scale)  # sampler units
        requested = float((self.step_size * direction).pow(2).mean())
        position = torch.full((len(actions),), -1, dtype=torch.long)
        position[index.cpu()] = torch.arange(count)
        self.groups = {
            "cond": cond, "direction": direction, "keep": ~held_out, "position": position, "times": times,
            "states": states.view(count, SAMPLES, *states.shape[1:]), "velocities": velocities.view(count, SAMPLES, *velocities.shape[1:]),
            "scale": LOSS_SCALE / max(requested, 1e-20),
        }
        self.active = bool(train_policy)
        print(f"[flowrdm] groups {count} | direction rms {float(direction.pow(2).mean().sqrt()) * float(config.actor_scale):.5f} | "
              f"loss scale {self.groups['scale']:.5f} | policy term {'on' if self.active else 'off'}", flush=True)

    # ---- policy term -------------------------------------------------------------------------------------------------
    def policy_term(self, released_loss):
        """The policy term of the released loss: the clipped surrogate of FPO++, or nothing under FlowRDM."""
        return 0.0 * released_loss if self.active else released_loss

    def add_gradient(self, policy, minibatch):
        """Add the gradient of the FlowRDM regression for the chunks of a minibatch to the gradients of the policy."""
        if not self.active:
            return
        groups = self.groups
        chosen = groups["position"][torch.from_numpy(np.asarray(minibatch))]
        chosen = chosen[chosen >= 0].to(self.device)
        if chosen.numel() == 0:
            return
        states, velocities = groups["states"][chosen], groups["velocities"][chosen]
        count, shape = chosen.numel(), states.shape[3:]
        step = torch.randint(0, states.shape[2], (count, SAMPLES), device=self.device, generator=self.generator)
        group = torch.arange(count, device=self.device).unsqueeze(1).expand(count, SAMPLES)
        sample = torch.arange(SAMPLES, device=self.device).unsqueeze(0).expand(count, SAMPLES)
        x = states[group, sample, step].reshape(count * SAMPLES, *shape)
        old_velocity = velocities[group, sample, step].reshape(count * SAMPLES, *shape)
        t = groups["times"][step].reshape(count * SAMPLES)
        direction = groups["direction"][chosen].repeat_interleave(SAMPLES, 0)
        prediction = velocity(policy, groups["cond"][chosen].repeat_interleave(SAMPLES, 0), x, t)
        per_chunk = flowrdm.regression_loss(prediction, old_velocity, direction, t, step_size=self.step_size, time_weight=False)
        keep = groups["keep"][chosen].float().repeat_interleave(SAMPLES, 0)
        loss = (keep * per_chunk).sum() / keep.sum().clamp_min(1.0)
        parameters = [p for p in policy.parameters() if p.requires_grad]
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        for parameter, gradient in zip(parameters, gradients):
            if gradient is not None:
                scaled = groups["scale"] * gradient
                parameter.grad = scaled if parameter.grad is None else parameter.grad + scaled
