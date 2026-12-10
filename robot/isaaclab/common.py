"""Shared by the Isaac Lab scripts of this folder: configuration overrides, the per-iteration log, a run trained over
several jobs, and the evaluation of motion tracking on uniform start phases.

Nothing here imports Isaac Lab at module level, so the scripts import it after the simulation app has started.
``refresh_relative_targets`` repeats the target computation of ``MotionCommand._update_command`` of
HybridRobotics/whole_body_tracking (MIT licence).
"""

import ast
import json
import os
import re
import time

import torch


class JobEnd(Exception):
    """Raised from the logging hook when a job stops before the last iteration; the state has been written."""


def literal(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return {"true": True, "false": False}.get(text.lower(), text)


def config_overrides(arguments):
    """``agent.a.b=value`` and ``env.a.b=value`` arguments as two nested dictionaries."""
    found = {"agent": {}, "env": {}}
    for argument in arguments:
        name, separator, value = argument.partition("=")
        scope, _, path = name.partition(".")
        if not separator or argument.startswith("-") or scope not in found or not path:
            continue
        node = found[scope]
        *parents, leaf = path.split(".")
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = literal(value)
    return found["agent"], found["env"]


def set_overrides(arguments, agent_cfg, env_cfg):
    """Set ``agent.a.b=value`` and ``env.a.b=value`` arguments attribute by attribute. A field without a default, such
    as the motion file, is set like any other."""
    targets = {"agent": agent_cfg, "env": env_cfg}
    for argument in arguments:
        name, separator, value = argument.partition("=")
        scope, _, path = name.partition(".")
        if not separator or argument.startswith("-") or scope not in targets or not path:
            continue
        node = targets[scope]
        *parents, leaf = path.split(".")
        for parent in parents:
            node = node[parent] if isinstance(node, dict) else getattr(node, parent)
        if isinstance(node, dict):
            node[leaf] = literal(value)
        elif hasattr(node, leaf):
            setattr(node, leaf, literal(value))
        else:
            raise KeyError(f"unknown configuration field: {name}")


def jsonl_writer(run_dir, start_time):
    """A TensorBoard writer that also writes the scalars of every iteration as one line of ``metrics.jsonl``."""
    from torch.utils.tensorboard import SummaryWriter

    class Writer(SummaryWriter):
        def __init__(self):
            super().__init__(log_dir=os.path.join(run_dir, "tb"), flush_secs=10)
            self.step, self.row = None, {}

        def flush_row(self):
            if self.step is not None and self.row:
                with open(os.path.join(run_dir, "metrics.jsonl"), "a") as f:
                    f.write(json.dumps({"it": self.step, "wall": round(time.time() - start_time, 1), **self.row}) + "\n")
            self.row = {}

        def add_scalar(self, tag, scalar_value, global_step=None, *a, **k):
            super().add_scalar(tag, scalar_value, global_step, *a, **k)
            if tag.endswith("/time") or tag.startswith("PostEval_"):  # not per-iteration series
                return
            if global_step != self.step:
                self.flush_row()
                self.step = global_step
            try:
                self.row[tag] = float(scalar_value)
            except (TypeError, ValueError):
                pass

        def close(self):
            self.flush_row()
            self.step = None
            super().close()

    return Writer()


# ---- the motion command of the tracking task -------------------------------------------------------------------------

def motion_command(env):
    """The motion command of ``Tracking-Flat-G1-v0``; ``None`` on other tasks."""
    manager = getattr(env.unwrapped, "command_manager", None)
    if manager is None or "motion" not in getattr(manager, "active_terms", []):
        return None
    return manager.get_term("motion")


def refresh_relative_targets(command):
    """Recompute the body targets relative to the robot for the current phases of the motion.

    The task computes them at the end of a step. After a reset from outside a step (``env.reset()``) they still belong
    to the previous phases, and the end-effector height termination of the first step compares them with the robot.
    """
    from isaaclab.utils.math import quat_apply, quat_inv, quat_mul, yaw_quat

    bodies = len(command.cfg.body_names)
    anchor_pos = command.anchor_pos_w[:, None, :].repeat(1, bodies, 1)
    anchor_quat = command.anchor_quat_w[:, None, :].repeat(1, bodies, 1)
    robot_anchor_pos = command.robot_anchor_pos_w[:, None, :].repeat(1, bodies, 1)
    robot_anchor_quat = command.robot_anchor_quat_w[:, None, :].repeat(1, bodies, 1)
    delta_pos = robot_anchor_pos
    delta_pos[..., 2] = anchor_pos[..., 2]
    delta_ori = yaw_quat(quat_mul(robot_anchor_quat, quat_inv(anchor_quat)))
    command.body_quat_relative_w = quat_mul(delta_ori, command.body_quat_w)
    command.body_pos_relative_w = delta_pos + quat_apply(delta_ori, command.body_pos_w - anchor_pos)


# ---- a run trained over several jobs ---------------------------------------------------------------------------------

def save_state(runner, env, path):
    """The training state after the current iteration: what a later job needs to continue the run."""
    algorithm, command = runner.alg, motion_command(env)
    ema = getattr(algorithm, "ema", None)
    state = {
        "iteration": runner.current_learning_iteration,
        "policy": algorithm.policy.state_dict(),  # the network that is being trained, not the averaged actor of a checkpoint
        "optimizer": algorithm.optimizer.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "obs_norm": runner.obs_normalizer.state_dict() if runner.empirical_normalization else None,
        "privileged_obs_norm": runner.privileged_obs_normalizer.state_dict() if runner.empirical_normalization else None,
        "algorithm": {"class": type(algorithm).__name__, "learning_rate": algorithm.learning_rate,
                      "tot_timesteps": getattr(algorithm, "tot_timesteps", None),
                      "update_counter": getattr(algorithm, "update_counter", None), "step_size": getattr(algorithm, "step_size", None)},
        "runner": {"tot_timesteps": runner.tot_timesteps, "tot_time": runner.tot_time, "num_envs": int(env.num_envs)},
        "env": {"common_step_counter": getattr(env.unwrapped, "common_step_counter", None),
                "bin_failed_count": None if command is None else command.bin_failed_count.detach().clone()},
    }
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_state(runner, env, path):
    """Restores what ``save_state`` wrote and returns the iteration at which training continues."""
    algorithm, command = runner.alg, motion_command(env)
    state = torch.load(path, map_location=runner.device, weights_only=False)
    if state["algorithm"]["class"] != type(algorithm).__name__:
        raise SystemExit(f"{path} was written by {state['algorithm']['class']}, this job runs {type(algorithm).__name__}")
    if state["runner"]["num_envs"] != int(env.num_envs):
        raise SystemExit(f"{path} was written with {state['runner']['num_envs']} environments, this job has {env.num_envs}")
    algorithm.policy.load_state_dict(state["policy"])
    algorithm.optimizer.load_state_dict(state["optimizer"])
    if getattr(algorithm, "ema", None) is not None and state["ema"] is not None:
        algorithm.ema.load_state_dict(state["ema"])
    if runner.empirical_normalization:
        runner.obs_normalizer.load_state_dict(state["obs_norm"])
        runner.privileged_obs_normalizer.load_state_dict(state["privileged_obs_norm"])
    algorithm.learning_rate = state["algorithm"]["learning_rate"]
    for group in algorithm.optimizer.param_groups:
        group["lr"] = algorithm.learning_rate
    for name in ("tot_timesteps", "update_counter", "step_size"):
        if state["algorithm"][name] is not None and hasattr(algorithm, name):
            setattr(algorithm, name, state["algorithm"][name])
    runner.tot_timesteps, runner.tot_time = state["runner"]["tot_timesteps"], state["runner"]["tot_time"]
    if state["env"]["common_step_counter"] is not None and hasattr(env.unwrapped, "common_step_counter"):
        env.unwrapped.common_step_counter = state["env"]["common_step_counter"]
    if command is not None and state["env"]["bin_failed_count"] is not None:
        command.bin_failed_count[:] = state["env"]["bin_failed_count"].to(command.bin_failed_count.device)
    runner.current_learning_iteration = state["iteration"] + 1
    return state["iteration"] + 1


def restart_episodes(env):
    """Start of a continued job on the tracking task: the environments are reset once more, so that the start phases
    are drawn from the restored sampler statistics, and the relative body targets are recomputed for these phases."""
    command = motion_command(env)
    if command is None:
        return
    command._current_bin_failed.zero_()
    env.reset()
    refresh_relative_targets(command)
    command._current_bin_failed.zero_()


def drop_metrics_from(run_dir, first):
    """Remove the lines of ``metrics.jsonl`` from iteration ``first`` on. A job that ended between two writes of the
    training state leaves lines of iterations that the continued job trains again."""
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return
    with open(path) as f:
        lines = f.readlines()
    kept = [line for line in lines if json.loads(line)["it"] < first]
    if len(kept) < len(lines):
        with open(path + ".tmp", "w") as f:
            f.writelines(kept)
        os.replace(path + ".tmp", path)


def keep_state_while_learning(runner, env, *, run_dir, total, state_every, deadline):
    """Wrap ``runner.log``, which the training loop calls once per iteration after the update and before the checkpoint:
    write the training state every ``state_every`` iterations and at the last one, and end the job with ``JobEnd``
    once ``deadline`` (epoch seconds, 0: never) has passed."""
    state_path = os.path.join(run_dir, "resume_state.pt")
    log = runner.log

    def log_and_keep_state(*a, **k):
        log(*a, **k)
        iteration = runner.current_learning_iteration
        last = iteration + 1 >= total
        late = deadline > 0 and time.time() > deadline
        # the loop saves model_<iteration>.pt right after this call at multiples of save_interval: stop one iteration later
        stop = late and not last and iteration % runner.save_interval != 0
        if (iteration + 1) % max(1, state_every) == 0 or last or stop:
            save_state(runner, env, state_path)
        if stop:
            raise JobEnd(iteration)

    runner.log = log_and_keep_state


# ---- evaluation ------------------------------------------------------------------------------------------------------

def checkpoints(directory, *, every, first=0):
    """``(iteration, path)`` of the saved checkpoints from iteration ``first`` on at multiples of ``every``, and of the
    last one of a run that ``train.py`` has finished."""
    saved = sorted(int(m.group(1)) for m in (re.fullmatch(r"model_(\d+)\.pt", name) for name in os.listdir(directory)) if m)
    final = saved[-1] if saved and os.path.exists(os.path.join(directory, "DONE")) else None
    return [(it, os.path.join(directory, f"model_{it}.pt")) for it in saved
            if it >= first and (it % every == 0 or it == final)]


def evaluated(path):
    """The iterations that already have a line in an output file."""
    done = set()
    if path and os.path.exists(path):
        for line in open(path):
            try:
                done.add(int(json.loads(line)["it"]))
            except (ValueError, KeyError):
                pass
    return done


def first_episodes(env, act, device):
    """The episode loop of the released evaluation: reset, then step until every environment has finished an episode."""
    obs, _ = env.reset()
    obs = obs.to(device)
    limit = env.max_episode_length if hasattr(env, "max_episode_length") else 1000
    length = torch.zeros(env.num_envs, device=device)
    finished = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    while not finished.all():
        with torch.no_grad():
            actions = act(obs)
        obs, _, dones, _ = env.step(actions.to(env.device))
        obs = obs.to(device)
        length += 1
        ended = (dones.to(device) > 0) | (length >= limit)
        if ended.any():
            finished |= ended
            length[ended] = 0


def uniform_start_episodes(env, act, device, seed):
    """One episode per environment of the tracking task from start phases drawn uniformly over the motion.

    The failure statistics of the task's start-phase sampler are set to zero, so the phases are uniform, and torch is
    seeded before the reset, so every checkpoint of every method starts from the same phases. The relative body
    targets are recomputed for these phases. The observation noise and the pushes of the task stay on.

    Args:
        act: ``act(observations)`` returning the actions of the evaluated policy.

    Returns:
        mean and standard deviation of the episode return, mean episode length, share of episodes that reach the time
        limit, the number of episodes, and the mean start phase (the same number for every checkpoint and method).
    """
    command = motion_command(env)
    command.bin_failed_count.zero_()
    command._current_bin_failed.zero_()
    torch.manual_seed(seed)
    obs, _ = env.reset()
    refresh_relative_targets(command)
    obs = obs.to(device)
    start_phase = command.time_steps.float().mean().item()
    count = env.num_envs
    limit = env.max_episode_length if hasattr(env, "max_episode_length") else 1000
    running_return, running_length = torch.zeros(count, device=device), torch.zeros(count, device=device)
    episode_return, episode_length = torch.zeros(count, device=device), torch.zeros(count, device=device)
    finished = torch.zeros(count, dtype=torch.bool, device=device)
    while not finished.all():
        with torch.no_grad():
            actions = act(obs)
        obs, rewards, dones, _ = env.step(actions.to(env.device))
        obs = obs.to(device)
        active = ~finished
        running_return[active] += rewards.to(device)[active]
        running_length[active] += 1
        ended = ((dones.to(device) > 0) | (running_length >= limit)) & active
        if ended.any():
            episode_return[ended], episode_length[ended] = running_return[ended], running_length[ended]
            finished |= ended
    return {"mean_return": episode_return.mean().item(), "std_return": episode_return.std(unbiased=False).item(),
            "mean_length": episode_length.mean().item(), "share_full_length": (episode_length >= limit).float().mean().item(),
            "episodes": count, "mean_start_phase": start_phase}
