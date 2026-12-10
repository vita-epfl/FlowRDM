# Adapted from isaaclab_fpo/scripts/train.py of amazon-far/fpo-control at commit 8f460e4, which is adapted from Isaac Lab:
# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate the saved checkpoints of a flow-policy run (FPO++ or FlowRDM; the update does not change the network).

    python evaluate.py --task <task> --headless --ckpt_dir <run_dir> --out <file.jsonl> --protocol released --every 100
    python evaluate.py --task Tracking-Flat-G1-v0 --headless --ckpt_dir <run_dir> --out <file.jsonl> \
        --protocol uniform_start --every 500 env.commands.motion.motion_file=<file.npz>

Both protocols run one episode in each of the 4,096 environments with the sampler started from zero noise and without
the action perturbation of the rollout.

    released        ``OnPolicyRunner.evaluate_checkpoint`` of ``isaaclab_fpo``, the function that the released training
                    script runs on saved checkpoints; all checkpoints in one process.
    uniform_start   ``common.uniform_start_episodes``: start phases drawn uniformly over the motion with a fixed seed,
                    the same for every checkpoint and method. The motion tracking results. One checkpoint per call:
                    the first one without a line in ``--out``. Before the pass the released evaluation of the
                    checkpoint runs twice.

A checkpoint that already has a line in ``--out`` is skipped.
"""

import argparse
import os
import sys

import viser  # noqa: F401  (imported before Isaac Sim, as in the released script)

from isaaclab.app import AppLauncher

from isaaclab_fpo import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate checkpoints of a flow policy.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--ckpt_dir", type=str, required=True, help="Directory with model_<iteration>.pt.")
parser.add_argument("--out", type=str, required=True, help="Output file, one JSON line per checkpoint.")
parser.add_argument("--protocol", choices=["released", "uniform_start"], default="released")
parser.add_argument("--every", type=int, default=100, help="Evaluate the checkpoints at multiples of this iteration count.")
parser.add_argument("--first", type=int, default=0, help="Skip the checkpoints before this iteration.")
cli_args.add_fpo_args(parser)
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()
if args.resume or args.load_run or args.checkpoint or args.logger is not None:
    parser.error("the checkpoints are read from --ckpt_dir; --resume, --load_run, --checkpoint and --logger are not used")
if not os.path.isdir(args.ckpt_dir):
    parser.error(f"--ckpt_dir {args.ckpt_dir} is not a directory")
sys.argv = [sys.argv[0]] + overrides
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaaclab_fpo.patches import apply_isaaclab_patches

apply_isaaclab_patches()

import json
import tempfile
import time

import gymnasium as gym
import torch

from isaaclab_fpo.runners import OnPolicyRunner

from isaaclab_fpo import FpoRslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401

try:
    import whole_body_tracking  # noqa: F401  (registers the tracking task)
except ImportError:
    pass
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def released(runner, path, iteration):
    """``evaluate_checkpoint`` loads without a device map, so the checkpoint is saved again on this device first."""
    with tempfile.TemporaryDirectory() as scratch:
        local = os.path.join(scratch, "model.pt")
        torch.save(torch.load(path, map_location=runner.device, weights_only=False), local)
        result = runner.evaluate_checkpoint(local, iteration)
    if result is None:
        return None
    return {f"{mode}/{name}": float(value) for mode, values in result.items() for name, value in values.items()}


def uniform_start(runner, env, path, iteration, seed):
    for _ in range(2):
        released(runner, path, iteration)
    policy = runner.alg.policy
    loaded = torch.load(path, map_location=runner.device, weights_only=False)
    policy.load_state_dict(loaded["model_state_dict"])
    if runner.empirical_normalization and "obs_norm_state_dict" in loaded:
        runner.obs_normalizer.load_state_dict(loaded["obs_norm_state_dict"])
        runner.privileged_obs_normalizer.load_state_dict(loaded["privileged_obs_norm_state_dict"])
    runner.eval_mode()

    def act(obs):
        obs = runner.obs_normalizer(obs) if runner.empirical_normalization else obs
        return policy.act_inference(obs, eval_mode="zero", eval_fixed_seed=12345)

    return common.uniform_start_episodes(env, act, runner.device, seed)


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    agent_cfg = cli_args.parse_fpo_cfg(args.task, args)
    agent_overrides, env_overrides = common.config_overrides(overrides)
    if agent_overrides:
        agent_cfg.from_dict(agent_overrides)
    if env_overrides:
        env_cfg.from_dict(env_overrides)
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    env = FpoRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg, log_dir=None, device=agent_cfg.device)

    done = common.evaluated(args.out)
    saved = common.checkpoints(args.ckpt_dir, every=args.every, first=args.first)
    todo = [(it, path) for it, path in saved if it not in done]
    print(f"[evaluate] {len(todo)} of {len(saved)} checkpoints of {args.ckpt_dir} are not evaluated yet", flush=True)
    if args.protocol == "uniform_start":
        todo = todo[:1]
    for iteration, path in todo:
        start = time.time()
        if args.protocol == "released":
            result = released(runner, path, iteration)
        else:
            result = uniform_start(runner, env, path, iteration, agent_cfg.seed)
        if result is None:
            print(f"[evaluate] iteration {iteration}: evaluation failed", flush=True)
            continue
        row = {"it": iteration, "protocol": args.protocol, "seed": agent_cfg.seed, "num_envs": env.num_envs, **result,
               "seconds": round(time.time() - start, 1)}
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("[evaluate] " + json.dumps(row), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
