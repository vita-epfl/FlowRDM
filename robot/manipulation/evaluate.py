"""Success rate of a saved manipulation policy, with the evaluation that the fine-tuning loop runs during training.

    python evaluate.py --policy <run>/checkpoints/step_<steps> --task Can --episodes 200 --out <folder>

run in ``manipulation_experiments`` of a checkout of amazon-far/fpo-control at commit 8f460e4, with ``robot/`` and
``robot/manipulation`` of this repository on the path (``recipes/manipulation_evaluate.sh`` does both) and the
``flowrdm`` package installed (README, Setup, step 2).

The policy is built by ``weights.manipulation_policy``. The environments are built as ``finetune_online_rl.py`` builds
them: 30 environments, the 84-pixel camera and the image keys of the policy. The episodes are run by ``_run_rollouts``
of ``finetune_online_rl.py`` with the sampler started from zero noise. The success rate is the share of successes among
the first ``--episodes`` finished episodes: the statistic of the evaluations during training, which the manipulation
table averages. ``_run_rollouts`` records a video of the episodes.

``FLOWRDM_SOFT_RESET=1`` selects the soft episode reset of the Square recipe. ``flowrdm_hooks`` applies it when it is
imported; the environment processes apply it because they run the top level of the script that was started, so it
holds when this file is that script. ``soft_reset`` in the result is the reset that was asked for.

Writes ``<out>/evaluation.json`` and ``<out>/videos/``.
"""

import argparse
import json
import os
import re
from pathlib import Path

import flowrdm_hooks  # noqa: F401  (applies FLOWRDM_SOFT_RESET=1; at module level, so that the environment processes run it)


def evaluate(policy_folder, task, episodes, out, environments=30):
    """Play the policy of ``policy_folder`` on ``task`` and return the result that is also written to ``out``."""
    import torch
    from finetune_online_rl import _run_rollouts
    from src.dexmg_env import create_vectorized_env

    import weights

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = weights.manipulation_policy(policy_folder, device=device)
    image_keys = [name.replace("observation.images.", "") for name in policy.config.image_features]
    env = create_vectorized_env(env_name=task, num_envs=environments, device=device, camera_size=84, video_key="agentview",
                                debug=False, expected_image_keys=image_keys)
    policy.init_action_buffers(environments)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    steps = re.fullmatch(r"step_(\d+)", Path(policy_folder).name)      # names the video file
    rate, video, _, successes, finished = _run_rollouts(policy=policy, env=env, save_dir=out / "videos",
                                                        global_step=int(steps.group(1)) if steps else 0,
                                                        num_episodes=episodes, task=task, zero_sampling=True)
    env.close()
    result = {"policy": str(policy_folder), "task": task, "episodes": finished, "successes": successes, "success_rate": rate,
              "environments": environments, "soft_reset": os.environ.get("FLOWRDM_SOFT_RESET", "0") == "1", "video": str(video)}
    (out / "evaluation.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Success rate of a saved manipulation policy.")
    parser.add_argument("--policy", required=True, help="Folder checkpoints/step_<steps> of a run, holding policy/.")
    parser.add_argument("--task", required=True, help="Can, Square, TwoArmBoxCleanup, TwoArmLiftTray or TwoArmThreading.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--out", required=True, help="Output folder.")
    args = parser.parse_args(argv)
    result = evaluate(args.policy, args.task, args.episodes, args.out)
    print(f"[evaluate] {result['successes']} successes in {result['episodes']} episodes: success rate {result['success_rate']:.3f}")


if __name__ == "__main__":
    main()
