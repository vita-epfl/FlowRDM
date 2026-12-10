#!/bin/bash
# Humanoid motion tracking from scratch: Unitree G1, Tracking-Flat-G1-v0 of BeyondMimic (paper, Sec. 5.4 and App. F).
#
#   bash robot/recipes/tracking.sh train    <motion> <method> <seed>   method: flowrdm | fpo | ppo; seeds 0, 1, 2 in the paper
#   bash robot/recipes/tracking.sh evaluate <motion> <method> <seed>   one checkpoint per call, until all are evaluated
#
#   motion: walk1_subject1 (Walk), run1_subject2 (Run), dance1_subject1 (Dance 1), dance1_subject2 (Dance 2),
#           fight1_subject2 (Fight), jumps1_subject1 (Jumps), fallAndGetUp1_subject1 (Fall and get up)
#
# Needs FPO_CONTROL, WHOLE_BODY_TRACKING, MOTIONS (folder with <motion>.npz) and RUNS; see robot/env.example.sh.
# 4,096 environments. FPO++ and FlowRDM collect 48 steps per iteration and PPO 24, so 1,501 iterations of the flow
# policies and 3,001 of PPO reach the 295M environment steps of the paper and save its last checkpoint. A run that
# does not fit one job continues with the same command (--chain); DEADLINE (epoch seconds) ends a job cleanly.
set -euo pipefail
USAGE="usage: tracking.sh train|evaluate <motion> flowrdm|fpo|ppo <seed>"
ACTION=${1:?$USAGE}; MOTION=${2:?$USAGE}; METHOD=${3:?$USAGE}; SEED=${4:?$USAGE}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TASK=Tracking-Flat-G1-v0
OUT=$RUNS/tracking/${MOTION}_${METHOD}_s${SEED}
MOTION_FILE=env.commands.motion.motion_file=$MOTIONS/$MOTION.npz
export PYTHONPATH=$FPO_CONTROL/isaaclab_experiments/isaaclab_fpo:$WHOLE_BODY_TRACKING/source/whole_body_tracking:${PYTHONPATH:-}

case $ACTION-$METHOD in
  train-flowrdm)   # the released loop with the FlowRDM update and its settings for this task
    python "$HERE/../isaaclab/train.py" --task $TASK --headless --seed $SEED --max_iterations 1501 --run_dir "$OUT" --chain \
      --deadline ${DEADLINE:-0} --algo flowrdm --flowrdm spread_coefficient=0.0625,reward_clip=1.0,reward_trace=0.9,shift_target=0.06 \
      $MOTION_FILE agent.enable_post_training_eval=False;;
  train-fpo)       # FPO++ with its released configuration for this task
    python "$HERE/../isaaclab/train.py" --task $TASK --headless --seed $SEED --max_iterations 1501 --run_dir "$OUT" --chain \
      --deadline ${DEADLINE:-0} --algo fpo $MOTION_FILE agent.enable_post_training_eval=False;;
  train-ppo)       # Gaussian PPO of RSL-RL with BeyondMimic's released configuration
    python "$HERE/../isaaclab/train_ppo.py" --task $TASK --headless --seed $SEED --max_iterations 3001 --run_dir "$OUT" --chain \
      --deadline ${DEADLINE:-0} $MOTION_FILE agent.save_interval=1000;;
  evaluate-ppo)    # checkpoints after 98M, 197M and 295M steps
    python "$HERE/../isaaclab/evaluate_ppo.py" --task $TASK --headless --ckpt_dir "$OUT" --out "$OUT/evaluation.jsonl" \
      --every 1000 --first 1000 $MOTION_FILE;;
  evaluate-*)
    python "$HERE/../isaaclab/evaluate.py" --task $TASK --headless --ckpt_dir "$OUT" --out "$OUT/evaluation.jsonl" \
      --protocol uniform_start --every 500 --first 500 $MOTION_FILE;;
  *) echo "$USAGE"; exit 2;;
esac
