#!/bin/bash
# Manipulation fine-tuning on the FPO++ suite: one run of FlowRDM or of FPO++ (paper, Table "Manipulation fine-tuning").
#
#   bash robot/recipes/manipulation.sh <task> <method> <seed>
#     task    can | square | box_cleanup | tray_lift | threading
#     method  flowrdm | fpo
#     seed    0, 1 or 2 in the paper
#
# Needs FPO_CONTROL (checkout of amazon-far/fpo-control at 8f460e4 with its environment active, and
# finetune_flowrdm.py written by robot/manipulation/apply_flowrdm.py) and RUNS (output directory); see robot/env.example.sh.
# The settings per task are those of the released benchmark of FPO++ (scripts/run_main_benchmark.sh); FlowRDM adds the
# step size eta and the scale of the sampler's initial noise.
set -euo pipefail
USAGE="usage: manipulation.sh can|square|box_cleanup|tray_lift|threading flowrdm|fpo <seed>"
TASK=${1:?$USAGE}; METHOD=${2:?$USAGE}; SEED=${3:?$USAGE}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

#        environment       base policy            steps    discount clip grad huber clamps        eta   noise evaluate-every soft-reset
case $TASK in
  can)         SET="Can              95j3noe4_step_1000   5040000 0.99  0.02 5  0.5 5 4          0.6  0.30 10 0";;
  square)      SET="Square           trc7rbt0_step_110000 8016000 0.995 0.01 25 1   None None    0.35 1.50 5  1";;
  box_cleanup) SET="TwoArmBoxCleanup lainyisy_step_10000  5040000 0.995 0.03 5  0.1 5 4          0.6  0.73 10 0";;
  tray_lift)   SET="TwoArmLiftTray   ri0w9j39_step_20000  4320000 0.999 0.03 1  1   5 4          0.6  0.92 10 0";;
  threading)   SET="TwoArmThreading  6vqrn614_step_10000  8016000 0.999 0.01 1  0.1 5 4          0.6  0.66 5  0";;
  *) echo "$USAGE"; exit 2;;
esac
read -r ENV_NAME BASE STEPS DISCOUNT CLIP GRAD HUBER CLAMP_RATIO CLAMP_OLD ETA NOISE EVERY SOFT <<< "$SET"

case $METHOD in
  flowrdm) METHOD_ARGS="--flowrdm_step_size $ETA --flowrdm_noise_scale $NOISE"; export FLOWRDM_SOFT_RESET=$SOFT;;
  fpo)     METHOD_ARGS=""; EVERY=10; export FLOWRDM_SOFT_RESET=0;;
  *) echo "$USAGE"; exit 2;;
esac

OUT=$RUNS/manipulation/${TASK}_${METHOD}_s${SEED}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)   # the script below runs in the checkout of fpo-control
cd "$FPO_CONTROL/manipulation_experiments"
export PYTHONPATH=$PWD:$HERE/../manipulation:$HERE/..:${PYTHONPATH:-} MUJOCO_GL=${MUJOCO_GL:-egl}
torchrun --nproc_per_node=1 finetune_flowrdm.py \
  --distributed True --base_policy_local_path downloaded_checkpoints/$BASE --load_ema True --wandb_enable False \
  --gradient_accumulation_steps 1 --num_minibatches 8 --log_freq 1 --do_chunk_level_ppo True --eval_ema False \
  --exploration_noise_std None --freeze_vision_encoder True --gae_lambda 0.99 --n_action_samples 8 --n_action_steps 16 \
  --num_envs 30 --sampling_steps 10 --spo_clip_coef 0.01 --zero_sampling True --sde_sigma 0 \
  --cfm_loss_average_group_size 1 --cfm_loss_use_huber True --trust_region_mode ppo \
  --task $ENV_NAME --eval_env $ENV_NAME --discount $DISCOUNT --clip_coef $CLIP --max_grad_norm $GRAD \
  --cfm_loss_huber_delta $HUBER --clamp_logratio $CLAMP_RATIO --clamp_old_cfm_loss $CLAMP_OLD \
  --data_collection_steps 1600 --total_timesteps $STEPS --rollout_freq $EVERY --eval_num_episodes 200 --save_freq 20 \
  --experiment ${TASK}_${METHOD} --output_dir "$OUT" --seed $SEED $METHOD_ARGS 2>&1 | tee "$OUT/train.log"
