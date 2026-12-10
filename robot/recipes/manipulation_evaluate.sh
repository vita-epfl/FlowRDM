#!/bin/bash
# Success rate of a saved manipulation policy, with the evaluation that the fine-tuning loop runs during training.
#
#   bash robot/recipes/manipulation_evaluate.sh <task> <method> <seed> [steps] [episodes]
#     task, method, seed   as in manipulation.sh
#     steps                the policy saved after this many environment steps; default: the last one of the run
#     episodes             default 200, as in the evaluations during training
#
# Reads $RUNS/manipulation/<task>_<method>_s<seed>/checkpoints/step_<steps>/policy: the place where manipulation.sh
# saves the policy every 20 iterations and where robot/weights.py puts the policies of the paper's runs. Needs
# FPO_CONTROL (with its environment active and the flowrdm package installed) and RUNS; see robot/env.example.sh.
# manipulation/evaluate.py plays the policy as the loop does: the trained weights, the sampler started from zero
# noise, chunks of 16 actions, 10 sampler steps, 30 environments, and the success rate is the share of successes
# among the first <episodes> finished episodes. The episode reset is the one of manipulation.sh: the soft reset for
# Square with FlowRDM, the default reset otherwise; FLOWRDM_SOFT_RESET=0 or 1 selects it by hand (the stored
# evaluations of the Threading policies of FlowRDM in the paper's runs used the soft reset). The result is written to
# <run>/evaluation/step_<steps>/evaluation.json, with the video of the episodes.
set -euo pipefail
USAGE="usage: manipulation_evaluate.sh can|square|box_cleanup|tray_lift|threading flowrdm|fpo <seed> [steps] [episodes]"
TASK=${1:?$USAGE}; METHOD=${2:?$USAGE}; SEED=${3:?$USAGE}; STEPS=${4:-last}; EPISODES=${5:-200}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

case $TASK in
  can)         ENV_NAME=Can;              SOFT=0;;
  square)      ENV_NAME=Square;           SOFT=1;;
  box_cleanup) ENV_NAME=TwoArmBoxCleanup; SOFT=0;;
  tray_lift)   ENV_NAME=TwoArmLiftTray;   SOFT=0;;
  threading)   ENV_NAME=TwoArmThreading;  SOFT=0;;
  *) echo "$USAGE"; exit 2;;
esac
case $METHOD in
  flowrdm) ;;
  fpo)     SOFT=0;;
  *) echo "$USAGE"; exit 2;;
esac
export FLOWRDM_SOFT_RESET=${FLOWRDM_SOFT_RESET:-$SOFT}

RUN=$RUNS/manipulation/${TASK}_${METHOD}_s${SEED}
[ -d "$RUN/checkpoints" ] || { echo "no saved policy: $RUN/checkpoints does not exist"; exit 1; }
if [ "$STEPS" = last ]; then
  STEPS=$(ls "$RUN/checkpoints" | sed -n 's/^step_\([0-9][0-9]*\)$/\1/p' | sort -n | tail -1)
fi
[ -f "$RUN/checkpoints/step_$STEPS/policy/model.safetensors" ] || { echo "no saved policy in $RUN/checkpoints/step_$STEPS"; exit 1; }
POLICY=$(cd "$RUN/checkpoints/step_$STEPS" && pwd)   # the script below runs in the checkout of fpo-control
mkdir -p "$RUN/evaluation/step_$STEPS"
OUT=$(cd "$RUN/evaluation/step_$STEPS" && pwd)

cd "$FPO_CONTROL/manipulation_experiments"
export PYTHONPATH=$PWD:$HERE/../manipulation:$HERE/..:${PYTHONPATH:-} MUJOCO_GL=${MUJOCO_GL:-egl}
python "$HERE/../manipulation/evaluate.py" --policy "$POLICY" --task $ENV_NAME --episodes "$EPISODES" --out "$OUT" 2>&1 | tee "$OUT/evaluate.log"
