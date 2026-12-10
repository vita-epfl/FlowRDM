#!/usr/bin/env bash
# The evaluation of a training run, repeated on a released adapter (visual_rl.flowrdm.released): the 2,212 evaluation
# images of the recipe and its rewards, one worker process per GPU of this machine.
#
#   FLOWRDM_ENV=/abs/env.sh CONFIG=configs/flowrdm/sd3_multireward_flowrdm.yaml WEIGHTS=/abs/weights/sd3_multireward_flowrdm \
#     bash scripts/flowrdm/evaluate.sh
#   # under Slurm, on one node (the variables are passed on by sbatch's default --export=ALL):
#   FLOWRDM_ENV=... CONFIG=... WEIGHTS=... sbatch -A <account> -p <partition> -N 1 --gpus-per-node=8 -t 01:00:00 \
#     -o <log dir>/%x_%j.log scripts/flowrdm/evaluate.sh
#
# Required env: FLOWRDM_ENV (site env file, a filled-in copy of env.example.sh), CONFIG (the recipe the adapter was
#   trained with, relative to visual/ or absolute), WEIGHTS (absolute adapter folder, from scripts/flowrdm/weights.py).
# Optional env: NPROC (GPUs to use; default GPUS_PER_NODE of the env file, else 8; devices are those of
#   CUDA_VISIBLE_DEVICES when it is set), SHARDS (default 24), RUN_NAME (default eval_<adapter folder>), DRY=1 (print
#   the commands, start nothing).
# SHARDS is the number of GPUs of the training run whose evaluation is repeated: a run evaluates the rows r, r + N, ...
#   on GPU r, in batches, and the same split batches every row with the same rows. The paper's SD3.5-Medium runs used
#   24 GPUs, its FLUX.1-dev run 48. The split does not depend on NPROC. With another value some rows are sampled in a
#   batch of another size and a few images differ from the training run's.
# Output: $OUTPUT_ROOT/<RUN_NAME>/run/evaluation/step-<update>/adapter/ (one image per row, manifest.json, summary.json)
#   and $OUTPUT_ROOT/<RUN_NAME>/logs/. Running the command again continues a stopped evaluation.
#SBATCH -J flowrdm_evaluate
#SBATCH --ntasks-per-node=1
#SBATCH -o %x_%j.log
set -uo pipefail
say() { echo "[flowrdm] $*"; }
die() { echo "[flowrdm] error: $*" >&2; exit 2; }
isint() { [[ "$1" =~ ^[0-9]+$ ]]; }
show() { printf ' %q' "$@"; echo; }
DRY=${DRY:-0}

[ -n "${FLOWRDM_ENV:-}" ] || die "set FLOWRDM_ENV to your site env file (a filled-in copy of scripts/flowrdm/env.example.sh)"
[ -f "$FLOWRDM_ENV" ] || die "FLOWRDM_ENV not found: $FLOWRDM_ENV"
# shellcheck source=/dev/null
source "$FLOWRDM_ENV" || die "sourcing $FLOWRDM_ENV failed"
{ [ -n "${FLOWRDM_REPO:-}" ] && [ -f "$FLOWRDM_REPO/visual/src/visual_rl/flowrdm/released.py" ]; } \
  || die "FLOWRDM_REPO must point at a checkout of this repository (got '${FLOWRDM_REPO:-}')"
VISUAL=$FLOWRDM_REPO/visual
[ -n "${OUTPUT_ROOT:-}" ] || die "OUTPUT_ROOT is not set in $FLOWRDM_ENV"
case "$OUTPUT_ROOT" in /*) ;; *) die "OUTPUT_ROOT must be an absolute path (got '$OUTPUT_ROOT')" ;; esac
read -r -a PY <<< "${PYTHON_BIN:-$VISUAL/.venv/bin/python}"
[ "${#PY[@]}" -gt 0 ] || die "PYTHON_BIN is empty"
export PYTHONPATH="$VISUAL/src:$FLOWRDM_REPO${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" PYTHONUNBUFFERED=1

[ -n "${CONFIG:-}" ] || die "set CONFIG to the recipe of the adapter, e.g. CONFIG=configs/flowrdm/sd3_multireward_flowrdm.yaml"
case "$CONFIG" in /*) ;; *) CONFIG=$VISUAL/$CONFIG ;; esac
[ -f "$CONFIG" ] || die "CONFIG not found: $CONFIG"
[ -n "${WEIGHTS:-}" ] || die "set WEIGHTS to the adapter folder"
case "$WEIGHTS" in /*) ;; *) die "WEIGHTS must be an absolute path (got '$WEIGHTS')" ;; esac
WEIGHTS=${WEIGHTS%/}
[ -f "$WEIGHTS/adapter_model.safetensors" ] || die "no adapter_model.safetensors in $WEIGHTS"
NPROC=${NPROC:-${GPUS_PER_NODE:-8}}
SHARDS=${SHARDS:-24}
RUN_NAME=${RUN_NAME:-eval_$(basename "$WEIGHTS")}
{ isint "$NPROC" && [ "$NPROC" -ge 1 ]; } || die "NPROC must be a positive integer (got '$NPROC')"
{ isint "$SHARDS" && [ "$SHARDS" -ge 1 ]; } || die "SHARDS must be a positive integer (got '$SHARDS')"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "RUN_NAME must match [A-Za-z0-9][A-Za-z0-9_.-]* (got '$RUN_NAME')"
[ "$NPROC" -le "$SHARDS" ] || NPROC=$SHARDS
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=, read -r -a DEVICES <<< "$CUDA_VISIBLE_DEVICES"
else DEVICES=(); for ((g = 0; g < NPROC; g++)); do DEVICES+=("$g"); done; fi
[ "${#DEVICES[@]}" -ge "$NPROC" ] || die "NPROC=$NPROC but CUDA_VISIBLE_DEVICES lists ${#DEVICES[@]} devices"

OUT=$OUTPUT_ROOT/$RUN_NAME
RUN=$OUT/run
COMMAND=("${PY[@]}" -m visual_rl.flowrdm.released --config "$CONFIG" --weights "$WEIGHTS" --output-dir "$RUN" --shards "$SHARDS")
date; hostname
say "adapter $WEIGHTS"
say "recipe $CONFIG"
say "output $RUN ($NPROC worker(s), $SHARDS shards)"
if [ "$DRY" = 1 ]; then
  say "DRY: would run in $VISUAL:"
  show "${COMMAND[@]}" --prepare-only
  for ((w = 0; w < NPROC; w++)); do show env CUDA_VISIBLE_DEVICES="${DEVICES[$w]}" "${COMMAND[@]}" --worker "$w" --workers "$NPROC"; done
  show "${COMMAND[@]}" --publish-only
  exit 0
fi
mkdir -p "$OUT/logs" || die "cannot create $OUT/logs"
cd "$VISUAL" || die "cannot enter $VISUAL"

# assets of the recipe and the adapter's files, once, before the workers start
"${COMMAND[@]}" --prepare-only || die "preparation failed"
T0=$(date +%s)
PIDS=()
for ((w = 0; w < NPROC; w++)); do
  CUDA_VISIBLE_DEVICES="${DEVICES[$w]}" "${COMMAND[@]}" --worker "$w" --workers "$NPROC" > "$OUT/logs/worker-$w.log" 2>&1 &
  PIDS+=("$!")
done
FAILED=0
for ((w = 0; w < NPROC; w++)); do
  wait "${PIDS[$w]}" || { FAILED=$((FAILED + 1)); say "worker $w failed; last lines of $OUT/logs/worker-$w.log:"; tail -n 5 "$OUT/logs/worker-$w.log"; }
done
say "workers done after $(( $(date +%s) - T0 )) s"
[ "$FAILED" -eq 0 ] || die "$FAILED worker(s) failed; run the same command again to continue"
"${COMMAND[@]}" --publish-only
