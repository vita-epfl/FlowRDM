#!/bin/bash
# One generating process of a Physics-IQ run with the inference code released with Cosmos3 (cosmos-framework at commit
# e40831f): its shard of the input rows (released_inputs.py) through `python -m cosmos_framework.scripts.inference` on
# one GPU with the entry point's default settings, then the scored 5 s clips. Start it once per GPU, for example
#
#   srun --ntasks-per-node=<GPUs> bash released_generate.sh
#
# env: COSMOS_FRAMEWORK (checkout of cosmos-framework), COSMOS_PYTHON (Python of its environment), INPUTS (directory of
#   shard-NNN.jsonl), CHECKPOINT (a registered model name, or the view of an export: released_view.py), OUT (run
#   directory: raw/ holds the framework's outputs, 5s/ the clips for the evaluator, logs/ one log per process).
# The process takes shard SHARD on GPU GPU; without them the task index SLURM_PROCID and SLURM_LOCALID of srun, or 0.
# Staging follows the benchmark's Cosmos3 entry: the 69 input frames of the 189-frame output are dropped, the next 120
# frames are kept at 24 fps and encoded with libx264, crf 18.
set -uo pipefail
: "${COSMOS_FRAMEWORK:?}" "${COSMOS_PYTHON:?}" "${INPUTS:?}" "${CHECKPOINT:?}" "${OUT:?}"
rank=${SHARD:-${SLURM_PROCID:-0}}; gpu=${GPU:-${SLURM_LOCALID:-0}}
shard=$(printf '%03d' "$rank")
IN=$INPUTS/shard-$shard.jsonl
RAW=$OUT/raw/rank-$shard
[ -s "$IN" ] || { echo "[released rank $rank] no rows"; exit 0; }
export CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
# every process is its own one-rank world on its own GPU: the framework reads torchrun's variables
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
export MASTER_PORT=$("$COSMOS_PYTHON" -c "import socket; s = socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
unset GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE GROUP_WORLD_SIZE TORCHELASTIC_RUN_ID
sleep $((gpu * 20))   # the processes of a node load the model one after another
mkdir -p "$RAW" "$OUT/5s" "$OUT/logs"
cd "$COSMOS_FRAMEWORK" || exit 1
start=$(date +%s)
"$COSMOS_PYTHON" -m cosmos_framework.scripts.inference --parallelism-preset=latency -i "$IN" -o "$RAW" \
  --checkpoint-path "$CHECKPOINT" --no-guardrails > "$OUT/logs/rank-$shard.log" 2>&1
rc=$?
echo "[released rank $rank] inference exit $rc after $(( $(date +%s) - start )) s"
FFMPEG=$("$COSMOS_PYTHON" -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
count=0
for video in "$RAW"/*/vision.mp4; do
  [ -f "$video" ] || continue
  name=$(basename "$(dirname "$video")"); target=$OUT/5s/$name.mp4
  [ -s "$target" ] && continue
  "$FFMPEG" -y -loglevel error -i "$video" -vf "select='gte(n,69)',setpts=N/(24*TB)" -frames:v 120 -r 24 -an \
    -c:v libx264 -pix_fmt yuv420p -crf 18 "$target.part.mp4" && mv "$target.part.mp4" "$target" && count=$((count + 1))
done
echo "[released rank $rank] staged $count clips"
exit $rc
