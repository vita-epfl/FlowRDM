#!/bin/bash
# The evaluation of post-trained weights at the Wan2.2 release setting (first row of the preference table) on the GPUs
# of one machine:
#   1. the evaluation prompts with the seeds 0 and 1 through the inference code released with Wan2.2, for the base
#      model and for the weights (generate_released.py, one process per GPU): OUT/base, OUT/flowrdm
#   2. with VIDEOSCORE2: VideoScore2 on both sets, the base-model videos read twice, and the summary (videoscore2.py):
#      OUT/videoscore2_*.jsonl, OUT/videoscore2_summary.txt
#   3. the pairs of the pairwise judge (judge.py pairs): OUT/pairs.jsonl. The judge is a model call through the Codex
#      command-line client and is started by hand:
#        python judge.py judge --pairs OUT/pairs.jsonl --out OUT/answers.jsonl && python judge.py summary OUT/answers.jsonl
#
#   WAN22_CODE=<checkout of the Wan2.2 release> WAN22_CHECKPOINT=<Wan2.2-TI2V-5B> WEIGHTS=<weights>/wan22_release \
#     OUT=<dir> [VIDEOSCORE2=<VideoScore2 snapshot>] bash evaluate.sh
#
# env: WEIGHTS       the folder that `weights.py download wan22_release` writes: flowrdm.safetensors (a state dict under
#                    the release's parameter names, as export_weights.py writes it) and evaluation_prompts.jsonl
#      PROMPTS       a file of {"id", "prompt"} rows, default WEIGHTS/evaluation_prompts.jsonl
#      SEEDS         default "0 1"
#      GPUS          GPU indices, default all that nvidia-smi lists
#      PYTHON        Python of the Wan2.2 environment (default python); SCORE_PYTHON that of VideoScore2 (default PYTHON)
# Finished videos and scores are skipped, so the script can be started again. The 128 prompts with two seeds are 256
# videos per model.
set -uo pipefail
: "${WAN22_CODE:?}" "${WAN22_CHECKPOINT:?}" "${WEIGHTS:?}" "${OUT:?}"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}; SCORE_PYTHON=${SCORE_PYTHON:-$PYTHON}
PROMPTS=${PROMPTS:-$WEIGHTS/evaluation_prompts.jsonl}
SEEDS=${SEEDS:-0 1}
read -r -a gpus <<< "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
count=${#gpus[@]}
[ "$count" -gt 0 ] || { echo "[evaluate] no GPU: set GPUS"; exit 1; }
for file in "$PROMPTS" "$WEIGHTS/flowrdm.safetensors"; do
  [ -s "$file" ] || { echo "[evaluate] missing $file"; exit 1; }
done
mkdir -p "$OUT/logs"
expected=$(( $(grep -c . "$PROMPTS") * $(wc -w <<< "$SEEDS") ))
echo "[evaluate] $(grep -c . "$PROMPTS") prompts, seeds $SEEDS, GPUs ${gpus[*]} -> $OUT"

# One process per GPU of a command that takes --shard and --shards; fails when one of them fails.
each_gpu() {
  local log=$1 failed=0 pids=() k; shift
  for k in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$k]} "$@" --shard "$k" --shards "$count" >> "$OUT/logs/$log-gpu${gpus[$k]}.log" 2>&1 &
    pids+=($!)
  done
  for k in "${pids[@]}"; do wait "$k" || failed=1; done
  return $failed
}

generate() {
  local set=$1 have; shift
  each_gpu "generate-$set" "$PYTHON" "$here/generate_released.py" --wan22 "$WAN22_CODE" --checkpoint "$WAN22_CHECKPOINT" \
    --prompts "$PROMPTS" --out "$OUT/$set" --seeds $SEEDS "$@" || echo "[evaluate] $set: a generating process failed, see $OUT/logs"
  have=$(ls "$OUT/$set" 2>/dev/null | grep -c '\.mp4$')
  echo "[evaluate] $set: $have of $expected videos"
  [ "$have" -eq "$expected" ]
}
generate base || exit 1
generate flowrdm --weights "$WEIGHTS/flowrdm.safetensors" || exit 1

if [ -n "${VIDEOSCORE2:-}" ]; then
  score() {   # score SET JUDGE_SEED NAME
    each_gpu "videoscore2-$3" "$SCORE_PYTHON" "$here/videoscore2.py" score --model "$VIDEOSCORE2" --prompts "$PROMPTS" \
      --videos "$OUT/$1" --seeds $SEEDS --seed "$2" --out "$OUT/videoscore2_$3.jsonl"
  }
  score flowrdm 0 flowrdm && score base 0 base_a && score base 1 base_b \
    || { echo "[evaluate] a VideoScore2 process failed, see $OUT/logs"; exit 1; }
  "$SCORE_PYTHON" "$here/videoscore2.py" summary --model-scores "$OUT"/videoscore2_flowrdm.jsonl* \
    --base-scores "$OUT"/videoscore2_base_a.jsonl* "$OUT"/videoscore2_base_b.jsonl* | tee "$OUT/videoscore2_summary.txt"
fi

"$PYTHON" "$here/judge.py" pairs --prompts "$PROMPTS" --x "$OUT/flowrdm" --y "$OUT/base" --seeds $SEEDS --out "$OUT/pairs.jsonl" || exit 1
echo "[evaluate] pairs of the judge (FlowRDM as x, Wan2.2 as y): $OUT/pairs.jsonl"
