#!/bin/bash
# Physics-IQ (Verified, video-to-video) of a Cosmos3 model on one machine, the protocol of the table "Post-training of
# Cosmos3 on simulated clips". Two stages, per sampling seed:
#   sample  the 198 items through the inference code released with Cosmos3 (released_inputs.py, then
#           released_generate.sh with one process per GPU): OUT/NAME-s<seed>/5s
#   score   the official evaluator on a copy of those clips under the evaluation name NAME-s<seed> (OUT/results), and
#           after the last seed the table over the seeds (physics_iq.py table): OUT/NAME.txt
#
#   COSMOS_FRAMEWORK=<checkout of cosmos-framework> COSMOS_PYTHON=<Python of its environment> \
#   COSMOS3_MODEL=<snapshot of the base model> WEIGHTS=<weights>/cosmos3_nano/averaged NAME=nano-averaged \
#   DESCRIPTIONS=<descriptions.csv> CLIPS=<24 fps take-1 conditioning clips> \
#   PHYSICS_IQ=<checkout of the benchmark> PHYSICS_IQ_DATA=<its data folder> PHYSICS_IQ_PYTHON=<Python of its environment> \
#   OUT=<dir> bash evaluate.sh
#
# env: WEIGHTS      an export or a weight average with a transformer/ folder, such as the folder that
#                   `weights.py download cosmos3_nano` or `cosmos3_super` writes (with COSMOS3_MODEL the snapshot of
#                   that base model); released_view.py makes it loadable (OUT/NAME-view)
#      CHECKPOINT   in place of WEIGHTS and COSMOS3_MODEL: a registered model name (the base model) or a view
#      NAME         label of the model. The evaluator keeps the masks of the generated videos inside its data folder
#                   under the evaluation name, so a name stands for one set of videos.
#      SEEDS        default "0 1 2 3"
#      STAGES       default "sample score". `sample` needs the GPUs and the Cosmos3 settings, `score` only CPU cores and
#                   the benchmark's settings, so the two can run in different jobs on the same OUT.
#      GPUS         GPU indices, default all that nvidia-smi lists
#      PROCESSES    processes of the evaluator, default 8
# Finished clips and finished evaluations are skipped, so the script can be started again.
set -uo pipefail
: "${NAME:?}" "${DESCRIPTIONS:?}" "${OUT:?}"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SEEDS=${SEEDS:-0 1 2 3}
STAGES=${STAGES:-sample score}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
results=$OUT/results
stage() { [[ " $STAGES " == *" $1 "* ]]; }

if stage sample; then
  : "${COSMOS_FRAMEWORK:?}" "${COSMOS_PYTHON:?}" "${CLIPS:?}"
  read -r -a gpus <<< "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
  count=${#gpus[@]}
  [ "$count" -gt 0 ] || { echo "[evaluate] no GPU: set GPUS"; exit 1; }
  if [ -z "${CHECKPOINT:-}" ]; then
    : "${WEIGHTS:?}" "${COSMOS3_MODEL:?}"
    CHECKPOINT=$OUT/$NAME-view
    [ -e "$CHECKPOINT" ] || "$COSMOS_PYTHON" "$here/released_view.py" "$WEIGHTS" "$CHECKPOINT" --base "$COSMOS3_MODEL" || exit 1
  fi
  echo "[evaluate] $NAME: checkpoint $CHECKPOINT, seeds $SEEDS, GPUs ${gpus[*]} -> $OUT"
  for seed in $SEEDS; do
    run=$OUT/$NAME-s$seed
    "$COSMOS_PYTHON" "$here/released_inputs.py" --descriptions "$DESCRIPTIONS" --clips "$CLIPS" --out "$run/inputs" \
      --seed "$seed" --shards "$count" --done "$run/5s" || exit 1
    pids=()
    for k in "${!gpus[@]}"; do
      SHARD=$k GPU=${gpus[$k]} INPUTS=$run/inputs CHECKPOINT=$CHECKPOINT OUT=$run bash "$here/released_generate.sh" &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    have=$(ls "$run/5s" 2>/dev/null | grep -c '\.mp4$')
    echo "[evaluate] $NAME-s$seed: $have of 198 clips"
    [ "$have" -eq 198 ] || { echo "[evaluate] see $run/logs"; exit 1; }
  done
fi

if stage score; then
  : "${PHYSICS_IQ:?}" "${PHYSICS_IQ_DATA:?}"
  PHYSICS_IQ_PYTHON=${PHYSICS_IQ_PYTHON:-python}
  for seed in $SEEDS; do
    name=$NAME-s$seed
    run=$OUT/$name
    if [ ! -s "$results/physics-IQ-benchmark-verified/results/$name.csv" ]; then
      have=$(ls "$run/5s" 2>/dev/null | grep -c '\.mp4$')
      [ "$have" -eq 198 ] || { echo "[evaluate] $run/5s has $have of 198 clips: run the stage sample first"; exit 1; }
      input=$OUT/evaluator-inputs/$name
      [ -e "$input" ] && { echo "[evaluate] $input exists from an unfinished evaluation: remove it, or use another NAME"; exit 1; }
      mkdir -p "$input" "$results" && cp "$run"/5s/*.mp4 "$input/" || exit 1
      ( cd "$PHYSICS_IQ" && PYTHONPATH=$PWD "$PHYSICS_IQ_PYTHON" physiq/run_physics_iq.py --input_folders "$input" \
          --output_folder "$results" --descriptions_file "$PWD/descriptions/best_practice/descriptions_base.csv" \
          --benchmark_base_folder "$PHYSICS_IQ_DATA" --n_process "${PROCESSES:-8}" ) > "$run/evaluator.log" 2>&1 \
        || { echo "[evaluate] the evaluator failed, see $run/evaluator.log"; exit 1; }
    fi
    grep -h "Physics-IQ score (verified) for $name" "$run/evaluator.log" 2>/dev/null | tail -1
  done
  "$PHYSICS_IQ_PYTHON" "$here/physics_iq.py" table --benchmark "$PHYSICS_IQ" --results "$results" --descriptions "$DESCRIPTIONS" \
    "$NAME=$NAME-s{seed}" --seeds $SEEDS | tee "$OUT/$NAME.txt"
fi
