#!/bin/bash
# Chunked multi-node training of one recipe x one seed with the distributed image runner (configs/flowrdm/ and the
# baseline recipes in configs/paper/image/). Each job trains one CHUNK of optimizer updates and checkpoints at its end;
# the next job resumes from run/checkpoints/latest.json. With CHAIN_LEFT=n each job queues its own continuation
# (afterany dependency) before it trains, so one submission carries up to n + 1 chunks.
#
#   FLOWRDM_ENV=/abs/env.sh CONFIG=configs/flowrdm/sd3_geneval_flowrdm.yaml TOTAL=500 CHUNK=100 CHAIN_LEFT=4 \
#     sbatch -A <account> -p <partition> -N 3 -t 04:00:00 -o <log dir>/%x_%j.log scripts/flowrdm/train_slurm.sbatch
#
# Required env: FLOWRDM_ENV (site env file, a filled-in copy of env.example.sh), CONFIG (recipe YAML, relative to
#   visual/ or absolute), TOTAL (optimizer updates of the whole run), CHUNK (updates per job; must fit the time limit).
# Optional env: SEED=42, RUN_NAME (default: CONFIG basename), CHAIN_LEFT=0, CKPT_KEEP (runtime.checkpoint_keep),
#   UPDATES_PER_ROLLOUT=2 (TOTAL and CHUNK must be multiples), MASTER_PORT, CHAIN_SBATCH_ARGS (extra sbatch flags for
#   continuations), DRY=1 (print the generated YAMLs and commands and resolve the config; runs and submits nothing;
#   outside Slurm set NNODES), FLOWRDM_LOCAL=1 (set by train_local.sh: run on this machine, no srun, no chain).
# The env file sets FLOWRDM_REPO, PYTHON_BIN, OUTPUT_ROOT (absolute), GPUS_PER_NODE and the asset variables; optional
#   there: EXTRA_PYTHONPATH (appended to PYTHONPATH).
# Run directory: $OUTPUT_ROOT/<RUN_NAME>_s<SEED>/ with base.yaml, chunk_*.yaml and run/ (the trainer's output).
# Account, partition, QOS, nodes and time come from the sbatch command line. If your site requests GPUs with
# --gres, replace the --gpus-per-node line below.
#SBATCH -J flowrdm_train
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 04:00:00
#SBATCH -o %x_%j.log
set -uo pipefail
say() { echo "[flowrdm] $*"; }
die() { echo "[flowrdm] error: $*" >&2; exit 2; }
isint() { [[ "$1" =~ ^[0-9]+$ ]]; }
show() { printf ' %q' "$@"; echo; }  # print a command shell-quoted
DRY=${DRY:-0}
LOCAL=${FLOWRDM_LOCAL:-0}

# ---- site environment ----------------------------------------------------------------------------------------------
[ -n "${FLOWRDM_ENV:-}" ] || die "set FLOWRDM_ENV to your site env file (a filled-in copy of scripts/flowrdm/env.example.sh)"
[ -f "$FLOWRDM_ENV" ] || die "FLOWRDM_ENV not found: $FLOWRDM_ENV"
FLOWRDM_ENV=$(cd "$(dirname "$FLOWRDM_ENV")" && pwd)/$(basename "$FLOWRDM_ENV")
# shellcheck source=/dev/null
source "$FLOWRDM_ENV" || die "sourcing $FLOWRDM_ENV failed"
{ [ -n "${FLOWRDM_REPO:-}" ] && [ -f "$FLOWRDM_REPO/visual/src/visual_rl/train.py" ] && [ -f "$FLOWRDM_REPO/flowrdm/__init__.py" ]; } \
  || die "FLOWRDM_REPO must point at a checkout of this repository (got '${FLOWRDM_REPO:-}')"
VISUAL=$FLOWRDM_REPO/visual
[ -n "${OUTPUT_ROOT:-}" ] || die "OUTPUT_ROOT is not set in $FLOWRDM_ENV"
case "$OUTPUT_ROOT" in /*) ;; *) die "OUTPUT_ROOT must be an absolute path (got '$OUTPUT_ROOT')" ;; esac
read -r -a PY <<< "${PYTHON_BIN:-$VISUAL/.venv/bin/python}"
[ "${#PY[@]}" -gt 0 ] || die "PYTHON_BIN is empty"
export PYTHONPATH="$VISUAL/src:$FLOWRDM_REPO${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" PYTHONUNBUFFERED=1
pyrun() { (cd "$VISUAL" && "${PY[@]}" "$@"); }  # helpers run from visual/, not from the submit directory
repo_path() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$VISUAL/$1" ;; esac; }

# ---- run identity --------------------------------------------------------------------------------------------------
[ -n "${CONFIG:-}" ] || die "set CONFIG to a recipe YAML, e.g. CONFIG=configs/flowrdm/sd3_geneval_flowrdm.yaml"
CONFIG=$(repo_path "$CONFIG")
[ -f "$CONFIG" ] || die "CONFIG not found: $CONFIG"
SEED=${SEED:-42}
RUN_NAME=${RUN_NAME:-$(basename "$CONFIG" .yaml)}
CHAIN_LEFT=${CHAIN_LEFT:-0}
UPR=${UPDATES_PER_ROLLOUT:-2}
CKPT_KEEP=${CKPT_KEEP:-}
isint "$SEED" || die "SEED must be a nonnegative integer (got '$SEED')"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] \
  || die "RUN_NAME must match [A-Za-z0-9][A-Za-z0-9_.-]* (got '$RUN_NAME')"
isint "$CHAIN_LEFT" || die "CHAIN_LEFT must be a nonnegative integer"
{ isint "$UPR" && [ "$UPR" -ge 1 ]; } || die "UPDATES_PER_ROLLOUT must be a positive integer"
[ -z "$CKPT_KEEP" ] || { isint "$CKPT_KEEP" && [ "$CKPT_KEEP" -ge 1 ]; } || die "CKPT_KEEP must be a positive integer"

# ---- topology: world size = nodes x GPUs per node ----------------------------------------------------------------
if [ "$LOCAL" = 1 ]; then
  NN=1; GPN=${NPROC:-${GPUS_PER_NODE:-8}}; JOB_ID=local_$(date +%Y%m%d_%H%M%S)
else
  GPN=${GPUS_PER_NODE:-8}
  if [ "$DRY" = 1 ]; then
    NN=${NNODES:-${SLURM_JOB_NUM_NODES:-1}}; JOB_ID=${SLURM_JOB_ID:-DRYRUN}
  elif [ -n "${SLURM_JOB_ID:-}" ]; then
    NN=${SLURM_JOB_NUM_NODES:?}; JOB_ID=$SLURM_JOB_ID
    [ -z "${SLURM_GPUS_ON_NODE:-}" ] || [ "$SLURM_GPUS_ON_NODE" = "$GPN" ] \
      || die "the allocation has $SLURM_GPUS_ON_NODE GPUs per node but GPUS_PER_NODE=$GPN"
  else
    die "not inside a Slurm job: submit with sbatch, use scripts/flowrdm/train_local.sh, or set DRY=1"
  fi
fi
{ isint "$NN" && isint "$GPN" && [ "$NN" -ge 1 ] && [ "$GPN" -ge 1 ]; } || die "bad topology: $NN nodes x $GPN GPUs"
WORLD=$((NN * GPN))
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE  # inherited values conflict in the nested sbatch / srun

OUT=$OUTPUT_ROOT/${RUN_NAME}_s$SEED
RUN=$OUT/run
date; hostname
say "run $OUT ($NN node(s) x $GPN GPUs = $WORLD ranks, job $JOB_ID)"
say "config $CONFIG"

step() {  # optimizer step of the latest complete checkpoint (0 if none)
  if [ -f "$RUN/checkpoints/latest.json" ]; then
    pyrun -c 'import json, re, sys
manifest = json.load(open(sys.argv[1]))["manifest"]
print(int(re.search(r"step-(\d+)-", manifest).group(1)))' "$RUN/checkpoints/latest.json"
  else echo 0; fi
}

# gen_yaml base DEST CONFIG NAME SEED OUTPUT_DIR JOB
# gen_yaml chunk DEST BASE S0 MAX JOB CKPT_KEEP
# gen_yaml check BASE CONFIG
gen_yaml() {
  pyrun - "$@" <<'PYEOF'
import json
import os
import sys
from pathlib import Path

mode, args = sys.argv[1], sys.argv[2:]
q = json.dumps  # JSON strings and lists are valid YAML flow scalars / sequences for any path
if mode == "check":  # a resumed run must keep the recipe it started with
    import yaml

    base, config = args
    parent = (yaml.safe_load(Path(base).read_text()) or {}).get("extends")
    if not (parent == config or (isinstance(parent, str) and os.path.exists(parent)
                                 and os.path.samefile(parent, config))):
        sys.exit(f"[flowrdm] error: {base} extends {parent!r}, not CONFIG={config!r}; "
                 "resume with the original CONFIG or start a new RUN_NAME / SEED")
    sys.exit(0)
if mode == "base":  # written once at the first chunk; every later chunk extends it
    dest, config, name, seed, output_dir, job = args
    text = (f"# run base config, generated by scripts/flowrdm/train_slurm.sbatch (job {job})\n"
            f"extends: {q(config)}\nname: {q(name)}\nseed: {int(seed)}\nruntime:\n  output_dir: {q(output_dir)}\n")
else:  # chunk: explicit artifact steps must lie within this job's --max-updates; keep the recipe's in (S0, MAX]
    from visual_rl.config import _read  # the merged extends chain, without ${VAR} expansion

    dest, base, s0, mx, job, keep = args
    s0, mx = int(s0), int(mx)
    document = _read(Path(base))
    evals = (document.get("evaluation") or {}).get("at_updates") or []
    ckpts = (document.get("runtime") or {}).get("checkpoint_at_updates") or []
    text = (f"# chunk {s0} -> {mx} (job {job}), generated by scripts/flowrdm/train_slurm.sbatch\n"
            f"extends: {q(base)}\nruntime:\n"
            f"  checkpoint_at_updates: {q(sorted({int(s) for s in ckpts if s0 < int(s) <= mx} | {mx}))}\n")
    if keep:
        text += f"  checkpoint_keep: {int(keep)}\n"
    if evals:  # scheduled evaluations inside this chunk (any listed step also enables an eval at the chunk end)
        text += f"evaluation:\n  at_updates: {q(sorted({int(s) for s in evals if s0 < int(s) <= mx}))}\n"
temporary = Path(dest + ".tmp")
temporary.write_text(text)
temporary.replace(dest)
PYEOF
}

# ---- budget --------------------------------------------------------------------------------------------------------
S0=$(step)
isint "$S0" || die "cannot read the checkpoint step from $RUN/checkpoints/latest.json"
[ -n "${TOTAL:-}" ] \
  || die "set TOTAL, the run's total optimizer updates (500 for the FlowRDM recipes)"
{ isint "$TOTAL" && [ "$TOTAL" -ge 1 ]; } || die "TOTAL must be a positive integer (got '$TOTAL')"
[ "$LOCAL" != 1 ] || CHUNK=${CHUNK:-$TOTAL}
[ -n "${CHUNK:-}" ] || die "set CHUNK (optimizer updates per job, sized to the time limit of a job)"
{ isint "$CHUNK" && [ "$CHUNK" -ge 1 ]; } || die "CHUNK must be a positive integer (got '$CHUNK')"
[ $((TOTAL % UPR)) -eq 0 ] && [ $((CHUNK % UPR)) -eq 0 ] \
  || die "TOTAL=$TOTAL and CHUNK=$CHUNK must be multiples of UPDATES_PER_ROLLOUT=$UPR (rollout boundaries)"
if [ "$S0" -ge "$TOTAL" ]; then say "$RUN_NAME s$SEED is already at step $S0 >= TOTAL=$TOTAL"; exit 0; fi
MAX=$(( S0 + CHUNK < TOTAL ? S0 + CHUNK : TOTAL ))
say "steps $S0 -> $MAX of $TOTAL"

# ---- generated configs (DRY: in a temporary directory) -------------------------------------------------------------
GEN=$OUT
if [ "$DRY" = 1 ]; then GEN=$(mktemp -d "${TMPDIR:-/tmp}/flowrdm_dry.XXXXXX") || die "mktemp failed"; fi
if [ "$S0" -eq 0 ]; then
  if [ -e "$OUT" ]; then
    if [ "$DRY" = 1 ]; then
      say "DRY: would move the checkpoint-less $OUT aside to $OUT.prev_$JOB_ID"
    else
      if [ -e "$RUN/.owner.lock" ] && command -v flock >/dev/null 2>&1 && ! flock -n "$RUN/.owner.lock" true; then
        die "a job is training in $RUN and has no checkpoint yet; wait for it or use another RUN_NAME / SEED"
      fi
      mv "$OUT" "$OUT.prev_$JOB_ID" || die "cannot move $OUT aside"
      say "no checkpoint: moved $OUT aside to $OUT.prev_$JOB_ID (kept)"
    fi
  fi
  mkdir -p "$GEN" || die "cannot create $GEN"
  BASE=$GEN/base.yaml
  gen_yaml base "$BASE" "$CONFIG" "$RUN_NAME-s$SEED" "$SEED" "$RUN" "$JOB_ID" || die "cannot write $BASE"
  RESUME=()
else
  BASE=$OUT/base.yaml
  [ -f "$BASE" ] || die "$RUN has a checkpoint but $BASE is missing"
  gen_yaml check "$BASE" "$CONFIG" || exit 2
  RESUME=(--resume latest --resume-rewind)
fi
CFG=$GEN/chunk_${S0}_${MAX}.yaml
gen_yaml chunk "$CFG" "$BASE" "$S0" "$MAX" "$JOB_ID" "$CKPT_KEEP" || die "cannot write $CFG"
for f in "$BASE" "$CFG"; do echo "---- $f"; cat "$f"; done

# ---- commands ------------------------------------------------------------------------------------------------------
TRAIN=("${PY[@]}" -m visual_rl.train --config "$CFG" --nproc-per-node "$GPN" --max-updates "$MAX"
       ${RESUME[@]+"${RESUME[@]}"})
# srun task: one launcher per node. The node rank is the position of this host in the SAME hostlist that chose MASTER (its first entry), not
# $SLURM_NODEID: srun's task numbering can differ from the hostlist order, and torchrun's static
# rendezvous hosts the TCPStore on node rank 0 at --master-addr, so the two must agree or every worker waits for a store nobody serves.
NODE_CMD='cd "$1" && shift; if [ -n "${SLURM_JOB_NODELIST:-}" ]; then r=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -n -x -m1 "$(hostname -s)" | cut -d: -f1); [ -n "$r" ] || { echo "[flowrdm] error: $(hostname -s) is not in the hostlist $SLURM_JOB_NODELIST" >&2; exit 2; }; r=$((r - 1)); else r=${SLURM_NODEID:-0}; fi; exec "$@" --node-rank "$r"'
if [ "$LOCAL" != 1 ]; then
  if [ -n "${SLURM_JOB_NODELIST:-}" ]; then MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
  else MASTER="<first node of the allocation>"; fi
  [ -n "$MASTER" ] || die "cannot resolve the master node"
  if isint "$JOB_ID"; then PORT=${MASTER_PORT:-$((20000 + JOB_ID % 20000))}; else PORT=${MASTER_PORT:-29500}; fi
  TRAIN+=(--nnodes "$NN" --master-addr "$MASTER" --master-port "$PORT" --preparation-run-id "flowrdm-$JOB_ID")
  CPT=${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-}}  # give the one task per node every allocated CPU
  SRUN=(srun --ntasks="$NN" --ntasks-per-node=1 --kill-on-bad-exit=1 ${CPT:+--cpus-per-task="$CPT"})
fi
NEXT_ENV=(FLOWRDM_ENV="$FLOWRDM_ENV" CONFIG="$CONFIG" TOTAL="$TOTAL" CHUNK="$CHUNK" SEED="$SEED" RUN_NAME="$RUN_NAME"
          CHAIN_LEFT=$((CHAIN_LEFT - 1)) CKPT_KEEP="$CKPT_KEEP" UPDATES_PER_ROLLOUT="$UPR")
next_args() {  # continuation: same name / nodes / account / partition / QOS / GPUs / time limit / log directory
  local info tl so extra=()
  NEXT_ARGS=(--parsable -J "${SLURM_JOB_NAME:-flowrdm_train}" -N "$NN" --dependency="afterany:$JOB_ID")
  [ -z "${SLURM_JOB_ACCOUNT:-}" ] || NEXT_ARGS+=(-A "$SLURM_JOB_ACCOUNT")
  [ -z "${SLURM_JOB_PARTITION:-}" ] || NEXT_ARGS+=(-p "$SLURM_JOB_PARTITION")
  [ -z "${SLURM_JOB_QOS:-}" ] || NEXT_ARGS+=(-q "$SLURM_JOB_QOS")
  [ -z "${SLURM_JOB_RESERVATION:-}" ] || NEXT_ARGS+=(--reservation "$SLURM_JOB_RESERVATION")
  [ -z "${SLURM_GPUS_PER_NODE:-}" ] || NEXT_ARGS+=(--gpus-per-node "$SLURM_GPUS_PER_NODE")
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    info=$(timeout 60 scontrol show job "$SLURM_JOB_ID" 2>/dev/null || true)
    tl=$(grep -o 'TimeLimit=[^ ]*' <<< "$info" | head -n 1 | cut -d= -f2)
    so=$(grep -o 'StdOut=[^ ]*' <<< "$info" | head -n 1 | cut -d= -f2)
    [ -z "$tl" ] || [ "$tl" = UNLIMITED ] || NEXT_ARGS+=(-t "$tl")
    [ -z "$so" ] || NEXT_ARGS+=(-o "$(dirname "$so")/%x_%j.log")
  fi
  read -r -a extra <<< "${CHAIN_SBATCH_ARGS:-}"
  NEXT_ARGS+=(${extra[@]+"${extra[@]}"} "$VISUAL/scripts/flowrdm/train_slurm.sbatch")
}
CHAIN=0
[ "$LOCAL" = 1 ] || [ "$CHAIN_LEFT" -eq 0 ] || [ "$MAX" -ge "$TOTAL" ] || CHAIN=1
if [ "$CHAIN" = 1 ] && [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then  # a requeued job: its first start queued one
  say "job restarted ${SLURM_RESTART_COUNT}x: not queueing a second continuation"; CHAIN=0
fi

if [ "$DRY" = 1 ]; then
  say "DRY: resolving $CFG"
  pyrun - "$CFG" "$MAX" "$WORLD" "$TOTAL" <<'PYEOF' || die "DRY check failed (see above)"
import os
import sys
from pathlib import Path

from visual_rl.config import ConfigError, load_config
from visual_rl.prepare_assets import plan_environment, validate_bindings

cfg, mx, world, total = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
try:  # what visual-rl does before it prepares assets (network-free)
    plan = plan_environment(cfg)
    c = load_config(cfg, {"training": {"max_updates": mx}})
    validate_bindings(c, plan)
except (ConfigError, OSError) as exc:
    sys.exit(f"[dry] {type(exc).__name__}: {exc}")
p, k = c.sampling.prompts_per_rollout, c.sampling.samples_per_prompt
print(f"[dry] {c.name}: {c.algorithm.name} / {c.model.name} / reward {c.reward.name}; "
      f"P={p} x K={k} over {world} ranks; max_updates={c.training.max_updates}")
print(f"[dry] checkpoints at {list(c.runtime.checkpoint_at_updates)} (every {c.runtime.checkpoint_every}, "
      f"keep {c.runtime.checkpoint_keep}); eval every {c.evaluation.every_updates} at "
      f"{list(c.evaluation.at_updates)}; log {c.runtime.log}; output {c.runtime.output_dir}")
problems = []
if c.runtime.distributed == "none":
    problems.append("runtime.distributed is none; the launchers start one worker per GPU")
if p % world:
    problems.append(f"P={p} prompts do not divide over {world} ranks")
a = c.algorithm.options
if c.algorithm.name == "diffusionart":  # mirrors the trainer's start-up checks
    updates = a.get("updates_per_rollout", 2)
    if total % updates or mx % updates:
        problems.append(f"TOTAL={total} and this chunk's end {mx} must be multiples of {updates} optimizer steps per "
                        "rollout (resume needs a rollout boundary)")
    if "flowrdm" in a and not p % world:
        from visual_rl import flowrdm

        try:
            flowrdm.check_layout(c, local_prompts=p // world, world_size=world)
        except ValueError as exc:
            problems.append(str(exc))
        settings = flowrdm.parse(a)
        print(f"[dry] flowrdm: entries {list(settings.keys)}, kernel {settings.kernel}, field {settings.field}, "
              f"gradient path {settings.gradient_path}")
planned = set()
for kind, entries in (("model", plan[0]), ("prompts", plan[1])):
    for entry, destination in entries:
        planned.add(str(destination))
        status = "present" if destination.exists() else "will be downloaded"
        print(f"[dry] {kind} {entry.get('env')} -> {destination}: {status}")
if os.environ.get("HF_HUB_OFFLINE", "0") not in ("", "0") and any(
        not destination.exists() for _, destination in [*plan[0], *plan[1]]):
    problems.append("HF_HUB_OFFLINE is set but some assets still need downloading")
paths = {"model.checkpoint": c.model.checkpoint, "reward.checkpoint": c.reward.checkpoint,
         "reward.options.worker_python": c.reward.options.get("worker_python"),
         "data.manifest": c.data.manifest if c.data else None,
         "evaluation.manifest": c.evaluation.manifest if c.evaluation.enabled else None}
for label, value in paths.items():
    if isinstance(value, str) and value and value not in planned and not Path(value).exists():
        problems.append(f"{label} does not exist: {value}")
if c.runtime.log == "wandb":
    from visual_rl.wandb_export import validate_credentials

    try:
        validate_credentials(mode=c.runtime.wandb.get("mode"))
    except ConfigError as exc:
        problems.append(str(exc))
for problem in problems:
    print(f"[dry] PROBLEM: {problem}")
sys.exit(1 if problems else 0)
PYEOF
  say "DRY: generated files are in $GEN (a real job writes them to $OUT)"
  if [ "$LOCAL" = 1 ]; then
    say "DRY: would run in $VISUAL:"; show "${TRAIN[@]}"
  else
    say "DRY: would run (one task per node; node rank = position of the host in the hostlist, MASTER first):"
    printf ' %q' "${SRUN[@]}"; printf " bash -c '%s' flowrdm-node" "$NODE_CMD"; show "$VISUAL" "${TRAIN[@]}"
  fi
  if [ "$CHAIN" = 1 ]; then
    next_args; say "DRY: would queue the continuation:"; show env "${NEXT_ENV[@]}" sbatch "${NEXT_ARGS[@]}"
  fi
  exit 0
fi

# ---- continuation (queued before training, so the chain survives a job killed at its time limit) ------------------
NEXT=
if [ "$CHAIN" = 1 ]; then
  next_args
  if NEXT=$(env "${NEXT_ENV[@]}" sbatch "${NEXT_ARGS[@]}"); then
    NEXT=${NEXT%%;*}
    say "continuation $NEXT queued (CHAIN_LEFT=$((CHAIN_LEFT - 1)))"
  else
    NEXT=; say "warning: queueing the continuation failed; training this chunk anyway (resubmit to continue)"
  fi
fi

# ---- train ---------------------------------------------------------------------------------------------------------
T0=$(date +%s)
if [ "$LOCAL" = 1 ]; then
  say "launch:"; show "${TRAIN[@]}"
  (cd "$VISUAL" && exec "${TRAIN[@]}")
else
  say "launch (one task per node):"; show "${TRAIN[@]}"
  "${SRUN[@]}" bash -c "$NODE_CMD" flowrdm-node "$VISUAL" "${TRAIN[@]}"
fi
RC=$?
S1=$(step); isint "$S1" || S1=$S0
say "trainer exit $RC after $(( $(date +%s) - T0 )) s; checkpoint step $S0 -> $S1 (target $MAX)"; date
if [ -n "$NEXT" ] && [ "$S1" -le "$S0" ]; then
  scancel "$NEXT" && say "no progress: continuation $NEXT cancelled"
fi
exit $RC
