# Launchers

| File | Use |
|---|---|
| `env.example.sh` | Site settings: copy, fill in, pass as `FLOWRDM_ENV` |
| `train_slurm.sbatch` | Multi-node training under Slurm, in chunks that resume and chain themselves |
| `train_local.sh` | The same run logic on one machine |
| `weights.py` | The released adapters: `list`, `download` (every file checked against the repository's manifest), `check` |
| `generate.py` | Images for given prompts from an adapter or from the base model, with the sampler settings of the evaluations |
| `evaluate.sh` | The evaluation of a training run on an adapter, one process per GPU of one machine |

A run lives in `$OUTPUT_ROOT/<RUN_NAME>_s<SEED>/`: `base.yaml` (the recipe with the run's name, seed and output
directory), one `chunk_<from>_<to>.yaml` per job, and `run/`, the trainer's output (`metrics.jsonl`, `evaluation/`,
`checkpoints/`, `flowrdm/` with the bandwidths fixed at the first rollout). Submitting the same command again after a
job has ended resumes from the latest checkpoint; `CHAIN_LEFT` queues the continuations in advance. Size `CHUNK` so that
one job fits its time limit: an update costs about 35 s on 24 H100 GPUs for SD3.5-Medium and about 60 s for FLUX.1-dev,
plus an evaluation every 50 updates. `DRY=1` prints the generated files and the commands, resolves the recipe and checks the
GPU layout without starting anything. The header of `train_slurm.sbatch` lists every variable.

`evaluate.sh` writes `$OUTPUT_ROOT/eval_<adapter>/run/evaluation/step-<update>/adapter/` (one image per evaluation row,
`manifest.json`, `summary.json`, as a training run does) and `$OUTPUT_ROOT/eval_<adapter>/logs/`, and prints the rewards
next to those stored with the adapter. Running it again continues a stopped evaluation. [`../../FLOWRDM.md`](../../FLOWRDM.md)
(Released weights) has the commands.
