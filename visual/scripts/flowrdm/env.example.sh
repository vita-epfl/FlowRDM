# Site environment of the FlowRDM image launchers. Copy, fill in, and pass as FLOWRDM_ENV=/abs/path/env.sh.
# Every path is yours to choose; nothing here is specific to a cluster.

export FLOWRDM_REPO=/path/to/FlowRDM                       # checkout of this repository
export PYTHON_BIN="$FLOWRDM_REPO/visual/.venv/bin/python"  # Python of the training environment (visual/README.md, Quick Start)
export OUTPUT_ROOT=/path/to/outputs                        # run directories: $OUTPUT_ROOT/<run>_s<seed>/
export GPUS_PER_NODE=8

# Assets. visual-rl downloads the prompt manifests and the model snapshots that a recipe lists under `assets:` into
# VISUAL_RL_ASSET_ROOT and HF_HOME; set HF_HUB_OFFLINE=1 on compute nodes without network after a first preparation.
export VISUAL_RL_ASSET_ROOT=/path/to/assets
export HF_HOME=/path/to/hf_home
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}

# GenEval reward (visual/docs/geneval.md): the reward bundle and the Python of its worker environment.
export GENEVAL_MANIFEST="$VISUAL_RL_ASSET_ROOT/geneval/manifest.json"
export GENEVAL_MANIFEST_SHA256=<sha256 of the manifest>
export GENEVAL_PYTHON=/path/to/geneval-env/bin/python

# Logging. The recipes log to Weights & Biases, as the released DiffusionART recipes do (visual/docs/logging.md):
# log in once with `wandb login` or set WANDB_API_KEY, or record offline with WANDB_MODE=offline. To write files
# only, extend a recipe with `runtime: {log: jsonl}`.
# export WANDB_MODE=offline
# Gated model weights (SD3.5-Medium, FLUX.1-dev) need a Hugging Face login for the first download: `hf auth login`.
# Optional: network interfaces for multi-node runs, if the defaults pick the wrong one.
# export NCCL_SOCKET_IFNAME=...
# export GLOO_SOCKET_IFNAME=...
