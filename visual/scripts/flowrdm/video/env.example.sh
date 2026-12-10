# Site environment of the FlowRDM video launchers. Copy, fill in, and pass as FLOWRDM_ENV=/abs/path/env.sh.
# Every path is yours to choose; nothing here is specific to a cluster. A recipe reads the variables of its own
# experiment only; the Cosmos3 variables differ between the experiments (Super and Nano, simulated clips and test
# time), so keep one env file per experiment.

export FLOWRDM_REPO=/path/to/FlowRDM                       # checkout of this repository
export PYTHON_BIN=/path/to/video-env/bin/python            # Python of the video environment (visual/VIDEO.md, Environment)
export OUTPUT_ROOT=/path/to/outputs                        # run directories: $OUTPUT_ROOT/<run>_s<seed>/
export GPUS_PER_NODE=4
export HF_HOME=/path/to/hf_home
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}                 # compute nodes read local snapshots only

# ---- Wan2.2 text-to-video (wan22_*.yaml) ---------------------------------------------------------------------------
export WAN22_MODEL=/path/to/Wan2.2-TI2V-5B-Diffusers       # snapshot of Wan-AI/Wan2.2-TI2V-5B-Diffusers
export WAN22_REVISION=<revision of the snapshot>
# VideoReward and its model code, as for the video recipes of DiffusionART (visual/docs/paper-video.md)
export DANCEGRPO_ROOT=/path/to/DanceGRPO
export VIDEO_REWARD_MODEL=/path/to/VideoReward
export VIDEO_REWARD_BACKBONE=/path/to/Qwen2-VL-2B-Instruct
export EXTRA_PYTHONPATH=$DANCEGRPO_ROOT                    # appended to PYTHONPATH on every node
# prompts with cached text embeddings (video/README.md, "Wan2.2 with VideoReward"), each with its SHA-256
export WAN22_TRAIN_MANIFEST=/path/to/wan22-train/prompts.jsonl
export WAN22_TRAIN_SHA256=<sha256 of the manifest>
export WAN22_EVAL_MANIFEST=/path/to/wan22-eval/prompts.jsonl
export WAN22_EVAL_SHA256=<sha256 of the manifest>
# the release-setting recipes (wan22_release_*.yaml): extended prompts (video/README.md, "Wan2.2 at its release
# setting") and the HPSv3 scorer
export WAN22_RELEASE_TRAIN_MANIFEST=/path/to/wan22-release-train/prompts.jsonl
export WAN22_RELEASE_TRAIN_SHA256=<sha256 of the manifest>
export WAN22_RELEASE_EVAL_MANIFEST=/path/to/wan22-release-eval/prompts.jsonl
export WAN22_RELEASE_EVAL_SHA256=<sha256 of the manifest>
export HPSV3_MODEL=/path/to/HPSv3.safetensors              # the released HPSv3 checkpoint
export HPSV3_BASE=/path/to/Qwen2-VL-7B-Instruct            # its Qwen2-VL-7B base model (config, tokenizer, processor)

# ---- Cosmos3 video-to-video (cosmos3_*.yaml) -----------------------------------------------------------------------
export COSMOS3_MODEL=/path/to/Cosmos3-Nano                 # snapshot of the Cosmos3 model of the recipe (Nano or Super)
export COSMOS3_REVISION=<revision of the snapshot>
# inputs with cached conditioning for this model (video/README.md, "World model"), with the SHA-256
export COSMOS3_TRAIN_MANIFEST=/path/to/cosmos3-inputs/prompts.jsonl
export COSMOS3_TRAIN_SHA256=<sha256 of the manifest>
# the reference of the physics reward: the continuations of the simulated clips (video/world_model/simulated_clips.py),
# or the motion masks of the base-model samples at test time (video/world_model/reference_cache.py)
export COSMOS3_REFERENCE=/path/to/reference
export COSMOS3_REFERENCE_REVISION=reference                # a label recorded with the run
# test time only: the latents of the base-model samples for the flow-matching term (video/world_model/sample_cache.py)
export COSMOS3_BASE_SAMPLES=/path/to/base-samples

# ---- optional ------------------------------------------------------------------------------------------------------
# Extra srun flags, for example the flags that start a container on every node:
# export SRUN_ARGS="--container-image=/path/to/image.sqsh --container-mounts=/data:/data"
# A file that every node sources before it starts the trainer (inside the container, if SRUN_ARGS starts one):
# export NODE_ENV=/path/to/node_env.sh
# Network interfaces for multi-node runs, if the defaults pick the wrong one:
# export NCCL_SOCKET_IFNAME=...
# export GLOO_SOCKET_IFNAME=...
