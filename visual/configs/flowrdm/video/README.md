# FlowRDM video recipes

The recipes of the reported rows; [`../../../../video/README.md`](../../../../video/README.md) pairs each with its
number in the paper. The `algorithm.options.flowrdm` block is documented in
[`../../../src/visual_rl/flowrdm/video/settings.py`](../../../src/visual_rl/flowrdm/video/settings.py). `flowrdm` is
FlowRDM with latent and video entries, `latent` is FlowRDM with the latent entries alone, and `art` is DiffusionART in
the same loop (the linear kernel on the latent).

| File | Model | Reward | What |
|---|---|---|---|
| `wan22_videoreward_flowrdm.yaml`, `wan22_videoreward_art.yaml` | Wan2.2-TI2V-5B, 480 x 832 | VideoReward | FlowRDM and DiffusionART, 64 GPUs |
| `wan22_videoreward_grpo_fast.yaml`, `wan22_videoreward_nft.yaml` | Wan2.2-TI2V-5B, 480 x 832 | VideoReward | Flow-GRPO-Fast and DiffusionNFT with the settings of the DiffusionART paper for HunyuanVideo, 32 GPUs |
| `wan22_release_flowrdm.yaml`, `wan22_release_art.yaml` | Wan2.2-TI2V-5B at its release setting | HPSv3 and VideoReward text alignment | FlowRDM, the model compared with Wan2.2, and DiffusionART with the same settings |
| `cosmos3_super_{flowrdm,latent,art}.yaml` | Cosmos3-Super | Physics-IQ score against the simulated continuation | the three runs of the Super rows and of their average |
| `cosmos3_nano_{flowrdm,latent,art}.yaml` | Cosmos3-Nano | Physics-IQ score against the simulated continuation | the three runs of the Nano rows and of their average |
| `cosmos3_nano_test_time_{flowrdm,latent,art}.yaml` | Cosmos3-Nano | agreement with samples of the base model | the test-time rows |
| `_wan22_videoreward.yaml`, `_wan22_release.yaml`, `_cosmos3_simulated.yaml`, `_cosmos3_test_time.yaml` | | | fragments shared by the recipes of an experiment |

`training.max_updates` of a recipe is the budget of the paper's row, and `seed` its seed; the launchers
([`../../../scripts/flowrdm/video/`](../../../scripts/flowrdm/video)) take the budget of a run from `TOTAL`. A recipe
reads its model, reward and data paths from the environment (`scripts/flowrdm/video/env.example.sh`).
