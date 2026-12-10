# Recipes of the driving experiment

One file per reported row; `flowrdm_driving.train.Recipe` documents every key. All rows train for 101 updates of 256
plans with AdamW, a warm-up and a cosine schedule: one pass over the 25,662 scored plans of the library. The two
flow-matching rows repeat their 8,289 passing plans about three times.

| File | Row | Method | What differs from `flowrdm.yaml` |
|---|---|---|---|
| [`flowrdm.yaml`](flowrdm.yaml) | FlowRDM (ours): Frenet, linear kernel; rows two and three of the group-formation table on other libraries | `flowrdm` | |
| [`gaussian_kernel.yaml`](gaussian_kernel.yaml) | Gaussian kernel | `flowrdm` | directions with the Gaussian kernel, bandwidth 3.96 m |
| [`cartesian_waypoints.yaml`](cartesian_waypoints.yaml) | Cartesian waypoints | `flowrdm` | directions from the positions at the eight horizons |
| [`rewards_as_witness.yaml`](rewards_as_witness.yaml) | Rewards as witness | `flowrdm` | directions from the rewards, without a representation |
| [`passing_plans_only.yaml`](passing_plans_only.yaml) | Passing plans only | `flow_matching` | flow matching on the passing plans; no directions |
| [`recorded_trajectory_target.yaml`](recorded_trajectory_target.yaml) | Recorded trajectory as target | `flow_matching` | flow matching toward the recorded trajectory |
| [`nft.yaml`](nft.yaml) | DiffusionNFT | `nft` | its loss on fresh noise; no loss weight, no trust region |
| [`flow_grpo.yaml`](flow_grpo.yaml) | Flow-GRPO | `flow_grpo` | clipped policy gradient on one stored sampler transition per plan |
| [`fpo.yaml`](fpo.yaml) | FPO++ | `fpo` | per-sample ratio of flow-matching losses; learning rate 1e-5 |

The header of each `flowrdm` recipe gives the `build_directions` command of its directions.
