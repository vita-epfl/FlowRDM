# Verification of the driving code

The driving results of the paper were produced with a policy, a trainer and a data pipeline that are not public. This
file records how the code in this directory was checked against that code and against the stored runs of the paper.

## 1. The directions on the library of the paper

For the 1,788 states and 25,662 scored plans of the paper's runs, the directions were computed again from the stored
plans (actions, plan positions, rewards and routes) with `frenet_features`, `cartesian_features` and
`group_directions`, and compared with the directions that the runs trained on, which are stored in single precision
with unit root mean square.

| Recipe | Groups with a direction, both codes | Largest absolute difference of an element |
|---|---|---|
| `flowrdm.yaml` (Frenet, linear kernel) | 1,788 | 2.4e-7 |
| `gaussian_kernel.yaml` | 1,788 | 2.4e-7 |
| `cartesian_waypoints.yaml` | 1,788 | 2.3e-7 |
| `rewards_as_witness.yaml` | 1,788 | 2.4e-7 |

The comparison used the arc scale and the bandwidth of the runs, 0.7756988321518206 and 3.9571187916373436 m, which
the commands in the recipe headers pass. `frenet.arc_scale` and `directions.feature_bandwidth` on the same plans give
0.7759 and 3.958 m; the runs estimated their values on plan positions decoded again from the actions.

## 2. The losses against the training code

**Reference implementations.** The tests of the training code hold a double-precision implementation of each loss,
which they compare with the loss of the trainer on the policy. The functions of `losses.py` were compared with these
implementations on random velocities: five cases of 64 plans, with velocity changes from zero to beyond the trust
region.

| Loss | Difference to the reference |
|---|---|
| `flowrdm_loss` | mean loss within 7e-9; the same plans dropped by the trust region in every case (0, 0, 24, 48 and 54 of 64) |
| `nft_loss` | mean loss within 3e-8 |
| `flow_grpo_loss` | relative difference at most 2.2e-7 |
| `fpo_loss` | relative difference at most 3.4e-5 |

**The logs of the two FlowRDM runs of the paper.** Each run logs one line per plan of its first process: 3,232 lines
with the noise level, the change of the velocity from the base policy, the trust-region statistic, whether the plan
was dropped, and its loss.

- From the logged velocity change and noise level, `reference_sampler_kl` gives the logged statistic to the printed
  digits in all 3,168 lines with a velocity change, in both runs (largest relative difference 1.3e-4).
- The plans that the rule of `flowrdm_loss` drops are the plans that the runs dropped: no line differs in either run
  (1,882 and 1,917 plans dropped).
- In the first two updates the loss of every plan equals its noise level and the velocity change is zero. This is
  what `flowrdm_loss` gives at the base policy with a unit direction, and what the schedule implies: the first update
  has learning rate 0.
- The ten cached states of the sampling chain occur equally often (320 to 326 of the 3,232 lines each), as with one
  cached state per plan fixed by the index of the plan.

## 3. Schedule and recipes against the settings of the paper's runs

- `rows.learning_rate` gives the learning rate that the two FlowRDM runs logged for each of their updates (the 100
  logged values of each run agree to the printed digits).
- Every recipe was loaded with `Recipe.load` and compared with the resolved configuration that its run stored: updates,
  plans per update, learning rate, warm-up, floor of the cosine, weight decay, gradient clipping (and the betas and
  epsilon of AdamW, constants of `train.py`), and the settings of the method (step size, trust region and reference noise; `beta` of DiffusionNFT; clip
  range, KL weight, noise level and advantage clip of Flow-GRPO; clip, Huber delta and advantage clip of FPO++). The
  nine recipes equal the ten runs they were compared with (both seeds of `flowrdm.yaml`, one run of each other recipe).

## 4. The training loop

`train.py` was run on the toy policy with the settings of `toy.run` (the FlowRDM recipe with 100 updates of 64 plans),
with one process and with two processes (`torchrun`, gradients averaged over the processes). The trained weights of the two runs differ by at
most 3e-8, and the share of passing plans rises from 0.62 to 0.70. The tests run the other methods (DiffusionNFT,
Flow-GRPO, FPO++ and the two flow-matching rows) for four updates on a toy library, load the nine recipe files, and
build the directions of the four FlowRDM recipes.

## 5. What this code does not reproduce

- **Row order.** The runs of the paper drew the order of the plans with the sampler of their training framework.
  `rows.update_rows` draws its own seeded permutations, so a run with this code sees the plans in another order.
- **After the first pass.** The cached state of a plan and its fresh noise are fixed by the index of the plan. The
  loader of the paper's runs also takes the number of the pass; the two agree in the first pass, and the last of the
  101 updates starts a second one (194 of its 256 plans).
- **Passing plans only.** The run of the paper trained toward the plan positions encoded again by the action space of
  the policy, which differ from the sampled action for slow plans. `train.py` uses the field `plan_action` of a
  library for this and the sampled action where the library has no such field.
- **The policy and the simulator.** The conditioning and the forward pass of the expert, mixed precision, the action
  space, the replay of the plans and the closed-loop evaluation belong to the policy and to the simulator. This code
  was run with the toy policy; it was not run with the policy of the paper.

## 6. The post-trained weights of the public Alpamayo2-Edge

- **The files.** The four shards of the weight repository are the files that the closed-loop evaluations of the
  README's section on the public Alpamayo2-Edge read: the md5 of the first 64 MB that each evaluation job logged at its
  start equals that of the uploaded file. Every file on the Hub equals the upload (commit `c3092cc` of the weight
  repository: the four shards by the sha256 that the Hub records, the other files by their git blob id). The base shard
  on disk has the sha256 that the Hub records for `00001.safetensors` of the base revision.
- **What a shard holds.** Each has the 243 tensor names, shapes and types (bfloat16) of the base shard. All 237 expert
  tensors (198,769,666 parameters) differ from the base, the six backbone tensors are equal, and no value is
  non-finite.
- **The loader.** From an empty folder, `python -m flowrdm_driving.public_base --load` built and loaded the four
  checkpoint directories from the Hub cache, into which the first run of this check, with the loader before its last
  changes, had downloaded the post-trained shards and, at the pinned revision, the files of the base; every file
  equal to the manifest. A directory holds 11 files and no symbolic link: its two weight shards are hard links to the cache, the
  nine other files are copies. `public_base.load` loads with the released `alpamayo2_edge.checkpoint.load_model`,
  which requires every tensor and accepts none unexpected (2,651,163,378 parameters, evaluation mode, bfloat16). In
  each loaded policy all 243 tensors of the shard are present and equal, and the expert has 198,769,666 parameters.
- **The numbers.** The scores, the km per at-fault incident and the counts of at-fault incidents of the three
  evaluation tables were recomputed from the per-rollout results of the evaluation runs, the first development
  evaluation of the base from the per-rollout table of its pass. The scores on the 49 and the 826 scenarios and the
  counts of states and scenarios were recomputed from the libraries and the same results. The intervals are those
  that the scenario bootstrap of the comparisons printed.
- **Not checked here.** The closed-loop evaluation was not run again from a directory built by the loader. The
  training code of these checkpoints is not in this folder; the README's section lists its settings.

## 7. Tests

`tests/test_driving.py` (35 tests), `tests/test_public_base.py` (7 tests) and the tests of the `flowrdm` package,
`../tests/test_method.py`, pass.
