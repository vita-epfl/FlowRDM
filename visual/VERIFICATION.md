# Verification of the text-to-image code

The results of the paper were produced with research code that carried many more options and is kept outside this
repository. This file records how the code in this directory was checked against it.

## 1. The same toy run in both codes

A recipe at toy size (a tiny SD3 or FLUX transformer with LoRA, a tiny CLIP model as the reward, 2 to 8 prompts with 4
samples, 3 sampler steps, 4 to 8 updates, seed 17) was run on CPU in the research code and in this code, with the options
written in each code's own names. Compared: the trained LoRA weights and the logged loss, gradient norm and reward of
every update.

| Runner | Case | Result |
|---|---|---|
| single device | text features + latent, Gaussian kernel (the FlowRDM recipe) | equal |
| single device | the same with one pull-back per entry (`normalize_entries`) | equal |
| single device | text + image features + latent, joint and per-entry pull-back | equal |
| single device | text features + latent, linear kernel | equal |
| single device | latent only, Gaussian kernel; latent only, linear kernel | equal |
| single device | text features without the latent | equal |
| single device | drifting field | equal |
| single device | adjoint pass | equal |
| single device | forward process | equal |
| single device | image features, 2 of 4 samples and 2 of 3 sampler steps trained | equal |
| two ranks | stochastic sampler | equal |
| two ranks | one prompt group per rank (padded windows), group selection on | equal |
| two ranks | FLUX: image features with per-entry pull-back, trained subset, padded windows, group selection, KL term with its calibration | equal |
| two ranks | FLUX, deterministic sampler | equal |
| two ranks | rewards cut to 0 / 1, so that group selection carries prompts over | equal |
| two ranks | adjoint pass on stochastic sampler steps | equal |

"Equal" means a maximum absolute difference of 0 in every weight and every logged value.

## 2. The recipes against the settings of the paper's runs

Every run of the paper stored its resolved configuration. Each recipe in `configs/flowrdm/` and each released baseline
recipe was loaded as the trainer loads it and compared key by key with the stored configuration of its run, after
translating the research option names and filling in the research defaults of the options that a run left unset. All
21 recipes agree in model, LoRA, reward, sampler, optimizer, data and evaluation settings and in the FlowRDM options.
The six baseline runs equal the released DiffusionART recipes key for key.

## 3. The real models against the paper's runs

Each recipe was started with `scripts/flowrdm/train_slurm.sbatch` on the paper's GPU layout and seed and compared
with the first updates of the paper's run. Differences are relative.

| Recipe | GPUs | Bandwidths of all ranks | Evaluation at update 0 | Rewards of the first rollout | Loss, update 1 | Loss, update 2 |
|---|---|---|---|---|---|---|
| `sd3_geneval_flowrdm` | 24 | 96 values equal | equal | equal | 2.5e-9 | 4.2e-4 |
| `sd3_multireward_flowrdm` | 24 | 96 values equal | equal | equal (all four) | 7e-11 | 9e-4 |
| `flux_multireward_flowrdm` | 48 | 96 values equal | equal | equal (all four) | 3.9e-10 | 5.1e-3 |

For the FLUX.1-dev recipe the mean-token calibration (1,536 base-model samples: mean, covariance and chance level) and
the KL term of the first update also equal the paper run's. On one prompt group of the real FLUX.1-dev, sampled as a
rank of the paper's run samples it, the directions of the two codes differ by 1.3e-7 in relative Frobenius norm and the
loss of every trained state by at most 1.2e-7.

After the first update, two runs of one code, configuration and seed no longer agree to more digits: two runs of the
research code differ by 4e-4 in the loss of update 2 and have mean GenEval rewards of 0.069 and 0.061 in the second
rollout, and this code against the paper's run gives 4.2e-4 and 0.047 against 0.043. On FLUX.1-dev a second run of the
research code differs from the paper's run by 2.6e-3 in the loss of update 2.

## 4. The released weights

The adapters of the weight repository (`FLOWRDM.md`, Released weights) are the policies of the paper's runs at the
update of the reported evaluation.

- **Files.** Each adapter was exported from the checkpoint of the paper's run, and its LoRA tensors equal the
  checkpoint's by name, shape, type and value, bit for bit (382 tensors on SD3.5-Medium, 684 on FLUX.1-dev).
- **Download.** `scripts/flowrdm/weights.py download --all` and `check` on the repository: every file has the size and
  SHA256 of the manifest and equals the uploaded file byte for byte.
- **Evaluation.** `scripts/flowrdm/evaluate.sh` on the downloaded adapters, on one node with 8 GPUs and the row split
  of the training run (`SHARDS=24`, FLUX.1-dev `SHARDS=48`), against the evaluation that the paper's run stored at that
  update:

| Adapter | Paper's run | Downloaded adapter | Images equal to the run's files | Per-image rewards equal |
|---|---|---|---|---|
| `sd3_multireward_flowrdm` | 3.2149 | 3.2149 | 2,212 of 2,212 | 2,212 |
| `flux_multireward_flowrdm` | 3.1983 | 3.1983 | 2,212 of 2,212 | 2,212 |
| `sd3_geneval_flowrdm` | 0.9410 | 0.9410 | 2,212 of 2,212 | 2,212 |
| `sd3_geneval_flowrdm_selection` | 0.9667 | 0.9667 | 2,212 of 2,212 | 2,212 |

  The four rewards of the two multi-reward adapters and the GenEval statistics per tag also equal the run's in every
  digit. With `SHARDS=8` on `sd3_geneval_flowrdm`, 2,200 images are the run's files, 12 differ (they are sampled in a
  batch of another size), and every per-image reward and the mean, 0.9410, are unchanged.
- **Generation.** `scripts/flowrdm/generate.py` on the downloaded adapters and on the two base models draws the prompts
  of the figure in `FLOWRDM.md`, four samples each, with the adapter attached to the diffusers pipeline.

## 5. Tests

`tests/test_flowrdm.py` (28 tests), `tests/test_flowrdm_weights.py` (11 tests) and `../tests/test_method.py` (22 tests)
pass. The weight tests train a small model with FlowRDM, export its adapter, and require that the evaluation of the
adapter gives the scores of the run's own evaluation.

The whole test suite of DiffusionART, without the tests that need real model assets, was run on this tree and on the
unchanged import of DiffusionART, each in one process on a GPU node. Every one of the 2,840 tests has the same outcome
on both: 2,745 pass, 48 are skipped, and the same 47 fail in this setting (tests of the MiniMax-H3 runtime, which must
configure the device before another test initializes it, tests of the FLUX runners, and the tracker export, which needs
a git checkout). The image and video backends of DiffusionART import without the `flowrdm` package and their tests
pass without it: a recipe without a `flowrdm` block does not load the FlowRDM code.
