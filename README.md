<div align="center">

# FlowRDM

### Flow Model Post-Training as Representation Distribution Matching

Text-to-image &nbsp;·&nbsp; Video &nbsp;·&nbsp; Closed-loop driving &nbsp;·&nbsp; Robot control

[![arXiv: 2612.16508](https://img.shields.io/badge/arXiv-2612.16508-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.16508)
[![Papers with Code: SOTA on Physics-IQ Verified](https://paperswithcode.co/api/v1/papers/2612.16508/leaderboard-badge.svg?eval=52912&live=1)](https://paperswithcode.co/api/v1/papers/2612.16508/leaderboard-badge-link?eval=52912)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-216573?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml)

[**Method**](#method) &nbsp;·&nbsp; [**Quick start**](#quick-start) &nbsp;·&nbsp; [**Results**](#results) &nbsp;·&nbsp; [**Weights**](#released-weights) &nbsp;·&nbsp; [**Project page**](https://alan-lanfeng.github.io/FlowRDM-website/)

<br/>

<img src="assets/readme/teaser.png" width="100%" alt="Four panels. Text-to-image: SD3.5-Medium samples of the base model, DiffusionART, DiffusionNFT and FlowRDM for one prompt, and the total reward against GPU hours. Robot control: manipulation success and motion-tracking return against environment steps. Closed-loop driving: planned paths of the base policy and of FlowRDM in one scene, and the distance per at-fault event of five methods. World model: frames of a real clip, the base model and FlowRDM, and Physics-IQ Verified scores."/>

<sub><em><b>FlowRDM improves visual generation and embodied control.</b> Coral denotes FlowRDM; percentages give gains over the base models, and arrows show environment-step ratios to reach the final performance of FPO++.</em></sub>

</div>

---

FlowRDM post-trains a flow model with a reward that is used as a **black box**. In each round the model samples a
group of outputs for one condition, the rewards reweight the group into a target, and the samples are matched to that
target in a fixed feature space. Samples of a group interact through the kernel, so high-reward samples guide their
neighbours, and **no reward gradient or sampler likelihood** is needed. The same round applies to image and video
generators (a group = samples of one prompt) and to driving and robot policies (a group = actions sampled at one
visited state).

## Method

<p align="center">
  <img src="assets/readme/method.png" width="100%" alt="Three steps. a: six samples with uniform weights and the same samples reweighted by reward. b: the samples in a two-dimensional feature space with the MMD witness as shading and its gradient at every sample as an arrow. c: the pulled-back direction g shifts the velocity target v_old minus eta g, to which the network is fitted.">
</p>

One round, for every group:

1. **Build the reward-weighted target.** The rewards reweight the samples of the group; the reweighted group is the
   target.
2. **Match in feature space.** In a fixed representation `f = phi(x)`, every sample gets the direction `d` that lowers
   the discrepancy between the group and its target: the gradient of the MMD witness at the sample.
3. **Update the flow.** The directions are pulled back to the samples, `g = J_phi^T d`, and the network is fitted to
   the velocity targets `v_old - eta g`.

The same round in code:

```python
import flowrdm

alpha, active = flowrdm.centered_weights(rewards, groups, group_count)           # reward-weighted group minus the group
d, _ = flowrdm.witness_gradient(features, alpha, groups, group_count,            # feature-space direction of every sample
                                kernel="gaussian", bandwidth=h)
g = flowrdm.pull_back(phi, samples, d)                                           # matching direction: J_phi^T d
g, _ = flowrdm.normalize_group_rms(g, groups, group_count, active)
loss = flowrdm.regression_loss(v_theta, v_old, g, t, step_size=eta).mean()       # t * mean((v_theta - (v_old - eta g))^2)
```

[`docs/method.md`](docs/method.md) maps every equation of the paper to its function.

## Quick start

```bash
git clone https://github.com/vita-epfl/FlowRDM.git && cd FlowRDM
pip install -e .            # the flowrdm package (needs torch)
python examples/toy_2d.py
```

`examples/toy_2d.py` runs the lines above on a two-dimensional flow model and raises its mean reward from 0.45 to
above 0.9 within six rounds, in under a minute on a CPU.

```bash
pip install pytest numpy pyyaml
pytest tests driving/tests robot/tests      # the method, the driving part and the robot part on a CPU, about a minute
```

Each task has its own environment and its own guide:

| Task | Models | Guide |
|---|---|---|
| Text-to-image | SD3.5-Medium, FLUX.1-dev | [`visual/FLOWRDM.md`](visual/FLOWRDM.md) |
| Video | Wan2.2, Cosmos3 | [`visual/VIDEO.md`](visual/VIDEO.md), [`video/README.md`](video/README.md) |
| Closed-loop driving | a vision-language-action policy | [`driving/README.md`](driving/README.md) |
| Robot control | manipulation policies of FPO++, Unitree G1 | [`robot/README.md`](robot/README.md) |

The tests of `visual/` and `video/` run in the environment of `visual/`.

## Results

### Text-to-image

<p align="center">
  <img src="assets/readme/text_to_image.jpg" width="100%" alt="Images of four prompts from the base model, DiffusionART, DiffusionNFT and FlowRDM. Top row, SD3.5-Medium: a photo of two pizzas; a photo of a white banana and a black elephant. Bottom row, FLUX.1-dev: a photo of a zebra right of a parking meter; a photo of a black hot dog.">
</p>
<p align="center"><sub><em>Four rewards, the same prompt and evaluation sample for every method. Top: SD3.5-Medium after 500 updates, the base model without classifier-free guidance. Bottom: FLUX.1-dev at the evaluations of the table below.</em></sub></p>

All numbers are the mean training reward on 2,212 evaluation images (four images for each of the 553 GenEval
evaluation prompts); training compute is for 24 H100 GPUs. [`visual/FLOWRDM.md`](visual/FLOWRDM.md) has the recipe
behind every row and the commands.

FLUX.1-dev, four rewards (GenEval, PickScore, CLIPScore, HPSv2.1), the best evaluation of each run:

| Method | GPU hours | GenEval | PickScore | CLIPScore | HPSv2.1 | Total |
|---|---|---|---|---|---|---|
| FLUX.1-dev | | 0.654 | 23.45 | 28.29 | 0.304 | 2.803 |
| DiffusionNFT | 39 | 0.797 | 23.55 | 29.87 | 0.296 | 2.995 |
| DiffusionART | 302 | 0.756 | 24.07 | 32.24 | **0.350** | 3.106 |
| FlowRDM | 205 | **0.817** | **24.67** | **32.55** | 0.348 | **3.198** |

SD3.5-Medium, four rewards: FlowRDM raises the total reward from 2.014 to 3.215 in 500 updates (128 GPU hours);
DiffusionNFT and DiffusionART are at 3.110 and 2.993 at the same compute.

<p align="center">
  <img src="assets/readme/text_to_image_training.png" width="520" alt="Total reward of SD3.5-Medium against training compute up to 128 GPU hours: FlowRDM ends at 3.215, DiffusionNFT at 3.110 and DiffusionART at 2.993.">
</p>

SD3.5-Medium, GenEval reward, 500 updates:

| Method | GenEval | GPU hours |
|---|---|---|
| DiffusionART, released recipe | 0.924 | 97 |
| DiffusionNFT, released recipe | 0.965 | 204 |
| FlowRDM | 0.941 | 116 |
| FlowRDM with group selection | **0.967** | 118 |

### Video

<p align="center">
  <img src="assets/readme/video_wan22.png" width="460" alt="VideoReward on 100 evaluation prompts against training GPU hours for Wan2.2: FlowRDM reaches 0.52 at about 200 GPU hours, DiffusionART 0.22, Flow-GRPO-Fast -0.65 and DiffusionNFT -1.87; the base model is at -1.59.">
</p>
<p align="center"><sub><em>Wan2.2 with the VideoReward reward on 100 held-out prompts. The dashed line marks where FlowRDM first reaches the final reward of DiffusionART.</em></sub></p>

Wan2.2-TI2V-5B with the VideoReward reward, on 100 evaluation prompts at about 200 training GPU hours:

| Method | Reward |
|---|---|
| Wan2.2 | -1.59 |
| Flow-GRPO-Fast | -0.65 |
| DiffusionNFT | -1.87 |
| DiffusionART | 0.22 |
| FlowRDM | **0.52** |

At the release setting of Wan2.2 (121 frames at 1280 x 704, 50 UniPC steps), a vision-language judge prefers FlowRDM to
the base model in 78% of 256 pairs and to DiffusionART in 62% of 128 pairs.

World model Cosmos3, video-to-video, post-trained on simulated clips: Physics-IQ Verified, mean over four sampling
seeds.

| Model | Base | DiffusionART | FlowRDM |
|---|---|---|---|
| Cosmos3-Nano | 55.79 | 58.44 | **60.84** |
| Cosmos3-Super | 58.89 | 63.42 | **63.64** |

With one of eight samples per item, chosen by its agreement with the other seven, Cosmos3-Super with the weights of
three FlowRDM runs averaged reaches **67.87**; the best public entry of the Physics-IQ Verified leaderboard has 66.10.
[`video/README.md`](video/README.md) has every table with the recipe of each row.

### Closed-loop driving

A vision-language-action policy with 2B parameters, closed loop on 441 held-out scenarios:

| Method | Score | km per at-fault event |
|---|---|---|
| Base policy | 0.840 | 1.89 |
| Flow-GRPO | 0.832 | 1.80 |
| FPO++ | 0.836 | 1.98 |
| DiffusionNFT | 0.832 | 1.75 |
| FlowRDM | **0.879** | **2.75** |

[`driving/README.md`](driving/README.md) has the ablations and the recipe of each row.

### Robot control

<p align="center">
  <img src="assets/readme/robot_dance.jpg" width="100%" alt="Eight frames of a simulated Unitree G1 humanoid performing a dance.">
</p>
<p align="center"><sub><em>The Unitree G1 on Dance 2 under a policy trained from scratch with FlowRDM for 197M environment steps: one episode with zero-noise sampling, frames 1.4 s apart from left to right.</em></sub></p>

Manipulation fine-tuning on the suite of FPO++, success rate over the last 40% of training, three seeds:

| Task | FPO++ re-run | FlowRDM |
|---|---|---|
| Can | 0.939 | **0.986** |
| Square | 0.550 | **0.637** |
| Box Cleanup | 0.994 | **1.000** |
| Tray Lift | 0.932 | **0.937** |
| Threading | 0.852 | **0.923** |

Humanoid motion tracking from scratch on the Unitree G1, mean evaluation return over six motions after 295M
environment steps: 33.3 for PPO, 33.9 for FPO++ and **36.7** for FlowRDM, which is at 35.5 after 197M steps.
[`robot/README.md`](robot/README.md) has every motion and the command of each row.

<p align="center">
  <img src="assets/readme/robot_manipulation.png" width="49%" alt="Success rate against environment steps on Can, Square, Box Cleanup, Tray Lift and Threading for FlowRDM, FPO++, vanilla FPO and DPPO with fixed and learned noise.">
  <img src="assets/readme/robot_tracking.png" width="49%" alt="Return against environment steps on seven motions of the Unitree G1 for FlowRDM, FPO++ and PPO, with the zero-noise evaluations as circles.">
</p>
<p align="center"><sub><em>Left: manipulation fine-tuning, success rate of the in-training evaluation; FlowRDM with the mean and range of three seeds, the other curves from the FPO++ paper. Right: motion tracking from scratch, three seeds per method; lines are the mean training return, circles the mean zero-noise evaluation return.</em></sub></p>

## Released weights

The trained weights are in one Hugging Face model repository, [`epfl-vita/flowrdm-weights`](https://huggingface.co/epfl-vita/flowrdm-weights) (188 GB), with one folder per
part. Each folder has a card and a `manifest.json` with the size and SHA256 of every file; the code of the part downloads the files (`weights.py` with the commands `list`,
`download` and `check`), loads them and repeats the reported evaluation. The driving policy of the paper is not
public; the driving row holds the post-training of the public Alpamayo2-Edge, whose results are not in the paper.

| Task | Weights | Size | Folder | Commands |
|---|---|---|---|---|
| Text-to-image | LoRA adapters of SD3.5-Medium and FLUX.1-dev: FlowRDM with four rewards on both models (total reward 3.215 and 3.198), and with the GenEval reward on SD3.5-Medium without and with group selection (0.941 and 0.967) | 0.6 GB | `image/` | [`visual/FLOWRDM.md`](visual/FLOWRDM.md#released-weights) |
| Video generation | The transformer of Wan2.2-TI2V-5B post-trained at its release setting (preferred to the base model in 78% of 256 pairs), and the transformers of Cosmos3-Nano and Cosmos3-Super post-trained on simulated clips, three runs averaged (Physics-IQ Verified 60.86 and 64.16, base models 55.79 and 58.89) | 178.4 GB | `video/` | [`video/README.md`](video/README.md#released-weights) |
| Robot control | Motion tracking: the 84 checkpoints of the table (FlowRDM, FPO++ and PPO on seven motions, three seeds). Manipulation: 30 fine-tuned policies (FlowRDM and the FPO++ re-run on five tasks, three seeds) | 4.9 GB | `robot/` | [`robot/README.md`](robot/README.md#weights-of-the-papers-runs) |
| Closed-loop driving | The trajectory expert of the public Alpamayo2-Edge post-trained with FlowRDM, the average of three seeds: two checkpoints (AlpaSim score on the official suite 0.947 and 0.953, base model 0.922) and two trained without the scenarios of that suite | 4.1 GB | `driving/` | [`driving/README.md`](driving/README.md#post-training-of-the-public-alpamayo2-edge) |

The repository is public: downloading from it needs no login.

## Repository

| Path | Content | In the paper |
|---|---|---|
| [`flowrdm/`](flowrdm) | The method as tensor functions, torch only: centered weights, MMD witness gradient (at the samples of a group or at held-out points, with regularized witness weights and a degree-two kernel for the tasks that use them), drifting field, pull-back, group direction, regression loss, group selection. [`docs/method.md`](docs/method.md) maps every equation to its function. | Method |
| [`visual/`](visual/FLOWRDM.md) | Text-to-image post-training of SD3.5-Medium and FLUX.1-dev: FlowRDM inside the DiffusionART trainer, the recipe of every reported row, launchers, and the download, generation and evaluation of the released weights. | Design-space study, text-to-image generation |
| [`video/`](video/README.md) | Text-to-video post-training of Wan2.2 and video-to-video post-training of the world model Cosmos3: results with the recipe of every row, data preparation, sampling and evaluation, and the download and evaluation of the released weights. The trainer, the recipes and the launchers are in `visual/` ([`visual/VIDEO.md`](visual/VIDEO.md)). | Video generation |
| [`driving/`](driving/README.md) | Post-training of the trajectory expert of a driving policy: the round as code against a policy interface, the recipe of every reported row, and a toy world and policy that run the whole round on a CPU; the results, the weights and the loader of the post-trained public Alpamayo2-Edge. | Closed-loop driving |
| [`robot/`](robot/README.md) | Manipulation fine-tuning and humanoid motion tracking: the FlowRDM update as tensor functions, and the learner, the hooks and the command of every reported row for a checkout of the released FPO++ code; the download, loading and evaluation of the weights of the paper's runs. | Robot control |
| [`examples/`](examples) | The two-dimensional example. | |
| [`tests/`](tests) | Tests of `flowrdm/`: each states one property that the paper uses. | |

The README of each part lists its results with the recipe of every row, and its `VERIFICATION.md` records how the
code was checked against the runs of the paper. [`CONTRIBUTING.md`](CONTRIBUTING.md) describes this form.

## Citation

```bibtex
@misc{feng2026flowrdm,
  title         = {Flow Model Post-Training as Representation Distribution Matching},
  author        = {Lan Feng and Peter Karkus and Maximilian Igl and Yuxiao Chen and Daniel Dauner and
                   Alexander Naumann and Jef Packer and Wenhao Ding and Xiangyu Chen and Alexandre Alahi and
                   Boris Ivanovic and Marco Pavone},
  year          = {2026},
  eprint        = {2612.16508},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.16508}
}
```

## License and acknowledgement

Apache-2.0 ([`LICENSE`](LICENSE)). `visual/` is [DiffusionART](https://github.com/vanzll/DiffusionART) at commit
`b51e6ec` (Apache-2.0) with FlowRDM added; [`visual/NOTICE`](visual/NOTICE) lists the files we changed, and the first
commit of this repository is the unchanged upstream tree, so `git diff` against it shows every change. The robot part
runs inside a checkout of the released FPO++ code, [fpo-control](https://github.com/amazon-far/fpo-control) at commit
`8f460e4`; [`robot/NOTICE`](robot/NOTICE) names the files adapted from Isaac Lab and from BeyondMimic's
whole_body_tracking with their licences. The released text-to-image adapters are derived from SD3.5-Medium and
FLUX.1-dev and are used under the licences of these models.
