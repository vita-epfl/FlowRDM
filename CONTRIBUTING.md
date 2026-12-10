# Working on this repository

The repository holds the code of every experiment of the paper. Each part of the paper has one owner, who brings the
code that produced its results into the form described here. Every part is in this form; the text-to-image part
(`visual/`) was the first and is the reference for a new part or a new recipe. The owner of `flowrdm/` and of the
text-to-image part leads.

## Owners

| Path | Part of the paper | Owner |
|---|---|---|
| `flowrdm/`, `tests/`, `examples/`, `docs/`, root files | Method | text-to-image owner (lead) |
| `visual/` (image) | Design-space study, text-to-image generation | text-to-image owner (lead) |
| `visual/` (video), `video/` | Text-to-video, world model, test-time reinforcement learning | video owner |
| `driving/` | Closed-loop driving | driving owner |
| `robot/` | Manipulation, motion tracking | robot owner |

You change your own paths freely. A change to someone else's path, to `flowrdm/` or to a root file goes through a pull
request that its owner reviews.

## What a finished part contains

1. **`README.md`** in the folder: what the part does, the result table of the paper with the config of every row, the
   environment, and the commands that reproduce a row. A reader with the paper open finds each reported number here.
2. **The recipe of every reported row** as a config or a command line, named after the row. Baselines that the paper
   runs itself are included; baselines quoted from other papers are cited in the README.
3. **Code with the paper's options only.** Options that no reported row uses are removed, names follow the paper (list
   below), comments describe what the code does. Research history, run names and dates stay in your own logs.
4. **The method through `flowrdm/`.** Weights, feature-space directions, group directions, normalisation and group
   selection call the functions of the `flowrdm` package. Where a task keeps its own implementation for speed or for
   its framework, a test shows that it equals the package function on random inputs. A discrepancy or a kernel that the
   package lacks (for example the de-regularized MMD, or a degree-two kernel) is added to `flowrdm/` with a test, by
   pull request.
5. **Tests** that run on a CPU in minutes: the task-specific parts of the round (representation, group formation,
   reward) and one toy-size end-to-end run.
6. **`VERIFICATION.md`** in the folder: the evidence that the cleaned code computes what the paper's runs computed.
   The standard set by `visual/VERIFICATION.md`: the same toy run in the research code and in the cleaned code with
   equal results, the cleaned configs equal to the resolved settings of the paper's runs, and a short real run against
   the first updates of a paper run.
7. **Upstream notice.** Code derived from another project keeps its licence, names the upstream commit, and lists the
   changed files (see `visual/NOTICE`). Where possible the unchanged upstream tree is committed first and the changes
   after it, so the diff is readable.
8. **Released weights.** The trained weights behind the reported FlowRDM rows are in the Hugging Face model repository
   `flowrdm-weights`, in the folder of the part (`image/`, `video/`, `robot/`, `driving/`), never in git. The folder
   has a card (what each subfolder is, the result reported for it, the base model and its licence) and a
   `manifest.json` (`format: 1`; `files`: one record per file with `path` relative to the folder, `bytes`, `sha256` and
   the fields that select it, such as the model or the run). The folder of the part in this repository has a
   `weights.py` with the commands `list`, `download` (every file checked against the manifest) and `check`, and the
   code that loads the weights and repeats the reported evaluation on them. The full name of the weight repository is
   a default in `weights.py` that an option and the environment variable `FLOWRDM_<PART>_WEIGHTS` replace, and it is
   the one account name in the code; the README of the part has the commands, and the root README has a row in its
   table of released weights. The standard set by `visual/` (`FLOWRDM.md`, Released weights): the uploaded files are
   downloaded again with the part's own command, and the evaluation of the downloaded weights is compared with the
   reported number in `VERIFICATION.md`.

## What never enters the repository

- Credentials of any kind, user names, e-mail addresses, cluster names, account or partition names, absolute paths of a
  site, experiment-tracker entities. Site settings live in an env file that the user copies from an `env.example.sh`.
- Code, weights or data that you may not publish. If a part depends on a non-public base model or simulator, the
  README states the interface that the code expects and the public substitute, and the non-public part stays out.
- Checkpoints, videos, images and other binaries above 1 MB. Released weights go to the part's folder of the weight repository
  (item 8 above), demo material to the project's dataset repository, results to the paper repository.
- Results that the paper does not report (the exceptions are recorded in `docs/DECISIONS.md`), and notes about how a
  result was reached.

Before every push: search your diff for `/home/`, `/lustre/`, `/scratch/`, `@`, `token`, `key`, your user name and
your cluster's names.

## Names

| Paper | Code |
|---|---|
| group, condition, sample | `groups` (index per sample), `group_count`; a sample is a row |
| reward, centered weights | `rewards`, `alpha` (`flowrdm.centered_weights`) |
| representation, features | `phi` / `representation`, `features` |
| feature-space direction, matching direction, group direction | `d` / `feature_directions`, `g` / `directions`, `flowrdm.group_direction` |
| kernel, bandwidth | `kernel` in `gaussian`, `linear` (`flowrdm.witness_gradient_at` also takes `quadratic`); `bandwidth`, fixed at the first round |
| step size, trust region | `step_size`, `trust_region` |
| group selection | `group_selection`, `flowrdm.select_groups` |
| round, update | rollout, update (an optimizer step) |
| methods | FlowRDM, DiffusionART, DiffusionNFT, FPO++ in text; `flowrdm`, `art`, `nft`, `fpo` in names |

## Video on the DiffusionART tree

`visual/` is DiffusionART at commit `b51e6ec` with FlowRDM added in `visual/src/visual_rl/flowrdm/`; the image runners
call it when a config has an `algorithm.options.flowrdm` block. The video experiments train on the same upstream commit
and share this tree: the video-specific code is next to the image code (`visual/src/visual_rl/flowrdm/video/` for the
representations and the objective, the Wan2.2 and Cosmos3 backends, hooks in the video runner,
`visual/configs/flowrdm/video/`, `visual/scripts/flowrdm/video/`, `visual/VIDEO.md`). What surrounds a training run
(data preparation, sampling with the released inference code, the evaluations behind the tables) is in `video/`.

## Git

- `main` is always in a working state. Work on a branch `<part>/<topic>` (for example `video/hunyuan`, `robot/fpo`),
  rebase on `main`, open a pull request, merge after the owner of every touched path agrees. No force-push to `main`.
- One logical change per commit, with a message that states what changed. A commit that imports upstream code is
  separate from the commits that change it.
- Decisions that affect more than one part (layout, names, the interface of `flowrdm/`) are proposed in an issue and
  recorded in `docs/DECISIONS.md` when agreed.
- Run `pytest tests` at the root and the tests of your part before a pull request. A change to `flowrdm/` runs the
  tests of every part: `pytest tests driving/tests robot/tests` at the root, and in the environment of `visual/`
  `pytest tests/test_flowrdm.py tests/test_flowrdm_video.py` inside `visual/` and
  `PYTHONPATH=visual/src python -m pytest video/tests` at the root.
