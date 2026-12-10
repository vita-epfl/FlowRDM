# Decisions

Decisions that affect more than one part of the repository, newest last. Add an entry when a proposal is agreed
(`CONTRIBUTING.md`, "Git").

- **Layout.** One package for the method (`flowrdm/`, torch only) and one folder per part of the paper. A part is
  self-contained: its own environment, README, recipes, tests and verification record.
- **Image and video share `visual/`.** Both are built on DiffusionART at commit `b51e6ec`, whose tree serves images and
  videos. The first commit is the unchanged upstream tree; FlowRDM is added in `visual/src/visual_rl/flowrdm/` with
  hooks in the runners, so the upstream recipes run as before.
- **The method is called once.** Task code calls `flowrdm` for weights, feature-space directions, normalisation and
  selection, or tests its own implementation against it.
- **Only what the paper reports.** Options, recipes and results that no reported row uses stay out. The paper is the
  reference: an experiment that leaves the paper leaves the repository's results and recipes.
- **Verification before merge.** A part is merged when its `VERIFICATION.md` shows that the cleaned code computes what
  the paper's runs computed.
- **Additions to `flowrdm/` from the parts.** The video part added the regularized witness weights
  (`regularized_weights`, the `regularization` argument of `witness_gradient` and `witness_values`); the robot part
  added the witness gradient at given points with the degree-two kernel (`witness_gradient_at`). Each addition has a
  test in `tests/test_method.py` that states it as the gradient of its witness function.
- **Video: the trainer in `visual/`, the tools in `video/`.** All video experiments, the world model included, train on
  DiffusionART at `b51e6ec`, so their backends, objective, recipes and launchers are in `visual/`. `video/` holds data
  preparation, sampling with the released inference code and the evaluations behind the tables.
- **Driving: code against an interface.** The base policy of the paper and its training code are not public.
  `driving/` holds the round against the policy interface of `flowrdm_driving/policy.py`, the recipe of every reported
  row, and a toy world and policy that run the whole round on a CPU.
- **Robot: files for a checkout of the released FPO++ code.** The robot experiments run inside fpo-control at commit
  `8f460e4`, which is not copied here. `robot/` holds the update as tensor functions, a learner subclass and hooks for
  the released loops, and the command of every reported row.
- **One history.** The driving and the robot part were merged as branches (`driving/flowrdm`, `robot/flowrdm`) after
  the tests of every part passed on the merged tree and the toy runs of the image part again equalled the research
  code.
- **Figures of the README.** `assets/readme/` holds the figures of the root README. Each is a figure of the paper,
  rendered from the paper's files and below 1 MB; a README of a part that shows a figure takes it from this folder.
- **Released weights.** The weights behind the reported rows are in one Hugging Face model repository,
  `flowrdm-weights`, with one folder per part (`image/`, `video/`, `robot/`, `driving/`), each with a card and a
  `manifest.json` (size and SHA256 of every file; its paths are relative to the folder). The files were first uploaded
  to one repository per part and then copied into this one; the commits of a weight repository that a
  `VERIFICATION.md` names are those of the first upload, and the copies have the same SHA256. The folder of the part has a `weights.py` (`list`, `download`, `check`) and the
  code that loads the weights and repeats the reported evaluation: `visual/scripts/flowrdm/`, `video/` with
  `wan22_release/evaluate.sh` and `world_model/evaluate.sh`, `robot/` with `recipes/tracking.sh evaluate` and
  `recipes/manipulation_evaluate.sh`. Its `VERIFICATION.md` compares that evaluation with the paper's run
  (`CONTRIBUTING.md`, item 8). The robot folder also holds the baselines of its tables (FPO++, PPO). Weights never
  enter git.
- **The public driving policy.** The paper's driving policy is not public, so `driving/` has no weights of the paper.
  The post-training of the public Alpamayo2-Edge, run after the paper, is the exception to "Only what the paper
  reports": its results stand in a section of their own in `driving/README.md`, marked as not in the paper, with the
  post-trained weights in the folder `driving/` of the weight repository. Each checkpoint is one shard of the public
  checkpoint, so the part has no `weights.py`: `flowrdm_driving/public_base.py` downloads the base at its pinned
  revision, puts the shard in its place, checks every file against the manifest and loads the directory. The training
  code of that round is not in the repository; the loader has its tests and a section of `driving/VERIFICATION.md`.
