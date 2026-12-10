# FlowRDM recipes

One YAML per reported row; [`../../FLOWRDM.md`](../../FLOWRDM.md) pairs each with its number in the paper. A recipe
extends a released DiffusionART recipe (`../paper/image/`) and adds the `algorithm.options.flowrdm` block, whose
options are documented in [`../../src/visual_rl/flowrdm/settings.py`](../../src/visual_rl/flowrdm/settings.py).

| File | Model | Reward | What |
|---|---|---|---|
| `sd3_geneval_flowrdm.yaml` | SD3.5-Medium | GenEval | FlowRDM |
| `sd3_geneval_flowrdm_selection.yaml` | SD3.5-Medium | GenEval | FlowRDM with group selection |
| `sd3_multireward_flowrdm.yaml` | SD3.5-Medium | four rewards | FlowRDM |
| `flux_multireward_flowrdm.yaml` | FLUX.1-dev | four rewards | FlowRDM |
| `flux_multireward_art.yaml`, `flux_multireward_nft.yaml` | FLUX.1-dev | four rewards | DiffusionART and DiffusionNFT: their released FLUX recipes with the four-reward composite |
| `flux_geneval_flowrdm.yaml`, `flux_geneval_flowrdm_selection.yaml` | FLUX.1-dev | GenEval | FlowRDM without and with group selection |
| `study/*.yaml` | SD3.5-Medium | GenEval | the other rows of the design-space study |
| `_sd3.yaml`, `_flux.yaml`, `_flux_multireward.yaml` | | | fragments shared by the recipes |

The SD3.5-Medium baselines of the paper are the released recipes themselves: `../paper/image/sd3_geneval_art.yaml`,
`sd3_geneval_nft_ema.yaml`, `sd3_multireward_art.yaml` and `sd3_multireward_nft_ema.yaml`.

`training.max_updates` of a recipe is its default budget (500 for the SD3.5-Medium and the four-reward FlowRDM recipes,
50 for the two adjoint rows, 1000 as released elsewhere). The launchers take the budget of a run from `TOTAL`.
