# The method and where it lives in the code

One round of FlowRDM (Algorithm 1 of the paper) and the function behind each step. `flowrdm/` holds the steps that
are the same for every task; the task code supplies the samples, the rewards, the representation and the training loop.

| Step | Paper | Function |
|---|---|---|
| Form a group: K samples of the current model for one condition, with cached sampling trajectories | Sec. 3.2 | task code |
| Skip a group whose rewards are all equal | Sec. 3.2, App. D | `centered_weights` returns `active` |
| Centered weights `alpha_k = (r_k - mean r) / ((K - 1) s)`, `s` the mean absolute deviation | Sec. 3.3, App. C | `flowrdm.centered_weights` |
| Features `f_k = phi(x_k)` in a fixed representation | Sec. 3.4 | task code |
| Bandwidth: a multiple of the median within-group feature distance, fixed at the first round | App. F | `flowrdm.median_bandwidth` |
| Feature-space direction: witness gradient `d_i = sum_k alpha_k grad_1 kappa(f_i, f_k)` of the MMD | Eq. (4), App. A | `flowrdm.witness_gradient` |
| The regularized witness weights `(K / K_g + lambda I)^-1 alpha` in place of `alpha`, with `K` the kernel matrix of a group of `K_g` samples (video) | Sec. 3, App. F | `flowrdm.regularized_weights`; `regularization` of `witness_gradient` and `witness_values` |
| The drifting field in place of the witness gradient | Sec. 4, App. F | `flowrdm.drifting_field` |
| The witness gradient at a sample held out of its group; the degree-two kernel | App. F | `flowrdm.witness_gradient_at` |
| Matching direction with a differentiable representation: `g_i = J_phi(x_i)^T d_i` | Eq. (5) | `flowrdm.pull_back` |
| One direction per group without a derivative: covariance of witness values and samples | Eq. (6) | `flowrdm.witness_values`, `flowrdm.group_direction` |
| Rescale the directions of each group to unit root mean square | Sec. 3.4 | `flowrdm.normalize_group_rms` |
| Fit the velocity to `v_old - eta g` at cached states, weighted by the noise level | Eq. (7) | `flowrdm.regression_loss` |
| Group selection: sample the conditions of unequal groups again | Sec. 3.2, App. F | `flowrdm.group_balance`, `flowrdm.select_groups` |

## Properties checked by `tests/test_method.py`

- The direction is the gradient of the witness function at the sample's own features, and it is a descent direction of
  the squared MMD to the reward-weighted group held fixed.
- With the identity representation and the linear kernel, every sample of a group gets `sum_k alpha_k x_k`, the group
  direction of DiffusionART (Proposition 1); the Gaussian kernel tends to it as the bandwidth grows.
- A local kernel separates what the mean cannot: two rewarded samples with the same mean as the others give no linear
  direction and a non-zero Gaussian one.
- The regularized witness weights `beta` solve `(K / n + lambda I) beta = alpha`: the direction is the gradient of the
  witness with these weights, a large `lambda` gives the MMD witness up to its scale, and a small one a witness that
  takes the value `n alpha_i` at every sample.
- The drifting field does not depend on the scale of the weights.
- The witness gradient at given points equals the direction at the group's own features, and with the degree-two kernel
  on features centered at the group mean it moves a held-out sample along the mean direction and scales its
  deviation from the group mean, per dimension.
- The regression loss has its minimum at `v_old - eta g`, and its gradient at `v_old` is `2 t eta g / D` for a sample
  with `D` elements (the loss is the mean squared error over the elements).
- Group selection carries over `min(#unequal, #equal)` groups and nothing while every group has unequal rewards.

## Choices per task

| | Text-to-image | Video generation | Closed-loop driving | Robot control |
|---|---|---|---|---|
| Condition | prompt | prompt (and video) | state | state |
| Group | K samples per prompt | K samples per condition | K executed plans per state | K samples, one executed |
| Reward | reward models | reward model or benchmark score | pass or fail of the plan | advantage estimate or 0 |
| Representation | generator features | latents, generator features | Frenet coordinates | action (chunk) |
| Kernel | Gaussian | Gaussian, regularized witness weights | linear | linear or degree two |
| Bandwidth | fixed at the first round | re-estimated every round | | |
| Direction | per sample | per sample | per group | per group or per sample |
| Group selection | prompts of unequal groups sampled again | none | both outcomes in the group | none |
| Update | regression | regression | regression | regression, with a trajectory correction for motion tracking |
| Code | `visual/` | `visual/`, `video/` | `driving/` | `robot/` |
