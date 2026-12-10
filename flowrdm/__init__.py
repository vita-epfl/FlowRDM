"""FlowRDM: flow model post-training as representation distribution matching.

The method of one round, as functions on tensors (paper section in parentheses):

    alpha, active = centered_weights(rewards, groups, G)                      (3.3, App. C)
    d, mmd2 = witness_gradient(features, alpha, groups, G, kernel=..., ...)   (3.3, App. A)   or drifting_field(...)
    g = pull_back(phi, samples, d)                                            (3.4, Eq. 5)    or group_direction(...)
    g, _ = normalize_group_rms(g, groups, G, active)                          (3.4)
    loss = regression_loss(v, v_old, g, t, step_size=eta)                     (3.5, Eq. 7)
    ranking, count = select_groups(rewards, G, K)                             (3.2)

Everything here depends on torch only. The task code (``visual/``, ``driving/``, ``robot/``) supplies the samples,
the rewards, the representation and the training loop.
"""

from .direction import group_direction, normalize_group_rms, pull_back
from .discrepancy import (DRIFT_RADII, KERNELS, POINT_KERNELS, drifting_field, kernel_matrix, median_bandwidth, regularized_weights,
                          witness_gradient, witness_gradient_at, witness_values)
from .loss import regression_loss
from .selection import group_balance, select_groups
from .weights import centered_weights

__version__ = "0.1.0"

__all__ = [
    "DRIFT_RADII",
    "KERNELS",
    "POINT_KERNELS",
    "centered_weights",
    "drifting_field",
    "group_balance",
    "group_direction",
    "kernel_matrix",
    "median_bandwidth",
    "normalize_group_rms",
    "pull_back",
    "regression_loss",
    "regularized_weights",
    "select_groups",
    "witness_gradient",
    "witness_gradient_at",
    "witness_values",
]
