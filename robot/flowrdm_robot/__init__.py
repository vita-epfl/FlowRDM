"""FlowRDM for robot control: the parts of the policy update that do not depend on a simulator (torch only).

    directions   chunk_direction (manipulation), held_out_directions (motion tracking)
    update       cached sampler, reward trace, trajectory correction, scaled regression loss, step-size rule

The training loops that call them are ``robot/manipulation`` and ``robot/isaaclab``.
"""

from .directions import chunk_direction, held_out_directions, held_out_parts, scored_sample_weights
from .update import adapt_step_size, advantage_with_trace, sample_with_cached_step, scaled_regression_loss, trajectory_correction

__all__ = [
    "adapt_step_size",
    "advantage_with_trace",
    "chunk_direction",
    "held_out_directions",
    "held_out_parts",
    "sample_with_cached_step",
    "scaled_regression_loss",
    "scored_sample_weights",
    "trajectory_correction",
]
