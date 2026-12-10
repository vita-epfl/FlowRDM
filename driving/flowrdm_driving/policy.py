"""What the driving code needs from a policy with a flow-matching trajectory expert.

The base policy of the paper is not public. Any policy that provides this interface can be post-trained with
``flowrdm_driving.train``; ``flowrdm_driving.toy`` is a small implementation for the tests and the example.
"""

from typing import Any, Iterable, Protocol

import torch


class ExpertPolicy(Protocol):
    def condition(self, state: str) -> Any:
        """The conditioning of the expert at a state: the output of the frozen vision-language backbone for the
        observations of the state, with the reasoning text that was generated when the group was sampled."""

    def velocity(self, condition: Any, x: torch.Tensor, t: torch.Tensor, *, reference: bool = False) -> torch.Tensor:
        """Velocity of the expert at sampler states ``x`` ``(B, 64, 2)`` and data fractions ``t`` ``(B,)``.
        ``reference=True`` evaluates the frozen copy of the expert of the base policy."""

    def expert_parameters(self) -> Iterable[torch.nn.Parameter]:
        """The parameters that are trained: the expert. The backbone stays frozen."""

    def save(self, directory: str) -> None:
        """Write the policy with the trained expert."""
