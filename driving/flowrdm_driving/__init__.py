"""FlowRDM for closed-loop driving: post-training of a flow-matching trajectory expert (paper, Sec. 5.3 and App. F).

    frenet       the representation: Frenet coordinates of a plan along the route; the Cartesian ablation
    groups       outcome and reward of an executed plan, group selection, advantages of the policy-gradient baselines
    directions   group directions through the flowrdm package
    sampler      the stochastic sampler that forms the groups and the deterministic sampler of the evaluation
    rows         the scored plans as training rows: cached state, fresh noise, row order, learning-rate schedule
    losses       FlowRDM, DiffusionNFT, Flow-GRPO, FPO++ and flow matching
    train        one pass over the scored plans for a policy with the interface of ``policy.ExpertPolicy``
    metrics      scenario score and distance per at-fault event
    toy          a toy world and policy that run the whole round on a CPU
"""

from .directions import feature_bandwidth, group_directions
from .frenet import arc_scale, cartesian_features, ego_arc, frenet_features, project
from .groups import centered_advantages, has_both_outcomes, plan_rewards, replay_outcome
from .losses import flow_grpo_loss, flow_matching_loss, flowrdm_loss, fpo_loss, nft_loss, reference_sampler_kl
from .metrics import scenario_score, summarize
from .rows import cached_state_index, fresh_noise, learning_rate, list_rows, update_rows
from .sampler import sample_group, sample_plan

__all__ = [
    "arc_scale", "cached_state_index", "cartesian_features", "centered_advantages", "ego_arc", "feature_bandwidth",
    "flow_grpo_loss", "flow_matching_loss", "flowrdm_loss", "fpo_loss", "frenet_features", "fresh_noise",
    "group_directions", "has_both_outcomes", "learning_rate", "list_rows", "nft_loss", "plan_rewards", "project",
    "reference_sampler_kl", "replay_outcome", "sample_group", "sample_plan", "scenario_score", "summarize", "update_rows",
]
