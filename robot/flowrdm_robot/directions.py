"""Directions of the robot experiments: groups with one scored sample (paper, Sec. 5.4 and App. F).

At a visited state the policy executes one sample ``x_e`` and draws further samples at the same state. The executed
sample receives the advantage estimate ``A`` as its reward; the others need no environment step and receive zero. The
centered weights of such a group of ``K`` points are proportional to ``r_k - mean r``: ``A`` on the executed sample and
``-A / (K - 1)`` on each of the others (``scored_sample_weights``).

    manipulation            linear kernel on the normalized action chunk: every sample of the group gets
                            g = A (x_e - mean of the others)                                    (``chunk_direction``)
    motion tracking         each sample x_k is held out of its own group, which is the executed action and the other
                            samples, and the kernel adds a quadratic term per action dimension:
                            g_k = A (x_e - mean of the others) + c A q_k (x_k - m_k)            (``held_out_directions``)

The functions here are the vectorized forms that the training loops call. ``tests/test_robot.py`` checks them against
``flowrdm.centered_weights`` and ``flowrdm.witness_gradient_at`` group by group.
"""

import torch


def scored_sample_weights(reward, count, *, dtype=torch.float64):
    """Weights of a group of ``count`` points whose first point is the scored one: ``(A, -A / (count - 1), ...)``.

    They are the centered weights ``r_k - mean r`` of the rewards ``(A, 0, ..., 0)`` times ``count / (count - 1)``.
    """
    alpha = torch.full((count,), -float(reward) / (count - 1), dtype=dtype)
    alpha[0] = float(reward)
    return alpha


def chunk_direction(executed, others, rewards):
    """Group direction of the manipulation experiments: ``g = A (x_e - mean of the others)``.

    The identity representation with the linear kernel gives every sample of a group the same witness gradient
    ``sum_k alpha_k x_k`` (paper, Prop. 1); with the weights of a one-scored group this is the expression above.

    Args:
        executed: ``(N, ...)`` executed samples ``x_e``.
        others: ``(N, M, ...)`` further samples of the same states.
        rewards: ``(N,)`` rewards ``A`` of the executed samples.

    Returns:
        ``(N, ...)`` directions, one per group.
    """
    shape = (-1,) + (1,) * (executed.dim() - 1)
    return rewards.reshape(shape) * (executed - others.mean(1))


def held_out_parts(executed, samples, rewards, group_points=None):
    """The two terms of ``held_out_directions`` before the coefficient: ``A (x_e - mean of the others)`` and
    ``A q_k (x_k - m_k)``, each ``(N, K, A)``."""
    points = samples if group_points is None else group_points
    count = samples.shape[1]
    total = executed + points.sum(1)
    total_square = executed.pow(2) + points.pow(2).sum(1)
    mean = (total.unsqueeze(1) - points) / count  # m_k: mean of x_e and the other K - 1 points
    variance = ((total_square.unsqueeze(1) - points.pow(2)) / count - mean.pow(2)).clamp_min(0)
    offset = executed.unsqueeze(1) - mean
    z2 = torch.where(variance > 1e-12, offset.pow(2) / variance.clamp_min(1e-12), torch.ones_like(variance)).clamp(0, count - 1)
    q = count / (count - 1) * (z2 - 1)
    reward = rewards.view(-1, 1, 1)
    return reward * (count / (count - 1) * offset), (reward * q) * (samples - mean)


def held_out_directions(executed, samples, rewards, *, spread_coefficient, group_points=None):
    """Directions of the motion tracking experiment (paper, App. F, "Humanoid motion tracking"), per action dimension:

        g_k = A (x_e - mean_{l != k} y_l) + c A q_k (x_k - m_k),    q_k = K / (K - 1) ((x_e - m_k)^2 / var_k - 1)

    For sample ``k`` the group is the executed action ``x_e`` (weight ``A``) and the other ``K - 1`` points ``y_l``
    (weight ``-A / (K - 1)`` each); ``m_k`` and ``var_k`` are the mean and the variance of these ``K`` points, the
    variance normalized by ``K``. This is the witness gradient at ``x_k`` of the kernel
    ``kappa(x, y) = sum_j (x_j y_j + x_j^2 y_j^2 c / (2 var_kj))`` on the actions centered at ``m_k``. The first term
    moves the mean of the policy at the state. The second changes its spread: for a positive reward a sample moves away
    from the group mean in the dimensions where the executed action lies more than one standard deviation from it.

    Args:
        executed: ``(N, A)`` executed actions.
        samples: ``(N, K, A)`` samples ``x_k`` of the policy at the same states.
        rewards: ``(N,)`` rewards of the executed actions.
        spread_coefficient: ``c`` (1/16 in motion tracking).
        group_points: ``(N, K, A)`` the points ``y_l`` that form the groups; the samples themselves when omitted. The
            training loop passes the samples with the action perturbation of the rollout added, so that they have the
            distribution of the executed action.

    Returns:
        ``(N, K, A)`` directions in action units.
    """
    mean_part, spread_part = held_out_parts(executed, samples, rewards, group_points)
    return mean_part + spread_coefficient * spread_part
