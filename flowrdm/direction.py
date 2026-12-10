"""From feature-space directions to matching directions on the samples (paper, Sec. 3.4)."""

import torch


def pull_back(representation, samples, feature_directions):
    """Matching directions ``g_i = J_phi(x_i)^T d_i`` with one vector-Jacobian product (paper, Eq. 5).

    Args:
        representation: differentiable map from a batch of samples to features, applied sample by sample.
        samples: ``(N, ...)`` samples ``x_i``.
        feature_directions: directions ``d_i`` with the shape of ``representation(samples)``.

    Returns:
        ``g`` with the shape of ``samples``.
    """
    x = samples.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        features = representation(x)
        d = feature_directions.detach().to(features).reshape(features.shape)
        (g,) = torch.autograd.grad((features * d).sum(), x)
    return g.detach()


@torch.no_grad()
def group_direction(witness, samples, groups, group_count):
    """One direction per group without a derivative of the representation (paper, Eq. 6).

    ``g_c = sum_k (u_k - mean u) (x_k - mean x)``, the covariance over the group between the witness values
    ``u_k`` (``witness_values``) and the samples. With the identity representation and the linear kernel on
    the samples, the witness gradient itself is the same for every sample and no covariance is needed.

    Returns:
        ``(N, ...)`` directions: every sample carries the direction of its group.
    """
    x = samples.detach().double().flatten(1)
    u = witness.detach().double().reshape(-1)
    g = groups.reshape(-1).long()
    if len(u) != len(x) or len(g) != len(x):
        raise ValueError("one witness value and one group index per sample")
    counts = torch.bincount(g, minlength=group_count).double().clamp_min(1)
    mean_x = x.new_zeros(group_count, x.shape[1]).index_add_(0, g, x) / counts[:, None]
    mean_u = u.new_zeros(group_count).index_add_(0, g, u) / counts
    weighted = (u - mean_u[g])[:, None] * (x - mean_x[g])
    directions = x.new_zeros(group_count, x.shape[1]).index_add_(0, g, weighted)
    return directions[g].reshape(samples.shape).to(samples.dtype)


@torch.no_grad()
def normalize_group_rms(directions, groups, group_count, active=None, *, eps=1e-12):
    """Rescale the directions of every group to unit root mean square over the group.

    The relative lengths inside a group are kept, so the step size alone sets how far a group moves. Inactive groups
    and groups without a direction get zero.

    Returns:
        the rescaled directions (shape and dtype of ``directions``) and the scale ``(group_count,)`` that each group
        was divided by (zero for groups without a direction).
    """
    d = directions.detach()
    flat = d.flatten(1).double()
    g = groups.reshape(-1).long().to(flat.device)
    counts = torch.bincount(g, minlength=group_count).double().clamp_min(1)
    sample_energy = flat.square().mean(1)
    scale = (flat.new_zeros(group_count).index_add_(0, g, sample_energy) / counts).sqrt()
    ok = scale > eps
    if active is not None:
        ok = ok & active.to(flat.device)
    out = torch.where(ok[g][:, None], flat / torch.where(ok, scale, 1.0)[g][:, None], 0.0)
    return out.reshape(d.shape).to(d.dtype), torch.where(ok, scale, 0.0)
