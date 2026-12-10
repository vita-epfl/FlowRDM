"""Feature-space directions that lower a discrepancy between a group and its reward-weighted group.

The squared MMD between the group (uniform weights) and its reward-weighted group (weights ``1 / K + alpha_k``) is the
quadratic form ``sum_jk alpha_j alpha_k kappa(f_j, f_k)``. Its witness function ``u(f) = sum_k alpha_k kappa(f, f_k)`` is
the reward of the group, centered and smoothed by the kernel, and the direction of a sample is the witness gradient at
its own features (paper, Eq. 4 and App. A):

    d_i = sum_k alpha_k grad_1 kappa(f_i, f_k)

    linear kernel    d_i = sum_k alpha_k f_k                               (the same for every sample of the group)
    Gaussian kernel  d_i = h^-2 sum_k alpha_k kappa(f_i, f_k) (f_k - f_i)   (toward near samples with above-average reward)

``regularization`` replaces the weights ``alpha`` by ``(K / n + lambda I)^-1 alpha``, the witness of the de-regularized
MMD of Chen et al. (2025): kernel ridge regression of the centered rewards in place of their kernel mean (the video
experiments).

``drifting_field`` is the drifting field of Deng et al. (2026) between the above-mean and the below-mean samples of the
group, the alternative discrepancy of the design-space study.
"""

import math

import torch

KERNELS = ("gaussian", "linear")
POINT_KERNELS = KERNELS + ("quadratic",)  # the kernels of witness_gradient_at
DRIFT_RADII = (0.02, 0.05, 0.2)


def _rows(groups, group_count):
    g = groups.reshape(-1).long()
    return [(g == group).nonzero(as_tuple=True)[0] for group in range(group_count)]


def kernel_matrix(features, kernel, bandwidth=None):
    """``(n, n)`` kernel values of the rows of ``features`` ``(n, D)``."""
    if kernel == "linear":
        return features @ features.T
    if kernel == "gaussian":
        return torch.exp(-torch.cdist(features, features).square() / (2.0 * float(bandwidth) ** 2))
    raise ValueError(f"kernel must be one of {KERNELS}")


def regularized_weights(kernel, alpha, regularization):
    """Witness weights of the de-regularized MMD (Chen et al., 2025): ``(K / n + lambda I)^-1 alpha`` for one group.

    ``regularization`` is ``lambda`` in units of the mean eigenvalue of ``K / n``, which is ``1 / n`` for a kernel with
    unit diagonal. A large value gives ``alpha / lambda``, the MMD witness up to its scale; a small value gives the
    weights whose witness takes the value ``n alpha_i`` at every sample.

    Args:
        kernel: ``(n, n)`` kernel matrix of the group.
        alpha: ``(n,)`` centered weights.
    """
    lam = float(regularization)
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError("regularization must be a positive number")
    n = kernel.shape[0]
    eye = torch.eye(n, dtype=kernel.dtype, device=kernel.device)
    return torch.linalg.solve(kernel / n + (lam / n) * eye, alpha)


@torch.no_grad()
def median_bandwidth(features, groups, group_count, *, multiplier=1.0, max_pairs=200_000):
    """Median of the within-group pairwise Euclidean distances, pooled over the groups, times ``multiplier``.

    Estimate it once on samples of the base model and keep it fixed: a bandwidth that follows the moving model shrinks
    with the groups it measures.
    """
    f = features.detach().double().flatten(1)
    values = []
    for rows in _rows(groups, group_count):
        if len(rows) < 2:
            continue
        x = f[rows]
        d = torch.cdist(x, x)
        i, j = torch.triu_indices(len(rows), len(rows), 1)
        values.append(d[i, j])
    if not values:
        raise ValueError("no group has two samples")
    v = torch.cat(values)
    if len(v) > max_pairs:
        v = v[torch.linspace(0, len(v) - 1, max_pairs).long()]
    h = float(v.median()) * float(multiplier)
    if not h > 0:
        raise ValueError("degenerate bandwidth")
    return h


def _inputs(features, alpha, groups, kernel, bandwidth, regularization=0.0):
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}")
    if isinstance(regularization, bool) or not isinstance(regularization, (int, float)) or not regularization >= 0:
        raise ValueError("regularization must be a nonnegative number")
    if regularization and kernel != "gaussian":
        raise ValueError("the regularized witness is defined for the Gaussian kernel")
    f = features.detach().double().flatten(1)
    a = alpha.detach().double().reshape(-1)
    if len(f) != len(a) or groups.numel() != len(f):
        raise ValueError("features, weights and groups must have the same sample count")
    if kernel == "gaussian" and (bandwidth is None or not float(bandwidth) > 0):
        raise ValueError("the Gaussian kernel needs a positive bandwidth")
    return f, a


@torch.no_grad()
def witness_gradient(features, alpha, groups, group_count, *, kernel="gaussian", bandwidth=None, regularization=0.0):
    """Feature-space directions ``d`` of the MMD and the squared MMD of every group.

    Args:
        features: ``(N, ...)`` features ``f_k = phi(x_k)``; flattened per sample.
        alpha: ``(N,)`` centered weights (``centered_weights``).
        groups: ``(N,)`` integer group index.
        group_count: number of groups.
        kernel: ``"gaussian"`` or ``"linear"``.
        bandwidth: the Gaussian bandwidth ``h``.
        regularization: if positive, the witness weights are ``regularized_weights`` in place of ``alpha`` (Gaussian
            kernel).

    Returns:
        ``d`` ``(N, D)`` float64, the witness gradient at every sample, and ``mmd2`` ``(group_count,)`` float64 with
        ``alpha^T K alpha`` per group. A group with ``alpha = 0`` gets ``d = 0``.
    """
    f, a = _inputs(features, alpha, groups, kernel, bandwidth, regularization)
    d = torch.zeros_like(f)
    mmd2 = f.new_zeros(group_count)
    for group, rows in enumerate(_rows(groups, group_count)):
        if len(rows) == 0:
            continue
        x, w = f[rows], a[rows]
        if not bool((w != 0).any()):
            continue
        if kernel == "linear":
            k = x @ x.T
            d[rows] = (w[:, None] * x).sum(0, keepdim=True).expand_as(x)
        else:
            dist2 = torch.cdist(x, x).square()
            h2 = float(bandwidth) ** 2
            k = torch.exp(-dist2 / (2.0 * h2))
            slope = (k / h2) * (regularized_weights(k, w, regularization) if regularization else w)[None, :]
            d[rows] = slope @ x - slope.sum(1, keepdim=True) * x
        mmd2[group] = w @ k @ w
    return d, mmd2


@torch.no_grad()
def witness_values(features, alpha, groups, group_count, *, kernel="gaussian", bandwidth=None, regularization=0.0):
    """Witness values ``u_k = sum_j alpha_j kappa(f_k, f_j)`` at the samples, ``(N,)`` float64.

    They need no derivative of the representation: ``group_direction`` turns them into one direction per group. With
    ``regularization`` the weights are ``regularized_weights`` as in ``witness_gradient``.
    """
    f, a = _inputs(features, alpha, groups, kernel, bandwidth, regularization)
    u = f.new_zeros(len(f))
    for rows in _rows(groups, group_count):
        if len(rows):
            k = kernel_matrix(f[rows], kernel, bandwidth)
            w = a[rows]
            u[rows] = k @ (regularized_weights(k, w, regularization) if regularization and bool((w != 0).any()) else w)
    return u


@torch.no_grad()
def witness_gradient_at(points, features, alpha, *, kernel="gaussian", bandwidth=None, quadratic_weight=None):
    """Witness gradient of one group at given points: ``d(p) = sum_k alpha_k grad_1 kappa(p, f_k)``.

    ``witness_gradient`` evaluates this sum at the group's own features. Here the points are free, so a sample can be
    held out of the group that directs it: the group is the other samples and the point is the held-out sample (the
    robot experiments, App. F).

    Besides the kernels of ``witness_gradient`` there is the degree-two kernel

        quadratic  kappa(x, y) = sum_j (x_j y_j + w_j x_j^2 y_j^2)
                   d(p) = sum_k alpha_k f_k + 2 w * p * sum_k alpha_k f_k^2       (elementwise in the dimensions)

    The first term is the linear direction, which moves the mean of the group. The second term scales the point about
    the origin of the features, per dimension, by the weighted second moment of the group: with features centered at
    the group mean it changes the spread of the group.

    Args:
        points: ``(M, D)`` points ``p``.
        features: ``(K, D)`` features of the group.
        alpha: ``(K,)`` weights of the group.
        kernel: ``"gaussian"``, ``"linear"`` or ``"quadratic"``.
        bandwidth: the Gaussian bandwidth ``h``.
        quadratic_weight: ``w`` of the quadratic kernel, a number or ``(D,)``.

    Returns:
        ``(M, D)`` float64.
    """
    if kernel not in POINT_KERNELS:
        raise ValueError(f"kernel must be one of {POINT_KERNELS}")
    p = points.detach().double().flatten(1)
    f = features.detach().double().flatten(1)
    a = alpha.detach().double().reshape(-1)
    if len(f) != len(a) or p.shape[1] != f.shape[1]:
        raise ValueError("one weight per feature row, and points with the dimension of the features")
    first = (a[:, None] * f).sum(0)
    if kernel == "linear":
        return first.expand_as(p).clone()
    if kernel == "quadratic":
        if quadratic_weight is None:
            raise ValueError("the quadratic kernel needs quadratic_weight")
        w = torch.as_tensor(quadratic_weight, dtype=p.dtype, device=p.device)
        return first + 2.0 * w * p * (a[:, None] * f.square()).sum(0)
    if bandwidth is None or not float(bandwidth) > 0:
        raise ValueError("the Gaussian kernel needs a positive bandwidth")
    h2 = float(bandwidth) ** 2
    slope = torch.exp(-torch.cdist(p, f).square() / (2.0 * h2)) / h2 * a[None, :]
    return slope @ f - slope.sum(1, keepdim=True) * p


def _drift_force(particles, targets, target_weights, split, mask, radii, eps=1e-8):
    """The force of the drifting loss for one batch (the no-grad block of ``drift_loss`` in the released code of
    Deng et al. 2026). The first ``split`` targets repel, the rest attract; ``mask`` marks the pairs of a particle with
    itself. Returns the force in scaled feature units and the feature scale."""
    _, dim = particles.shape
    sq = particles.square().sum(1)[:, None] + targets.square().sum(1)[None, :] - 2.0 * (particles @ targets.T)
    dist = sq.clamp_min(eps).sqrt()
    scale = (dist * target_weights[None, :]).mean() / target_weights.mean()
    scale_inputs = (scale / math.sqrt(dim)).clamp_min(1e-3)
    particles_s, targets_s = particles / scale_inputs, targets / scale_inputs
    dist_normed = dist / scale.clamp_min(1e-3) + mask * 100.0
    force = torch.zeros_like(particles_s)
    for radius in radii:
        logits = -dist_normed / float(radius)
        affinity = (torch.softmax(logits, dim=-1) * torch.softmax(logits, dim=-2)).clamp_min(1e-6).sqrt() * target_weights[None, :]
        aff_neg, aff_pos = affinity[:, :split], affinity[:, split:]
        coeff = torch.cat([-aff_neg * aff_pos.sum(-1, keepdim=True), aff_pos * aff_neg.sum(-1, keepdim=True)], dim=1)
        force_r = coeff @ targets_s - coeff.sum(-1, keepdim=True) * particles_s
        force = force + force_r / force_r.square().mean().clamp_min(1e-8).sqrt()
    return force, scale_inputs


@torch.no_grad()
def drifting_field(features, alpha, groups, group_count, *, radii=DRIFT_RADII):
    """The drifting field of Deng et al. (2026) in place of the witness gradient; same arguments and return shapes.

    The witness gradient is linear in the signed measure ``sum_k alpha_k delta(f_k)``. The drifting field needs a pair
    of distributions, so the weights are split into their positive and negative parts: the samples with ``alpha > 0``
    attract with weight ``alpha`` and those with ``alpha < 0`` repel with weight ``|alpha|``, each side at mean weight
    one. The two kernel sums of the witness gradient become affinity-normalized means with the kernel
    ``exp(-|x - y| / R)`` at the radii ``radii`` (in units of the group's mean distance). A sample never meets itself.
    The second return value is the mean squared force of every group (positive where the field is defined).
    """
    f = features.detach().double().flatten(1)
    a = alpha.detach().double().reshape(-1)
    if len(f) != len(a) or groups.numel() != len(f):
        raise ValueError("features, weights and groups must have the same sample count")
    radii = tuple(float(r) for r in radii)
    if not radii or any(not r > 0 for r in radii):
        raise ValueError("the drifting field needs positive radii")
    d = torch.zeros_like(f)
    strength = f.new_zeros(group_count)
    for group, rows in enumerate(_rows(groups, group_count)):
        if len(rows) < 2:
            continue
        x, w = f[rows], a[rows]
        pos, neg = w.clamp_min(0.0), (-w).clamp_min(0.0)
        if not float(pos.sum()) > 0 or not float(neg.sum()) > 0:
            continue
        pos = pos * (float((pos > 0).sum()) / pos.sum())
        neg = neg * (float((neg > 0).sum()) / neg.sum())
        eye = torch.eye(len(rows), dtype=f.dtype, device=f.device)
        force, scale_inputs = _drift_force(x, torch.cat([x, x]), torch.cat([neg, pos]), len(rows), torch.cat([eye, eye], dim=1), radii)
        if not bool(torch.isfinite(force).all()):
            continue
        d[rows] = force / scale_inputs
        strength[group] = force.square().mean()
    return d, strength
