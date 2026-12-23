"""Representation geometry, collapse, normality, and trajectory diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

ArrayLike = torch.Tensor | np.ndarray


def _to_float64_tensor(x: ArrayLike, *, name: str = "input") -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.detach().to(device="cpu", dtype=torch.float64)
    else:
        t = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise ValueError(
            f"`{name}` contains NaN or Inf values; clean or mask non-finite activations before running geometry diagnostics."
        )
    return t


def _to_2d_matrix(z: ArrayLike, *, name: str = "z") -> torch.Tensor:
    t = _to_float64_tensor(z, name=name)
    if t.ndim < 2:
        raise ValueError(
            f"Expected at least 2D latent tensor (..., d) for `{name}`, got shape {tuple(t.shape)}. "
            "Pass a batch of latents (N, d) or trajectory (T, d)."
        )
    if t.shape[0] == 0 or t.shape[-1] == 0:
        raise ValueError(f"`{name}` must be non-empty, got shape {tuple(t.shape)}.")
    return t.reshape(-1, t.shape[-1])


@dataclass
class EffectiveRankResult:
    """RankMe / Effective Rank result with sample-size heuristic warning."""

    erank: float
    erank_norm: float
    n_samples: int
    dim: int
    singular_values: np.ndarray
    small_sample_warning: bool
    warning_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "erank": self.erank,
            "erank_norm": self.erank_norm,
            "n_samples": self.n_samples,
            "dim": self.dim,
            "small_sample_warning": self.small_sample_warning,
            "warning_message": self.warning_message,
        }


@dataclass
class ChannelInformativenessResult:
    """Per-channel variance contribution projected onto the top-k singular modes."""

    scores: np.ndarray
    normalized_scores: np.ndarray
    low_info_channels: list[int]
    dead_channels: list[int]
    top_k: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "n_low_info": len(self.low_info_channels),
            "n_dead": len(self.dead_channels),
            "low_info_channels": self.low_info_channels,
            "dead_channels": self.dead_channels,
            "mean_score": float(np.mean(self.scores)) if self.scores.size else 0.0,
        }


@dataclass
class AlphaReqResult:
    """Power-law decay exponent `alpha` of covariance eigenspectrum."""

    alpha: float
    intercept: float
    r_squared: float
    eigenvalues: np.ndarray
    n_used: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "intercept": self.intercept,
            "r_squared": self.r_squared,
            "n_used": self.n_used,
        }


@dataclass
class SparsityStatsResult:
    """Sparsity and norm diagnostics to distinguish sparse latents from collapse."""

    l0_zero_fraction: float
    nonneg_fraction: float
    l1_mean: float
    l1_std: float
    l2_mean: float
    l2_std: float
    is_sparse_nonneg: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "l0_zero_fraction": self.l0_zero_fraction,
            "nonneg_fraction": self.nonneg_fraction,
            "l1_mean": self.l1_mean,
            "l1_std": self.l1_std,
            "l2_mean": self.l2_mean,
            "l2_std": self.l2_std,
            "is_sparse_nonneg": self.is_sparse_nonneg,
        }


@dataclass
class SIGRegResult:
    """Epps-Pulley characteristic-function normality score over 1D slices."""

    ep: float
    ep_scaled: float
    per_slice_ep: np.ndarray
    num_slices: int
    num_points: int
    t_max: float
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ep": self.ep,
            "ep_scaled": self.ep_scaled,
            "num_slices": self.num_slices,
            "num_points": self.num_points,
            "t_max": self.t_max,
            "n_samples": self.n_samples,
        }


@dataclass
class SlicedQuantileResult:
    """1D sorted-quantile matching distance between two latent distributions."""

    distance: float
    sqrt_distance: float
    per_slice_distances: np.ndarray
    num_slices: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance": self.distance,
            "sqrt_distance": self.sqrt_distance,
            "num_slices": self.num_slices,
        }


@dataclass
class TrajectoryGeometryResult:
    """Kinematic and differential-geometric properties of latent rollouts."""

    velocities: np.ndarray
    accelerations: np.ndarray
    speeds: np.ndarray
    straightness: float
    straightness_per_traj: np.ndarray
    cosine_smoothness: float
    turning_angles: np.ndarray
    mean_turning_angle: float
    curvature: np.ndarray
    mean_curvature: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "straightness": self.straightness,
            "cosine_smoothness": self.cosine_smoothness,
            "mean_turning_angle": self.mean_turning_angle,
            "mean_curvature": self.mean_curvature,
            "mean_speed": float(np.mean(self.speeds)) if self.speeds.size else 0.0,
        }


@dataclass
class LatentDriftResult:
    """ID vs. OOD distribution shift diagnostics in latent space."""

    norm_ratio: float
    centroid_shift: float
    sigreg_id: float
    sigreg_ood: float
    sigreg_delta: float
    sliced_quantile_dist: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "norm_ratio": self.norm_ratio,
            "centroid_shift": self.centroid_shift,
            "sigreg_id": self.sigreg_id,
            "sigreg_ood": self.sigreg_ood,
            "sigreg_delta": self.sigreg_delta,
            "sliced_quantile_dist": self.sliced_quantile_dist,
        }


@dataclass
class ContextSensitivityResult:
    """Ratio of context-perturbation sensitivity to adjacent-step variation."""

    ratio: float
    d_ctx: float
    d_adj: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ratio": self.ratio,
            "d_ctx": self.d_ctx,
            "d_adj": self.d_adj,
        }


@dataclass
class LoopClosureResult:
    """Latent drift across ground-truth state revisit pairs."""

    mean_drift: float
    max_drift: float
    p95_drift: float
    pair_drifts: np.ndarray
    n_pairs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_drift": self.mean_drift,
            "max_drift": self.max_drift,
            "p95_drift": self.p95_drift,
            "n_pairs": self.n_pairs,
        }


def effective_rank(
    z: ArrayLike,
    *,
    center: bool = True,
    eps: float = 1e-12,
) -> EffectiveRankResult:
    """Compute RankMe / Effective Rank `exp(-sum(p log(p + eps)))`.

    Flags a heuristic small-sample warning when `N < 10 * d`, because spectral
    entropy can be biased downward in the sample-starved regime.
    """
    mat = _to_2d_matrix(z)
    n_samples, dim = int(mat.shape[0]), int(mat.shape[1])
    if center:
        mat = mat - mat.mean(dim=0, keepdim=True)

    s = torch.linalg.svdvals(mat)
    s_sum = float(s.sum().item())
    if s_sum <= eps:
        erank = 0.0
    else:
        p = s / (s_sum + eps)
        entropy = -(p * torch.log(p + eps)).sum().item()
        erank = float(np.exp(entropy))

    max_rank = float(min(n_samples, dim))
    erank_norm = erank / max_rank if max_rank > 0 else 0.0
    small_sample_warning = bool(n_samples < 10 * dim)
    warning_msg = (
        f"Sample size N={n_samples} < 10 * d ({10 * dim}); RankMe/ERank may be downward-biased."
        if small_sample_warning
        else None
    )
    return EffectiveRankResult(
        erank=erank,
        erank_norm=float(erank_norm),
        n_samples=n_samples,
        dim=dim,
        singular_values=s.numpy(),
        small_sample_warning=small_sample_warning,
        warning_message=warning_msg,
    )


def channel_informativeness(
    z: ArrayLike,
    *,
    top_k: int | None = None,
    center: bool = True,
    low_info_threshold: float = 0.01,
) -> ChannelInformativenessResult:
    """Compute per-channel informativeness `I_c = sum_{i<=k} sigma_i^2 * v_{i,c}^2`."""
    mat = _to_2d_matrix(z)
    if center:
        mat = mat - mat.mean(dim=0, keepdim=True)

    _, s, vh = torch.linalg.svd(mat, full_matrices=False)
    k = int(s.shape[0]) if top_k is None else max(1, min(int(top_k), int(s.shape[0])))

    s2 = (s[:k] ** 2).unsqueeze(1)  # (k, 1)
    v2 = vh[:k, :] ** 2  # (k, d)
    scores = (s2 * v2).sum(dim=0).numpy()

    total = float(scores.sum())
    norm_scores = scores / (total + 1e-12) if total > 0.0 else np.zeros_like(scores)
    max_score = float(scores.max()) if scores.size > 0 else 0.0
    mean_score = float(scores.mean()) if scores.size > 0 else 0.0

    dead_cutoff = 1e-12 * max(max_score, 1.0)
    dead_channels = [int(i) for i, val in enumerate(scores) if val <= dead_cutoff]
    if mean_score <= 1e-12:
        low_info_channels = list(range(scores.size))
    else:
        low_cutoff = low_info_threshold * mean_score
        low_info_channels = [int(i) for i, val in enumerate(scores) if val < low_cutoff]

    return ChannelInformativenessResult(
        scores=scores,
        normalized_scores=norm_scores,
        low_info_channels=low_info_channels,
        dead_channels=dead_channels,
        top_k=k,
    )


def alpha_req(
    z: ArrayLike,
    *,
    center: bool = True,
    floor_ratio: float = 1e-12,
) -> AlphaReqResult:
    """Estimate power-law decay exponent `alpha` of covariance eigenvalues.

    Fits OLS `log(lambda_j) ~ -alpha * log(j) + c` where
    `lambda_j = sigma_j^2 / (N - 1)` for 1-indexed rank `j`.
    """
    mat = _to_2d_matrix(z)
    n_samples = int(mat.shape[0])
    if center:
        mat = mat - mat.mean(dim=0, keepdim=True)

    s = torch.linalg.svdvals(mat).numpy()
    denom = float(max(n_samples - 1, 1))
    eigvals = (s ** 2) / denom

    if eigvals.size == 0 or eigvals[0] <= 0.0:
        return AlphaReqResult(
            alpha=float("nan"),
            intercept=float("nan"),
            r_squared=float("nan"),
            eigenvalues=eigvals,
            n_used=0,
        )

    valid_mask = eigvals > (floor_ratio * eigvals[0])
    lam = eigvals[valid_mask]
    n_used = int(lam.size)
    if n_used < 2:
        return AlphaReqResult(
            alpha=float("nan"),
            intercept=float("nan"),
            r_squared=float("nan"),
            eigenvalues=eigvals,
            n_used=n_used,
        )

    ranks = np.arange(1, n_used + 1, dtype=np.float64)
    x = np.log(ranks)
    y = np.log(lam)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    xc = x - x_mean
    yc = y - y_mean
    ss_xx = float(np.dot(xc, xc))
    ss_xy = float(np.dot(xc, yc))
    slope = ss_xy / (ss_xx + 1e-18)
    intercept = y_mean - slope * x_mean
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(yc ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-18) if ss_tot > 1e-18 else 1.0

    return AlphaReqResult(
        alpha=float(-slope),
        intercept=float(intercept),
        r_squared=float(r2),
        eigenvalues=eigvals,
        n_used=n_used,
    )


def sparsity_stats(
    z: ArrayLike,
    *,
    tol: float = 0.0,
) -> SparsityStatsResult:
    """Compute exact-zero L0 sparsity, non-negativity, and L1/L2 norm stats."""
    mat = _to_2d_matrix(z)
    l0_zero = float((mat.abs() <= tol).to(torch.float64).mean().item())
    nonneg = float((mat >= 0.0).to(torch.float64).mean().item())
    l1 = mat.abs().sum(dim=-1)
    l2 = torch.linalg.vector_norm(mat, dim=-1)

    l1_std = float(l1.std(unbiased=False).item()) if l1.numel() > 1 else 0.0
    l2_std = float(l2.std(unbiased=False).item()) if l2.numel() > 1 else 0.0

    return SparsityStatsResult(
        l0_zero_fraction=l0_zero,
        nonneg_fraction=nonneg,
        l1_mean=float(l1.mean().item()),
        l1_std=l1_std,
        l2_mean=float(l2.mean().item()),
        l2_std=l2_std,
        is_sparse_nonneg=bool(nonneg > 0.99 and l0_zero > 0.2),
    )


def _sample_unit_directions(dim: int, num_slices: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((dim, num_slices))
    norms = np.linalg.norm(dirs, axis=0, keepdims=True)
    dirs = dirs / np.maximum(norms, 1e-12)
    return torch.from_numpy(dirs)


def sigreg_epps_pulley(
    z: ArrayLike,
    *,
    num_slices: int = 256,
    num_points: int = 17,
    t_max: float = 3.0,
    standardize: bool = False,
    seed: int = 0,
) -> SIGRegResult:
    """Epps-Pulley characteristic-function normality score over 1D random slices.

    Computes `EP = B * integral_{-t_max}^{t_max} |phi_hat(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt`
    averaged across `num_slices` random unit projections, plus sample-size-invariant
    `ep_scaled = ep / B`.
    """
    mat = _to_2d_matrix(z)
    n_samples, dim = int(mat.shape[0]), int(mat.shape[1])
    if n_samples < 2:
        raise ValueError("`sigreg_epps_pulley` requires at least 2 samples.")
    if num_points < 2:
        raise ValueError(f"`num_points` must be >= 2, got {num_points}.")

    if standardize:
        mean = mat.mean(dim=0, keepdim=True)
        std = mat.std(dim=0, keepdim=True, unbiased=False)
        mat = (mat - mean) / (std + 1e-8)

    dirs = _sample_unit_directions(dim, num_slices, seed)  # (d, M)
    t_grid = torch.linspace(0.0, float(t_max), int(num_points), dtype=torch.float64)
    dt = float(t_max) / float(num_points - 1)
    # Doubled trapezoidal weights on [0, t_max] integrate the even integrand over [-t_max, t_max].
    weights = torch.full((num_points,), 2.0 * dt, dtype=torch.float64)
    weights[0] = dt
    weights[-1] = dt
    phi0 = torch.exp(-0.5 * (t_grid ** 2))  # (P,)
    quad_weights = weights * phi0  # (P,)

    proj = mat @ dirs  # (B, M)
    per_slice_ep = np.empty(num_slices, dtype=np.float64)
    chunk_size = 64
    for start in range(0, num_slices, chunk_size):
        end = min(start + chunk_size, num_slices)
        p_chunk = proj[:, start:end]  # (B, C)
        angles = p_chunk.unsqueeze(-1) * t_grid.view(1, 1, -1)  # (B, C, P)
        cos_mean = torch.cos(angles).mean(dim=0)  # (C, P)
        sin_mean = torch.sin(angles).mean(dim=0)  # (C, P)
        err2 = (cos_mean - phi0.unsqueeze(0)) ** 2 + (sin_mean ** 2)
        ep_chunk = float(n_samples) * (err2 * quad_weights.unsqueeze(0)).sum(dim=-1)
        per_slice_ep[start:end] = ep_chunk.numpy()

    ep = float(per_slice_ep.mean())
    ep_scaled = float(ep / float(n_samples))
    return SIGRegResult(
        ep=ep,
        ep_scaled=ep_scaled,
        per_slice_ep=per_slice_ep,
        num_slices=int(num_slices),
        num_points=int(num_points),
        t_max=float(t_max),
        n_samples=n_samples,
    )


def sliced_quantile_distance(
    z_a: ArrayLike,
    z_b: ArrayLike,
    *,
    num_slices: int = 256,
    seed: int = 0,
) -> SlicedQuantileResult:
    """Compute 1D sorted-quantile matching distance `mean((sort(Z_a c) - sort(Z_b c))^2)`."""
    mat_a = _to_2d_matrix(z_a)
    mat_b = _to_2d_matrix(z_b)
    if mat_a.shape[1] != mat_b.shape[1]:
        raise ValueError(
            f"Latent dimension mismatch: {mat_a.shape[1]} vs {mat_b.shape[1]}."
        )

    dim = int(mat_a.shape[1])
    dirs = _sample_unit_directions(dim, num_slices, seed)
    proj_a = torch.sort(mat_a @ dirs, dim=0).values.numpy()  # (Na, M)
    proj_b = torch.sort(mat_b @ dirs, dim=0).values.numpy()  # (Nb, M)

    n_a, n_b = proj_a.shape[0], proj_b.shape[0]
    if n_a == n_b:
        per_slice = np.mean((proj_a - proj_b) ** 2, axis=0)
    else:
        n_grid = max(n_a, n_b)
        q_grid = np.linspace(0.0, 1.0, n_grid)
        q_a = np.linspace(0.0, 1.0, n_a) if n_a > 1 else np.array([0.0])
        q_b = np.linspace(0.0, 1.0, n_b) if n_b > 1 else np.array([0.0])
        per_slice = np.empty(num_slices, dtype=np.float64)
        for m in range(num_slices):
            va = np.interp(q_grid, q_a, proj_a[:, m])
            vb = np.interp(q_grid, q_b, proj_b[:, m])
            per_slice[m] = float(np.mean((va - vb) ** 2))

    dist = float(np.mean(per_slice))
    return SlicedQuantileResult(
        distance=dist,
        sqrt_distance=float(np.sqrt(max(0.0, dist))),
        per_slice_distances=per_slice,
        num_slices=int(num_slices),
    )


def trajectory_geometry(
    z_traj: ArrayLike,
    *,
    eps: float = 1e-8,
) -> TrajectoryGeometryResult:
    """Compute velocity, acceleration, straightness, smoothness, turning angle, and curvature.

    Accepts a single trajectory `(T, d)` or a batch of trajectories `(B, T, d)`.
    Speed-invariant `d`-D normal curvature is computed as:
        `kappa = sqrt(max(0, ||v||^2 ||a||^2 - <v, a>^2)) / (||v||^3 + eps)`.
    """
    t = _to_float64_tensor(z_traj, name="z_traj")
    if t.ndim == 2:
        batched = False
        z = t.unsqueeze(0)  # (1, T, d)
    elif t.ndim == 3:
        batched = True
        z = t
    else:
        raise ValueError(
            f"Expected 2D (T, d) or 3D (B, T, d) trajectory for `z_traj`, got shape {tuple(t.shape)}. "
            "For ViT/DiT token trajectories (B, T, N_tokens, D), pool tokens first via `z_traj.mean(dim=-2)`."
        )

    T = int(z.shape[1])
    if T < 2:
        raise ValueError(f"Trajectory must have length T >= 2, got T={T}.")

    v = z[:, 1:, :] - z[:, :-1, :]  # (B, T-1, d)
    speeds = torch.linalg.vector_norm(v, dim=-1)  # (B, T-1)
    path_len = speeds.sum(dim=-1)  # (B,)
    disp = torch.linalg.vector_norm(z[:, -1, :] - z[:, 0, :], dim=-1)  # (B,)
    straightness_per_traj = disp / (path_len + eps)  # (B,)

    if T >= 3:
        a = v[:, 1:, :] - v[:, :-1, :]  # (B, T-2, d)
        v0 = v[:, :-1, :]
        v1 = v[:, 1:, :]
        s0 = speeds[:, :-1]
        s1 = speeds[:, 1:]
        dot_v0_v1 = (v0 * v1).sum(dim=-1)
        valid_pair = (s0 > eps) & (s1 > eps)
        denom_cos = torch.where(valid_pair, s0 * s1, torch.ones_like(s0))
        cos_sim = torch.where(
            valid_pair,
            torch.clamp(dot_v0_v1 / denom_cos, -1.0, 1.0),
            torch.ones_like(s0),
        )
        # Kahan's formula: 2 * atan2(||u1 - u0||, ||u1 + u0||) avoids arccos(1 - delta) loss of precision.
        u0 = v0 / torch.where(s0 > eps, s0, torch.ones_like(s0)).unsqueeze(-1)
        u1 = v1 / torch.where(s1 > eps, s1, torch.ones_like(s1)).unsqueeze(-1)
        diff_norm = torch.linalg.vector_norm(u1 - u0, dim=-1)
        sum_norm = torch.linalg.vector_norm(u1 + u0, dim=-1)
        turning_angles = torch.where(
            valid_pair,
            2.0 * torch.atan2(diff_norm, sum_norm),
            torch.zeros_like(s0),
        )

        v_n2 = (v0 * v0).sum(dim=-1)
        a_n2 = (a * a).sum(dim=-1)
        va = (v0 * a).sum(dim=-1)
        num = torch.sqrt(torch.clamp(v_n2 * a_n2 - va * va, min=0.0))
        denom = (v_n2.sqrt() ** 3) + eps
        curvature = num / denom

        cosine_smoothness = float(cos_sim.mean().item())
        mean_turning_angle = float(turning_angles.mean().item())
        mean_curvature = float(curvature.mean().item())
    else:
        a = torch.empty((z.shape[0], 0, z.shape[2]), dtype=torch.float64)
        turning_angles = torch.empty((z.shape[0], 0), dtype=torch.float64)
        curvature = torch.empty((z.shape[0], 0), dtype=torch.float64)
        cosine_smoothness = 1.0
        mean_turning_angle = 0.0
        mean_curvature = 0.0

    v_np = v[0].numpy() if not batched else v.numpy()
    a_np = a[0].numpy() if not batched else a.numpy()
    speeds_np = speeds[0].numpy() if not batched else speeds.numpy()
    turn_np = turning_angles[0].numpy() if not batched else turning_angles.numpy()
    curv_np = curvature[0].numpy() if not batched else curvature.numpy()
    straight_np = straightness_per_traj.numpy()

    return TrajectoryGeometryResult(
        velocities=v_np,
        accelerations=a_np,
        speeds=speeds_np,
        straightness=float(straight_np.mean()),
        straightness_per_traj=straight_np,
        cosine_smoothness=cosine_smoothness,
        turning_angles=turn_np,
        mean_turning_angle=mean_turning_angle,
        curvature=curv_np,
        mean_curvature=mean_curvature,
    )


def latent_drift_ood(
    z_id: ArrayLike,
    z_ood: ArrayLike,
    *,
    num_slices: int = 256,
    seed: int = 0,
) -> LatentDriftResult:
    """Quantify latent representation shift between ID and OOD sets."""
    mat_id = _to_2d_matrix(z_id)
    mat_ood = _to_2d_matrix(z_ood)

    norm_id = float(torch.linalg.vector_norm(mat_id, dim=-1).mean().item())
    norm_ood = float(torch.linalg.vector_norm(mat_ood, dim=-1).mean().item())
    norm_ratio = norm_ood / (norm_id + 1e-12)

    centroid_shift = float(
        torch.linalg.vector_norm(mat_ood.mean(dim=0) - mat_id.mean(dim=0)).item()
    )
    sr_id = sigreg_epps_pulley(mat_id, num_slices=num_slices, seed=seed)
    sr_ood = sigreg_epps_pulley(mat_ood, num_slices=num_slices, seed=seed)
    sqd = sliced_quantile_distance(mat_id, mat_ood, num_slices=num_slices, seed=seed)

    return LatentDriftResult(
        norm_ratio=float(norm_ratio),
        centroid_shift=centroid_shift,
        sigreg_id=sr_id.ep_scaled,
        sigreg_ood=sr_ood.ep_scaled,
        sigreg_delta=float(sr_ood.ep_scaled - sr_id.ep_scaled),
        sliced_quantile_dist=sqd.distance,
    )


def context_sensitivity_ratio(
    z_ctx_perturbed: ArrayLike,
    z_ref: ArrayLike,
    z_adj: ArrayLike,
    *,
    eps: float = 1e-8,
) -> ContextSensitivityResult:
    """Compute `D_ctx / (D_adj + eps)` comparing context sensitivity to adjacent-step variation.

    Directional interpretation depends on what was perturbed to obtain `z_ctx_perturbed`:
    - **Prior-frame / causal history perturbation** (e.g., perturbing past frames `t-k`
      inside a `WindowedAdapter` while keeping `obs_t` fixed): **higher** ratio is desirable
      (`> 0`); a value near `0` flags a broken memoryless encoder ignoring history context.
    - **Distractor / nuisance channel perturbation** (e.g., perturbing irrelevant noise
      channels in `obs_t`): **lower** ratio is desirable (`~ 0`), indicating invariance to
      spurious observation context.
    """
    zp = _to_float64_tensor(z_ctx_perturbed)
    zr = _to_float64_tensor(z_ref)
    za = _to_float64_tensor(z_adj)

    if zp.shape != zr.shape:
        raise ValueError(
            f"`z_ctx_perturbed` shape {tuple(zp.shape)} must match `z_ref` shape {tuple(zr.shape)}."
        )

    d_ctx = float((zp - zr).abs().sum(dim=-1).mean().item())
    if za.shape == zr.shape:
        d_adj = float((za - zr).abs().sum(dim=-1).mean().item())
    elif za.ndim == zr.ndim and za.shape[0] == zr.shape[0] - 1 and za.shape[1:] == zr.shape[1:]:
        d_adj = float((za - zr[:-1]).abs().sum(dim=-1).mean().item())
    else:
        raise ValueError(
            f"`z_adj` shape {tuple(za.shape)} must match `z_ref` ({tuple(zr.shape)}) or `z_ref[:-1]`."
        )

    return ContextSensitivityResult(
        ratio=float(d_ctx / (d_adj + eps)),
        d_ctx=d_ctx,
        d_adj=d_adj,
    )


def loop_closure_drift(
    z_traj: ArrayLike,
    revisit_pairs: Sequence[tuple[int, int]],
) -> LoopClosureResult:
    """Compute mean, max, and p95 L2 drift `||z_i - z_j||_2` on state revisit pairs."""
    z = _to_float64_tensor(z_traj)
    if z.ndim < 2:
        raise ValueError(f"Expected trajectory of shape (T, d) or (T, ..., d), got {tuple(z.shape)}.")
    if len(revisit_pairs) == 0:
        raise ValueError("`revisit_pairs` must contain at least one (i, j) pair.")

    T = int(z.shape[0])
    drifts: list[float] = []
    for i, j in revisit_pairs:
        if not (0 <= i < T and 0 <= j < T):
            raise IndexError(f"Revisit pair ({i}, {j}) out of bounds for trajectory length {T}.")
        d = float(torch.linalg.vector_norm(z[i] - z[j], dim=-1).mean().item())
        drifts.append(d)

    arr = np.asarray(drifts, dtype=np.float64)
    return LoopClosureResult(
        mean_drift=float(np.mean(arr)),
        max_drift=float(np.max(arr)),
        p95_drift=float(np.percentile(arr, 95)),
        pair_drifts=arr,
        n_pairs=len(drifts),
    )
