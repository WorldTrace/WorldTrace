"""Deterministic statistical helpers for clustered world-model evaluation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import spearmanr


@dataclass
class BootstrapCI:
    """Point estimate and percentile confidence interval from cluster bootstrap."""

    estimate: float
    ci_low: float
    ci_high: float
    std_err: float
    alpha: float
    n_boot: int
    n_clusters: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PairedBootstrapResult:
    """Paired bootstrap difference and optional TOST-style equivalence verdict.

    Note:
        For a Two One-Sided Tests (TOST) equivalence procedure at 5% per-side
        significance, pass `alpha=0.10` (corresponding to a 90% confidence
        interval). Choose `equiv_margin` based on domain-specific practical
        significance.
    """

    diff: float
    ci_low: float
    ci_high: float
    std_err: float
    alpha: float
    n_boot: int
    n_clusters: int
    equiv_margin: float | None
    equivalent: bool | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OpenClosedLoopResult:
    """Open-loop vs. closed-loop correlation, mismatch, and selection regret."""

    spearman_rho: float
    rho_ci_low: float
    rho_ci_high: float
    top1_mismatch: bool
    top1_mismatch_rate: float
    mean_regret: float
    max_regret: float
    per_condition_rho: list[float]
    per_condition_mismatch: list[bool]
    per_condition_regret: list[float]
    best_ol_indices: list[int]
    best_cl_indices: list[int]
    anti_correlated: bool
    n_conditions: int
    n_models: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _group_cluster_indices(n: int, clusters: Sequence[Any] | np.ndarray | None) -> list[np.ndarray]:
    if clusters is None:
        return [np.array([i], dtype=np.int64) for i in range(n)]

    if len(clusters) != n:
        raise ValueError(f"`clusters` length ({len(clusters)}) must match `values` length ({n}).")

    groups: dict[Any, list[int]] = {}
    for idx, cid in enumerate(clusters):
        # Convert numpy scalars or unhashable small arrays to hashable keys.
        key = cid.item() if isinstance(cid, np.generic) else (tuple(cid) if isinstance(cid, (list, np.ndarray)) else cid)
        groups.setdefault(key, []).append(idx)
    return [np.asarray(idxs, dtype=np.int64) for idxs in groups.values()]


def hierarchical_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    clusters: Sequence[Any] | np.ndarray | None = None,
    *,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    """Compute a seeded cluster/hierarchical bootstrap confidence interval.

    Resamples whole episode/seed/condition clusters with replacement so
    within-cluster correlation is preserved.
    """
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("`values` must be non-empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"`alpha` must lie in (0, 1), got {alpha}.")
    if n_boot < 1:
        raise ValueError(f"`n_boot` must be >= 1, got {n_boot}.")

    cluster_indices = _group_cluster_indices(arr.size, clusters)
    n_clusters = len(cluster_indices)
    estimate = float(stat_fn(arr))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))

    if stat_fn is np.mean:
        cluster_sums = np.array([arr[idxs].sum() for idxs in cluster_indices], dtype=np.float64)
        cluster_counts = np.array([idxs.size for idxs in cluster_indices], dtype=np.float64)
        boot_stats = cluster_sums[draws].sum(axis=1) / cluster_counts[draws].sum(axis=1)
    else:
        cluster_vals = [arr[idxs] for idxs in cluster_indices]
        boot_stats = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            sample = np.concatenate([cluster_vals[k] for k in draws[b]])
            boot_stats[b] = float(stat_fn(sample))

    ci_low, ci_high = np.quantile(boot_stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    std_err = float(np.std(boot_stats, ddof=1)) if n_boot > 1 else 0.0
    return BootstrapCI(
        estimate=estimate,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        std_err=std_err,
        alpha=float(alpha),
        n_boot=int(n_boot),
        n_clusters=int(n_clusters),
    )


def paired_bootstrap_diff(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    clusters: Sequence[Any] | np.ndarray | None = None,
    *,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    equiv_margin: float | None = None,
    seed: int = 0,
) -> PairedBootstrapResult:
    """Paired cluster-bootstrap difference `stat_fn(a) - stat_fn(b)` with optional TOST check.

    When `equiv_margin` is provided, `equivalent` is `True` iff the `(1 - alpha)`
    bootstrap CI lies strictly inside `(-equiv_margin, +equiv_margin)`. Note that
    a standard 90% TOST equivalence interval corresponds to `alpha=0.10`.
    """
    arr_a = np.asarray(a, dtype=np.float64).reshape(-1)
    arr_b = np.asarray(b, dtype=np.float64).reshape(-1)
    if arr_a.size != arr_b.size or arr_a.size == 0:
        raise ValueError("`a` and `b` must be non-empty arrays of equal length.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"`alpha` must lie in (0, 1), got {alpha}.")
    if equiv_margin is not None and equiv_margin <= 0.0:
        raise ValueError(f"`equiv_margin` must be positive, got {equiv_margin}.")

    cluster_indices = _group_cluster_indices(arr_a.size, clusters)
    n_clusters = len(cluster_indices)
    point_diff = float(stat_fn(arr_a) - stat_fn(arr_b))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))

    if stat_fn is np.mean:
        diff_arr = arr_a - arr_b
        cluster_sums = np.array([diff_arr[idxs].sum() for idxs in cluster_indices], dtype=np.float64)
        cluster_counts = np.array([idxs.size for idxs in cluster_indices], dtype=np.float64)
        boot_diffs = cluster_sums[draws].sum(axis=1) / cluster_counts[draws].sum(axis=1)
    else:
        cluster_a = [arr_a[idxs] for idxs in cluster_indices]
        cluster_b = [arr_b[idxs] for idxs in cluster_indices]
        boot_diffs = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            samp_a = np.concatenate([cluster_a[k] for k in draws[i]])
            samp_b = np.concatenate([cluster_b[k] for k in draws[i]])
            boot_diffs[i] = float(stat_fn(samp_a) - stat_fn(samp_b))

    ci_low, ci_high = np.quantile(boot_diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    std_err = float(np.std(boot_diffs, ddof=1)) if n_boot > 1 else 0.0
    equivalent: bool | None = None
    if equiv_margin is not None:
        equivalent = bool(float(ci_low) > -equiv_margin and float(ci_high) < equiv_margin)

    return PairedBootstrapResult(
        diff=point_diff,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        std_err=std_err,
        alpha=float(alpha),
        n_boot=int(n_boot),
        n_clusters=int(n_clusters),
        equiv_margin=None if equiv_margin is None else float(equiv_margin),
        equivalent=equivalent,
    )


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    res = spearmanr(x, y)
    return float(res.statistic)


def open_closed_loop_metrics(
    ol_scores: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    cl_scores: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    higher_is_better_ol: bool = False,
    higher_is_better_cl: bool = False,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> OpenClosedLoopResult:
    """Compare open-loop proxy scores against closed-loop task scores.

    Supports either 1D arrays `(n_models,)` for a single condition or 2D arrays
    `(n_conditions, n_models)` for multi-condition/seed evaluation. Scores are
    internally oriented as utilities (higher = better) so positive Spearman
    `rho` indicates alignment and `rho < 0` indicates anti-correlation.
    """
    ol = np.asarray(ol_scores, dtype=np.float64)
    cl = np.asarray(cl_scores, dtype=np.float64)
    if ol.shape != cl.shape:
        raise ValueError(f"`ol_scores` shape {ol.shape} must match `cl_scores` shape {cl.shape}.")
    if ol.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D score arrays, got ndim={ol.ndim}.")

    is_single = ol.ndim == 1
    if is_single:
        ol_2d = ol[None, :]
        cl_2d = cl[None, :]
    else:
        ol_2d = ol
        cl_2d = cl

    n_conditions, n_models = ol_2d.shape
    if n_models < 2:
        raise ValueError("Need at least 2 models to evaluate open- vs. closed-loop ranking.")

    u_ol = ol_2d if higher_is_better_ol else -ol_2d
    u_cl = cl_2d if higher_is_better_cl else -cl_2d

    per_cond_rho: list[float] = []
    per_cond_mismatch: list[bool] = []
    per_cond_regret: list[float] = []
    best_ol_indices: list[int] = []
    best_cl_indices: list[int] = []

    for c in range(n_conditions):
        rho_c = _safe_spearman(u_ol[c], u_cl[c])
        per_cond_rho.append(0.0 if np.isnan(rho_c) else rho_c)

        best_ol = int(np.argmax(u_ol[c]))
        best_cl = int(np.argmax(u_cl[c]))
        best_ol_indices.append(best_ol)
        best_cl_indices.append(best_cl)

        regret = float(np.max(u_cl[c]) - u_cl[c, best_ol])
        per_cond_regret.append(max(0.0, regret))
        per_cond_mismatch.append(bool(regret > 1e-12))

    rho_point = float(np.mean(per_cond_rho))
    rng = np.random.default_rng(seed)

    boot_rhos: list[float] = []
    if n_conditions == 1:
        for _ in range(n_boot):
            idx = rng.integers(0, n_models, size=n_models)
            r = _safe_spearman(u_ol[0, idx], u_cl[0, idx])
            if not np.isnan(r):
                boot_rhos.append(r)
    else:
        cond_rho_arr = np.asarray(per_cond_rho, dtype=np.float64)
        draws = rng.integers(0, n_conditions, size=(n_boot, n_conditions))
        boot_rhos = cond_rho_arr[draws].mean(axis=1).tolist()

    if len(boot_rhos) > 0:
        ci_low, ci_high = np.quantile(boot_rhos, [alpha / 2.0, 1.0 - alpha / 2.0])
    else:
        ci_low, ci_high = rho_point, rho_point

    mismatch_rate = float(np.mean(per_cond_mismatch))
    return OpenClosedLoopResult(
        spearman_rho=rho_point,
        rho_ci_low=float(ci_low),
        rho_ci_high=float(ci_high),
        top1_mismatch=bool(mismatch_rate > 0.0),
        top1_mismatch_rate=mismatch_rate,
        mean_regret=float(np.mean(per_cond_regret)),
        max_regret=float(np.max(per_cond_regret)),
        per_condition_rho=per_cond_rho,
        per_condition_mismatch=per_cond_mismatch,
        per_condition_regret=per_cond_regret,
        best_ol_indices=best_ol_indices,
        best_cl_indices=best_cl_indices,
        anti_correlated=bool(rho_point < 0.0),
        n_conditions=int(n_conditions),
        n_models=int(n_models),
    )
