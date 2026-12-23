"""Publication-ready matplotlib plotting helpers (`wt.plot.*`) for WorldTrace."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

SINGLE_COL_SIZE = (3.25, 2.4)
DOUBLE_COL_SIZE = (6.75, 2.7)
CI_BAND_ALPHA = 0.18

# Colorblind-safe Okabe-Ito palette.
PALETTE: dict[str, str] = {
    "primary": "#0072B2",
    "jepa": "#0072B2",
    "baseline": "#D55E00",
    "non_jepa": "#D55E00",
    "gt": "#009E73",
    "physics": "#009E73",
    "ood": "#E69F00",
    "warning": "#E69F00",
    "reference": "#7F7F7F",
    "auxiliary": "#CC79A7",
}

_COLOR_CYCLE = [
    PALETTE["primary"],
    PALETTE["baseline"],
    PALETTE["gt"],
    PALETTE["ood"],
    PALETTE["auxiliary"],
    PALETTE["reference"],
]


def _style_rc_params(double_col: bool = False) -> dict[str, Any]:
    return {
        "figure.figsize": DOUBLE_COL_SIZE if double_col else SINGLE_COL_SIZE,
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.linestyle": "--",
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.0,
    }


@contextmanager
def style_context(*, double_col: bool = False) -> Iterator[None]:
    """Context manager applying NeurIPS/ICWM styling without mutating global `rcParams`."""
    with mpl.rc_context(cast(Any, _style_rc_params(double_col=double_col))):
        yield


def _prepare_ax(
    ax: Axes | None,
    *,
    double_col: bool = False,
) -> tuple[Figure, Axes]:
    if ax is None:
        fig, created_ax = plt.subplots(
            figsize=DOUBLE_COL_SIZE if double_col else SINGLE_COL_SIZE
        )
        return fig, created_ax
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.25, linewidth=0.5)
    return cast(Figure, ax.figure), ax


def _pick_color(label: str, idx: int) -> str:
    low = label.lower()
    if "jepa" in low and "non" not in low and "baseline" not in low:
        return PALETTE["jepa"]
    if "baseline" in low or "non-jepa" in low or "non_jepa" in low:
        return PALETTE["baseline"]
    if "gt" in low or "physics" in low or "true" in low:
        return PALETTE["gt"]
    if "ood" in low or "warn" in low:
        return PALETTE["ood"]
    return _COLOR_CYCLE[idx % len(_COLOR_CYCLE)]


def metric_bars(
    labels: Sequence[str],
    values: Sequence[float] | Sequence[Any],
    *,
    ci_low: Sequence[float] | None = None,
    ci_high: Sequence[float] | None = None,
    colors: Sequence[str] | None = None,
    ylabel: str = "",
    title: str = "",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Bar chart with optional asymmetric 95% bootstrap error bars."""
    vals_list: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    has_ci = ci_low is not None and ci_high is not None

    for v in values:
        if hasattr(v, "estimate") and hasattr(v, "ci_low") and hasattr(v, "ci_high"):
            vals_list.append(float(v.estimate))
            lows.append(float(v.ci_low))
            highs.append(float(v.ci_high))
            has_ci = True
        else:
            vals_list.append(float(v))

    vals = np.asarray(vals_list, dtype=np.float64)
    low_arr: np.ndarray | None
    high_arr: np.ndarray | None
    if ci_low is not None and ci_high is not None:
        low_arr = np.asarray(ci_low, dtype=np.float64)
        high_arr = np.asarray(ci_high, dtype=np.float64)
    elif has_ci and len(lows) == len(vals_list):
        low_arr = np.asarray(lows, dtype=np.float64)
        high_arr = np.asarray(highs, dtype=np.float64)
    else:
        low_arr = None
        high_arr = None

    with style_context():
        fig, target_ax = _prepare_ax(ax)
        x = np.arange(len(labels))
        bar_colors = (
            list(colors)
            if colors is not None
            else [_pick_color(lbl, i) for i, lbl in enumerate(labels)]
        )
        yerr = None
        if low_arr is not None and high_arr is not None:
            yerr = np.vstack([np.maximum(0.0, vals - low_arr), np.maximum(0.0, high_arr - vals)])
        target_ax.bar(
            x,
            vals,
            color=bar_colors,
            width=0.58,
            yerr=yerr,
            capsize=3.0,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        target_ax.set_xticks(x)
        target_ax.set_xticklabels(labels)
        if ylabel:
            target_ax.set_ylabel(ylabel)
        if title:
            target_ax.set_title(title)
    return fig, target_ax


def trajectory_geometry(
    series: Mapping[str, Any] | Any,
    *,
    field: str = "curvature",
    x: Sequence[float] | np.ndarray | None = None,
    ci_bands: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    xlabel: str = "Timestep",
    ylabel: str | None = None,
    title: str = "Latent Trajectory Geometry",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot curvature, speed, or turning-angle trajectories with optional 95% CI bands."""
    if not isinstance(series, Mapping):
        series_map: Mapping[str, Any] = {"Model": series}
    else:
        series_map = series

    with style_context():
        fig, target_ax = _prepare_ax(ax)
        for idx, (label, item) in enumerate(series_map.items()):
            arr = (
                np.asarray(getattr(item, field), dtype=np.float64)
                if hasattr(item, field)
                else np.asarray(item, dtype=np.float64)
            )
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            xs = np.arange(arr.size) if x is None else np.asarray(x, dtype=np.float64)
            color = _pick_color(label, idx)
            target_ax.plot(xs[: arr.size], arr, label=label, color=color)
            if ci_bands is not None and label in ci_bands:
                lo, hi = ci_bands[label]
                target_ax.fill_between(
                    xs[: arr.size],
                    np.asarray(lo, dtype=np.float64),
                    np.asarray(hi, dtype=np.float64),
                    color=color,
                    alpha=CI_BAND_ALPHA,
                    linewidth=0.0,
                )
        target_ax.set_xlabel(xlabel)
        target_ax.set_ylabel(ylabel if ylabel is not None else field.replace("_", " ").title())
        target_ax.set_title(title)
        if len(series_map) > 1:
            target_ax.legend()
    return fig, target_ax


def eigen_spectrum(
    spectra: Mapping[str, Any] | Sequence[float] | np.ndarray,
    *,
    alphas: Mapping[str, float] | None = None,
    title: str = "Covariance Eigenspectrum",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Log-log eigenspectrum decay plot with optional `alpha_req` slope annotations."""
    if not isinstance(spectra, Mapping):
        spec_map: Mapping[str, Any] = {"Model": spectra}
    else:
        spec_map = spectra

    with style_context():
        fig, target_ax = _prepare_ax(ax)
        for idx, (label, item) in enumerate(spec_map.items()):
            if hasattr(item, "eigenvalues"):
                eigs = np.asarray(item.eigenvalues, dtype=np.float64)
                alpha_val = getattr(item, "alpha", None)
            else:
                eigs = np.asarray(item, dtype=np.float64).reshape(-1)
                alpha_val = None
            if alphas is not None and label in alphas:
                alpha_val = alphas[label]

            pos = eigs > 0.0
            eigs_pos = eigs[pos]
            ranks = np.arange(1, eigs_pos.size + 1, dtype=np.float64)
            lbl = (
                f"{label} ($\\alpha={alpha_val:.2f}$)"
                if (alpha_val is not None and np.isfinite(alpha_val))
                else label
            )
            target_ax.loglog(ranks, eigs_pos, marker="o", label=lbl, color=_pick_color(label, idx))

        target_ax.set_xlabel("Eigenvalue Rank $j$")
        target_ax.set_ylabel("Eigenvalue $\\lambda_j$")
        target_ax.set_title(title)
        target_ax.legend()
    return fig, target_ax


def sigreg_comparison(
    scores: Mapping[str, Any],
    *,
    ylabel: str = "SIGReg EP / B (lower = more Gaussian)",
    title: str = "Latent Gaussianity (SIGReg)",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Compare Epps-Pulley normality scores across models or conditions."""
    labels = list(scores.keys())
    vals: list[Any] = []
    for item in scores.values():
        if hasattr(item, "ep_scaled"):
            vals.append(float(item.ep_scaled))
        else:
            vals.append(item)
    return metric_bars(labels, vals, ylabel=ylabel, title=title, ax=ax)


def action_divergence_heatmap(
    heatmap: Any,
    *,
    horizons: Sequence[int] | None = None,
    action_labels: Sequence[str] | None = None,
    title: str = "Action Divergence Heatmap",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot `[n_action_dims, n_horizons]` action-perturbation divergence heatmap."""
    if hasattr(heatmap, "matrix"):
        mat = np.asarray(heatmap.matrix, dtype=np.float64)
        h_labels = list(heatmap.horizons) if horizons is None else list(horizons)
    else:
        mat = np.asarray(heatmap, dtype=np.float64)
        h_labels = list(range(1, mat.shape[1] + 1)) if horizons is None else list(horizons)

    a_labels = (
        [f"a[{i}]" for i in range(mat.shape[0])]
        if action_labels is None
        else list(action_labels)
    )

    with style_context():
        fig, target_ax = _prepare_ax(ax)
        target_ax.grid(False)
        im = target_ax.imshow(mat, aspect="auto", cmap="cividis", interpolation="nearest")
        target_ax.set_yticks(np.arange(len(a_labels)))
        target_ax.set_yticklabels(a_labels)

        n_h = len(h_labels)
        if n_h <= 10:
            ticks = np.arange(n_h)
        else:
            ticks = np.linspace(0, n_h - 1, 6, dtype=int)
        target_ax.set_xticks(ticks)
        target_ax.set_xticklabels([str(h_labels[i]) for i in ticks])
        target_ax.set_xlabel("Rollout Horizon")
        target_ax.set_ylabel("Action Dim")
        target_ax.set_title(title)
        fig.colorbar(im, ax=target_ax, fraction=0.046, pad=0.04, label="Latent L2 Divergence")
    return fig, target_ax


def subspace_alignment_bars(
    results: Mapping[str, Any],
    *,
    title: str = "Controllability & Observability Alignment",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Grouped bar chart comparing RCF, OCF, and ROF across models."""
    metrics = ("RCF", "OCF", "ROF")
    attrs = ("rcf", "ocf", "rof")
    model_names = list(results.keys())
    n_models = len(model_names)

    with style_context():
        fig, target_ax = _prepare_ax(ax)
        x = np.arange(len(metrics))
        width = 0.72 / max(n_models, 1)
        for idx, name in enumerate(model_names):
            res = results[name]
            vals = [
                float(getattr(res, a) if hasattr(res, a) else res[a])
                for a in attrs
            ]
            offset = (idx - 0.5 * (n_models - 1)) * width
            target_ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=name,
                color=_pick_color(name, idx),
            )
        target_ax.set_xticks(x)
        target_ax.set_xticklabels(metrics)
        target_ax.set_ylim(0.0, 1.05)
        target_ax.set_ylabel("Subspace Alignment Fraction")
        target_ax.set_title(title)
        if n_models > 1:
            target_ax.legend()
    return fig, target_ax


def hybrid_handoff_curve(
    results: Mapping[str, Any] | Any,
    *,
    ci_bands: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    ylabel: str = "Mean Trajectory Error",
    title: str = "Hybrid Handoff Horizon Sweep",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot hybrid handoff rollout error versus learned-model handoff step `L`."""
    res_map: Mapping[str, Any] = results if isinstance(results, Mapping) else {"Model": results}

    with style_context():
        fig, target_ax = _prepare_ax(ax)
        for idx, (label, res) in enumerate(res_map.items()):
            steps = list(res.handoff_steps)
            errs = np.array([res.mean_errors[L] for L in steps], dtype=np.float64)
            color = _pick_color(label, idx)
            target_ax.plot(steps, errs, marker="o", label=label, color=color)
            if ci_bands is not None and label in ci_bands:
                lo, hi = ci_bands[label]
                target_ax.fill_between(
                    steps,
                    np.asarray(lo, dtype=np.float64),
                    np.asarray(hi, dtype=np.float64),
                    color=color,
                    alpha=CI_BAND_ALPHA,
                    linewidth=0.0,
                )
        target_ax.set_xlabel("Handoff Step $L$")
        target_ax.set_ylabel(ylabel)
        target_ax.set_title(title)
        if len(res_map) > 1:
            target_ax.legend()
    return fig, target_ax


def outage_recovery_curve(
    result: Mapping[str, Any] | Any,
    *,
    ci_bands: Mapping[Any, tuple[Sequence[float], Sequence[float]]] | None = None,
    ylabel: str = "Latent L2 Error",
    title: str = "Observation Outage Snap-Back Recovery",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot post-outage error decay across recovery steps for each outage length `L`."""
    with style_context():
        fig, target_ax = _prepare_ax(ax)
        res_any: Any = result
        if hasattr(res_any, "recovery_curves"):
            items = [(f"Outage L={L}", res_any.recovery_curves[L], L) for L in res_any.outage_lengths]
        elif isinstance(result, Mapping):
            items = []
            for label, val in result.items():
                if hasattr(val, "recovery_curves"):
                    longest = max(val.outage_lengths)
                    items.append((f"{label} (L={longest})", val.recovery_curves[longest], label))
                else:
                    items.append((str(label), np.asarray(val, dtype=np.float64), label))
        else:
            raise TypeError(f"Unsupported result type for outage_recovery_curve: {type(result).__name__}")

        for idx, (label, curve, key) in enumerate(items):
            arr = np.asarray(curve, dtype=np.float64)
            xs = np.arange(1, arr.size + 1)
            color = _pick_color(label, idx)
            target_ax.plot(xs, arr, marker="o", label=label, color=color)
            if ci_bands is not None and key in ci_bands:
                lo, hi = ci_bands[key]
                target_ax.fill_between(
                    xs,
                    np.asarray(lo, dtype=np.float64),
                    np.asarray(hi, dtype=np.float64),
                    color=color,
                    alpha=CI_BAND_ALPHA,
                    linewidth=0.0,
                )

        target_ax.set_xlabel("Post-Outage Recovery Step")
        target_ax.set_ylabel(ylabel)
        target_ax.set_title(title)
        if len(items) > 1:
            target_ax.legend()
    return fig, target_ax


def ol_vs_cl_scatter(
    ol_scores: Sequence[float] | np.ndarray,
    cl_scores: Sequence[float] | np.ndarray,
    *,
    model_names: Sequence[str] | None = None,
    report: Any = None,
    xlabel: str = "Open-Loop Score",
    ylabel: str = "Closed-Loop Score",
    title: str = "Open-Loop vs. Closed-Loop Alignment",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Scatter plot diagnosing open-loop vs. closed-loop objective mismatch."""
    ol = np.asarray(ol_scores, dtype=np.float64).reshape(-1)
    cl = np.asarray(cl_scores, dtype=np.float64).reshape(-1)

    with style_context():
        fig, target_ax = _prepare_ax(ax)
        target_ax.scatter(ol, cl, color=PALETTE["primary"], s=32, zorder=3, label="Models")

        if report is not None:
            metrics = getattr(report, "metrics", report)
            best_ol = metrics.best_ol_indices[0]
            best_cl = metrics.best_cl_indices[0]
            target_ax.scatter(
                [ol[best_ol]],
                [cl[best_ol]],
                color=PALETTE["ood"],
                s=64,
                marker="D",
                zorder=4,
                label="OL-selected",
            )
            target_ax.scatter(
                [ol[best_cl]],
                [cl[best_cl]],
                color=PALETTE["gt"],
                s=72,
                marker="*",
                zorder=5,
                label="CL-best",
            )
            annot = (
                f"$\\rho={metrics.spearman_rho:.2f}$\n"
                f"regret={metrics.mean_regret:.3f}"
            )
            target_ax.text(
                0.04,
                0.95,
                annot,
                transform=target_ax.transAxes,
                va="top",
                ha="left",
                fontsize=7.5,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.8, "edgecolor": "#CCCCCC"},
            )
            target_ax.legend(loc="best", markerscale=0.85)

        if model_names is not None:
            for i, name in enumerate(model_names):
                if i < ol.size:
                    target_ax.annotate(
                        name,
                        (ol[i], cl[i]),
                        textcoords="offset points",
                        xytext=(4, 3),
                        fontsize=6.8,
                        color="#333333",
                    )

        target_ax.set_xlabel(xlabel)
        target_ax.set_ylabel(ylabel)
        target_ax.set_title(title)
    return fig, target_ax


def residual_saturation(
    decomp: Mapping[str, Any] | Any,
    *,
    title: str = "Physics Residual Saturation Across Horizon",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot residual-to-physics saturation ratio across horizon bins."""
    d_map: Mapping[str, Any] = decomp if isinstance(decomp, Mapping) else {"Model": decomp}

    with style_context():
        fig, target_ax = _prepare_ax(ax)
        for idx, (label, res) in enumerate(d_map.items()):
            centers = np.asarray(res.bin_centers, dtype=np.float64)
            ratios = np.asarray(res.bin_saturation_ratios, dtype=np.float64)
            target_ax.plot(
                centers,
                ratios,
                marker="s",
                label=label,
                color=_pick_color(label, idx),
            )
        target_ax.axhline(1.0, linestyle=":", color=PALETTE["reference"], linewidth=1.0, label="1:1 Residual=Physics")
        target_ax.set_xlabel("Horizon Bin Center")
        target_ax.set_ylabel("$\\|y_{\\mathrm{pred}} - y_{\\mathrm{phys}}\\| / \\|y_{\\mathrm{phys}}\\|$")
        target_ax.set_title(title)
        target_ax.legend()
    return fig, target_ax


def save_fig(
    fig: Figure,
    path_stem: str | Path,
    *,
    formats: Sequence[str] = ("pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Save figure cleanly in publication vector/raster formats with tight bounding boxes."""
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    with style_context():
        for fmt in formats:
            ext = fmt.lstrip(".")
            out_path = stem.with_suffix(f".{ext}")
            fig.savefig(
                out_path,
                format=ext,
                dpi=dpi,
                bbox_inches="tight",
                pad_inches=0.03,
            )
            saved.append(out_path)
    return saved
