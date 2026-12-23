"""Horizon rollouts, hybrid handoff, outage recovery, and objective mismatch diagnostics."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .adapter import Action, Obs, wrap_adapter
from .stats import OpenClosedLoopResult, open_closed_loop_metrics


@dataclass
class HybridHandoffResult:
    """Errors from running a learned world model for `L` steps before handing off to GT/filter."""

    handoff_steps: list[int]
    mean_errors: dict[int, float]
    final_errors: dict[int, float]
    error_curves: dict[int, np.ndarray]
    trajectories: dict[int, np.ndarray]

    def to_dict(self) -> dict[str, Any]:
        return {
            "handoff_steps": self.handoff_steps,
            "mean_errors": self.mean_errors,
            "final_errors": self.final_errors,
        }


@dataclass
class OutageRecoveryResult:
    """Latent drift during observation outage and snap-back recovery after resumption."""

    outage_lengths: list[int]
    recovery_window: int
    outage_start: int
    peak_outage_errors: dict[int, float]
    recovery_curves: dict[int, np.ndarray]
    full_error_curves: dict[int, np.ndarray]
    snap_back_ratios: dict[int, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "outage_lengths": self.outage_lengths,
            "recovery_window": self.recovery_window,
            "outage_start": self.outage_start,
            "peak_outage_errors": self.peak_outage_errors,
            "snap_back_ratios": self.snap_back_ratios,
        }


@dataclass
class RecedingHorizonResult:
    """Receding-horizon (`pi_k`) rollout error as a function of re-encoding interval `k`."""

    replan_intervals: list[int]
    mean_errors: dict[int, float]
    max_errors: dict[int, float]
    error_curves: dict[int, np.ndarray]

    def to_dict(self) -> dict[str, Any]:
        return {
            "replan_intervals": self.replan_intervals,
            "mean_errors": self.mean_errors,
            "max_errors": self.max_errors,
        }


@dataclass
class CompoundingErrorResult:
    """Compounding error ratios `e_t / (t * e_1)` and log-log growth slope."""

    ratios: np.ndarray
    final_ratio: float
    max_ratio: float
    log_log_slope: float
    horizons: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_ratio": self.final_ratio,
            "max_ratio": self.max_ratio,
            "log_log_slope": self.log_log_slope,
        }


@dataclass
class ObjectiveMismatchReport:
    """Structured report diagnosing open-loop vs. closed-loop objective mismatch."""

    metrics: OpenClosedLoopResult
    model_names: list[str]
    selected_ol_models: list[str]
    best_cl_models: list[str]
    has_mismatch: bool
    anti_correlated: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        d = self.metrics.to_dict()
        d.update(
            {
                "model_names": self.model_names,
                "selected_ol_models": self.selected_ol_models,
                "best_cl_models": self.best_cl_models,
                "has_mismatch": self.has_mismatch,
                "summary": self.summary,
            }
        )
        return d


def _call_gt_rollout(
    gt_rollout_fn: Callable[..., Any],
    init_state: torch.Tensor,
    rem_actions: Any,
    start_step: int,
) -> torch.Tensor:
    sig = inspect.signature(gt_rollout_fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    has_start_kw = "start_step" in sig.parameters
    if has_start_kw:
        out = gt_rollout_fn(init_state, rem_actions, start_step=start_step)
    elif has_varargs or len(params) >= 3:
        out = gt_rollout_fn(init_state, rem_actions, start_step)
    else:
        out = gt_rollout_fn(init_state, rem_actions)
    if isinstance(out, torch.Tensor):
        return out.detach()
    return torch.as_tensor(np.asarray(out), dtype=init_state.dtype)


def _slice_actions(actions: Any, start: int) -> Any:
    if actions is None:
        return None
    return actions[start:]


def _default_step_l2(pred: torch.Tensor, ref: torch.Tensor) -> np.ndarray:
    diff = (pred.detach().cpu().double() - ref.detach().cpu().double())
    err = torch.linalg.vector_norm(diff, dim=-1)
    if err.ndim > 1:
        err = err.mean(dim=tuple(range(1, err.ndim)))
    return err.numpy()


def hybrid_handoff_sweep(
    adapter: Any,
    obs_seq: torch.Tensor | Sequence[Obs] | Mapping[str, torch.Tensor | None],
    actions: torch.Tensor | Sequence[Action] | None,
    gt_rollout_fn: Callable[..., Any],
    *,
    handoff_steps: Sequence[int] = (6, 24, 48),
    metric_fn: Callable[[torch.Tensor, torch.Tensor], np.ndarray | torch.Tensor] | None = None,
    gt_traj: torch.Tensor | np.ndarray | None = None,
) -> HybridHandoffResult:
    """Run learned model for `L` steps then hand off to `gt_rollout_fn` (or baseline filter)."""
    wrapped = wrap_adapter(adapter)
    with torch.no_grad():
        open_rollout = wrapped.rollout(obs_seq, actions, reset_every=None)
        learned_traj = open_rollout.probes if open_rollout.probes is not None else open_rollout.latents
        T = int(learned_traj.shape[0])

        if gt_traj is not None:
            ref_traj = (
                gt_traj.detach()
                if isinstance(gt_traj, torch.Tensor)
                else torch.as_tensor(np.asarray(gt_traj), dtype=learned_traj.dtype)
            )
        else:
            ref_raw = _call_gt_rollout(gt_rollout_fn, learned_traj[0], actions, start_step=0)
            if ref_raw.shape[0] == T - 1:
                ref_traj = torch.cat([learned_traj[:1], ref_raw], dim=0)
            else:
                ref_traj = ref_raw[:T]

        valid_steps = [int(L) for L in handoff_steps if 0 <= int(L) < T]
        if not valid_steps:
            valid_steps = [max(1, T - 1)]

        mean_errors: dict[int, float] = {}
        final_errors: dict[int, float] = {}
        error_curves: dict[int, np.ndarray] = {}
        trajectories: dict[int, np.ndarray] = {}

        for L in valid_steps:
            if L == 0:
                hybrid = ref_traj.clone()
            else:
                handoff_state = learned_traj[L]
                rem_actions = _slice_actions(actions, L)
                suffix = _call_gt_rollout(gt_rollout_fn, handoff_state, rem_actions, start_step=L)
                expected_incl = T - L
                expected_excl = T - L - 1
                if suffix.shape[0] == expected_incl:
                    hybrid = torch.cat([learned_traj[:L], suffix], dim=0)
                elif suffix.shape[0] == expected_excl:
                    hybrid = torch.cat([learned_traj[: L + 1], suffix], dim=0)
                elif suffix.shape[0] > expected_incl:
                    hybrid = torch.cat([learned_traj[:L], suffix[:expected_incl]], dim=0)
                else:
                    raise ValueError(
                        f"`gt_rollout_fn` returned length {suffix.shape[0]} at handoff L={L}; "
                        f"expected {expected_incl} (inclusive) or {expected_excl} (exclusive)."
                    )

            if metric_fn is None:
                curve = _default_step_l2(hybrid, ref_traj)
            else:
                raw_metric = metric_fn(hybrid, ref_traj)
                curve = (
                    raw_metric.detach().cpu().numpy()
                    if isinstance(raw_metric, torch.Tensor)
                    else np.asarray(raw_metric, dtype=np.float64)
                )
            curve = np.asarray(curve, dtype=np.float64).reshape(-1)
            error_curves[L] = curve
            mean_errors[L] = float(np.mean(curve))
            final_errors[L] = float(curve[-1])
            trajectories[L] = hybrid.detach().cpu().numpy()

    return HybridHandoffResult(
        handoff_steps=valid_steps,
        mean_errors=mean_errors,
        final_errors=final_errors,
        error_curves=error_curves,
        trajectories=trajectories,
    )


def outage_recovery_sweep(
    adapter: Any,
    obs_seq: torch.Tensor | Sequence[Obs] | Mapping[str, torch.Tensor | None],
    actions: torch.Tensor | Sequence[Action] | None,
    *,
    outage_lengths: Sequence[int] = (4, 8, 16),
    recovery_window: int = 8,
    outage_start: int = 2,
) -> OutageRecoveryResult:
    """Mask observations for `L` steps, resume `encode(obs_t)`, and measure snap-back recovery."""
    wrapped = wrap_adapter(adapter)
    with torch.no_grad():
        ref_rollout = wrapped.rollout(obs_seq, actions, reset_every=1)
        z_ref = ref_rollout.latents
        T = int(z_ref.shape[0])
        if T < 2:
            raise ValueError(
                f"`outage_recovery_sweep` requires sequence length T >= 2, got T={T}."
            )

        start = min(int(outage_start), max(1, T - 2))
        valid_lengths = [int(L) for L in outage_lengths if L >= 1 and start + int(L) < T]
        if not valid_lengths:
            fallback_L = max(1, T - start - 1)
            valid_lengths = [fallback_L]

        peak_errors: dict[int, float] = {}
        recovery_curves: dict[int, np.ndarray] = {}
        full_curves: dict[int, np.ndarray] = {}
        snap_back_ratios: dict[int, float] = {}

        for L in valid_lengths:
            mask = np.zeros(T, dtype=bool)
            mask[start : start + L] = True
            rollout_out = wrapped.rollout(obs_seq, actions, outage_mask=mask)
            err_curve = _default_step_l2(rollout_out.latents, z_ref)

            end_idx = start + L
            peak_err = float(np.max(err_curve[start:end_idx]))
            rec_end = min(T, end_idx + int(recovery_window))
            rec_curve = err_curve[end_idx:rec_end]

            full_curves[L] = err_curve
            peak_errors[L] = peak_err
            recovery_curves[L] = rec_curve
            final_rec = float(rec_curve[-1]) if rec_curve.size > 0 else peak_err
            snap_back_ratios[L] = float(final_rec / (peak_err + 1e-12))

    return OutageRecoveryResult(
        outage_lengths=valid_lengths,
        recovery_window=int(recovery_window),
        outage_start=start,
        peak_outage_errors=peak_errors,
        recovery_curves=recovery_curves,
        full_error_curves=full_curves,
        snap_back_ratios=snap_back_ratios,
    )


def receding_horizon_sweep(
    adapter: Any,
    obs_seq: torch.Tensor | Sequence[Obs] | Mapping[str, torch.Tensor | None],
    actions: torch.Tensor | Sequence[Action] | None,
    *,
    replan_intervals: Sequence[int] = (1, 4, 8, 16),
    gt_traj: torch.Tensor | np.ndarray | None = None,
) -> RecedingHorizonResult:
    """Re-encode observations every `k` steps (`pi_k` decomposition) and track rollout error."""
    wrapped = wrap_adapter(adapter)
    intervals = [int(k) for k in replan_intervals if int(k) >= 1]
    if not intervals:
        raise ValueError("`replan_intervals` must contain at least one integer >= 1.")

    with torch.no_grad():
        ref_rollout = wrapped.rollout(obs_seq, actions, reset_every=1)
        if gt_traj is not None and ref_rollout.probes is not None:
            ref_target = (
                gt_traj.detach()
                if isinstance(gt_traj, torch.Tensor)
                else torch.as_tensor(np.asarray(gt_traj), dtype=ref_rollout.probes.dtype)
            )
            use_probe = True
        else:
            ref_target = ref_rollout.latents
            use_probe = False

        mean_errors: dict[int, float] = {}
        max_errors: dict[int, float] = {}
        error_curves: dict[int, np.ndarray] = {}

        for k in intervals:
            res = wrapped.rollout(obs_seq, actions, reset_every=k)
            pred = res.probes if (use_probe and res.probes is not None) else res.latents
            curve = _default_step_l2(pred, ref_target)
            error_curves[k] = curve
            mean_errors[k] = float(np.mean(curve))
            max_errors[k] = float(np.max(curve))

    return RecedingHorizonResult(
        replan_intervals=intervals,
        mean_errors=mean_errors,
        max_errors=max_errors,
        error_curves=error_curves,
    )


def compounding_error_ratio(
    step_errors: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-12,
) -> CompoundingErrorResult:
    """Compute compounding error ratio `e_t / (t * e_1)` and log-log growth slope."""
    errs = np.asarray(step_errors, dtype=np.float64).reshape(-1)
    if errs.size == 0:
        raise ValueError("`step_errors` must be non-empty.")
    if not np.isfinite(errs).all():
        raise ValueError("`step_errors` contains NaN or Inf values.")

    horizons = np.arange(1, errs.size + 1, dtype=np.float64)
    e1 = float(errs[0])
    ratios = errs / (horizons * (e1 + eps))

    pos_mask = errs > eps
    if int(np.sum(pos_mask)) >= 2:
        x = np.log(horizons[pos_mask])
        y = np.log(errs[pos_mask])
        xc = x - x.mean()
        yc = y - y.mean()
        slope = float(np.dot(xc, yc) / (np.dot(xc, xc) + eps))
    else:
        slope = 0.0

    return CompoundingErrorResult(
        ratios=ratios,
        final_ratio=float(ratios[-1]),
        max_ratio=float(np.max(ratios)),
        log_log_slope=slope,
        horizons=horizons,
    )


def objective_mismatch_report(
    ol_scores: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    cl_scores: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    model_names: Sequence[str] | None = None,
    **kwargs: Any,
) -> ObjectiveMismatchReport:
    """Wrap `stats.open_closed_loop_metrics` to report top-1 mismatch, regret, and anti-correlation."""
    metrics = open_closed_loop_metrics(ol_scores, cl_scores, **kwargs)
    if model_names is None:
        names = [f"model_{i}" for i in range(metrics.n_models)]
    else:
        names = list(model_names)
        if len(names) != metrics.n_models:
            raise ValueError(
                f"`model_names` length ({len(names)}) must match number of models ({metrics.n_models})."
            )

    selected_ol = [names[i] for i in metrics.best_ol_indices]
    best_cl = [names[i] for i in metrics.best_cl_indices]

    status = "ANTI-CORRELATED" if metrics.anti_correlated else (
        "MISMATCH" if metrics.top1_mismatch else "ALIGNED"
    )
    summary = (
        f"[{status}] Spearman rho={metrics.spearman_rho:.3f} "
        f"(CI [{metrics.rho_ci_low:.3f}, {metrics.rho_ci_high:.3f}]), "
        f"top-1 mismatch rate={metrics.top1_mismatch_rate:.2%}, "
        f"mean regret={metrics.mean_regret:.4f}, max regret={metrics.max_regret:.4f}."
    )
    return ObjectiveMismatchReport(
        metrics=metrics,
        model_names=names,
        selected_ol_models=selected_ol,
        best_cl_models=best_cl,
        has_mismatch=metrics.top1_mismatch,
        anti_correlated=metrics.anti_correlated,
        summary=summary,
    )
