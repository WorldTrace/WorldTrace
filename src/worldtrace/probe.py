"""Latent probes, physics-residual decomposition, event alignment, and optional Captum hooks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr


class LinearProbe(nn.Module):
    """Linear readout probe mapping latent `z` to physical or task targets."""

    def __init__(self, latent_dim: int, out_dim: int, *, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(latent_dim, out_dim, bias=bias)

    def reset_parameters(self) -> None:
        self.linear.reset_parameters()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(z)


class MLPProbe(nn.Module):
    """Lightweight nonlinear MLP readout probe."""

    def __init__(
        self,
        latent_dim: int,
        out_dim: int,
        *,
        hidden_dim: int = 64,
        n_hidden: int = 2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for _ in range(max(1, n_hidden)):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.SiLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def reset_parameters(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                module.reset_parameters()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class PhysicsResidualProbe(nn.Module):
    """Hybrid probe combining an analytical physics prior with a learned latent residual.

    Computes `y_hat = y_phys + residual_mlp(z)`.
    """

    def __init__(
        self,
        physics_fn: Callable[..., torch.Tensor],
        latent_dim: int,
        out_dim: int,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.physics_fn = physics_fn
        self.residual_mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # Start close to the physics prior for stable residual learning.
        out_layer = self.residual_mlp[-1]
        assert isinstance(out_layer, nn.Linear)
        nn.init.zeros_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)

    def reset_parameters(self) -> None:
        for module in self.residual_mlp:
            if isinstance(module, nn.Linear):
                module.reset_parameters()
        out_layer = self.residual_mlp[-1]
        assert isinstance(out_layer, nn.Linear)
        nn.init.zeros_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)

    def residual(self, z: torch.Tensor) -> torch.Tensor:
        return self.residual_mlp(z)

    def forward(
        self,
        z: torch.Tensor,
        *physics_args: Any,
        **physics_kwargs: Any,
    ) -> torch.Tensor:
        if physics_args or physics_kwargs:
            y_phys = self.physics_fn(*physics_args, **physics_kwargs)
        else:
            y_phys = self.physics_fn(z)
        return y_phys + self.residual_mlp(z)


@dataclass
class ProbeFitResult:
    """Training result from `fit_probe`."""

    probe: nn.Module
    loss_history: list[float]
    final_loss: float
    r2_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_loss": self.final_loss,
            "r2_score": self.r2_score,
            "epochs": len(self.loss_history),
        }


@dataclass
class ResidualDecompositionResult:
    """Error and saturation breakdown between physics prior and learned residual."""

    physics_mse: float
    physics_l2: float
    total_mse: float
    total_l2: float
    residual_magnitude: float
    r2: float
    saturation_ratio: float
    bin_centers: np.ndarray
    bin_saturation_ratios: np.ndarray
    bin_physics_errors: np.ndarray
    bin_total_errors: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "physics_mse": self.physics_mse,
            "physics_l2": self.physics_l2,
            "total_mse": self.total_mse,
            "total_l2": self.total_l2,
            "residual_magnitude": self.residual_magnitude,
            "r2": self.r2,
            "saturation_ratio": self.saturation_ratio,
        }


@dataclass
class EventTimingResult:
    """Spearman `|rho|` alignment between feature peak/change times and true events."""

    abs_rho: float
    rho: float
    predicted_times: np.ndarray
    event_indices: np.ndarray
    best_feature_idx: int | None
    per_feature_abs_rho: np.ndarray | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "abs_rho": self.abs_rho,
            "rho": self.rho,
            "best_feature_idx": self.best_feature_idx,
        }


def fit_probe(
    probe: nn.Module,
    z_train: torch.Tensor | np.ndarray,
    y_train: torch.Tensor | np.ndarray,
    *,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    seed: int = 0,
    physics_inputs: Any = None,
    reset_parameters: bool = True,
    device: str | torch.device = "cpu",
) -> ProbeFitResult:
    """Deterministic trainer for WorldTrace probes (CPU by default, optional CUDA device)."""
    if epochs < 1:
        raise ValueError(f"`epochs` must be >= 1, got {epochs}.")

    torch.manual_seed(seed)
    target_device = torch.device(device)
    probe = probe.to(target_device)
    if reset_parameters:
        if hasattr(probe, "reset_parameters") and callable(probe.reset_parameters):
            probe.reset_parameters()
        else:
            for module in probe.modules():
                if module is not probe and isinstance(module, nn.Linear):
                    module.reset_parameters()
    z_t = (
        z_train.detach().to(device=target_device, dtype=torch.float32)
        if isinstance(z_train, torch.Tensor)
        else torch.as_tensor(np.asarray(z_train), dtype=torch.float32, device=target_device)
    )
    y_t = (
        y_train.detach().to(device=target_device, dtype=torch.float32)
        if isinstance(y_train, torch.Tensor)
        else torch.as_tensor(np.asarray(y_train), dtype=torch.float32, device=target_device)
    )
    if not bool(torch.isfinite(z_t).all().item()) or not bool(torch.isfinite(y_t).all().item()):
        raise ValueError("`z_train` and `y_train` contain NaN or Inf values; sanitize inputs before fitting.")

    def _move_phys(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().to(device=target_device, dtype=torch.float32)
        if isinstance(obj, tuple):
            return tuple(_move_phys(item) for item in obj)
        return obj

    phys_t = None if physics_inputs is None else _move_phys(physics_inputs)

    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    loss_history: list[float] = []

    probe.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        if phys_t is not None and isinstance(probe, PhysicsResidualProbe):
            if isinstance(phys_t, tuple):
                pred = probe(z_t, *phys_t)
            else:
                pred = probe(z_t, phys_t)
        else:
            pred = probe(z_t)
        loss = criterion(pred, y_t)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    probe.eval()
    with torch.no_grad():
        if phys_t is not None and isinstance(probe, PhysicsResidualProbe):
            if isinstance(phys_t, tuple):
                final_pred = probe(z_t, *phys_t)
            else:
                final_pred = probe(z_t, phys_t)
        else:
            final_pred = probe(z_t)
        ss_res = float(((y_t - final_pred) ** 2).sum().item())
        y_mean = y_t.mean(dim=0, keepdim=True)
        ss_tot = float(((y_t - y_mean) ** 2).sum().item())
        r2 = 1.0 - ss_res / (ss_tot + 1e-12) if ss_tot > 1e-12 else 1.0

    return ProbeFitResult(
        probe=probe,
        loss_history=loss_history,
        final_loss=loss_history[-1],
        r2_score=float(r2),
    )


def _to_np_f64(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def residual_decomposition(
    y_true: torch.Tensor | np.ndarray,
    y_phys: torch.Tensor | np.ndarray,
    y_pred: torch.Tensor | np.ndarray,
    *,
    n_bins: int = 4,
    eps: float = 1e-12,
) -> ResidualDecompositionResult:
    """Decompose hybrid prediction error into physics prior error and residual saturation."""
    yt = _to_np_f64(y_true)
    yp = _to_np_f64(y_phys)
    yh = _to_np_f64(y_pred)
    if not (yt.shape == yp.shape == yh.shape):
        raise ValueError(
            f"Shapes must match: y_true={yt.shape}, y_phys={yp.shape}, y_pred={yh.shape}."
        )
    if not (np.isfinite(yt).all() and np.isfinite(yp).all() and np.isfinite(yh).all()):
        raise ValueError("`y_true`, `y_phys`, and `y_pred` contain NaN or Inf values.")
    if yt.ndim == 1:
        yt = yt[:, None]
        yp = yp[:, None]
        yh = yh[:, None]

    phys_diff = yp - yt
    tot_diff = yh - yt
    res_corr = yh - yp

    physics_mse = float(np.mean(phys_diff ** 2))
    total_mse = float(np.mean(tot_diff ** 2))
    physics_l2 = float(np.mean(np.linalg.norm(phys_diff, axis=-1)))
    total_l2 = float(np.mean(np.linalg.norm(tot_diff, axis=-1)))
    res_mag_arr = np.linalg.norm(res_corr, axis=-1)
    phys_norm_arr = np.linalg.norm(yp, axis=-1)
    residual_magnitude = float(np.mean(res_mag_arr))
    sat_arr = res_mag_arr / (phys_norm_arr + eps)
    saturation_ratio = float(np.mean(sat_arr))

    ss_res = float(np.sum(tot_diff ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=tuple(range(yt.ndim - 1)), keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + eps) if ss_tot > eps else 1.0

    # Horizon binning along time axis: axis 0 for (T, D), axis 1 for (B, T, D).
    if yt.ndim == 2:
        t_len = yt.shape[0]
        sat_t = sat_arr  # (T,)
        phys_err_t = np.linalg.norm(phys_diff, axis=-1)
        tot_err_t = np.linalg.norm(tot_diff, axis=-1)
    else:
        t_len = yt.shape[1]
        sat_t = sat_arr.mean(axis=0)  # (T,)
        phys_err_t = np.linalg.norm(phys_diff, axis=-1).mean(axis=0)
        tot_err_t = np.linalg.norm(tot_diff, axis=-1).mean(axis=0)

    eff_bins = max(1, min(int(n_bins), t_len))
    splits = np.array_split(np.arange(t_len), eff_bins)
    bin_centers = np.array([float(np.mean(idx)) for idx in splits], dtype=np.float64)
    bin_sat = np.array([float(np.mean(sat_t[idx])) for idx in splits], dtype=np.float64)
    bin_phys_err = np.array([float(np.mean(phys_err_t[idx])) for idx in splits], dtype=np.float64)
    bin_tot_err = np.array([float(np.mean(tot_err_t[idx])) for idx in splits], dtype=np.float64)

    return ResidualDecompositionResult(
        physics_mse=physics_mse,
        physics_l2=physics_l2,
        total_mse=total_mse,
        total_l2=total_l2,
        residual_magnitude=residual_magnitude,
        r2=float(r2),
        saturation_ratio=saturation_ratio,
        bin_centers=bin_centers,
        bin_saturation_ratios=bin_sat,
        bin_physics_errors=bin_phys_err,
        bin_total_errors=bin_tot_err,
    )


def _extract_event_times(traces_2d: np.ndarray, mode: str) -> np.ndarray:
    if mode == "peak":
        return np.argmax(np.abs(traces_2d), axis=1).astype(np.float64)
    if mode == "change":
        diffs = np.abs(np.diff(traces_2d, axis=1))
        return (np.argmax(diffs, axis=1) + 1).astype(np.float64)
    raise ValueError(f"`mode` must be 'peak' or 'change', got {mode!r}.")


def event_timing_alignment(
    feature_traces: torch.Tensor | np.ndarray,
    event_indices: Sequence[int] | np.ndarray,
    *,
    mode: str = "peak",
) -> EventTimingResult:
    """Compute Spearman `|rho|` between feature peak/change times and true event indices.

    Accepts `feature_traces` of shape `(E, T)` for a single feature trace across
    `E` episodes, or `(E, T, F)` for `F` candidate features (returning the best
    feature alignment as well as per-feature `|rho|`).
    """
    traces = _to_np_f64(feature_traces)
    events = np.asarray(event_indices, dtype=np.float64).reshape(-1)
    if traces.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (E, T) or 3D (E, T, F) feature traces, got {traces.shape}.")
    if traces.shape[0] != events.size:
        raise ValueError(
            f"Episode count mismatch: traces={traces.shape[0]} vs event_indices={events.size}."
        )
    if events.size < 2:
        raise ValueError("Need at least 2 episodes/events to compute Spearman alignment.")

    def _safe_rho(pred_t: np.ndarray) -> float:
        if np.all(pred_t == pred_t[0]) or np.all(events == events[0]):
            return 0.0
        r = float(spearmanr(pred_t, events).statistic)
        return 0.0 if np.isnan(r) else r

    if traces.ndim == 2:
        pred_times = _extract_event_times(traces, mode)
        rho = _safe_rho(pred_times)
        return EventTimingResult(
            abs_rho=abs(rho),
            rho=rho,
            predicted_times=pred_times,
            event_indices=events,
            best_feature_idx=None,
            per_feature_abs_rho=None,
        )

    n_features = traces.shape[2]
    per_feat_rho = np.empty(n_features, dtype=np.float64)
    per_feat_times: list[np.ndarray] = []
    for f in range(n_features):
        pt = _extract_event_times(traces[:, :, f], mode)
        per_feat_times.append(pt)
        per_feat_rho[f] = _safe_rho(pt)

    per_feat_abs = np.abs(per_feat_rho)
    best_idx = int(np.argmax(per_feat_abs))
    return EventTimingResult(
        abs_rho=float(per_feat_abs[best_idx]),
        rho=float(per_feat_rho[best_idx]),
        predicted_times=per_feat_times[best_idx],
        event_indices=events,
        best_feature_idx=best_idx,
        per_feature_abs_rho=per_feat_abs,
    )


def attribute_with_captum(
    probe: nn.Module,
    z: torch.Tensor,
    *,
    target: int | None = None,
    method: str = "integrated_gradients",
    **kwargs: Any,
) -> torch.Tensor:
    """Lazy Captum attribution wrapper; raises actionable ImportError if captum is missing."""
    try:
        from captum import attr as captum_attr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Install optional extra: pip install 'worldtrace[captum]'"
        ) from exc

    method_map = {
        "integrated_gradients": captum_attr.IntegratedGradients,
        "saliency": captum_attr.Saliency,
        "input_x_gradient": captum_attr.InputXGradient,
    }
    if method not in method_map:
        raise ValueError(
            f"Unsupported Captum method {method!r}. Expected one of {sorted(method_map)}."
        )

    attributor = method_map[method](probe)
    z_in = z.detach().clone().requires_grad_(True)
    return attributor.attribute(z_in, target=target, **kwargs).detach()
