"""Tests for worldtrace.probe models, residual decomposition, event alignment, and Captum hook."""

from __future__ import annotations

import builtins
import sys

import numpy as np
import pytest
import torch

import worldtrace as wt


def test_linear_and_mlp_probe_deterministic_fit() -> None:
    rng = np.random.default_rng(0)
    z = torch.from_numpy(rng.standard_normal((250, 8)).astype(np.float32))
    w_true = torch.randn(8, 3, generator=torch.Generator().manual_seed(1))
    y_lin = z @ w_true + 0.5

    fit_a = wt.probe.fit_probe(wt.probe.LinearProbe(8, 3), z, y_lin, epochs=250, lr=5e-2, seed=42)
    fit_b = wt.probe.fit_probe(wt.probe.LinearProbe(8, 3), z, y_lin, epochs=250, lr=5e-2, seed=42)
    assert fit_a.final_loss < 1e-3
    assert fit_a.r2_score > 0.99
    assert np.allclose(fit_a.loss_history, fit_b.loss_history)

    y_nl = torch.sin(z[:, :2]) + 0.5 * (z[:, 2:4] ** 2)
    mlp_fit = wt.probe.fit_probe(wt.probe.MLPProbe(8, 2, hidden_dim=32), z, y_nl, epochs=250, lr=2e-2, seed=0)
    assert mlp_fit.final_loss < mlp_fit.loss_history[0] * 0.1
    assert mlp_fit.r2_score > 0.90


def test_physics_residual_probe_and_decomposition() -> None:
    torch.manual_seed(0)
    T = 80
    t = torch.linspace(0.0, 4.0, T)
    z = torch.stack([torch.sin(t), torch.cos(t), t / 4.0, (t / 4.0) ** 2], dim=-1)

    def physics_prior(z_in: torch.Tensor) -> torch.Tensor:
        return z_in[:, :2] * 1.5

    # Ground truth has an unmodeled nonlinear residual that grows with time.
    true_residual = torch.stack([0.4 * (z[:, 2] ** 2), -0.3 * z[:, 2]], dim=-1)
    y_phys = physics_prior(z)
    y_true = y_phys + true_residual

    probe = wt.probe.PhysicsResidualProbe(physics_prior, latent_dim=4, out_dim=2, hidden_dim=32)
    fit = wt.probe.fit_probe(probe, z, y_true, epochs=200, lr=2e-2, seed=0)
    assert fit.r2_score > 0.98

    with torch.no_grad():
        y_pred = fit.probe(z)

    decomp = wt.probe.residual_decomposition(y_true, y_phys, y_pred, n_bins=4)
    assert decomp.total_mse < decomp.physics_mse * 0.1
    assert decomp.residual_magnitude > 0.05
    assert decomp.r2 > 0.98
    assert decomp.bin_saturation_ratios.shape == (4,)
    assert decomp.bin_saturation_ratios[-1] > decomp.bin_saturation_ratios[0]


def test_event_timing_alignment_single_and_multi_feature() -> None:
    E, T = 12, 40
    event_indices = np.linspace(5, 32, E, dtype=int)

    # Spike traces aligned with event_indices.
    traces_peak = np.zeros((E, T), dtype=np.float64)
    traces_step = np.zeros((E, T), dtype=np.float64)
    for e, idx in enumerate(event_indices):
        traces_peak[e, idx] = 5.0
        traces_step[e, idx:] = 3.0

    res_peak = wt.probe.event_timing_alignment(traces_peak, event_indices, mode="peak")
    res_change = wt.probe.event_timing_alignment(traces_step, event_indices, mode="change")
    assert np.isclose(res_peak.abs_rho, 1.0, atol=1e-6)
    assert np.isclose(res_change.abs_rho, 1.0, atol=1e-6)

    # Multi-feature tensor (E, T, 3) where feature 1 carries the aligned signal.
    rng = np.random.default_rng(10)
    multi = rng.normal(0.0, 0.1, size=(E, T, 3))
    multi[:, :, 1] += traces_peak
    res_multi = wt.probe.event_timing_alignment(multi, event_indices, mode="peak")
    assert res_multi.best_feature_idx == 1
    assert np.isclose(res_multi.abs_rho, 1.0, atol=1e-6)
    assert res_multi.per_feature_abs_rho is not None and res_multi.per_feature_abs_rho.shape == (3,)


def test_attribute_with_captum_graceful_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _block_captum(name: str, *args, **kwargs):
        if name == "captum" or name.startswith("captum."):
            raise ImportError("No module named 'captum'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "captum", raising=False)
    monkeypatch.delitem(sys.modules, "captum.attr", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_captum)

    probe = wt.probe.LinearProbe(4, 2)
    z = torch.randn(3, 4)
    with pytest.raises(ImportError, match=r"worldtrace\[captum\]"):
        wt.probe.attribute_with_captum(probe, z)
