"""Offline, deterministic CPU fault-injection canary suite for WorldTrace.

Verifies that encode, step, probe, vector-export, and SQLite WAL diagnostics
reliably detect silent world-model bugs rather than passing vacuously.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import worldtrace as wt


# ===========================================================================
# 1. `encode` canaries
# ===========================================================================
def test_canary_collapsed_encoder_drops_erank_and_flags_dead_channels() -> None:
    rng = np.random.default_rng(101)
    d = 16
    z_healthy = rng.standard_normal((320, d))

    # Constant collapsed encoder (exact collapse).
    z_constant = np.tile(np.linspace(-1.0, 1.0, d), (320, 1))
    # Partially collapsed encoder: only 2 active dims, 14 dead channels.
    z_partial = np.zeros((320, d))
    z_partial[:, :2] = rng.standard_normal((320, 2))

    er_healthy = wt.geom.effective_rank(z_healthy)
    er_const = wt.geom.effective_rank(z_constant)
    er_partial = wt.geom.effective_rank(z_partial)

    ch_const = wt.geom.channel_informativeness(z_constant)
    ch_partial = wt.geom.channel_informativeness(z_partial)

    assert not er_healthy.small_sample_warning
    assert er_healthy.erank > 0.85 * d
    assert er_const.erank == 0.0
    assert len(ch_const.dead_channels) == d
    assert er_partial.erank < 2.2
    assert set(ch_partial.dead_channels) == set(range(2, d))


def test_canary_sparse_nonneg_encoder_not_misdiagnosed_as_collapse() -> None:
    """Rectified LpJEPA / S2-JEPA style ~85-90% exact-zero non-negative latents."""
    rng = np.random.default_rng(102)
    raw = rng.standard_normal((400, 32))
    # Shift by +1.28 sigma so ~90% of activations are clipped to exact 0.0.
    z_sparse = np.maximum(0.0, raw - 1.28)
    # Also test a low-rank sparse non-negative code (e.g. 6 active features).
    z_sparse_lowrank = z_sparse.copy()
    z_sparse_lowrank[:, 6:] = 0.0

    sp = wt.geom.sparsity_stats(z_sparse)
    sp_lr = wt.geom.sparsity_stats(z_sparse_lowrank)
    er_lr = wt.geom.effective_rank(z_sparse_lowrank)

    assert 0.80 <= sp.l0_zero_fraction <= 0.95
    assert sp.nonneg_fraction == 1.0
    assert sp.is_sparse_nonneg is True
    assert sp.l2_mean > 0.0

    assert sp_lr.l0_zero_fraction > 0.95
    assert sp_lr.nonneg_fraction == 1.0
    assert sp_lr.is_sparse_nonneg is True
    assert er_lr.erank < 7.0  # low ERank alone would look collapsed without sparsity_stats!


def test_canary_windowed_history_wiring_and_distractor_invariance_both_directions() -> None:
    """Verify directional context_sensitivity_ratio for history wiring vs. distractors."""
    torch.manual_seed(103)
    T, H = 20, 4
    # Obs has 3 signal channels + 3 distractor channels.
    obs_seq = torch.randn(T, 6)
    obs_seq[:, :3] = torch.cumsum(torch.randn(T, 3) * 0.4, dim=0)

    class MemorylessWindowEncoder:
        """Buggy history encoder: ignores past frames and only reads the latest frame."""

        def encode(self, obs_win: torch.Tensor) -> torch.Tensor:
            return obs_win[-1, :3]

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return z

    class TrueHistoryWindowEncoder:
        """Healthy history encoder: mixes all H frames (invariant to distractor cols 3:6)."""

        def __init__(self) -> None:
            self.weights = torch.tensor([0.15, 0.20, 0.25, 0.40]).view(H, 1)

        def encode(self, obs_win: torch.Tensor) -> torch.Tensor:
            return (obs_win[:, :3] * self.weights).sum(dim=0)

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return z

    class DistractorSensitiveEncoder:
        """Buggy encoder that leaks distractor noise channels into latent z."""

        def encode(self, obs_win: torch.Tensor) -> torch.Tensor:
            return obs_win[-1, :3] + 1.5 * obs_win[-1, 3:6]

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return z

    memless = wt.wrap_adapter(wt.WindowedAdapter(MemorylessWindowEncoder(), window_size=H))
    history = wt.wrap_adapter(wt.WindowedAdapter(TrueHistoryWindowEncoder(), window_size=H))
    dist_bad = wt.wrap_adapter(wt.WindowedAdapter(DistractorSensitiveEncoder(), window_size=H))

    # Direction A: Perturb ONLY prior frames (frame t-2) while keeping current frame t identical.
    # Evaluate on frames t=5..7 where frame t=4 is strictly in history (not current obs_t).
    obs_prior_pert = obs_seq.clone()
    obs_prior_pert[4, :3] += 4.0

    z_mem_ref = memless.rollout(obs_seq, reset_every=1).latents
    z_mem_pert = memless.rollout(obs_prior_pert, reset_every=1).latents
    csr_memless = wt.geom.context_sensitivity_ratio(
        z_mem_pert[5:8], z_mem_ref[5:8], z_mem_ref[6:9]
    )

    z_hist_ref = history.rollout(obs_seq, reset_every=1).latents
    z_hist_pert = history.rollout(obs_prior_pert, reset_every=1).latents
    csr_history = wt.geom.context_sensitivity_ratio(
        z_hist_pert[5:8], z_hist_ref[5:8], z_hist_ref[6:9]
    )

    assert np.isclose(csr_memless.ratio, 0.0, atol=1e-7)
    assert csr_history.ratio > 0.3

    # Direction B: Perturb ONLY distractor channels (cols 3:6); invariant encoder stays ~0.
    obs_dist_pert = obs_seq.clone()
    obs_dist_pert[:, 3:6] += 3.0

    z_inv_pert = history.rollout(obs_dist_pert, reset_every=1).latents
    csr_inv = wt.geom.context_sensitivity_ratio(
        z_inv_pert[:-1], z_hist_ref[:-1], z_hist_ref[1:]
    )

    z_bad_ref = dist_bad.rollout(obs_seq, reset_every=1).latents
    z_bad_pert = dist_bad.rollout(obs_dist_pert, reset_every=1).latents
    csr_bad = wt.geom.context_sensitivity_ratio(
        z_bad_pert[:-1], z_bad_ref[:-1], z_bad_ref[1:]
    )

    assert np.isclose(csr_inv.ratio, 0.0, atol=1e-7)
    assert csr_bad.ratio > 1.0


def test_canary_multimodal_dict_obs_missing_sensor_and_mask() -> None:
    torch.manual_seed(104)

    class MaskedMultimodalModel:
        def encode(self, obs: dict[str, torch.Tensor | None]) -> torch.Tensor:
            cam = obs["camera"]
            imu = obs["imu"]
            mask = obs["mask"]
            assert cam is not None and mask is not None
            base = cam * mask
            if imu is not None:
                base = base + 0.5 * imu
            return base

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return 0.9 * z if action is None else 0.9 * z + 0.2 * action

        def probe(self, z: torch.Tensor) -> torch.Tensor:
            return z[..., :2]

    wrapped = wt.wrap_adapter(MaskedMultimodalModel())
    T = 24
    obs_seq = [
        {
            "camera": torch.randn(6),
            "imu": None if t % 3 == 0 else torch.randn(6),
            "mask": torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0]),
        }
        for t in range(T)
    ]
    actions = torch.randn(T - 1, 6) * 0.2
    res = wrapped.rollout(obs_seq, actions, reset_every=2)

    assert res.latents.shape == (T, 6)
    assert res.probes is not None and res.probes.shape == (T, 2)
    assert torch.isfinite(res.latents).all()
    assert torch.isfinite(res.probes).all()

    er = wt.geom.effective_rank(res.latents)
    sr = wt.geom.sigreg_epps_pulley(res.latents, num_slices=64, seed=0)
    assert np.isfinite(er.erank) and er.erank > 1.0
    assert np.isfinite(sr.ep_scaled) and sr.ep_scaled >= 0.0


def test_canary_loop_closure_and_unequal_batch_ood_sigreg() -> None:
    # Loop-closure drift: periodic revisit pairs with injected linear drift.
    theta = np.linspace(0.0, 4.0 * np.pi, 40, endpoint=False)
    z_clean = np.stack([np.cos(theta), np.sin(theta), np.cos(2 * theta)], axis=-1)
    pairs = [(i, i + 20) for i in range(15)]
    z_drifting = z_clean + np.linspace(0.0, 1.2, 40)[:, None]

    lc_clean = wt.geom.loop_closure_drift(z_clean, pairs)
    lc_drift = wt.geom.loop_closure_drift(z_drifting, pairs)
    assert lc_clean.mean_drift < 1e-8
    assert lc_drift.mean_drift > 0.5

    # OOD Epps-Pulley EP_scaled = EP / B must separate shifted/anisotropic OOD from ID
    # even when B_id != B_ood (in both size directions!).
    rng = np.random.default_rng(105)
    d = 10
    z_id_small = rng.standard_normal((250, d))
    z_id_large = rng.standard_normal((900, d))

    # Shifted + strongly anisotropic OOD covariance.
    scales = np.linspace(0.15, 2.5, d)
    z_ood_large = rng.standard_normal((900, d)) * scales + 1.2
    z_ood_small = rng.standard_normal((250, d)) * scales + 1.2

    drift_s_vs_l = wt.geom.latent_drift_ood(z_id_small, z_ood_large, num_slices=128, seed=0)
    drift_l_vs_s = wt.geom.latent_drift_ood(z_id_large, z_ood_small, num_slices=128, seed=0)

    assert drift_s_vs_l.sigreg_ood > drift_s_vs_l.sigreg_id * 10.0
    assert drift_s_vs_l.sigreg_delta > 0.2
    assert drift_l_vs_s.sigreg_ood > drift_l_vs_s.sigreg_id * 10.0
    assert drift_l_vs_s.sigreg_delta > 0.2
    assert drift_s_vs_l.sliced_quantile_dist > 1.0
    assert drift_l_vs_s.sliced_quantile_dist > 1.0


# ===========================================================================
# 2. `step` canaries
# ===========================================================================
def test_canary_zero_action_predictor_collapses_action_rank_and_margin() -> None:
    torch.manual_seed(201)
    A = torch.eye(6) * 0.92
    B = torch.zeros(6, 3)
    B[0, 0] = 0.8
    B[1, 1] = 0.8
    B[2, 2] = 0.8

    class ResponsivePredictor:
        def encode(self, obs: torch.Tensor) -> torch.Tensor:
            return obs

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return z @ A.T + (0.0 if action is None else action @ B.T)

    class ZeroActionBugPredictor:
        """Silent bug: accepts `action` argument but ignores it completely."""

        def encode(self, obs: torch.Tensor) -> torch.Tensor:
            return obs

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return z @ A.T

    z0 = torch.randn(6)
    bank = torch.randn(24, 3)
    a_pos = torch.tensor([1.5, -1.0, 0.5])
    a_neg = torch.tensor([-1.5, 1.0, -0.5])

    ar_ok = wt.action.action_rank_empirical(ResponsivePredictor(), z0, bank, horizon=3)
    ar_bug = wt.action.action_rank_empirical(ZeroActionBugPredictor(), z0, bank, horizon=3)

    cm_ok = wt.action.counterfactual_action_margin(ResponsivePredictor(), z0, a_pos, a_neg, horizon=5)
    cm_bug = wt.action.counterfactual_action_margin(ZeroActionBugPredictor(), z0, a_pos, a_neg, horizon=5)

    assert ar_ok.erank > 2.5
    assert ar_bug.erank == 0.0
    assert cm_ok.margin > 0.5
    assert np.isclose(cm_bug.margin, 0.0, atol=1e-7)
    assert cm_bug.margin < cm_ok.margin


def test_canary_dropped_rnn_hidden_state_vs_stateful_carry() -> None:
    torch.manual_seed(202)

    class StatefulMomentumWorldModel:
        def init_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
            return torch.zeros((batch_size, 4), device=device)

        def encode(self, obs: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            h = torch.zeros_like(obs) if state is None else state.reshape_as(obs)
            h_next = 0.65 * h + 0.35 * obs
            z = 0.5 * obs + 0.5 * h_next
            return z, h_next

        def step(
            self,
            z: torch.Tensor,
            action: torch.Tensor | None = None,
            state: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            h = torch.zeros_like(z) if state is None else state.reshape_as(z)
            a = torch.zeros_like(z) if action is None else action
            h_next = 0.85 * h + 0.35 * a
            z_next = z + 0.4 * h_next + 0.1 * a
            return z_next, h_next

    base_rnn = StatefulMomentumWorldModel()

    class DroppedStateBugWrapper:
        """Silent bug: forgets to pass/return hidden state `h` across steps."""

        def encode(self, obs: torch.Tensor) -> torch.Tensor:
            z, _ = base_rnn.encode(obs, state=None)
            return z

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            z_next, _ = base_rnn.step(z, action, state=None)
            return z_next

    healthy = wt.wrap_adapter(base_rnn)
    buggy = wt.wrap_adapter(DroppedStateBugWrapper())

    T = 28
    obs_seq = torch.cumsum(torch.randn(T, 4) * 0.25, dim=0)
    actions = torch.ones(T - 1, 4) * 0.3

    r_ok = healthy.rollout(obs_seq, actions, reset_every=None)
    r_bug = buggy.rollout(obs_seq, actions, reset_every=None)
    assert r_ok.states is not None
    assert r_bug.states is None
    traj_div = float(torch.linalg.vector_norm(r_ok.latents - r_bug.latents, dim=-1).mean().item())
    assert traj_div > 0.5

    # Outage recovery differs distinctly: healthy RNN carries hidden-state drift and decays
    # smoothly over multiple steps, while dropped-state wrapper snaps to 0 immediately.
    out_ok = wt.horizon.outage_recovery_sweep(healthy, obs_seq, actions, outage_lengths=(6,), recovery_window=6)
    out_bug = wt.horizon.outage_recovery_sweep(buggy, obs_seq, actions, outage_lengths=(6,), recovery_window=6)
    assert out_ok.recovery_curves[6][0] > 0.05
    assert out_ok.recovery_curves[6][-1] < out_ok.recovery_curves[6][0]
    assert np.allclose(out_bug.recovery_curves[6], 0.0, atol=1e-6)


def test_canary_non_differentiable_numpy_simulator_fd_matches_autograd() -> None:
    """Break PyTorch autograd via NumPy inside `step` and verify FD matches autograd."""

    class DifferentiableRefSim:
        is_differentiable = True

        def encode(self, obs: torch.Tensor) -> torch.Tensor:
            return obs

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            a = torch.zeros(2, dtype=z.dtype) if action is None else action
            return torch.stack(
                [
                    z[0] + 0.1 * torch.sin(z[1]) + 0.4 * a[0],
                    0.9 * z[1] - 0.2 * z[0] * z[2] + 0.3 * a[1],
                    torch.tanh(z[2]) + 0.15 * a[0] * a[1],
                ]
            )

    class NonDiffNumpySim:
        is_differentiable = False

        def encode(self, obs: torch.Tensor) -> torch.Tensor:
            return obs

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            zn = z.detach().cpu().numpy()
            an = np.zeros(2, dtype=zn.dtype) if action is None else action.detach().cpu().numpy()
            out = np.array(
                [
                    zn[0] + 0.1 * np.sin(zn[1]) + 0.4 * an[0],
                    0.9 * zn[1] - 0.2 * zn[0] * zn[2] + 0.3 * an[1],
                    np.tanh(zn[2]) + 0.15 * an[0] * an[1],
                ],
                dtype=zn.dtype,
            )
            return torch.from_numpy(out)

    z = torch.tensor([0.4, -0.3, 0.25], dtype=torch.float64)
    a = torch.tensor([0.5, -0.6], dtype=torch.float64)

    j_auto = wt.action.local_jacobians(DifferentiableRefSim(), z, a)
    j_nd = wt.action.local_jacobians(NonDiffNumpySim(), z, a, fd_eps=1e-5)

    assert j_auto.method == "autograd"
    assert j_nd.method == "finite_difference"
    assert np.allclose(j_auto.A, j_nd.A, atol=1e-5, rtol=1e-4)
    assert j_auto.B is not None and j_nd.B is not None
    assert np.allclose(j_auto.B, j_nd.B, atol=1e-5, rtol=1e-4)


def test_canary_outage_recovery_failure_vs_healthy_snapback() -> None:
    class HealthySnapbackFilter:
        def init_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
            return torch.zeros((batch_size, 2), device=device)

        def encode(self, obs: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            h = torch.zeros_like(obs) if state is None else state.reshape_as(obs)
            h_next = 0.35 * h + 0.65 * obs
            return h_next, h_next

        def step(
            self,
            z: torch.Tensor,
            action: torch.Tensor | None = None,
            state: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            z_next = z + 0.2
            return z_next, z_next

    class DivergentBrokenFilter:
        """Broken filter: amplifies stale state after outage instead of snapping back to obs."""

        def init_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
            return torch.zeros((batch_size, 2), device=device)

        def encode(self, obs: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            h = torch.zeros_like(obs) if state is None else state.reshape_as(obs)
            h_next = 1.08 * h + 0.02 * obs
            return h_next, h_next

        def step(
            self,
            z: torch.Tensor,
            action: torch.Tensor | None = None,
            state: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            z_next = z + 0.2
            return z_next, z_next

    T = 30
    obs_seq = torch.linspace(0.0, 2.0, T).unsqueeze(-1).repeat(1, 2)
    actions = torch.zeros(T - 1, 2)

    ok = wt.horizon.outage_recovery_sweep(HealthySnapbackFilter(), obs_seq, actions, outage_lengths=(6,), recovery_window=8)
    bad = wt.horizon.outage_recovery_sweep(DivergentBrokenFilter(), obs_seq, actions, outage_lengths=(6,), recovery_window=8)

    assert ok.snap_back_ratios[6] < 0.05
    assert ok.recovery_curves[6][-1] < ok.recovery_curves[6][0]
    assert bad.snap_back_ratios[6] > 1.0
    assert bad.recovery_curves[6][-1] > bad.recovery_curves[6][0]


# ===========================================================================
# 3. `probe` & evaluation canaries
# ===========================================================================
def test_canary_physics_override_mlp_detected_by_saturation_ratio() -> None:
    T = 60
    t = torch.linspace(0.0, 3.0, T)
    z = torch.stack([torch.sin(t), torch.cos(t), t / 3.0, torch.sin(2.0 * t)], dim=-1)
    y_true = torch.stack([2.0 * torch.sin(t) + 0.1 * t, 2.0 * torch.cos(t) - 0.1 * t], dim=-1)

    # Healthy physics prior: captures ~95% of y_true; small residual correction.
    def good_phys(z_in: torch.Tensor) -> torch.Tensor:
        return 2.0 * z_in[:, :2]

    # Broken / overridden physics prior: severely mis-scaled so MLP residual dominates.
    def bad_phys(z_in: torch.Tensor) -> torch.Tensor:
        return 0.1 * z_in[:, :2]

    fit_good = wt.probe.fit_probe(
        wt.probe.PhysicsResidualProbe(good_phys, latent_dim=4, out_dim=2, hidden_dim=32),
        z,
        y_true,
        epochs=200,
        lr=2e-2,
        seed=0,
    )
    fit_bad = wt.probe.fit_probe(
        wt.probe.PhysicsResidualProbe(bad_phys, latent_dim=4, out_dim=2, hidden_dim=32),
        z,
        y_true,
        epochs=200,
        lr=2e-2,
        seed=0,
    )

    with torch.no_grad():
        dec_good = wt.probe.residual_decomposition(y_true, good_phys(z), fit_good.probe(z), n_bins=4)
        dec_bad = wt.probe.residual_decomposition(y_true, bad_phys(z), fit_bad.probe(z), n_bins=4)

    assert dec_good.r2 > 0.98 and dec_bad.r2 > 0.98  # Both look great by R^2 alone!
    assert dec_good.saturation_ratio < 0.25
    assert dec_bad.saturation_ratio > 10.0  # Silent physics-prior takeover caught!
    assert np.all(dec_bad.bin_saturation_ratios > 5.0)


def test_canary_event_timing_aligned_vs_antialigned_and_scrambled() -> None:
    E, T = 12, 48
    events = np.linspace(6, 40, E, dtype=int)

    aligned = np.zeros((E, T))
    anti_aligned = np.zeros((E, T))
    scrambled = np.zeros((E, T))
    perm = np.array([5, 0, 10, 2, 8, 11, 3, 7, 1, 9, 4, 6])

    for e, idx in enumerate(events):
        aligned[e, idx] = 5.0
        anti_aligned[e, T - 1 - idx] = 5.0
        scrambled[e, events[perm[e]]] = 5.0

    r_al = wt.probe.event_timing_alignment(aligned, events, mode="peak")
    r_anti = wt.probe.event_timing_alignment(anti_aligned, events, mode="peak")
    r_scr = wt.probe.event_timing_alignment(scrambled, events, mode="peak")

    assert np.isclose(r_al.rho, 1.0, atol=1e-6)
    assert np.isclose(r_anti.rho, -1.0, atol=1e-6)
    assert r_anti.rho < 0.0 < r_al.rho
    assert r_scr.abs_rho < 0.35


def test_canary_anticorrelated_ol_vs_cl_objective_inversion() -> None:
    ol_mse = [0.05, 0.12, 0.22, 0.35, 0.50]
    cl_return = [10.0, 25.0, 45.0, 70.0, 95.0]  # Best OL MSE gets WORST CL return!

    rep = wt.horizon.objective_mismatch_report(
        ol_mse,
        cl_return,
        model_names=["m_overfit", "m_1", "m_2", "m_3", "m_robust"],
        higher_is_better_ol=False,
        higher_is_better_cl=True,
        n_boot=500,
        seed=0,
    )
    assert rep.anti_correlated is True
    assert rep.has_mismatch is True
    assert rep.metrics.spearman_rho < -0.99
    assert rep.metrics.top1_mismatch_rate == 1.0
    assert np.isclose(rep.metrics.mean_regret, 85.0)
    assert rep.selected_ol_models == ["m_overfit"]
    assert rep.best_cl_models == ["m_robust"]
    assert "ANTI-CORRELATED" in rep.summary


# ===========================================================================
# 4. Vector export, SQLite WAL Windows lifecycle, & CPU thread-cap checks
# ===========================================================================
def test_canary_vector_export_pdf_type42_and_svg_text(tmp_path: Path) -> None:
    fig, ax = wt.plot.metric_bars(
        ["JEPA", "Baseline"],
        [0.42, 0.89],
        ylabel="Rollout Error",
        title="Editable Font Canary",
    )
    paths = wt.plot.save_fig(fig, tmp_path / "font_canary", formats=("pdf", "svg"))
    plt.close(fig)

    pdf_path, svg_path = paths[0], paths[1]
    pdf_bytes = pdf_path.read_bytes()
    svg_text = svg_path.read_text(encoding="utf-8")

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1024
    # pdf.fonttype=42 embeds TrueType font streams (/FontFile2 + /ToUnicode), never Type3 paths.
    assert b"/FontFile2" in pdf_bytes
    assert b"/ToUnicode" in pdf_bytes
    assert b"/Type3" not in pdf_bytes
    # svg.fonttype="none" preserves editable <text elements rather than path glyphs.
    assert "<text" in svg_text
    assert "Editable Font Canary" in svg_text


def test_canary_sqlite_wal_windows_reopen_compare_export_and_unlock(tmp_path: Path) -> None:
    db_path = tmp_path / "windows_wal_canary.db"
    export_path = tmp_path / "export.json"

    with wt.store.RunStore(db_path) as store:
        assert store.journal_mode() == "wal"
        r1 = store.start_run("canary_a", model_name="JEPA")
        r2 = store.start_run("canary_b", model_name="Baseline")
        store.log_metric(r1, "geom", "erank", 8.5)
        store.log_metric(r2, "geom", "erank", 3.5)

    # Reopen, compare, export, and close cleanly.
    with wt.store.RunStore(db_path) as store:
        comp = store.compare_runs(r1, r2)
        assert np.isclose(comp["geom/erank"]["diff"], 5.0)
        store.export_run_json(r1, export_path)

    data = json.loads(export_path.read_text(encoding="utf-8"))
    assert data["run"]["run_id"] == r1

    # On Windows, an unclosed/stale lock would raise PermissionError on unlink.
    db_path.unlink()
    assert not db_path.exists()
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()


def test_canary_cpu_two_threads_and_no_leftover_temp_files(tmp_path: Path) -> None:
    prev_threads = torch.get_num_threads()
    before_files = set(tmp_path.iterdir())
    try:
        torch.set_num_threads(2)
        assert torch.get_num_threads() == 2

        rng = np.random.default_rng(404)
        z = torch.from_numpy(rng.standard_normal((160, 8)).astype(np.float32))
        er = wt.geom.effective_rank(z)
        sr = wt.geom.sigreg_epps_pulley(z, num_slices=64, seed=0)

        model = wt.CallableAdapter(
            encode_fn=lambda obs: obs,
            step_fn=lambda z_in, a: 0.95 * z_in + (0.0 if a is None else 0.1 * a),
            probe_fn=lambda z_in: z_in[..., :2],
        )
        jac = wt.action.local_jacobians(model, z[0], torch.ones(8))
        out = wt.horizon.receding_horizon_sweep(model, z[:12], torch.zeros(11, 8), replan_intervals=(1, 4))
        fit = wt.probe.fit_probe(wt.probe.LinearProbe(8, 2), z, z[:, :2], epochs=120, lr=3e-2, seed=0)

        assert np.isfinite(er.erank) and er.erank > 5.0
        assert np.isfinite(sr.ep_scaled)
        assert np.isfinite(jac.A_frob)
        assert np.isclose(out.mean_errors[1], 0.0, atol=1e-6)
        assert fit.r2_score > 0.95
    finally:
        torch.set_num_threads(prev_threads)

    assert set(tmp_path.iterdir()) == before_files
