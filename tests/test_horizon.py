"""Tests for worldtrace.horizon handoff, outage recovery, receding horizon, and mismatch."""

from __future__ import annotations

import numpy as np
import torch

import worldtrace as wt


class BiasedLinearModel:
    """World model with a constant per-step drift bias relative to exact dynamics."""

    def __init__(self, drift: float = 0.08) -> None:
        self.drift = drift

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.clone()

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        a = 0.0 if action is None else action
        return z + a + self.drift

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return z


class StatefulDecayModel:
    """Stateful model whose hidden state carries outage drift and decays smoothly after resumption."""

    def init_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros((batch_size, 2), device=device)

    def encode(self, obs: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros_like(obs) if state is None else state.reshape_as(obs)
        h_next = 0.5 * h + 0.5 * obs
        return h_next, h_next

    def step(
        self,
        z: torch.Tensor,
        action: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a = 0.0 if action is None else action
        z_next = z + a + 0.25  # systematic drift during outage
        return z_next, z_next


def _exact_gt_rollout(init_state: torch.Tensor, rem_actions: torch.Tensor) -> torch.Tensor:
    states = [init_state]
    curr = init_state
    for t in range(rem_actions.shape[0]):
        curr = curr + rem_actions[t]
        states.append(curr)
    return torch.stack(states, dim=0)


def test_hybrid_handoff_sweep_error_grows_with_handoff_step() -> None:
    T = 40
    actions = torch.ones(T - 1, 2) * 0.1
    obs_seq = _exact_gt_rollout(torch.zeros(2), actions)
    model = BiasedLinearModel(drift=0.05)

    res = wt.horizon.hybrid_handoff_sweep(
        model,
        obs_seq,
        actions,
        _exact_gt_rollout,
        handoff_steps=(0, 6, 18, 30),
        gt_traj=obs_seq,
    )
    assert res.handoff_steps == [0, 6, 18, 30]
    assert np.isclose(res.mean_errors[0], 0.0, atol=1e-8)
    assert res.mean_errors[6] < res.mean_errors[18] < res.mean_errors[30]
    assert res.final_errors[6] < res.final_errors[18] < res.final_errors[30]


def test_outage_recovery_sweep_stateless_and_stateful_snapback() -> None:
    T = 36
    actions = torch.ones(T - 1, 2) * 0.1
    obs_seq = _exact_gt_rollout(torch.zeros(2), actions)

    # Stateless model snaps back to 0 immediately when encode(obs_t) resumes.
    res_stateless = wt.horizon.outage_recovery_sweep(
        BiasedLinearModel(drift=0.1),
        obs_seq,
        actions,
        outage_lengths=(4, 8),
        recovery_window=6,
    )
    assert res_stateless.peak_outage_errors[8] > res_stateless.peak_outage_errors[4] > 0.0
    assert np.allclose(res_stateless.recovery_curves[8], 0.0, atol=1e-6)
    assert res_stateless.snap_back_ratios[8] < 1e-6

    # Stateful model shows smooth exponential snap-back decay over recovery_window.
    res_stateful = wt.horizon.outage_recovery_sweep(
        StatefulDecayModel(),
        obs_seq,
        actions,
        outage_lengths=(4, 8),
        recovery_window=6,
    )
    rec = res_stateful.recovery_curves[8]
    assert rec.size == 6
    assert rec[0] > rec[-1]
    assert res_stateful.snap_back_ratios[8] < 0.25


def test_receding_horizon_sweep_monotonicity() -> None:
    T = 32
    actions = torch.ones(T - 1, 2) * 0.1
    obs_seq = _exact_gt_rollout(torch.zeros(2), actions)
    res = wt.horizon.receding_horizon_sweep(
        BiasedLinearModel(drift=0.05),
        obs_seq,
        actions,
        replan_intervals=(1, 4, 8, 16),
    )
    assert np.isclose(res.mean_errors[1], 0.0, atol=1e-8)
    assert res.mean_errors[1] < res.mean_errors[4] < res.mean_errors[8] < res.mean_errors[16]


def test_compounding_error_ratio_linear_vs_quadratic() -> None:
    t = np.arange(1, 21, dtype=np.float64)
    lin = wt.horizon.compounding_error_ratio(0.2 * t)
    quad = wt.horizon.compounding_error_ratio(0.2 * (t ** 2))

    assert np.allclose(lin.ratios, 1.0, atol=1e-6)
    assert np.isclose(lin.log_log_slope, 1.0, atol=1e-6)
    assert np.allclose(quad.ratios, t, atol=1e-6)
    assert np.isclose(quad.log_log_slope, 2.0, atol=1e-6)


def test_objective_mismatch_report_aligned_and_anticorrelated() -> None:
    # Aligned: lower OL MSE -> lower CL error.
    ol_good = [0.1, 0.2, 0.3, 0.4, 0.5]
    cl_good = [1.0, 2.0, 3.0, 4.0, 5.0]
    rep_good = wt.horizon.objective_mismatch_report(
        ol_good,
        cl_good,
        model_names=["m0", "m1", "m2", "m3", "m4"],
        n_boot=400,
        seed=0,
    )
    assert np.isclose(rep_good.metrics.spearman_rho, 1.0)
    assert not rep_good.has_mismatch
    assert not rep_good.anti_correlated
    assert rep_good.metrics.mean_regret == 0.0
    assert rep_good.selected_ol_models == ["m0"]
    assert rep_good.best_cl_models == ["m0"]

    # Anti-correlated: lower OL MSE -> WORSE CL error!
    cl_bad = [5.0, 4.0, 3.0, 2.0, 1.0]
    rep_bad = wt.horizon.objective_mismatch_report(
        ol_good,
        cl_bad,
        model_names=["m0", "m1", "m2", "m3", "m4"],
        n_boot=400,
        seed=0,
    )
    assert rep_bad.metrics.spearman_rho < -0.99
    assert rep_bad.anti_correlated
    assert rep_bad.has_mismatch
    assert np.isclose(rep_bad.metrics.mean_regret, 4.0)
    assert rep_bad.selected_ol_models == ["m0"]
    assert rep_bad.best_cl_models == ["m4"]

    # Multi-condition 2D evaluation.
    ol_2d = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])
    cl_2d = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [2.5, 1.0, 3.0]])
    rep_2d = wt.horizon.objective_mismatch_report(ol_2d, cl_2d, n_boot=400, seed=0)
    assert rep_2d.metrics.n_conditions == 3
    assert np.isclose(rep_2d.metrics.top1_mismatch_rate, 2.0 / 3.0)
    assert np.isclose(rep_2d.metrics.max_regret, 2.0)
