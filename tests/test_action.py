"""Tests for worldtrace.action sensitivity, Jacobians, and subspace alignment."""

from __future__ import annotations

import numpy as np
import torch

import worldtrace as wt


class LinearWorldModel:
    def __init__(self, A: torch.Tensor, B: torch.Tensor, *, is_differentiable: bool = True) -> None:
        self.A = A
        self.B = B
        self.is_differentiable = is_differentiable

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return obs

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        z_next = z @ self.A.T
        if action is not None:
            z_next = z_next + action @ self.B.T
        return z_next


class SmoothNonlinearModel:
    def __init__(self, *, is_differentiable: bool = True) -> None:
        self.is_differentiable = is_differentiable

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return obs

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        out = torch.tanh(0.8 * z) + 0.2 * (z ** 2)
        if action is not None:
            out = out + torch.stack(
                [
                    0.5 * action[0] + 0.1 * torch.sin(action[1]),
                    -0.3 * action[1],
                    0.2 * action[0] * z[0],
                    0.0 * action[0],
                ]
            )
        return out


def test_action_rank_empirical_responsive_vs_zero_action() -> None:
    torch.manual_seed(0)
    A = torch.eye(6) * 0.9
    B_resp = torch.zeros(6, 3)
    B_resp[0, 0] = 1.0
    B_resp[1, 1] = 1.0
    B_resp[2, 2] = 1.0
    B_zero = torch.zeros(6, 3)

    m_resp = LinearWorldModel(A, B_resp, is_differentiable=False)
    m_zero = LinearWorldModel(A, B_zero, is_differentiable=False)

    z0 = torch.randn(6)
    bank = torch.randn(32, 3)

    r_resp = wt.action.action_rank_empirical(m_resp, z0, bank, horizon=2)
    r_zero = wt.action.action_rank_empirical(m_zero, z0, bank, horizon=2)

    assert r_resp.erank > 2.5
    assert r_zero.erank == 0.0


def test_counterfactual_action_margin_and_noise_sensitivity() -> None:
    A = torch.eye(4) * 0.95
    B = torch.eye(4, 2)
    model = LinearWorldModel(A, B)
    z0 = torch.ones(4) * 0.5
    a1 = torch.tensor([1.0, 0.0])
    a2 = torch.tensor([-1.0, 0.0])

    res_clean = wt.action.counterfactual_action_margin(model, z0, a1, a2, horizon=5, noise_std=0.0)
    res_noisy = wt.action.counterfactual_action_margin(model, z0, a1, a2, horizon=5, noise_std=0.4, seed=0)
    res_same = wt.action.counterfactual_action_margin(model, z0, a1, a1, horizon=5, noise_std=0.0)

    assert res_same.margin == 0.0
    assert res_clean.margin > 0.5
    assert res_noisy.intra_jitter > 0.0
    assert res_clean.margin > res_noisy.margin


def test_divergence_heatmap_shape_and_inactive_dim() -> None:
    A = torch.eye(4) * 0.95
    B = torch.tensor(
        [
            [1.0, 0.0, 0.5],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    model = LinearWorldModel(A, B)
    z0 = torch.zeros(4)
    base_actions = torch.zeros(10, 3)

    hm = wt.action.divergence_heatmap(model, z0, base_actions, delta=0.5)
    assert hm.matrix.shape == (3, 10)
    assert np.allclose(hm.matrix[1, :], 0.0)
    assert hm.matrix[0, -1] > hm.matrix[0, 0] > 0.0
    assert hm.matrix[2, 0] > 0.0

    hm_sub = wt.action.divergence_heatmap(model, z0, base_actions, horizons=[2, 5, 10])
    assert hm_sub.matrix.shape == (3, 3)
    assert hm_sub.horizons == [2, 5, 10]


def test_local_jacobians_autograd_vs_finite_difference() -> None:
    z = torch.tensor([0.3, -0.4, 0.2, 0.5], dtype=torch.float64)
    a = torch.tensor([0.6, -0.2], dtype=torch.float64)

    m_diff = SmoothNonlinearModel(is_differentiable=True)
    m_nondiff = SmoothNonlinearModel(is_differentiable=False)

    j_auto = wt.action.local_jacobians(m_diff, z, a)
    j_fd_forced = wt.action.local_jacobians(m_diff, z, a, force_fd=True, fd_eps=1e-4)
    j_fd_flag = wt.action.local_jacobians(m_nondiff, z, a, fd_eps=1e-4)

    assert j_auto.method == "autograd"
    assert j_fd_forced.method == "finite_difference"
    assert j_fd_flag.method == "finite_difference"
    assert j_auto.A.shape == (4, 4)
    assert j_auto.B is not None and j_auto.B.shape == (4, 2)
    assert np.allclose(j_auto.A, j_fd_forced.A, atol=1e-5, rtol=1e-4)
    assert np.allclose(j_auto.B, j_fd_forced.B, atol=1e-5, rtol=1e-4)
    assert np.allclose(j_auto.A, j_fd_flag.A, atol=1e-5, rtol=1e-4)

    # Also test action=None case.
    j_no_act = wt.action.local_jacobians(m_diff, z, action=None)
    assert j_no_act.B is None
    assert j_no_act.B_frob is None


def test_subspace_alignment_controllable_vs_uncontrollable() -> None:
    # Companion-like shift system: fully controllable and fully observable in H=4 steps.
    A_ctrl = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.1, -0.2, 0.3, 0.5],
        ]
    )
    B_ctrl = np.array([[0.0], [0.0], [0.0], [1.0]])
    C_obs = np.array([[1.0, 0.0, 0.0, 0.0]])
    g = np.array([1.0, 0.5, -0.3, 0.2])

    res_full = wt.action.subspace_alignment(A_ctrl, B_ctrl, C_obs, g, horizon=5)
    assert 0.0 <= res_full.rcf <= 1.0
    assert 0.0 <= res_full.ocf <= 1.0
    assert 0.0 <= res_full.rof <= 1.0
    assert np.isclose(res_full.rcf, 1.0, atol=1e-6)
    assert np.isclose(res_full.ocf, 1.0, atol=1e-6)
    assert np.isclose(res_full.rof, 1.0, atol=1e-6)
    assert res_full.ctrl_rank == 4
    assert res_full.obs_rank == 4

    # Decoupled uncontrollable system: only dim 0 is actuated, dim 2..3 carry reward & obs.
    A_dec = np.diag([0.9, 0.8, 0.9, 0.8])
    B_dec = np.array([[1.0], [0.0], [0.0], [0.0]])
    C_dec = np.array([[0.0, 0.0, 1.0, 0.0]])
    g_dec = np.array([0.0, 0.0, 1.0, 0.0])

    res_unc = wt.action.subspace_alignment(A_dec, B_dec, C_dec, g_dec, horizon=5)
    assert np.isclose(res_unc.rcf, 0.0, atol=1e-6)
    assert np.isclose(res_unc.ocf, 0.0, atol=1e-6)
    assert np.isclose(res_unc.rof, 1.0, atol=1e-6)

    # Zero B matrix -> completely uncontrollable.
    res_zero = wt.action.subspace_alignment(A_dec, np.zeros((4, 1)), C_dec, g_dec, horizon=5)
    assert res_zero.rcf == 0.0
    assert res_zero.ocf == 0.0
    assert res_zero.ctrl_rank == 0
