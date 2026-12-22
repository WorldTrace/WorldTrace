"""Tests for worldtrace.geom representation geometry and collapse diagnostics."""

from __future__ import annotations

import numpy as np
import torch

import worldtrace as wt


def test_effective_rank_collapsed_vs_isotropic_and_sample_warning() -> None:
    rng = np.random.default_rng(0)
    d = 16
    z_iso = rng.standard_normal((500, d))
    res_iso = wt.geom.effective_rank(z_iso)
    assert not res_iso.small_sample_warning
    assert res_iso.warning_message is None
    assert res_iso.erank > 0.85 * d
    assert 0.85 < res_iso.erank_norm <= 1.0

    # Rank-1 collapsed latents.
    base = rng.standard_normal((500, 1))
    vec = rng.standard_normal((1, d))
    z_rank1 = base @ vec
    res_rank1 = wt.geom.effective_rank(z_rank1)
    assert res_rank1.erank < 1.05
    assert res_rank1.erank < res_iso.erank

    # Constant completely collapsed latents.
    z_const = np.ones((500, d)) * 3.14
    res_const = wt.geom.effective_rank(z_const, center=True)
    assert res_const.erank == 0.0

    # Small sample warning when N < 10 * d.
    z_small = rng.standard_normal((40, d))
    res_small = wt.geom.effective_rank(z_small)
    assert res_small.small_sample_warning
    assert res_small.warning_message is not None


def test_channel_informativeness_detects_dead_channels() -> None:
    rng = np.random.default_rng(1)
    z = rng.standard_normal((300, 8))
    z[:, 2] = 0.0
    z[:, 7] = 5.0  # constant channel -> zero after centering
    res = wt.geom.channel_informativeness(z, top_k=6, center=True)
    assert 2 in res.dead_channels
    assert 7 in res.dead_channels
    assert 2 in res.low_info_channels
    assert 7 in res.low_info_channels
    assert np.isclose(res.normalized_scores.sum(), 1.0, atol=1e-6)


def test_alpha_req_slope_ordering() -> None:
    rng = np.random.default_rng(2)
    n, d = 600, 16
    u, _ = np.linalg.qr(rng.standard_normal((n, d)))
    v, _ = np.linalg.qr(rng.standard_normal((d, d)))
    ranks = np.arange(1, d + 1, dtype=np.float64)

    # Construct covariance eigenvalues ~ j^{-alpha} -> singular values ~ j^{-alpha/2}.
    z_flat = (u * (ranks ** (-0.25))) @ v.T
    z_steep = (u * (ranks ** (-1.5))) @ v.T

    ar_flat = wt.geom.alpha_req(z_flat, center=False)
    ar_steep = wt.geom.alpha_req(z_steep, center=False)
    assert ar_flat.r_squared > 0.99
    assert ar_steep.r_squared > 0.99
    assert np.isclose(ar_flat.alpha, 0.5, atol=0.05)
    assert np.isclose(ar_steep.alpha, 3.0, atol=0.05)
    assert ar_steep.alpha > ar_flat.alpha


def test_sparsity_stats_nonneg_sparse_vs_dense() -> None:
    rng = np.random.default_rng(3)
    z_dense = rng.standard_normal((200, 16))
    z_relu = np.maximum(0.0, z_dense)

    sp_dense = wt.geom.sparsity_stats(z_dense)
    sp_relu = wt.geom.sparsity_stats(z_relu)
    assert sp_dense.l0_zero_fraction == 0.0
    assert not sp_dense.is_sparse_nonneg
    assert 0.4 < sp_relu.l0_zero_fraction < 0.6
    assert sp_relu.nonneg_fraction == 1.0
    assert sp_relu.is_sparse_nonneg
    assert sp_relu.l2_mean > 0.0


def test_sigreg_epps_pulley_gaussian_vs_shifted_and_collapsed() -> None:
    rng = np.random.default_rng(4)
    z_gauss = rng.standard_normal((800, 12))
    z_shifted = z_gauss + 2.0
    z_collapsed = rng.standard_normal((800, 12)) * 0.05

    sr_g = wt.geom.sigreg_epps_pulley(z_gauss, num_slices=128, seed=7)
    sr_g_repeat = wt.geom.sigreg_epps_pulley(z_gauss, num_slices=128, seed=7)
    sr_s = wt.geom.sigreg_epps_pulley(z_shifted, num_slices=128, seed=7)
    sr_c = wt.geom.sigreg_epps_pulley(z_collapsed, num_slices=128, seed=7)

    assert sr_g.ep == sr_g_repeat.ep
    assert np.isclose(sr_g.ep_scaled, sr_g.ep / 800.0)
    assert sr_g.ep_scaled < sr_s.ep_scaled
    assert sr_g.ep_scaled < sr_c.ep_scaled


def test_sliced_quantile_distance_and_latent_drift_ood() -> None:
    rng = np.random.default_rng(5)
    z_id = rng.standard_normal((400, 8))
    z_id2 = rng.standard_normal((350, 8))  # unequal size check
    z_ood = rng.standard_normal((350, 8)) * 1.8 + 1.5

    d_same = wt.geom.sliced_quantile_distance(z_id, z_id, num_slices=64, seed=0)
    d_near = wt.geom.sliced_quantile_distance(z_id, z_id2, num_slices=64, seed=0)
    d_far = wt.geom.sliced_quantile_distance(z_id, z_ood, num_slices=64, seed=0)

    assert d_same.distance == 0.0
    assert d_far.distance > d_near.distance * 5.0

    drift = wt.geom.latent_drift_ood(z_id, z_ood, num_slices=64, seed=0)
    assert drift.norm_ratio > 1.5
    assert drift.centroid_shift > 3.0
    assert drift.sigreg_delta > 0.0
    assert drift.sliced_quantile_dist == d_far.distance


def test_trajectory_geometry_straight_line_vs_circle_curvature() -> None:
    # Accelerating straight line in 5D -> zero curvature, straightness == 1.
    t = np.linspace(0.0, 2.0, 50)
    direction = np.array([1.0, -2.0, 0.5, 0.0, 3.0])
    z_line = (t ** 2)[:, None] * direction[None, :]
    g_line = wt.geom.trajectory_geometry(z_line)
    assert np.isclose(g_line.straightness, 1.0, atol=1e-6)
    assert np.isclose(g_line.cosine_smoothness, 1.0, atol=1e-6)
    assert np.isclose(g_line.mean_turning_angle, 0.0, atol=1e-6)
    assert np.isclose(g_line.mean_curvature, 0.0, atol=1e-6)

    # Circle of radius R=2.5 embedded in 4D -> curvature ≈ 1/R = 0.4, speed-invariant!
    R = 2.5
    angles_slow = np.linspace(0.0, np.pi, 200)
    angles_fast = np.linspace(0.0, np.pi, 100)
    z_circle_slow = np.stack([R * np.cos(angles_slow), R * np.sin(angles_slow), np.zeros_like(angles_slow), np.ones_like(angles_slow)], axis=-1)
    z_circle_fast = np.stack([R * np.cos(angles_fast), R * np.sin(angles_fast), np.zeros_like(angles_fast), np.ones_like(angles_fast)], axis=-1)

    g_slow = wt.geom.trajectory_geometry(z_circle_slow)
    g_fast = wt.geom.trajectory_geometry(z_circle_fast)
    assert np.isclose(g_slow.mean_curvature, 1.0 / R, rtol=1e-2)
    assert np.isclose(g_fast.mean_curvature, 1.0 / R, rtol=1e-2)
    assert g_slow.straightness < 0.7


def test_context_sensitivity_ratio_and_loop_closure_drift() -> None:
    z_ref = torch.arange(20, dtype=torch.float64).reshape(10, 2)
    z_adj = z_ref[1:]
    z_ctx = z_ref[:-1] + 1.0
    csr = wt.geom.context_sensitivity_ratio(z_ctx, z_ref[:-1], z_adj)
    # Each step shifts both dims by 2.0 (L1=4.0), ctx shifts both dims by 1.0 (L1=2.0) -> ratio = 0.5.
    assert np.isclose(csr.d_ctx, 2.0, atol=1e-6)
    assert np.isclose(csr.d_adj, 4.0, atol=1e-6)
    assert np.isclose(csr.ratio, 0.5, atol=1e-6)

    # Periodic trajectory with revisit pairs (0, 10), (1, 11), (2, 12).
    t = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
    cycle = np.stack([np.cos(t), np.sin(t)], axis=-1)
    z_periodic = np.concatenate([cycle, cycle], axis=0)
    lc_zero = wt.geom.loop_closure_drift(z_periodic, [(0, 10), (1, 11), (2, 12)])
    assert np.isclose(lc_zero.mean_drift, 0.0, atol=1e-8)

    drift_ramp = np.linspace(0.0, 1.0, 20)[:, None]
    lc_drift = wt.geom.loop_closure_drift(z_periodic + drift_ramp, [(0, 10), (1, 11), (2, 12)])
    assert lc_drift.mean_drift > 0.5
    assert lc_drift.max_drift >= lc_drift.p95_drift >= lc_drift.mean_drift
