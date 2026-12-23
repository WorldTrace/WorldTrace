"""Tests for high-dimensional vision/ViT-token world models and batched (T, B, d) sweeps."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

import worldtrace as wt


class TinyVisionWorldModel(nn.Module):
    """ConvNet encoder taking (C, H, W) or (B, C, H, W) images into d=64 latents."""

    def __init__(self, latent_dim: int = 64, action_dim: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, latent_dim),
        )
        self.pred = nn.Linear(latent_dim + action_dim, latent_dim)
        self.readout = nn.Linear(latent_dim, 3)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        unbatched = obs.ndim == 3
        x = obs.unsqueeze(0) if unbatched else obs
        z = self.conv(x)
        return z[0] if unbatched else z

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        if action is None:
            action = torch.zeros((*z.shape[:-1], 4), dtype=z.dtype, device=z.device)
        return 0.9 * z + 0.1 * torch.tanh(self.pred(torch.cat([z, action], dim=-1)))

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z)


class TinyViTTokenAdapter:
    """V-JEPA / DiT style patch-token encoder carrying raw tokens in `state` and pooling `z`."""

    def __init__(self, n_patches: int = 16, embed_dim: int = 48, action_dim: int = 2) -> None:
        torch.manual_seed(7)
        self.n_patches = n_patches
        self.embed_dim = embed_dim
        self.patch_proj = nn.Conv2d(3, embed_dim, kernel_size=4, stride=4)  # 16x16 -> 4x4 = 16 patches
        self.token_mix = nn.Linear(embed_dim + action_dim, embed_dim)
        self.head = nn.Linear(embed_dim, 2)

    def encode(
        self,
        obs_window: torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # WindowedAdapter stacks (H, C, H_img, W_img) for unbatched or (B, H, C, H_img, W_img) for batched.
        if obs_window.ndim == 4:
            # Mean over clip frames -> (1, C, H_img, W_img)
            frame = obs_window.mean(dim=0, keepdim=True)
            tokens = self.patch_proj(frame).flatten(2).transpose(1, 2)[0]  # (N_patches, D)
            z = tokens.mean(dim=0)  # (D,)
        else:
            # (B, H, C, H_img, W_img)
            frame = obs_window.mean(dim=1)
            tokens = self.patch_proj(frame).flatten(2).transpose(1, 2)  # (B, N_patches, D)
            z = tokens.mean(dim=1)  # (B, D)
        return z, {"tokens": tokens}

    def step(
        self,
        z: torch.Tensor,
        action: torch.Tensor | None = None,
        state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        assert state is not None and "tokens" in state
        tokens = state["tokens"]
        if action is None:
            a_exp = torch.zeros((*tokens.shape[:-1], 2), dtype=tokens.dtype, device=tokens.device)
        else:
            a_exp = action.unsqueeze(-2).expand(*tokens.shape[:-1], action.shape[-1])
        next_tokens = 0.85 * tokens + 0.15 * torch.tanh(self.token_mix(torch.cat([tokens, a_exp], dim=-1)))
        next_z = next_tokens.mean(dim=-2)
        return next_z, {"tokens": next_tokens}

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)


def test_vision_image_sequences_single_and_batched() -> None:
    torch.manual_seed(0)
    model = TinyVisionWorldModel(latent_dim=64, action_dim=4).eval()
    adapter = wt.wrap_adapter(model)

    # Single-episode image sequence (T, C, H, W)
    obs_single = torch.randn(14, 3, 16, 16)
    act_single = torch.randn(13, 4)
    r1 = adapter.rollout(obs_single, act_single, reset_every=None)
    assert r1.latents.shape == (14, 64)
    assert r1.probes is not None and r1.probes.shape == (14, 3)

    # Batched video sequence (T, B, C, H, W)
    obs_batch = torch.randn(12, 5, 3, 16, 16)
    act_batch = torch.randn(11, 5, 4)
    rb = adapter.rollout(obs_batch, act_batch, reset_every=4)
    assert rb.latents.shape == (12, 5, 64)
    assert rb.probes is not None and rb.probes.shape == (12, 5, 3)

    # Geometry works cleanly on high-dim d=64 batched latents
    er = wt.geom.effective_rank(rb.latents)
    assert er.dim == 64
    assert er.n_samples == 60
    assert er.small_sample_warning  # 60 < 640
    tg = wt.geom.trajectory_geometry(rb.latents.transpose(0, 1))  # (B, T, d)
    assert tg.curvature.shape == (5, 10)
    assert np.isfinite(tg.mean_curvature)


def test_vit_patch_token_adapter_windowed_and_4d_token_guidance() -> None:
    torch.manual_seed(1)
    raw = TinyViTTokenAdapter(n_patches=16, embed_dim=48, action_dim=2)
    win = wt.wrap_adapter(wt.WindowedAdapter(raw, window_size=3, time_axis=0))

    # Single-episode video frames (T, C, H, W)
    frames = torch.randn(10, 3, 16, 16)
    actions = torch.randn(9, 2)
    res = win.rollout(frames, actions, outage_mask=[False, False, True, True, True, False, False, False, False, False])
    assert res.latents.shape == (10, 48)
    assert res.probes is not None and res.probes.shape == (10, 2)

    # Raw 4D token tensor (B, T, N_patches, D) works in effective_rank / sigreg,
    # while trajectory_geometry gives an actionable error advising token pooling.
    tokens_4d = torch.randn(3, 8, 16, 48)
    er_tok = wt.geom.effective_rank(tokens_4d)
    assert er_tok.n_samples == 3 * 8 * 16 and er_tok.dim == 48
    sr_tok = wt.geom.sigreg_epps_pulley(tokens_4d, num_slices=32, seed=0)
    assert np.isfinite(sr_tok.ep_scaled)

    with pytest.raises(ValueError, match="pool tokens first"):
        wt.geom.trajectory_geometry(tokens_4d)


def test_batched_action_and_horizon_sweeps_including_b_equals_horizon() -> None:
    torch.manual_seed(2)
    B, T, d, m = 4, 20, 8, 3
    A = torch.eye(d) * 0.94
    B_mat = torch.zeros(d, m)
    B_mat[0, 0] = 0.6
    B_mat[1, 1] = 0.6
    B_mat[2, 2] = 0.6

    model = wt.CallableAdapter(
        encode_fn=lambda obs: obs,
        step_fn=lambda z, a: z @ A.T + (0.0 if a is None else a @ B_mat.T) + 0.03,
        probe_fn=lambda z: z,
    )

    actions = torch.randn(T - 1, B, m) * 0.2

    def gt_rollout(init_s: torch.Tensor, rem_a: torch.Tensor) -> torch.Tensor:
        cur = init_s
        out = [cur]
        for t in range(rem_a.shape[0]):
            cur = cur @ A.T + rem_a[t] @ B_mat.T
            out.append(cur)
        return torch.stack(out, dim=0)

    obs_seq = gt_rollout(torch.randn(B, d), actions)

    # Batched horizon sweeps
    ho = wt.horizon.hybrid_handoff_sweep(model, obs_seq, actions, gt_rollout, handoff_steps=(2, 6, 12))
    assert ho.mean_errors[2] < ho.mean_errors[6] < ho.mean_errors[12]

    out_rec = wt.horizon.outage_recovery_sweep(model, obs_seq, actions, outage_lengths=(3, 6), recovery_window=4)
    assert out_rec.peak_outage_errors[6] > out_rec.peak_outage_errors[3] > 0.0

    rec_h = wt.horizon.receding_horizon_sweep(model, obs_seq, actions, replan_intervals=(1, 4, 8))
    assert np.isclose(rec_h.mean_errors[1], 0.0, atol=1e-6)
    assert rec_h.mean_errors[4] < rec_h.mean_errors[8]

    # Batched action diagnostics with B == horizon (4 == 4) to guard constant-action vs sequence slicing
    z0_b = torch.randn(B, d)
    act_a = torch.ones(B, m)
    act_b = -torch.ones(B, m)
    cm = wt.action.counterfactual_action_margin(model, z0_b, act_a, act_b, horizon=B, noise_std=0.05)
    assert cm.margin > 0.2

    hm = wt.action.divergence_heatmap(model, z0_b, torch.zeros(6, B, m), delta=0.5)
    assert hm.matrix.shape == (m, 6)
    assert np.all(hm.matrix > 0.0)

    jacs = wt.action.batch_local_jacobians(model, z0_b, torch.zeros(B, m))
    assert len(jacs) == B
    assert all(np.allclose(j.A, A.numpy(), atol=1e-5) for j in jacs)
