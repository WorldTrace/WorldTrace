"""Executable verification tests mirroring every real-architecture recipe in docs/adapters.md."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
import torch.nn as nn

import worldtrace as wt


def test_doc_recipe_1_dreamer_rssm_stateful_gru() -> None:
    torch.manual_seed(0)

    class MockRSSM(nn.Module):
        def __init__(self, obs_dim: int = 6, h_dim: int = 8, stoch_dim: int = 4, act_dim: int = 2) -> None:
            super().__init__()
            self.gru = nn.GRUCell(stoch_dim + act_dim, h_dim)
            self.post = nn.Linear(h_dim + obs_dim, stoch_dim)
            self.prior = nn.Linear(h_dim, stoch_dim)
            self.act_dim = act_dim

        def obs_step(self, obs: torch.Tensor, h: torch.Tensor, stoch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a0 = torch.zeros((obs.shape[0], self.act_dim), device=obs.device, dtype=obs.dtype)
            h_n = self.gru(torch.cat([stoch, a0], dim=-1), h)
            s_n = torch.tanh(self.post(torch.cat([h_n, obs], dim=-1)))
            return h_n, s_n

        def img_step(
            self, h: torch.Tensor, stoch: torch.Tensor, action: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            a = torch.zeros((h.shape[0], self.act_dim), device=h.device, dtype=h.dtype) if action is None else action
            h_n = self.gru(torch.cat([stoch, a], dim=-1), h)
            s_n = torch.tanh(self.prior(h_n))
            return h_n, s_n

    class DreamerRSSMAdapter:
        def __init__(self, rssm: MockRSSM, reward_head: nn.Module, h_dim: int, stoch_dim: int) -> None:
            self.rssm = rssm.eval()
            self.reward_head = reward_head.eval()
            self.h_dim = h_dim
            self.stoch_dim = stoch_dim

        def init_state(self, batch_size: int = 1, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.zeros((batch_size, self.h_dim), device=device),
                torch.zeros((batch_size, self.stoch_dim), device=device),
            )

        def encode(self, obs: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None = None):
            unbatched = obs.ndim == 1
            x = obs.unsqueeze(0) if unbatched else obs
            h, stoch = self.init_state(x.shape[0], device=x.device) if state is None else state
            h_n, s_n = self.rssm.obs_step(x, h, stoch)
            z = torch.cat([h_n, s_n], dim=-1)
            return (z[0], (h_n, s_n)) if unbatched else (z, (h_n, s_n))

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None, state=None):
            unbatched = z.ndim == 1
            h, stoch = state
            a = None if action is None else (action.unsqueeze(0) if unbatched else action)
            h_n, s_n = self.rssm.img_step(h, stoch, a)
            z_n = torch.cat([h_n, s_n], dim=-1)
            return (z_n[0], (h_n, s_n)) if unbatched else (z_n, (h_n, s_n))

        def probe(self, z: torch.Tensor) -> torch.Tensor:
            return self.reward_head(z)

    adapter = wt.wrap_adapter(DreamerRSSMAdapter(MockRSSM(), nn.Linear(12, 1), h_dim=8, stoch_dim=4))
    info = adapter.describe()
    assert info["has_init_state"] and info["has_probe"] and info["encode_takes_state"] and info["step_takes_state"]

    outage = wt.horizon.outage_recovery_sweep(
        adapter, torch.randn(20, 6), torch.randn(19, 2), outage_lengths=(4, 8), recovery_window=5
    )
    assert outage.peak_outage_errors[4] >= 0.0 and outage.recovery_curves[8].size == 5


def test_doc_recipe_2_vjepa_token_pooling_windowed() -> None:
    torch.manual_seed(1)

    class MockViTEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 16, kernel_size=4, stride=4)

        def forward(self, clip: torch.Tensor) -> torch.Tensor:
            frame = clip.mean(dim=0, keepdim=True)  # (1, C, H, W)
            return self.conv(frame).flatten(2).transpose(1, 2)[0]  # (N_patches, D)

    class MockTokenPred(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16)

        def forward(self, tokens: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return 0.9 * tokens + 0.1 * torch.tanh(self.lin(tokens))

    class VJEPATokenCore:
        def __init__(self, enc: nn.Module, pred: nn.Module, readout: nn.Module) -> None:
            self.enc = enc.eval()
            self.pred = pred.eval()
            self.readout = readout.eval()

        def encode(self, obs_window: torch.Tensor, state=None):
            tokens = self.enc(obs_window)
            return tokens.mean(dim=-2), {"tokens": tokens}

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None, state=None):
            next_tokens = self.pred(state["tokens"], action)
            return next_tokens.mean(dim=-2), {"tokens": next_tokens}

        def probe(self, z: torch.Tensor) -> torch.Tensor:
            return self.readout(z)

    adapter = wt.wrap_adapter(
        wt.WindowedAdapter(VJEPATokenCore(MockViTEnc(), MockTokenPred(), nn.Linear(16, 2)), window_size=4, time_axis=0)
    )
    frames = torch.randn(10, 3, 16, 16)
    roll = adapter.rollout(frames, actions=None, reset_every=1)
    assert roll.latents.shape == (10, 16)
    assert roll.probes is not None and roll.probes.shape == (10, 2)
    assert np.isfinite(wt.geom.effective_rank(roll.latents).erank)


def test_doc_recipe_3_multimodal_sensor_dict_dropout() -> None:
    torch.manual_seed(2)

    class MultimodalSensorAdapter:
        def __init__(self) -> None:
            self.rgb = nn.Linear(6, 4).eval()
            self.prop = nn.Linear(3, 4).eval()
            self.lidar = nn.Linear(5, 4).eval()
            self.fuse = nn.Linear(12, 8).eval()
            self.dyn = nn.Linear(10, 8).eval()

        def encode(self, obs: Mapping[str, torch.Tensor | None]) -> torch.Tensor:
            assert obs["rgb"] is not None and obs["proprio"] is not None
            zr = self.rgb(obs["rgb"])
            zp = self.prop(obs["proprio"])
            zl = torch.zeros_like(zr) if obs.get("lidar") is None else self.lidar(obs["lidar"])  # type: ignore[arg-type]
            fused = self.fuse(torch.cat([zr, zp, zl], dim=-1))
            mask = obs.get("mask")
            return fused if mask is None else fused * mask

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            if action is None:
                action = torch.zeros((*z.shape[:-1], 2), dtype=z.dtype, device=z.device)
            return z + 0.1 * torch.tanh(self.dyn(torch.cat([z, action], dim=-1)))

    adapter = wt.wrap_adapter(MultimodalSensorAdapter())
    full_obs = [
        {"rgb": torch.randn(6), "proprio": torch.randn(3), "lidar": torch.randn(5), "mask": torch.ones(8)}
        for _ in range(12)
    ]
    dropped_obs = [
        {"rgb": o["rgb"], "proprio": o["proprio"], "lidar": None, "mask": torch.ones(8)}
        for o in full_obs
    ]
    z_full = adapter.rollout(full_obs, reset_every=1).latents
    z_drop = adapter.rollout(dropped_obs, reset_every=1).latents
    drift = wt.geom.latent_drift_ood(z_full, z_drop, num_slices=32, seed=0)
    assert drift.sliced_quantile_dist > 0.0


def test_doc_recipe_4_nondiff_simulator_and_planner() -> None:
    def sim_step_fn(z_np: np.ndarray, a_np: np.ndarray | None) -> np.ndarray:
        return 0.9 * z_np + (0.0 if a_np is None else 0.5 * a_np)

    class NonDiffSimulatorAdapter:
        is_differentiable = False

        def encode(self, obs: torch.Tensor) -> torch.Tensor:
            return obs.detach().clone()

        def encode_state(self, s: torch.Tensor) -> torch.Tensor:
            return s.detach().clone()

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            z_np = z.detach().cpu().numpy()
            a_np = None if action is None else action.detach().cpu().numpy()
            return torch.as_tensor(sim_step_fn(z_np, a_np), dtype=z.dtype, device=z.device)

        def plan(self, z: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor:
            return torch.zeros_like(z) if goal is None else (goal - z)

    adapter = wt.wrap_adapter(NonDiffSimulatorAdapter())
    info = adapter.describe()
    assert not info["is_differentiable"] and info["has_plan"] and info["has_encode_state"]

    jac = wt.action.local_jacobians(adapter, torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
    assert jac.method == "finite_difference"
    assert np.allclose(jac.A, np.eye(3) * 0.9, atol=1e-5)
    assert jac.B is not None and np.allclose(jac.B, np.eye(3) * 0.5, atol=1e-5)
