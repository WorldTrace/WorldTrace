"""Tests for fp16/bf16 mixed-precision safety and optional CUDA GPU execution."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

import worldtrace as wt


class MixedPrecisionLinearModel(nn.Module):
    def __init__(self, d: int = 8, m: int = 2) -> None:
        super().__init__()
        self.enc = nn.Linear(d, d)
        self.dyn_z = nn.Linear(d, d)
        self.dyn_a = nn.Linear(m, d, bias=False)
        self.head = nn.Linear(d, 2)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.enc(obs)

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        out = 0.85 * z + 0.15 * torch.tanh(self.dyn_z(z))
        if action is not None:
            out = out + 0.25 * self.dyn_a(action)
        return out

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_precision_cpu_geom_action_horizon_probe(dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    model = MixedPrecisionLinearModel(d=8, m=2).to(dtype=dtype).eval()
    adapter = wt.wrap_adapter(model)

    obs_seq = torch.randn(20, 8, dtype=dtype)
    actions = torch.randn(19, 2, dtype=dtype)

    roll = adapter.rollout(obs_seq, actions, reset_every=None)
    assert roll.latents.dtype == dtype
    assert roll.probes is not None and roll.probes.dtype == dtype

    # Geometry casts safely to float64 CPU without overflow
    er = wt.geom.effective_rank(roll.latents)
    sr = wt.geom.sigreg_epps_pulley(roll.latents, num_slices=32, seed=0)
    tg = wt.geom.trajectory_geometry(roll.latents)
    assert np.isfinite(er.erank) and er.erank > 1.0
    assert np.isfinite(sr.ep_scaled)
    assert np.isfinite(tg.mean_curvature)

    # Action local_jacobians (both autograd and central FD under reduced precision!)
    j_auto = wt.action.local_jacobians(adapter, roll.latents[0], actions[0])
    j_fd = wt.action.local_jacobians(adapter, roll.latents[0], actions[0], force_fd=True)
    assert np.isfinite(j_auto.A).all() and np.isfinite(j_fd.A).all()
    assert j_auto.B is not None and j_fd.B is not None
    # Reduced-precision FD uses auto-scaled eps; verify agreement within coarse low-bit tolerance
    tol = 0.08 if dtype is torch.bfloat16 else 0.03
    assert np.allclose(j_auto.A, j_fd.A, atol=tol)
    assert np.allclose(j_auto.B, j_fd.B, atol=tol)

    # Horizon sweep works on fp16/bf16 latents
    rec = wt.horizon.receding_horizon_sweep(adapter, obs_seq, actions, replan_intervals=(1, 4))
    assert np.isclose(rec.mean_errors[1], 0.0, atol=1e-4)
    assert np.isfinite(rec.mean_errors[4])

    # Probe training safely upcasts fp16/bf16 tensors to float32
    y_targets = torch.randn(20, 2, dtype=dtype)
    fit = wt.probe.fit_probe(wt.probe.LinearProbe(8, 2), roll.latents, y_targets, epochs=30, seed=0)
    assert np.isfinite(fit.final_loss)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available on this host")
def test_cuda_gpu_model_and_cross_device_diagnostics() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = MixedPrecisionLinearModel(d=12, m=2).to(device=device, dtype=amp_dtype).eval()
    adapter = wt.wrap_adapter(model)

    obs_seq = torch.randn(24, 12, device=device, dtype=amp_dtype)
    actions = torch.randn(23, 2, device=device, dtype=amp_dtype)
    roll = adapter.rollout(obs_seq, actions)
    assert roll.latents.device.type == "cuda"

    # CPU diagnostics accept CUDA tensors seamlessly
    er = wt.geom.effective_rank(roll.latents)
    sr = wt.geom.sigreg_epps_pulley(roll.latents, num_slices=64, seed=0)
    jac = wt.action.local_jacobians(adapter, roll.latents[0], actions[0])
    assert np.isfinite(er.erank) and np.isfinite(sr.ep_scaled) and np.isfinite(jac.A_frob)

    # Probe training works on both CPU (from CUDA latents) and directly on CUDA
    y_cuda = torch.randn(24, 2, device=device)
    fit_cpu = wt.probe.fit_probe(wt.probe.LinearProbe(12, 2), roll.latents, y_cuda, epochs=40, device="cpu")
    fit_gpu = wt.probe.fit_probe(wt.probe.LinearProbe(12, 2), roll.latents, y_cuda, epochs=40, device="cuda")
    assert np.isfinite(fit_cpu.final_loss) and np.isfinite(fit_gpu.final_loss)
