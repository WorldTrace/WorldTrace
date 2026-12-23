"""Live Captum attribution tests (runs when `worldtrace[captum]` is installed)."""

from __future__ import annotations

import pytest
import torch

import worldtrace as wt

pytest.importorskip("captum")


@pytest.mark.parametrize("method", ["integrated_gradients", "saliency", "input_x_gradient"])
def test_captum_live_linear_probe_identifies_dominant_latent_dim(method: str) -> None:
    torch.manual_seed(0)
    probe = wt.probe.LinearProbe(6, 2)
    with torch.no_grad():
        probe.linear.weight.zero_()
        probe.linear.bias.zero_()
        # Output 0 depends strongly on latent dim 3 and weakly on dim 1.
        probe.linear.weight[0, 3] = 5.0
        probe.linear.weight[0, 1] = 0.4
        probe.linear.weight[1, 0] = -3.0

    z = torch.ones(4, 6) * 2.0
    attr = wt.probe.attribute_with_captum(probe, z, target=0, method=method)
    assert attr.shape == z.shape
    assert torch.isfinite(attr).all()
    mean_abs = attr.abs().mean(dim=0)
    assert int(torch.argmax(mean_abs).item()) == 3
    assert float(mean_abs[3]) > float(mean_abs[1]) * 5.0


def test_captum_live_mlp_and_physics_residual_probe() -> None:
    torch.manual_seed(1)
    z = torch.randn(8, 4)
    y = torch.stack([3.0 * z[:, 2], -2.0 * z[:, 0]], dim=-1)

    mlp_fit = wt.probe.fit_probe(wt.probe.MLPProbe(4, 2, hidden_dim=16), z, y, epochs=120, lr=2e-2, seed=0)
    attr_mlp = wt.probe.attribute_with_captum(mlp_fit.probe, z, target=0, method="integrated_gradients")
    assert attr_mlp.shape == z.shape
    assert int(torch.argmax(attr_mlp.abs().mean(dim=0)).item()) == 2

    phys_probe = wt.probe.PhysicsResidualProbe(lambda z_in: z_in[:, :2], latent_dim=4, out_dim=2, hidden_dim=16)
    phys_fit = wt.probe.fit_probe(phys_probe, z, y, epochs=120, lr=2e-2, seed=0)
    attr_phys = wt.probe.attribute_with_captum(phys_fit.probe, z, target=0, method="saliency")
    assert attr_phys.shape == z.shape
    assert torch.isfinite(attr_phys).all()
