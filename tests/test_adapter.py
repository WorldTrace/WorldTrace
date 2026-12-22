"""Tests for worldtrace.adapter protocol, wrappers, windowed, callable, and rollouts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import worldtrace as wt


class StatelessThreeMethodModel:
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return obs * 2.0

    def step(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + action

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return z[..., :2]


class StatelessTwoMethodAutonomousModel:
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return obs + 1.0

    def step(self, z: torch.Tensor) -> torch.Tensor:
        return 0.9 * z


class StatefulRNNModel:
    def __init__(self, latent_dim: int = 4) -> None:
        self.latent_dim = latent_dim
        self.gru = torch.nn.GRUCell(latent_dim, latent_dim)

    def init_state(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros((batch_size, self.latent_dim), device=device)

    def encode(self, obs: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        unbatched = obs.ndim == 1
        x = obs.unsqueeze(0) if unbatched else obs
        h = torch.zeros_like(x) if state is None else (state.unsqueeze(0) if state.ndim == 1 else state)
        h_next = self.gru(x, h)
        z = 0.5 * x + 0.5 * h_next
        return (z[0], h_next[0]) if unbatched else (z, h_next)

    def step(
        self,
        z: torch.Tensor,
        action: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        unbatched = z.ndim == 1
        x = z.unsqueeze(0) if unbatched else z
        h = torch.zeros_like(x) if state is None else (state.unsqueeze(0) if state.ndim == 1 else state)
        a_term = 0.0 if action is None else (action.unsqueeze(0) if unbatched else action)
        h_next = self.gru(x + a_term, h)
        z_next = x + 0.1 * h_next
        return (z_next[0], h_next[0]) if unbatched else (z_next, h_next)

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return z[..., :2]

    def encode_state(self, s: torch.Tensor) -> torch.Tensor:
        return torch.cat([s, torch.zeros_like(s)], dim=-1)

    def plan(self, z: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor:
        return torch.zeros_like(z) if goal is None else (goal - z)


class MultimodalModel:
    def encode(self, obs: dict[str, torch.Tensor | None]) -> torch.Tensor:
        rgb = obs["rgb"]
        lidar = obs.get("lidar")
        mask = obs.get("mask")
        assert rgb is not None
        out = rgb.clone()
        if lidar is not None:
            out = out + lidar
        if mask is not None:
            out = out * mask
        return out

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        return z if action is None else z + action

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return z


def test_stateless_three_method_duck_typing_and_protocol() -> None:
    raw = StatelessThreeMethodModel()
    assert isinstance(raw, wt.WorldModelAdapter)
    wrapped = wt.wrap_adapter(raw)
    assert wrapped.has_probe
    assert wrapped.is_differentiable

    obs_seq = torch.randn(8, 4)
    actions = torch.ones(7, 4) * 0.5
    res = wrapped.rollout(obs_seq, actions)
    assert res.latents.shape == (8, 4)
    assert res.probes is not None and res.probes.shape == (8, 2)
    assert res.states is None
    assert res.encoded_mask[0] and not np.any(res.encoded_mask[1:])
    expected_final = obs_seq[0] * 2.0 + 7 * 0.5
    assert torch.allclose(res.latents[-1], expected_final, atol=1e-5)


def test_autonomous_model_without_probe_or_action() -> None:
    wrapped = wt.wrap_adapter(StatelessTwoMethodAutonomousModel())
    assert not wrapped.has_probe
    with pytest.raises(NotImplementedError):
        wrapped.probe(torch.zeros(4))

    obs_seq = torch.ones(5, 3)
    res = wrapped.rollout(obs_seq, actions=None)
    assert res.probes is None
    assert res.latents.shape == (5, 3)
    assert torch.allclose(res.latents[-1], torch.full((3,), 2.0 * (0.9 ** 4)), atol=1e-5)


def test_stateful_rnn_optional_methods_and_reset_outage() -> None:
    torch.manual_seed(0)
    raw = StatefulRNNModel(latent_dim=4)
    wrapped = wt.wrap_adapter(raw)
    assert wrapped.has_init_state
    assert wrapped.has_encode_state
    assert wrapped.has_plan

    s = torch.tensor([1.0, 2.0])
    z_from_s = wrapped.encode_state(s)
    assert z_from_s.shape == (4,)
    assert torch.allclose(wrapped.plan(z_from_s, goal=torch.ones(4)), torch.ones(4) - z_from_s)

    obs_seq = torch.randn(10, 4)
    actions = torch.randn(9, 4) * 0.1
    outage_mask = [False, False, True, True, True, False, False, False, False, False]
    res = wrapped.rollout(obs_seq, actions, outage_mask=outage_mask)
    assert res.states is not None and len(res.states) == 10
    assert res.latents.shape == (10, 4)
    assert res.probes is not None and res.probes.shape == (10, 2)
    expected_enc = np.array([not m for m in outage_mask], dtype=bool)
    assert np.array_equal(res.encoded_mask, expected_enc)

    res_periodic = wrapped.rollout(obs_seq, actions, reset_every=3)
    assert list(np.flatnonzero(res_periodic.encoded_mask)) == [0, 3, 6, 9]


def test_windowed_adapter_history_and_functional_state() -> None:
    class WindowEncoder:
        def encode(self, obs_win: torch.Tensor) -> torch.Tensor:
            # Expects (H, D) for unbatched input.
            assert obs_win.shape[0] == 3
            return obs_win.mean(dim=0)

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return z if action is None else z + 0.1 * action

    win_repeat = wt.wrap_adapter(wt.WindowedAdapter(WindowEncoder(), window_size=3, pad_mode="repeat"))
    obs_seq = torch.tensor([[1.0, 1.0], [4.0, 4.0], [7.0, 7.0], [10.0, 10.0]])
    res = win_repeat.rollout(obs_seq, actions=None, reset_every=1)
    assert torch.allclose(res.latents[0], torch.tensor([1.0, 1.0]))
    assert torch.allclose(res.latents[1], torch.tensor([2.0, 2.0]))  # mean([1, 1, 4])
    assert torch.allclose(res.latents[2], torch.tensor([4.0, 4.0]))  # mean([1, 4, 7])
    assert torch.allclose(res.latents[3], torch.tensor([7.0, 7.0]))  # mean([4, 7, 10])

    # Zero-padding mode check.
    win_zero = wt.wrap_adapter(wt.WindowedAdapter(WindowEncoder(), window_size=3, pad_mode="zero"))
    z0, st0 = win_zero.encode_with_state(torch.tensor([3.0, 6.0]))
    assert torch.allclose(z0, torch.tensor([1.0, 2.0]))
    # Functional state check: branching from st0 twice gives identical results.
    z1_a, _ = win_zero.encode_with_state(torch.tensor([6.0, 3.0]), state=st0)
    z1_b, _ = win_zero.encode_with_state(torch.tensor([6.0, 3.0]), state=st0)
    assert torch.allclose(z1_a, z1_b)


def test_multimodal_dict_obs_with_none_and_masks() -> None:
    wrapped = wt.wrap_adapter(MultimodalModel())
    seq_of_dicts = [
        {"rgb": torch.ones(3) * t, "lidar": (None if t % 2 == 0 else torch.ones(3)), "mask": torch.tensor([1.0, 0.0, 1.0])}
        for t in range(5)
    ]
    res = wrapped.rollout(seq_of_dicts, actions=None, reset_every=1)
    assert res.latents.shape == (5, 3)
    assert torch.allclose(res.latents[1], torch.tensor([2.0, 0.0, 2.0]))
    assert torch.allclose(res.latents[2], torch.tensor([2.0, 0.0, 2.0]))

    # Also test dict-of-sequences form with None modality.
    dict_of_seqs = {
        "rgb": torch.arange(15, dtype=torch.float32).reshape(5, 3),
        "lidar": None,
        "mask": torch.ones(5, 3),
    }
    res2 = wrapped.rollout(dict_of_seqs, actions=None, reset_every=1)
    assert torch.allclose(res2.latents, dict_of_seqs["rgb"])


def test_callable_adapter_and_non_differentiable_flag() -> None:
    ca = wt.CallableAdapter(
        encode_fn=lambda obs: obs * 3.0,
        step_fn=lambda z, a: z + (0.0 if a is None else a),
        probe_fn=lambda z: z[..., :1],
        encode_state_fn=lambda s: torch.cat([s, s], dim=-1),
        is_differentiable=False,
    )
    wrapped = wt.wrap_adapter(ca)
    assert not wrapped.is_differentiable
    assert wrapped.has_probe
    assert wrapped.has_encode_state
    assert not wrapped.has_plan

    obs = torch.ones(4, 2)
    res = wrapped.rollout(obs, actions=torch.ones(3, 2))
    assert res.probes is not None and res.probes.shape == (4, 1)
    assert torch.allclose(res.latents[-1], torch.full((2,), 6.0))
    assert torch.allclose(wrapped.encode_state(torch.tensor([2.0])), torch.tensor([2.0, 2.0]))

    # Non-differentiable override on a differentiable model.
    override = wt.wrap_adapter(StatelessThreeMethodModel(), is_differentiable=False)
    assert not override.is_differentiable
