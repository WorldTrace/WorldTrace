# Real-Architecture Adapter Recipes

WorldTrace wraps any PyTorch world model or JEPA via `wt.wrap_adapter(model)` without changing your training code. Below are four copy-paste recipes covering the most common real-world architectures. Every recipe in this guide is exercised in CI via `tests/test_doc_recipes.py`.

See [docs/shapes.md](shapes.md) for the complete tensor axis contract.

---

## Recipe 1 — RSSM / Dreamer Stateful GRU (`(h_t, stoch_t)`)

Dreamer/RSSM world models split state into a deterministic recurrent vector `h_t` and a stochastic latent `stoch_t`, using a **posterior** (`obs_step`) when observations are available and a **prior** (`img_step`) during open-loop imagination.

```python
import torch
import worldtrace as wt

class DreamerRSSMAdapter:
    def __init__(self, rssm, reward_head, h_dim: int, stoch_dim: int) -> None:
        self.rssm = rssm.eval()
        self.reward_head = reward_head.eval()
        self.h_dim = h_dim
        self.stoch_dim = stoch_dim

    def init_state(self, batch_size: int = 1, device=None) -> tuple[torch.Tensor, torch.Tensor]:
        h0 = torch.zeros((batch_size, self.h_dim), device=device)
        s0 = torch.zeros((batch_size, self.stoch_dim), device=device)
        return (h0, s0)

    def encode(self, obs: torch.Tensor, state=None):
        """Posterior update (observation available)."""
        unbatched = obs.ndim == 1
        x = obs.unsqueeze(0) if unbatched else obs
        h, stoch = self.init_state(x.shape[0], device=x.device) if state is None else state
        h_next, stoch_next = self.rssm.obs_step(x, h, stoch)
        z = torch.cat([h_next, stoch_next], dim=-1)
        return (z[0], (h_next, stoch_next)) if unbatched else (z, (h_next, stoch_next))

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None, state=None):
        """Prior transition (open-loop imagination)."""
        unbatched = z.ndim == 1
        h, stoch = state
        a = None if action is None else (action.unsqueeze(0) if unbatched else action)
        h_next, stoch_next = self.rssm.img_step(h, stoch, a)
        z_next = torch.cat([h_next, stoch_next], dim=-1)
        return (z_next[0], (h_next, stoch_next)) if unbatched else (z_next, (h_next, stoch_next))

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.reward_head(z)

adapter = wt.wrap_adapter(DreamerRSSMAdapter(rssm, reward_head, h_dim=64, stoch_dim=32))
outage = wt.horizon.outage_recovery_sweep(adapter, obs_seq, actions, outage_lengths=(4, 16))
```

**Why this pattern works**: Flattening `[h_t, stoch_t]` into `z` lets `wt.geom` and `wt.action` operate on standard vectors while `state` preserves the structured `(h, stoch)` tuple across posterior/prior transitions.

---

## Recipe 2 — V-JEPA / Video ViT Patch-Token Pooling (`WindowedAdapter`)

Video JEPAs consume a sliding window of `H` frames and emit patch tokens `(N_patches, D)`. Wrap the encoder in `wt.WindowedAdapter` so WorldTrace manages the functional frame window in `state`, pool tokens to `(D,)` for geometry diagnostics, and carry raw patch tokens inside `state["tokens"]` for the predictor.

```python
import torch
import worldtrace as wt

class VJEPATokenCore:
    def __init__(self, encoder, predictor, readout=None) -> None:
        self.encoder = encoder.eval()
        self.predictor = predictor.eval()
        self.readout = readout.eval() if readout is not None else None

    def encode(self, obs_window: torch.Tensor, state=None):
        # obs_window has shape (H, C, img_H, img_W) when time_axis=0 for single episodes
        tokens = self.encoder(obs_window)       # -> (N_patches, D)
        z_pooled = tokens.mean(dim=-2)          # -> (D,) for wt.geom / wt.action
        return z_pooled, {"tokens": tokens}

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None, state=None):
        tokens = state["tokens"]
        next_tokens = self.predictor(tokens, action)  # -> (N_patches, D)
        return next_tokens.mean(dim=-2), {"tokens": next_tokens}

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        if self.readout is None:
            raise NotImplementedError("Attach a linear/attentive readout to probe V-JEPA.")
        return self.readout(z)

adapter = wt.wrap_adapter(
    wt.WindowedAdapter(VJEPATokenCore(encoder, predictor, readout), window_size=4, time_axis=0)
)
rollout = adapter.rollout(video_frames, actions, reset_every=1)
er = wt.geom.effective_rank(rollout.latents)
```

**Best companion diagnostics**:
- Perturb **prior frames** (`t - 2`) and call `wt.geom.context_sensitivity_ratio` to confirm temporal attention is active (`> 0`).
- Pair `wt.geom.effective_rank` with `wt.geom.sparsity_stats` if using sparse/rectified latents.

---

## Recipe 3 — Multimodal Sensor Dict with Missing Modalities & Masks

Robotics and autonomous-driving world models often pass a dictionary of heterogeneous sensors where a modality can drop out (`None`) or carry an explicit validity mask.

```python
from collections.abc import Mapping
import torch
import worldtrace as wt

class MultimodalSensorAdapter:
    def __init__(self, rgb_enc, proprio_enc, lidar_enc, fuse_mlp, dyn_mlp) -> None:
        self.rgb_enc = rgb_enc.eval()
        self.proprio_enc = proprio_enc.eval()
        self.lidar_enc = lidar_enc.eval()
        self.fuse_mlp = fuse_mlp.eval()
        self.dyn_mlp = dyn_mlp.eval()

    def encode(self, obs: Mapping[str, torch.Tensor | None]) -> torch.Tensor:
        z_rgb = self.rgb_enc(obs["rgb"])
        z_prop = self.proprio_enc(obs["proprio"])
        z_lidar = (
            torch.zeros_like(z_rgb)
            if obs.get("lidar") is None
            else self.lidar_enc(obs["lidar"])
        )
        fused = self.fuse_mlp(torch.cat([z_rgb, z_prop, z_lidar], dim=-1))
        mask = obs.get("mask")
        return fused if mask is None else fused * mask

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        if action is None:
            action = torch.zeros((*z.shape[:-1], 2), dtype=z.dtype, device=z.device)
        return z + 0.1 * self.dyn_mlp(torch.cat([z, action], dim=-1))

adapter = wt.wrap_adapter(MultimodalSensorAdapter(rgb_enc, proprio_enc, lidar_enc, fuse_mlp, dyn_mlp))
# obs_seq can be a list[dict] (per-step dropout) OR a dict of (T, ...) tensors with None keys
rollout = adapter.rollout(obs_seq, actions, reset_every=1)
drift = wt.geom.latent_drift_ood(z_all_sensors, z_lidar_dropped)
```

---

## Recipe 4 — Non-Differentiable Simulator, VQ-Token Model, or MPC Planner

When `step(z, action)` calls MuJoCo/NumPy code, discrete `argmax` codebook lookups, or an external server, PyTorch autograd cannot backprop through transitions. Mark `is_differentiable = False` so `wt.action.local_jacobians` switches to central finite differences automatically.

```python
import numpy as np
import torch
import worldtrace as wt

class NonDiffSimulatorAdapter:
    is_differentiable = False

    def __init__(self, sim_step_fn, mpc_plan_fn=None) -> None:
        self.sim_step_fn = sim_step_fn
        self.mpc_plan_fn = mpc_plan_fn

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.detach().clone()

    def encode_state(self, s: torch.Tensor) -> torch.Tensor:
        """Optional inverse grounding map from physical state to latent."""
        return s.detach().clone()

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        z_np = z.detach().cpu().numpy()
        a_np = None if action is None else action.detach().cpu().numpy()
        next_np = self.sim_step_fn(z_np, a_np)
        return torch.as_tensor(next_np, dtype=z.dtype, device=z.device)

    def plan(self, z: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor:
        if self.mpc_plan_fn is None:
            raise NotImplementedError
        return self.mpc_plan_fn(z, goal)

adapter = wt.wrap_adapter(NonDiffSimulatorAdapter(sim_step_fn, mpc_plan_fn))
print(adapter.describe())  # confirms is_differentiable=False, has_plan=True, has_encode_state=True
jac = wt.action.local_jacobians(adapter, z0, a0, fd_eps=1e-4)  # jac.method == "finite_difference"
rank = wt.action.action_rank_empirical(adapter, z0, actions_bank, horizon=5)
```

---

## Common Pitfalls Checklist
1. **Never mutate hidden state on `self` (`self.h = ...`)**: Always return `(z, new_state)` so parallel counterfactual branches (`counterfactual_action_margin`, `divergence_heatmap`) stay isolated.
2. **Always call `.eval()` before diagnostics**: Dropout or stochastic sampling adds artificial jitter to `local_jacobians` and `counterfactual_action_margin`.
3. **Time-first `obs_seq`**: Pass `(T, ...)` or `(T, B, ...)` to `adapter.rollout(...)`, and transpose batched latents to `(B, T, d)` before calling `wt.geom.trajectory_geometry`.
4. **Verify capabilities in 1 line**: Call `wt.describe_adapter(model)` to confirm WorldTrace detected `probe`, `init_state`, `state` arguments, and `is_differentiable` as intended.
