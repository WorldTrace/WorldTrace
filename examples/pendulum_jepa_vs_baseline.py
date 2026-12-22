"""Self-contained CPU demo: JEPA-regularized vs. non-JEPA pendulum world models.

Runs all four WorldTrace diagnostic modules (`geom`, `action`, `horizon`, `probe`),
hierarchical bootstrap statistics (`stats`), local SQLite WAL run logging (`store`),
AgentTrace-style root-cause attribution (`trace`), and publication plotting (`plot`).
"""

from __future__ import annotations

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import worldtrace as wt

# ---------------------------------------------------------------------------
# 1. Damped Driven Pendulum Simulator (RK4, sinusoidal + random-kick torques)
# ---------------------------------------------------------------------------
G_OVER_L = 9.81
DAMPING = 0.25
DT = 0.05


def _pendulum_rhs(theta: np.ndarray, omega: np.ndarray, torque: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dtheta = omega
    domega = -G_OVER_L * np.sin(theta) - DAMPING * omega + torque
    return dtheta, domega


def rk4_step(theta: np.ndarray, omega: np.ndarray, torque: np.ndarray, dt: float = DT) -> tuple[np.ndarray, np.ndarray]:
    k1_t, k1_w = _pendulum_rhs(theta, omega, torque)
    k2_t, k2_w = _pendulum_rhs(theta + 0.5 * dt * k1_t, omega + 0.5 * dt * k1_w, torque)
    k3_t, k3_w = _pendulum_rhs(theta + 0.5 * dt * k2_t, omega + 0.5 * dt * k2_w, torque)
    k4_t, k4_w = _pendulum_rhs(theta + dt * k3_t, omega + dt * k3_w, torque)
    next_t = theta + (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
    next_w = omega + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    return next_t, next_w


def simulate_pendulum_dataset(
    n_episodes: int,
    horizon: int,
    *,
    seed: int,
    kick_amp: float = 3.5,
    obs_noise: float = 0.08,
    distractor_scale: float = 0.45,
) -> dict[str, np.ndarray]:
    """Generate episodes of noisy partial pendulum observations and true states."""
    rng = np.random.default_rng(seed)
    states = np.zeros((n_episodes, horizon, 2), dtype=np.float32)  # [theta, omega]
    targets = np.zeros((n_episodes, horizon, 3), dtype=np.float32)  # [sin(theta), cos(theta), omega]
    actions = np.zeros((n_episodes, horizon - 1, 1), dtype=np.float32)
    obs = np.zeros((n_episodes, horizon, 6), dtype=np.float32)
    kick_steps = rng.integers(low=max(4, horizon // 5), high=max(6, (3 * horizon) // 4), size=n_episodes)

    t_axis = np.arange(horizon - 1, dtype=np.float64) * DT
    for ep in range(n_episodes):
        theta = float(rng.uniform(-1.6, 1.6))
        omega = float(rng.uniform(-1.2, 1.2))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        freq = float(rng.uniform(0.8, 1.8))
        sin_u = 1.1 * np.sin(freq * t_axis + phase)
        kick_sign = float(rng.choice([-1.0, 1.0]))

        for t in range(horizon):
            states[ep, t, 0] = theta
            states[ep, t, 1] = omega
            s_th, c_th = np.sin(theta), np.cos(theta)
            targets[ep, t] = [s_th, c_th, omega]
            obs[ep, t] = [
                s_th + rng.normal(0.0, obs_noise),
                c_th + rng.normal(0.0, obs_noise),
                0.75 * omega + rng.normal(0.0, obs_noise * 2.5),
                0.35 * np.sin(2.0 * theta) + rng.normal(0.0, obs_noise * 1.5),
                rng.normal(0.0, distractor_scale),
                rng.normal(0.0, distractor_scale),
            ]
            if t < horizon - 1:
                u = float(sin_u[t] + rng.normal(0.0, 0.15))
                if t == int(kick_steps[ep]):
                    u += kick_sign * kick_amp
                actions[ep, t, 0] = u
                theta_n, omega_n = rk4_step(np.array(theta), np.array(omega), np.array(u))
                theta, omega = float(theta_n), float(omega_n)

    return {
        "states": states,
        "targets": targets,
        "actions": actions,
        "obs": obs,
        "kick_steps": kick_steps.astype(np.int64),
    }


def gt_pendulum_rollout(init_target: torch.Tensor, rem_actions: torch.Tensor) -> torch.Tensor:
    """Ground-truth RK4 rollout in target space `[sin(theta), cos(theta), omega]`."""
    init_np = init_target.detach().cpu().numpy().astype(np.float64)
    act_np = rem_actions.detach().cpu().numpy().astype(np.float64)
    theta = float(np.arctan2(init_np[0], init_np[1]))
    omega = float(init_np[2])
    n_steps = act_np.shape[0]
    out = np.zeros((n_steps + 1, 3), dtype=np.float32)
    out[0] = [np.sin(theta), np.cos(theta), omega]
    for i in range(n_steps):
        t_n, w_n = rk4_step(np.array(theta), np.array(omega), np.array(act_np[i, 0]))
        theta, omega = float(t_n), float(w_n)
        out[i + 1] = [np.sin(theta), np.cos(theta), omega]
    return torch.from_numpy(out)


# ---------------------------------------------------------------------------
# 2. Capacity-Matched PyTorch World Models (JEPA vs. Non-JEPA Baseline + GRU)
# ---------------------------------------------------------------------------
class JEPAWorldModel(nn.Module):
    """JEPA-regularized latent world model (multi-step latent pred + SIGReg + straightening)."""

    def __init__(self, obs_dim: int = 6, latent_dim: int = 12, action_dim: int = 1, hidden_dim: int = 48) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.readout = nn.Linear(latent_dim, 3)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        if action is None:
            action = torch.zeros((*z.shape[:-1], 1), dtype=z.dtype, device=z.device)
        return z + 0.25 * self.predictor(torch.cat([z, action], dim=-1))

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z)


class BaselineWorldModel(nn.Module):
    """Capacity-matched non-JEPA baseline (unregularized 1-step obs reconstruction + MSE)."""

    def __init__(self, obs_dim: int = 6, latent_dim: int = 12, action_dim: int = 1, hidden_dim: int = 48) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        self.readout = nn.Linear(latent_dim, 3)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        if action is None:
            action = torch.zeros((*z.shape[:-1], 1), dtype=z.dtype, device=z.device)
        return self.predictor(torch.cat([z, action], dim=-1))

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z)


class StatefulGRUWorldModel(nn.Module):
    """Compact stateful GRUCell adapter demonstrating recurrent outage recovery."""

    def __init__(self, base_model: JEPAWorldModel, hidden_dim: int = 12) -> None:
        super().__init__()
        self.base = base_model
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.blend = 0.45

    def init_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros((batch_size, 12), device=device)

    def encode(self, obs: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        z_obs = self.base.encode(obs)
        unbatched = z_obs.ndim == 1
        z_in = z_obs.unsqueeze(0) if unbatched else z_obs
        h_prev = torch.zeros_like(z_in) if state is None else (state.unsqueeze(0) if state.ndim == 1 else state)
        h_new = self.gru(z_in, h_prev)
        z_fused = (1.0 - self.blend) * z_in + self.blend * h_new
        if unbatched:
            return z_fused[0], h_new[0]
        return z_fused, h_new

    def step(
        self,
        z: torch.Tensor,
        action: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_next = self.base.step(z, action)
        unbatched = z_next.ndim == 1
        z_in = z_next.unsqueeze(0) if unbatched else z_next
        h_prev = torch.zeros_like(z_in) if state is None else (state.unsqueeze(0) if state.ndim == 1 else state)
        h_new = self.gru(z_in, h_prev)
        if unbatched:
            return z_next, h_new[0]
        return z_next, h_new

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.base.probe(z)


def _differentiable_sigreg_loss(z: torch.Tensor, *, n_slices: int = 32, t_max: float = 3.0) -> torch.Tensor:
    """Lightweight differentiable Epps-Pulley SIGReg penalty for JEPA training."""
    b, d = z.shape
    dirs = torch.randn((d, n_slices), device=z.device, dtype=z.dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
    proj = z @ dirs  # (B, M)
    t = torch.linspace(0.0, t_max, 9, device=z.device, dtype=z.dtype)
    phi0 = torch.exp(-0.5 * t * t)
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
    cos_m = torch.cos(angles).mean(dim=0)
    sin_m = torch.sin(angles).mean(dim=0)
    err2 = (cos_m - phi0.unsqueeze(0)) ** 2 + sin_m ** 2
    return (err2 * phi0.unsqueeze(0)).mean()


def train_models(
    train_data: dict[str, np.ndarray],
    *,
    seed: int = 42,
    steps: int = 240,
) -> tuple[JEPAWorldModel, BaselineWorldModel, list[tuple[str, nn.Module]]]:
    """Train capacity-matched JEPA and Baseline world models deterministically on CPU."""
    torch.manual_seed(seed)
    obs_t = torch.from_numpy(train_data["obs"])  # (E, T, 6)
    act_t = torch.from_numpy(train_data["actions"])  # (E, T-1, 1)
    tgt_t = torch.from_numpy(train_data["targets"])  # (E, T, 3)

    jepa = JEPAWorldModel()
    baseline = BaselineWorldModel()
    opt_jepa = torch.optim.AdamW(jepa.parameters(), lr=4e-3, weight_decay=1e-4)
    opt_base = torch.optim.AdamW(baseline.parameters(), lr=4e-3, weight_decay=1e-4)

    E, T, _ = obs_t.shape
    roll_h = 4
    checkpoints: list[tuple[str, nn.Module]] = []

    for step in range(1, steps + 1):
        # Sample random mini-batch of episode windows deterministically.
        ep_idx = torch.randint(0, E, (32,))
        t0 = torch.randint(0, T - roll_h - 1, (32,))

        # --- JEPA update: multi-step latent prediction + SIGReg + straightening ---
        opt_jepa.zero_grad()
        z_seq_enc = torch.stack([jepa.encode(obs_t[ep_idx, t0 + k]) for k in range(roll_h + 1)], dim=1)
        z_pred = z_seq_enc[:, 0]
        pred_loss = torch.tensor(0.0)
        z_preds = [z_pred]
        for k in range(roll_h):
            z_pred = jepa.step(z_pred, act_t[ep_idx, t0 + k])
            z_preds.append(z_pred)
            pred_loss = pred_loss + ((z_pred - z_seq_enc[:, k + 1].detach()) ** 2).mean()
        pred_loss = pred_loss / roll_h

        z_flat = z_seq_enc.reshape(-1, z_seq_enc.shape[-1])
        sigreg_pen = _differentiable_sigreg_loss(z_flat)
        z_stack = torch.stack(z_preds, dim=1)
        accel = z_stack[:, 2:] - 2.0 * z_stack[:, 1:-1] + z_stack[:, :-2]
        straight_pen = (accel ** 2).mean()
        probe_loss = ((jepa.probe(z_seq_enc[:, 0]) - tgt_t[ep_idx, t0]) ** 2).mean()

        loss_jepa = pred_loss + 2.5 * sigreg_pen + 0.25 * straight_pen + 0.5 * probe_loss
        loss_jepa.backward()
        opt_jepa.step()

        # --- Baseline update: unregularized 1-step reconstruction + 1-step latent MSE ---
        opt_base.zero_grad()
        z0_b = baseline.encode(obs_t[ep_idx, t0])
        z1_b_enc = baseline.encode(obs_t[ep_idx, t0 + 1])
        z1_b_pred = baseline.step(z0_b, act_t[ep_idx, t0])
        recon_loss = ((baseline.decoder(z0_b) - obs_t[ep_idx, t0]) ** 2).mean()
        step1_loss = ((z1_b_pred - z1_b_enc) ** 2).mean()
        probe_b_loss = ((baseline.probe(z0_b) - tgt_t[ep_idx, t0]) ** 2).mean()
        # Mildly overfit 1-step obs reconstruction without multi-step or SIGReg regularization.
        loss_base = 2.0 * recon_loss + 0.5 * step1_loss + 0.5 * probe_b_loss
        loss_base.backward()
        opt_base.step()

        if step in (60, 140, steps):
            j_copy = JEPAWorldModel()
            j_copy.load_state_dict(jepa.state_dict())
            j_copy.eval()
            checkpoints.append((f"JEPA@{step}", j_copy))

            b_copy = BaselineWorldModel()
            b_copy.load_state_dict(baseline.state_dict())
            b_copy.eval()
            checkpoints.append((f"Base@{step}", b_copy))

    jepa.eval()
    baseline.eval()
    return jepa, baseline, checkpoints


# ---------------------------------------------------------------------------
# 3. Full WorldTrace Diagnostic Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    torch.manual_seed(0)
    np.random.seed(0)

    out_dir = Path(__file__).resolve().parent / "outputs"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "worldtrace_demo.db"
    if db_path.exists():
        db_path.unlink()

    train_data = simulate_pendulum_dataset(n_episodes=48, horizon=60, seed=10)
    eval_id = simulate_pendulum_dataset(n_episodes=16, horizon=60, seed=20)
    eval_ood = simulate_pendulum_dataset(n_episodes=16, horizon=60, seed=30, kick_amp=7.5, obs_noise=0.22)

    jepa_model, base_model, checkpoints = train_models(train_data, seed=42, steps=240)
    jepa_adapter = wt.wrap_adapter(jepa_model)
    base_adapter = wt.wrap_adapter(base_model)

    # Compact stateful GRU adapter and WindowedAdapter demonstrations.
    torch.manual_seed(7)
    gru_model = StatefulGRUWorldModel(jepa_model).eval()
    gru_adapter = wt.wrap_adapter(gru_model)

    class _WindowMeanEncoder:
        def __init__(self, inner: JEPAWorldModel) -> None:
            self.inner = inner

        def encode(self, obs_window: torch.Tensor) -> torch.Tensor:
            # Pool last H observations into a single observation estimate.
            return self.inner.encode(obs_window.mean(dim=0))

        def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            return self.inner.step(z, action)

        def probe(self, z: torch.Tensor) -> torch.Tensor:
            return self.inner.probe(z)

    windowed_adapter = wt.wrap_adapter(wt.WindowedAdapter(_WindowMeanEncoder(jepa_model), window_size=3))

    obs_id_t = torch.from_numpy(eval_id["obs"])  # (16, 60, 6)
    act_id_t = torch.from_numpy(eval_id["actions"])  # (16, 59, 1)
    tgt_id_t = torch.from_numpy(eval_id["targets"])  # (16, 60, 3)
    obs_ood_t = torch.from_numpy(eval_ood["obs"])

    results_by_model: dict[str, dict[str, object]] = {}
    with torch.no_grad():
        for name, adapter in (("JEPA", jepa_adapter), ("Baseline", base_adapter)):
            z_id_ep = torch.stack([adapter.rollout(obs_id_t[i], act_id_t[i], reset_every=1).latents for i in range(obs_id_t.shape[0])], dim=0)
            z_ood_ep = torch.stack([adapter.rollout(obs_ood_t[i], reset_every=1).latents for i in range(obs_ood_t.shape[0])], dim=0)
            open_rollouts = [adapter.rollout(obs_id_t[i], act_id_t[i], reset_every=None) for i in range(obs_id_t.shape[0])]
            z_open_ep = torch.stack([r.latents for r in open_rollouts], dim=0)
            y_open_ep = torch.stack([r.probes for r in open_rollouts], dim=0)

            z_id_flat = z_id_ep.reshape(-1, z_id_ep.shape[-1])
            z_ood_flat = z_ood_ep.reshape(-1, z_ood_ep.shape[-1])

            # --- Module 1: Representation Geometry (geom) ---
            er = wt.geom.effective_rank(z_id_flat)
            ch = wt.geom.channel_informativeness(z_id_flat, top_k=6)
            ar = wt.geom.alpha_req(z_id_flat)
            sp = wt.geom.sparsity_stats(z_id_flat)
            sr = wt.geom.sigreg_epps_pulley(z_id_flat, num_slices=128, seed=0)
            tg = wt.geom.trajectory_geometry(z_open_ep)
            ood = wt.geom.latent_drift_ood(z_id_flat, z_ood_flat, num_slices=128, seed=0)

            # Context sensitivity: perturb distractor channels vs adjacent step variation.
            obs_pert = obs_id_t.clone()
            obs_pert[..., 4:] = obs_pert[..., 4:] + 0.5
            z_pert = adapter.encode(obs_pert.reshape(-1, 6)).reshape_as(z_id_ep)
            ctx_sens = wt.geom.context_sensitivity_ratio(z_pert[:, :-1], z_id_ep[:, :-1], z_id_ep[:, 1:])

            # Loop closure drift on approximately revisited states in episode 0.
            st0 = eval_id["states"][0]
            revisit_pairs: list[tuple[int, int]] = []
            for i in range(5, 30):
                dists = np.linalg.norm(st0[i + 10 :] - st0[i], axis=-1)
                j = int(np.argmin(dists)) + i + 10
                revisit_pairs.append((i, j))
            lc = wt.geom.loop_closure_drift(z_open_ep[0], revisit_pairs)

            # --- Module 2: Action Sensitivity & Subspace Alignment (action) ---
            z0 = z_id_ep[0, 0]
            actions_bank = torch.linspace(-3.0, 3.0, 24).unsqueeze(-1)
            act_rank = wt.action.action_rank_empirical(adapter, z0, actions_bank, horizon=5)
            cf_margin = wt.action.counterfactual_action_margin(
                adapter,
                z0,
                torch.tensor([2.5]),
                torch.tensor([-2.5]),
                horizon=10,
                noise_std=0.1,
                seed=0,
            )
            div_hm = wt.action.divergence_heatmap(adapter, z0, act_id_t[0, :20], delta=1.0)
            jac = wt.action.local_jacobians(adapter, z0, act_id_t[0, 0])

            # Probe Jacobian C = dy/dz and reward gradient (penalizing angular velocity energy).
            C = adapter.model.readout.weight.detach()
            reward_grad = C[2]  # gradient w.r.t. omega readout
            sub_align = wt.action.subspace_alignment(jac.A, jac.B, C, reward_grad, horizon=5, rank_k=4)

            # --- Module 3: Horizon, Hybrid Handoff, Outage, Receding Horizon ---
            handoff = wt.horizon.hybrid_handoff_sweep(
                adapter,
                obs_id_t[0],
                act_id_t[0],
                gt_pendulum_rollout,
                handoff_steps=(6, 18, 36, 48),
                gt_traj=tgt_id_t[0],
            )
            outage = wt.horizon.outage_recovery_sweep(
                adapter,
                obs_id_t[0],
                act_id_t[0],
                outage_lengths=(4, 8, 16),
                recovery_window=8,
            )
            receding = wt.horizon.receding_horizon_sweep(
                adapter,
                obs_id_t[0],
                act_id_t[0],
                replan_intervals=(1, 4, 8, 16),
                gt_traj=tgt_id_t[0],
            )
            ep_step_errs = torch.linalg.vector_norm(y_open_ep - tgt_id_t, dim=-1).numpy()  # (16, 60)
            mean_step_errs = ep_step_errs.mean(axis=0)
            comp = wt.horizon.compounding_error_ratio(mean_step_errs[1:])

            # --- Module 4: Probes, PhysicsResidualProbe & Event Timing ---
            # Approximate linearized undamped pendulum next-step target prior from current target.
            def approx_physics_fn(y_curr: torch.Tensor) -> torch.Tensor:
                s_t, c_t, w_t = y_curr[..., 0], y_curr[..., 1], y_curr[..., 2]
                theta_approx = torch.atan2(s_t, c_t)
                w_next = w_t - DT * G_OVER_L * theta_approx  # ignores sin nonlinearity, damping, & torque
                t_next = theta_approx + DT * w_t
                return torch.stack([torch.sin(t_next), torch.cos(t_next), w_next], dim=-1)

            z_tr = z_id_ep[:10, :-1].reshape(-1, 12)
            y_curr_tr = tgt_id_t[:10, :-1].reshape(-1, 3)
            y_next_tr = tgt_id_t[:10, 1:].reshape(-1, 3)

            z_te = z_id_ep[10:, :-1]
            y_curr_te = tgt_id_t[10:, :-1]
            y_next_te = tgt_id_t[10:, 1:]

            # Train probes outside torch.no_grad().
            with torch.enable_grad():
                lin_fit = wt.probe.fit_probe(wt.probe.LinearProbe(12, 3), z_tr, y_next_tr, epochs=120, lr=2e-2, seed=0)
                phys_probe = wt.probe.PhysicsResidualProbe(approx_physics_fn, latent_dim=12, out_dim=3, hidden_dim=32)
                phys_fit = wt.probe.fit_probe(
                    phys_probe,
                    z_tr,
                    y_next_tr,
                    epochs=120,
                    lr=1e-2,
                    seed=0,
                    physics_inputs=y_curr_tr,
                )

            y_phys_te = approx_physics_fn(y_curr_te)
            y_pred_te = phys_fit.probe(z_te, y_curr_te)
            res_decomp = wt.probe.residual_decomposition(y_next_te, y_phys_te, y_pred_te, n_bins=5)

            # Event timing alignment: align latent velocity norm peaks with torque kick timesteps.
            lat_vel_norm = torch.linalg.vector_norm(z_id_ep[:, 1:] - z_id_ep[:, :-1], dim=-1).numpy()
            event_align = wt.probe.event_timing_alignment(lat_vel_norm, eval_id["kick_steps"], mode="peak")

            # Per-episode open-loop rollout error for hierarchical bootstrap CIs.
            ep_mean_err = ep_step_errs.mean(axis=1)
            ep_ids = np.arange(ep_mean_err.size)
            err_ci = wt.stats.hierarchical_bootstrap_ci(ep_mean_err, clusters=ep_ids, n_boot=1000, seed=0)

            results_by_model[name] = {
                "er": er,
                "ch": ch,
                "ar": ar,
                "sp": sp,
                "sr": sr,
                "tg": tg,
                "ood": ood,
                "ctx_sens": ctx_sens,
                "lc": lc,
                "act_rank": act_rank,
                "cf_margin": cf_margin,
                "div_hm": div_hm,
                "jac": jac,
                "sub_align": sub_align,
                "handoff": handoff,
                "outage": outage,
                "receding": receding,
                "comp": comp,
                "lin_fit": lin_fit,
                "res_decomp": res_decomp,
                "event_align": event_align,
                "ep_mean_err": ep_mean_err,
                "ep_step_errs": ep_step_errs,
                "err_ci": err_ci,
                "z_open_ep": z_open_ep,
                "z_id_ep": z_id_ep,
                "y_open_ep": y_open_ep,
            }

        # Stateful GRU and Windowed outage recovery sweeps.
        gru_outage = wt.horizon.outage_recovery_sweep(
            gru_adapter, obs_id_t[0], act_id_t[0], outage_lengths=(4, 8, 16), recovery_window=8
        )
        win_outage = wt.horizon.outage_recovery_sweep(
            windowed_adapter, obs_id_t[0], act_id_t[0], outage_lengths=(4, 8, 16), recovery_window=8
        )

        # Open-loop 1-step obs/probe error vs. long-horizon (24-step) error across checkpoints.
        ol_scores: list[float] = []
        cl_scores: list[float] = []
        ckpt_names: list[str] = []
        for cname, cmodel in checkpoints:
            cadapt = wt.wrap_adapter(cmodel)
            ol_errs: list[float] = []
            cl_errs: list[float] = []
            for ep in range(8):
                r_ol = cadapt.rollout(obs_id_t[ep, :25], act_id_t[ep, :24], reset_every=2)
                r_cl = cadapt.rollout(obs_id_t[ep, :25], act_id_t[ep, :24], reset_every=None)
                ol_errs.append(float(((r_ol.probes - tgt_id_t[ep, :25]) ** 2).mean().item()))
                cl_errs.append(float(((r_cl.probes - tgt_id_t[ep, :25]) ** 2).mean().item()))
            ckpt_names.append(cname)
            ol_scores.append(float(np.mean(ol_errs)))
            cl_scores.append(float(np.mean(cl_errs)))

        mismatch_report = wt.horizon.objective_mismatch_report(
            ol_scores,
            cl_scores,
            model_names=ckpt_names,
            higher_is_better_ol=False,
            higher_is_better_cl=False,
            n_boot=1000,
            seed=0,
        )

    # Paired cluster-bootstrap comparison (JEPA vs. Baseline rollout error).
    paired_diff = wt.stats.paired_bootstrap_diff(
        results_by_model["JEPA"]["ep_mean_err"],
        results_by_model["Baseline"]["ep_mean_err"],
        clusters=np.arange(16),
        n_boot=1000,
        alpha=0.10,
        equiv_margin=0.05,
        seed=0,
    )

    # --- AgentTrace-style failure attribution for the higher-error rollout ---
    worst_model = (
        "Baseline"
        if results_by_model["Baseline"]["err_ci"].estimate >= results_by_model["JEPA"]["err_ci"].estimate
        else "JEPA"
    )
    w_res = results_by_model[worst_model]
    worst_ep = int(np.argmax(w_res["ep_mean_err"]))
    z_open_w = w_res["z_open_ep"][worst_ep]
    z_ref_w = w_res["z_id_ep"][worst_ep]
    y_open_w = w_res["y_open_ep"][worst_ep]
    y_true_w = tgt_id_t[worst_ep]

    lat_anom = torch.linalg.vector_norm(z_open_w - z_ref_w, dim=-1).numpy()
    prb_anom = torch.linalg.vector_norm(y_open_w - y_true_w, dim=-1).numpy()
    act_anom = np.abs(eval_id["actions"][worst_ep, :, 0])
    obs_anom = np.linalg.norm(eval_id["obs"][worst_ep, :, 4:], axis=-1)

    trace_res = wt.trace.build_rollout_trace(
        latent_anomalies=lat_anom,
        action_anomalies=act_anom,
        obs_anomalies=obs_anom,
        probe_anomalies=prb_anom,
        max_depth=25,
        run_id=f"{worst_model.lower()}_ep{worst_ep}",
        summary_metrics={
            "model": worst_model,
            "episode": worst_ep,
            "kick_step": int(eval_id["kick_steps"][worst_ep]),
            "mean_probe_error": float(np.mean(prb_anom)),
        },
    )
    trace_path = wt.trace.export_trace_json(trace_res, out_dir / "failure_trace.json")

    # --- Publication Figures ---
    saved_figs: dict[str, list[Path]] = {}

    fig, _ = wt.plot.eigen_spectrum(
        {"JEPA": results_by_model["JEPA"]["ar"], "Baseline": results_by_model["Baseline"]["ar"]}
    )
    saved_figs["eigenspectrum"] = wt.plot.save_fig(fig, fig_dir / "eigenspectrum", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.sigreg_comparison(
        {"JEPA": results_by_model["JEPA"]["sr"], "Baseline": results_by_model["Baseline"]["sr"]}
    )
    saved_figs["sigreg_comparison"] = wt.plot.save_fig(fig, fig_dir / "sigreg_comparison", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.trajectory_geometry(
        {"JEPA": results_by_model["JEPA"]["tg"], "Baseline": results_by_model["Baseline"]["tg"]},
        field="curvature",
        title="Open-Loop Latent Curvature",
    )
    saved_figs["trajectory_curvature"] = wt.plot.save_fig(fig, fig_dir / "trajectory_curvature", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.action_divergence_heatmap(
        results_by_model["JEPA"]["div_hm"],
        action_labels=["torque"],
        title="JEPA Action Divergence Heatmap",
    )
    saved_figs["action_divergence"] = wt.plot.save_fig(fig, fig_dir / "action_divergence", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.subspace_alignment_bars(
        {"JEPA": results_by_model["JEPA"]["sub_align"], "Baseline": results_by_model["Baseline"]["sub_align"]}
    )
    saved_figs["subspace_alignment"] = wt.plot.save_fig(fig, fig_dir / "subspace_alignment", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.hybrid_handoff_curve(
        {"JEPA": results_by_model["JEPA"]["handoff"], "Baseline": results_by_model["Baseline"]["handoff"]}
    )
    saved_figs["hybrid_handoff"] = wt.plot.save_fig(fig, fig_dir / "hybrid_handoff", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.outage_recovery_curve(
        {"Stateful GRU": gru_outage, "Windowed (H=3)": win_outage}
    )
    saved_figs["outage_recovery"] = wt.plot.save_fig(fig, fig_dir / "outage_recovery", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.ol_vs_cl_scatter(
        ol_scores,
        cl_scores,
        model_names=ckpt_names,
        report=mismatch_report,
        xlabel="Short-Horizon OL MSE",
        ylabel="24-Step Rollout MSE",
    )
    saved_figs["ol_vs_cl_mismatch"] = wt.plot.save_fig(fig, fig_dir / "ol_vs_cl_mismatch", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.residual_saturation(
        {"JEPA": results_by_model["JEPA"]["res_decomp"], "Baseline": results_by_model["Baseline"]["res_decomp"]}
    )
    saved_figs["residual_saturation"] = wt.plot.save_fig(fig, fig_dir / "residual_saturation", formats=("pdf", "svg", "png"))
    plt.close(fig)

    fig, _ = wt.plot.metric_bars(
        ["JEPA", "Baseline"],
        [results_by_model["JEPA"]["err_ci"], results_by_model["Baseline"]["err_ci"]],
        ylabel="Mean Open-Loop L2 Error",
        title="Rollout Error (95% Cluster Bootstrap CI)",
    )
    saved_figs["summary_metric_bars"] = wt.plot.save_fig(fig, fig_dir / "summary_metric_bars", formats=("pdf", "svg", "png"))
    plt.close(fig)

    # --- Persist to Local SQLite WAL RunStore ---
    with wt.store.RunStore(db_path) as store:
        run_ids: dict[str, str] = {}
        for name in ("JEPA", "Baseline"):
            r = results_by_model[name]
            rid = store.start_run(
                name=f"pendulum_{name.lower()}",
                model_name=name,
                config={"latent_dim": 12, "hidden_dim": 48, "train_steps": 240, "dt": DT},
                tags=["pendulum", "demo", name.lower()],
            )
            run_ids[name] = rid
            store.log_metrics_dict(rid, "geom", r["er"].to_dict())
            store.log_metrics_dict(rid, "geom", r["ar"].to_dict())
            store.log_metrics_dict(rid, "geom", r["sr"].to_dict())
            store.log_metrics_dict(rid, "geom", r["tg"].to_dict())
            store.log_metrics_dict(rid, "geom", r["ood"].to_dict())
            store.log_metrics_dict(rid, "geom", r["ctx_sens"].to_dict())
            store.log_metrics_dict(rid, "geom", r["lc"].to_dict())
            store.log_metrics_dict(rid, "action", r["act_rank"].to_dict())
            store.log_metrics_dict(rid, "action", r["cf_margin"].to_dict())
            store.log_metrics_dict(rid, "action", r["sub_align"].to_dict())
            store.log_metrics_dict(rid, "horizon", r["comp"].to_dict())
            store.log_metrics_dict(rid, "horizon", {"rollout_l2_error": r["err_ci"]})
            store.log_metrics_dict(rid, "probe", r["res_decomp"].to_dict())
            store.log_metrics_dict(rid, "probe", r["event_align"].to_dict())
            store.log_metric(rid, "probe", "linear_probe_r2", r["lin_fit"].r2_score)

        store.save_trace(run_ids[worst_model], trace_res)
        store.register_artifact(run_ids[worst_model], "failure_trace", trace_path, kind="trace_json")
        for fig_name, paths in saved_figs.items():
            for p in paths:
                store.register_artifact(run_ids["JEPA"], f"{fig_name}_{p.suffix.lstrip('.')}", p, kind="figure")

        comp_table = store.compare_runs(run_ids["JEPA"], run_ids["Baseline"])

    elapsed = time.perf_counter() - t_start
    print(f"WorldTrace Pendulum Demo completed in {elapsed:.2f}s (CPU)")
    print("-" * 100)
    print(
        f"{'Model':8s} | {'ERank (norm)':>12s} | {'SIGReg':>8s} | {'Curv':>7s} | "
        f"{'CtxSens':>7s} | {'RolloutErr [95% CI]':>24s} | {'ProbeR2':>7s} | "
        f"{'EvtRho (|rho|)':>14s} | {'RCF/OCF':>9s}"
    )
    print("-" * 100)
    for name in ("JEPA", "Baseline"):
        r = results_by_model[name]
        err_str = f"{r['err_ci'].estimate:.4f} [{r['err_ci'].ci_low:.3f}, {r['err_ci'].ci_high:.3f}]"
        evt_str = f"{r['event_align'].rho:+.3f} ({r['event_align'].abs_rho:.3f})"
        sub_str = f"{r['sub_align'].rcf:.2f}/{r['sub_align'].ocf:.2f}"
        print(
            f"{name:8s} | {r['er'].erank:5.2f} ({r['er'].erank_norm:.2f}) | "
            f"{r['sr'].ep_scaled:8.4f} | {r['tg'].mean_curvature:7.4f} | "
            f"{r['ctx_sens'].ratio:7.4f} | {err_str:>24s} | "
            f"{r['lin_fit'].r2_score:7.3f} | {evt_str:>14s} | {sub_str:>9s}"
        )
    print("-" * 100)
    print(
        f"Paired diff (JEPA - Baseline): {paired_diff.diff:+.4f} "
        f"(90% CI [{paired_diff.ci_low:+.4f}, {paired_diff.ci_high:+.4f}], "
        f"equivalent@0.05={paired_diff.equivalent})"
    )
    print(f"Objective mismatch: {mismatch_report.summary}")
    print(
        f"Stateful GRU outage snap-back (L=16): peak={gru_outage.peak_outage_errors[16]:.4f}, "
        f"ratio={gru_outage.snap_back_ratios[16]:.3f}"
    )
    print(
        f"Failure attribution ({worst_model}, ep {worst_ep}): trigger={trace_res.trigger['node_id']}, "
        f"top_root_cause={trace_res.summary_metrics['top_root_cause']}"
    )
    print(f"SQLite store: {db_path} ({len(comp_table)} compared metrics)")
    print(f"Trace JSON:   {trace_path}")
    print(f"Figures:      {fig_dir} ({sum(len(v) for v in saved_figs.values())} files)")


if __name__ == "__main__":
    main()
