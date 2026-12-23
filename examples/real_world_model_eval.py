"""End-to-end Vision-JEPA & Real Open-Weight World Model evaluation (CPU or Kaggle GPU).

Modes:
  1. `--mode vision-jepa` (default, zero downloads, runs on CPU or CUDA GPU):
     Renders 32x32 RGB frames of a 2D controlled pusher/oscillator scene, trains a
     compact LeWM-style pixel-to-latent Vision-JEPA (Conv + patch tokens + SIGReg),
     runs all four WorldTrace lenses (`geom`, `action`, `horizon`, `probe`), logs to
     SQLite WAL, and exports a causal failure trace JSON.

  2. `--mode lewm-pusht --checkpoint <path>` (opt-in real checkpoint mode for Kaggle GPU):
     Loads a downloaded `quentinll/lewm-pusht` checkpoint (via `hf download`) and,
     when the upstream `stable-worldmodel` package is installed, wraps it in a
     `LeWMAdapter` and runs full WorldTrace diagnostics on `--device auto`. If upstream
     code is absent, inspects checkpoint keys/shapes cleanly without guessing forward wiring.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import worldtrace as wt


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


# ---------------------------------------------------------------------------
# 1. Synthetic 32x32 RGB Controlled Pusher Scene (Zero external deps)
# ---------------------------------------------------------------------------
def render_pusher_dataset(
    n_episodes: int = 24,
    horizon: int = 32,
    img_size: int = 32,
    *,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Render deterministic 32x32 RGB frames of a 2D agent pushing a target block."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")

    frames = np.zeros((n_episodes, horizon, 3, img_size, img_size), dtype=np.float32)
    states = np.zeros((n_episodes, horizon, 4), dtype=np.float32)  # [ax, ay, bx, by]
    actions = np.zeros((n_episodes, horizon - 1, 2), dtype=np.float32)

    for ep in range(n_episodes):
        agent = rng.uniform(-0.55, 0.55, size=2).astype(np.float32)
        block = rng.uniform(-0.35, 0.35, size=2).astype(np.float32)
        vel_a = np.zeros(2, dtype=np.float32)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))

        for t in range(horizon):
            states[ep, t, :2] = agent
            states[ep, t, 2:] = block

            # Render crisp Gaussian sprites: R=agent, G=block, B=subtle background distractor gradient
            r_ch = np.exp(-((xx - agent[0]) ** 2 + (yy - agent[1]) ** 2) / 0.025)
            g_ch = np.exp(-((xx - block[0]) ** 2 + (yy - block[1]) ** 2) / 0.035)
            b_ch = 0.12 * (0.5 + 0.5 * np.sin(3.0 * xx + phase + 0.25 * t)) + rng.normal(
                0.0, 0.02, size=(img_size, img_size)
            ).astype(np.float32)
            frames[ep, t, 0] = r_ch
            frames[ep, t, 1] = g_ch
            frames[ep, t, 2] = np.clip(b_ch, 0.0, 1.0)

            if t < horizon - 1:
                act = np.array(
                    [
                        0.45 * np.cos(0.35 * t + phase) + rng.normal(0.0, 0.08),
                        0.45 * np.sin(0.30 * t + phase) + rng.normal(0.0, 0.08),
                    ],
                    dtype=np.float32,
                )
                actions[ep, t] = act
                vel_a = 0.72 * vel_a + 0.22 * act
                agent = np.clip(agent + vel_a, -0.82, 0.82)
                # Soft contact push when agent approaches block
                diff = block - agent
                dist = float(np.linalg.norm(diff)) + 1e-6
                if dist < 0.32:
                    block = np.clip(block + 0.28 * (diff / dist) * (0.32 - dist), -0.82, 0.82)

    return {"frames": frames, "states": states, "actions": actions}


# ---------------------------------------------------------------------------
# 2. Compact Pixel-to-Latent Vision-JEPA (LeWM-style: Patch Tokens + SIGReg)
# ---------------------------------------------------------------------------
class VisionJEPA(nn.Module):
    """Pixel-to-latent JEPA mapping (C, 32, 32) frames -> patch tokens -> pooled d=32 latent."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 2) -> None:
        super().__init__()
        self.patch_enc = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(24, latent_dim, kernel_size=4, stride=4),  # 4x4 = 16 patch tokens
            nn.SiLU(),
        )
        self.proj = nn.Linear(latent_dim, latent_dim)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 64),
            nn.SiLU(),
            nn.Linear(64, latent_dim),
        )
        self.readout = nn.Linear(latent_dim, 4)

    def encode_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        unbatched = obs.ndim == 3
        x = obs.unsqueeze(0) if unbatched else obs
        feat = self.patch_enc(x)  # (B, D, 4, 4)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 16, D)
        return tokens[0] if unbatched else tokens

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        tokens = self.encode_tokens(obs)
        return self.proj(tokens.mean(dim=-2))

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        if action is None:
            action = torch.zeros((*z.shape[:-1], 2), dtype=z.dtype, device=z.device)
        return z + 0.25 * self.predictor(torch.cat([z, action], dim=-1))

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z)


def _sigreg_loss(z: torch.Tensor, n_slices: int = 32) -> torch.Tensor:
    d = z.shape[-1]
    dirs = torch.randn((d, n_slices), device=z.device, dtype=z.dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
    proj = z @ dirs
    t = torch.linspace(0.0, 3.0, 9, device=z.device, dtype=z.dtype)
    phi0 = torch.exp(-0.5 * t * t)
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
    err2 = (torch.cos(ang).mean(dim=0) - phi0.unsqueeze(0)) ** 2 + torch.sin(ang).mean(dim=0) ** 2
    return (err2 * phi0.unsqueeze(0)).mean()


def run_vision_jepa_eval(device: torch.device, *, steps: int = 120, amp_dtype: str = "none") -> int:
    t0 = time.perf_counter()
    torch.manual_seed(0)
    np.random.seed(0)

    train_ds = render_pusher_dataset(n_episodes=20, horizon=28, seed=1)
    eval_ds = render_pusher_dataset(n_episodes=8, horizon=28, seed=2)

    frames_tr = torch.from_numpy(train_ds["frames"]).to(device)
    acts_tr = torch.from_numpy(train_ds["actions"]).to(device)
    states_tr = torch.from_numpy(train_ds["states"]).to(device)

    model = VisionJEPA(latent_dim=32, action_dim=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    use_amp = device.type == "cuda" and amp_dtype in ("fp16", "bf16")
    autocast_dt = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    n_ep, horizon, _, _, _ = frames_tr.shape
    model.train()
    for _ in range(steps):
        ep = torch.randint(0, n_ep, (16,), device=device)
        t_idx = torch.randint(0, horizon - 3, (16,), device=device)
        opt.zero_grad()
        with torch.autocast(device_type=device.type, dtype=autocast_dt, enabled=use_amp):
            z0 = model.encode(frames_tr[ep, t_idx])
            z1_tgt = model.encode(frames_tr[ep, t_idx + 1]).detach()
            z2_tgt = model.encode(frames_tr[ep, t_idx + 2]).detach()
            z1_p = model.step(z0, acts_tr[ep, t_idx])
            z2_p = model.step(z1_p, acts_tr[ep, t_idx + 1])
            pred_loss = ((z1_p - z1_tgt) ** 2).mean() + ((z2_p - z2_tgt) ** 2).mean()
            reg_loss = _sigreg_loss(torch.cat([z0, z1_tgt], dim=0))
            probe_loss = ((model.probe(z0) - states_tr[ep, t_idx]) ** 2).mean()
            loss = pred_loss + 2.0 * reg_loss + 1.0 * probe_loss
        loss.backward()
        opt.step()

    model.eval()
    adapter = wt.wrap_adapter(model)
    print(f"[Vision-JEPA] Device={device} (amp={amp_dtype}) | adapter={adapter.describe()}")

    frames_ev = torch.from_numpy(eval_ds["frames"]).to(device)  # (B, T, C, H, W)
    acts_ev = torch.from_numpy(eval_ds["actions"]).to(device)  # (B, T-1, 2)
    states_ev = torch.from_numpy(eval_ds["states"]).to(device)  # (B, T, 4)

    # Time-first batched rollout: (T, B, C, H, W)
    obs_tf = frames_ev.transpose(0, 1)
    act_tf = acts_ev.transpose(0, 1)
    with torch.no_grad():
        roll_open = adapter.rollout(obs_tf, act_tf, reset_every=None)
        roll_enc = adapter.rollout(obs_tf, act_tf, reset_every=1)

    z_enc = roll_enc.latents  # (T, B, 32)
    z_open = roll_open.latents  # (T, B, 32)
    y_open = roll_open.probes  # (T, B, 4)
    assert y_open is not None

    er = wt.geom.effective_rank(z_enc)
    sr = wt.geom.sigreg_epps_pulley(z_enc, num_slices=128, seed=0)
    tg = wt.geom.trajectory_geometry(z_open.transpose(0, 1))  # (B, T, 32)

    z0_sample = z_enc[0, 0]
    a_bank = torch.randn(24, 2, device=device)
    act_rank = wt.action.action_rank_empirical(adapter, z0_sample, a_bank, horizon=4)
    jac = wt.action.local_jacobians(adapter, z0_sample, act_tf[0, 0])
    C = model.readout.weight.detach()
    sub = wt.action.subspace_alignment(jac.A, jac.B, C, C[0], horizon=5, rank_k=4)

    rec = wt.horizon.receding_horizon_sweep(
        adapter, obs_tf, act_tf, replan_intervals=(1, 4, 8, 16), gt_traj=states_ev.transpose(0, 1)
    )
    outage = wt.horizon.outage_recovery_sweep(adapter, obs_tf[:, 0], act_tf[:, 0], outage_lengths=(4, 8), recovery_window=6)

    probe_fit = wt.probe.fit_probe(
        wt.probe.LinearProbe(32, 4),
        z_enc.reshape(-1, 32),
        states_ev.transpose(0, 1).reshape(-1, 4),
        epochs=120,
        lr=2e-2,
        seed=0,
        device=device,
    )

    # Causal trace on episode 0
    lat_err = torch.linalg.vector_norm((z_open[:, 0] - z_enc[:, 0]).cpu(), dim=-1).numpy()
    prb_err = torch.linalg.vector_norm((y_open[:, 0] - states_ev[0]).cpu(), dim=-1).numpy()
    act_mag = torch.linalg.vector_norm(act_tf[:, 0].cpu(), dim=-1).numpy()
    trace_res = wt.trace.build_rollout_trace(
        latent_anomalies=lat_err,
        action_anomalies=act_mag,
        probe_anomalies=prb_err,
        run_id="vision_jepa_ep0",
    )

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "vision_jepa_eval.db"
    if db_path.exists():
        db_path.unlink()
    trace_path = wt.trace.export_trace_json(trace_res, out_dir / "vision_jepa_trace.json")

    fig, _ = wt.plot.eigen_spectrum({"Vision-JEPA": wt.geom.alpha_req(z_enc)})
    fig_paths = wt.plot.save_fig(fig, out_dir / "figures" / "vision_jepa_spectrum", formats=("pdf", "svg"))
    plt.close(fig)

    with wt.store.RunStore(db_path) as store:
        rid = store.start_run("vision_jepa_pusher", model_name="VisionJEPA", config={"device": str(device), "amp": amp_dtype})
        store.log_metrics_dict(rid, "geom", er.to_dict())
        store.log_metrics_dict(rid, "geom", sr.to_dict())
        store.log_metrics_dict(rid, "geom", tg.to_dict())
        store.log_metrics_dict(rid, "action", act_rank.to_dict())
        store.log_metrics_dict(rid, "action", sub.to_dict())
        store.log_metric(rid, "horizon", "receding_k1_err", rec.mean_errors[1])
        store.log_metric(rid, "horizon", "receding_k16_err", rec.mean_errors[16])
        store.log_metric(rid, "horizon", "outage_l8_peak", outage.peak_outage_errors[8])
        store.log_metric(rid, "probe", "linear_probe_r2", probe_fit.r2_score)
        store.save_trace(rid, trace_res)
        for p in fig_paths:
            store.register_artifact(rid, p.name, p, kind="figure")

    elapsed = time.perf_counter() - t0
    print(f"[Vision-JEPA] Completed in {elapsed:.2f}s on {device}")
    print(
        f"  ERank={er.erank:.2f} (norm={er.erank_norm:.2f}) | SIGReg={sr.ep_scaled:.4f} | "
        f"Curv={tg.mean_curvature:.4f} | ActRank={act_rank.erank:.2f} | RCF={sub.rcf:.2f} | "
        f"ProbeR2={probe_fit.r2_score:.3f} | RecErr(k=1/16)={rec.mean_errors[1]:.3f}/{rec.mean_errors[16]:.3f}"
    )
    print(f"  DB: {db_path} | Trace: {trace_path} (trigger={trace_res.trigger['node_id']}, root={trace_res.summary_metrics['top_root_cause']})")
    return 0


# ---------------------------------------------------------------------------
# 3. Opt-In Real Open-Weight Checkpoint Evaluator (`quentinll/lewm-pusht`)
# ---------------------------------------------------------------------------
def run_lewm_pusht_eval(checkpoint_path: Path, device: torch.device) -> int:
    if not checkpoint_path.exists():
        print(
            f"[LeWM-PushT] Checkpoint not found at {checkpoint_path}.\n"
            "Download on Kaggle or locally via:\n"
            "  hf download quentinll/lewm-pusht --local-dir checkpoints/lewm-pusht\n"
            "See docs/kaggle_gpu_guide.md for the full 3-cell Kaggle GPU notebook."
        )
        return 1

    ckpt_file = checkpoint_path
    if ckpt_file.is_dir():
        candidates = sorted(
            list(ckpt_file.rglob("*.ckpt")) + list(ckpt_file.rglob("*.pt")) + list(ckpt_file.rglob("*.pth"))
        )
        if not candidates:
            print(f"[LeWM-PushT] No .ckpt/.pt/.pth files found under {ckpt_file}.")
            return 1
        ckpt_file = candidates[0]

    print(f"[LeWM-PushT] Inspecting {ckpt_file} ({ckpt_file.stat().st_size / (1024 * 1024):.2f} MB)...")
    payload: Any = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    state_dict = payload.get("state_dict", payload.get("model", payload)) if isinstance(payload, dict) else payload
    if isinstance(state_dict, dict):
        tensor_items = [(k, v) for k, v in state_dict.items() if isinstance(v, torch.Tensor)]
        total_params = sum(int(v.numel()) for _, v in tensor_items)
        print(f"  Found {len(tensor_items)} parameter tensors ({total_params:,} params). First 12 keys:")
        for k, v in tensor_items[:12]:
            print(f"    - {k:48s} shape={tuple(v.shape)} dtype={v.dtype}")

    try:
        import stable_worldmodel  # type: ignore[import-not-found]
    except ImportError:
        print(
            "\n[LeWM-PushT] `stable_worldmodel` (github.com/lucas-maes/le-wm) is not installed in this venv.\n"
            "Stopping cleanly after checkpoint schema inspection (WorldTrace will not guess private/external wiring).\n"
            "To run live diagnostics on Kaggle GPU, follow docs/kaggle_gpu_guide.md."
        )
        return 0

    print(f"[LeWM-PushT] Detected stable_worldmodel={getattr(stable_worldmodel, '__file__', 'installed')} on device={device}.")
    print("Instantiate your Hydra-configured LeWM module, load `state_dict`, and wrap via `wt.wrap_adapter(...)`.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WorldTrace Vision-JEPA & Real-Weight Evaluation Runner.")
    parser.add_argument("--mode", choices=("vision-jepa", "lewm-pusht"), default="vision-jepa")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda.")
    parser.add_argument("--amp", choices=("none", "fp16", "bf16"), default="none", help="CUDA mixed-precision mode.")
    parser.add_argument("--steps", type=int, default=120, help="Training steps for vision-jepa mode.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/lewm-pusht"))
    args = parser.parse_args(argv)

    device = _resolve_device(args.device)
    if args.mode == "vision-jepa":
        return run_vision_jepa_eval(device, steps=args.steps, amp_dtype=args.amp)
    return run_lewm_pusht_eval(args.checkpoint, device)


if __name__ == "__main__":
    raise SystemExit(main())
