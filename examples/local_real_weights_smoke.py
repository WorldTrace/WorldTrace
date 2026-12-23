"""Local CPU smoke script: offline analytical+canary scorecard & opt-in SkyJEPA inspection.

Core dependencies only (`torch`, `numpy`, `scipy`, `matplotlib` + Python stdlib).
Never runs inside default offline `pytest`.

Usage (PowerShell):
    .venv\\Scripts\\python.exe examples/local_real_weights_smoke.py --offline
    .venv\\Scripts\\python.exe examples/local_real_weights_smoke.py --skyjepa
    .venv\\Scripts\\python.exe examples/local_real_weights_smoke.py --skyjepa --skyjepa-data
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

import worldtrace as wt

SKYJEPA_MODEL_BASE = "https://huggingface.co/edgarmoreau/skyjepa-20k/resolve/main"
SKYJEPA_MODEL_FILES = ("jepa.pt", "prober.pt", "baseline.pt")
SKYJEPA_DATA_URL = (
    "https://huggingface.co/edgarmoreau/skyjepa-quadrotor-sim-20k/resolve/main/train_00001.npz"
)
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "skyjepa-20k"


@dataclass
class ScorecardRow:
    name: str
    category: str
    observed: str
    expectation: str
    passed: bool


# ---------------------------------------------------------------------------
# 1. Offline Analytical Pendulum + Broken-Canary Scorecard (<10s on CPU)
# ---------------------------------------------------------------------------
class AnalyticalPendulumModel:
    """Exact RK4 damped driven pendulum lifted into a 6D latent coordinate chart."""

    def __init__(self, dt: float = 0.05, g_over_l: float = 9.81, damping: float = 0.25) -> None:
        self.dt = dt
        self.g_over_l = g_over_l
        self.damping = damping

    def _rhs(self, theta: torch.Tensor, omega: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return omega, -self.g_over_l * torch.sin(theta) - self.damping * omega + u

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        # obs = [theta, omega] -> 6D smooth latent representation
        th, om = obs[..., 0], obs[..., 1]
        return torch.stack(
            [
                torch.sin(th),
                torch.cos(th),
                om,
                0.5 * torch.sin(2.0 * th),
                0.5 * om * torch.cos(th),
                0.25 * (om ** 2),
            ],
            dim=-1,
        )

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        th = torch.atan2(z[..., 0], z[..., 1])
        om = z[..., 2]
        u = torch.zeros_like(th) if action is None else action[..., 0]
        dt = self.dt
        k1_t, k1_w = self._rhs(th, om, u)
        k2_t, k2_w = self._rhs(th + 0.5 * dt * k1_t, om + 0.5 * dt * k1_w, u)
        k3_t, k3_w = self._rhs(th + 0.5 * dt * k2_t, om + 0.5 * dt * k2_w, u)
        k4_t, k4_w = self._rhs(th + dt * k3_t, om + dt * k3_w, u)
        th_n = th + (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
        om_n = om + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        return self.encode(torch.stack([th_n, om_n], dim=-1))

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return z[..., :3]


def run_offline_scorecard() -> int:
    t0 = time.perf_counter()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(min(2, max(1, prev_threads)))
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rows: list[ScorecardRow] = []

    try:
        # 1. Analytical pendulum end-to-end health check
        pend = wt.wrap_adapter(AnalyticalPendulumModel())
        T = 40
        t_grid = torch.arange(T - 1, dtype=torch.float32) * 0.05
        actions = (1.5 * torch.sin(1.4 * t_grid)).unsqueeze(-1)
        obs0 = torch.tensor([[0.9, -0.4]], dtype=torch.float32)
        states = [obs0[0]]
        z_cur = pend.encode(obs0[0])
        for i in range(T - 1):
            z_cur = pend.step(z_cur, actions[i])
            states.append(torch.stack([torch.atan2(z_cur[0], z_cur[1]), z_cur[2]]))
        obs_seq = torch.stack(states, dim=0)

        roll = pend.rollout(obs_seq, actions, reset_every=None)
        er_pend = wt.geom.effective_rank(roll.latents)
        tg_pend = wt.geom.trajectory_geometry(roll.latents)
        jac_pend = wt.action.local_jacobians(pend, roll.latents[0], actions[0])
        C_pend = torch.zeros(3, 6)
        C_pend[0, 0] = C_pend[1, 1] = C_pend[2, 2] = 1.0
        sub_pend = wt.action.subspace_alignment(jac_pend.A, jac_pend.B, C_pend, C_pend[2], horizon=5)
        rows.append(
            ScorecardRow(
                "Analytical pendulum pipeline",
                "e2e",
                f"ERank={er_pend.erank:.2f}, Curv={tg_pend.mean_curvature:.2f}, RCF={sub_pend.rcf:.2f}",
                "finite, ERank>2, RCF>0.5",
                bool(np.isfinite(er_pend.erank) and er_pend.erank > 2.0 and sub_pend.rcf > 0.5),
            )
        )

        # 2. Collapsed encoder canary
        z_const = np.ones((200, 12)) * 2.5
        er_c = wt.geom.effective_rank(z_const)
        ch_c = wt.geom.channel_informativeness(z_const)
        rows.append(
            ScorecardRow(
                "Collapsed encoder",
                "encode",
                f"ERank={er_c.erank:.2f}, dead={len(ch_c.dead_channels)}/12",
                "ERank==0 & 12 dead",
                bool(er_c.erank == 0.0 and len(ch_c.dead_channels) == 12),
            )
        )

        # 3. Sparse non-negative encoder canary
        z_sp = np.maximum(0.0, rng.standard_normal((300, 24)) - 1.28)
        sp = wt.geom.sparsity_stats(z_sp)
        rows.append(
            ScorecardRow(
                "Sparse non-neg encoder",
                "encode",
                f"L0={sp.l0_zero_fraction:.2%}, nonneg={sp.nonneg_fraction:.2%}",
                "L0 in [80%,95%], flagged",
                bool(0.80 <= sp.l0_zero_fraction <= 0.95 and sp.is_sparse_nonneg),
            )
        )

        # 4. WindowedAdapter directional context sensitivity
        obs_w = torch.cumsum(torch.randn(16, 4) * 0.3, dim=0)
        obs_w_pert = obs_w.clone()
        obs_w_pert[3] += 3.5

        class _Memless:
            def encode(self, w: torch.Tensor) -> torch.Tensor:
                return w[-1]

            def step(self, z: torch.Tensor, a: torch.Tensor | None = None) -> torch.Tensor:
                return z

        class _Hist:
            def encode(self, w: torch.Tensor) -> torch.Tensor:
                return w.mean(dim=0)

            def step(self, z: torch.Tensor, a: torch.Tensor | None = None) -> torch.Tensor:
                return z

        wm = wt.wrap_adapter(wt.WindowedAdapter(_Memless(), window_size=4))
        wh = wt.wrap_adapter(wt.WindowedAdapter(_Hist(), window_size=4))
        zm_r, zm_p = wm.rollout(obs_w, reset_every=1).latents, wm.rollout(obs_w_pert, reset_every=1).latents
        zh_r, zh_p = wh.rollout(obs_w, reset_every=1).latents, wh.rollout(obs_w_pert, reset_every=1).latents
        csr_m = wt.geom.context_sensitivity_ratio(zm_p[4:7], zm_r[4:7], zm_r[5:8])
        csr_h = wt.geom.context_sensitivity_ratio(zh_p[4:7], zh_r[4:7], zh_r[5:8])
        rows.append(
            ScorecardRow(
                "Windowed history wiring",
                "encode",
                f"memless={csr_m.ratio:.3f}, hist={csr_h.ratio:.3f}",
                "memless~0, hist>0.3",
                bool(csr_m.ratio < 1e-6 and csr_h.ratio > 0.3),
            )
        )

        # 5. Unequal-batch OOD EP_scaled separation
        z_id = rng.standard_normal((250, 8))
        z_ood = rng.standard_normal((750, 8)) * np.linspace(0.2, 2.2, 8) + 1.0
        ood_res = wt.geom.latent_drift_ood(z_id, z_ood, num_slices=64, seed=0)
        rows.append(
            ScorecardRow(
                "Unequal-B OOD EP_scaled",
                "encode",
                f"ID={ood_res.sigreg_id:.4f}, OOD={ood_res.sigreg_ood:.4f}",
                "OOD > 5x ID",
                bool(ood_res.sigreg_ood > 5.0 * ood_res.sigreg_id),
            )
        )

        # 6. Zero-action bug canary
        zero_act = wt.CallableAdapter(
            encode_fn=lambda o: o,
            step_fn=lambda z, a: 0.9 * z,
        )
        z0 = torch.randn(4)
        ar0 = wt.action.action_rank_empirical(zero_act, z0, torch.randn(16, 2), horizon=3)
        cm0 = wt.action.counterfactual_action_margin(zero_act, z0, torch.ones(2), -torch.ones(2), horizon=3)
        rows.append(
            ScorecardRow(
                "Zero-action predictor",
                "step",
                f"ActERank={ar0.erank:.2f}, Margin={cm0.margin:.3f}",
                "ActERank==0 & Margin==0",
                bool(ar0.erank == 0.0 and abs(cm0.margin) < 1e-7),
            )
        )

        # 7. Non-differentiable NumPy simulator FD parity
        nd_sim = wt.CallableAdapter(
            encode_fn=lambda o: o,
            step_fn=lambda z, a: torch.from_numpy(
                0.8 * z.detach().numpy() + (0.0 if a is None else 0.5 * a.detach().numpy())
            ),
            is_differentiable=False,
        )
        j_nd = wt.action.local_jacobians(nd_sim, torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
        fd_ok = (
            j_nd.method == "finite_difference"
            and np.allclose(j_nd.A, np.eye(3) * 0.8, atol=1e-5)
            and j_nd.B is not None
            and np.allclose(j_nd.B, np.eye(3) * 0.5, atol=1e-5)
        )
        rows.append(
            ScorecardRow(
                "Non-diff FD Jacobians",
                "step",
                f"method={j_nd.method}, A_frob={j_nd.A_frob:.3f}",
                "FD matches exact A,B",
                bool(fd_ok),
            )
        )

        # 8. Outage-recovery failure vs healthy snap-back
        class _DivFilter:
            def init_state(self, b: int = 1, device: torch.device | None = None) -> torch.Tensor:
                return torch.zeros((b, 2), device=device)

            def encode(self, o: torch.Tensor, s: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
                h = torch.zeros_like(o) if s is None else s.reshape_as(o)
                hn = 1.08 * h + 0.02 * o
                return hn, hn

            def step(self, z: torch.Tensor, a: torch.Tensor | None = None, s: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
                return z + 0.2, z + 0.2

        out_seq = torch.linspace(0.0, 2.0, 26).unsqueeze(-1).repeat(1, 2)
        div_rec = wt.horizon.outage_recovery_sweep(_DivFilter(), out_seq, torch.zeros(25, 2), outage_lengths=(5,), recovery_window=6)
        rows.append(
            ScorecardRow(
                "Divergent outage filter",
                "step",
                f"snap_back_ratio={div_rec.snap_back_ratios[5]:.2f}",
                "ratio > 1.0 (fails recovery)",
                bool(div_rec.snap_back_ratios[5] > 1.0),
            )
        )

        # 9. Physics-override MLP takeover canary
        t_p = torch.linspace(0.0, 3.0, 48)
        zp = torch.stack([torch.sin(t_p), torch.cos(t_p)], dim=-1)
        yt = 2.0 * zp
        yp = 0.1 * zp
        fit_ov = wt.probe.fit_probe(
            wt.probe.PhysicsResidualProbe(lambda z_in: 0.1 * z_in, 2, 2, hidden_dim=16),
            zp,
            yt,
            epochs=120,
            lr=3e-2,
            seed=0,
        )
        with torch.no_grad():
            dec = wt.probe.residual_decomposition(yt, yp, fit_ov.probe(zp), n_bins=4)
        rows.append(
            ScorecardRow(
                "Physics-override MLP",
                "probe",
                f"R2={dec.r2:.3f}, sat_ratio={dec.saturation_ratio:.2f}",
                "sat_ratio > 5.0 caught",
                bool(dec.r2 > 0.95 and dec.saturation_ratio > 5.0),
            )
        )

        # 10. Anti-correlated OL vs CL & event timing alignment
        rep = wt.horizon.objective_mismatch_report(
            [0.1, 0.2, 0.3, 0.4],
            [1.0, 2.0, 3.0, 4.0],
            higher_is_better_ol=False,
            higher_is_better_cl=True,
            n_boot=200,
            seed=0,
        )
        events = np.array([5, 10, 15, 20, 25, 30])
        tr_al = np.zeros((6, 36))
        tr_an = np.zeros((6, 36))
        for i, ev in enumerate(events):
            tr_al[i, ev] = 3.0
            tr_an[i, 35 - ev] = 3.0
        et_al = wt.probe.event_timing_alignment(tr_al, events)
        et_an = wt.probe.event_timing_alignment(tr_an, events)
        rows.append(
            ScorecardRow(
                "OL/CL inversion & events",
                "eval",
                f"OL/CL rho={rep.metrics.spearman_rho:+.2f}, evt={et_al.rho:+.2f}/{et_an.rho:+.2f}",
                "anti-corr & +1/-1 evt",
                bool(rep.anti_correlated and et_al.rho > 0.99 and et_an.rho < -0.99),
            )
        )
    finally:
        torch.set_num_threads(prev_threads)

    elapsed = time.perf_counter() - t0
    print(f"\nWorldTrace Local CPU Offline Scorecard ({elapsed:.2f}s)")
    print("=" * 96)
    print(f"{'Check':28s} | {'Cat':6s} | {'Observed':32s} | {'Expectation':20s} | {'Status':6s}")
    print("-" * 96)
    n_pass = 0
    for r in rows:
        status = "PASS" if r.passed else "FAIL"
        n_pass += int(r.passed)
        print(f"{r.name:28s} | {r.category:6s} | {r.observed:32s} | {r.expectation:20s} | {status:6s}")
    print("=" * 96)
    print(f"Summary: {n_pass}/{len(rows)} canary checks PASSED in {elapsed:.2f}s.")
    return 0 if n_pass == len(rows) else 1


# ---------------------------------------------------------------------------
# 2. Opt-In Tiny Public Checkpoint Inspector (`edgarmoreau/skyjepa-20k`)
# ---------------------------------------------------------------------------
def _download_file(url: str, dest: Path, *, force: bool = False, timeout: float = 30.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "worldtrace-smoke/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def _collect_tensors(obj: Any, prefix: str = "") -> list[tuple[str, torch.Tensor]]:
    found: list[tuple[str, torch.Tensor]] = []
    if isinstance(obj, torch.Tensor):
        found.append((prefix or "<tensor>", obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            found.extend(_collect_tensors(v, prefix=key))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            key = f"{prefix}[{i}]" if prefix else f"[{i}]"
            found.extend(_collect_tensors(v, prefix=key))
    return found


def _inspect_skyjepa_weights(*, force: bool = False) -> int:
    t0 = time.perf_counter()
    print(f"\n[SkyJEPA] Inspecting MIT checkpoints into gitignored {CHECKPOINT_DIR}")
    inspected: dict[str, list[tuple[str, torch.Tensor]]] = {}

    for fname in SKYJEPA_MODEL_FILES:
        url = f"{SKYJEPA_MODEL_BASE}/{fname}"
        dest = CHECKPOINT_DIR / fname
        try:
            path = _download_file(url, dest, force=force)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"  [SKIP] Could not download {fname} ({exc}). Offline mode unaffected.")
            return 0

        size_kb = path.stat().st_size / 1024.0
        payload = torch.load(path, map_location="cpu", weights_only=True)
        tensors = _collect_tensors(payload)
        inspected[fname] = tensors
        total_params = sum(int(t.numel()) for _, t in tensors)

        print(f"\n  File: {fname} ({size_kb:.2f} KB, {len(tensors)} tensors, {total_params:,} params)")
        if isinstance(payload, dict):
            top_meta = {
                k: type(v).__name__
                for k, v in payload.items()
                if not isinstance(v, torch.Tensor)
            }
            if top_meta:
                print(f"    Non-tensor top-level keys: {top_meta}")
        for key, tensor in tensors:
            print(f"    - {key:42s} shape={str(tuple(tensor.shape)):18s} dtype={tensor.dtype}")

    # Strict honesty check: a raw state_dict does not encode activation functions,
    # residual skips, history-window stacking order, or action concatenation order.
    print("\n[SkyJEPA] Architecture Reconstruction Assessment:")
    print(
        "  Stopping cleanly after schema inspection: raw `.pt` state_dicts specify parameter "
        "shapes only (not activation functions, residual connections, input normalization "
        "constants, or history/action concatenation order), and the upstream forward code is "
        "private. WorldTrace will not guess layer wiring or fabricate diagnostic numbers."
    )
    print(
        """
  # Adapter stub once the upstream forward modules are available:
  # class SkyJEPAAdapter:
  #     def __init__(self, jepa_module, prober_module):
  #         self.jepa = jepa_module.eval()
  #         self.prober = prober_module.eval()
  #     def encode(self, obs: torch.Tensor) -> torch.Tensor:
  #         return self.jepa.encoder(obs)
  #     def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
  #         return self.jepa.predictor(z, action)
  #     def probe(self, z: torch.Tensor) -> torch.Tensor:
  #         return self.prober(z)
  # adapter = wt.wrap_adapter(SkyJEPAAdapter(jepa_module, prober_module))
"""
    )
    print(f"[SkyJEPA] Inspection completed cleanly in {time.perf_counter() - t0:.2f}s (CPU).")
    return 0


def _inspect_skyjepa_data(*, force: bool = False) -> int:
    dest = CHECKPOINT_DIR / "train_00001.npz"
    print(f"\n[SkyJEPA Data] Fetching {SKYJEPA_DATA_URL} -> {dest}")
    try:
        path = _download_file(SKYJEPA_DATA_URL, dest, force=force)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  [SKIP] Could not download train_00001.npz ({exc}).")
        return 0

    size_kb = path.stat().st_size / 1024.0
    print(f"  Loaded {path.name} ({size_kb:.2f} KB):")
    with np.load(path, allow_pickle=False) as npz:
        for key in npz.files:
            arr = npz[key]
            if np.issubdtype(arr.dtype, np.number):
                stats = f"min={float(np.min(arr)):.4g}, max={float(np.max(arr)):.4g}, finite={bool(np.isfinite(arr).all())}"
            else:
                stats = "non-numeric"
            print(f"    - {key:24s} shape={str(arr.shape):18s} dtype={str(arr.dtype):10s} {stats}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WorldTrace local CPU canary & opt-in real-weight smoke test.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run the offline analytical pendulum + broken-canary scorecard (default if no flags given).",
    )
    parser.add_argument(
        "--skyjepa",
        action="store_true",
        help="Opt-in: download & inspect tiny MIT edgarmoreau/skyjepa-20k weights (~75 KB) on CPU.",
    )
    parser.add_argument(
        "--skyjepa-data",
        action="store_true",
        help="Opt-in: download & inspect train_00001.npz from edgarmoreau/skyjepa-quadrotor-sim-20k.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download opt-in files even if already cached in checkpoints/skyjepa-20k/.",
    )
    args = parser.parse_args(argv)

    run_offline = args.offline or (not args.skyjepa and not args.skyjepa_data)
    rc = 0
    if run_offline:
        rc = max(rc, run_offline_scorecard())
    if args.skyjepa:
        rc = max(rc, _inspect_skyjepa_weights(force=args.force_download))
    if args.skyjepa_data:
        rc = max(rc, _inspect_skyjepa_data(force=args.force_download))
    return rc


if __name__ == "__main__":
    sys.exit(main())
