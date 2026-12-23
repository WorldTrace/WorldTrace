"""Action sensitivity, counterfactual separation, local Jacobians, and subspace alignment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .adapter import _AdapterWrapper, wrap_adapter
from .geom import EffectiveRankResult, effective_rank


@dataclass
class ActionRankResult:
    """Empirical action-responsiveness rank across sampled actions."""

    erank: float
    erank_norm: float
    mean_displacement_norm: float
    displacements: np.ndarray
    effective_rank_result: EffectiveRankResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "erank": self.erank,
            "erank_norm": self.erank_norm,
            "mean_displacement_norm": self.mean_displacement_norm,
        }


@dataclass
class CounterfactualMarginResult:
    """Normalized counterfactual action separation minus intra-noise jitter."""

    margin: float
    raw_separation: float
    intra_jitter: float
    per_step_separation: np.ndarray
    traj_a: np.ndarray
    traj_b: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "margin": self.margin,
            "raw_separation": self.raw_separation,
            "intra_jitter": self.intra_jitter,
        }


@dataclass
class DivergenceHeatmapResult:
    """Per-action-dimension latent divergence matrix `[n_action_dims, n_horizons]`."""

    matrix: np.ndarray
    horizons: list[int]
    action_dims: list[int]
    action_deltas: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.matrix.shape),
            "horizons": self.horizons,
            "mean_divergence": float(np.mean(self.matrix)),
            "max_divergence": float(np.max(self.matrix)),
        }


@dataclass
class LocalJacobiansResult:
    """Local state transition Jacobian `A = dz_next/dz` and control Jacobian `B = dz_next/da`."""

    A: np.ndarray
    B: np.ndarray | None
    method: str
    A_frob: float
    A_spectral: float
    A_erank: float
    B_frob: float | None
    B_spectral: float | None
    B_erank: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "A_frob": self.A_frob,
            "A_spectral": self.A_spectral,
            "A_erank": self.A_erank,
            "B_frob": self.B_frob,
            "B_spectral": self.B_spectral,
            "B_erank": self.B_erank,
        }


@dataclass
class SubspaceAlignmentResult:
    """Controllability, observability, and reward-gradient subspace alignment fractions."""

    rcf: float
    ocf: float
    rof: float
    ctrl_erank: float
    obs_erank: float
    ctrl_rank: int
    obs_rank: int
    horizon: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rcf": self.rcf,
            "ocf": self.ocf,
            "rof": self.rof,
            "ctrl_erank": self.ctrl_erank,
            "obs_erank": self.obs_erank,
            "ctrl_rank": self.ctrl_rank,
            "obs_rank": self.obs_rank,
            "horizon": self.horizon,
        }


def _clone_state(state: Any) -> Any:
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.clone()
    if isinstance(state, tuple):
        return tuple(_clone_state(s) for s in state)
    if isinstance(state, list):
        return [_clone_state(s) for s in state]
    if isinstance(state, dict):
        return {k: _clone_state(v) for k, v in state.items()}
    return state


def _rollout_from_z0(
    wrapped: _AdapterWrapper,
    z0: torch.Tensor,
    action_seq: torch.Tensor | Sequence[torch.Tensor | None] | None,
    horizon: int,
    state: Any = None,
) -> torch.Tensor:
    z = z0
    st = _clone_state(state)
    zs: list[torch.Tensor] = []
    for h in range(horizon):
        if action_seq is None:
            a = None
        elif isinstance(action_seq, torch.Tensor):
            if action_seq.ndim == z0.ndim + 1:
                a = action_seq[h]
            else:
                a = action_seq
        else:
            a = action_seq[h]
        z, st = wrapped.step_with_state(z, action=a, state=st)
        zs.append(z)
    return torch.stack(zs, dim=0)


def action_rank_empirical(
    adapter: Any,
    z0: torch.Tensor,
    actions_bank: torch.Tensor | Sequence[torch.Tensor],
    *,
    horizon: int = 1,
    state: Any = None,
) -> ActionRankResult:
    """Compute effective rank of flattened latent displacements `Delta Z` across sampled actions.

    Runs under `torch.no_grad()`, so it works on both differentiable and
    non-differentiable world models.
    """
    wrapped = wrap_adapter(adapter)
    if horizon < 1:
        raise ValueError(f"`horizon` must be >= 1, got {horizon}.")

    if isinstance(actions_bank, torch.Tensor):
        candidates = [actions_bank[i] for i in range(actions_bank.shape[0])]
    else:
        candidates = list(actions_bank)

    if len(candidates) < 2:
        raise ValueError("`actions_bank` must contain at least 2 candidate actions.")

    z0_det = z0.detach()
    deltas: list[torch.Tensor] = []
    with torch.no_grad():
        for act in candidates:
            act_seq: torch.Tensor | Sequence[torch.Tensor | None]
            if isinstance(act, torch.Tensor) and act.ndim == z0_det.ndim + 1 and act.shape[0] == horizon:
                act_seq = act
            else:
                act_seq = [act] * horizon
            z_seq = _rollout_from_z0(wrapped, z0_det, act_seq, horizon, state=state)
            disp = (z_seq - z0_det.unsqueeze(0)).reshape(-1)
            deltas.append(disp)

    delta_mat = torch.stack(deltas, dim=0)  # (K, H * ...)
    er_res = effective_rank(delta_mat, center=True)
    mean_disp_norm = float(torch.linalg.vector_norm(delta_mat.double(), dim=-1).mean().item())
    return ActionRankResult(
        erank=er_res.erank,
        erank_norm=er_res.erank_norm,
        mean_displacement_norm=mean_disp_norm,
        displacements=delta_mat.detach().cpu().numpy(),
        effective_rank_result=er_res,
    )


def _normalize_action_seq(
    action: torch.Tensor,
    horizon: int,
    z0_ndim: int,
) -> torch.Tensor:
    if z0_ndim == 1:
        if action.ndim == 1:
            return action.unsqueeze(0).expand(horizon, -1).clone()
        if action.ndim == 2 and action.shape[0] == horizon:
            return action.clone()
    else:
        if action.ndim == z0_ndim:
            return action.unsqueeze(0).expand(horizon, *action.shape).clone()
        if action.ndim == z0_ndim + 1 and action.shape[0] == horizon:
            return action.clone()
    raise ValueError(
        f"Action shape {tuple(action.shape)} incompatible with horizon={horizon} and z0 ndim={z0_ndim}."
    )


def counterfactual_action_margin(
    adapter: Any,
    z0: torch.Tensor,
    action_a: torch.Tensor,
    action_b: torch.Tensor,
    *,
    horizon: int = 1,
    noise_std: float = 0.0,
    n_noise_samples: int = 8,
    state: Any = None,
    seed: int = 0,
    eps: float = 1e-8,
) -> CounterfactualMarginResult:
    """Compute normalized counterfactual latent separation minus intra-noise jitter."""
    wrapped = wrap_adapter(adapter)
    if horizon < 1:
        raise ValueError(f"`horizon` must be >= 1, got {horizon}.")
    if noise_std < 0.0:
        raise ValueError(f"`noise_std` must be >= 0, got {noise_std}.")

    z0_det = z0.detach()
    seq_a = _normalize_action_seq(action_a.detach(), horizon, z0_det.ndim)
    seq_b = _normalize_action_seq(action_b.detach(), horizon, z0_det.ndim)

    with torch.no_grad():
        traj_a = _rollout_from_z0(wrapped, z0_det, seq_a, horizon, state=state)
        traj_b = _rollout_from_z0(wrapped, z0_det, seq_b, horizon, state=state)
        per_step_sep = torch.linalg.vector_norm((traj_a - traj_b).double(), dim=-1)
        if per_step_sep.ndim > 1:
            per_step_sep = per_step_sep.mean(dim=tuple(range(1, per_step_sep.ndim)))
        raw_sep = float(per_step_sep.mean().item())

        scale_a = float(torch.linalg.vector_norm(traj_a.double(), dim=-1).mean().item())
        scale_b = float(torch.linalg.vector_norm(traj_b.double(), dim=-1).mean().item())
        norm_scale = 0.5 * (scale_a + scale_b)

        intra_jitter = 0.0
        if noise_std > 0.0 and n_noise_samples > 0:
            gen = torch.Generator(device=seq_a.device)
            gen.manual_seed(seed)
            jitters: list[float] = []
            for base_seq, base_traj in ((seq_a, traj_a), (seq_b, traj_b)):
                for _ in range(n_noise_samples):
                    noise = torch.randn(base_seq.shape, generator=gen, dtype=base_seq.dtype, device=base_seq.device) * noise_std
                    noisy_traj = _rollout_from_z0(wrapped, z0_det, base_seq + noise, horizon, state=state)
                    diff_norm = float(torch.linalg.vector_norm((noisy_traj - base_traj).double(), dim=-1).mean().item())
                    jitters.append(diff_norm)
            intra_jitter = float(np.mean(jitters))

    margin = (raw_sep - intra_jitter) / (norm_scale + eps)
    return CounterfactualMarginResult(
        margin=float(margin),
        raw_separation=raw_sep,
        intra_jitter=intra_jitter,
        per_step_separation=per_step_sep.cpu().numpy(),
        traj_a=traj_a.cpu().numpy(),
        traj_b=traj_b.cpu().numpy(),
    )


def divergence_heatmap(
    adapter: Any,
    z0: torch.Tensor,
    base_actions: torch.Tensor,
    *,
    action_deltas: Sequence[float] | np.ndarray | None = None,
    horizons: Sequence[int] | None = None,
    delta: float = 0.5,
    perturb_mode: str = "all",
    state: Any = None,
) -> DivergenceHeatmapResult:
    """Compute `[n_action_dims, n_horizons]` latent divergence under per-dim action perturbations."""
    wrapped = wrap_adapter(adapter)
    if perturb_mode not in ("all", "step0"):
        raise ValueError(f"`perturb_mode` must be 'all' or 'step0', got {perturb_mode!r}.")

    z0_det = z0.detach()
    act_base = base_actions.detach()
    if act_base.ndim < 2:
        raise ValueError(
            f"`base_actions` must have shape (H, action_dim) or (H, B, action_dim), got {tuple(act_base.shape)}."
        )

    max_h = int(act_base.shape[0])
    n_action_dims = int(act_base.shape[-1])
    if horizons is None:
        horizon_list = list(range(1, max_h + 1))
    else:
        horizon_list = [int(h) for h in horizons]
        if any(h < 1 or h > max_h for h in horizon_list):
            raise ValueError(f"All `horizons` must lie in [1, {max_h}], got {horizon_list}.")

    if action_deltas is None:
        deltas_arr = np.full(n_action_dims, float(delta), dtype=np.float64)
    else:
        deltas_arr = np.asarray(action_deltas, dtype=np.float64).reshape(-1)
        if deltas_arr.size != n_action_dims:
            raise ValueError(
                f"`action_deltas` length ({deltas_arr.size}) must match action dim ({n_action_dims})."
            )

    run_h = max(horizon_list)
    with torch.no_grad():
        base_traj = _rollout_from_z0(wrapped, z0_det, act_base[:run_h], run_h, state=state)
        mat = np.zeros((n_action_dims, len(horizon_list)), dtype=np.float64)
        for d_idx in range(n_action_dims):
            pert_actions = act_base[:run_h].clone()
            if perturb_mode == "step0":
                pert_actions[0, ..., d_idx] = pert_actions[0, ..., d_idx] + float(deltas_arr[d_idx])
            else:
                pert_actions[..., d_idx] = pert_actions[..., d_idx] + float(deltas_arr[d_idx])
            pert_traj = _rollout_from_z0(wrapped, z0_det, pert_actions, run_h, state=state)
            step_divs = torch.linalg.vector_norm((pert_traj - base_traj).double(), dim=-1)
            if step_divs.ndim > 1:
                step_divs = step_divs.mean(dim=tuple(range(1, step_divs.ndim)))
            for col_idx, h in enumerate(horizon_list):
                mat[d_idx, col_idx] = float(step_divs[h - 1].item())

    return DivergenceHeatmapResult(
        matrix=mat,
        horizons=horizon_list,
        action_dims=list(range(n_action_dims)),
        action_deltas=deltas_arr,
    )


def _matrix_stats(mat: np.ndarray) -> tuple[float, float, float]:
    frob = float(np.linalg.norm(mat, ord="fro"))
    s = np.linalg.svd(mat, compute_uv=False)
    spectral = float(s[0]) if s.size > 0 else 0.0
    s_sum = float(s.sum())
    if s_sum <= 1e-12:
        erank = 0.0
    else:
        p = s / (s_sum + 1e-12)
        erank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    return frob, spectral, erank


def local_jacobians(
    adapter: Any,
    z: torch.Tensor,
    action: torch.Tensor | None = None,
    *,
    state: Any = None,
    fd_eps: float = 1e-3,
    force_fd: bool = False,
) -> LocalJacobiansResult:
    """Compute local Jacobians `A = dz_next/dz` and `B = dz_next/da`.

    Uses `torch.autograd.functional.jacobian` for differentiable models and
    central finite differences when `not adapter.is_differentiable` or `force_fd=True`.
    """
    wrapped = wrap_adapter(adapter)
    z_in = z.detach().clone()
    had_batch_dim = z_in.ndim == 2
    if z_in.ndim == 2:
        if z_in.shape[0] != 1:
            raise ValueError(
                f"`local_jacobians` expects a single state (d,) or (1, d), got shape {tuple(z_in.shape)}."
            )
        z_vec = z_in[0]
    elif z_in.ndim == 1:
        z_vec = z_in
    else:
        raise ValueError(f"Expected 1D or (1, d) tensor for `z`, got shape {tuple(z_in.shape)}.")

    a_vec: torch.Tensor | None = None
    a_had_batch = False
    if action is not None:
        a_in = action.detach().clone()
        a_had_batch = a_in.ndim == 2
        if a_in.ndim == 2:
            if a_in.shape[0] != 1:
                raise ValueError(
                    f"`local_jacobians` expects a single action (m,) or (1, m), got shape {tuple(a_in.shape)}."
                )
            a_vec = a_in[0]
        elif a_in.ndim == 1:
            a_vec = a_in
        else:
            raise ValueError(f"Expected 1D or (1, m) tensor for `action`, got shape {tuple(a_in.shape)}.")

    def _step_flat(zv: torch.Tensor, av: torch.Tensor | None) -> torch.Tensor:
        z_arg = zv.unsqueeze(0) if had_batch_dim else zv
        a_arg = None if av is None else (av.unsqueeze(0) if a_had_batch else av)
        z_next, _ = wrapped.step_with_state(z_arg, action=a_arg, state=_clone_state(state))
        return z_next.reshape(-1)

    use_autograd = bool(wrapped.is_differentiable and not force_fd)
    if use_autograd:
        method = "autograd"
        A_t = torch.autograd.functional.jacobian(
            lambda zv: _step_flat(zv, a_vec),
            z_vec,
        )
        A_np = A_t.detach().cpu().to(torch.float64).numpy()
        if a_vec is not None:
            B_t = torch.autograd.functional.jacobian(
                lambda av: _step_flat(z_vec, av),
                a_vec,
            )
            B_np: np.ndarray | None = B_t.detach().cpu().to(torch.float64).numpy()
        else:
            B_np = None
    else:
        method = "finite_difference"
        dz = int(z_vec.numel())
        # Guard step size against low-precision (fp16/bf16) rounding collapse.
        eff_eps = float(fd_eps)
        if z_vec.is_floating_point():
            min_eps = 2.0 * float(torch.finfo(z_vec.dtype).eps) ** 0.5
            eff_eps = max(eff_eps, min_eps)
        with torch.no_grad():
            z0_out = _step_flat(z_vec, a_vec).to(torch.float64)
            out_dim = int(z0_out.numel())
            A_np = np.zeros((out_dim, dz), dtype=np.float64)
            for i in range(dz):
                ez = torch.zeros_like(z_vec)
                ez[i] = eff_eps
                f_plus = _step_flat(z_vec + ez, a_vec).detach().cpu().to(torch.float64).numpy()
                f_minus = _step_flat(z_vec - ez, a_vec).detach().cpu().to(torch.float64).numpy()
                A_np[:, i] = (f_plus - f_minus) / (2.0 * eff_eps)

            if a_vec is not None:
                da = int(a_vec.numel())
                B_np = np.zeros((out_dim, da), dtype=np.float64)
                a_eps = float(fd_eps)
                if a_vec.is_floating_point():
                    a_eps = max(a_eps, 2.0 * float(torch.finfo(a_vec.dtype).eps) ** 0.5)
                for j in range(da):
                    ea = torch.zeros_like(a_vec)
                    ea[j] = a_eps
                    f_plus = _step_flat(z_vec, a_vec + ea).detach().cpu().to(torch.float64).numpy()
                    f_minus = _step_flat(z_vec, a_vec - ea).detach().cpu().to(torch.float64).numpy()
                    B_np[:, j] = (f_plus - f_minus) / (2.0 * a_eps)
            else:
                B_np = None

    A_frob, A_spec, A_er = _matrix_stats(A_np)
    B_frob: float | None = None
    B_spec: float | None = None
    B_er: float | None = None
    if B_np is not None:
        B_frob, B_spec, B_er = _matrix_stats(B_np)

    return LocalJacobiansResult(
        A=A_np,
        B=B_np,
        method=method,
        A_frob=A_frob,
        A_spectral=A_spec,
        A_erank=A_er,
        B_frob=B_frob,
        B_spectral=B_spec,
        B_erank=B_er,
    )


def batch_local_jacobians(
    adapter: Any,
    z_batch: torch.Tensor,
    action_batch: torch.Tensor | None = None,
    *,
    states: Sequence[Any] | None = None,
    fd_eps: float = 1e-3,
    force_fd: bool = False,
) -> list[LocalJacobiansResult]:
    """Compute `local_jacobians` over a batch `(B, d)` of latent states."""
    if z_batch.ndim != 2:
        raise ValueError(
            f"`batch_local_jacobians` expects 2D (B, d) tensor, got shape {tuple(z_batch.shape)}."
        )
    if action_batch is not None and (action_batch.ndim != 2 or action_batch.shape[0] != z_batch.shape[0]):
        raise ValueError(
            f"`action_batch` shape {tuple(action_batch.shape)} must be (B, m) matching B={z_batch.shape[0]}."
        )
    results: list[LocalJacobiansResult] = []
    for i in range(z_batch.shape[0]):
        a_i = None if action_batch is None else action_batch[i]
        st_i = None if states is None else states[i]
        results.append(
            local_jacobians(
                adapter,
                z_batch[i],
                a_i,
                state=st_i,
                fd_eps=fd_eps,
                force_fd=force_fd,
            )
        )
    return results


def _to_np64(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def subspace_alignment(
    A: torch.Tensor | np.ndarray,
    B: torch.Tensor | np.ndarray,
    C: torch.Tensor | np.ndarray,
    reward_grad: torch.Tensor | np.ndarray,
    *,
    horizon: int = 5,
    rank_k: int | None = None,
    eps: float = 1e-12,
) -> SubspaceAlignmentResult:
    """Compute finite-horizon controllability/observability subspace alignment (RCF, OCF, ROF).

    Constructs:
        `W_c = [B, A B, ..., A^{H-1} B]`
        `W_o = [C; C A; ...; C A^{H-1}]`
    Extracts top-`k` non-degenerate SVD subspaces `U_c^(k)` and `V_o^(k)` and returns
    `RCF`, `OCF`, `ROF` in `[0, 1]` along with controllability/observability ERanks.
    """
    if horizon < 1:
        raise ValueError(f"`horizon` must be >= 1, got {horizon}.")

    A_np = _to_np64(A)
    B_np = _to_np64(B)
    C_np = _to_np64(C)
    g_np = _to_np64(reward_grad).reshape(-1)
    for mat_name, mat_val in (("A", A_np), ("B", B_np), ("C", C_np), ("reward_grad", g_np)):
        if not np.isfinite(mat_val).all():
            raise ValueError(f"`{mat_name}` contains NaN or Inf values.")

    if A_np.ndim != 2 or A_np.shape[0] != A_np.shape[1]:
        raise ValueError(f"`A` must be square (d, d), got {A_np.shape}.")
    d = A_np.shape[0]
    if B_np.ndim == 1:
        B_np = B_np[:, None]
    if C_np.ndim == 1:
        C_np = C_np[None, :]
    if B_np.shape[0] != d:
        raise ValueError(f"`B` rows ({B_np.shape[0]}) must match `A` dim ({d}).")
    if C_np.shape[1] != d:
        raise ValueError(f"`C` cols ({C_np.shape[1]}) must match `A` dim ({d}).")
    if g_np.shape[0] != d:
        raise ValueError(f"`reward_grad` dim ({g_np.shape[0]}) must match `A` dim ({d}).")

    ctrl_blocks = [B_np]
    obs_blocks = [C_np]
    A_pow = np.eye(d, dtype=np.float64)
    for _ in range(1, horizon):
        A_pow = A_pow @ A_np
        ctrl_blocks.append(A_pow @ B_np)
        obs_blocks.append(C_np @ A_pow)

    W_c = np.concatenate(ctrl_blocks, axis=1)  # (d, H*m)
    W_o = np.concatenate(obs_blocks, axis=0)  # (H*p, d)

    U_c, s_c, _ = np.linalg.svd(W_c, full_matrices=False)
    _, s_o, Vh_o = np.linalg.svd(W_o, full_matrices=False)

    tol_c = 1e-8 * max(float(s_c[0]) if s_c.size else 0.0, 1.0)
    tol_o = 1e-8 * max(float(s_o[0]) if s_o.size else 0.0, 1.0)
    valid_c = int(np.sum(s_c > tol_c))
    valid_o = int(np.sum(s_o > tol_o))

    k_c = valid_c if rank_k is None else min(int(rank_k), valid_c)
    k_o = valid_o if rank_k is None else min(int(rank_k), valid_o)

    U_ck = U_c[:, :k_c]  # (d, k_c)
    V_ok = Vh_o[:k_o, :].T  # (d, k_o)

    g_norm2 = float(np.dot(g_np, g_np))
    if g_norm2 <= eps or k_c == 0:
        rcf = 0.0
    else:
        proj_c = U_ck.T @ g_np
        rcf = float(np.clip(np.dot(proj_c, proj_c) / (g_norm2 + eps), 0.0, 1.0))

    if g_norm2 <= eps or k_o == 0:
        rof = 0.0
    else:
        proj_o = V_ok.T @ g_np
        rof = float(np.clip(np.dot(proj_o, proj_o) / (g_norm2 + eps), 0.0, 1.0))

    if k_c == 0 or k_o == 0:
        ocf = 0.0
    else:
        overlap = U_ck.T @ V_ok
        ocf = float(np.clip(np.sum(overlap ** 2) / (float(k_o) + eps), 0.0, 1.0))

    _, _, ctrl_erank = _matrix_stats(W_c)
    _, _, obs_erank = _matrix_stats(W_o)

    return SubspaceAlignmentResult(
        rcf=rcf,
        ocf=ocf,
        rof=rof,
        ctrl_erank=ctrl_erank,
        obs_erank=obs_erank,
        ctrl_rank=k_c,
        obs_rank=k_o,
        horizon=int(horizon),
    )
