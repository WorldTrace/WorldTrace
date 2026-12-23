# Tensor Shape Contracts & Troubleshooting FAQ

Clear tensor shape conventions prevent 90% of integration bugs in PyTorch world-model diagnostics. WorldTrace enforces explicit, consistent axis orders across every module.

---

## 1. Axis & Shape Contract Table

| API / Input | Accepted Shapes / Types | Axis Meaning | Notes |
| :--- | :--- | :--- | :--- |
| `adapter.encode(obs, state=None)` | `Tensor` `(obs_dim,)`, `(B, obs_dim)`, `(C, H, W)`, `(B, C, H, W)` or `Mapping[str, Tensor \| None]` | Single timestep observation | Return `z` `(d,)` / `(B, d)` or `(z, next_state)`. |
| `adapter.step(z, action=None, state=None)` | `z`: `(d,)` or `(B, d)`; `action`: `(m,)`, `(B, m)`, or `None` | Single transition `t → t+1` | Return `z_next` or `(z_next, next_state)`. |
| `adapter.rollout(obs_seq, actions)` | `obs_seq`: `(T, ...)` tensor, `list[Obs]` of length `T`, or `dict[str, Tensor[T, ...] \| None]` | **Time-first** (`dim 0 = T`) | `actions` has length `>= T - 1` (`actions[t]` drives `t → t+1`). Returns `RolloutResult.latents` of shape `(T, ...)` |
| `wt.geom.effective_rank`, `channel_informativeness`, `alpha_req`, `sparsity_stats`, `sigreg_epps_pulley`, `sliced_quantile_distance`, `latent_drift_ood` | `(N, d)` or `(..., d)` (e.g., `(B, T, d)` or `(B, T, N_patches, d)`) | Last axis = feature dim `d`; all leading axes flattened into sample count `N` | Always cast safely to CPU `float64`; rejects `NaN`/`Inf`. |
| `wt.geom.trajectory_geometry` | `(T, d)` or `(B, T, d)` (`T >= 2`) | Time along axis `0` (2D) or axis `1` (3D) | **Important**: `rollout.latents` for a batched rollout is `(T, B, d)` — transpose via `.transpose(0, 1)` before passing to `trajectory_geometry`! For 4D ViT tokens `(B, T, N_patches, D)`, pool tokens first (`z.mean(dim=-2)`). |
| `wt.geom.context_sensitivity_ratio` | `z_ctx_perturbed`, `z_ref`: matching `(..., d)`; `z_adj`: same shape or `(T - 1, ...)` | Compares perturbed vs. reference against adjacent-step variation | Directional: higher `> 0` is healthy for prior-frame history perturbation; lower `~ 0` is healthy for distractor-channel perturbation. |
| `wt.geom.loop_closure_drift` | `z_traj`: `(T, d)` or `(T, B, d)`; `revisit_pairs`: `[(i, j), ...]` | Time along axis `0` | Measures `‖z_i - z_j‖₂` on revisited physical states. |
| `wt.action.action_rank_empirical` | `z0`: `(d,)` or `(B, d)`; `actions_bank`: `(K, m)`, `(K, B, m)`, or `(K, H, ...)` | `K >= 2` candidate actions | Runs under `torch.no_grad()` (works for non-differentiable models). |
| `wt.action.counterfactual_action_margin` | `z0`: `(d,)` or `(B, d)`; `action_a`, `action_b`: `(m,)`, `(B, m)`, or `(H, ...)` | Single action (broadcast) or horizon sequence | Safe even when `B == horizon`. |
| `wt.action.divergence_heatmap` | `z0`: `(d,)` or `(B, d)`; `base_actions`: `(H, m)` or `(H, B, m)` | Returns matrix `[m, len(horizons)]` | Perturbs one action dim at a time. |
| `wt.action.local_jacobians` | `z`: `(d,)` or `(1, d)`; `action`: `(m,)`, `(1, m)`, or `None` | Single state linearization | Returns `A (d, d)` and `B (d, m)`. For batches `(B, d)`, use `wt.action.batch_local_jacobians`. |
| `wt.action.subspace_alignment` | `A (d, d)`, `B (d, m)`, `C (p, d)`, `reward_grad (d,)` | Linearized system matrices | Returns `RCF`, `OCF`, `ROF ∈ [0, 1]`. |
| `wt.horizon.*_sweep` | `obs_seq`: `(T, ...)` or `(T, B, ...)`; `actions`: `(T-1, ...)` or `None` | Time-first (`dim 0 = T`) | Averages L2 error across batch dims when batched. |
| `wt.probe.fit_probe` | `z_train`: `(N, d)`; `y_train`: `(N, out_dim)` | Sample-first (`dim 0 = N`) | Casts `fp16`/`bf16` safely to `float32`; `device="cpu"` by default (pass `device="cuda"` on GPU). |
| `wt.probe.residual_decomposition` | `y_true`, `y_phys`, `y_pred`: `(T, D)` or `(B, T, D)` | Time along axis `0` (2D) or axis `1` (3D) | Bins saturation ratio along time axis. |
| `wt.probe.event_timing_alignment` | `feature_traces`: `(E, T)` or `(E, T, F)`; `event_indices`: `(E,)` | Episode-first, time-second | Returns both signed `rho` and `abs_rho`. |

---

## 2. Troubleshooting FAQ

**Q: `trajectory_geometry` gave a weird curvature on my batched `rollout.latents`.**
`adapter.rollout` stacks outputs time-first as `(T, B, d)`, whereas `trajectory_geometry` expects `(B, T, d)` for 3D inputs. Pass `wt.geom.trajectory_geometry(rollout.latents.transpose(0, 1))`.

**Q: My Vision Transformer / V-JEPA outputs `(B, T, N_patches, D)`. How do I pass it to WorldTrace?**
- For `wt.geom.effective_rank`, `sigreg_epps_pulley`, and `sparsity_stats`, you can pass `(B, T, N_patches, D)` directly (all leading dims flatten into `N = B * T * N_patches`).
- For `wt.geom.trajectory_geometry` and `wt.action.*`, pool patch tokens first (e.g., `z = tokens.mean(dim=-2)` or CLS token `tokens[..., 0, :]`) and carry raw tokens in `state["tokens"]` inside your adapter (see [docs/adapters.md](adapters.md)).

**Q: `effective_rank` flagged `small_sample_warning=True`. Is my model collapsed?**
Not necessarily. When `N < 10 * d`, RankMe spectral entropy is biased downward. Collect more rollout samples (`N >= 10 * d`) and cross-check `wt.geom.sparsity_stats` and `wt.geom.sigreg_epps_pulley`.

**Q: My model runs in `bfloat16` / `float16` on CUDA. Do I need to cast tensors manually?**
No. `wt.geom.*`, `wt.horizon.*`, and `wt.probe.fit_probe` automatically detach and upcast to CPU `float64` (or `float32` on target `device` for `fit_probe`). In `wt.action.local_jacobians(..., force_fd=True)`, `fd_eps` automatically floors against `sqrt(finfo(dtype).eps)` so finite differences don't vanish under reduced precision.

**Q: `local_jacobians` failed because my simulator/planner uses NumPy or discrete argmax.**
Set `is_differentiable = False` on your model class or wrap it via `wt.wrap_adapter(model, is_differentiable=False)`. WorldTrace will switch to central finite differences automatically.
