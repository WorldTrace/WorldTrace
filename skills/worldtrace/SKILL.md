---
name: worldtrace
description: Use WorldTrace to diagnose, probe, stress-test, and debug PyTorch world models and JEPAs (representation geometry, SIGReg, action sensitivity, Jacobians, controllability subspaces, horizon/outage rollouts, physics-residual probes, SQLite WAL logging, and backward-BFS root-cause traces).
---

# WorldTrace Agent Skill

Use this skill whenever the user wants to evaluate, interpret, or debug a PyTorch world model, JEPA, RSSM/Dreamer model, video predictor, or latent dynamics model using **WorldTrace** (`https://github.com/WorldTrace/WorldTrace`).

## Step 1 — Wrap the User's World Model Safely
1. Put the model in eval mode (`model.eval()`) and disable stochastic sampling/dropout unless explicitly testing stochasticity.
2. Wrap with `adapter = wt.wrap_adapter(model)` using one of the 4 standard patterns (see `docs/adapters.md`):
   - **Stateless 2/3-method**: `encode(obs) -> z`, `step(z, action) -> z_next`, optional `probe(z) -> y`.
   - **Stateful RNN / Dreamer RSSM**: `init_state(batch_size, device=None)`, `encode(obs, state) -> (z, next_state)`, `step(z, action, state) -> (z_next, next_state)`. **Never mutate `self.h` in place.**
   - **Video / History-Conditioned (`V-JEPA`, `ViT`)**: wrap with `wt.WindowedAdapter(core, window_size=H, time_axis=0)`; pool patch tokens `(N_patches, D) -> (D,)` for `z` and carry raw tokens in `state["tokens"]`.
   - **Non-differentiable simulator / VQ-discrete / MPC planner**: set `is_differentiable = False` (or `wt.wrap_adapter(model, is_differentiable=False)`).
3. Always inspect capabilities immediately:
   ```python
   import worldtrace as wt
   print(wt.describe_adapter(adapter))
   ```

## Step 2 — Enforce Tensor Shape Contracts
- `adapter.rollout(obs_seq, actions)` expects **time-first** `obs_seq` (`dim 0 == T`) and returns `RolloutResult.latents` of shape `(T, d)` or `(T, B, d)`.
- `wt.geom.effective_rank`, `sigreg_epps_pulley`, `sparsity_stats`, `alpha_req` flatten all leading dims into sample count `N` (accept `(N, d)`, `(T, B, d)`, or `(B, T, N_patches, D)`).
- `wt.geom.trajectory_geometry(z_traj)` expects `(T, d)` or `(B, T, d)` — **transpose batched rollouts via `rollout.latents.transpose(0, 1)`** and pool 4D patch tokens first (`tokens.mean(dim=-2)`).
- `wt.action.local_jacobians` takes a single state `(d,)` or `(1, d)`; for a batch `(B, d)`, call `wt.action.batch_local_jacobians`.

## Step 3 — Run the 4 Diagnostic Lenses & Avoid Common Misinterpretations
1. **Geometry (`wt.geom`)**:
   - Run `effective_rank`, `sparsity_stats`, `sigreg_epps_pulley`, `trajectory_geometry`, and `context_sensitivity_ratio`.
   - **Guardrail**: Never diagnose collapse from `effective_rank` alone! Check `er.small_sample_warning` (`N < 10 * d`), check `sparsity_stats(z).is_sparse_nonneg` (sparse ReLU/LpJEPA codes have low rank without being collapsed), and check `context_sensitivity_ratio` (higher `> 0` is good for *prior-frame history* perturbations; lower `~ 0` is good for *distractor* perturbations).
2. **Action Sensitivity (`wt.action`)**:
   - Run `action_rank_empirical`, `counterfactual_action_margin`, `divergence_heatmap`, `local_jacobians`, and `subspace_alignment(A, B, C, reward_grad)`.
   - Zero `action_rank_empirical.erank == 0.0` or `margin ≈ 0` immediately flags an action-ignoring predictor.
3. **Horizon & Objective Mismatch (`wt.horizon`)**:
   - Run `hybrid_handoff_sweep`, `outage_recovery_sweep`, `receding_horizon_sweep`, `compounding_error_ratio`, and `objective_mismatch_report(ol_scores, cl_scores)`.
   - Use `wt.stats.hierarchical_bootstrap_ci(..., clusters=episode_ids)` and `paired_bootstrap_diff(..., alpha=0.10, equiv_margin=...)` (domain-specific margin) rather than unclustered error bars.
4. **Probes & Causal Attribution (`wt.probe`, `wt.trace`, `wt.store`)**:
   - Always inspect `residual_decomposition(...).saturation_ratio` on `PhysicsResidualProbe` — high `R²` can hide a silent MLP takeover of the physics prior (`saturation_ratio >> 1`).
   - Log runs/metrics/traces to `wt.store.RunStore("runs.db")` and run `wt.trace.build_rollout_trace(...)` + `export_trace_json(...)` on the worst failing episodes.

## Step 4 — Inspect Saved Artifacts via CLI (`--json`)
When inspecting saved SQLite stores or traces from the shell, prefer the structured JSON CLI:
```bash
worldtrace inspect-db runs.db --all-metrics --json
worldtrace compare runs.db <run_a> <run_b> --json
worldtrace inspect-trace failure_trace.json --top-k 5 --json
```
