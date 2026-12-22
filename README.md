# WorldTrace

**WorldTrace** is an open-source, plug-and-play, matplotlib-style PyTorch toolkit for explainable AI (XAI) and mechanistic diagnostics of world models and Joint-Embedding Predictive Architectures (JEPAs).

It brings together representation geometry and collapse diagnostics, action sensitivity and subspace alignment, multi-horizon rollout and outage-recovery stress tests, physics-residual probing, hierarchical bootstrap statistics, local SQLite WAL experiment logging, AgentTrace-style causal failure attribution, and publication-ready plotting with minimal dependencies (`torch`, `numpy`, `scipy`, `matplotlib`).

---

## Installation

Requires Python `>=3.10`.

```bash
pip install -e .
```

### Optional Extras

| Extra | Command | Purpose |
| :--- | :--- | :--- |
| `dev` | `pip install -e ".[dev]"` | Unit & integration tests (`pytest>=8.0`). |
| `captum` | `pip install -e ".[captum]"` | Optional feature attribution hooks (`wt.probe.attribute_with_captum`). |
| `sae` | `pip install -e ".[sae]"` | Placeholder extra reserved for future optional SAE / JEPA-SAE tooling. |

---

## The 10-Line Adapter Contract

Wrap any PyTorch world model or JEPA with `wt.wrap_adapter(...)`. Legacy stateless 2- or 3-method models (`encode(obs)`, `step(z, action)`, optional `probe(z)`), stateful recurrent models returning `(z, state)`, multimodal `Mapping[str, Tensor | None]` observations, action-free models (`action=None`), and non-differentiable models (`is_differentiable=False`) all work out of the box:

```python
import torch
import worldtrace as wt

class MyWorldModel:
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return encoder(obs)

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        return predictor(z, action)

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return readout(z)

adapter = wt.wrap_adapter(MyWorldModel())
rollout = adapter.rollout(obs_seq, actions)
er = wt.geom.effective_rank(rollout.latents)
```

For history-conditioned or function-based models, WorldTrace also provides `wt.WindowedAdapter` and `wt.CallableAdapter`.

---

## Quickstart: Damped Driven Pendulum (JEPA vs. Baseline)

Run the self-contained, deterministic CPU example comparing a JEPA-regularized latent world model against a capacity-matched non-JEPA baseline (plus a stateful GRU outage-recovery demo):

```bash
python examples/pendulum_jepa_vs_baseline.py
```

This script runs under 30 seconds on CPU and produces:
- `examples/outputs/worldtrace_demo.db` — SQLite WAL store with normalized `runs`, `metrics`, `artifacts`, and `traces` tables.
- `examples/outputs/failure_trace.json` — AgentTrace-style causal rollout graph and backward-BFS root-cause attribution JSON.
- `examples/outputs/figures/` — Publication-ready `.pdf`, `.svg`, and `.png` figures using Okabe–Ito colorblind-safe styling.

### Local CPU Canary & Optional Real-Weight Smoke Test

Run the fast offline analytical pendulum + fault-injection scorecard on CPU (`< 10s`):

```bash
python examples/local_real_weights_smoke.py --offline
```

Optionally inspect tiny MIT-licensed public checkpoints (`edgarmoreau/skyjepa-20k`, ~75 KB total) into gitignored `checkpoints/skyjepa-20k/` using Python stdlib `urllib.request` (no extra dependencies required):

```bash
python examples/local_real_weights_smoke.py --skyjepa
python examples/local_real_weights_smoke.py --skyjepa --skyjepa-data
```

For future larger-scale CPU/GPU validation targets, pretrained world-model checkpoints such as `quentinll/lewm-pusht` can be fetched via the Hugging Face CLI (`hf download quentinll/lewm-pusht`) into a gitignored `checkpoints/` folder and wrapped with `wt.wrap_adapter(...)`.

---

## Diagnostic Modules

| Module | Purpose | Key Functions / Classes |
| :--- | :--- | :--- |
| `wt.adapter` | Unified world-model interface & rollouts | `WorldModelAdapter`, `wrap_adapter`, `WindowedAdapter`, `CallableAdapter`, `RolloutResult` |
| `wt.geom` | Representation geometry, collapse & OOD drift | `effective_rank`, `channel_informativeness`, `alpha_req`, `sparsity_stats`, `sigreg_epps_pulley`, `sliced_quantile_distance`, `trajectory_geometry`, `latent_drift_ood`, `context_sensitivity_ratio`, `loop_closure_drift` |
| `wt.action` | Action sensitivity, Jacobians & controllability | `action_rank_empirical`, `counterfactual_action_margin`, `divergence_heatmap`, `local_jacobians`, `subspace_alignment` (`RCF`, `OCF`, `ROF`) |
| `wt.horizon` | Multi-step rollout, handoff, outage & OL/CL mismatch | `hybrid_handoff_sweep`, `outage_recovery_sweep`, `receding_horizon_sweep`, `compounding_error_ratio`, `objective_mismatch_report` |
| `wt.probe` | Probing, physics-residual decomposition & event timing | `LinearProbe`, `MLPProbe`, `PhysicsResidualProbe`, `fit_probe`, `residual_decomposition`, `event_timing_alignment`, `attribute_with_captum` |
| `wt.stats` | Clustered bootstrap CIs & TOST equivalence | `hierarchical_bootstrap_ci`, `paired_bootstrap_diff`, `open_closed_loop_metrics` |
| `wt.store` | Local-first SQLite WAL experiment store | `RunStore` (`start_run`, `log_metric`, `log_metrics_dict`, `register_artifact`, `save_trace`, `query_metrics`, `compare_runs`, `export_run_json`) |
| `wt.trace` | Causal rollout DAG & root-cause attribution | `build_rollout_trace`, `export_trace_json` |
| `wt.plot` | NeurIPS/ICWM publication-ready matplotlib helpers | `style_context`, `PALETTE`, `save_fig`, `metric_bars`, `trajectory_geometry`, `eigen_spectrum`, `sigreg_comparison`, `action_divergence_heatmap`, `subspace_alignment_bars`, `hybrid_handoff_curve`, `outage_recovery_curve`, `ol_vs_cl_scatter`, `residual_saturation` |

---

## Methodological Caveats

1. **RankMe / Effective Rank Sample-Size Bias (`N < 10 * d`)**: Spectral entropy estimators such as RankMe (`wt.geom.effective_rank`) can be biased downward when the number of samples `N` is small relative to latent dimension `d`. WorldTrace automatically raises a `small_sample_warning` flag whenever `N < 10 * d`; always pair `effective_rank` with `sparsity_stats` (so sparse non-negative latents are not mistaken for dimensional collapse) and `sigreg_epps_pulley`.
2. **Directional Interpretation of `context_sensitivity_ratio`**: `D_ctx / D_adj` has opposite desired directions depending on the perturbation axis. When perturbing *prior history frames* in a history-conditioned encoder (`WindowedAdapter`), a **positive** ratio (`> 0`) confirms active temporal memory wiring, whereas `≈ 0` flags a broken memoryless encoder. Conversely, when perturbing *irrelevant distractor/nuisance channels* in `obs_t`, a **low** ratio (`≈ 0`) is desirable and measures distractor invariance.
3. **SAE Feature Probing Reliability Warning (Future `[sae]` Extra)**: Metrics such as Targeted Probe Perturbation (TPP) and Spurious Correlation Removal (SCR) from sparse-autoencoder evaluations can exhibit high variance and sensitivity to probe regularization, dictionary width, and feature absorption. When using future `[sae]` tooling, do not rely on TPP/SCR scores in isolation—corroborate findings with direct counterfactual rollouts (`wt.action`) and closed-loop horizon tests (`wt.horizon`).
4. **Domain-Specific Choice of `equiv_margin` in Equivalence Testing**: In `wt.stats.paired_bootstrap_diff(..., equiv_margin=...)`, the equivalence margin is **not** universal and must be pre-specified from domain-specific practical significance (e.g., tolerable physical state error or control regret). For a standard TOST equivalence test at 5% per-side significance, use a 90% confidence interval (`alpha=0.10`).

---

## License

MIT — see [LICENSE](LICENSE).
