# WorldTrace

[![CI](https://github.com/WorldTrace/WorldTrace/actions/workflows/ci.yml/badge.svg)](https://github.com/WorldTrace/WorldTrace/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/worldtrace.svg)](https://pypi.org/project/worldtrace/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**WorldTrace** is an open-source, plug-and-play, matplotlib-style PyTorch toolkit for explainable AI (XAI) and mechanistic diagnostics of world models and Joint-Embedding Predictive Architectures (JEPAs).

It brings together representation geometry and collapse diagnostics, action sensitivity and subspace alignment, multi-horizon rollout and outage-recovery stress tests, physics-residual probing, hierarchical bootstrap statistics, local SQLite WAL experiment logging, AgentTrace-style causal failure attribution, and publication-ready plotting with minimal dependencies (`torch`, `numpy`, `scipy`, `matplotlib`).

---

## Installation

Requires Python `>=3.10`. Fully PEP 561 typed (`py.typed`).

```bash
# Install from PyPI
pip install worldtrace

# Or install the latest development version from GitHub
pip install git+https://github.com/WorldTrace/WorldTrace.git

# Or editable developer install
git clone https://github.com/WorldTrace/WorldTrace.git
cd WorldTrace
pip install -e ".[dev]"
```

### Optional Extras

| Extra | Command | Purpose |
| :--- | :--- | :--- |
| `dev` | `pip install -e ".[dev]"` | Tests, linting, and static typing (`pytest>=8.0`, `ruff>=0.6`, `mypy>=1.11`). |
| `captum` | `pip install -e ".[captum]"` | Feature attribution hooks (`wt.probe.attribute_with_captum`). |
| `sae` | `pip install -e ".[sae]"` | Placeholder extra reserved for future optional SAE / JEPA-SAE tooling. |

---

## The 10-Line Adapter Contract

Wrap any PyTorch world model or JEPA with `wt.wrap_adapter(...)`. Stateless 2- or 3-method models (`encode(obs)`, `step(z, action)`, optional `probe(z)`), stateful recurrent models returning `(z, state)`, multimodal `Mapping[str, Tensor | None]` observations, action-free models (`action=None`), and non-differentiable models (`is_differentiable=False`) all work out of the box:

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
print(adapter.describe())              # Inspect detected capabilities
rollout = adapter.rollout(obs_seq, actions)
er = wt.geom.effective_rank(rollout.latents)
```

- **Adapting real architectures (Dreamer/RSSM, V-JEPA patch tokens, multimodal sensor dicts, non-differentiable simulators/MPC)**: see [docs/adapters.md](docs/adapters.md).
- **Exact tensor shape contracts & troubleshooting FAQ**: see [docs/shapes.md](docs/shapes.md).
  - Quick rule: `adapter.rollout(obs_seq, actions)` expects **time-first** `obs_seq` (`dim 0 == T`) and returns `(T, d)` or `(T, B, d)`; transpose batched rollouts via `.transpose(0, 1)` before `wt.geom.trajectory_geometry`, and pool 4D ViT patch tokens `(B, T, N_patches, D)` via `.mean(dim=-2)` before trajectory/action diagnostics.

---

## Quickstart & Examples

### 1. Damped Driven Pendulum (JEPA vs. Baseline, `<15s` CPU)

```bash
python examples/pendulum_jepa_vs_baseline.py
```

Produces:
- `examples/outputs/worldtrace_demo.db` — SQLite WAL store (`runs`, `metrics`, `artifacts`, `traces`).
- `examples/outputs/failure_trace.json` — AgentTrace-style causal rollout graph and backward-BFS root-cause attribution JSON.
- `examples/outputs/figures/` — Publication-ready `.pdf`, `.svg`, and `.png` figures (Okabe–Ito palette, Type 42 PDF fonts).

### 2. Local CPU Fault-Injection Scorecard & Tiny Checkpoint Inspector (`<5s` CPU)

```bash
python examples/local_real_weights_smoke.py --offline
python examples/local_real_weights_smoke.py --skyjepa            # opt-in MIT checkpoint inspection (~72 KB)
```

### 3. Vision-JEPA & Kaggle GPU / Real Open-Weight Validation

```bash
# 32x32 RGB Vision-JEPA end-to-end evaluation (auto-selects CUDA GPU on Kaggle or CPU locally)
python examples/real_world_model_eval.py --mode vision-jepa --device auto

# Opt-in inspection of a downloaded quentinll/lewm-pusht checkpoint
hf download quentinll/lewm-pusht --local-dir checkpoints/lewm-pusht
python examples/real_world_model_eval.py --mode lewm-pusht --checkpoint checkpoints/lewm-pusht --device auto
```

For a ready-to-paste 3-cell **Kaggle GPU (T4 / P100)** notebook running `@pytest.mark.gpu` CUDA tests, mixed-precision `fp16`/`bf16` Vision-JEPA diagnostics, and `quentinll/lewm-pusht`, see [docs/kaggle_gpu_guide.md](docs/kaggle_gpu_guide.md).

---

## AI Coding Agent Support

WorldTrace is designed to work cleanly with AI coding agents (Antigravity, Claude Code, Cursor, Codex, Copilot):
- **[llms.txt](llms.txt)** & **[llms-full.txt](llms-full.txt)** — Token-efficient SDK sitemap and complete machine-readable API + shape reference.
- **[AGENTS.md](AGENTS.md)** — Repository conventions, shape invariants, and verification commands.
- **[skills/worldtrace/SKILL.md](skills/worldtrace/SKILL.md)** — Portable Agent Skill users can drop into `.agents/skills/worldtrace/` (or `.claude/skills/worldtrace/`) in their own projects.
- **Introspection & `--json` CLI** — Verify adapters in one call via `wt.describe_adapter(model)` and inspect runs/traces directly from shell tools:
  ```bash
  worldtrace inspect-db examples/outputs/worldtrace_demo.db --all-metrics --json
  worldtrace compare examples/outputs/worldtrace_demo.db <run_a> <run_b> --json
  worldtrace inspect-trace examples/outputs/failure_trace.json --top-k 5 --json
  ```

---

## Diagnostic Modules

| Module | Purpose | Key Functions / Classes |
| :--- | :--- | :--- |
| `wt.adapter` | Unified world-model interface & rollouts | `WorldModelAdapter`, `wrap_adapter`, `describe_adapter`, `WindowedAdapter`, `CallableAdapter`, `RolloutResult` |
| `wt.geom` | Representation geometry, collapse & OOD drift | `effective_rank`, `channel_informativeness`, `alpha_req`, `sparsity_stats`, `sigreg_epps_pulley`, `sliced_quantile_distance`, `trajectory_geometry`, `latent_drift_ood`, `context_sensitivity_ratio`, `loop_closure_drift` |
| `wt.action` | Action sensitivity, Jacobians & controllability | `action_rank_empirical`, `counterfactual_action_margin`, `divergence_heatmap`, `local_jacobians`, `batch_local_jacobians`, `subspace_alignment` (`RCF`, `OCF`, `ROF`) |
| `wt.horizon` | Multi-step rollout, handoff, outage & OL/CL mismatch | `hybrid_handoff_sweep`, `outage_recovery_sweep`, `receding_horizon_sweep`, `compounding_error_ratio`, `objective_mismatch_report` |
| `wt.probe` | Probing, physics-residual decomposition & event timing | `LinearProbe`, `MLPProbe`, `PhysicsResidualProbe`, `fit_probe`, `residual_decomposition`, `event_timing_alignment`, `attribute_with_captum` |
| `wt.stats` | Clustered bootstrap CIs & TOST equivalence | `hierarchical_bootstrap_ci`, `paired_bootstrap_diff`, `open_closed_loop_metrics` |
| `wt.store` | Local-first SQLite WAL experiment store | `RunStore` (`start_run`, `log_metric`, `log_metrics_dict`, `register_artifact`, `save_trace`, `query_metrics`, `compare_runs`, `export_run_json`) |
| `wt.trace` | Causal rollout DAG & root-cause attribution | `build_rollout_trace`, `export_trace_json` |
| `wt.plot` | NeurIPS/ICWM publication-ready matplotlib helpers | `style_context`, `PALETTE`, `save_fig`, `metric_bars`, `trajectory_geometry`, `eigen_spectrum`, `sigreg_comparison`, `action_divergence_heatmap`, `subspace_alignment_bars`, `hybrid_handoff_curve`, `outage_recovery_curve`, `ol_vs_cl_scatter`, `residual_saturation` |
| `wt.cli` | Zero-dependency JSON CLI | `worldtrace inspect-db`, `worldtrace compare`, `worldtrace inspect-trace` |

---

## Methodological Caveats

1. **RankMe / Effective Rank Sample-Size Bias (`N < 10 * d`)**: Spectral entropy estimators such as RankMe (`wt.geom.effective_rank`) can be biased downward when the number of samples `N` is small relative to latent dimension `d`. WorldTrace automatically raises a `small_sample_warning` flag whenever `N < 10 * d`; always pair `effective_rank` with `sparsity_stats` (so sparse non-negative latents are not mistaken for dimensional collapse) and `sigreg_epps_pulley`.
2. **Directional Interpretation of `context_sensitivity_ratio`**: `D_ctx / D_adj` has opposite desired directions depending on the perturbation axis. When perturbing *prior history frames* in a history-conditioned encoder (`WindowedAdapter`), a **positive** ratio (`> 0`) confirms active temporal memory wiring, whereas `≈ 0` flags a broken memoryless encoder. Conversely, when perturbing *irrelevant distractor/nuisance channels* in `obs_t`, a **low** ratio (`≈ 0`) is desirable and measures distractor invariance.
3. **SAE Feature Probing Reliability Warning (Future `[sae]` Extra)**: Metrics such as Targeted Probe Perturbation (TPP) and Spurious Correlation Removal (SCR) from sparse-autoencoder evaluations can exhibit high variance and sensitivity to probe regularization, dictionary width, and feature absorption. When using future `[sae]` tooling, do not rely on TPP/SCR scores in isolation—corroborate findings with direct counterfactual rollouts (`wt.action`) and closed-loop horizon tests (`wt.horizon`).
4. **Domain-Specific Choice of `equiv_margin` in Equivalence Testing**: In `wt.stats.paired_bootstrap_diff(..., equiv_margin=...)`, the equivalence margin is **not** universal and must be pre-specified from domain-specific practical significance (e.g., tolerable physical state error or control regret). For a standard TOST equivalence test at 5% per-side significance, use a 90% confidence interval (`alpha=0.10`).

---

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md). Licensed under MIT — see [LICENSE](LICENSE).
