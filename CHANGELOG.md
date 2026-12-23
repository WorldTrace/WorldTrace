# Changelog

All notable changes to **WorldTrace** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-23

### Added
- **Core Package (`src/worldtrace/`, PEP 561 typed via `py.typed`)**:
  - `wt.adapter`: `WorldModelAdapter` Protocol, signature-caching `wrap_adapter`, `describe_adapter`, `WindowedAdapter`, `CallableAdapter`, and `RolloutResult` (stateless, stateful `(z, state)`, multimodal dict `obs` with `None`/masks, `action=None`, and `is_differentiable=False`).
  - `wt.geom`: `effective_rank` (RankMe + `N < 10d` warning), `channel_informativeness`, `alpha_req`, `sparsity_stats`, `sigreg_epps_pulley` (`EP` and sample-size-invariant `EP/B`), `sliced_quantile_distance`, `trajectory_geometry` (Kahan `2*atan2` turning angles + speed-invariant `d`-D normal curvature), `latent_drift_ood`, `context_sensitivity_ratio`, and `loop_closure_drift`.
  - `wt.action`: `action_rank_empirical`, `counterfactual_action_margin`, `divergence_heatmap`, `local_jacobians` (autograd + auto-scaled central FD fallback for non-differentiable and `fp16`/`bf16` models), `batch_local_jacobians`, and `subspace_alignment` (`RCF`, `OCF`, `ROF`).
  - `wt.horizon`: `hybrid_handoff_sweep`, `outage_recovery_sweep`, `receding_horizon_sweep`, `compounding_error_ratio`, and `objective_mismatch_report`.
  - `wt.probe`: `LinearProbe`, `MLPProbe`, `PhysicsResidualProbe`, deterministic `fit_probe` (CPU default + optional CUDA device), `residual_decomposition`, `event_timing_alignment`, and lazy-imported `attribute_with_captum` (`worldtrace[captum]`).
  - `wt.stats`: `hierarchical_bootstrap_ci`, `paired_bootstrap_diff` (with TOST equivalence verdict), and `open_closed_loop_metrics`.
  - `wt.store`: Local-first SQLite WAL `RunStore` (`runs`, `metrics`, `artifacts`, `traces`) with `busy_timeout=5000` and clean `PRAGMA wal_checkpoint(TRUNCATE)` on close.
  - `wt.trace`: AgentTrace-style directed rollout causal graph and backward-BFS root-cause attribution JSON exporter.
  - `wt.plot`: Non-mutating NeurIPS/ICWM `style_context()` (Okabe–Ito palette, Type 42 PDF fonts, editable SVG text), 10 `wt.plot.*` helpers returning `(fig, ax)`, and `save_fig`.
  - `wt.cli`: Zero-dependency `worldtrace` CLI (`inspect-db`, `compare`, `inspect-trace`, all supporting `--json`).
- **Examples & Benchmarks**:
  - `examples/pendulum_jepa_vs_baseline.py` (CPU damped driven pendulum JEPA vs. Baseline demo + stateful GRU & `WindowedAdapter`).
  - `examples/local_real_weights_smoke.py` (offline fault-injection scorecard + opt-in MIT `edgarmoreau/skyjepa-20k` schema inspector).
  - `examples/real_world_model_eval.py` (32×32 RGB Vision-JEPA CPU/CUDA `fp16` runner + opt-in `quentinll/lewm-pusht` inspector).
- **Documentation, AI-Agent Support & CI**:
  - `docs/shapes.md`, `docs/adapters.md` (with executable CI tests), `docs/kaggle_gpu_guide.md`, `CONTRIBUTING.md`.
  - `llms.txt`, `llms-full.txt`, `AGENTS.md`, and portable user skill `skills/worldtrace/SKILL.md`.
  - GitHub Actions CI matrix (Ubuntu/Windows/macOS × Python 3.10–3.13, Ruff, Mypy, live `[captum]`) and PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`).
  - 68 unit, integration, fault-injection canary, vision/ViT, mixed-precision/CUDA, live Captum, multi-process SQLite WAL, doc-recipe, and CLI tests.
