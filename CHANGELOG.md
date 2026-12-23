# Changelog

All notable changes to **WorldTrace** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- PEP 561 inline typing marker (`src/worldtrace/py.typed`), Ruff + Mypy tooling, and GitHub Actions CI matrix across Linux, Windows, and macOS (Python 3.10–3.13 + live `[captum]` job).
- High-dimensional vision `(T, C, H, W)` / `(T, B, C, H, W)` and ViT/DiT token `(T, B, N_patches, D)` test coverage, full batched `(T, B, d)` sweep coverage, mixed-precision (`fp16`/`bf16`) + `@pytest.mark.gpu` CUDA tests, live `captum` attribution tests, `NaN`/`Inf` & `T=1` boundary tests, and multi-process SQLite WAL concurrency tests.
- Executable real-architecture adapter recipes (`docs/adapters.md` + `tests/test_doc_recipes.py`) and explicit tensor shape contract documentation (`docs/shapes.md`).
- AI-agent-friendly SDK layer: `llms.txt`, `llms-full.txt`, `AGENTS.md`, portable user skill `skills/worldtrace/SKILL.md`, `adapter.describe()` / `wt.describe_adapter()`, and zero-dependency `worldtrace` JSON CLI (`inspect-db`, `compare`, `inspect-trace`).
- Real open-weight & Kaggle GPU validation runner (`examples/real_world_model_eval.py`) targeting public open-code checkpoints (`--device auto`).
- Community documentation (`CONTRIBUTING.md`, `CHANGELOG.md`) and unified `https://github.com/WorldTrace/WorldTrace` repository URLs.

### Fixed
- `wt.store.RunStore` now sets `timeout=30.0`, `PRAGMA busy_timeout=5000`, and flushes WAL frames with `PRAGMA wal_checkpoint(TRUNCATE)` on `close()` for lock-free Windows and multi-process reliability.
- `wt.action.local_jacobians` and `wt.probe.fit_probe` hardened for `fp16`/`bf16` mixed precision and explicit device targeting (`fit_probe(..., device=...)`).
- `wt.geom.effective_rank` and spectral/trajectory diagnostics guard `NaN`/`Inf` inputs with explicit, actionable `ValueError` diagnostics.

## [0.1.0] - 2026-12-22

### Added
- Initial **WorldTrace v0.1** core package (`src/worldtrace/`): `adapter`, `geom`, `action`, `horizon`, `probe`, `stats`, `store`, `trace`, and `plot`.
- Damped driven pendulum JEPA vs. Baseline CPU demo (`examples/pendulum_jepa_vs_baseline.py`) and local CPU canary suite (`tests/test_canaries.py`, `examples/local_real_weights_smoke.py`).
- Kahan `2 * atan2` turning-angle precision fix in `wt.geom.trajectory_geometry` and deterministic seeded parameter reset in `wt.probe.fit_probe`.
