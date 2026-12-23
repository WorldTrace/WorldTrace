# Contributing to WorldTrace

Thanks for helping improve **WorldTrace** (`https://github.com/WorldTrace/WorldTrace`)!

## Core Principles
1. **Minimal Core Dependencies**: Keep `[project.dependencies]` in `pyproject.toml` strictly limited to `torch`, `numpy`, `scipy`, and `matplotlib` (plus Python stdlib). Heavy or niche tooling belongs in optional extras (`[captum]`, `[sae]`, etc.) with lazy imports and actionable `ImportError` messages.
2. **CPU-First, GPU-Compatible**: Every core diagnostic and unit test must run deterministically on CPU while accepting GPU/mixed-precision (`fp16`/`bf16`) tensors cleanly. Hardware-specific GPU tests should be decorated with `@pytest.mark.gpu`.
3. **Scientific Honesty & Fault Sensitivity**: When adding a diagnostic, pair it with a canary fault-injection test in `tests/test_canaries.py` proving it detects the target failure mode rather than passing vacuously.
4. **Non-Mutating Visualization**: Every `wt.plot.*` helper must accept `ax=None`, return `(fig, ax)`, never call `plt.show()`, and never mutate global `matplotlib.rcParams`.

## Development Setup

```bash
git clone https://github.com/WorldTrace/WorldTrace.git
cd WorldTrace
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

## Running Checks Before Opening a Pull Request

```bash
# Unit, integration, canary, and edge-case tests
pytest -v

# Linting & formatting check
ruff check src tests examples

# Static type checking
mypy src/worldtrace

# Fast offline CPU canary scorecard (<5s)
python examples/local_real_weights_smoke.py --offline
```

If you also installed the optional `captum` extra (`pip install -e ".[dev,captum]"`):

```bash
pytest -v tests/test_captum_live.py
```

## Pull Request Guidelines
- Target `main` via a feature branch (`feat/...`, `fix/...`, `docs/...`); direct pushes to `main` are protected.
- Update `docs/adapters.md`, `llms.txt`, and `llms-full.txt` whenever public signatures, tensor shape contracts, or dataclass fields change.
- Never commit generated artifacts (`examples/outputs/`, `checkpoints/`, `*.db`, `*.pt`, `*.npz`, `*.mp4`, `*.gif`).
