# AGENTS.md — WorldTrace Engineering Guide for Coding Agents

Repository: `https://github.com/WorldTrace/WorldTrace`
Package: `worldtrace` (`src/worldtrace/`, PEP 561 typed via `py.typed`)

## Non-Negotiable Constraints
1. **Minimal Core Dependencies**: `[project.dependencies]` in `pyproject.toml` must ONLY contain `torch`, `numpy`, `scipy`, and `matplotlib` (plus Python stdlib). Never add `pandas`, `scikit-learn`, `wandb`, `tqdm`, `huggingface_hub`, or GPU-only packages to core dependencies.
2. **CPU-First, GPU-Compatible**: Default `pytest` must pass 100% offline on CPU. GPU-only tests must be marked `@pytest.mark.gpu` and skip cleanly when `not torch.cuda.is_available()`.
3. **No Global Plot Mutation**: Every `wt.plot.*` function must accept `ax=None`, return `(fig, ax)`, never call `plt.show()`, and scope `rcParams` inside `style_context()`.
4. **Functional Adapter State**: Adapters must return `(z, next_state)` instead of mutating `self.h` so parallel counterfactual rollouts remain isolated.
5. **No Silent NaNs**: Diagnostic functions must reject `NaN`/`Inf` with explicit `ValueError` messages naming the offending input.

## Local Verification Commands
```bash
# Run full offline test suite
pytest -v

# Lint and static type checking
ruff check src tests examples
mypy src/worldtrace

# Fast offline CPU canary scorecard (<5s)
python examples/local_real_weights_smoke.py --offline

# Inspect SQLite RunStore or causal trace JSON via CLI
worldtrace inspect-db examples/outputs/worldtrace_demo.db --json
worldtrace inspect-trace examples/outputs/failure_trace.json --json
```

## Key Shape & API Contracts (See `docs/shapes.md` & `llms-full.txt`)
- `adapter.rollout(obs_seq, actions)` expects **time-first** `obs_seq` (`dim 0 == T`) and returns `RolloutResult.latents` of shape `(T, ...)` (e.g., `(T, B, d)` when batched).
- `wt.geom.trajectory_geometry(z_traj)` expects `(T, d)` or `(B, T, d)` — transpose batched `(T, B, d)` rollouts via `.transpose(0, 1)`.
- For ViT/DiT 4D token tensors `(B, T, N_patches, D)`, pool tokens first (`z.mean(dim=-2)`) before `trajectory_geometry` or `wt.action.*`.
- Call `wt.describe_adapter(model)` to verify `has_probe`, `is_differentiable`, `encode_takes_state`, and `step_takes_state` before running diagnostics.
- `fit_probe(..., reset_parameters=True)` deterministically re-initializes probes under `seed`; pass `reset_parameters=False` when warm-starting an already trained probe.

## Git Hygiene
- Do not commit `.venv/`, `.venv-video/`, `examples/outputs/`, `checkpoints/`, `promo_video/`, `*.db*`, `*.pt`, `*.npz`, `*.mp4`, or `*.gif`.
- Keep changes on feature branches; `main` is PR-protected.
