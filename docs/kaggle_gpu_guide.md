# Running WorldTrace on Kaggle GPU (T4 / P100)

WorldTrace runs 100% on CPU for local development and scales seamlessly to **Kaggle GPU notebooks** for CUDA, `fp16`/`bf16` mixed-precision validation, and large vision world models (`quentinll/lewm-pusht`, V-JEPA, Dreamer).

Enable **Settings → Accelerator → GPU T4 x2 (or P100)** and **Internet → On** in your Kaggle notebook, then run these three cells.

---

## Cell 1 — Install WorldTrace & Run Full Suite (Including CUDA `@pytest.mark.gpu` + Live Captum)

```python
!git clone https://github.com/WorldTrace/WorldTrace.git
%cd WorldTrace
!pip install -q -e ".[dev,captum]"

# Verify GPU detection and run the full test suite (CUDA tests auto-enable on Kaggle!)
!python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
!pytest -v
```

---

## Cell 2 — End-to-End Pixel-to-Latent Vision-JEPA Evaluation on Kaggle GPU (`bf16` / `fp16`)

```python
# Train + diagnose a 32x32 RGB Vision-JEPA on CUDA with automatic mixed precision
!python examples/real_world_model_eval.py --mode vision-jepa --device cuda --amp fp16 --steps 200

# Inspect the persisted SQLite WAL store & causal trace using the structured JSON CLI
!worldtrace inspect-db examples/outputs/vision_jepa_eval.db --all-metrics --json
!worldtrace inspect-trace examples/outputs/vision_jepa_trace.json --top-k 5 --json
```

---

## Cell 3 — Optional: Wrap a Real Open-Weight `quentinll/lewm-pusht` Checkpoint on Kaggle GPU

```python
# 1. Fetch official LeWM codebase & Push-T checkpoint into gitignored checkpoints/
!pip install -q huggingface_hub
!hf download quentinll/lewm-pusht --local-dir checkpoints/lewm-pusht

# 2. Inspect checkpoint parameter schema safely (weights_only=True)
!python examples/real_world_model_eval.py --mode lewm-pusht --checkpoint checkpoints/lewm-pusht --device cuda
```

Once `stable-worldmodel` (`github.com/lucas-maes/le-wm`) is installed and your `lewm_model` is loaded in `.eval()` mode, wrap it in 10 lines:

```python
import torch
import worldtrace as wt

class LeWMAdapter:
    def __init__(self, lewm_model):
        self.model = lewm_model.eval()

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.unsqueeze(0) if obs.ndim == 3 else obs
        z = self.model.encoder(x)
        return z[0] if obs.ndim == 3 else z

    def step(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        z_in = z.unsqueeze(0) if z.ndim == 1 else z
        a_in = None if action is None else (action.unsqueeze(0) if action.ndim == 1 else action)
        z_next = self.model.predictor(z_in, a_in)
        return z_next[0] if z.ndim == 1 else z_next

adapter = wt.wrap_adapter(LeWMAdapter(lewm_model))
print(adapter.describe())
```
