# HatchNet

HatchNet is an open-source framework that implements a dynamic depth-gated transformer which self-expands its architecture at inference time, mirroring the biological process of a dragon hatching, and it compresses learned knowledge back into a compact seed model.

---

## Features

- Dynamic depth expansion triggered by per-token uncertainty
- Probabilistic FLOP budgeting that respects a predefined compute budget
- Progressive self-distillation that compresses the expanded model back into the seed
- Few-shot adaptability with lower total FLOPs on simple inputs compared to static transformers
- Sparse, hardware-friendly execution schedule for efficient inference

## Architecture

The system consists of a small seed transformer backbone, an uncertainty estimator that scores each token, a gating module that activates additional transformer layers based on the estimated uncertainty, and a budget controller that enforces a probabilistic FLOP budget. After inference, a self-distillation routine distills the knowledge of the expanded model back into the seed, allowing the next run to start from a more compact model. The overall data flow can be summarized as:

```
Input → Seed Transformer → Uncertainty Estimator → Gating Module → (Depth Expansion?) → Output
                                   ↘ Budget Controller ↔ FLOP Budget Layer
                                   ↘ Self-Distillation Loop (seed update)
```

## Installation

git clone https://github.com/yourname/hatchnet
cd hatchnet
pip install -r requirements.txt

## Usage

### Python API

```python
from hatchnet.models import HatchNet

# Load a pre-trained seed model
model = HatchNet(seed_path="models/seed.pt")

# Generate text with dynamic depth gating
output = model.generate("Explain quantum entanglement in one sentence:", max_new_tokens=10)
print(output)
```

## File Overview

| File | Description |
|------|-------------|
| `main.py` | Entry point that loads configuration, initializes the seed model, and runs the inference pipeline. |
| `dynamic_depth_gating_transformer.py` | Implements the core transformer with dynamic depth gating and expansion logic. |
| `uncertainty_estimator.py` | Computes per-token uncertainty scores used to trigger depth expansion. |
| `gating_module.py` | Defines the sparse gating mechanism that activates additional transformer layers. |
| `budget_controller.py` | Manages the probabilistic FLOP budget and decides whether to expand depth. |
| `README.md` | This documentation file. |
| `requirements.txt` | Lists Python dependencies required to run the project. |

## Models

| Model / Component | Purpose |
|-------------------|---------|
| `HatchNet` | The main class that wraps the seed transformer, uncertainty estimator, gating module, and budget controller for end-to-end inference and self-distillation. |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_EXPANDED_DEPTH` | `4` | Maximum number of transformer layers that can be activated during expansion. |
| `UNCERTAINTY_THRESHOLD` | `0.45` | Score above which a token triggers depth expansion. |
| `FLOP_BUDGET_PER_TOKEN` | `1200` | Expected FLOPs allowed per generated token before budgeting adjusts expansion. |
| `SEED_PATH` | `"models/seed.pt"` | Filesystem path to the compressed seed model. |

Copy `.env.example` to `.env` and fill in your values.

## Limitations

- The current implementation only supports autoregressive text generation; other modalities require additional wrappers.
- Depth expansion is constrained by a hard maximum; very complex tasks may still exceed the FLOP budget.
- Self-distillation is performed offline; real-time distillation would need further engineering.

## License
## License