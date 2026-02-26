# Baby Dragon AI

A tiny transformer that bootstraps itself through recursive self-distillation, expands layers when prediction surprise exceeds a threshold, and learns richer internal representations over time.

---

## Features

- Recursive self-distillation for model bootstrapping  
- Dynamic layer expansion driven by a surprise-based growth controller  
- Intrinsic reward based on token-level prediction surprise  
- Demonstrates growth from 1 to 6 layers on a toy sequence task  
- Core ML capability: adaptive transformer architecture  

## Architecture

The system consists of four main components: a seed transformer model, a surprise estimator that computes token-level uncertainty, a growth controller that decides when and how many layers to add, and a trainer that orchestrates self-distillation and growth scheduling. Data flows from the toy sequence through the model, the surprise estimator evaluates prediction error, the growth controller checks the surprise against a learned threshold, and if exceeded, the growth controller triggers the addition of a new layer. The expanded model then undergoes another distillation pass, repeating the cycle until the maximum layer count is reached.

```
Input → Model → Prediction → Surprise Estimator → (if surprise > threshold) → Growth Controller → Add Layer → Retrain → ...
```

## Installation

git clone https://github.com/babydragon/baby-dragon
cd baby-dragon
pip install -r requirements.txt

## Usage

### Python API

```python
from baby_dragon.main import BabyDragon
model = BabyDragon(initial_layers=1, max_layers=6)
model.train_on_sequence("abcde", epochs=100)
print(f"Final layers: {model.layers}")
```

## File Overview

| File | Description |
|------|-------------|
| `baby_dragon/model.py` | Defines the `BabyDragonModel` class, a tiny transformer that can dynamically add layers during training. |
| `baby_dragon/surprise_estimator.py` | Computes token-level surprise using cross-entropy uncertainty as an intrinsic reward signal. |
| `baby_dragon/growth_controller.py` | Controls layer addition based on surprise thresholds, ensuring growth only when predictive uncertainty is high. |
| `baby_dragon/trainer.py` | Manages the training loop, self-distillation steps, and coordination of growth events. |
| `baby_dragon/main.py` | Entry point that parses arguments, builds the model, runs the demo, and visualizes layer growth. |
| `requirements.txt` | Lists Python dependencies such as torch, numpy, and tqdm. |
| `README.md` | This documentation file describing the project, installation, usage, and architecture. |
| `main.py` | Top-level script that imports `BabyDragon` from `baby_dragon.main` and runs the demo. |

## Models

| Model / Component | Purpose |
|-------------------|---------|
| `BabyDragonModel` | Core transformer that undergoes self-distillation and dynamic layer growth. |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_LAYERS` | `6` | Maximum allowable layers for the dragon. |
| `INITIAL_LAYERS` | `1` | Starting number of layers for the seed model. |
| `SURPRISE_THRESHOLD` | `0.5` | Prediction surprise threshold that triggers layer addition. |

Copy `.env.example` to `.env` and fill in your values.

## Limitations

- The current implementation only works on fixed-length toy sequences and may not scale to large vocabularies.  
- Growth decisions are based on a simple surprise threshold; more sophisticated criteria could improve stability.  

## License
MIT