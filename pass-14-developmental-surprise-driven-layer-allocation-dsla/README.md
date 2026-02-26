# BabyDragon

BabyDragon is a minimal transformer seed that bootstraps itself through recursive self-distillation, dynamically expands its architecture based on surprise, and evolves richer internal representations while training on a toy sequential task.

---

## Features

- Recursive self-distillation that refines weights without external supervision  
- Surprise-driven layer allocation that adds modules only when marginal gain justifies cost  
- Milestone-aware growth scheduler that respects FLOP budgets and convergence guarantees  
- Toy sequence task demonstration showing growth from 1-layer to 6-layer  
- Tiny transformer core that can scale to larger configurations  

## Architecture

The system consists of a seed transformer model, a surprise metric estimator, a controller that decides when to insert layers, and a self-distillation loop that provides internal reward signals. During training, the controller evaluates prediction surprise on a mini-batch, compares it to a cost-adjusted threshold, and, if the gain outweighs the FLOP expense, inserts a new layer. Simultaneously, the model distills its own outputs to sharpen representations. This cycle repeats until a predefined milestone is reached, producing a fully grown architecture.

```
seed model ──► surprise estimator ──► controller ──► layer growth ──► self-distillation ──► updated seed model
```

## Installation

```bash
git clone https://github.com/yourname/babydragon
cd babydragon
pip install -r requirements.txt
```

## Usage

### Python API

```python
from babydragon import SeedModel, SurpriseController

model = SeedModel(initial_layers=1)
controller = SurpriseController(model)

for step in range(100):
    controller.train_step()
    if controller.should_grow():
        controller.grow_layer()
```

## File Overview

| File | Description |
|------|-------------|
| `model.py` | Defines the `SeedModel` class, encapsulating the core transformer and methods for weight updates and layer insertion. |
| `controller.py` | Implements `SurpriseController`, handling surprise calculation, growth decision logic, and milestone tracking. |
| `surprise.py` | Provides the surprise metric estimator that quantifies prediction error relative to a cost-adjusted threshold. |
| `main.py` | Orchestrates the training loop, ties together model, controller, and data loading for the toy sequence task. |
| `requirements.txt` | Lists Python dependencies (e.g., `torch`, `numpy`, `transformers`). |
| `README.md` | This documentation file, describing the project, its components, and how to run it. |

## Models

| Model / Component | Purpose |
|-------------------|---------|
| `SeedModel` | The initial tiny transformer that undergoes self-evolution; stores parameters and supports dynamic layer addition. |
| `SurpriseController` | Evaluates surprise, decides when to grow layers, and manages the self-distillation reward signal. |

## Configuration

No external configuration files are required; all settings are hard-coded within the source for simplicity.

## Limitations

- Currently limited to synthetic toy sequences; real-world datasets may require additional preprocessing.  
- Growth decisions are based on a fixed surprise-to-FLOP ratio; adaptive thresholds could improve robustness.  

## License

MIT