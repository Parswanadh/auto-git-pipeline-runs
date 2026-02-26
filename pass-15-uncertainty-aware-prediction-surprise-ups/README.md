# BabyDragon

BabyDragon is an open-source AI architecture that learns by growing like a dragon egg, starting from a tiny transformer seed and self-evolving through recursive self-distillation, dynamic layer addition, and surprise-driven reward signals.

---

## Features

- Recursive self-distillation that refines the seed model iteratively.  
- Dynamic layer-growth controller that adds layers based on surprise signals.  
- Surprise-aware Prediction Surprise (UPS) reward that drives self-evolution.  
- Toy sequence prediction capability on synthetic string tasks.  
- Local REST API for spawning, monitoring, and controlling dragon growth.

## Architecture

The system consists of a seed transformer, a surprise module that computes token-level entropy and representation novelty, a growth controller that decides when and how many layers to add, and a trainer that ties everything together. Data flows from the input sequence through the seed model, into the surprise calculator, then to the growth scheduler which may expand the model, while the trainer updates parameters using the surprise reward. This loop repeats until the model reaches the configured maximum depth.

```
Input → SeedModel → SurpriseModule → GrowthController → Trainer → Output
```

## Installation

git clone https://github.com/yourusername/babydragon.git
cd babydragon
pip install -r requirements.txt

## Usage

### Python API

```python
from babydragon import BabyDragon
dragon = BabyDragon()
dragon.train_step("abc")
print(dragon.layers)
```

### API

```bash
# Start server
python main.py

# Example request
curl -X POST http://localhost:8000/grow -H 'Content-Type: application/json' -d '{"seed": "abc"}'
```

## File Overview

| File | Description |
|------|-------------|
| `config.py` | Holds all hyper-parameters and configuration constants used by the project. |
| `model.py` | Defines the seed transformer and the dynamic layer-addition module. |
| `surprise.py` | Implements the Uncertainty-aware Prediction Surprise (UPS) metric. |
| `growth.py` | Contains the layer-growth controller and scheduler. |
| `reward.py` | Computes the surprise-based reward signal for training. |
| `utils.py` | Provides helper functions for data utilities and logging. |
| `trainer.py` | Orchestrates the training loop and integrates surprise and growth. |
| `main.py` | Entry point that launches the REST server and handles API requests. |
| `requirements.txt` | Lists Python dependencies for the project. |
| `README.md` | This documentation file. |

## Models

| Model / Component | Purpose |
|-------------------|---------|
| `BabyDragonModel` | The core transformer that grows layers and updates representations. |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_LAYERS` | `6` | Upper bound on the number of layers the dragon may add. |
| `SURPRISE_COEFF` | `0.5` | Weight of the surprise reward in the total loss. |
| `DISTILLATION_STEPS` | `5` | Number of self-distillation passes per growth cycle. |
| `LEARNING_RATE` | `1e-4` | Optimizer step size for all model parameters. |

## Limitations

- Currently only works on synthetic sequence tasks; real-world data requires additional preprocessing.  
- Growth is stochastic; different random seeds can lead to varying final layer counts.

## License

MIT