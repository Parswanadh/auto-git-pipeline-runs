# DragonHatch

DragonHatch is a self-evolving transformer that starts as a tiny seed model and grows layer-by-layer by rewarding prediction surprise, illustrating how an AI architecture can bootstrap its own complexity.

---

## Features

- Surprise-driven adaptive layer expansion (SDALE)
- Recursive self-distillation for bootstrapped learning
- Deterministic growth scheduler with bounded final size
- Toy-sequence demo showing growth from 1-layer to 6-layer

## Architecture

The system consists of a **seed transformer**, a **surprise metric** that combines error, information gain, and complexity penalty, a **growth scheduler** that decides when and how to add layers, a **training loop** that runs self-distillation, and a **demo** that visualizes the growth process. Data flows from the seed model through the surprise calculator, into the scheduler, which updates the model architecture, while the loop repeatedly trains and evaluates until the target size is reached.

```
[Seed Model] → Surprise Metric → Growth Scheduler → Model Update → Training Loop → Demo
```

## Installation

git clone https://github.com/yourname/DragonHatch.git  
cd DragonHatch  
pip install -r requirements.txt

## Usage

### Python API

```python
from dragon_core import DragonHatch

# Initialize the seed model
dragon = DragonHatch(initial_layers=1)

# Run a short training session
dragon.train(num_steps=100, sequence="010101")

# Observe the final architecture
print(dragon.model_summary())
```

## File Overview

| File | Description |
|------|-------------|
| `dragon_core.py` | Implements the core DragonHatch class, managing model state and growth logic |
| `growth_scheduler.py` | Contains the surprise-driven scheduler that adds or expands transformer layers |
| `train_loop.py` | Handles the self-distillation training loop and surprise calculation |
| `demo.py` | Visualizes the growth process and prints architecture summaries |
| `main.py` | Entry point that parses arguments and launches the demo |
| `requirements.txt` | Lists Python dependencies for the project |
| `README.md` | This documentation file |

## Models

| Model / Component | Purpose |
|-------------------|---------|
| `SeedTransformer` | The initial tiny transformer that seeds the self-evolution process |

## Configuration

No external configuration is required; all settings are hard-coded for the toy demonstration.

## Limitations

- The current implementation only works on fixed-length toy sequences; extending to variable-length data remains future work.  
- Growth decisions are deterministic but rely on hand-crafted thresholds; adaptive threshold tuning could improve robustness.

## License

MIT