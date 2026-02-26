# SNN-Accelerator

A custom hardware accelerator that implements Adaptive-LIF sub-100 mV mixed-signal neurons for ultra-low-power spiking neural network inference and on-chip learning, achieving millisecond latency while staying under 5 W.

---

## Features

- Adaptive-LIF sub-100 mV mixed-signal neuron core built in 65 nm FD-SOI, operating at ≤0.5 mW per neuron
- Hierarchical spike-train memory and ISA optimized for sparse event-driven processing
- Integrated STDP learning engine with on-chip weight updates for neuromorphic workloads
- ML/Model capability: supports SNN inference and plasticity for neuromorphic applications

## Architecture

The accelerator consists of four main blocks that cooperate in a pipeline:

1. **Spike Input Interface** - receives event packets from external peripherals or a host CPU.
2. **Routing Layer** - directs incoming spikes to the appropriate neuron clusters using a lightweight arbiter.
3. **Neuron Array** - a 2-D grid of Adaptive-LIF cells that perform leaky integration, threshold adaptation, and refractory timing.
4. **Memory & ISA Engine** - stores spike trains, weights, and learning rules; executes the custom ISA that schedules spike propagation and learning steps.

```
+-------------------+   +-------------------+   +-------------------+
|  Spike Input IF   |-->|  Routing Layer    |-->|  Neuron Array     |
+-------------------+   +-------------------+   +-------------------+
                                            |
                                            v
                                      +-------------------+
                                      |  Memory & ISA     |
                                      +-------------------+
```

## Installation

git clone https://github.com/ai-hardware/snn-accelerator.git
cd snn-accelerator
pip install -r requirements.txt

## Usage

### Python API

```python
from accelerator import SNNAccelerator

# Create an accelerator instance with default configuration
accel = SNNAccelerator()

# Run inference on a spike tensor using a pre-trained SNN model
output = accel.run(spike_tensor, model_path="models/mnist_spiking.onnx")
print("Latency:", output.latency, "ms")
```

## File Overview

| File | Description |
|------|-------------|
| `main.py` | Entry point that initializes the hardware model and provides high-level API functions |
| `README.md` | This documentation file |
| `requirements.txt` | Lists Python dependencies (e.g., numpy, matplotlib) |
| `neuron.py` | Implements the Adaptive-LIF neuron model and its analog behavior |
| `memory.py` | Manages spike buffers, weight storage, and memory hierarchy |
| `routing.py` | Implements the spike routing arbiter and distribution logic |
| `config.py` | Holds compile-time constants and default parameter values |

## Models

| Model / Component | Purpose |
|-------------------|---------|
| `AL-LIF Neuron` | Hybrid analog leaky integrator with adaptive threshold and stochastic refractory timer |
| `STDP Engine` | On-chip spike-timing-dependent plasticity learning module |
| `Spike Memory Manager` | Buffers incoming spikes and supplies them to the neuron array in event order |

## Configuration

No external configuration required; all parameters are set at compile time and can be overridden via command-line arguments.

## Limitations

- The current prototype targets 65 nm FD-SOI and cannot be directly ported to bulk CMOS without redesign.
- On-chip learning is limited to unsupervised STDP; supervised gradient-based updates are not yet supported.

## License

MIT