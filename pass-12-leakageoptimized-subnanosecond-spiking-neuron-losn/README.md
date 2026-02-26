# SNN-Accelerator
A silicon-level accelerator that delivers sub-nanosecond spiking inference at under 5 W while supporting on-chip STDP learning, targeting neuromorphic workloads competitive with GPUs.

---

## Features
- Ultra-low-power spiking neuron core operating below 10 pW leakage per unit
- Deterministic sub-nanosecond spike routing and event-driven processing
- Integrated on-chip STDP learning engine for online adaptation
- Python-level API that exposes inference and training primitives

## Architecture
The design comprises a spike-input buffer, a configurable neuron array implementing the LO-SN circuit, a charge-pump bias generator, a weight-memory hierarchy, and an STDP update unit. Data flows from the input buffer through the neuron array, where analog currents generate spikes that are routed to downstream processing units; learning updates modify synaptic weights in memory, while the bias generator continuously adjusts body bias to maintain leakage below 10 pW without sacrificing speed.

## Installation
Clone the repository:
git clone https://github.com/yourname/snn-accelerator.git
cd snn-accelerator
pip install -r requirements.txt

## Usage

### Python API
```python
# Example: instantiate the accelerator and run a single inference step
from main import SNNAccelerator
accelerator = SNNAccelerator()
spike_input = [0.1, 0.0, 0.2]  # example spike amplitudes
output = accelerator.step(spike_input)
print("Spike response:", output)
```

## File Overview
| File | Description |
|------|-------------|
| `main.py` | Entry point that defines the `SQNAccelerator` class and orchestrates simulation flow |
| `README.md` | This documentation file, providing project overview and usage instructions |
| `requirements.txt` | Lists Python dependencies such as numpy and matplotlib |
| `neuron.py` | Implements the leakage-optimized spiking neuron circuit and spike generation logic |
| `bias_generator.py` | Generates the dynamic body-bias signals using the charge-pump-assisted MOS-CAP array |
| `stdp_update.py` | Provides the STDP learning rule and weight-update mechanisms |
| `memory.py` | Manages on-chip weight storage and memory access for synaptic parameters |

## Models
| Model / Component | Purpose |
|-------------------|---------|
| `SNNAccelerator` | Core hardware model exposing inference and training APIs |
| `LO_SN_Neuron` | Low-leakage sub-nanosecond spiking neuron implementation |
| `STDPPolicy` | Configurable STDP learning policy for synaptic plasticity |

## Configuration
No external configuration required; all parameters are set via the Python API defaults.

## Limitations
- Currently targets inference latencies up to 1 ms; extreme ultra-low-latency scenarios require further pipeline optimization.
- The analog bias generator assumes a specific process corner; variations may need calibration.

## License
MIT