# NeuroSNN-Accelerator

A low-power, event-driven hardware accelerator that delivers millisecond-scale inference for Spiking Neural Networks while supporting on-chip STDP learning and analog neuron models.

---

## Features

- **Hierarchical Event-Driven Spike Cache (HESC)** for ultra-low-latency spike routing  
- **Deterministic token-ring arbitration** ensuring conflict-free spike handling  
- **Analog/mixed-signal neuron circuits** with on-chip STDP learning  
- **Sub-5 W power budget** and competitive accuracy versus NVIDIA A100 on neuromorphic workloads  

## Architecture

The design consists of four tightly coupled blocks:

1. **Spike Input Interface** - receives external spike streams via PCIe or UDP.  
2. **HESC Frontend** - performs compression, tags events, and dispatches them to the appropriate cache level.  
3. **Three-Tier Spike Memory Hierarchy** - L0 register cache, L1 SRAM bank, and L2 DRAM buffer for progressive spike storage.  
4. **STDP Engine & Output Generator** - updates synaptic weights in-place and produces inference results, all under the control of the **Deterministic Token-Ring Scheduler** that arbitrates access to shared resources.

```
+-------------------+      +-------------------+
|   Spike Input     | ---> |   HESC Frontend   |
+-------------------+      +-------------------+
                                 |
                                 v
+-------------------+   +-------------------+
|  Spike Cache LRU  |<->|  Spike Cache MRU  |
+-------------------+   +-------------------+
                                 |
                                 v
+-------------------+   +-------------------+
|   STDP Engine     |<->|   Weight Memory   |
+-------------------+   +-------------------+
                                 |
                                 v
+-------------------+   +-------------------+
|   Output Generator|   |   Power Manager   |
+-------------------+   +-------------------+
```

## Installation

```bash
git clone https://github.com/yourname/neurosnn-accelerator
cd neurosnn-accelerator
pip install -r requirements.txt
```

## Usage

### Python API

```python
from main import SpikeAccelerator
accel = SpikeAccelerator(config="config.yaml")
output = accel.run(spike_stream)
print(output)
```

### CLI

```bash
python main.py --input spikes.dat --config config.yaml
```

## File Overview

| File | Description |
|------|-------------|
| `main.py` | Entry point that instantiates the accelerator, loads a configuration, and processes spike streams through the HESC pipeline. |
| `README.md` | This documentation file describing project setup, usage, and architecture. |
| `requirements.txt` | Lists Python dependencies such as numpy, pytest, and pyserial for hardware-in-the-loop testing. |
| `deterministic_token_ring_scheduler.py` | Implements the token-ring arbitration logic that guarantees deterministic arbitration among concurrent spike requests. |
| `three_tier_spike_memory_hierarchy.py` | Defines the three-level memory hierarchy (L0 register cache, L1 SRAM bank, L2 DRAM buffer) for storing spike events. |
| `event_driven_isa.py` | Specifies the event-driven instruction set architecture, including opcode encodings for spike injection, STDP update, and result retrieval. |

## Models

| Model / Component | Purpose |
|-------------------|---------|
| `SpikeAccelerator` | Core class that orchestrates spike processing, memory access, and STDP learning. |
| `HESCController` | Manages the hierarchical spike cache and token-ring scheduler. |
| `STDPEngine` | Executes spike-timing-dependent plasticity updates on-chip. |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MEMORY_SIZE` | `1024` | Total number of spike events that can be buffered across all memory tiers. |
| `POWER_BUDGET` | `5.0` | Maximum allowable power consumption in watts for the accelerator instance. |
| `STDP_LEARNING_RATE` | `0.001` | Scaling factor for weight adjustments during on-chip learning. |

Copy `.env.example` to `.env` and fill in your values.

## Limitations

- Current prototype targets FPGA emulation; ASIC tape-out requires additional verification.  
- Spike-train compression assumes Poisson-like arrival statistics and may degrade with highly correlated inputs.

## License

MIT