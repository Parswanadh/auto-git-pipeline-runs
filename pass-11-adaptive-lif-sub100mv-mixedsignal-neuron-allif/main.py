"""
Adaptive LIF Sub-100mV Mixed-Signal Neuron — Demonstration Entry Point

Wires together config, neuron, memory, and routing modules to run a simple
end-to-end simulation of the SNN accelerator kernel.
"""

from config import AcceleratorConfig, get_config
from neuron import AdaptiveLIFNeuron
from memory import LocalSpikeBuffer, allocate_spike_buffer, LOCAL_BUFFER_SIZE
from routing import SpikeRouter


def build_network(cfg: AcceleratorConfig, num_neurons: int = 8):
    """Create a small population of adaptive LIF neurons and a spike router.

    Args:
        cfg:         Accelerator configuration instance.
        num_neurons: Number of neurons to instantiate.

    Returns:
        Tuple (neurons, router, spike_buffers)
    """
    neurons = [
        AdaptiveLIFNeuron(
            threshold=0.05,
            refractory_ms=2,
            leaky_rate=0.9,
        )
        for _ in range(num_neurons)
    ]
    router = SpikeRouter(num_neurons=num_neurons)
    spike_buffers = {i: allocate_spike_buffer(LOCAL_BUFFER_SIZE) for i in range(num_neurons)}
    return neurons, router, spike_buffers


def run_simulation(neurons, router, spike_buffers, steps: int = 50):
    """Simulate the SNN for a fixed number of time steps.

    At each step a linearly increasing input current is injected into every
    neuron.  When a neuron fires, the spike is routed to all other neurons
    and recorded in their individual spike buffers.

    Args:
        neurons:       List of AdaptiveLIFNeuron instances.
        router:        SpikeRouter instance.
        spike_buffers: Dict mapping neuron index to LocalSpikeBuffer.
        steps:         Number of simulation time steps.

    Returns:
        total_spikes: Total number of spikes emitted across all neurons.
    """
    total_spikes = 0
    for t in range(steps):
        # Ramp input current 0→0.1 over the simulation window
        input_current = 0.1 * t / steps
        for i, neuron in enumerate(neurons):
            fired = neuron.process_spike(input_current)
            if fired:
                total_spikes += 1
                spike_buffers[i].write_spike(neuron_id=i, timestamp=t)
                # Route spike to all other neurons
                for j in range(len(neurons)):
                    if j != i:
                        router.route_spike(src=i, dst=j, timestamp=t)
    return total_spikes


def print_summary(cfg: AcceleratorConfig, num_neurons: int, steps: int, total_spikes: int):
    """Print a human-readable simulation summary."""
    print("=" * 60)
    print("  Adaptive LIF SNN Accelerator — Simulation Summary")
    print("=" * 60)
    print(f"  Neurons       : {num_neurons}")
    print(f"  Time steps    : {steps}")
    print(f"  Max neurons   : {cfg.max_neurons}")
    print(f"  STDP LR       : {cfg.stdp_learning_rate}")
    print(f"  Power budget  : {cfg.power_budget_w} W")
    print(f"  Total spikes  : {total_spikes}")
    avg = total_spikes / num_neurons if num_neurons else 0
    print(f"  Avg per neuron: {avg:.1f}")
    print("=" * 60)


def main():
    """Entry point: configure, build, simulate, summarise."""
    # --- Configuration ---
    cfg = AcceleratorConfig(max_neurons=4096, stdp_lr=0.001, power_budget_w=5.0)

    # Optionally validate via the module-level helper
    raw_cfg = get_config()
    from config import validate_config
    validate_config(raw_cfg)

    # --- Network ---
    num_neurons = 8
    neurons, router, spike_buffers = build_network(cfg, num_neurons=num_neurons)

    # --- Simulation ---
    steps = 100
    total_spikes = run_simulation(neurons, router, spike_buffers, steps=steps)

    # --- Results ---
    print_summary(cfg, num_neurons, steps, total_spikes)

    # Show spike counts per neuron
    print("\n  Spike buffer sizes per neuron:")
    for i, buf in spike_buffers.items():
        count = len(buf.get_spikes(neuron_id=i)) if hasattr(buf, "get_spikes") else "n/a"
        print(f"    Neuron {i:2d}: {count} spikes recorded")

    return total_spikes


if __name__ == "__main__":
    main()
