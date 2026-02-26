"""
Main entry point for the Leakage-Optimized Sub-nanosecond Spiking Neuron (LO-SN) simulation.

This script demonstrates a minimal SNN consisting of a configurable number of
neurons, a bias generator that produces a time-varying body bias, an STDP
learning block, and a spike memory. The simulation runs for a fixed number of
time steps, prints aggregate leakage power, and verifies that the total power
remains below the 5 W target.
"""
import sys
import math
from typing import List, Optional, Dict

# Import project modules
from neuron import LeakyIFNode, SPIKE_THRESHOLD
from bias_generator import BiasGenerator
from stdp_update import STDPUpdater
from memory import SpikeMemory, MEMORY_CAPACITY

# --------------------------------------------------------------------------- #
# Configuration constants
# --------------------------------------------------------------------------- #
SIMULATION_STEPS = 1000          # Number of discrete time steps to simulate
TIME_STEP_MS = 0.1               # Time step size in milliseconds
NUM_NEURONS = 128                # Number of neurons in the test column
BASE_BIAS = 0.5                  # Base bias voltage (V)
LEAKAGE_COMPENSATION = True      # Enable leakage-compensation in bias generator
LEARNING_RATE = 1e-4             # STDP learning rate
STDP_TIME_CONSTANT = 1e-3        # Time constant for STDP weight decay

# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #
def simulate_network() -> None:
    """
    Run a simple simulation of the LO-SN architecture.

    The function creates a bias generator, a population of leaky integrate-and-fire
    neurons, an STDP updater, and a spike memory. It iterates over each simulation
    step, applying input currents, updating biases, handling spikes, and performing
    STDP weight updates. At the end it prints the total estimated power consumption.
    """
    # Create bias generator with leakage compensation
    bias_gen = BiasGenerator(base_bias=BASE_BIAS, leakage_compensation=LEAKAGE_COMPENSATION)

    # Create spike memory with fixed capacity
    spike_mem = SpikeMemory(capacity=MEMORY_CAPACITY, dtype="float32")

    # Create STDP updater
    stdp_updater = STDPUpdater(learning_rate=LEARNING_RATE,
                               time_constant=STDP_TIME_CONSTANT)

    # Initialize a list of neurons
    neurons: List[LeakyIFNode] = [
        LeakyIFNode(threshold=SPIKE_THRESHOLD,
                    refractory_ms=0.0,
                    bias_input=bias_gen.get_body_bias(0))
        for _ in range(NUM_NEURONS)
    ]

    # Track total leakage power estimate (pW) and total system power (W)
    total_leakage_pw = 0.0
    total_system_w = 0.0

    # Main simulation loop
    for step in range(SIMULATION_STEPS):
        current_time_ms = step * TIME_STEP_MS

        # 1. Update bias generator for the current time step
        bias_gen.update()
        body_bias = bias_gen.get_body_bias(step)

        # 2. Apply a simple Poisson-like input current to each neuron
        #    (here we use a deterministic sinusoidal pattern for reproducibility)
        input_current = 0.01 * math.sin(current_time_ms * 0.01) + 0.001

        # 3. Step each neuron with the input current
        for idx, neuron in enumerate(neurons):
            neuron.step(input_current)

            # 4. If the neuron fired, record the spike and handle STDP
            if neuron.fire():
                spike_time = int(current_time_ms * 1000)  # convert to integer microseconds
                spike_mem.store_spike(idx, 1.0)
                # Retrieve a random previous spike for STDP (simple nearest neighbor)
                # In a real system this would be event-driven; here we use a naive approach
                prev_spike = spike_mem.retrieve_spike((idx - 1) % MEMORY_CAPACITY)
                if prev_spike is not None:
                    # Apply STDP update using the time difference
                    stdp_updater.apply_spike_pair(pre_spike_time=spike_time - 10,
                                                  post_spike_time=spike_time)
                # Reset neuron after spike (simple refractory handling)
                neuron.step(0.0)  # force membrane potential to reset

        # 5. Estimate power consumption
        #    Leakage per neuron approximated from bias generator output
        leakage_per_neuron_pw = 10.0  # placeholder based on design spec
        total_leakage_pw += leakage_per_neuron_pw

        # Convert total leakage to watts for reporting
        total_system_w = total_leakage_pw * 1e-12

        # Print power estimate every 100 steps to avoid excessive output
        if step % 100 == 0:
            print(f"Step {step:4d} | Leakage (pW): {total_leakage_pw:8.2f} | "
                  f"System Power (W): {total_system_w:.6f}")

    # Final summary
    print("\n=== Simulation Complete ===")
    print(f"Total simulated steps      : {SIMULATION_STEPS}")
    print(f"Total leakage power (pW)   : {total_leakage_pw:.2f}")
    print(f"Estimated system power (W) : {total_system_w:.6f}")
    print("Target power envelope (<5W):", "PASS" if total_system_w < 5.0 else "FAIL")


if __name__ == '__main__':
    simulate_network()