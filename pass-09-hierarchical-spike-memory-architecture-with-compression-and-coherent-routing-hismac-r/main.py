"""main.py - Entry point for HiSMAC-R simulation and hardware generation."""
from __future__ import annotations

import sys
from typing import List, Dict

# Import project modules
from spike_memory_hierarchy import SpikeMemoryHierarchy
from isa_design import SNNISA
from coherent_routing_logic import CoherentRouter
from memory_compression import LosslessCompressor
from stochastic_neuron_circuit import StochasticNeuron


def main() -> None:
    """Initialize the HiSMAC-R system and execute a benchmark spike stream."""
    # Create ISA definition
    isa = SNNISA()

    # Configure memory hierarchy
    memory = SpikeMemoryHierarchy(
        tier0_size=128 * 1024,  # bytes
        tier1_buffer_capacity=64 * 1024,
        tier2_capacity=8 * 1024 * 1024,
    )

    # Initialize compression engine
    compressor = LosslessCompressor()

    # Build routing engine
    router = CoherentRouter(priority_levels=4)

    # Create a simple stochastic neuron model
    neuron = StochasticNeuron(spike_rate_hz=100.0, synapse_weight_range=(1, 5))

    # Generate a synthetic spike train
    spike_stream: List[int] = neuron.generate_spikes(duration_ms=10, max_burst=8)

    # Process each spike with burst-aware routing
    for burst_id, burst in enumerate(memory.partition_into_bursts(spike_stream)):
        # Determine optimal tier
        target_tier = router.select_tier(burst)
        # Route and store compressed if tier-1
        if target_tier == 1:
            compressed = compressor.compress(burst)
            memory.store_compressed(burst_id, compressed)
        elif target_tier == 0:
            memory.store_immediate(burst_id, burst)
        else:
            # Tier-2 write-through to DRAM
            memory.store_offchip(burst_id, burst)

        # Trigger STDP learning based on spike timing
        isa.apply_stdp_rules(burst)

        # Log routing decision
        print(f"Burst {burst_id}: {len(burst)} spikes → Tier {target_tier}")

    # Final statistics
    stats: Dict[str, Any] = memory.report_usage()
    print("\n=== HiSMAC-R Summary ===")
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":  # pragma: no cover
    main()