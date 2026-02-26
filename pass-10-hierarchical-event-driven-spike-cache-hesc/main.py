"""Main entry point for the HESC neuromorphic accelerator simulation."""

from __future__ import annotations

import random
import time
from typing import List, Dict, Any

# Allowed imports from project files
from deterministic_token_ring_scheduler import TokenRingScheduler
from three_tier_spike_memory_hierarchy import SpikeMemoryHierarchy
from event_driven_isa import EventISA


class SpikeEvent:
    """Simple container for a spike event with tag and timestamp."""

    def __init__(self, id_: int, tag: str, timestamp: float) -> None:
        self.id_: int = id_
        self.tag: str = tag
        self.timestamp: float = timestamp

    def __repr__(self) -> str:
        return f"SpikeEvent(id={self.id_}, tag={self.tag!r}, ts={self.timestamp})"


class MainApp:
    """
    Orchestrates the hierarchical spike cache, token-ring scheduler and ISA.
    Provides a tiny demo that loads, processes and stores spike events.
    """

    def __init__(self) -> None:
        # Initialise the three-tier memory hierarchy
        self.memory: SpikeMemoryHierarchy = SpikeMemoryHierarchy()
        # Initialise the deterministic token-ring scheduler
        self.scheduler: TokenRingScheduler = TokenRingScheduler(num_cores=4)
        # Initialise the event-driven ISA decoder
        self.isa: EventISA = EventISA()

        # Internal bookkeeping
        self._event_counter: int = 0
        self._log: List[str] = []

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def load_spike(self, core_id: int, tag: str) -> SpikeEvent:
        """
        Load a spike into the L0 FIFO of the specified core.

        Args:
            core_id: Identifier of the core (0-based).
            tag: Event tag used for compression.

        Returns:
            A ``SpikeEvent`` representing the loaded spike.
        """
        # Generate a deterministic spike descriptor
        event_id = self._event_counter
        self._event_counter += 1
        timestamp = time.time()
        spike = SpikeEvent(id_=event_id, tag=tag, timestamp=timestamp)

        # Use the ISA to encode the LOAD_SPIKE opcode
        opcode = self.isa.encode_load_spike(core_id, tag)
        # Simulate the hardware operation (the underlying RTL would act on it)
        self.scheduler.schedule(opcode, spike)

        self._log.append(f"[{time.time():.6f}] LOAD_SPIKE core={core_id} tag={tag} event={spike}")
        return spike

    def process_next_event(self) -> SpikeEvent:
        """
        Retrieve the next pending spike from the token-ring arbiter,
        fetch it from the appropriate memory tier and execute the ISA.

        Returns:
            The processed ``SpikeEvent``.
        """
        # The scheduler yields the next opcode and associated descriptor
        opcode, descriptor = self.scheduler.next()
        # Dispatch the opcode via the ISA
        result = self.isa.decode_and_execute(opcode, descriptor)

        self._log.append(f"[{time.time():.6f}] PROCESS opcode={opcode} result={result}")
        return result

    def run_demo(self, steps: int = 5) -> None:
        """
        Run a short demonstration that loads spikes into multiple cores,
        processes them, and prints the energy-aware log.

        Args:
            steps: Number of processing cycles to simulate.
        """
        print("=== HESC Demo Execution ===")
        # Load spikes into three different cores
        for core in range(3):
            self.load_spike(core, tag=f"tag_{core}")

        # Process a few events
        for _ in range(steps):
            self.process_next_event()

        # Print the captured log
        for entry in self._log:
            print(entry)

        print("=== Demo Complete ===")


def main() -> None:
    """
    Entry point when the module is executed as a script.
    Initialises ``MainApp`` and runs a deterministic demo.
    """
    app = MainApp()
    app.run_demo()


if __name__ == "__main__":
    main()