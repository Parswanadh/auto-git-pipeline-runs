"""event_driven_isa.py - Event-driven ISA for hierarchical spike cache."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

# Import from other project files
from deterministic_token_ring_scheduler import TokenRingScheduler
from three_tier_spike_memory_hierarchy import SpikeMemoryHierarchy

# ---------------------------------------------------------------------------

@dataclass
class SpikeEvent:
    """Immutable representation of a spike event."""
    timestamp: int
    source_core: int
    payload: bytes


class EventDrivenISA:
    """
    Event-driven Instruction Set Architecture for Hierarchical Event-Driven Spike Cache (HESC).

    This class coordinates spike traffic across a set of cores using a deterministic
    token-ring scheduler and a three-tier memory hierarchy.
    """

    def __init__(
        self,
        num_cores: int,
        token_ring_size: int = 8,
        l0_size: int = 1024,
        l1_size: int = 65536,
        l2_size: int = 2 * 1024 * 1024,
    ) -> None:
        """
        Initialize the ISA components.

        Args:
            num_cores: Number of processing cores in the accelerator.
            token_ring_size: Size of the token-ring (must be >= num_cores).
            l0_size: Size of per-core L0 FIFO in bytes.
            l1_size: Size of shared L1 MRAM bank in bytes.
            l2_size: Size of system-wide L2 store in bytes.
        """
        self.num_cores = num_cores
        self.token_scheduler = TokenRingScheduler(num_cores, token_ring_size)
        self.memory_hierarchy = SpikeMemoryHierarchy(num_cores)

        # Simple mapping of core ID to its L0 FIFO (list of pending spikes)
        self.l0_fifos: List[List[SpikeEvent]] = [[] for _ in range(num_cores)]

        # Tag counter for compression
        self.next_tag: int = 0
        self.tag_map: Dict[int, SpikeEvent] = {}

    # -----------------------------------------------------------------------
    # Public ISA operations
    # -----------------------------------------------------------------------

    def load_spike(self, core_id: int, tag: int) -> Optional[SpikeEvent]:
        """
        Load a spike event from the hierarchical memory using its compression tag.

        The method queries the L0 FIFO for the given core, then the memory hierarchy
        if necessary, returning the corresponding SpikeEvent or None if not found.
        """
        # Check L0 FIFO for the core
        for event in self.l0_fifos[core_id]:
            if event.timestamp == tag:
                return event
        # If not found locally, query the memory hierarchy
        return self.memory_hierarchy.fetch_spike(tag)

    # Additional public methods can be added here

    # -----------------------------------------------------------------------
    # Internal helpers (example placeholders)
    # -----------------------------------------------------------------------

    def schedule_spike(self, core_id: int, event: SpikeEvent) -> None:
        """
        Schedule a spike event for transmission through the token-ring scheduler.
        """
        self.token_scheduler.reserve_token(core_id)
        self.l0_fifos[core_id].append(event)

    def process_spike(self, core_id: int) -> None:
        """
        Process the next scheduled spike for the given core.
        """
        if self.l0_fifos[core_id]:
            event = self.l0_fifos[core_id].pop(0)
            self.memory_hierarchy.store_spike(event)
            self.token_scheduler.release_token(core_id)


# ---------------------------------------------------------------------------