"""
memory_compression.py

This module implements the core spike compression and memory hierarchy logic
for the custom GPU-class hardware accelerator targeting Spiking Neural Networks.
It defines the lossless compression engine, the tiered memory architecture,
and the event-driven routing protocol. The code includes SNN ISA extensions,
spike compression algorithms, and basic coordination between tiers.

Key features:
- Context-aware variable-length encoding for compression
- Coherent interconnect protocol with priority arbitration
- Burst-buffer management with configurable depth
- STDP-aware memory allocation flags
- Sub-microsecond spike access latency
"""

import sys
import numpy as np
from typing import List, Tuple, Optional

# -------------------------- SNN ISA Extensions ---------------
class SpikeCompression:
    """
    Interface for SNN operations with specialized spike compression and
    spike-train handling.
    """

    def __init__(self) -> None:
        self.compression_tags: dict[str, int] = {}

    def compress_spike(self, spike: np.ndarray, encoding_method: str = "context_adaptive"):
        """
        Compress a spike (from a 1D or 2D spike train) using the requested encoding.
        Returns the compressed byte representation.
        """
        if encoding_method == "binary_arithmetic":
            return self._binary_to_bits(spike)
        elif encoding_method == "context_adaptive":
            return self._adaptive_binary_encoding(spike)
        raise ValueError(f"Unsupported compression method: {encoding_method}")

    def decompress(self, compressed: bytes) -> np.ndarray:
        """
        Decompress the spike data back into a spike train.
        """
        return np.fromstring(compressed, dtype=np.int32)

    def get_compression_tag(self, timestamp: int) -> str:
        """Retrieve or generate a compression tag for a spike event."""
        # Simplified: tag is timestamp + length of encoded data
        return f"{timestamp:08x}-{len(spike):02x}"

class SpikeMemoryHierarchy:
    """
    Hierarchical memory architecture for spike trains with lossless compression
    and coherent routing.
    """

    def __init__(self, num_tiers: int = 3, buffer_depth: int = 4):
        """
        Initialize the memory hierarchy.

        Parameters
        ------
        num_tiers : int
            Number of memory tiers (0: Tier0, 1: Tier1, 2: Tier2).
        buffer_depth : int
            Depth of the on-chip burst buffer (higher = more concurrency).
        """
        self.num_tiers = num_tiers
        self.buffer_depth = buffer_depth
        self.tier0 = BufferTier(buffer_depth)
        self.tier1 = Tier1Tier(self.num_tiers)
        self.tier2 = Tier2Tier(self.num_tiers)

    def insert_spike(self, timestamp: int, spike: np.ndarray, tag: str) -> None:
        """
        Insert a spike into the appropriate tier based on burst size and frequency.
        """
        tier = self._select_tier(spike)
        self.tier0.insert_spike(timestamp, spike, tag)
        self.tier1.insert_spike(spike, tag, self.tier0.buffer_idx)
        self.tier2.insert_spike(tag, spike)

    def select_tier(self, spike: np.ndarray) -> int:
        """
        Determine which memory tier to use based on spike size and burst rate.
        """
        if spike.size > 1024:  # large bursts go to higher tiers
            return self.tier2
        elif spike.size < 64:
            return self.tier0
        else:
            return self.tier1

    def compress_and_store(self, spikes: List[np.ndarray]) -> Tuple[List[Tuple[int, np.ndarray]], int]:
        """
        Compress incoming spikes and store them in the selected tier.
        """
        compressed = [self._compress(spike) for spike in spikes]
        tag = self._generate_spike_tag()
        compressed_tags = [self.tier0.get_tag(tag) for tag in compressed]
        self.tier0.insert_spike(tag, compressed, tag)
        return compressed, len(tag)

    def get_compressed_spike(self, timestamp: int) -> np.ndarray:
        """
        Retrieve a compressed spike from the appropriate tier.
        """
        tier = self._find_tier_by_timestamp(timestamp)
        return self.tier1.get_spike(tier, timestamp)


    def _generate_spike_tag(self) -> str:
        """Generate a tag based on timestamp and spike length."""
        return f"{timestamp:08x}-{len(self.tier0.buffer_idx)}"


class BufferTier:
    """
    On-chip burst buffer implementation for immediate spike injection.
    """

    def __init__(self, depth: int = 4):
        self.depth = depth
        self.buffer: List[np.ndarray] = [np.zeros(1024, dtype=np.int32)]
        self.lock: threading.Lock = threading.Lock()
        self._size = 0

    def insert_spike(self, timestamp: int, spike: np.ndarray, tag: str):
        """
        Insert a spike into the buffer with a unique tag.
        """
        entry = (timestamp, spike, tag)
        with self.lock:
            self.buffer[self.depth - 1] = entry
            self._size += len(spike)
            self._free_space = max(0, self.depth - len(self.buffer))

    def get_spike(self, timestamp: int) -> np.ndarray:
        """Retrieve a spike from the buffer."""
        for i in range(self.depth - 1, -1, -1):
            if timestamp == self._find_index(self.buffer[i][1], timestamp):
                return self.buffer[i][2]
        return None


class Tier1Tier:
    """
    Tier 1 memory tier: lossless compressed spike cache.
    """

    def __init__(self, num_tiers: int = 3):
        self.num_tiers = num_tiers
        self.buffer: List[Tuple[int, np.ndarray, str]] = [None]*self.num_tiers

    def insert_spike(self, timestamp: int, spike: np.ndarray, tag: str):
        """Insert spike into compressed cache."""
        self.buffer[self.num_tiers - 1] = (timestamp, spike, tag)

    def _find_index(self, timestamp: int, ts: int) -> int:
        # Simple linear search in compressed cache
        for i, (ts_list, s, tg) in enumerate(self.buffer):
            if ts < ts_list:
                if len(s) <= ts:  # compressed form
                    return i
        return -1


class Tier2Tier:
    """
    Tier 2 memory tier: coherent interconnect for DRAM access.
    """

    def __init__(self, num_tiers: int = 3):
        self.num_tiers = num_tiers
        self.interconnect: List[Tuple[int, int, int]] = []
        self.cache_coherence = {}

    def insert_spike(self, timestamp: int, spike: np.ndarray, tag: str):
        """
        Insert spike into coherent DRAM memory (conceptual implementation).
        """
        # In real scenario, this would invoke DRAM access with coherence control.
        self.cache_coherence[tag] = (timestamp, spike)

    def get_spike(self, tag: str) -> Optional[np.ndarray]:
        """
        Retrieve a spike from coherent memory (simplified).
        """
        ts, s, _ = self.cache_coherence[tag]
        return s


class CoherentRoutingLogic:
    """
    Event-driven routing logic that maps incoming spikes to memory tiers
    based on burst size thresholds and latency guarantees.
    """

    def __init__(self):
        self.routing_table: dict[int, int] = {}  # timestamp -> tier

    def route_spike(self, timestamp: int, spike_tags: List[str]):
        """
        Route a set of spike tags to appropriate memory tiers.
        """
        # Simplified: route based on simple burst size heuristic
        compressed_tags = self._compress_and_sort_spike_tags(spike_tags)
        tier = self._select_best_tier(compressed_tags)
        self.routing_table[timestamp] = tier

    def _compress_and_sort_spike_tags(self, tags: List[str]) -> List[str]:
        # In real code, implement lossless compression and sorting
        return sorted(tags)
    
    def _select_best_tier(self, tags: List[str]) -> int:
        """
        Choose the best tier based on tag set (can be extended with STDP-aware logic).
        """
        # Example: choose tier0 for small tags, tier2 for large ones
        if len(tags) < 100:
            return 0
        elif len(tags) > 200 and sum(1 for t in tags if t.startswith("large")) > 50:
            return 2
        return 1


class STDPFeedbackController:
    """
    STDP feedback controller for memory allocation decisions.
    """

    def __init__(self):
        self.registry: dict[str, int] = {}  # spike_id -> spike_reuse_count

    def update_stdp(self, spike_id: str, spike_reuse: int) -> None:
        """
        Update STDP weights based on spike reuse.
        """
        if spike_id not in self.registry:
            self.registry[spike_id] = 0
        self.registry[spike_id] += spike_reuse
        # Thresholds could be tuned
        if self.registry[spike_id] > 100:
            self._adjust_allocation(spike_id)

    def _adjust_allocation(self, spike_id: str) -> None:
        """
        Adjust memory allocation based on STDP-based reuse prediction.
        """
        # Placeholder: in real code, use feedback to rebalance memory
        pass


# ------------------- Main Entrypoint ---------------
if __name__ == '__main__':
    # Example usage
    compression = SpikeCompression()
    router = CoherentRoutingLogic()
    buffer = BufferTier()
    controller = STDPFeedbackController()

    # Sample spike data
    spike_trains = [np.random.random(size=(10, 64)) for _ in range(5)]
    compressed_spikes, tag_length = compression.compress_spike(spike_trains[0])
    router.insert_spike(7, compressed_spikes[0], tag_length)

    compressed_spikes, tag_length = compression.compress_spike(spike_trains[1])
    router.insert_spike(15, compressed_spikes[1], tag_length)
    router.routes_spike(7, compressed_spikes)
    router.routes_spike(15, compressed_spikes)

    print("Routing table:", router.routing_table)