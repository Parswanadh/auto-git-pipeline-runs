"""Memory hierarchy for spiking neural network accelerator.

Defines constants, buffer allocation, and storage structures for spike
data. Provides :class:`LocalSpikeBuffer` and :class:`GlobalScratchpad`
implementations.
"""

from typing import List, Tuple, Dict, Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LOCAL_BUFFER_SIZE: int = 2048
GLOBAL_SCRATCHPAD_SIZE_KB: int = 128


def allocate_spike_buffer(capacity: int) -> "LocalSpikeBuffer":
    """Allocate a local spike buffer with the given capacity.

    Args:
        capacity: Maximum number of spikes the buffer can hold.

    Returns:
        An instance of :class:`LocalSpikeBuffer`.
    """
    return LocalSpikeBuffer(capacity)


# ---------------------------------------------------------------------------
# Local Spike Buffer
# ---------------------------------------------------------------------------
class LocalSpikeBuffer:
    """Fixed-capacity per-neuron spike buffer.

    The buffer stores timestamps of spikes for a single neuron.
    It enforces a maximum capacity and discards oldest spikes when full.
    """

    def __init__(self, capacity: int = LOCAL_BUFFER_SIZE) -> None:
        """Initialize the buffer.

        Args:
            capacity: Maximum number of spikes to store.
        """
        self._capacity: int = max(1, capacity)
        self._spikes: Dict[int, List[int]] = {}  # neuron_id -> list of timestamps

    def write_spike(self, neuron_id: int, timestamp: int) -> None:
        """Record a spike timestamp for the given neuron.

        If the neuron's buffer is full, the oldest spike is removed
        to make space for the new one (FIFO behavior).

        Args:
            neuron_id: Identifier of the neuron emitting the spike.
            timestamp: Integer timestamp (e.g., simulation cycle) of the spike.
        """
        if neuron_id not in self._spikes:
            self._spikes[neuron_id] = []
        spikes = self._spikes[neuron_id]
        if len(spikes) >= self._capacity:
            spikes.pop(0)  # discard oldest
        spikes.append(timestamp)

    def read_spikes(self, neuron_id: int) -> List[int]:
        """Retrieve and clear stored spike timestamps for the neuron.

        Returns a copy of the stored timestamps; the internal list is emptied.

        Args:
            neuron_id: Neuron identifier.

        Returns:
            List of timestamps that were stored for the neuron.
        """
        spikes = self._spikes.pop(neuron_id, [])
        return spikes.copy()

    def clear(self) -> None:
        """Remove all stored spikes from the buffer."""
        self._spikes.clear()


# ---------------------------------------------------------------------------
# Global Scratchpad
# ---------------------------------------------------------------------------
class GlobalScratchpad:
    """Shared scratchpad for storing spike streams across the accelerator.

    The scratchpad holds spike streams indexed by neuron ID and provides
    retrieval and flushing capabilities.
    """

    def __init__(self, size_kb: int = GLOBAL_SCRATCHPAD_SIZE_KB) -> None:
        """Initialize the scratchpad.

        Args:
            size_kb: Capacity in kilobytes (currently unused for sizing).
        """
        self._size_kb: int = size_kb
        self._streams: Dict[int, List[int]] = {}  # neuron_id -> list of timestamps

    def store_spike_stream(self, stream: List[Tuple[int, int]]) -> None:
        """Store a spike stream.

        The stream is appended to the existing data for its neuron ID.
        If the neuron does not yet have an entry, a new list is created.

        Args:
            stream: List of (neuron_id, timestamp) tuples representing spikes.
        """
        for neuron_id, timestamp in stream:
            if neuron_id not in self._streams:
                self._streams[neuron_id] = []
            self._streams[neuron_id].append(timestamp)

    def retrieve(self, neuron_id: int) -> List[int]:
        """Retrieve all timestamps for the given neuron and clear them.

        Returns a list of timestamps; the internal storage for that neuron
        is emptied.

        Args:
            neuron_id: Neuron identifier.

        Returns:
            List of timestamps stored for the neuron.
        """
        if neuron_id not in self._streams:
            return []
        timestamps = self._streams.pop(neuron_id)
        return timestamps.copy()

    def flush(self) -> None:
        """Clear all stored spike streams from the scratchpad."""
        self._streams.clear()