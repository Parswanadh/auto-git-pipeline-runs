import neuron
import memory
import config
from typing import Tuple, List, Dict

BUS_WIDTH: int = 32

def multicast(spike: Tuple[int, int], targets: List[int]) -> None:
    """Route a spike to multiple target neurons using the shared bus."""
    neuron_id, timestamp = spike
    for target in targets:
        buf = memory.allocate_spike_buffer(capacity=memory.LOCAL_BUFFER_SIZE)
        buf.write_spike(neuron_id=neuron_id, timestamp=timestamp)
        if not hasattr(multicast, "_bus_store"):
            multicast._bus_store = {}
        if target not in multicast._bus_store:
            multicast._bus_store[target] = []
        multicast._bus_store[target].append(spike)

class SpikeRouter:
    """Routing fabric for multicast spike exchange."""

    def __init__(self, num_neurons: int, bus_width: int = BUS_WIDTH) -> None:
        self.num_neurons = num_neurons
        self.bus_width = bus_width
        self._gating: Dict[int, bool] = {i: True for i in range(num_neurons)}
        self._pending: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(num_neurons)}

    def route_spike(self, src: int, dst: int, timestamp: int) -> None:
        """Route a single spike from src to dst at given timestamp if gating enabled."""
        if not (0 <= src < self.num_neurons and 0 <= dst < self.num_neurons):
            return
        if not self._gating.get(dst, False):
            return
        self._pending[dst].append((src, timestamp))

    def enable_gating(self, neuron_id: int, enable: bool) -> None:
        """Enable or disable spike reception for a neuron."""
        if 0 <= neuron_id < self.num_neurons:
            self._gating[neuron_id] = enable

    def broadcast(self, spike: Tuple[int, int]) -> None:
        """Broadcast a spike to all neurons regardless of gating."""
        all_targets = list(range(self.num_neurons))
        multicast(spike, all_targets)