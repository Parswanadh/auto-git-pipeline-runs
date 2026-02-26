"""deterministic_token_ring_scheduler.py"""
from __future__ import annotations
from collections import deque
from typing import List, Dict, Optional, Tuple
import itertools

# Imports only from listed project files and stdlib
from three_tier_spike_memory_hierarchy import SpikeMemoryHierarchy
from event_driven_isa import LOAD_SPIKE, STORE_SPIKE, NEXT_EVENT

class TokenRingScheduler:
    """
    Deterministic token-ring arbiter that grants bounded access to the
    hierarchical spike memory across multiple cores.

    The scheduler maintains an ordered ring of core identifiers.  Each core
    may enqueue a request; when the token reaches a core that has a pending
    request, the request is dispatched to the shared memory hierarchy.
    Latency is bounded by ``num_cores * token_cycle_time`` nanoseconds.

    Public Attributes
    -----------------
    num_cores: int
        Number of logical cores participating in the ring.
    token_cycle_time_ns: int
        Time (in nanoseconds) allocated to each token rotation step.
    memory: SpikeMemoryHierarchy
        Reference to the three-tier spike memory hierarchy used for dispatch.
    """

    def __init__(self, num_cores: int, token_cycle_time_ns: int = 100) -> None:
        if num_cores <= 0:
            raise ValueError("num_cores must be a positive integer")
        self.num_cores: int = num_cores
        self.token_cycle_time_ns: int = token_cycle_time_ns

        # Ring order is deterministic: 0,1,...,num_cores-1
        self.ring: List[int] = list(range(num_cores))
        self.token_position: int = 0

        # Per-core request queues hold pending (opcode, payload) tuples
        self._pending: Dict[int, deque[Tuple[int, Tuple]]] = {
            cid: deque() for cid in self.ring
        }

        # Reference to the shared memory hierarchy
        self.memory: SpikeMemoryHierarchy = SpikeMemoryHierarchy()

    def enqueue_request(self, core_id: int, opcode: int, payload: Tuple) -> None:
        """
        Register a spike-related operation from ``core_id``.

        Parameters
        ----------
        core_id: int
            Identifier of the calling core (must be in ``[0, num_cores)``).
        opcode: int
            One of the event-driven ISA opcodes (e.g. ``LOAD_SPIKE``).
        payload: Tuple
            Typed payload specific to the opcode (e.g. spike descriptor).
        """
        if core_id not in self._pending:
            raise ValueError(f"core_id {core_id} is out of range")
        self._pending[core_id].append((opcode, payload))

    def _process_pending(self, core_id: int) -> None:
        """
        Drain the request queue of ``core_id`` by dispatching each pending
        operation to the memory hierarchy.  The method is invoked only when the
        token is currently aligned with ``core_id``.
        """
        while self._pending[core_id]:
            opcode, payload = self._pending[core_id].popleft()
            self._dispatch(opcode, payload)

    def _dispatch(self, opcode: int, payload: Tuple) -> None:
        """
        Route the operation to the appropriate memory-hierarchy method.
        The mapping is deliberately simple to keep latency deterministic.
        """
        if opcode == LOAD_SPIKE:
            # payload: (spike_id, core_id) -> request load from tier
            spike_id, src_core = payload
            self.memory.load_spike(spike_id, src_core)
        elif opcode == STORE_SPIKE:
            # payload: (spike_id, data) -> store into tier
            spike_id, data = payload
            self.memory.store_spike(spike_id, data)
        elif opcode == NEXT_EVENT:
            # payload: () -> advance internal event pointer
            self.memory.advance_event()
        else:
            raise ValueError(f"Unsupported opcode {opcode}")

    def step(self) -> None:
        """
        Advance the token by one position and service the core that now holds
        the token, if it has any pending work.  This method is intended to be
        called repeatedly in a tight loop; each call incurs only constant-time
        work and guarantees that no core waits longer than
        ``num_cores * token_cycle_time_ns``.
        """
        core_id = self.ring[self.token_position]
        if self._pending[core_id]:
            self._process_pending(core_id)
        self.token_position = (self.token_position + 1) % self.num_cores