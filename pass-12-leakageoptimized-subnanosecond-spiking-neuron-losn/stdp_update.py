"""STDP update module for neuromorphic accelerator.

Implements a spike-timing-dependent plasticity (STDP) rule that updates
synaptic weights based on pre- and post-spike timestamps. The class is
compatible with the surrounding hardware description and memory modules.
"""

from __future__ import annotations

import math
from typing import Dict

# Project-specific imports - only those listed in the other files.
from neuron import SPIKE_THRESHOLD
from bias_generator import BIAS_STEP
from memory import MEMORY_CAPACITY

# Constant defined in this module.
STDP_WINDOW_MS: float = 20.0


class STDPUpdater:
    """
    Spike-Timing-Dependent Plasticity updater.

    Parameters
    ----------
    learning_rate : float
        Maximum weight change per eligible spike pair.
    time_constant : float, optional
        Exponential decay constant (in seconds) that shapes the learning
        window. Defaults to ``1e-3``.
    """

    def __init__(self, learning_rate: float, time_constant: float = 1e-3) -> None:
        """
        Initialize the STDP updater.

        The internal weight store maps a synapse identifier (a string) to its
        current weight value.  The identifier is derived from the pre- and
        post-spike timestamps using the memory capacity to keep keys bounded.
        """
        self.learning_rate: float = learning_rate
        self.time_constant: float = time_constant
        self._weights: Dict[str, float] = {}

    def apply_spike_pair(self, pre_spike_time: int, post_spike_time: int) -> None:
        """
        Apply an STDP weight update for a pair of pre- and post-spike events.

        The function evaluates the time difference ``dt = post - pre`` (in ms).
        If ``dt`` lies within the defined STDP window (``STDP_WINDOW_MS``) the
        weight is adjusted according to a standard exponential STDP rule:

        * ``dt > 0`` (post after pre) → long-term potentiation (LTP)
        * ``dt < 0`` (pre after post) → long-term depression (LTD)

        The weight update is clipped to a reasonable range to avoid overflow.

        Parameters
        ----------
        pre_spike_time : int
            Simulation time step (in ms) of the presynaptic spike.
        post_spike_time : int
            Simulation time step (in ms) of the postsynaptic spike.
        """
        dt_ms: float = post_spike_time - pre_spike_time
        if abs(dt_ms) > STDP_WINDOW_MS:
            # Outside the learning window - no change.
            return

        # Determine the synapse identifier.  We use a deterministic string
        # based on the two timestamps modulo the memory capacity to keep the
        # key space bounded.
        idx_pre = pre_spike_time % MEMORY_CAPACITY
        idx_post = post_spike_time % MEMORY_CAPACITY
        synapse_key: str = f"{idx_pre}:{idx_post}"

        # Compute the exponential factor.
        # For LTP we use a positive exponent, for LTD a negative one.
        exponent: float = -abs(dt_ms) / (self.time_constant * 1000.0)
        factor: float = math.exp(exponent)

        # Base update magnitude.
        delta_w: float = self.learning_rate * factor

        # Apply sign based on the direction of the spike pair.
        if dt_ms > 0:
            # LTP
            delta_w = +delta_w
        else:
            # LTD
            delta_w = -delta_w

        # Retrieve current weight, apply delta, and store back.
        current_w: float = self._weights.get(synapse_key, 0.0)
        new_w: float = current_w + delta_w

        # Optional: enforce non-negative weights.
        new_w = max(0.0, new_w)

        self._weights[synapse_key] = new_w

    def get_weights(self) -> Dict[str, float]:
        """
        Return a copy of the current synaptic weight dictionary.

        Returns
        -------
        Dict[str, float]
            Mapping from synapse identifier to its weight value.
        """
        return self._weights.copy()