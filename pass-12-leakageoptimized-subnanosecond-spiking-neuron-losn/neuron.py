from typing import Optional
from bias_generator import BiasGenerator
from memory import SpikeMemory

# Global spike threshold constant
SPIKE_THRESHOLD: float = 1.0


class LeakyIFNode:
    """
    Leaky Integrate-and-Fire neuron model with adaptive body-bias support.

    Attributes
    ----------
    threshold : float
        Spike threshold voltage.
    refractory_ms : float
        Refractory period in milliseconds.
    bias_input : float
        External bias current applied each simulation step.
    v : float
        Current membrane potential.
    refractory_counter : int
        Counter for refractory period (decremented each step).
    bias_generator : BiasGenerator
        Instance used to generate time-varying body bias if needed.
    """

    def __init__(self, threshold: float, refractory_ms: float = 0.0, bias_input: Optional[float] = 0.0) -> None:
        self.threshold: float = threshold
        self.refractory_ms: float = refractory_ms
        self.bias_input: float = bias_input if bias_input is not None else 0.0
        self.v: float = 0.0
        self.refractory_counter: int = 0
        # Optional bias generator for dynamic body-bias; default disabled
        self.bias_generator: BiasGenerator = BiasGenerator(base_bias=0.0, leakage_compensation=False)

    def fire(self) -> bool:
        """
        Determine if the neuron should emit a spike.

        Returns
        -------
        bool
            True if membrane potential exceeds the threshold and the neuron is not in refractory.
        """
        return self.v >= self.threshold and self.refractory_counter == 0

    def step(self, input_current: float) -> None:
        """
        Advance the neuron state by one simulation step.

        The membrane potential is updated with a simple leaky integration,
        bias current, and input current. If a spike occurs, the neuron
        resets its potential and enters the refractory period.

        Parameters
        ----------
        input_current : float
            External synaptic current injected during this step.
        """
        # Leaky integration (leak factor ~0.99 per step)
        leak_factor: float = 0.99
        self.v = self.v * leak_factor + self.bias_input + input_current

        # Handle refractory period
        if self.refractory_counter > 0:
            self.refractory_counter -= 1
        else:
            # Spike condition
            if self.fire():
                # Reset membrane potential and start refractory period
                self.refractory_counter = int(self.refractory_ms)  # assume 1 step = 1 ms
                self.v = 0.0

    def get_membrane_potential(self) -> float:
        """
        Retrieve the current membrane potential.

        Returns
        -------
        float
            Current membrane potential value.
        """
        return self.v

    # Optional helper to update bias dynamically using the bias generator
    def update_bias(self) -> None:
        """
        Update the internal bias using the bias generator.
        This method can be called each step to apply a time-varying body bias.
        """
        # Retrieve bias value; time_step is assumed to be 0 for simplicity
        self.bias_input = self.bias_generator.get_body_bias(time_step=0)
        # Advance generator for next step
        self.bias_generator.update()