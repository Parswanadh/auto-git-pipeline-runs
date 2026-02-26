class AdaptiveLIFNeuron:
    """Adaptive Leaky Integrate-and-Fire neuron.

    Parameters
    ----------
    threshold : float, optional
        Initial firing threshold (in arbitrary units). Default is 0.05.
    refractory_ms : int, optional
        Duration of refractory period in simulation steps. Default is 2.
    leaky_rate : float, optional
        Leak factor applied to membrane potential each step (0 < leaky_rate <= 1).
        Default is 0.9.
    """

    def __init__(self, threshold: float = 0.05, refractory_ms: int = 2, leaky_rate: float = 0.9) -> None:
        self.threshold: float = threshold
        self.refractory_ms: int = refractory_ms
        self.leaky_rate: float = leaky_rate
        self.membrane_potential: float = 0.0
        self.refractory_remaining: int = 0

    def process_spike(self, input_current: float) -> bool:
        """Process an incoming current and determine if the neuron spikes.

        The method updates the membrane potential using a leaky integrator,
        checks for threshold crossing, handles the refractory period, and
        resets the neuron when a spike occurs.

        Returns
        -------
        bool
            True if a spike was generated, False otherwise.
        """
        if self.refractory_remaining > 0:
            self.refractory_remaining -= 1
            return False

        self.membrane_potential = self.membrane_potential * self.leaky_rate + input_current

        if self.membrane_potential >= self.threshold:
            self.refractory_remaining = self.refractory_ms
            self.membrane_potential = 0.0
            return True

        return False

    def reset(self) -> None:
        """Reset the neuron state: clear membrane potential and refractory timer."""
        self.membrane_potential = 0.0
        self.refractory_remaining = 0

    def set_threshold(self, new_threshold: float) -> None:
        """Set a new firing threshold for the neuron.

        Parameters
        ----------
        new_threshold : float
            New threshold value.
        """
        self.threshold = new_threshold


if __name__ == "__main__":
    from memory import LocalSpikeBuffer, allocate_spike_buffer
    from routing import SpikeRouter
    from config import get_config, validate_config, AcceleratorConfig

    cfg: dict = get_config()
    validate_config(cfg)

    router: SpikeRouter = SpikeRouter(num_neurons=10, bus_width=32)
    buf: LocalSpikeBuffer = allocate_spike_buffer(capacity=LOCAL_BUFFER_SIZE)

    neuron = AdaptiveLIFNeuron(threshold=0.05, refractory_ms=2, leaky_rate=0.9)

    test_currents = [0.02, 0.03, 0.07, 0.01, 0.08, 0.0, 0.0, 0.05, 0.04]
    timestamps = list(range(len(test_currents)))

    spikes: list[tuple[int, int]] = []

    for ts, cur in zip(timestamps, test_currents):
        spiked = neuron.process_spike(cur)
        if spiked:
            spikes.append((0, ts))
            print(f"Neuron 0 spiked at timestamp {ts}")

    neuron.reset()
    for ts, cur in zip(range(len(test_currents), len(test_currents)+5), [0.0]*5):
        spiked = neuron.process_spike(cur)
        if spiked:
            spikes.append((0, ts))
            print(f"Neuron 0 spiked at timestamp {ts}")

    if spikes:
        last_spike_ts = spikes[-1][1]
        neuron.set_threshold(0.04)
        print(f"Threshold updated to {neuron.threshold}")

    buf.write_spike(0, 100)
    buf.write_spike(1, 101)
    spikes_from_buf = buf.read_spikes(0)
    print(f"Read spikes for neuron 0 from buffer: {spikes_from_buf}")

    router.multicast((0, 50), targets=[1, 2, 3])
    router.route_spike(src=0, dst=4, timestamp=60)
    router.enable_gating(2, True)
    router.broadcast((0, 70))

    print("Accelerator config:", AcceleratorConfig().to_dict())
    print("Config validation passed.")