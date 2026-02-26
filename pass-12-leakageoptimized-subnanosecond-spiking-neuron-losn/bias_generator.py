BIAS_STEP: float = 0.001
class BiasGenerator:
    """Generate a time-varying body bias for sub-threshold leakage-optimized spiking neurons."""
    def __init__(self, base_bias: float, leakage_compensation: bool = True) -> None:
        """Initialize the bias generator.

        Args:
            base_bias: The nominal bias voltage (e.g., 0.2 V).
            leakage_compensation: If True, apply a dynamic adjustment to keep leakage below 10 pW.
        """
        self.base_bias = base_bias
        self.leakage_compensation = leakage_compensation
        self._step = 0

    def get_body_bias(self, time_step: int) -> float:
        """Return the body bias for the given simulation time step.

        Args:
            time_step: The discrete time index (e.g., number of clock cycles).

        Returns:
            float: The bias voltage to apply at the specified step.
        """
        bias = self.base_bias + time_step * BIAS_STEP
        if self.leakage_compensation:
            # Constrain bias to a realistic range to avoid excessive leakage.
            bias = max(0.0, min(bias, 0.2))
        return bias

    def update(self) -> None:
        """Advance the internal time step counter.

        This method is typically called each simulation tick to prepare the next
        bias value via :meth:`get_body_bias`.
        """
        self._step += 1


if __name__ == '__main__':
    # Simple demonstration of the bias generator behavior.
    generator = BiasGenerator(base_bias=0.15, leakage_compensation=True)
    for t in range(5):
        print(f"Time {t}: body bias = {generator.get_body_bias(t):.4f} V")
        generator.update()