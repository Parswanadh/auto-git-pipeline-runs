from typing import Dict, Any, List, Tuple
import math

# Configuration constants and validation for the SNN accelerator

MAX_NEURONS: int = 4096
STDP_LEARNING_RATE: float = 0.001
POWER_BUDGET_W: float = 5.0

def get_config() -> Dict[str, Any]:
    """Return the current configuration dictionary."""
    return {
        "max_neurons": MAX_NEURONS,
        "stdp_learning_rate": STDP_LEARNING_RATE,
        "power_budget_w": POWER_BUDGET_W
    }

def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate the configuration dictionary."""
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a dictionary")

    max_neurons = cfg.get("max_neurons", MAX_NEURONS)
    if not isinstance(max_neurons, int) or not (1 <= max_neurons <= 8192):
        raise ValueError("max_neurons must be an integer between 1 and 8192")

    stdp_lr = cfg.get("stdp_learning_rate", STDP_LEARNING_RATE)
    if not isinstance(stdp_lr, (float, int)) or not (0 < stdp_lr <= 0.01):
        raise ValueError("stdp_learning_rate must be a float between 0 and 0.01")

    power_budget = cfg.get("power_budget_w", POWER_BUDGET_W)
    if not isinstance(power_budget, (float, int)) or not (0 < power_budget <= 10.0):
        raise ValueError("power_budget_w must be a float between 0 and 10.0")

class AcceleratorConfig:
    """Configuration class for the SNN accelerator."""

    def __init__(self, max_neurons: int = 4096, stdp_lr: float = 0.001, power_budget_w: float = 5.0) -> None:
        self.max_neurons = max_neurons
        self.stdp_learning_rate = stdp_lr
        self.power_budget_w = power_budget_w
        self.validate()

    def validate(self) -> None:
        """Validate the configuration parameters."""
        validate_config({
            "max_neurons": self.max_neurons,
            "stdp_learning_rate": self.stdp_learning_rate,
            "power_budget_w": self.power_budget_w
        })

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "max_neurons": self.max_neurons,
            "stdp_learning_rate": self.stdp_learning_rate,
            "power_budget_w": self.power_budget_w
        }