"""
Utility module for model debugging, logging, and sequence generation.

This module provides helper functions used across the codebase:
- Statistical utilities (e.g., moving median, MAD)
- Logging utilities for surprise scores
- Random seed management
- Autoregressive sequence sampling
- Surprise-driven growth controller
- Miscellaneous helpers (device handling, config access)

All functions are pure Python and rely only on the Python standard library
and PyTorch.  No third-party numerical libraries (e.g., NumPy) are required,
but NumPy is supported if available.
"""

from __future__ import annotations

import os
import random
import math
import json
from typing import List, Sequence, Any, Dict, Optional, Union

# ----------------------------------------------------------------------
# Global configuration handling
# ----------------------------------------------------------------------
class Config:
    """
    Central configuration container.  All hyper-parameters used throughout
    the project are defined as class attributes so they can be accessed
    both as module-level constants and via an instance.
    """
    # Model architecture
    vocab_size: int = 30_000
    max_seq_length: int = 512
    num_heads: int = 8
    feedforward_dim: int = 2048
    dropout: float = 0.1

    # Training hyper-parameters
    learning_rate: float = 5e-5
    batch_size: int = 32
    num_train_epochs: int = 3
    warmup_steps: int = 500
    weight_decay: float = 0.01

    # Surprise-driven growth controller
    max_layer_depth: int = 12
    surprise_coef: float = 0.85
    growth_threshold: float = 1.10

    # Logging
    log_interval: int = 100
    checkpoint_dir: str = "./checkpoints"

    # Undefined constants referenced elsewhere
    MAX_LAYER: int = max_layer_depth
    SURPRISE_COEF: float = surprise_coef


# Global singleton for convenience
CONFIG = Config()


# ----------------------------------------------------------------------
# Statistical utilities
# ----------------------------------------------------------------------
def moving_median(values: List[float], window: int) -> float:
    """
    Compute the median of the most recent ``window`` values in ``values``.
    If fewer than ``window`` values are available, the median of all
    provided values is returned.

    Args:
        values: List of numeric values (e.g., surprise scores).
        window: Size of the sliding window.

    Returns:
        Median of the selected subset of ``values`` as a ``float``.
    """
    if window <= 0:
        window = 1
    if not values:
        return 0.0

    recent = values[-window:] if len(values) >= window else values
    sorted_vals = sorted(recent)
    mid = len(sorted_vals) // 2
    if len(sorted_vals) % 2 == 0:
        return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0
    return float(sorted_vals[mid])


def median_absolute_deviation(values: List[float], window: int = 10) -> float:
    """
    Compute the median absolute deviation (MAD) of the most recent
    ``window`` values.  Useful for outlier detection in surprise scores.

    Args:
        values: List of numeric values.
        window: Size of the sliding window.

    Returns:
        MAD as a ``float``.
    """
    if not values:
        return 0.0
    recent = values[-window:] if len(values) >= window else values
    median = moving_median(recent, window)
    deviations = [abs(v - median) for v in recent]
    return moving_median(deviations, window)


def log_surprise(step: int, scores: List[float]) -> None:
    """
    Log the most recent surprise scores for diagnostic purposes.

    Args:
        step: Current training step or iteration number.
        scores: List of surprise scores observed so far.
    """
    recent = scores[-10:] if len(scores) >= 10 else scores
    print(f"[Step {step}] Recent surprise scores: {recent}")


def log_metrics(
    step: int,
    loss: Optional[float] = None,
    surprise: Optional[float] = None,
    metrics: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Emit a structured JSON-compatible log line containing loss, surprise,
    and any additional metrics.

    Args:
        step: Current training step.
        loss: Current loss value (optional).
        surprise: Latest surprise score (optional).
        metrics: Additional key-value pairs to log.
    """
    log_entry: Dict[str, Any] = {"step": step}
    if loss is not None:
        log_entry["loss"] = loss
    if surprise is not None:
        log_entry["surprise"] = surprise
    if metrics:
        log_entry.update(metrics)
    print("[LOG]", json.dumps(log_entry))


def set_seed(seed: int) -> None:
    """
    Initialize global random number generators to ensure reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # If NumPy is available, also seed it
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover
        pass


# ----------------------------------------------------------------------
# PyTorch-specific helpers
# ----------------------------------------------------------------------
try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False


def get_device() -> str:
    """
    Return the best available device string for PyTorch tensors.

    Returns:
        ``"cuda"`` if a GPU is available, otherwise ``"cpu"``.
    """
    if not _HAS_TORCH:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_tensor(data: Sequence[Union[int, float]]) -> "torch.Tensor":
    """
    Convert a sequence of numbers to a PyTorch tensor on the default device.

    Args:
        data: Sequence of numeric values.

    Returns:
        ``torch.Tensor`` on the selected device.
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for tensor conversion.")
    device = get_device()
    return torch.tensor(data, dtype=torch.float32, device=device)


def softmax(logits: "torch.Tensor") -> "torch.Tensor":
    """
    Apply a numerically stable softmax to the input logits.

    Args:
        logits: Input tensor (any shape).

    Returns:
        Tensor of probabilities with the same shape as ``logits``.
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for softmax computation.")
    logits_max = torch.max(logits)
    exp_shifted = torch.exp(logits - logits_max)
    return exp_shifted / torch.sum(exp_shifted, dim=-1, keepdim=True)


# ----------------------------------------------------------------------
# Growth controller for surprise-driven layer addition
# ----------------------------------------------------------------------
class GrowthController:
    """
    Simple controller that decides whether to add a new layer based on
    the latest surprise score.  It respects ``Config.max_layer_depth`` and
    uses ``Config.surprise_coef`` as a threshold for growth.
    """

    def __init__(self) -> None:
        self.current_depth: int = 1

    def add_layer(self, surprise: float) -> bool:
        """
        Attempt to add a layer if the surprise score exceeds the configured
        threshold relative to the current depth.

        Args:
            surprise: Normalised surprise score.

        Returns:
            ``True`` if a layer was added, ``False`` otherwise.
        """
        if self.current_depth >= CONFIG.max_layer_depth:
            return False
        # Growth condition: surprise > growth_threshold * current_depth
        if surprise > CONFIG.growth_threshold * self.current_depth:
            self.current_depth += 1
            return True
        return False

    def reset(self) -> None:
        """Reset the controller to depth 1."""
        self.current_depth = 1


# Instantiate a singleton growth controller
growth_controller = GrowthController()


# ----------------------------------------------------------------------
# Surprise-driven module
# ----------------------------------------------------------------------
class SurpriseModule:
    """
    Encapsulates surprise-score computation, buffering, and normalization.
    It maintains a fixed-size buffer of recent scores and provides a
    ``compute_surprise`` method that returns a normalised surprise value
    suitable for feeding the growth controller.
    """

    def __init__(self, buffer_size: int = 20) -> None:
        self.buffer: List[float] = []
        self.buffer_size = buffer_size

    def compute_surprise(self, new_score: float) -> float:
        """
        Incorporate a new surprise score, compute its normalised value,
        and return the normalised surprise.

        The normalisation uses a moving median and median absolute deviation
        (MAD) to robustly handle outliers.

        Args:
            new_score: Raw surprise score (e.g., log-likelihood improvement).

        Returns:
            Normalised surprise score as a ``float``.
        """
        # Append to buffer, keeping only the most recent entries
        self.buffer.append(new_score)
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)

        # Compute robust statistics
        median = moving_median(self.buffer, self.buffer_size)
        mad = median_absolute_deviation(self.buffer, self.buffer_size)

        # Normalise; protect against division by zero
        epsilon = 1e-9
        normalized = (new_score - median) / (mad + epsilon)

        # Optional: apply surprise coefficient scaling
        scaled = normalized * CONFIG.surprise_coef

        # Update growth controller if a new layer should be added
        if growth_controller.add_layer(scaled):
            log_surprise(step=0, scores=self.buffer)  # simple logging hook

        return scaled


# ----------------------------------------------------------------------
# Sequence generation utilities
# ----------------------------------------------------------------------
def sample_sequence(
    model: "SeedTransformer",
    length: int,
    start_token: int = 0,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
) -> List[int]:
    """
    Generate a token sequence by iteratively querying ``model``.
    The function starts with a single start token and samples the next
    token from the model's output distribution using temperature-scaled
    softmax probabilities.  Optional top-k truncation can be applied.

    Args:
        model: An instance of a class providing a ``forward`` method that
            accepts a list of token IDs and returns raw logits (``torch.Tensor``).
        length: Desired length of the generated token sequence.
        start_token: Token ID to begin generation (default ``0``).
        temperature: Controls randomness; higher values increase diversity.
            Must be ``> 0``.  ``1.0`` corresponds to the raw distribution.
        top_k: If provided, restrict sampling to the top ``k`` logits.

    Returns:
        List of token IDs representing the generated sequence.
    """
    if length <= 0:
        return []

    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for sequence sampling.")

    device = get_device()
    model.to(device)
    model.eval()

    input_ids: List[int] = [start_token]
    generated: List[int] = []

    for _ in range(length):
        with torch.no_grad():
            logits = model.forward(input_ids)  # type: torch.Tensor
        # Ensure we have a 1-D vector over the vocabulary
        logits = logits.squeeze(-1)

        # Temperature scaling
        if temperature != 1.0:
            logits = logits / temperature

        probs = softmax(logits)

        # Top-k filtering (optional)
        if top_k is not None:
            topk_vals, topk_idx = torch.topk(probs, top_k)
            probs = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_vals)

        # Convert probabilities to a Python list for random.choices
        prob_list = probs.tolist()
        if not prob_list:
            # Fallback to uniform distribution if something went wrong
            prob_list = [1.0 / len(probs)] * len(probs)

        next_token = random.choices(
            population=range(len(prob_list)), weights=prob_list, k=1
        )[0]

        generated.append(next_token)
        input_ids.append(next_token)

        # Enforce maximum sequence length
        if len(input_ids) >= CONFIG.max_seq_length:
            break

    return generated


# ----------------------------------------------------------------------
# Debugging and inspection utilities
# ----------------------------------------------------------------------
def inspect_tensor(tensor: "torch.Tensor", name: str = "tensor") -> None:
    """
    Print basic statistics about a PyTorch tensor for quick debugging.

    Args:
        tensor: Tensor to inspect.
        name: Optional label for the output.
    """
    if not _HAS_TORCH:
        print(f"[Inspect] Unable to inspect tensor: {name}")
        return

    print(f"[Inspect] {name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}")
    if tensor.numel() <= 100:
        print(f"[Inspect] Values: {tensor.tolist()}")
    else:
        print("[Inspect] (large tensor, showing first 10 values)")
        print(f"[Inspect] First 10 values: {tensor.flatten()[:10].tolist()}")


def dict_to_pretty_json(data: Dict[str, Any], indent: int = 2) -> str:
    """
    Convert a dictionary to a nicely indented JSON string.

    Args:
        data: Dictionary to serialize.
        indent: Number of spaces for indentation.

    Returns:
        JSON string representation.
    """
    try:
        import json

        return json.dumps(data, indent=indent, ensure_ascii=False)
    except Exception:  # pragma: no cover
        return json.dumps(data)


# ----------------------------------------------------------------------
# Configuration introspection and mutation
# ----------------------------------------------------------------------
def get_config_dict() -> Dict[str, Any]:
    """
    Return a deep copy of the current configuration as a plain dictionary.
    This is useful for serialization or passing configuration between
    processes without exposing the mutable ``CONFIG`` object.

    Returns:
        Dictionary mapping attribute names to their current values.
    """
    return {k: v for k, v in CONFIG.__dict__.items() if not k.startswith("__")}


def update_config(**kwargs: Any) -> None:
    """
    Dynamically update attributes of the global ``CONFIG`` instance.
    Only whitelisted attributes defined in ``Config`` are allowed to be
    modified, preventing accidental typos.

    Args:
        **kwargs: Keyword arguments corresponding to ``Config`` attributes.
    """
    allowed = {k for k in dir(Config) if not k.startswith("_")}
    for key, value in kwargs.items():
        if key in allowed:
            setattr(CONFIG, key, value)
        else:
            raise AttributeError(f"'{key}' is not a valid configuration attribute.")


# ----------------------------------------------------------------------
# End of module
# ----------------------------------------------------------------------