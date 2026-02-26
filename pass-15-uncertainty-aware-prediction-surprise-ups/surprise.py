# surprise.py
"""
Uncertainty-aware surprise encoder for the Baby Dragon AI.

This module maintains per-layer hidden-state buffers, computes Mahalanobis
novelty distances, combines them with token-level prediction entropy, and
produces a normalized surprise score.  It is designed to be robust to
missing third-party dependencies and to expose a stable public API for the
training loop.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Union, Any
import sys

# --------------------------------------------------------------------------- #
#   Dependency fallbacks
# --------------------------------------------------------------------------- #
# PyTorch is required for the core functionality.  If it cannot be imported,
# we raise a clear error because the module cannot function without it.
try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError("torch is required for surprise.py") from exc

# NumPy is used only for optional statistical utilities; we provide a minimal
# pure-Python fallback if the import fails.
try:
    import numpy as np
except ImportError:  # pragma: no cover
    # Very small subset of numpy needed for the fallback - we simply use
    # Python lists and the built-in sum/len functions.
    np = None  # type: ignore[assignment]

# --------------------------------------------------------------------------- #
#   Configuration handling
# --------------------------------------------------------------------------- #
# The training framework supplies a ``Config`` object.  If it cannot be
# imported we create a minimal stub that mimics the required attributes.
try:
    from config import Config
except ImportError:  # pragma: no cover
    class _MissingConfig:  # pragma: no cover
        """Fallback when the real Config is unavailable."""

        # These defaults are deliberately conservative; they can be overridden
        # by the real Config at runtime.
        VOCAB_SIZE: int = 30522
        MAX_SEQ_LENGTH: int = 512
        NUM_HEADS: int = 12
        FEEDFORWARD_DIM: int = 3072
        DROPOUT: float = 0.1
        MAX_LAYER: int = 12
        SURPRISE_COEF: float = 0.05
        BUFFER_SIZE: int = 50
        HIDDEN_SIZE: int = 768
        NOVELTY_WEIGHT: float = 0.5
        ENTROPY_WEIGHT: float = 0.5

    Config = _MissingConfig  # type: ignore[assignment]

# --------------------------------------------------------------------------- #
#   Helper utilities
# --------------------------------------------------------------------------- #
def _safe_covariance(matrix: torch.Tensor, bias: bool = False) -> torch.Tensor:
    """
    Compute a regularised covariance matrix using PyTorch.
    This wrapper centralises the epsilon-regularisation logic.
    """
    eps: float = 1e-6
    n: int = matrix.size(0)
    if n <= 1:
        # Return a small identity matrix when insufficient samples are present.
        return torch.eye(matrix.size(1), device=matrix.device) * eps

    mean: torch.Tensor = torch.mean(matrix, dim=0)
    centered_data: torch.Tensor = matrix - mean
    cov: torch.Tensor = torch.matmul(centered_data.T, centered_data)
    cov = cov / (n - 1 if not bias else n)
    cov = cov + eps * torch.eye(cov.size(0), device=cov.device)
    return cov


def _moving_median(values: List[float], window: int = 10) -> float:
    """
    Compute the median of the last ``window`` elements, falling back to a
    simple arithmetic mean when the slice is empty.
    """
    if not values:
        return 0.0
    slice_ = values[-window:]
    if not slice_:
        return 0.0
    if len(slice_) == 1:
        return slice_[0]
    # Use Python's built-in sorted for deterministic median calculation.
    sorted_slice = sorted(slice_)
    mid = len(sorted_slice) // 2
    if len(sorted_slice) % 2 == 0:
        return (sorted_slice[mid - 1] + sorted_slice[mid]) / 2.0
    else:
        return sorted_slice[mid]


# --------------------------------------------------------------------------- #
#   Core module
# --------------------------------------------------------------------------- #
class SurpriseModule:
    """
    Encapsulates the surprise-encoding logic.

    Responsibilities:
      * Maintain a rolling buffer of hidden states per transformer layer.
      * Track running statistics (mean, covariance) for each layer.
      * Compute Mahalanobis novelty distances.
      * Convert logits to prediction entropy.
      * Aggregate and normalise surprise scores.
    """

    # --------------------------------------------------------------------- #
    #   Construction / public API
    # --------------------------------------------------------------------- #
    def __init__(self, config: Config, buffer_size: int = None) -> None:
        """
        Initialise the surprise module.

        Args:
            config: Global configuration object.
            buffer_size: Maximum number of hidden-state samples stored per layer.
                         If None, uses config.BUFFER_SIZE.
        """
        self.config: Config = config
        if buffer_size is None:
            buffer_size = config.BUFFER_SIZE
        self.buffer_size: int = buffer_size

        # -----------------------------------------------------------------
        #   Per-layer buffers and statistics
        # -----------------------------------------------------------------
        self.layer_buffers: Dict[int, List[torch.Tensor]] = {
            layer_idx: [] for layer_idx in range(config.MAX_LAYER)
        }
        self.layer_stats: Dict[int, Dict[str, torch.Tensor]] = {
            layer_idx: {"mean": None, "cov": None} for layer_idx in range(config.MAX_LAYER)
        }

        # -----------------------------------------------------------------
        #   Score tracking and hyper-parameters
        # -----------------------------------------------------------------
        self.score_history: List[float] = []
        self.novelty_weight: float = getattr(config, "NOVELTY_WEIGHT", 0.5)
        self.entropy_weight: float = getattr(config, "ENTROPY_WEIGHT", 0.5)
        self.last_logits: Union[torch.Tensor, None] = None

        # -----------------------------------------------------------------
        #   Internal bookkeeping for normalisation
        # -----------------------------------------------------------------
        self._normalisation_window: int = 10  # number of recent scores to consider

    # --------------------------------------------------------------------- #
    #   Buffer management
    # --------------------------------------------------------------------- #
    def _update_layer_buffer(self, layer_idx: int, hidden: torch.Tensor) -> None:
        """
        Append a new hidden-state sample to the buffer for ``layer_idx`` and
        recompute its statistics when the buffer reaches ``buffer_size``.
        """
        buf: List[torch.Tensor] = self.layer_buffers[layer_idx]
        buf.append(hidden)

        # Trim excess entries to respect the fixed capacity.
        while len(buf) > self.buffer_size:
            buf.pop(0)

        # When enough samples are collected, compute and store statistics.
        if len(buf) >= 2:
            stacked: torch.Tensor = torch.stack(buf, dim=0)
            mean: torch.Tensor = stacked.mean(dim=0)
            cov: torch.Tensor = _safe_covariance(stacked, bias=False)
            self.layer_stats[layer_idx] = {"mean": mean, "cov": cov}
        else:
            self.layer_stats[layer_idx] = {"mean": None, "cov": None}

    # --------------------------------------------------------------------- #
    #   Public wrapper for external callers (e.g., the trainer)
    # --------------------------------------------------------------------- #
    def update_buffer(self, layer_idx: int, hidden: torch.Tensor) -> None:
        """
        Public method that forwards to the internal ``_update_layer_buffer``.
        It is called by the trainer to keep the rolling buffers fresh
        without exposing the private implementation details.
        """
        self._update_layer_buffer(layer_idx, hidden)

    # --------------------------------------------------------------------- #
    #   Novelty distance
    # --------------------------------------------------------------------- #
    def _mahalanobis_distance(self, layer_idx: int, hidden: torch.Tensor) -> float:
        """
        Calculate the Mahalanobis distance of ``hidden`` to the stored
        distribution for ``layer_idx``.  If statistics are unavailable,
        the method returns ``0.0`` to avoid breaking the aggregation pipeline.
        """
        stats: Dict[str, torch.Tensor] = self.layer_stats[layer_idx]
        if stats["mean"] is None or stats["cov"] is None:
            return 0.0

        # Center the sample.
        diff: torch.Tensor = hidden - stats["mean"]

        # Invert the covariance matrix safely.
        try:
            inv_cov: torch.Tensor = torch.linalg.inv(stats["cov"])
        except RuntimeError:  # singular matrix guard
            return 0.0

        # Quadratic form: xᵀ Σ⁻¹ x
        quad_form: torch.Tensor = diff @ inv_cov @ diff

        # Convert the scalar result to a Python float.
        return float(quad_form.item())

    # --------------------------------------------------------------------- #
    #   Prediction entropy
    # --------------------------------------------------------------------- #
    def _prediction_entropy(self, logits: torch.Tensor) -> float:
        """
        Convert raw logits to a probability distribution and compute Shannon
        entropy.  The implementation is deliberately defensive:
          * Applies a stable softmax.
          * Adds a tiny epsilon to avoid log(0).
          * Returns a Python ``float`` for downstream arithmetic.
        """
        probs: torch.Tensor = torch.softmax(logits, dim=-1)
        epsilon: float = 1e-12
        log_probs: torch.Tensor = torch.log(probs + epsilon)
        entropy: torch.Tensor = -(probs * log_probs).sum()
        return float(entropy.item())

    # --------------------------------------------------------------------- #
    #   Main surprise computation
    # --------------------------------------------------------------------- #
    def compute_surprise(
        self, hidden_states: List[torch.Tensor], logits: torch.Tensor
    ) -> float:
        """
        Compute a normalised surprise score for the current forward pass.

        The algorithm follows these steps:
          1. Validate the number of hidden states matches ``MAX_LAYER``.
          2. Update each layer's rolling buffer.
          3. Compute per-layer novelty (Mahalanobis) and entropy contributions.
          4. Aggregate contributions using configured weights.
          5. Normalise the raw score using a moving median of recent scores.
          6. Store the normalised score for future reference and return it.

        Args:
            hidden_states: List of tensors, one per transformer layer.
            logits: Token-level logits produced by the model head.

        Returns:
            A ``float`` representing the normalised surprise score.
        """
        if len(hidden_states) != self.config.MAX_LAYER:
            raise ValueError(
                f"Expected {self.config.MAX_LAYER} hidden states, got {len(hidden_states)}."
            )

        # -----------------------------------------------------------------
        #   1️⃣  Buffer updates
        # -----------------------------------------------------------------
        for layer_idx, hidden in enumerate(hidden_states):
            self._update_layer_buffer(layer_idx, hidden)

        # -----------------------------------------------------------------
        #   2️⃣  Per-layer surprise contributions
        # -----------------------------------------------------------------
        layer_scores: List[float] = []
        for layer_idx, hidden in enumerate(hidden_states):
            novelty: float = self._mahalanobis_distance(layer_idx, hidden)
            entropy: float = self._prediction_entropy(logits)
            layer_score: float = (
                self.novelty_weight * novelty + self.entropy_weight * entropy
            )
            layer_scores.append(layer_score)

        # -----------------------------------------------------------------
        #   3️⃣  Raw surprise aggregation
        # -----------------------------------------------------------------
        raw_surprise: float = sum(layer_scores)

        # -----------------------------------------------------------------
        #   4️⃣  Normalisation using moving median
        # -----------------------------------------------------------------
        recent_history: List[float] = self.score_history[-self._normalisation_window :] + [raw_surprise]
        median: float = _moving_median(recent_history, window=self._normalisation_window)
        normalized: float = raw_surprise / (median + 1e-9) if median > 0 else raw_surprise

        # -----------------------------------------------------------------
        #   5️⃣  History bookkeeping
        # -----------------------------------------------------------------
        self.score_history.append(normalized)
        # Keep the history length bounded to avoid unbounded growth.
        if len(self.score_history) > 10_000:
            self.score_history.pop(0)

        # -----------------------------------------------------------------
        #   6️⃣  Store logits for the next entropy calculation
        # -----------------------------------------------------------------
        self.last_logits = logits.detach().clone()

        return normalized

    # --------------------------------------------------------------------- #
    #   Introspection helpers (useful for debugging)
    # --------------------------------------------------------------------- #
    def get_buffer_stats(self) -> Dict[int, Tuple[int, int]]:
        """
        Return a dictionary mapping each layer index to a tuple
        ``(current_buffer_length, buffer_capacity)``.
        """
        stats: Dict[int, Tuple[int, int]] = {}
        for layer_idx, buf in self.layer_buffers.items():
            stats[layer_idx] = (len(buf), self.buffer_size)
        return stats

    def get_current_score_history(self) -> List[float]:
        """
        Return a shallow copy of the stored surprise-score history.
        """
        return list(self.score_history)

    # --------------------------------------------------------------------- #
    #   Utility for resetting internal state (e.g., at epoch boundaries)
    # --------------------------------------------------------------------- #
    def reset(self) -> None:
        """
        Clear all internal buffers and history.  This method is idempotent.
        """
        for layer_idx in range(self.config.MAX_LAYER):
            self.layer_buffers[layer_idx].clear()
            self.layer_stats[layer_idx] = {"mean": None, "cov": None}
        self.score_history.clear()
        self.last_logits = None


# --------------------------------------------------------------------------- #
#   Example usage (guarded to avoid execution on import)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":  # pragma: no cover
    # Simple sanity-check when the module is executed directly.
    dummy_cfg = Config()
    dummy_cfg.MAX_LAYER = 2
    dummy_cfg.BUFFER_SIZE = 5
    dummy_cfg.NOVELTY_WEIGHT = 0.3
    dummy_cfg.ENTROPY_WEIGHT = 0.7

    dummy_module = SurpriseModule(dummy_cfg)
    dummy_hidden = [torch.randn(1, dummy_cfg.HIDDEN_SIZE) for _ in range(dummy_cfg.MAX_LAYER)]
    dummy_logits = torch.randn(1, dummy_cfg.VOCAB_SIZE)

    score = dummy_module.compute_surprise(dummy_hidden, dummy_logits)
    print(f"Computed surprise score: {score}")