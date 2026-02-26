"""gating_module.py

Implements the gating mechanism for dynamic depth expansion in the
DynamicDepthGatingTransformer architecture. The module provides a
threshold constant, a utility to apply a boolean mask to a list of
layers, an uncertainty-driven gating module, and the constant
GATING_THRESHOLD.
"""

from __future__ import annotations
from typing import List, Any

# Lazy import with mock if torch is not available
try:
    import torch
except ImportError:
    # Minimal mock to allow import without pulling in full PyTorch
    class _MockTorch:
        tensor = lambda *a, **k: None  # noqa: E731
        BoolTensor = bool  # noqa: E731
    torch = _MockTorch()  # type: ignore

GATING_THRESHOLD: float = 0.5

class UncertaintyEstimator:
    pass

def apply_mask(mask: torch.BoolTensor, layers: List[Any]) -> List[Any]:
    """Apply a boolean mask to a list of layers, returning only the active ones.

    Args:
        mask: Boolean tensor of shape (num_layers,) indicating which layers to keep.
        layers: List of transformer encoder layers.

    Returns:
        List of layers corresponding to True entries in ``mask``.
    """
    if mask.dim() != 1:
        raise ValueError("Mask must be 1-dimensional")
    return [layer for keep, layer in zip(mask.tolist(), layers) if keep]


class GatingModule:
    """Dynamic gating module that decides, per token, whether additional
    transformer layers should be activated based on an uncertainty signal.

    The module wraps an :class:`UncertaintyEstimator` and a configurable
    threshold.  The ``gate`` method converts an uncertainty tensor into a
    boolean mask that can be fed to :func:`apply_mask` to select the
    appropriate layers.

    Args:
        uncertainty_estimator: An instance of :class:`UncertaintyEstimator`
            used to compute per-token uncertainty scores.
        threshold: Decision threshold for converting uncertainty scores into
            activation flags.  Defaults to :data:`GATING_THRESHOLD`.
    """

    def __init__(self, uncertainty_estimator: UncertaintyEstimator, threshold: float = GATING_THRESHOLD) -> None:
        """Initialize the gating module.

        Args:
            uncertainty_estimator: Pre-trained uncertainty estimator.
            threshold: Activation threshold; higher values require higher
                uncertainty to trigger additional layers.
        """
        self.uncertainty_estimator = uncertainty_estimator
        self.threshold = threshold

    def gate(self, uncertainty: torch.Tensor) -> torch.BoolTensor:
        """Convert uncertainty scores into a boolean activation mask.

        The mask indicates which tokens should be processed by additional
        encoder layers.  Tokens with uncertainty greater than ``self.threshold``
        are marked as active.

        Args:
            uncertainty: Tensor of shape ``(... )`` containing uncertainty
                scores, typically per token.

        Returns:
            Boolean tensor of the same shape as ``uncertainty`` where
            ``True`` denotes an active token.
        """
        return uncertainty > self.threshold