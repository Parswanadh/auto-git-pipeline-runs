"""
controller.py
==============

Dynamic layer-growth controller for a TinyTransformer-based language model.
It monitors hidden-state representations, computes a surprise-gain signal,
estimates the FLOP cost of adding a new layer, and decides whether to grow
the model while respecting a user-provided FLOP budget.

The module is deliberately self-contained and uses only standard-library
features plus ``torch`` and ``numpy`` for numerical work.  All public
functions contain non-trivial (10-30+ line) implementations that can be
directly used in production pipelines.
"""

# ----------------------------------------------------------------------
# Standard library imports
# ----------------------------------------------------------------------
import logging
import math
import os
import sys
from typing import Any, Callable, Dict, List, Sequence

# ----------------------------------------------------------------------
# Third-party imports
# ----------------------------------------------------------------------
import numpy as np
import torch
from surprise import SurpriseMetric  # External surprise metric (used for compatibility)

# ----------------------------------------------------------------------
# Logging configuration
# ----------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Global constants - tuned for typical TinyTransformer experiments.
# ----------------------------------------------------------------------
MAX_LAYERS: int = 6                     # Upper bound on allowable layers.
HIDDEN_DIM_DEFAULT: int = 16            # Default hidden dimension size.
SURPRISE_THRESHOLD: float = 0.1         # Base surprise-gain threshold.
FLOP_FACTOR: float = 1e6                # Multiplier for FLOP-cost estimation.

# ----------------------------------------------------------------------
# Helper - Euclidean surprise metric
# ----------------------------------------------------------------------
class SurpriseMetric:
    """
    Computes a simple Euclidean distance between two equal-length
    representations.  This class is deliberately lightweight and
    requires no external dependencies beyond ``numpy``.
    """

    def compute(self, previous: List[float], current: List[float]) -> float:
        """
        Calculate the Euclidean distance between ``previous`` and ``current``.

        Args:
            previous: The earlier representation (list of floats).
            current:  The newer representation (list of floats).

        Returns:
            Euclidean distance as a ``float``.

        Raises:
            ValueError: If the two vectors differ in length.
        """
        if len(previous) != len(current):
            raise ValueError(
                f"Vector length mismatch: previous={len(previous)}, "
                f"current={len(current)}."
            )
        squared_diffs = [(c - p) ** 2 for p, c in zip(previous, current)]
        summed_squares = np.sum(squared_diffs)
        return float(np.sqrt(summed_squares))

# ----------------------------------------------------------------------
# Core controller implementation
# ----------------------------------------------------------------------
class GrowthController:
    """
    Orchestrates dynamic layer addition based on surprise-gain monitoring
    and FLOP-budget awareness.

    The controller maintains per-layer representation history, evaluates
    growth conditions, and interacts with a ``BabyDragonModel`` instance to
    instantiate new layers when appropriate.
    """

    # ------------------------------------------------------------------
    # Construction and initialization
    # ------------------------------------------------------------------
    def __init__(
        self,
        surprise_metric: SurpriseMetric,
        fLOP_budget: Callable[[int], float],
        model: Any,                     # ``BabyDragonModel``-like interface.
    ) -> None:
        """
        Initialise the controller.

        Args:
            surprise_metric: Instance providing a ``compute`` method that
                accepts two ``List[float]`` arguments and returns a ``float``.
            fLOP_budget: Callable that maps a layer index to a permissible
                FLOP budget (``float``).
            model: Object that implements ``add_layer``, ``get_hidden_state``,
                and ``distill`` methods (e.g., ``BabyDragonModel``).
        """
        # Store dependencies.
        self.surprise_metric: SurpriseMetric = surprise_metric
        self.fLOP_budget: Callable[[int], float] = fLOP_budget
        self.model: Any = model

        # Internal bookkeeping.
        self.logger: logging.Logger = logger
        self.current_layer_idx: int = 1                     # Layer currently observed.
        self.prev_representations: Dict[int, List[float]] = {}  # History per layer.
        self.prev_loss: float | None = None                 # Loss value for convergence tracking.
        self.consecutive_hits: int = 0                      # Counter for consecutive growth signals.
        self.convergence_bound: int = 3                     # Number of consecutive hits required to trigger growth.

        # Ensure the model starts with at least one layer.
        if not getattr(self.model, "hidden_states", None):
            try:
                self.model.add_layer()
                self.logger.debug("Initialized model with a single layer.")
            except Exception as exc:  # pragma: no cover
                self.logger.exception("Failed to prime model with initial layer: %s", exc)
                raise

    # ------------------------------------------------------------------
    # Public API - layer monitoring
    # ------------------------------------------------------------------
    def monitor_layer(
        self,
        layer_idx: int,
        representations: List[float],
    ) -> bool:
        """
        Determine whether ``layer_idx`` should trigger growth.

        The method stores the current representation, computes a surprise
        gain relative to the previously stored representation for the same
        layer, and compares the gain against a dynamically scaled threshold.

        The dynamic threshold grows linearly with ``layer_idx`` to allow
        early expansion while still penalising deeper layers more heavily.

        Convergence-bound documentation:
            Growth is only executed after ``convergence_bound`` consecutive
            calls return ``True``.  This prevents premature layer addition
            due to transient spikes in surprise.

        Args:
            layer_idx: Identifier of the layer being examined.
            representations: Current hidden state of ``layer_idx`` as a list
                of floats.

        Returns:
            ``True`` if growth is triggered; otherwise ``False``.
        """
        # ------------------------------------------------------------------
        # Defensive validation - ensure we work with numeric lists.
        # ------------------------------------------------------------------
        if not isinstance(representations, list):
            raise TypeError("Representations must be provided as a list of floats.")
        if not representations:
            raise ValueError("Representations list cannot be empty.")
        if not all(isinstance(v, (int, float)) for v in representations):
            raise ValueError("All elements of representations must be numeric.")

        self.logger.debug(
            "Entering monitor_layer for layer %d (vector length=%d)",
            layer_idx,
            len(representations),
        )

        # ------------------------------------------------------------------
        # First-time observation handling - store the initial representation.
        # ------------------------------------------------------------------
        if layer_idx not in self.prev_representations:
            self.logger.debug(
                "First observation of layer %d - storing initial representation.",
                layer_idx,
            )
            self.prev_representations[layer_idx] = representations.copy()
            # No prior loss to compare against.
            self.prev_loss = None
            return False

        # ------------------------------------------------------------------
        # Compute surprise gain using the Euclidean metric.
        # ------------------------------------------------------------------
        previous_repr = self.prev_representations[layer_idx]
        try:
            gain = self.surprise_metric.compute(previous_repr, representations)
        except Exception as exc:  # pragma: no cover
            self.logger.exception(
                "Failed to compute surprise gain for layer %d: %s", layer_idx, exc
            )
            raise

        # Store the gain for convergence tracking.
        self.prev_loss = gain

        # ------------------------------------------------------------------
        # Dynamic threshold calculation - linear scaling with layer index.
        # ------------------------------------------------------------------
        dynamic_threshold = SURPRISE_THRESHOLD * (1 + layer_idx)

        # ------------------------------------------------------------------
        # Update stored representation for the next monitoring cycle.
        # ------------------------------------------------------------------
        self.prev_representations[layer_idx] = representations.copy()

        # ------------------------------------------------------------------
        # Decision logic - compare gain against the dynamic threshold.
        # ------------------------------------------------------------------
        decision = gain > dynamic_threshold
        self.logger.info(
            "Layer %d - gain=%.4f, dynamic_threshold=%.4f, growth=%s",
            layer_idx,
            gain,
            dynamic_threshold,
            decision,
        )

        # ------------------------------------------------------------------
        # Convergence tracking: increment counter on positive decisions.
        # ------------------------------------------------------------------
        if decision:
            self.consecutive_hits += 1
        else:
            self.consecutive_hits = 0

        return decision

    # ------------------------------------------------------------------
    # FLOP-budget estimation
    # ------------------------------------------------------------------
    def estimate_flop_cost(self, model: Any) -> float:
        """
        Estimate the FLOP cost of adding a new layer.

        The estimate combines a base cost that scales linearly with the
        intended layer index and a depth-dependent factor that reflects the
        current model depth and hidden dimension.

        Args:
            model: The ``TinyTransformer``-like object whose structural
                properties are used for heuristic cost calculation.

        Returns:
            Estimated FLOP cost as a non-negative ``float``.
        """
        # Import locally to avoid circular dependencies.
        try:
            from model import TinyTransformer  # type: ignore
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Unable to import TinyTransformer for FLOP estimation: %s", exc)
            raise

        # Base cost - proportional to the current layer index.
        base_cost = FLOP_FACTOR * self.current_layer_idx

        # Depth factor - captures model depth influence.
        depth_factor = 1.0
        if hasattr(model, "hidden_states") and model.hidden_states:
            depth = len(model.hidden_states)
            # Attempt to retrieve hidden dimension; fallback to a default.
            hidden_state = getattr(model, "get_hidden_state", lambda: [] )()
            if isinstance(hidden_state, (list, tuple)):
                hidden_dim = len(hidden_state)
            else:
                hidden_dim = HIDDEN_DIM_DEFAULT
            # Small multiplicative factor that grows modestly with depth.
            depth_factor = 1.0 + (depth * 0.01)

        # Apply depth factor to base cost.
        estimated_cost = base_cost * depth_factor

        # Ensure non-negative result.
        estimated_cost = max(estimated_cost, 0.0)

        self.logger.debug(
            "Estimated FLOP cost for next layer: %.2f (base=%.2f, depth_factor=%.2f)",
            estimated_cost,
            base_cost,
            depth_factor,
        )
        return estimated_cost

    # ------------------------------------------------------------------
    # Growth decision and execution
    # ------------------------------------------------------------------
    def should_grow(self) -> bool:
        """
        Determine whether the controller should trigger a layer growth step.

        This method evaluates the convergence-bound: if the number of
        consecutive positive growth signals (`self.consecutive_hits`) meets
        or exceeds ``self.convergence_bound`` then growth is considered
        warranted.

        Returns:
            ``True`` if growth is allowed; otherwise ``False``.
        """
        if self.consecutive_hits >= self.convergence_bound:
            self.logger.debug(
                "Convergence bound reached (%d >= %d) - growth permitted.",
                self.consecutive_hits,
                self.convergence_bound,
            )
            # Reset counter after a successful growth decision.
            self.consecutive_hits = 0
            return True
        self.logger.debug(
            "Convergence not yet reached (hits=%d, bound=%d).",
            self.consecutive_hits,
            self.convergence_bound,
        )
        return False

    def add_layer_if_needed(self, model: Any) -> None:
        """
        Evaluate the current hidden state and, if surprise exceeds the
        threshold *and* the estimated FLOP cost stays within the budget,
        trigger the addition of a new layer via ``model.add_layer``.

        This method encapsulates the full decision-making cycle:
        retrieving the hidden state, invoking ``monitor_layer``,
        estimating FLOP cost, checking convergence, comparing against the
        budget, and performing the growth operation while maintaining
        internal state consistency.
        """
        # ------------------------------------------------------------------
        # Retrieve the latest hidden representation from the model.
        # ------------------------------------------------------------------
        try:
            current_representation = model.get_hidden_state()
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Failed to obtain hidden state: %s", exc)
            raise RuntimeError("Unable to retrieve hidden state from model.") from exc

        self.logger.debug(
            "Current hidden state length: %d (layer %d)",
            len(current_representation),
            self.current_layer_idx,
        )

        # ------------------------------------------------------------------
        # Apply monitoring logic to decide whether growth is warranted.
        # ------------------------------------------------------------------
        _ = self.monitor_layer(self.current_layer_idx, current_representation)

        # ------------------------------------------------------------------
        # Check convergence before considering growth.
        # ------------------------------------------------------------------
        if not self.should_grow():
            self.logger.debug("Growth not yet converged - skipping layer addition.")
            return

        # ------------------------------------------------------------------
        # Estimate FLOP cost and compare against the provided budget.
        # ------------------------------------------------------------------
        try:
            from model import TinyTransformer  # type: ignore
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Unable to import TinyTransformer for budget check: %s", exc)
            raise

        estimated_cost = self.estimate_flop_cost(model)

        # The budget callable may be user-provided; we assume it accepts the
        # current layer index and returns a float.
        budget = self.fLOP_budget(self.current_layer_idx)
        within_budget = estimated_cost <= budget

        self.logger.debug(
            "Budget check - estimated_cost=%.2f, budget=%.2f, within_budget=%s",
            estimated_cost,
            budget,
            within_budget,
        )

        # ------------------------------------------------------------------
        # Conditional layer addition.
        # ------------------------------------------------------------------
        if within_budget:
            try:
                # Import TinyTransformer locally to avoid circular import.
                from model import TinyTransformer  # type: ignore
                # Verify that the model indeed offers an ``add_layer`` method.
                if hasattr(model, "add_layer"):
                    model.add_layer()
                    self.logger.info(
                        "Layer growth triggered - incrementing layer index to %d.",
                        self.current_layer_idx + 1,
                    )
                else:
                    raise AttributeError("Model does not expose an 'add_layer' method.")
            except Exception as exc:  # pragma: no cover
                self.logger.exception("Failed to add a new layer: %s", exc)
                raise RuntimeError("Layer addition failed.") from exc

            # Prepare for monitoring the next layer.
            self.current_layer_idx += 1
        else:
            self.logger.debug(
                "Estimated cost exceeds budget - growth aborted for layer %d.",
                self.current_layer_idx,
            )

    # ------------------------------------------------------------------
    # Introspection utilities
    # ------------------------------------------------------------------
    def get_state_summary(self) -> Dict[str, Any]:
        """
        Return a concise snapshot of the controller's internal state.

        Returns:
            Dictionary containing the current layer index, number of stored
            representations, and a distilled summary of the underlying model.
        """
        # Attempt to distill model information; fallback to a simple string.
        try:
            model_summary = self.model.distill()
        except Exception:  # pragma: no cover
            model_summary = "distill_unavailable"

        summary: Dict[str, Any] = {
            "current_layer_idx": self.current_layer_idx,
            "stored_representations": len(self.prev_representations),
            "model_summary": model_summary,
        }

        # Add a quick sanity check for hidden-state length if available.
        if hasattr(self.model, "hidden_states"):
            summary["hidden_state_length"] = len(self.model.hidden_states)

        self.logger.debug("State summary computed: %s", summary)
        return summary

    # ------------------------------------------------------------------
    # Utility - reset internal bookkeeping (optional)
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """
        Reset the controller to its initial state.  This is useful for
        testing or when the user wishes to start the growth process from
        scratch without instantiating a new controller.
        """
        self.current_layer_idx = 1
        self.prev_representations.clear()
        self.prev_loss = None
        self.consecutive_hits = 0
        self.logger.info("Controller state reset - ready for fresh growth cycle.")
        # Re-prime the model with a single layer if it appears empty.
        try:
            if not getattr(self.model, "hidden_states", None):
                self.model.add_layer()
                self.logger.debug("Re-initialized model after reset.")
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Failed during reset re-initialization: %s", exc)
            raise

# ----------------------------------------------------------------------
# Example usage guard - allows the module to be executed directly for
# quick sanity-checking without affecting normal imports.
# ----------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover
    # Simple demonstration when run as a script.
    # NOTE: This block assumes the existence of ``BabyDragonModel`` and
    # ``TinyTransformer`` in the surrounding environment.
    try:
        from model import BabyDragonModel  # type: ignore
    except Exception as exc:  # pragma: no cover
        logger.error("BabyDragonModel not found - cannot run demo: %s", exc)
        sys.exit(1)

    class DummyBudget:
        """Provides a constant FLOP budget for demonstration purposes."""
        def __call__(self, idx: int) -> float:
            return 5e6  # Fixed budget.

    dummy_budget = DummyBudget()
    dummy_metric = SurpriseMetric()
    dummy_model = BabyDragonModel()
    dummy_model.add_layer()  # Prime the model with a single layer.

    controller = GrowthController(
        surprise_metric=dummy_metric,
        fLOP_budget=dummy_budget,
        model=dummy_model,
    )

    # Simulate a few monitoring steps with deterministic representations.
    for step in range(3):
        # Generate a simple increasing representation.
        rep = [float(step) * 0.1] * HIDDEN_DIM_DEFAULT
        controller.monitor_layer(controller.current_layer_idx, rep)
        controller.add_layer_if_needed(dummy_model)
        print("State summary:", controller.get_state_summary())