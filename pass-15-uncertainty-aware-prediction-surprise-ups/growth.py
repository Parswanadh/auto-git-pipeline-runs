# growth.py
# -*- coding: utf-8 -*-
"""
Dynamic transformer layer growth controller.

This module provides:
* A robust ``SurpriseModule`` implementation that can operate with or without
  NumPy.
* A ``GrowthController`` that evaluates surprise scores and conditionally
  expands the model depth.
* A ``Trainer`` that orchestrates training steps, surprise computation,
  and growth scheduling.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

# ----------------------------------------------------------------------
# Optional NumPy handling
# ----------------------------------------------------------------------
try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    # Minimal pure-Python fallback that mimics the subset of NumPy used below.
    class _NumpyFallback:  # pylint: disable=invalid-name
        """Very small NumPy-like wrapper for pure-Python fallback."""

        @staticmethod
        def array(seq: Sequence[float]) -> List[float]:  # type: ignore[return-value]
            """Wrap a sequence into a list (no copying needed)."""
            return list(seq)  # type: ignore[return-value]

        @staticmethod
        def mean(seq: Sequence[float]) -> float:  # type: ignore[return-value]
            return sum(seq) / len(seq) if seq else 0.0

        @staticmethod
        def std(seq: Sequence[float], ddof: int = 0) -> float:  # type: ignore[return-value]
            n = len(seq)
            if n <= 1:
                return 0.0
            m = sum(seq) / n
            var = sum((x - m) ** 2 for x in seq) / (n - ddof)
            return var ** 0.5

        @staticmethod
        def array_std(seq: Sequence[float], ddof: int = 1) -> float:  # type: ignore[return-value]
            return _NumpyFallback.std(seq, ddof)

    np = _NumpyFallback()  # type: ignore

# ----------------------------------------------------------------------
# Project-specific imports
# ----------------------------------------------------------------------
try:
    from surprise import SurpriseModule  # type: ignore
except ImportError:  # pragma: no cover
    # Provide a fully functional placeholder that matches the expected API.
    class SurpriseModule:  # pylint: disable=invalid-name
        """
        Stand-in for the external ``SurpriseModule``.

        It implements ``compute_surprise`` using the same algorithm as the
        reference implementation, falling back to pure-Python when NumPy is
        unavailable.
        """

        def __init__(self) -> None:
            self.last_score: float = 0.0

        def compute_surprise(self, scores: List[float]) -> float:
            """
            Compute a surprise score from a list of individual scores.

            Algorithm (compatible with the reference):
            1. Convert ``scores`` to a NumPy array if possible.
            2. Compute mean and unbiased standard deviation.
            3. Normalise each score as ``(x - mean) / std``.
            4. Return the mean of the normalised scores.
            """
            if not scores:
                return 0.0

            # Use NumPy if available; otherwise fall back to pure Python.
            if np is not None:
                arr = np.array(scores)  # type: ignore[arg-type]
                mean_val = float(arr.mean())
                std_val = float(arr.std(ddof=1))
            else:
                # Pure-Python fallback.
                mean_val = _NumpyFallback.mean(scores)
                std_val = _NumpyFallback.array_std(scores, ddof=1)

            if std_val <= 0.0:
                return 0.0

            normalised = [(float(x) - mean_val) / std_val for x in scores]
            return sum(normalised) / len(normalised)

    # Export the placeholder under the expected name.
    SurpriseModule = SurpriseModule  # pylint: disable=redefined-name

# ----------------------------------------------------------------------
# Configuration import and constant exposure
# ----------------------------------------------------------------------
try:
    from config import Config  # type: ignore
except ImportError:  # pragma: no cover
    raise ImportError(
        "Config could not be imported. Ensure a config module is available."
    )

# Expose required configuration constants; fall back to sensible defaults.
MAX_LAYERS: int = getattr(Config, "MAX_LAYERS", 10)
GROWTH_THRESHOLD: float = 1.5
DEFAULT_GROWTH_INTERVAL: int = 3

# ----------------------------------------------------------------------
# Logging configuration
# ----------------------------------------------------------------------
LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:  # pragma: no cover
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s - %(message)s"
    )
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)

# ----------------------------------------------------------------------
# Core model definition import
# ----------------------------------------------------------------------
try:
    from seed_transformer import SeedTransformer  # type: ignore
except ImportError:  # pragma: no cover
    raise ImportError(
        "SeedTransformer could not be imported. Ensure it is available in"
        " the project's Python path."
    )

# ----------------------------------------------------------------------
# SurpriseModule augmentation (ensures robust compute_surprise)
# ----------------------------------------------------------------------
def _augment_surprise_module() -> None:
    """
    Replace or augment the ``compute_surprise`` method of ``SurpriseModule``
    with a version that guarantees deterministic behaviour, proper handling
    of empty inputs, and unbiased scaling.
    """
    original = getattr(SurpriseModule, "compute_surprise", None)

    def compute_surprise(  # pylint: disable=unused-argument
        self, scores: List[float]
    ) -> float:
        """
        Compute surprise from a list of scores.

        The method follows the reference algorithm:
        * Convert to a NumPy array when possible.
        * Compute mean and unbiased standard deviation.
        * Normalise each score as ``(x - mean) / std``.
        * Return the average of the normalised scores.
        """
        if not scores:
            return 0.0

        # Convert to array if NumPy is present.
        if np is not None:
            arr = np.array(scores)  # type: ignore[arg-type]
            mean_val = float(arr.mean())
            std_val = float(arr.std(ddof=1))
        else:
            # Pure-Python fallback.
            mean_val = _NumpyFallback.mean(scores)
            std_val = _NumpyFallback.array_std(scores, ddof=1)

        if std_val <= 0.0:
            return 0.0

        normalised = [(float(x) - mean_val) / std_val for x in scores]
        return sum(normalised) / len(normalised)

    # Attach the method if it does not already exist or replace it.
    if not hasattr(SurpriseModule, "compute_surprise") or original is None:
        setattr(SurpriseModule, "compute_surprise", compute_surprise)  # type: ignore[attr-defined]
    else:
        setattr(SurpriseModule, "compute_surprise", compute_surprise)  # type: ignore[attr-defined]

_augment_surprise_module()

# ----------------------------------------------------------------------
# Growth controller implementation
# ----------------------------------------------------------------------
class GrowthController:
    """
    Controls dynamic addition of transformer layers based on surprise scores.

    The controller maintains a sliding buffer of recent scores, evaluates
    whether the average score exceeds ``GROWTH_THRESHOLD`` while respecting
    the configured growth interval and maximum depth, and mutates the model
    to add a new layer when appropriate.
    """

    # ------------------------------------------------------------------
    # Construction and initialization
    # ------------------------------------------------------------------
    def __init__(self, config: Config, surprise_module: SurpriseModule) -> None:
        """
        Initialise the controller.

        Parameters
        ----------
        config: Config
            Global configuration object containing all hyper-parameters.
        surprise_module: SurpriseModule
            Instance used to compute surprise scores.
        """
        self.config: Config = config
        self.surprise_module: SurpriseModule = surprise_module

        # Validate that required configuration attributes exist.
        required_attrs = [
            "MAX_LAYERS",
            "growth_interval",
            "hidden_size",
            "num_layers",
            "surprise_coef",
            "reward_coef",
            "buffer_size",
            "checkpoint_dir",
        ]
        missing = [attr for attr in required_attrs if not hasattr(config, attr)]
        if missing:
            raise AttributeError(f"Config missing required attributes: {missing}")

        # Current depth of the model.
        self.current_layers: int = config.num_layers

        # Track the last step at which growth was evaluated.
        self.last_growth_step: int = 0

        # Buffer for recent surprise scores.
        self._surprise_buffer: List[float] = []
        self._buffer_maxlen: int = getattr(config, "surprise_buffer_size", 100)

        LOGGER.debug(
            "GrowthController initialized (layers=%d, MAX_LAYERS=%d)",
            self.current_layers,
            config.MAX_LAYERS,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def should_grow(self, current_layers: int, surprise: float) -> bool:
        """
        Decide whether the model should grow an additional layer.

        Growth occurs when:
        * The average surprise score exceeds ``GROWTH_THRESHOLD``.
        * The current depth is below ``MAX_LAYERS``.
        * The evaluation step aligns with the configured ``growth_interval``.

        Parameters
        ----------
        current_layers: int
            Current number of layers in the model.
        surprise: float
            The most recent surprise score (typically the aggregated value).

        Returns
        -------
        bool
            ``True`` if growth should be performed, otherwise ``False``.
        """
        # 1. Enforce growth interval.
        interval_ok = (current_layers % self.config.growth_interval) == 0

        # 2. Depth limit check.
        depth_ok = current_layers < self.config.MAX_LAYERS

        # 3. Buffer management.
        self._surprise_buffer.append(surprise)
        if len(self._surprise_buffer) > self._buffer_maxlen:
            self._surprise_buffer.pop(0)

        # 4. Compute average surprise over the buffer.
        avg_surprise = self._aggregate_surprise(self._surprise_buffer)

        # 5. Combine all conditions.
        growth_allowed = (
            avg_surprise > GROWTH_THRESHOLD
            and depth_ok
            and interval_ok
        )

        LOGGER.debug(
            "Growth check: avg_surprise=%.3f > %.3f, depth=%d < %d, interval_ok=%s",
            avg_surprise,
            GROWTH_THRESHOLD,
            current_layers,
            self.config.MAX_LAYERS,
            interval_ok,
        )
        return growth_allowed

    def add_layer(self, model: SeedTransformer) -> None:
        """
        Expand ``model`` by one transformer layer.

        The procedure:
        1. Creates a new configuration with ``num_layers`` incremented.
        2. Instantiates a new ``SeedTransformer`` using the new config.
        3. Copies overlapping weights from the original model.
        4. Loads the mixed state back into the original model.
        5. Updates internal counters and persists a checkpoint if configured.

        Parameters
        ----------
        model: SeedTransformer
            The model to be expanded.
        """
        # 1. Guard against exceeding the maximum allowed depth.
        if self.current_layers >= self.config.MAX_LAYERS:
            LOGGER.warning(
                "Growth aborted: current depth (%d) reached MAX_LAYERS (%d)",
                self.current_layers,
                self.config.MAX_LAYERS,
            )
            return

        # 2. Build a new configuration with an extra layer.
        new_cfg_kwargs: Dict[str, Any] = {
            "hidden_size": self.config.hidden_size,
            "num_layers": self.current_layers + 1,
            "surprise_coef": self.config.surprise_coef,
            "growth_interval": self.config.growth_interval,
            "reward_coef": self.config.reward_coef,
            "buffer_size": self.config.buffer_size,
        }
        new_config = Config(**new_cfg_kwargs)

        # 3. Instantiate the new architecture.
        try:
            expanded_model = SeedTransformer(new_config)
        except Exception as exc:  # pragma: no cover
            LOGGER.error("Failed to instantiate expanded model: %s", exc)
            raise

        # 4. Transfer overlapping parameters.
        try:
            old_state = model.state_dict()
            expanded_state = expanded_model.state_dict()
        except Exception as exc:  # pragma: no cover
            LOGGER.error("State-dict access failed: %s", exc)
            raise

        # Copy all keys that exist in both dictionaries and are not part of
        # the newly added layer (those typically start with ``layers.{i}``).
        for key in old_state:
            if key in expanded_state and not key.startswith("layers."):
                expanded_state[key] = old_state[key]

        # Load the mixed state into the expanded model.
        try:
            expanded_model.load_state_dict(expanded_state)
        except Exception as exc:  # pragma: no cover
            LOGGER.error("Failed to load mixed state into expanded model: %s", exc)
            raise

        # 5. Transfer the mixed state back to the original model.
        try:
            model.load_state_dict(expanded_model.state_dict())
        except Exception as exc:  # pragma: no cover
            LOGGER.error("Failed to load expanded state back into original model: %s", exc)
            raise

        # 6. Update internal depth counter and log the growth event.
        self.current_layers += 1
        self.last_growth_step = self.current_layers
        LOGGER.info(
            "Layer grown to %d (average_surprise=%.3f, interval=%d)",
            self.current_layers,
            self._aggregate_surprise(self._surprise_buffer)
            if self._surprise_buffer
            else 0.0,
            self.config.growth_interval,
        )

        # 7. Persist checkpoint if a directory is configured.
        if getattr(self.config, "checkpoint_dir", None):
            self._save_checkpoint(model)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _get_last_surprise_score(self) -> float:
        """
        Retrieve the most recent surprise score from ``surprise_module``.
        Provides a safe fallback to ``0.0`` when the attribute is missing.
        """
        try:
            return float(self.surprise_module.last_score)
        except Exception:  # pragma: no cover
            LOGGER.warning("Unable to fetch last surprise score; using 0.0")
            return 0.0

    def _save_checkpoint(self, model: SeedTransformer) -> None:
        """
        Serialize the current model state to ``checkpoint_dir`` using the
        current layer count as part of the filename.
        """
        checkpoint_dir = self.config.checkpoint_dir  # type: ignore[attr-defined]
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = Path(checkpoint_dir) / f"model_layer_{self.current_layers}.pt"
        try:
            torch.save(model.state_dict(), checkpoint_path)
            LOGGER.debug("Checkpoint saved to %s", checkpoint_path)
        except Exception as exc:  # pragma: no cover
            LOGGER.error("Failed to save checkpoint: %s", exc)

    @staticmethod
    def _aggregate_surprise(scores: Sequence[float]) -> float:
        """
        Reduce a sequence of surprise scores to a single scalar.

        The default implementation returns the arithmetic mean; the method
        is kept separate to allow future extension (e.g., median, trimmed
        mean) without altering the public API.
        """
        if not scores:
            return 0.0
        return sum(scores) / len(scores)

    def _reset_buffer(self) -> None:
        """Clear the internal surprise buffer."""
        self._surprise_buffer.clear()
        LOGGER.debug("Surprise buffer reset.")

# ----------------------------------------------------------------------
# Trainer implementation
# ----------------------------------------------------------------------
class Trainer:
    """
    Orchestrates the training loop, surprise computation, and growth
    scheduling.  It interacts with a ``SeedTransformer`` model, a
    ``GrowthController``, and a ``SurpriseModule`` to produce a fully
    functional training pipeline.
    """

    def __init__(self, config: Config) -> None:
        """
        Initialise the trainer.

        Parameters
        ----------
        config: Config
            Global configuration containing all hyper-parameters and paths.
        """
        self.config: Config = config

        # Instantiate the surprise module.
        self.surprise_module: SurpriseModule = SurpriseModule()

        # Create the growth controller.
        self.growth_controller: GrowthController = GrowthController(
            config=self.config, surprise_module=self.surprise_module
        )

        # Placeholder for the model; will be initialised on first call.
        self.model: SeedTransformer | None = None

        # Internal step counter.
        self.global_step: int = 0

        LOGGER.info("Trainer initialised with %d initial layers", config.num_layers)

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------
    def build_initial_model(self) -> None:
        """
        Construct the initial ``SeedTransformer`` model using the configured
        hyper-parameters.  This method must be called before any training step.
        """
        if self.model is not None:
            LOGGER.warning("Model already built; skipping re-initialisation.")
            return

        initial_cfg = Config(
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            surprise_coef=self.config.surprise_coef,
            growth_interval=self.config.growth_interval,
            reward_coef=self.config.reward_coef,
            buffer_size=self.config.buffer_size,
        )
        self.model = SeedTransformer(initial_cfg)
        LOGGER.info("Initial model created with %d layers", self.config.num_layers)

        # Ensure the model has an optimizer; create a default one if missing.
        if not hasattr(self.model, "optimizer"):
            self.model.optimizer = torch.optim.Adam(self.model.parameters())

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform a single training iteration.

        The method:
        1. Forward-passes the batch through the current model.
        2. Computes a loss (assumed to be present in the batch as ``loss``).
        3. Back-propagates and updates model weights.
        4. Calls ``surprise_module.compute_surprise`` on a list of recent
           loss values to obtain a surprise score.
        5. Uses ``GrowthController.should_grow`` to decide whether to add a
           layer.
        6. Returns a dictionary of diagnostics.

        Parameters
        ----------
        batch: Dict[str, Any]
            Dictionary containing at least ``input_ids``, ``attention_mask``,
            and ``loss`` tensors.

        Returns
        -------
        Dict[str, Any]
            Diagnostic information including loss, surprise score, and
            whether growth occurred.
        """
        if self.model is None:
            raise RuntimeError(
                "Model not initialised. Call build_initial_model() first."
            )

        # 1. Prepare inputs.
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch.get("labels", None)

        # 2. Forward pass.
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        loss.backward()

        # 3. Optimiser step.
        optimizer = self.model.optimizer  # type: ignore[attr-defined]
        optimizer.step()
        optimizer.zero_grad()

        # 4. Compute surprise score from a short history of losses.
        loss_history: List[float] = getattr(self, "_loss_history", [])
        loss_history.append(loss.item())
        if len(loss_history) > self.config.buffer_size:
            loss_history.pop(0)
        self._loss_history = loss_history  # type: ignore[attr-defined]

        surprise_score = self.surprise_module.compute_surprise(loss_history)

        # 5. Growth decision.
        should_grow = self.growth_controller.should_grow(
            current_layers=self.growth_controller.current_layers,
            surprise=surprise_score,
        )
        if should_grow:
            self.growth_controller.add_layer(self.model)

        # 6. Prepare diagnostics.
        diagnostics: Dict[str, Any] = {
            "global_step": self.global_step,
            "loss": loss.item(),
            "surprise_score": surprise_score,
            "growth_occurred": should_grow,
            "current_layers": self.growth_controller.current_layers,
        }
        self.global_step += 1
        return diagnostics

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------
    def save_checkpoint(self) -> None:
        """
        Persist the current model state using the growth controller's
        checkpoint routine.
        """
        if self.model is None:
            LOGGER.warning("No model to checkpoint.")
            return
        self.growth_controller._save_checkpoint(self.model)  # type: ignore[attr-defined]

    def load_latest_checkpoint(self) -> None:
        """
        Load the most recent checkpoint from the configured checkpoint
        directory, if any exist.
        """
        checkpoint_dir = getattr(self.config, "checkpoint_dir", None)  # type: ignore[attr-defined]
        if not checkpoint_dir:
            LOGGER.info("No checkpoint directory configured.")
            return
        files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")]
        if not files:
            LOGGER.info("Checkpoint directory is empty.")
            return
        # Extract layer numbers and select the highest.
        layer_numbers = []
        for f in files:
            try:
                layer_id = int(f.split("_")[-1].split(".")[0])
                layer_numbers.append(layer_id)
            except ValueError:
                continue
        if not layer_numbers:
            LOGGER.info("Unable to parse layer numbers from checkpoint filenames.")
            return
        latest_layer = max(layer_numbers)
        checkpoint_path = Path(checkpoint_dir) / f"model_layer_{latest_layer}.pt"
        if not checkpoint_path.exists():
            LOGGER.warning("Checkpoint file %s not found.", checkpoint_path)
            return
        try:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            if self.model is None:
                raise RuntimeError("Model not built; cannot load checkpoint.")
            self.model.load_state_dict(state_dict)
            LOGGER.info("Loaded checkpoint from layer %d", latest_layer)
        except Exception as exc:  # pragma: no cover
            LOGGER.error("Failed to load checkpoint: %s", exc)

# ----------------------------------------------------------------------
# End of growth.py
# ----------------------------------------------------------------------