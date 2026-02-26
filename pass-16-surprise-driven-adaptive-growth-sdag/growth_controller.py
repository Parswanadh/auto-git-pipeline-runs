""" baby_dragon/growth_controller.py """

from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import ModuleList, Parameter
from torch.nn.modules.transformer import TransformerEncoderLayer

from .model import BabyDragonModel
from .surprise_estimator import SurpriseEstimator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_ALLOWED_LAYERS: int = 6
DEFAULT_LOG_FORMAT: str = "%(asctime)s %(levelname)s %(message)s"
DEFAULT_LOG_DATEFMT: str = "%Y-%m-%d %H:%M:%S"


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def _save_growth_stats(stats_path: str, controller: "GrowthController") -> None:
    """
    Persist growth statistics to a JSON file.

    The JSON structure contains:
        - growth_threshold: current threshold value (float)
        - grown_steps: number of successful growth events (int)
        - surprises: mapping of token indices to recorded surprise scores (float)

    Args:
        stats_path: Root directory where statistics will be stored.
        controller: The active GrowthController instance.
    """
    if not os.path.isdir(stats_path):
        os.makedirs(stats_path, exist_ok=True)

    stats: Dict[str, Any] = {
        "growth_threshold": controller.growth_threshold.item(),
        "grown_steps": int(controller._grown_step),
        "surprises": dict(controller._surprises),
    }

    stats_file = os.path.join(stats_path, "growth_stats.json")
    try:
        with open(stats_file, "w", encoding="utf-8") as fp:
            json.dump(stats, fp, indent=2, sort_keys=True)
    except Exception as exc:
        logging.error(f"Failed to write growth stats to {stats_file}: {exc}")


def _load_growth_stats(stats_path: str, controller: "GrowthController") -> None:
    """
    Restore growth statistics from a JSON file if it exists.

    The method silently ignores missing files and logs any parsing errors.

    Args:
        stats_path: Directory containing a previously saved ``growth_stats.json``.
        controller: The active GrowthController instance to hydrate.
    """
    stats_file = os.path.join(stats_path, "growth_stats.json")
    if not os.path.isfile(stats_file):
        return

    try:
        with open(stats_file, "r", encoding="utf-8") as fp:
            stats = json.load(fp)

        # Restore threshold (ensure correct dtype and device)
        controller.growth_threshold.data = torch.tensor(
            stats["growth_threshold"], dtype=torch.float32, device=controller._growth_threshold.device
        )
        controller._grown_step = int(stats["grown_steps"])
        controller._surprises.clear()
        controller._surprises.update(stats["surprises"])
    except Exception as exc:
        logging.error(f"Failed to read growth stats from {stats_file}: {exc}")


# ---------------------------------------------------------------------------
# Core Class
# ---------------------------------------------------------------------------
class GrowthController(nn.Module):
    """
    Orchestrates dynamic growth of a ``BabyDragonModel`` based on surprise signals.

    The controller monitors token-level surprise scores, evaluates a learnable
    growth threshold, and optionally persists state to disk. Growth is capped
    by ``MAX_ALLOWED_LAYERS`` and guarded against repeated triggers on the same
    token.
    """

    def __init__(
        self,
        model: BabyDragonModel,
        surprise_estimator: SurpriseEstimator,
        growth_threshold: float = 0.5,
        stats_dir: Optional[str] = None,
    ) -> None:
        """
        Construct a new GrowthController.

        Args:
            model: The target ``BabyDragonModel`` whose architecture may be expanded.
            surprise_estimator: Component that yields surprise scores for tokens.
            growth_threshold: Initial scalar threshold for activation.
            stats_dir: Optional directory for logging and checkpoint persistence.
        """
        super().__init__()
        self.model: BabyDragonModel = model
        self.surprise_estimator: SurpriseEstimator = surprise_estimator
        self._growth_threshold: Parameter = Parameter(
            torch.tensor(growth_threshold, dtype=torch.float32)
        )
        self._stats_dir: Optional[str] = stats_dir
        self._surprises: Dict[int, float] = {}
        self._grown_step: int = 0
        self._recorded_growth_tokens: Set[int] = set()

        if self._stats_dir is not None:
            os.makedirs(self._stats_dir, exist_ok=True)
            logging.basicConfig(
                filename=os.path.join(self._stats_dir, "growth.log"),
                level=logging.INFO,
                format=DEFAULT_LOG_FORMAT,
                datefmt=DEFAULT_LOG_DATEFMT,
            )
            logging.info(
                "GrowthController initialized | threshold=%.4f | device=%s",
                self._growth_threshold.item(),
                self._growth_threshold.device,
            )

    # -----------------------------------------------------------------------
    # Public Properties
    # -----------------------------------------------------------------------
    @property
    def growth_threshold(self) -> torch.Tensor:
        """Expose the learnable growth threshold."""
        return self._growth_threshold

    # -----------------------------------------------------------------------
    # Internal Logic
    # -----------------------------------------------------------------------
    def _growth_gate(self, surprise: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """
        Compute a sigmoid-based gate that decides whether to grow.

        The gate is centred around the current threshold and scaled by a
        temperature parameter to control sharpness.

        Args:
            surprise: Tensor representing the surprise value.
            temperature: Positive float controlling sigmoid steepness.

        Returns:
            A tensor in (0, 1) representing the growth probability.
        """
        if temperature <= 0.0:
            raise ValueError("Temperature must be a positive float.")
        centered = (surprise - self._growth_threshold) / temperature
        return torch.sigmoid(centered)

    def _maybe_log_growth(self, new_layer_count: int) -> None:
        """Conditionally emit an informational log entry."""
        if self._stats_dir is None:
            return
        logging.info(
            "Growth triggered | step=%d | layers=%d | threshold=%.4f",
            self._grown_step + 1,
            new_layer_count,
            self._growth_threshold.item(),
        )

    # -----------------------------------------------------------------------
    # Core API
    # -----------------------------------------------------------------------
    def should_grow(self, token_index: int) -> bool:
        """
        Determine whether the model should expand based on surprise.

        The method checks:
            1. Whether the maximum layer budget has been exhausted.
            2. Whether the token has already been used for growth.
            3. Whether the computed gate exceeds 0.5.

        Args:
            token_index: Identifier of the token being processed.

        Returns:
            ``True`` if growth should occur, ``False`` otherwise.
        """
        surprise_val = self._surprises.get(token_index, 0.0)
        surprise_tensor = torch.tensor(
            surprise_val,
            dtype=torch.float32,
            device=self._growth_threshold.device,
        )
        gate = self._growth_gate(surprise_tensor, temperature=1.0)
        current_depth = getattr(self.model, "n_layers", 0)

        if current_depth >= MAX_ALLOWED_LAYERS:
            return False
        if token_index in self._recorded_growth_tokens:
            return False

        self._recorded_growth_tokens.add(token_index)
        return gate.item() > 0.5

    def grow(self) -> None:
        """
        Append a new ``TransformerEncoderLayer`` to the underlying model.

        The method extracts architectural hyper-parameters from the existing
        model, constructs a new layer on the appropriate device, and updates
        bookkeeping structures. Growth is throttled by ``MAX_ALLOWED_LAYERS``.
        """
        current_depth = getattr(self.model, "n_layers", 0)
        if current_depth >= MAX_ALLOWED_LAYERS:
            return

        # Retrieve model hyper-parameters with sensible defaults
        d_model = getattr(self.model, "d_model", 256)
        nhead = getattr(self.model, "nhead", 8)
        dim_feedforward = getattr(self.model, "dim_feedforward", 1024)
        dropout = getattr(self.model, "dropout", 0.1)
        activation = getattr(self.model, "activation", "relu")
        batch_first = getattr(self.model, "batch_first", False)

        # Construct the new encoder layer on the same device as the threshold
        new_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=batch_first,
        ).to(self._growth_threshold.device)

        # Lazily create the ``layers`` ModuleList if it does not exist
        if not hasattr(self.model, "layers"):
            setattr(self.model, "layers", ModuleList())
        self.model.layers.append(new_layer)

        # Update model metadata
        setattr(self.model, "n_layers", current_depth + 1)

        # Emit runtime and log information
        if self._stats_dir is not None:
            logging.info("Growth step executed - total layers=%d", current_depth + 1)
        print(f"Growth step executed - total layers={current_depth + 1}")

        # Update internal counters
        self._grown_step += 1
        if self._stats_dir is not None:
            _save_growth_stats(self._stats_dir, self)

    def _reset_counters(self) -> None:
        """Clear growth-related bookkeeping for a fresh evaluation cycle."""
        self._grown_step = 0
        self._recorded_growth_tokens.clear()

    def _record_surprise(self, token_index: int, score: float) -> None:
        """
        Store a surprise score associated with a token index.

        Args:
            token_index: Identifier of the token.
            score: Surprise value to remember.
        """
        self._surprises[token_index] = float(score)

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------
    def save_checkpoint(self, checkpoint_dir: str) -> None:
        """
        Serialize the controller's state to a checkpoint file.

        The checkpoint contains:
            - growth_threshold (Tensor)
            - grown_step (int)
            - surprises (dict)
            - recorded_tokens (list)

        Args:
            checkpoint_dir: Destination directory for the checkpoint.
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        try:
            torch.save(
                {
                    "growth_threshold": self._growth_threshold,
                    "grown_step": self._grown_step,
                    "surprises": self._surprises,
                    "recorded_tokens": list(self._recorded_growth_tokens),
                },
                os.path.join(checkpoint_dir, "growth_controller.pt"),
            )
            if self._stats_dir is not None:
                logging.info("GrowthController checkpoint saved to %s", checkpoint_dir)
        except Exception as exc:
            logging.error(f"Failed to save checkpoint: {exc}")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Restore the controller's state from a previously saved checkpoint.

        Args:
            checkpoint_path: Full path to the checkpoint file.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
        """
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        try:
            payload = torch.load(checkpoint_path, map_location="cpu")
            self._growth_threshold.data = payload["growth_threshold"].data
            self._grown_step = int(payload["grown_step"])
            self._surprises.clear()
            self._surprises.update(payload["surprises"])
            self._recorded_growth_tokens = set(payload["recorded_tokens"])
            if self._stats_dir is not None:
                logging.info("GrowthController checkpoint loaded from %s", checkpoint_path)
        except Exception as exc:
            logging.error(f"Failed to load checkpoint: {exc}")