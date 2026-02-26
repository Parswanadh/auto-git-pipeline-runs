# train_loop.py
import math
import numpy as np
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, random_split
import os

# Try relative imports first (package mode), fallback to absolute (script mode)
try:
    from .demo import SeedTransformer
    from .growth_scheduler import LayerGrowthController
    from .surprise_metric import SurpriseMetric  # type: ignore
except ImportError:
    from demo import SeedTransformer
    from growth_scheduler import LayerGrowthController
    from surprise_metric import SurpriseMetric  # type: ignore


# --------------------------------------------------------------------------- #
# Helper utilities                                                          #
# --------------------------------------------------------------------------- #
def set_global_seed(seed: int = 42) -> None:
    """
    Ensure reproducibility across numpy, torch and python's random module.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random

    random.seed(seed)


# --------------------------------------------------------------------------- #
# TrainingLoop                                                                #
# --------------------------------------------------------------------------- #
class TrainingLoop:
    """
    Orchestrates the full training lifecycle of a ``SeedTransformer`` model,
    including periodic validation, surprise-driven growth and logging.
    """

    # --------------------------------------------------------------------- #
    # Construction / initialization                                          #
    # --------------------------------------------------------------------- #
    def __init__(
        self,
        model: SeedTransformer,
        growth_controller: LayerGrowthController,
        optimizer: optim.Optimizer,
        device: torch.device,
        train_steps: int = 1000,
        valid_interval: int = 10,
        batch_size: int = 32,
        eval_batch_size: int = 64,
    ) -> None:
        """
        Args:
            model: The ``SeedTransformer`` instance to be trained.
            growth_controller: Instance of ``LayerGrowthController`` that
                decides when and how to grow the model.
            optimizer: Optimizer used for parameter updates.
            device: ``torch.device`` (``cpu`` or ``cuda``) for computation.
            train_steps: Total number of training iterations.
            valid_interval: Frequency (in steps) at which validation and
                potential growth are performed.
            batch_size: Size of training batches.
            eval_batch_size: Size of evaluation batches.
        """
        # -----------------------------------------------------------------
        # Core components
        # -----------------------------------------------------------------
        self.model: SeedTransformer = model
        self.growth_controller: LayerGrowthController = growth_controller
        self.optimizer: optim.Optimizer = optimizer
        self.device: torch.device = device

        # -----------------------------------------------------------------
        # Training hyper-parameters
        # -----------------------------------------------------------------
        self.train_steps: int = train_steps
        self.valid_interval: int = valid_interval
        self.batch_size: int = batch_size
        self.eval_batch_size: int = eval_batch_size

        # -----------------------------------------------------------------
        # Runtime state
        # -----------------------------------------------------------------
        self.step: int = 0
        self.total_params: int = sum(p.numel() for p in self.model.parameters())
        self.growth_events: List[str] = []

        # -----------------------------------------------------------------
        # Controller configuration
        # -----------------------------------------------------------------
        # Initialise a deterministic surprise metric and attach it to the
        # controller. The controller expects a ``compute_surprise`` method.
        surprise_metric: SurpriseMetric = SurpriseMetric(
            model=self.model,
            device=self.device,
        )
        self.growth_controller.surprise_metric = surprise_metric  # type: ignore
        self.growth_controller.threshold: float = 1.0  # start with a modest threshold

        # -----------------------------------------------------------------
        # Logging / diagnostics
        # -----------------------------------------------------------------
        self.logger: List[Dict[str, float]] = []

    # --------------------------------------------------------------------- #
    # Public API                                                               #
    # --------------------------------------------------------------------- #
    def run(self) -> None:
        """
        Executes the full training schedule, alternating between training
        steps, periodic validation, surprise computation and growth decisions.
        """
        set_global_seed()
        print(f"=== Starting training for {self.train_steps} steps ===")
        print(
            f"Initial model configuration → layers: {self.model.n_layers}, "
            f"parameters: {self.total_params:,}"
        )

        for self.step in range(1, self.train_steps + 1):
            # -------------------------------------------------------------
            # 1️⃣  Training step
            # -------------------------------------------------------------
            batch = self._get_training_batch()
            train_loss = self._train_step(batch)

            # -------------------------------------------------------------
            # 2️⃣  Periodic validation & growth decision
            # -------------------------------------------------------------
            if self.step % self.valid_interval == 0:
                val_loss = self._validate()
                # Compute a deterministic surprise signal using the integrated
                # SurpriseMetric implementation.
                surprise = self.growth_controller.surprise_metric.compute(
                    self.model,
                    input_ids=batch["input_ids"],
                    targets=batch["targets"],
                )
                # Adapt the threshold based on the observed surprise.
                self.growth_controller.threshold = self._update_threshold(surprise)

                # Determine whether growth should be triggered.
                if self._should_grow(surprise):
                    new_depth = self.growth_controller.maybe_grow()
                    if new_depth is not None:
                        self.growth_events.append(
                            f"Growth event: added layer {new_depth} at step {self.step}"
                        )
                        print(self.growth_events[-1])
                    else:
                        # Expansion of hidden size without changing layer count.
                        current_depth = self.model.n_layers
                        self.growth_events.append(
                            f"Growth event: expanded layer {current_depth} hidden size at step {self.step}"
                        )
                        print(self.growth_events[-1])

                # Log a concise snapshot for monitoring.
                self.logger.append(
                    {
                        "step": self.step,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "surprise": surprise,
                        "threshold": self.growth_controller.threshold,
                        "depth": self.model.n_layers,
                        "params": sum(p.numel() for p in self.model.parameters()),
                    }
                )

                # Debug-friendly console output.
                print(
                    f"[Step {self.step:04d}] train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | surprise={surprise:.4f} | "
                    f"thr={self.growth_controller.threshold:.4f} | "
                    f"depth={self.model.n_layers}"
                )

        # -----------------------------------------------------------------
        # Training termination summary
        # -----------------------------------------------------------------
        self.total_params = sum(p.numel() for p in self.model.parameters())
        print("\n=== Training complete! ===")
        print(
            f"Final configuration → layers: {self.model.n_layers}, "
            f"parameters: {self.total_params:,}"
        )
        self._maybe_save_logs()

    # --------------------------------------------------------------------- #
    # Core training utilities                                                 #
    # --------------------------------------------------------------------- #
    def _train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """
        Executes a single training iteration.

        Args:
            batch: Dictionary containing ``input_ids`` and ``targets`` tensors.

        Returns:
            The scalar training loss (Python ``float``).
        """
        self.model.train()
        self.optimizer.zero_grad()

        input_ids: torch.Tensor = batch["input_ids"].to(self.device)
        targets: torch.Tensor = batch["targets"].to(self.device)

        # Forward pass
        outputs: torch.Tensor = self.model.forward(input_ids)
        loss: torch.Tensor = self.model.compute_loss(targets)

        # Back-propagation
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def _validate(self) -> float:
        """
        Runs evaluation on a held-out batch and returns the validation loss.

        Returns:
            The validation loss as a Python ``float``.
        """
        self.model.eval()
        with torch.no_grad():
            batch = self._get_validation_batch()
            input_ids: torch.Tensor = batch["input_ids"].to(self.device)
            targets: torch.Tensor = batch["targets"].to(self.device)

            outputs: torch.Tensor = self.model.forward(input_ids)
            val_loss: torch.Tensor = self.model.compute_loss(targets)

        return val_loss.item()

    # --------------------------------------------------------------------- #
    # Data generation                                                          #
    # --------------------------------------------------------------------- #
    def _get_training_batch(self) -> Dict[str, torch.Tensor]:
        """
        Generates a synthetic training batch. In a production setting this
        would be replaced by a real ``DataLoader``.

        Returns:
            Dictionary with ``input_ids`` and ``targets`` tensors of shape
            ``(batch_size, seq_len)``.
        """
        seq_len: int = 32
        vocab_size: int = self.model.vocab_size
        batch_size: int = self.batch_size

        input_ids = torch.randint(
            low=0, high=vocab_size, size=(batch_size, seq_len), dtype=torch.long
        )
        targets = torch.randint(
            low=0, high=vocab_size, size=(batch_size, seq_len), dtype=torch.long
        )

        return {"input_ids": input_ids, "targets": targets}

    def _get_validation_batch(self) -> Dict[str, torch.Tensor]:
        """
        Generates a synthetic validation batch. Mirrors the training batch
        structure but uses a different batch size for smoother evaluation.

        Returns:
            Dictionary with ``input_ids`` and ``targets`` tensors.
        """
        seq_len: int = 32
        vocab_size: int = self.model.vocab_size
        batch_size: int = self.eval_batch_size

        input_ids = torch.randint(
            low=0, high=vocab_size, size=(batch_size, seq_len), dtype=torch.long
        )
        targets = torch.randint(
            low=0, high=vocab_size, size=(batch_size, seq_len), dtype=torch.long
        )

        return {"input_ids": input_ids, "targets": targets}

    # --------------------------------------------------------------------- #
    # Growth decision logic                                                   #
    # --------------------------------------------------------------------- #
    def _should_grow(self, surprise: float) -> bool:
        """
        Determines whether the current surprise signal exceeds the adapted
        threshold, thereby signalling that the model should grow.

        Args:
            surprise: The computed surprise metric (``float``).

        Returns:
            ``True`` if ``surprise`` > ``self.growth_controller.threshold``,
            otherwise ``False``.
        """
        return surprise > self.growth_controller.threshold

    def _update_threshold(self, surprise: float) -> float:
        """
        Updates the threshold using an exponential moving average of recent
        surprise values.

        Args:
            surprise: The computed surprise metric (``float``).

        Returns:
            The updated threshold value.
        """
        alpha = 0.1  # Smoothing factor
        return alpha * surprise + (1 - alpha) * self.growth_controller.threshold

    # --------------------------------------------------------------------- #
    # Logging / persistence                                                    #
    # --------------------------------------------------------------------- #
    def _maybe_save_logs(self) -> None:
        """
        Persists the training log to a ``training_log.npy`` file for later
        analysis. The log contains a structured dictionary per step.
        """
        try:
            log_path: str = "training_log.npy"
            np.save(log_path, self.logger)
            print(f"Training log saved to {log_path}")
        except Exception as exc:  # pragma: no cover
            print(f"[Warning] Failed to save training log: {exc}")

    # --------------------------------------------------------------------- #
    # Miscellaneous helper methods                                            #
    # --------------------------------------------------------------------- #
    @staticmethod
    def _log_to_console(step: int, **kwargs: float) -> None:
        """
        Formats and prints a key-value table for console debugging.

        Args:
            step: Current training step (used for context).
            **kwargs: Arbitrary metrics to display.
        """
        header = f"[Step {step:04d}]"
        items = [f"{k}={v:.4f}" for k, v in kwargs.items()]
        print(f"{header} " + " | ".join(items))


# --------------------------------------------------------------------------- #
# End of file                                                               #
# --------------------------------------------------------------------------- #