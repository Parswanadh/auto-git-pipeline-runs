"""Trainer module for the self-evolving BabyDragon transformer.

This module implements a full training loop that integrates a language model,
a surprise estimator, and a growth controller.  All operations are performed
with PyTorch tensors; no NumPy dependencies are required.
"""

from __future__ import annotations

import sys
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Project-specific imports
# ----------------------------------------------------------------------
from baby_dragon.model import BabyDragonModel
from baby_dragon.surprise_estimator import SurpriseEstimator
from baby_dragon.growth_controller import GrowthController

# ----------------------------------------------------------------------
# Configuration constants
# ----------------------------------------------------------------------
LEARNING_RATE: float = 1e-3
DEFAULT_MAX_LAYERS: int = 10
GRADIENT_CLIP_VAL: float = 1.0
LOG_INTERVAL: int = 10  # Number of optimizer steps between internal logs
DEFAULT_EPOCHS: int = 10
DEFAULT_BATCH_SIZE: int = 1  # Kept for API compatibility but not used directly


class BabyDragonTrainer:
    """
    Core training loop for the self-evolving BabyDragon transformer.

    The trainer coordinates three components:
    * ``BabyDragonModel`` - the underlying transformer-like architecture.
    * ``SurpriseEstimator`` - tracks prior token distributions and computes
      surprise scores.
    * ``GrowthController`` - decides when and how the model should grow
      (e.g., add layers) based on intrinsic reward signals.

    All computations are performed on the supplied ``device`` and use only
    PyTorch primitives.
    """

    # ------------------------------------------------------------------
    # Construction & lifecycle
    # ------------------------------------------------------------------
    def __init__(
        self,
        model: BabyDragonModel,
        surprise_estimator: SurpriseEstimator,
        growth_controller: GrowthController,
        device: torch.device,
        max_steps: Optional[int] = None,
        max_allowed_layers: Optional[int] = None,
        epochs: int = DEFAULT_EPOCHS,
    ) -> None:
        """
        Args:
            model: The neural model to be trained.
            surprise_estimator: Estimates token-level surprise.
            growth_controller: Controls model growth based on surprise.
            device: Target device (e.g., ``torch.device('cpu')`` or
                ``torch.device('cuda')``).
            max_steps: Optional hard limit on training steps.
            max_allowed_layers: Optional cap on model depth; defaults to the
                controller's ``MAX_ALLOWED_LAYERS`` attribute.
            epochs: Number of passes over the provided dataset.
        """
        self.model: BabyDragonModel = model
        self.surprise_estimator: SurpriseEstimator = surprise_estimator
        self.growth_controller: GrowthController = growth_controller
        self.device: torch.device = device
        self.max_steps: Optional[int] = max_steps
        self.max_allowed_layers: int = (
            max_allowed_layers
            if max_allowed_layers is not None
            else getattr(growth_controller, "MAX_ALLOWED_LAYERS", DEFAULT_MAX_LAYERS)
        )
        self._current_threshold: float = float(growth_controller.growth_threshold)
        self._prior: Optional[torch.Tensor] = None
        self._global_step: int = 0
        self._rebuild_optimizer()

        self._last_log_step: int = 0
        self._epoch_counter: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train(
        self,
        dataset: List[List[int]],
        epochs: Optional[int] = None,
    ) -> None:
        """
        Run training for the specified number of epochs or until ``max_steps``
        is reached.

        Args:
            dataset: Iterable of token-id sequences to be used as training data.
            epochs: Number of passes over ``dataset``; defaults to the class
                constant ``DEFAULT_EPOCHS``.
        """
        num_epochs = epochs if epochs is not None else DEFAULT_EPOCHS
        for epoch in range(num_epochs):
            self._epoch_counter += 1
            if self.max_steps is not None and self._global_step >= self.max_steps:
                break
            for seq in dataset:
                if self.max_steps is not None and self._global_step >= self.max_steps:
                    break
                # For training, we need both input and target. The dataset provides sequences.
                # We create input_ids as all but last token, target_ids as all but first token.
                if len(seq) < 2:
                    continue  # Skip sequences that are too short
                input_ids = seq[:-1]
                target_ids = seq[1:]
                loss_val = self.train_one_step(input_ids, target_ids)
                # loss_val is returned but not used further; kept for API compat.

    def train_one_step(self, input_ids: List[int], target_ids: List[int]) -> float:
        """
        Execute a single training step on ``input_ids``/``target_ids``.  This
        method performs forward propagation, loss computation, back-propagation,
        optimizer stepping, surprise estimation, and optional model growth.

        The implementation follows the specification: compute model output,
        cross-entropy loss, surprise using the estimator, call the growth gate,
        back-propagate, clip gradients, step optimizer, and return the scalar loss.

        Returns:
            The computed loss as a Python ``float``.
        """
        # ------------------------------------------------------------------
        # 1. Prepare tensors
        # ------------------------------------------------------------------
        input_tensor = self._prepare_input_tensor(input_ids)
        target_tensor = self._prepare_target_tensor(target_ids)

        # ------------------------------------------------------------------
        # 2. Forward pass
        # ------------------------------------------------------------------
        logits = self._forward_pass(input_tensor)

        # ------------------------------------------------------------------
        # 3. Compute next-token loss (cross-entropy)
        # ------------------------------------------------------------------
        loss = self._compute_next_token_loss(logits, target_tensor)

        # ------------------------------------------------------------------
        # 4. Back-propagation & optimizer step
        # ------------------------------------------------------------------
        self._backpropagate_and_step(loss)

        # ------------------------------------------------------------------
        # 5. Update surprise estimator with predictive distribution
        # ------------------------------------------------------------------
        probs = self._compute_predictive_distribution(logits)
        self.surprise_estimator.update_prior(probs)
        self._prior = probs.detach().clone()

        # ------------------------------------------------------------------
        # 6. Compute surprise scores and intrinsic reward
        # ------------------------------------------------------------------
        surprise_scores = self.surprise_estimator.compute_surprise(logits, self._prior)
        # Ensure surprise_scores is a tensor on the correct device
        if not isinstance(surprise_scores, torch.Tensor):
            surprise_scores = torch.tensor(surprise_scores, device=self.device, dtype=torch.float32)
        else:
            surprise_scores = surprise_scores.to(self.device)

        growth_gate = self.growth_controller._growth_gate(surprise_scores, temperature=0.5)
        # Ensure growth_gate is a tensor on the correct device
        if not isinstance(growth_gate, torch.Tensor):
            growth_gate = torch.tensor(growth_gate, device=self.device, dtype=torch.float32)
        else:
            growth_gate = growth_gate.to(self.device)

        intrinsic_reward = surprise_scores * growth_gate
        intrinsic_reward_mean = self._tensor_mean(intrinsic_reward)

        # ------------------------------------------------------------------
        # 7. Adjust growth threshold and decide whether to grow
        # ------------------------------------------------------------------
        self._current_threshold = self._adjust_threshold(intrinsic_reward_mean)
        should_grow = intrinsic_reward_mean > self._current_threshold

        if should_grow and self.model.get_num_layers() < self.max_allowed_layers:
            self.growth_controller.grow()
            self._rebuild_optimizer()
            total_params = self._count_trainable_parameters()
            self._log_growth_event(total_params)

        # ------------------------------------------------------------------
        # 8. Periodic logging
        # ------------------------------------------------------------------
        if self._global_step - self._last_log_step >= LOG_INTERVAL:
            self._last_log_step = self._global_step
            total_params = self._count_trainable_parameters()
            self._log_training_status(
                loss.item(),
                surprise_scores.mean().item(),
                self._current_threshold,
                total_params,
            )

        # ------------------------------------------------------------------
        # 9. Increment global step and return loss
        # ------------------------------------------------------------------
        self._global_step += 1
        return loss.item()

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    def _prepare_input_tensor(self, input_ids: List[int]) -> torch.Tensor:
        """
        Convert a list of token IDs into a 2-D tensor suitable for model input.

        The resulting shape is ``(1, seq_len)`` and the tensor resides on the
        trainer's ``device``.
        """
        tensor = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        return tensor.unsqueeze(0)  # Add batch dimension

    def _prepare_target_tensor(self, target_ids: List[int]) -> torch.Tensor:
        """
        Convert a list of target token IDs into a tensor placed on ``self.device``.
        The tensor is returned without a batch dimension; it will be reshaped
        later by ``_compute_next_token_loss``.
        """
        return torch.tensor(target_ids, dtype=torch.long, device=self.device)

    def _forward_pass(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Run the model forward pass.

        If the model returns a tuple (e.g., ``(logits, hidden)``), only the
        first element (logits) is retained.
        """
        output = self.model.forward(input_tensor)
        if isinstance(output, tuple):
            return output[0]
        return output

    def _compute_next_token_loss(
        self, logits: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the cross-entropy loss for next-token prediction.

        The function handles both 3-D (``(batch, seq, vocab)``) and 2-D
        (``(seq, vocab)``) logits, aligning them with the corresponding
        target tokens.
        """
        if logits.dim() == 3:
            # Collapse batch dimension if present
            logits = logits.squeeze(0)

        # Shift logits and labels so that each position predicts the next token
        shift_logits = logits[:-1].reshape(-1, logits.shape[-1])
        shift_labels = target_ids[1:].reshape(-1)

        # Cross-entropy expects ``(N, C)`` logits and ``(N,)`` labels
        return F.cross_entropy(shift_logits, shift_labels)

    def _backpropagate_and_step(self, loss: torch.Tensor) -> None:
        """
        Zero gradients, back-propagate ``loss``, clip gradients, and step the
        optimizer.  This method isolates the optimization logic for clarity.
        """
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_CLIP_VAL)
        self.optimizer.step()

    def _compute_predictive_distribution(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Convert raw logits into a probability distribution over the vocabulary.

        The result is a tensor of shape ``(seq_len, vocab_size)`` with
        probabilities that sum to 1 along the last dimension.
        """
        return torch.softmax(logits, dim=-1)

    def _tensor_mean(self, tensor: torch.Tensor) -> float:
        """
        Return the mean of ``tensor`` as a Python ``float``.  This helper
        centralises the conversion and makes the intent explicit.
        """
        return float(tensor.mean().item())

    def _adjust_threshold(self, intrinsic_reward_mean: float) -> float:
        """
        Update the growth-activation threshold based on the recent intrinsic
        reward.  The threshold is decayed slightly when rewards are high,
        encouraging continued growth, and bounded below by ``0.1``.
        """
        decay = 0.01 * intrinsic_reward_mean
        new_threshold = max(0.1, self._current_threshold - decay)
        return new_threshold

    def _rebuild_optimizer(self) -> None:
        """
        Re-initialize the Adam optimizer with the current set of trainable
        parameters.  This is called after model growth to ensure the optimizer
        sees the newly added parameters.
        """
        filtered_params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = torch.optim.Adam(filtered_params, lr=LEARNING_RATE)

        # Optional: attach a simple learning-rate scheduler that decays
        # exponentially after each growth event.
        self._scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer, gamma=0.95
        )

    def _count_trainable_parameters(self) -> int:
        """
        Count the total number of trainable parameters in the model.
        The result is returned as an integer (no floating-point conversion).
        """
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    # ------------------------------------------------------------------
    # Growth-related utilities
    # ------------------------------------------------------------------
    def _log_growth_event(self, total_params: int) -> None:
        """
        Print a concise message whenever the model grows a layer.
        The message includes step count, layer count, and parameter count.
        """
        current_layers = self.model.get_num_layers()
        msg = (
            f"Growth step {self._global_step + 1}: added layer "
            f"(total layers={current_layers}, params={total_params / 1e6:.2f}M)"
        )
        print(msg)

    # ------------------------------------------------------------------
    # Logging utilities
    # ------------------------------------------------------------------
    def _log_training_status(
        self,
        loss_value: float,
        surprise_mean: float,
        threshold: float,
        total_params: int,
    ) -> None:
        """
        Emit a formatted training status line at ``LOG_INTERVAL`` steps.
        """
        msg = (
            f"[Step {self._global_step}] loss={loss_value:.4f} "
            f"surprise_mean={surprise_mean:.4f} "
            f"threshold={threshold:.4f} "
            f"params={total_params / 1e6:.2f}M"
        )
        print(msg)

    # ------------------------------------------------------------------
    # Model introspection
    # ------------------------------------------------------------------
    def get_current_model_state(self) -> Tuple[int, int]:
        """
        Return a tuple ``(num_layers, global_step)`` representing the current
        depth of the model and the total number of optimizer steps taken.
        """
        return self.model.get_num_layers(), self._global_step

    # ------------------------------------------------------------------
    # Optional checkpointing
    # ------------------------------------------------------------------
    def save_checkpoint(self, checkpoint_path: str) -> None:
        """
        Serialize the model, optimizer state, and training metadata to
        ``checkpoint_path``.  The file is saved using ``torch.save`` which
        preserves tensor types and device placement.
        """
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self._global_step,
            "current_threshold": self._current_threshold,
            "prior": self._prior,
            "epoch": self._epoch_counter,
        }
        torch.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load a previously saved checkpoint, restoring model parameters,
        optimizer state, and training metadata.  This method is defensive:
        missing keys are ignored, and the trainer continues from the loaded
        state without raising.
        """
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
        except Exception as exc:
            print(
                f"Warning: Could not load checkpoint '{checkpoint_path}': {exc}",
                file=sys.stderr,
            )
            return

        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "global_step" in checkpoint:
            self._global_step = int(checkpoint["global_step"])
        if "current_threshold" in checkpoint:
            self._current_threshold = float(checkpoint["current_threshold"])
        if "prior" in checkpoint and checkpoint["prior"] is not None:
            self._prior = checkpoint["prior"].to(self.device)
        if "epoch" in checkpoint:
            self._epoch_counter = int(checkpoint["epoch"])