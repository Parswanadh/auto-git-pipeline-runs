import math
import logging
import copy
from typing import Optional, Any, Dict
import torch
from torch import nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Logging configuration
# ----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Global constants for surprise metric weights and growth parameters
# ----------------------------------------------------------------------
SURPRISE_ALPHA: float = 0.5
SURPRISE_BETA: float = 0.3
SURPRISE_GAMMA: float = 0.1
GROWTH_FACTOR: float = 1.2
MAX_LAYER_DEPTH: int = 6
INITIAL_THRESHOLD: float = 1.0


class TransformerWrapper:
    """
    Simple wrapper around a transformer model that exposes the same
    forward interface expected by the scheduler.
    """

    def __init__(self, seed_model: Any):
        """
        Wrap the provided seed model and prepare an output projection
        that maps hidden states to the model's vocabulary size.

        Args:
            seed_model: An instance of a transformer-style model.
        """
        self._model = seed_model

        # ------------------------------------------------------------------
        # Determine hidden size and vocab size from the seed model
        # ------------------------------------------------------------------
        if hasattr(seed_model, "config"):
            cfg = seed_model.config
            hidden_size = getattr(cfg, "hidden_size", None)
            vocab_size = getattr(cfg, "vocab_size", None)
        else:
            hidden_size = getattr(seed_model, "hidden_size", None)
            vocab_size = getattr(seed_model, "vocab_size", None)

        # ------------------------------------------------------------------
        # Create a linear projection from hidden space to vocab space
        # ------------------------------------------------------------------
        if hidden_size is not None and vocab_size is not None:
            self.output_projection = nn.Linear(hidden_size, vocab_size)
        else:
            hidden_dim = getattr(seed_model, "hidden_size", 32)
            self.output_projection = nn.Linear(hidden_dim, 50257)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Perform a forward pass through the wrapped model and project the
        resulting hidden states to vocabulary logits.

        Args:
            input_ids: Batch of token IDs with shape (batch_size, seq_len).

        Returns:
            Logits tensor with shape (batch_size, seq_len, vocab_size).
        """
        outputs = self._model(input_ids)
        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        else:
            hidden_states = outputs
        logits = self.output_projection(hidden_states)
        return logits

    def compute_loss(self, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute the loss between the model's predictions and the target
        tokens. This method delegates to the underlying model's loss
        computation if it exists; otherwise it falls back to a simple
        mean-squared error between logits and targets.

        Args:
            targets: Ground-truth token IDs with shape (batch_size, seq_len).

        Returns:
            A scalar loss tensor.
        """
        try:
            return self._model.compute_loss(targets)
        except AttributeError:
            if hasattr(self, "last_logits"):
                pred = self.last_logits
                return F.mse_loss(pred, targets.float())
        raise RuntimeError(
            "Unable to compute loss: neither compute_loss nor last_logits are available."
        )


class SurpriseMetric:
    """
    Computes a surprise metric based on prediction error, information gain,
    and a complexity penalty.
    """

    def __init__(self, alpha: float = SURPRISE_ALPHA, beta: float = SURPRISE_BETA, gamma: float = SURPRISE_GAMMA):
        """
        Initialize the SurpriseMetric with weighting factors.

        Args:
            alpha: Weight for prediction error.
            beta: Weight for information gain.
            gamma: Weight for complexity penalty.
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def compute(self, model: Any, input_ids: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Compute a surprise value using prediction error, a tractable
        information-gain proxy, and a complexity penalty.

        Args:
            model: The model used to generate predictions.
            input_ids: Input token IDs.
            targets: Target token IDs.

        Returns:
            A float representing the surprise metric.
        """
        model.eval()
        device = next(model.parameters()).device
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        with torch.no_grad():
            logits = model(input_ids)
            probs = torch.softmax(logits, dim=-1)

        # Prediction error (cross-entropy)
        log_probs = torch.log(probs + 1e-12)
        log_probs_flat = log_probs.view(-1, log_probs.size(-1))
        targets_flat = targets.view(-1)
        nll_loss = F.nll_loss(log_probs_flat, targets_flat, reduction="none")
        prediction_error = nll_loss.mean().item()

        # Information-gain proxy (uniform baseline)
        uniform_probs = torch.full_like(probs, 1.0 / probs.size(-1))
        uniform_log_probs = torch.log(uniform_probs + 1e-12)
        uniform_log_probs_flat = uniform_log_probs.view(-1, uniform_probs.size(-1))
        baseline_nll_loss = F.nll_loss(uniform_log_probs_flat, targets_flat, reduction="none")
        baseline_error = baseline_nll_loss.mean().item()
        information_gain = baseline_error - prediction_error

        # Complexity penalty (L1 norm normalized)
        complexity_penalty = 0.0
        for param in model.parameters():
            complexity_penalty += torch.abs(param).sum().item()
        total_params = sum(p.numel() for p in model.parameters())
        complexity_penalty /= max(total_params, 1)

        # Combine components
        surprise_score = (
            self.alpha * prediction_error
            - self.beta * information_gain
            + self.gamma * complexity_penalty
        )
        surprise_score = max(0.0, min(surprise_score, 10.0))
        return surprise_score


class LayerGrowthController:
    """
    Determines whether to grow the model based on a surprise metric and
    implements the growth operation.
    """

    def __init__(self, model: Any):
        """
        Initialize the growth controller with a reference to the model.

        Args:
            model: The underlying transformer model.
        """
        self.model = model
        self.growth_probability: float = 0.01
        self.current_threshold: float = INITIAL_THRESHOLD
        self.max_allowed_depth: int = MAX_LAYER_DEPTH

    def should_grow(self, surprise: float) -> bool:
        """
        Determine if the model should grow based on the surprise value and
        the current threshold.

        Args:
            surprise: The computed surprise metric value.

        Returns:
            True if growth should be triggered, False otherwise.
        """
        param_sum = sum(p.sum().item() for p in self.model.parameters())
        deterministic_signal = math.sin(param_sum)
        growth_potential = surprise + deterministic_signal - self.current_threshold

        grow = growth_potential > 0 and torch.rand(1).item() < self.growth_probability

        logger.debug(
            "Surprise=%.4f | Threshold=%.4f | Deterministic=%.4f | Potential=%.4f | Grow=%s",
            surprise,
            self.current_threshold,
            deterministic_signal,
            growth_potential,
            grow,
        )
        return grow

    def maybe_grow(self, trainer: Any) -> bool:
        """
        Perform the layer growth operation. This method adds a new encoder
        layer if the current depth is below ``MAX_LAYER_DEPTH`` and updates
        relevant model metadata.

        Args:
            trainer: The training loop instance (used for contextual logging).

        Returns:
            True if a layer was successfully added, False otherwise.
        """
        try:
            # Determine current encoder depth
            if hasattr(self.model, "encoder") and isinstance(self.model.encoder, nn.ModuleList):
                current_depth = len(self.model.encoder)
            else:
                current_depth = 1

            if current_depth >= self.max_allowed_depth:
                logger.info("Maximum layer depth reached; growth aborted.")
                return False

            # Clone the last encoder layer and append it
            last_layer = self.model.encoder[-1]
            new_layer = copy.deepcopy(last_layer)
            self.model.encoder.append(new_layer)

            # Update configuration if present
            if hasattr(self.model, "config") and hasattr(self.model.config, "num_hidden_layers"):
                self.model.config.num_hidden_layers += 1

            # Adjust output projection dimensions if needed
            if hasattr(self.model, "output_projection"):
                in_features = self.model.output_projection.in_features
                out_features = self.model.output_projection.out_features
                # No change needed; keep same projection size

            logger.info(
                "LayerGrowthController.maybe_grow: depth increased to %d (max %d)",
                len(self.model.encoder),
                self.max_allowed_depth,
            )
            return True
        except Exception as exc:
            logger.error("Layer growth failed: %s", exc)
            return False

    def update_threshold(self, new_surprise: float) -> None:
        """
        Update the internal growth threshold based on a new surprise value.
        The threshold is increased modestly to avoid rapid successive growth.

        Args:
            new_surprise: The latest surprise metric value.
        """
        # Simple exponential smoothing of the threshold
        self.current_threshold = min(
            self.current_threshold * 1.02 + 0.01 * new_surprise, 10.0
        )
        logger.debug("LayerGrowthController threshold updated to %.4f", self.current_threshold)

    def reset(self) -> None:
        """
        Reset the growth controller state to its initial configuration.
        """
        self.current_threshold = INITIAL_THRESHOLD
        logger.info("LayerGrowthController state reset.")


class GrowthScheduler:
    """
    Manages the dynamic threshold estimator and decides whether to insert or
    expand layers. Implements the surprise-driven adaptive layer expansion (SDALE)
    algorithm.
    """

    def __init__(
        self,
        seed_model: Any,
        alpha: float = SURPRISE_ALPHA,
        beta: float = SURPRISE_BETA,
        gamma: float = SURPRISE_GAMMA,
        initial_threshold: float = INITIAL_THRESHOLD,
        growth_factor: float = GROWTH_FACTOR,
        max_depth: int = MAX_LAYER_DEPTH,
        decay_lambda: float = 0.01,
        ema_decay: float = 0.9,
    ):
        """
        Initialize the growth scheduler with model and hyperparameters.

        Args:
            seed_model: The base transformer model to wrap.
            alpha: Weight for prediction error in surprise metric.
            beta: Weight for mutual information gain in surprise metric.
            gamma: Weight for complexity penalty in surprise metric.
            initial_threshold: Starting threshold for growth decision.
            growth_factor: Multiplicative factor for layer expansion.
            max_depth: Maximum allowed depth for the model.
            decay_lambda: Decay rate for threshold adaptation.
            ema_decay: Decay rate for exponential moving average of surprise.
        """
        self.model = TransformerWrapper(seed_model)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.initial_threshold = initial_threshold
        self.growth_factor = growth_factor
        self.max_depth = max_depth
        self.decay_lambda = decay_lambda
        self.ema_decay = ema_decay

        self.current_threshold: float = initial_threshold
        self.step_count: int = 0
        self.ema_surprise: float = 0.0

        self._growth_controller: Optional[LayerGrowthController] = None
        self.surprise_metric = SurpriseMetric(alpha=alpha, beta=beta, gamma=gamma)

    # ----------------------------------------------------------------------
    # Public API methods
    # ----------------------------------------------------------------------
    def should_grow(self, surprise: float) -> bool:
        """
        Determine if the model should grow based on the current surprise value.

        The method updates an exponential moving average (EMA) of surprise
        values, adapts the growth threshold, and compares the surprise against
        that threshold.

        Args:
            surprise: The computed surprise metric value.

        Returns:
            True if growth should be triggered, False otherwise.
        """
        self.ema_surprise = (
            self.ema_decay * self.ema_surprise + (1.0 - self.ema_decay) * surprise
        )

        adaptation_factor = math.exp(
            -self.decay_lambda * math.log(1 + self.step_count + 1e-9)
        )
        self.current_threshold = self.initial_threshold * adaptation_factor

        if self._growth_controller is None:
            self._growth_controller = LayerGrowthController(self.model._model)

        should_grow = self._growth_controller.should_grow(surprise)
        self.step_count += 1

        logger.debug(
            "Step=%d | EMA_surprise=%.4f | Threshold=%.4f | Surprise=%.4f | Grow=%s",
            self.step_count,
            self.ema_surprise,
            self.current_threshold,
            surprise,
            should_grow,
        )
        return should_grow

    def update_threshold(self, new_surprise: float) -> None:
        """
        Refresh the EMA of surprise and recompute the adaptive threshold.

        Args:
            new_surprise: The latest surprise metric value.
        """
        self.ema_surprise = (
            self.ema_decay * self.ema_surprise + (1.0 - self.ema_decay) * new_surprise
        )
        adaptation_factor = math.exp(
            -self.decay_lambda * math.log(1 + self.step_count + 1e-9)
        )
        self.current_threshold = self.initial_threshold * adaptation_factor
        logger.info(
            "Threshold updated: EMA_surprise=%.4f, new_threshold=%.4f",
            self.ema_surprise,
            self.current_threshold,
        )

    def maybe_grow(self, trainer: Any) -> bool:
        """
        Evaluate the model on a validation batch and potentially trigger growth.

        This method delegates the actual growth decision to the
        ``LayerGrowthController`` but first computes a surprise metric on the
        validation data and logs relevant information.

        Args:
            trainer: The training loop instance providing access to validation
                     data and utilities.

        Returns:
            True if growth was triggered, False otherwise.
        """
        if self._growth_controller is None:
            self._growth_controller = LayerGrowthController(self.model._model)

        try:
            val_loader = trainer.get_validation_loader()
            val_batch = next(iter(val_loader))
            input_ids = val_batch["input_ids"]
            targets = val_batch["labels"]
        except Exception as exc:
            logger.warning("Failed to obtain validation batch: %s", exc)
            return False

        try:
            surprise_val = self.surprise_metric.compute(
                self.model, input_ids, targets
            )
        except Exception as exc:
            logger.error("Surprise computation failed: %s", exc)
            return False

        grew = self.should_grow(surprise_val)

        if grew:
            try:
                grew = self._growth_controller.maybe_grow(trainer)
                logger.info("Growth triggered by scheduler.")
            except Exception as exc:
                logger.error("LayerGrowthController.maybe_grow failed: %s", exc)
                grew = False

        return grew

    def reset(self) -> None:
        """
        Reset the scheduler state to initial conditions, allowing the
        scheduler to be reused without re-instantiating the underlying model.
        """
        self.current_threshold = self.initial_threshold
        self.step_count = 0
        self.ema_surprise = 0.0

        if self._growth_controller is not None:
            try:
                self._growth_controller.reset()
            except Exception as exc:
                logger.warning("Could not reset growth controller: %s", exc)

        logger.info("GrowthScheduler state reset.")

    def get_status(self) -> Dict[str, Any]:
        """
        Retrieve a snapshot of the scheduler's current internal state.

        Returns:
            A dictionary containing the current threshold, EMA surprise,
            step count, growth factor, maximum depth, and decay parameters.
        """
        return {
            "current_threshold": self.current_threshold,
            "ema_surprise": self.ema_surprise,
            "step_count": self.step_count,
            "growth_factor": self.growth_factor,
            "max_depth": self.max_depth,
            "decay_lambda": self.decay_lambda,
            "ema_decay": self.ema_decay,
        }

    def __repr__(self) -> str:
        """
        Provide a concise string representation of the scheduler for debugging.
        """
        return (
            f"{self.__class__.__name__}(threshold={self.current_threshold:.4f}, "
            f"ema_surprise={self.ema_surprise:.4f}, steps={self.step_count})"
        )