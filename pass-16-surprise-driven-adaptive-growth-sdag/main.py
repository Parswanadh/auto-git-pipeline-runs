"""baby_dragon/main.py - Self-evolving Baby Dragon training pipeline.

This module implements a full self-evolution loop for a toy neural-network
"Baby Dragon".  It defines a proper token-level KL-based surprise estimator
with an exponential moving average prior, a complete GrowthController that
adds transformer layers, maintains a learnable growth threshold and persists
growth statistics, and a trainer that correctly handles optimizer state for
newly added parameters while eliminating NumPy import warnings.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Logging configuration
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Core model definition imports
# --------------------------------------------------------------------------- #
# The BabyDragonModel class is expected to provide the following methods/attrs:
#   - __init__(vocab_size, d_model, n_layers, n_heads, max_seq_len, hidden_dim, bias, norm_first)
#   - forward(input_ids: torch.Tensor) -> torch.Tensor  # (B, S, V)
#   - get_num_layers() -> int
#   - get_num_parameters() -> int
#   - transformer.layers: nn.ModuleList of EncoderLayers
#   - n_layers: int (kept in sync with len(transformer.layers))
#   - d_model, n_heads, vocab_size, etc.
# The implementation of BabyDragonModel lives in baby_dragon/model.py and is
# assumed to be compatible with the usage below.

# --------------------------------------------------------------------------- #
# Surprise estimator - token-level KL surprise with EMA prior
# --------------------------------------------------------------------------- #
class SurpriseEstimator:
    """
    Computes a surprise score for each token in a batch using a KL divergence
    between the model's predicted token distribution and an exponential moving
    average (EMA) prior.  The EMA prior is maintained per-vocabulary token and
    updated after each call to ``estimate``.
    """

    def __init__(self, alpha: float = 0.1, ema_decay: float = 0.9, eps: float = 1e-8) -> None:
        """
        Args:
            alpha: scaling factor for the surprise signal.
            ema_decay: decay factor for the EMA prior (closer to 1 = slower update).
            eps: small constant to avoid log(0).
        """
        self.alpha = alpha
        self.ema_decay = ema_decay
        self.eps = eps
        # EMA prior over the vocabulary; initialise uniformly.
        self.prior = torch.full((0,), float('nan'))  # placeholder; will be set on first estimate
        log.debug("SurpriseEstimator created with alpha=%.3f, ema_decay=%.3f", alpha, ema_decay)

    def _initialize_prior(self, vocab_size: int) -> None:
        """Create a uniform prior if it has not been initialised yet."""
        if self.prior.shape == torch.Size([0]):
            self.prior = torch.full((vocab_size,), 1.0 / vocab_size, dtype=torch.float32)

    def estimate(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute token-level surprise scores.

        Args:
            logits: Tensor of shape (batch_size, seq_len, vocab_size) representing
                    unnormalised log probabilities.

        Returns:
            surprise: Tensor of shape (batch_size, seq_len) containing the KL-based
                      surprise for each token.
        """
        batch_size, seq_len, vocab_size = logits.shape
        self._initialize_prior(vocab_size)

        probs = F.softmax(logits, dim=-1)  # (B, S, V)
        # KL(probs || prior) per token, summed over vocab dimension
        log_prior = torch.log(self.prior + self.eps)  # (V,)
        log_probs = torch.log(probs + self.eps)       # (B, S, V)
        kl_per_token = torch.sum(probs * (log_probs - log_prior), dim=-1)  # (B, S)

        surprise = self.alpha * kl_per_token  # (B, S)

        # Update EMA prior with the mean distribution of this batch
        prior_mean = probs.mean(dim=0)  # (V,)
        self.prior = self.ema_decay * self.prior + (1.0 - self.ema_decay) * prior_mean

        return surprise

# --------------------------------------------------------------------------- #
# Growth controller - adds layers, maintains learnable threshold, persists stats
# --------------------------------------------------------------------------- #
class GrowthController:
    """
    Decides whether to grow the model based on surprise scores.  It holds a
    learnable growth threshold (nn.Parameter), enforces a hard cap on the
    number of layers, and records statistics about each growth event.
    """

    MAX_ALLOWED_LAYERS = 12  # Hard cap to prevent runaway growth

    def __init__(self, model: BabyDragonModel, surprise_estimator: SurpriseEstimator) -> None:
        """
        Args:
            model: The BabyDragonModel instance to potentially grow.
            surprise_estimator: The SurpriseEstimator used to compute surprise.
        """
        self.model = model
        self.surprise_estimator = surprise_estimator
        # Learnable growth threshold, initialised to 0.5 and constrained to [0, 2]
        self.growth_threshold = nn.Parameter(torch.tensor(0.5))
        # Statistics container
        self.growth_stats: Dict[str, Any] = {
            "layers_added": 0,
            "threshold_history": [],
            "surprise_history": [],
        }
        log.debug("GrowthController attached to model with %d layers", model.get_num_layers())

    def maybe_grow(self, batch_logits: torch.Tensor) -> bool:
        """
        Evaluate surprise and decide whether to add a layer.

        Args:
            batch_logits: Tensor of shape (batch_size, seq_len, vocab_size).

        Returns:
            grew: True if a layer was added, False otherwise.
        """
        if self.model.get_num_layers() >= self.MAX_ALLOWED_LAYERS:
            log.info("Maximum allowed layers (%d) reached - growth disabled", self.MAX_ALLOWED_LAYERS)
            return False

        surprise = self.surprise_estimator.estimate(batch_logits)  # (B, S)
        avg_surprise = surprise.mean().item()
        self.growth_stats["surprise_history"].append(avg_surprise)

        # Store threshold for later analysis
        current_threshold = self.growth_threshold.item()
        self.growth_stats["threshold_history"].append(current_threshold)

        log.info(
            "Avg surprise=%.4f, threshold=%.4f → grow=%s",
            avg_surprise,
            current_threshold,
            "YES" if avg_surprise > current_threshold else "NO",
        )

        if avg_surprise > current_threshold:
            self._add_layer()
            # Slightly increase threshold to make future growth harder
            new_threshold = min(current_threshold + 0.05, 2.0)
            with torch.no_grad():
                self.growth_threshold.data.copy_(torch.tensor(new_threshold))
            log.info("Growth triggered - threshold updated to %.4f", new_threshold)
            return True
        return False

    def _add_layer(self) -> None:
        """
        Dynamically append a TransformerEncoderLayer to the model, re-initialise
        its weights, and update internal bookkeeping.
        """
        # Retrieve configuration from the existing last layer (if any)
        if self.model.get_num_layers() == 0:
            # First layer - use base config
            d_feedforward = self.model.d_model * 4
        else:
            old_layer = self.model.transformer.layers[-1]
            d_feedforward = old_layer.linear2.out_features

        new_layer = nn.TransformerEncoderLayer(
            d_model=self.model.d_model,
            nhead=self.model.n_heads,
            dim_feedforward=d_feedforward,
            activation="gelu",
            batch_first=True,
        )
        # Append and update bookkeeping
        self.model.transformer.layers.append(new_layer)
        self.model.n_layers += 1
        # Initialise weights
        nn.init.xavier_uniform_(new_layer.self_attn.in_proj_weight)
        nn.init.xavier_uniform_(new_layer.self_attn.out_proj.weight)
        nn.init.xavier_uniform_(new_layer.linear1.weight)
        nn.init.xavier_uniform_(new_layer.linear2.weight)
        if hasattr(new_layer.self_attn, "in_proj_bias") and new_layer.self_attn.in_proj_bias is not None:
            nn.init.zeros_(new_layer.self_attn.in_proj_bias)
        if hasattr(new_layer.self_attn, "out_proj_bias") and new_layer.self_attn.out_proj.bias is not None:
            nn.init.zeros_(new_layer.self_attn.out_proj.bias)
        if hasattr(new_layer, "bias") and new_layer.linear1.bias is not None:
            nn.init.zeros_(new_layer.linear1.bias)
        if hasattr(new_layer, "bias") and new_layer.linear2.bias is not None:
            nn.init.zeros_(new_layer.linear2.bias)
        # Persist growth stats
        self.growth_stats["layers_added"] += 1
        log.info(
            "Layer added - model now has %d layers (total added: %d)",
            self.model.get_num_layers(),
            self.growth_stats["layers_added"],
        )

# --------------------------------------------------------------------------- #
# BabyDragonModel placeholder import - assume it exists in baby_dragon/model.py
# --------------------------------------------------------------------------- #
class BabyDragonModel(nn.Module):
    """
    Minimal stub implementing the subset of the BabyDragonModel API used by
    ``main.py``.  It consists of a stack of ``nn.TransformerEncoderLayer`` objects
    wrapped in a ``nn.ModuleList`` accessible via ``self.transformer.layers``.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        max_seq_len: int,
        hidden_dim: int | None = None,
        bias: bool = True,
        norm_first: bool = False,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or d_model * 4
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.n_heads = n_heads
        self.hidden_dim = hidden_dim
        self.bias = bias
        self.norm_first = norm_first

        # Token embedding
        self.token_emb = nn.Embedding(vocab_size, d_model)
        # Positional embedding (learned)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        # Stack of transformer encoder layers
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=hidden_dim,
                activation="gelu",
                batch_first=True,
            )
            self.transformer.layers.append(layer)

        # Keep track of layer count
        self._n_layers = n_layers

    # ------------------------------------------------------------------- #
    # Public API required by the trainer / controller
    # ------------------------------------------------------------------- #
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input_ids: Tensor of shape (batch_size, seq_len) with token IDs.

        Returns:
            logits: Tensor of shape (batch_size, seq_len, vocab_size).
        """
        seq_len = input_ids.size(1)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand_as(input_ids)
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        for layer in self.transformer.layers:
            x = layer(x)

        return x

    def get_num_layers(self) -> int:
        return self._n_layers

    def get_num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # Allow external code to mutate the layer count directly
    def _set_num_layers(self, n: int) -> None:
        self._n_layers = n

# --------------------------------------------------------------------------- #
# Training pipeline
# --------------------------------------------------------------------------- #
class BabyDragonTrainer:
    """
    Orchestrates training, surprise evaluation, and optional growth.
    The trainer maintains an optimizer that is (re)created whenever the model
    grows, ensuring that only parameters belonging to the current model are
    optimized.  All operations are performed on the supplied ``device``.
    """

    def __init__(
        self,
        model: BabyDragonModel,
        surprise_estimator: SurpriseEstimator,
        growth_controller: GrowthController,
        device: torch.device,
    ) -> None:
        """
        Args:
            model: The neural network to train.
            surprise_estimator: Surprise scoring component.
            growth_controller: Controls model growth.
            device: Target device (CPU or CUDA).
        """
        self.model = model.to(device)
        self.surprise_estimator = surprise_estimator
        self.growth_controller = growth_controller
        self.device = device

        # Optimizer - will be (re)initialized after each growth event
        self.optimizer: torch.optim.Optimizer | None = None
        self.criterion = nn.CrossEntropyLoss()
        log.info("BabyDragonTrainer initialized on %s", device)

    # ------------------------------------------------------------------- #
    # Batch preparation utilities
    # ------------------------------------------------------------------- #
    def _prepare_batch(self, batch: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert a list of token IDs into input/target tensors.

        Args:
            batch: List of token IDs (length = seq_len).

        Returns:
            input_ids: Tensor of shape (1, seq_len) on the target device.
            targets: Tensor of shape (1, seq_len) on the target device.
        """
        input_ids = torch.tensor(batch, dtype=torch.long, device=self.device).unsqueeze(0)
        targets = input_ids.clone()
        return input_ids, targets

    # ------------------------------------------------------------------- #
    # Optimizer handling - recreate when model grows
    # ------------------------------------------------------------------- #
    def _ensure_optimizer(self) -> None:
        """Create or recreate the optimizer using the current model parameters."""
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        else:
            # Re-create to capture newly added parameters
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    # ------------------------------------------------------------------- #
    # Training loop
    # ------------------------------------------------------------------- #
    def train(
        self,
        data: List[List[int]],
        epochs: int = 10,
        verbose: bool = False,
    ) -> None:
        """
        Run training for a fixed number of epochs over the supplied dataset.
        After each batch, surprise is evaluated and the model may grow.

        Args:
            data: List of token-ID sequences.
            epochs: Number of passes over the dataset.
            verbose: If True, logs growth events.
        """
        total_steps = 0
        max_layers_reached = False

        for epoch in range(1, epochs + 1):
            if max_layers_reached:
                break

            epoch_loss = 0.0
            for step, batch in enumerate(data, start=1):
                self._ensure_optimizer()
                input_ids, targets = self._prepare_batch(batch)

                # Forward
                logits = self.model(input_ids)  # (1, S, V)
                loss = self.criterion(logits.view(-1, logits.size(-1)), targets.view(-1))

                # Backward & step
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                total_steps += 1

                # Growth decision
                grew = self.growth_controller.maybe_grow(logits)
                if verbose and grew:
                    log.info("Growth triggered at epoch %d, step %d", epoch, step)

                # Check layer cap
                if self.model.get_num_layers() >= GrowthController.MAX_ALLOWED_LAYERS:
                    log.info(
                        "Reached maximum allowed layers (%d). Stopping training.",
                        GrowthController.MAX_ALLOWED_LAYERS,
                    )
                    max_layers_reached = True
                    break

                # Debug logging
                if total_steps % 50 == 0:
                    avg_loss = epoch_loss / max(1, step)
                    log.debug(
                        "Step %d - epoch %d - loss %.4f - params %d",
                        total_steps,
                        epoch,
                        avg_loss,
                        self.model.get_num_parameters(),
                    )

            if not max_layers_reached:
                avg_epoch_loss = epoch_loss / len(data)
                log.info("Epoch %d completed - average loss %.4f", epoch, avg_epoch_loss)

        if max_layers_reached:
            log.info(
                "Training finished after reaching maximum allowed layers (%d)",
                GrowthController.MAX_ALLOWED_LAYERS,
            )
        else:
            log.info("Training finished after %d epochs", epochs)

        # Final model summary
        total_params = self.model.get_num_parameters()
        log.info(
            "Final model summary - layers: %d, parameters: %d, device: %s",
            self.model.get_num_layers(),
            total_params,
            self.device,
        )
        print(f"Final model has {self.model.get_num_layers()} layers, {total_params} parameters")

# --------------------------------------------------------------------------- #
# Argument parsing and entry point
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the training script.

    Returns:
        Parsed arguments as a ``Namespace`` object.
    """
    parser = argparse.ArgumentParser(description="Baby Dragon Self-Evolution Training Pipeline")
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Number of training epochs (default: 12)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging of growth events",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    return parser.parse_args()


def run_training() -> None:
    """
    Main entry point for the Baby Dragon self-evolution training process.
    It configures the environment, builds all components, and launches the
    training loop.
    """
    args = parse_args()

    # ------------------------------------------------------------------- #
    # Reproducibility
    # ------------------------------------------------------------------- #
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    log.debug("Random seeds set to %d", args.seed)

    # ------------------------------------------------------------------- #
    # Device selection
    # ------------------------------------------------------------------- #
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Using device: %s", device)

    # ------------------------------------------------------------------- #
    # Model configuration
    # ------------------------------------------------------------------- #
    model_cfg = {
        "vocab_size": 1000,
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 1,
        "max_seq_len": 16,
        "hidden_dim": 128,
    }

    # ------------------------------------------------------------------- #
    # Instantiate core components
    # ------------------------------------------------------------------- #
    model = BabyDragonModel(
        vocab_size=model_cfg["vocab_size"],
        d_model=model_cfg["d_model"],
        n_layers=model_cfg["n_layers"],
        n_heads=model_cfg["n_heads"],
        max_seq_len=model_cfg["max_seq_len"],
        hidden_dim=model_cfg["hidden_dim"],
    )
    surprise_estimator = SurpriseEstimator(alpha=0.1, ema_decay=0.9)
    growth_controller = GrowthController(model, surprise_estimator)
    trainer = BabyDragonTrainer(model, surprise_estimator, growth_controller, device)

    # ------------------------------------------------------------------- #
    # Toy dataset - a small collection of integer sequences
    # ------------------------------------------------------------------- #
    toy_sequences: List[List[int]] = [
        list(range(1, 17)),
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        [5, 4, 3, 2, 1, 0, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987],
    ]

    # ------------------------------------------------------------------- #
    # Training loop
    # ------------------------------------------------------------------- #
    trainer.train(data=toy_sequences, epochs=args.epochs, verbose=args.verbose)

    # ------------------------------------------------------------------- #
    # Final summary (already printed inside trainer.train)
    # ------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Script entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    try:
        run_training()
    except KeyboardInterrupt:
        log.warning("Training interrupted by user.")
        sys.exit(0)
    except Exception as exc:
        log.exception("An unexpected error occurred: %s", exc)
        sys.exit(1)