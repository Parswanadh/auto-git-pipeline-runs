"""Main entry point for the Baby Dragon self-evolving model.

This script trains a lightweight recurrent model that can dynamically
increase its depth based on a surprise-driven growth controller.  It
demonstrates a full training loop, synthetic data generation, and
logging.
"""

from __future__ import annotations

import argparse
import logging
import random
import time
from collections import deque
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ----------------------------------------------------------------------
# External imports - these modules contain the core building blocks.
# ----------------------------------------------------------------------
from model import BabyDragonModel
from controller import GrowthController
from surprise import SurpriseMetric

# ----------------------------------------------------------------------
# Global configuration
# ----------------------------------------------------------------------
HIDDEN_DIM_DEFAULT = 128
MAX_LAYERS_DEFAULT = 6
DEFAULT_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------
# Logging setup
# ----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Helper: synthetic dataset
# ----------------------------------------------------------------------
def generate_synthetic_data(
    seq_length: int = 10,
    vocab_size: int = 50,
    num_samples: int = 1000,
    val_split: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[Dict[str, torch.Tensor]]]:
    """Generate a simple sequence-to-scalar regression dataset.

    Args:
        seq_length: Length of each input sequence.
        vocab_size: Size of the integer vocabulary.
        num_samples: Total number of samples to create.
        val_split: Fraction of samples reserved for validation.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with ``train`` and ``val`` keys, each containing a list
        of ``{'input': Tensor, 'target': Tensor}`` mapping.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_data: List[Dict[str, torch.Tensor]] = []
    val_data: List[Dict[str, torch.Tensor]] = []

    for _ in range(num_samples):
        # Random integer sequence
        seq = torch.randint(
            low=0, high=vocab_size, size=(seq_length,), dtype=torch.float32
        )
        # Simple target: mean of the sequence (scalar)
        target = torch.tensor([seq.mean().item()], dtype=torch.float32)

        sample = {"input": seq, "target": target}

        if len(train_data) < int(num_samples * (1 - val_split)):
            train_data.append(sample)
        else:
            val_data.append(sample)

    return {"train": train_data, "val": val_data}


# ----------------------------------------------------------------------
# Helper: validation routine
# ----------------------------------------------------------------------
def validate(
    model: nn.Module,
    criterion: nn.Module,
    val_loader: Sequence[Dict[str, torch.Tensor]],
) -> float:
    """Run a full validation pass and return the average loss.

    Args:
        model: Trained neural network.
        criterion: Loss function used for evaluation.
        val_loader: Iterable of validation batches.

    Returns:
        Average loss over the validation set.
    """
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            x = batch["input"].to(DEVICE)
            y = batch["target"].to(DEVICE)
            output = model(x)
            loss = criterion(output, y)
            total_loss += loss.item()
    return total_loss / max(len(val_loader), 1)


# ----------------------------------------------------------------------
# Training step with growth control
# ----------------------------------------------------------------------
def train_step(
    model: BabyDragonModel,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    growth_controller: GrowthController,
) -> Dict[str, Any]:
    """Perform a single training iteration and optionally grow the model.

    Args:
        model: Current model instance.
        optimizer: Optimizer for parameter updates.
        criterion: Loss function.
        x: Input tensor (already on the correct device).
        y: Target tensor (already on the correct device).
        growth_controller: Controller that decides when to add layers.

    Returns:
        Dictionary containing loss, layer count, and surprise gain.
    """
    model.train()
    optimizer.zero_grad()

    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()

    # Get the last layer's representation for monitoring
    representations = model.get_representations(-1)
    
    # Monitor the layer with current loss and representations
    growth_controller.monitor_layer(representations, loss.item())

    # Determine whether to grow the architecture
    if growth_controller.should_grow() and model.num_layers < model.max_layers:
        model.add_layer()
        logger.info(f"Model grew to {model.num_layers} layers")

    return {
        "loss": loss.item(),
        "num_layers": model.num_layers,
        "surprise_gain": growth_controller.surprise_metric(growth_controller.prev_loss or 0, loss.item()) if growth_controller.prev_loss is not None else 0.0,
    }


# ----------------------------------------------------------------------
# Main training routine
# ----------------------------------------------------------------------
def main() -> None:
    """Parse arguments, initialize components, and run the training loop."""
    parser = argparse.ArgumentParser(
        description="Baby Dragon - Self-evolving neural architecture"
    )
    parser.add_argument(
        "--seed-layers",
        type=int,
        default=1,
        help="Number of initial layers in the model",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=HIDDEN_DIM_DEFAULT,
        help="Hidden dimension size for all layers",
    )
    parser.add_argument(
        "--max-layers",
        type=int,
        default=MAX_LAYERS_DEFAULT,
        help="Maximum allowable layers before stopping growth",
    )
    parser.add_argument(
        "--train-steps",
        type=int,
        default=1000,
        help="Number of training iterations",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for synthetic data sampling",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Learning rate for the optimizer",
    )
    parser.add_argument(
        "--val-frequency",
        type=int,
        default=100,
        help="How often (in steps) to evaluate on the validation set",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Deterministic behaviour
    # ------------------------------------------------------------------
    torch.manual_seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)
    random.seed(DEFAULT_SEED)

    # ------------------------------------------------------------------
    # Logging & model initialization
    # ------------------------------------------------------------------
    logger.info(
        f"Initializing Baby Dragon with {args.seed_layers} seed layer(s) "
        f"and hidden dimension {args.hidden_dim}"
    )
    model = BabyDragonModel(
        seed_layers=args.seed_layers,
        hidden_dim=args.hidden_dim,
        max_layers=args.max_layers,
    ).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    data = generate_synthetic_data()
    logger.info(
        f"Generated {len(data['train'])} training samples and "
        f"{len(data['val'])} validation samples"
    )

    # ------------------------------------------------------------------
    # Growth controller setup
    # ------------------------------------------------------------------
    surprise_estimator = SurpriseMetric()
    growth_controller = GrowthController(
        surprise_metric=surprise_estimator,
        fLOP_budget=1e7,  # Fixed FLOP budget
        max_layers=args.max_layers,
        surprise_threshold=0.1,
        convergence_steps=50
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    start_time = time.time()
    for step in range(1, args.train_steps + 1):
        # Sample a single training example (wraps around if needed)
        sample = data["train"][(step - 1) % len(data["train"])]
        x = sample["input"].unsqueeze(0).to(DEVICE)
        y = sample["target"].unsqueeze(0).to(DEVICE)

        metrics = train_step(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            x=x,
            y=y,
            growth_controller=growth_controller,
        )

        # Periodic validation
        if step % args.val_frequency == 0:
            val_loss = validate(model, criterion, data["val"])
            logger.info(
                f"Step {step}: Train Loss={metrics['loss']:.4f} | "
                f"Val Loss={val_loss:.4f} | Layers={metrics['num_layers']} | "
                f"Surprise Gain={metrics['surprise_gain']:.4f}"
            )
            
        # Stop if we've reached the maximum layers
        if model.num_layers >= args.max_layers:
            logger.info(f"Reached maximum layers ({args.max_layers}). Stopping training.")
            break

    # ------------------------------------------------------------------
    # Final evaluation
    # ------------------------------------------------------------------
    final_val_loss = validate(model, criterion, data["val"])
    elapsed = time.time() - start_time
    logger.info(f"Final validation loss: {final_val_loss:.4f}")
    logger.info(f"Training completed in {elapsed:.2f} seconds")
    logger.info(
        f"Final architecture: {model.num_layers} layers "
        f"(target max={args.max_layers})"
    )


if __name__ == "__main__":
    main()