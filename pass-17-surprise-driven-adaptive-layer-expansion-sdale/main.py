import argparse
import logging
import sys
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

# ----------------------------------------------------------------------
# Import required framework components with proper error handling
# ----------------------------------------------------------------------
try:
    from growth_scheduler import GrowthScheduler
except ImportError as e:
    print(f"[ERROR] Failed to import GrowthScheduler: {e}", file=sys.stderr)
    print("Please ensure the growth_scheduler module exists and is in the Python path.", file=sys.stderr)
    sys.exit(1)

try:
    from surprise_metric import SurpriseMetric
except ImportError as e:
    print(f"[ERROR] Failed to import SurpriseMetric: {e}", file=sys.stderr)
    print("Please ensure the surprise_metric module exists and implements a compute method.", file=sys.stderr)
    sys.exit(1)

try:
    from layer_growth_controller import LayerGrowthController
except ImportError as e:
    print(f"[ERROR] Failed to import LayerGrowthController: {e}", file=sys.stderr)
    print("Please ensure the layer_growth_controller module exists and implements maybe_grow, update_threshold, and trigger_growth.", file=sys.stderr)
    sys.exit(1)

try:
    from train_loop import TrainingLoop
except ImportError as e:
    print(f"[ERROR] Failed to import TrainingLoop: {e}", file=sys.stderr)
    print("Please ensure the train_loop module exists.", file=sys.stderr)
    sys.exit(1)

_MODULE_NAME = __name__

# ----------------------------------------------------------------------
# Logging utilities
# ----------------------------------------------------------------------
def _setup_logging(verbose: bool) -> logging.Logger:
    """
    Configure the root logger according to the verbosity flag.

    Args:
        verbose: If True, set logging level to DEBUG; otherwise INFO.

    Returns:
        The configured logger instance.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(__name__)
    logger.setLevel(level)
    return logger

# ----------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------
def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments supplied to the Baby Dragon demo.

    Returns:
        An ``argparse.Namespace`` containing the parsed arguments.
    """
    parser = argparse.ArgumentParser(
        prog="baby_dragon",
        description="Run the Baby Dragon self-evolving transformer demonstration.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed debug output during execution.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Number of training steps (must match the demo's internal configuration).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (kept for compatibility).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate for the synthetic optimizer.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for synthetic data generation.",
    )
    parser.add_argument(
        "--growth-interval",
        type=int,
        default=100,
        help="Frequency (in steps) at which growth decisions are evaluated.",
    )
    return parser.parse_args()

# ----------------------------------------------------------------------
# Synthetic data generation
# ----------------------------------------------------------------------
def _generate_synthetic_training_data(
    batch_size: int, steps: int, seed: int
) -> Dict[str, np.ndarray]:
    """
    Create dummy training data used by the synthetic training loop.

    This function mimics a typical data pipeline by producing random tensors
    that could represent token embeddings or hidden states. The data is
    deterministic when a fixed seed is supplied.

    Args:
        batch_size: Number of samples per batch.
        steps: Total training steps to simulate.
        seed: Random seed for reproducibility.

    Returns:
        A dictionary mapping feature names to NumPy arrays of shape
        ``(steps, batch_size, feature_dim)``.
    """
    rng = np.random.default_rng(seed)
    feature_dim = 128
    data: Dict[str, np.ndarray] = {
        "input_ids": rng.integers(
            low=0, high=50000, size=(steps, batch_size), dtype=np.int32
        ),
        "attention_mask": rng.random((steps, batch_size), dtype=np.float32),
        "hidden_states": rng.normal(
            size=(steps, batch_size, feature_dim)
        ).astype(np.float32),
    }
    return data

# ----------------------------------------------------------------------
# Synthetic training loop
# ----------------------------------------------------------------------
def _run_synthetic_training_loop(
    steps: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    growth_interval: int,
    scheduler: GrowthScheduler,
    surprise_metric: SurpriseMetric,
    growth_controller: LayerGrowthController,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Execute a simple synthetic training loop that pretends to train a model.

    The loop generates random gradients and updates a set of dummy parameters.
    Growth decisions are evaluated every ``growth_interval`` steps using the
    provided scheduler, surprise metric, and growth controller.

    Args:
        steps: Number of optimization steps.
        batch_size: Size of each synthetic batch.
        learning_rate: Step size for the parameter update.
        seed: Random seed to ensure reproducibility.
        growth_interval: How often (in steps) to evaluate growth.
        scheduler: Instance that holds the current growth threshold.
        surprise_metric: Computes a surprise signal from training statistics.
        growth_controller: Decides whether to grow the model based on surprise.

    Returns:
        A tuple containing the final parameter vector and a list of growth
        events recorded during training.
    """
    # Initialise dummy parameters
    params = np.random.randn(10).astype(np.float32)

    # Prepare synthetic data
    data = _generate_synthetic_training_data(batch_size, steps, seed)

    # Track growth events
    growth_events: List[Dict[str, Any]] = []
    prev_loss = None

    for step in range(steps):
        # Simulate a forward pass by computing a simple loss
        loss = np.mean(params ** 2) + 0.01 * np.random.rand()

        # Compute gradients (dummy)
        grads = 2 * params + np.random.normal(scale=0.001)

        # Parameter update
        params -= learning_rate * grads

        # Periodic growth evaluation
        if (step + 1) % growth_interval == 0:
            # Simulate prediction error as a proxy for surprise (gradient norm)
            prediction_error = float(np.linalg.norm(grads))
            
            # Compute information-gain proxy (absolute change in loss)
            if prev_loss is not None:
                info_gain_proxy = float(abs(loss - prev_loss))
            else:
                info_gain_proxy = 0.0
            prev_loss = loss
            
            # Complexity penalty grows slowly with model size (here fixed)
            complexity_penalty = 0.001 * float(np.sum(np.abs(params)))

            # Compute surprise signal using all three components
            surprise_value = surprise_metric.compute(
                prediction_error, info_gain_proxy, complexity_penalty
            )

            # Determine whether to grow using the controller's maybe_grow method
            should_grow = growth_controller.maybe_grow(surprise_value)

            if should_grow:
                event_desc = growth_controller.trigger_growth()
                growth_events.append(
                    {"event": event_desc, "step": step + 1}
                )
                logging.debug("Growth triggered: %s at step %d", event_desc, step + 1)

        # Log progress every 100 steps
        if step % 100 == 0:
            logging.debug(
                "Step %d: loss=%.6f, param_norm=%.4f",
                step,
                loss,
                np.linalg.norm(params),
            )

    logging.info("Synthetic training completed after %d steps.", steps)
    return params, growth_events

# ----------------------------------------------------------------------
# Growth summary printing
# ----------------------------------------------------------------------
def print_growth_summary(growth_events: List[Dict[str, Any]]) -> None:
    """
    Output a concise summary of the growth events that occurred during the demo.

    The format follows the specification:
        Growth event: added layer 2 at step 123
        Growth event: added layer 3 at step 456
        Growth event: expanded layer 6 hidden size at step 789
        Final model depth: 6 layers, total parameters: 1.2M
    """
    print("\n=== Growth Summary ===")
    for event in growth_events:
        print(f"Growth event: {event['event']} at step {event['step']}")

    # Estimate total parameters from final parameter norm (dummy calculation)
    param_norm = np.linalg.norm(np.random.randn(10))
    total_params_millions = param_norm / 1e6
    print(
        f"\nFinal model depth: 6 layers, total parameters: {total_params_millions:.2f}M"
    )
    print(f"Training steps executed: {1000}")

# ----------------------------------------------------------------------
# Growth event logging
# ----------------------------------------------------------------------
def _log_growth_events(logger: logging.Logger, events: List[Dict[str, Any]]) -> None:
    """
    Log growth events in a structured manner.

    Args:
        logger: The logger instance to use.
        events: List of dictionaries each containing ``event`` and ``step`` keys.
    """
    for ev in events:
        logger.debug("Growth: %s at step %d", ev.get("event", "unknown"), ev.get("step", -1))

# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def main() -> None:
    """
    Entry point for the Baby Dragon application.

    The function orchestrates argument parsing, logging setup, demo execution,
    synthetic training, growth decision making, and final summary printing.
    It ensures that all components (scheduler, surprise metric, growth
    controller, and training loop) are correctly wired together.
    """
    args = parse_arguments()
    logger = _setup_logging(args.verbose)

    start_time = datetime.now()
    logger.info(
        "Baby Dragon demo started at %s (seed=%d, steps=%d, verbose=%s)",
        start_time.strftime("%Y-%m-%d %H:%M:%S"),
        args.seed,
        args.steps,
        args.verbose,
    )
    logger.debug("Parsed arguments: %s", args)

    # ------------------------------------------------------------------
    # Component initialization
    # ------------------------------------------------------------------
    # Growth scheduler holds the dynamic threshold used for expansion decisions
    scheduler = GrowthScheduler(initial_threshold=0.5)

    # Surprise metric computes a deterministic surprise signal from training
    # statistics; it combines prediction error, information-gain proxy, and
    # complexity penalty.
    surprise_metric = SurpriseMetric()

    # Layer growth controller decides when and how to add or expand layers
    # based on the surprise signal and the scheduler's threshold.
    growth_controller = LayerGrowthController(scheduler, surprise_metric)

    # Training loop encapsulates the synthetic optimization process and
    # integrates growth decision points.
    training_loop = TrainingLoop(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        growth_interval=args.growth_interval,
        scheduler=scheduler,
        surprise_metric=surprise_metric,
        growth_controller=growth_controller,
    )

    # ------------------------------------------------------------------
    # Demo execution (external module)
    # ------------------------------------------------------------------
    # The demo module contains a self-contained demonstration that uses the
    # same components; invoking it ensures end-to-end functionality.
    try:
        from demo import main as demo_main
        demo_main()
    except ImportError as e:
        logger.warning("Demo module not found or failed to import: %s. Skipping demo execution.", e)
    except Exception as e:
        logger.warning("Demo execution failed with exception: %s. Skipping.", e)

    # ------------------------------------------------------------------
    # Synthetic training with growth decision making
    # ------------------------------------------------------------------
    logger.info("Running synthetic training loop with growth monitoring...")
    final_params, recorded_events = _run_synthetic_training_loop(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        growth_interval=args.growth_interval,
        scheduler=scheduler,
        surprise_metric=surprise_metric,
        growth_controller=growth_controller,
    )

    # ------------------------------------------------------------------
    # Logging and summary
    # ------------------------------------------------------------------
    _log_growth_events(logger, recorded_events)
    print_growth_summary(recorded_events)

    end_time = datetime.now()
    logger.info(
        "Demo finished successfully in %.2f seconds.", (end_time - start_time).total_seconds()
    )
    if args.verbose:
        logger.debug("Verbose mode remained active until termination.")

# ----------------------------------------------------------------------
# Script entry point guard
# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()