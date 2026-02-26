# trainer.py
from typing import List, Dict, Any, Optional
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import statistics
import math
import random

try:
    import numpy as np
except ImportError:
    class MockNumpy:
        def __init__(self):
            self.ndarray = list
    np = MockNumpy()

# ----------------------------------------------------------------------
# Configuration container
# ----------------------------------------------------------------------
class Config:
    """
    Central configuration holder. All values are class attributes with
    sensible defaults that can be overridden by subclassing or
    instantiating with custom values.
    """
    SURPRISE_COEF: float = 0.5
    REWARD_COEF: float = 0.1
    GROWTH_INTERVAL: int = 500
    MAX_LAYER: int = 10
    START_TOKEN_ID: int = 1
    END_TOKEN_ID: int = 2
    DEMO_MAX_LENGTH: int = 20
    VOCAB_SIZE: int = 100
    HIDDEN_DIM: int = 32
    LEARNING_RATE: float = 1e-3
    GRAD_CLIP: float = 1.0
    GROWTH_THRESHOLD: float = 0.4


# ----------------------------------------------------------------------
# Minimal seed transformer model
# ----------------------------------------------------------------------
class SeedTransformer(nn.Module):
    """
    A lightweight transformer-like model consisting of an embedding layer,
    a configurable stack of linear layers, and a log-softmax output.
    The model can dynamically grow additional linear layers via the
    GrowthController.
    """

    def __init__(self, vocab_size: int = Config.VOCAB_SIZE, hidden_dim: int = Config.HIDDEN_DIM):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        # Embedding layer maps token IDs to hidden vectors
        self.embedding = nn.Embedding(vocab_size, hidden_dim)

        # Stack of linear layers; starts with a single layer
        self.layers: nn.ModuleList = nn.ModuleList([
            nn.Linear(hidden_dim, vocab_size)
        ])

        # Store hidden representations for surprise calculation
        self.hidden_states: List[torch.Tensor] = []

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Perform a forward pass through the current model.
        Returns logits of shape (seq_len, vocab_size).
        """
        # Convert token IDs to dense embeddings
        x = self.embedding(input_ids)  # (seq_len, hidden_dim)

        self.hidden_states.clear()
        for layer in self.layers:
            x = layer(x)
            self.hidden_states.append(x)

        # Final logits before softmax
        logits = x
        return F.log_softmax(logits, dim=-1)

    def get_hidden_states(self) -> List[torch.Tensor]:
        """
        Retrieve the hidden representations produced by each layer.
        Must be called after a forward pass.
        """
        return self.hidden_states


# ----------------------------------------------------------------------
# Surprise computation module
# ----------------------------------------------------------------------
class SurpriseModule:
    """
    Encodes hidden states and computes a scalar surprise score.
    It also maintains per-layer buffers that can be inspected by the
    GrowthController.
    """

    def __init__(self):
        self.buffers: Dict[int, torch.Tensor] = {}

    def compute_surprise(self, hidden_states: List[torch.Tensor],
                         logits: torch.Tensor) -> float:
        """
        Compute a surprise score based on the concatenated hidden vectors
        and the entropy of the output distribution.
        """
        if not hidden_states:
            return 0.0

        # Entropy of the predicted token distribution
        probs = torch.exp(logits)
        entropy = -torch.sum(probs * logits, dim=-1).mean()

        # L2 norm of the mean hidden vector across layers
        concat = torch.cat([h.mean(dim=0) for h in hidden_states])
        norm = torch.norm(concat)

        # Combine signals and squash with sigmoid
        surprise = torch.sigmoid(norm + entropy).item()
        return surprise

    def update_buffer(self, layer_idx: int, hidden: torch.Tensor) -> None:
        """
        Store a detached hidden representation for later inspection.
        """
        self.buffers[layer_idx] = hidden.detach()


# ----------------------------------------------------------------------
# Growth controller - decides when to add layers
# ----------------------------------------------------------------------
class GrowthController:
    """
    Simple evolutionary controller that adds a new linear layer when the
    median surprise score exceeds a configurable threshold and the model
    has not reached its maximum depth.
    """

    def __init__(self, threshold: float = Config.GROWTH_THRESHOLD):
        self.threshold = threshold
        self.growth_counter = 0

    def should_grow(self, current_depth: int, median_score: float) -> bool:
        """
        Determine whether the model should grow an additional layer.
        """
        return (median_score > self.threshold and
                current_depth < Config.MAX_LAYER and
                self.growth_counter < Config.MAX_LAYER)

    def add_layer(self, model: SeedTransformer) -> None:
        """
        Append a new linear layer to the model stack.
        """
        last_layer = model.layers[-1]
        new_layer = nn.Linear(last_layer.out_features, model.vocab_size)
        model.layers.append(new_layer)
        self.growth_counter += 1
        print(f"[Growth] Added layer (output shape: {new_layer.out_features} → {model.vocab_size})",
              file=sys.stderr)


# ----------------------------------------------------------------------
# Reward scheduler - maps surprise to a scalar reward
# ----------------------------------------------------------------------
class RewardScheduler:
    """
    Maintains a smoothed reward estimate based on recent surprise scores.
    """

    def __init__(self):
        self.smoothing_factor = 0.9
        self.smoothed_reward = 0.0

    def compute_reward(self, surprise_score: float) -> float:
        """
        Update the internal smoothed reward and return it.
        """
        self.smoothed_reward = (self.smoothing_factor * self.smoothed_reward +
                                (1 - self.smoothing_factor) * surprise_score)
        return self.smoothed_reward


# ----------------------------------------------------------------------
def moving_median(values: List[float], window: int = 10) -> float:
    """
    Compute the median of the most recent `window` values.
    """
    if not values:
        return 0.0
    recent = values[-window:] if len(values) >= window else values[:]
    return float(statistics.median(recent))


def log_surprise(step: int, scores: List[float]) -> None:
    """
    Simple logging hook that prints the current step and the latest surprise.
    """
    if scores:
        print(f"Step {step}: latest surprise = {scores[-1]:.4f}", file=sys.stderr)


# ----------------------------------------------------------------------
# Core trainer orchestrating everything
# ----------------------------------------------------------------------
class Trainer:
    """
    High-level trainer that coordinates model training, surprise-driven
    reward shaping, and dynamic layer growth. It processes training
    sequences, updates buffers, evaluates growth conditions, and runs a
    demonstration after training completes.
    """

    def __init__(self,
                 model: SeedTransformer,
                 surprise_module: SurpriseModule,
                 growth_controller: GrowthController,
                 reward_scheduler: RewardScheduler,
                 config: Config,
                 train_data: List[List[int]]) -> None:
        """
        Assemble all components needed for training.
        """
        self.model = model
        self.surprise_module = surprise_module
        self.growth_controller = growth_controller
        self.reward_scheduler = reward_scheduler
        self.config = config
        self.train_data = train_data

        # Runtime bookkeeping
        self.current_depth = 1
        self.global_step = 0
        self.surprise_scores: List[float] = []

        # Optimizer and learning-rate scheduler
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE
        )
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=10_000, gamma=0.9
        )

    def train(self, num_epochs: int) -> None:
        """
        Run training for the specified number of epochs over the provided
        sequences. Each sequence is processed as a simple next-token prediction.
        """
        for epoch in range(num_epochs):
            for seq in self.train_data:
                if len(seq) < 2:
                    continue

                # Prepare input / target tensors
                input_ids = torch.tensor(seq[:-1], dtype=torch.long)
                target_ids = torch.tensor(seq[1:], dtype=torch.long)

                # Forward pass
                logits = self.model(input_ids)
                hidden_states = self.model.get_hidden_states()

                # Compute standard language modeling loss
                loss = F.nll_loss(
                    logits.view(-1, logits.size(-1)),
                    target_ids.view(-1)
                )

                # Compute surprise and derived reward
                surprise = self.surprise_module.compute_surprise(hidden_states, logits)
                self.surprise_scores.append(surprise)
                reward = self.reward_scheduler.compute_reward(surprise)
                shaped_reward = self.config.SURPRISE_COEF * reward

                # Combined loss (language model + reward shaping)
                total_loss = loss + self.config.REWARD_COEF * shaped_reward

                # Back-propagation with gradient clipping
                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config.GRAD_CLIP
                )
                self.optimizer.step()
                self.lr_scheduler.step()

                # Update internal buffers with hidden representations
                for layer_idx, hidden in enumerate(hidden_states):
                    self.surprise_module.update_buffer(layer_idx, hidden)

                # Periodic growth evaluation
                if self.global_step % self.config.GROWTH_INTERVAL == 0:
                    median_score = moving_median(self.surprise_scores)
                    if self.growth_controller.should_grow(self.current_depth, median_score):
                        self.growth_controller.add_layer(self.model)
                        self.current_depth += 1

                # Logging
                log_surprise(self.global_step, self.surprise_scores)
                self.global_step += 1

    def evaluate(self, input_ids: List[int]) -> torch.Tensor:
        """
        Run a forward pass on a raw list of token IDs and return logits.
        """
        input_tensor = torch.tensor(input_ids, dtype=torch.long)
        return self.model(input_tensor)

    def run_demo(self) -> None:
        """
        Execute a short demonstration after training finishes.
        Shows final model depth, average surprise, and samples a short
        token sequence.
        """
        print("=== Baby Dragon Training Complete ===")
        avg_surprise = (sum(self.surprise_scores) / len(self.surprise_scores)
                        if self.surprise_scores else 0.0)
        print(f"Final model depth: {self.current_depth} layers")
        print(f"Average surprise score: {avg_surprise:.4f}")
        print("Training completed.")
        print("=============================")

        # Generation demo
        self.model.eval()
        with torch.no_grad():
            generated = [self.config.START_TOKEN_ID]
            for _ in range(self.config.DEMO_MAX_LENGTH):
                input_tensor = torch.tensor([generated[-1]], dtype=torch.long)
                logits = self.model(input_tensor)
                next_token = logits.argmax(dim=-1).item()
                if next_token == self.config.END_TOKEN_ID:
                    break
                generated.append(next_token)
            print("Sampled sequence:", generated[1:])
        self.model.train()


# ----------------------------------------------------------------------
# Example execution block (stand-alone testing)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Minimal dummy training data - each sequence ends with an explicit END token
    dummy_data = [
        [Config.START_TOKEN_ID, 10, 20, Config.END_TOKEN_ID],
        [Config.START_TOKEN_ID, 30, 40, 50, Config.END_TOKEN_ID],
        [Config.START_TOKEN_ID, 60, Config.END_TOKEN_ID],
    ]

    # Instantiate all components with default configurations
    config = Config()
    model = SeedTransformer()
    surprise_mod = SurpriseModule()
    growth_ctrl = GrowthController()
    reward_sched = RewardScheduler()

    trainer = Trainer(
        model=model,
        surprise_module=surprise_mod,
        growth_controller=growth_ctrl,
        reward_scheduler=reward_sched,
        config=config,
        train_data=dummy_data,
    )

    # Run a brief training phase followed by a demonstration
    trainer.train(num_epochs=2)
    trainer.run_demo()