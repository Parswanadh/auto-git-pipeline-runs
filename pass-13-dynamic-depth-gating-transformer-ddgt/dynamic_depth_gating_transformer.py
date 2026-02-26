import torch
import torch.nn as nn
from typing import List, Optional
from torch import Tensor
from budget_controller import BudgetController, normalize_distribution
from gating_module import GatingModule, apply_mask
from uncertainty_estimator import UncertaintyEstimator, compute_uncertainty


DEFAULT_THRESHOLD: float = 0.5
MAX_ACTIVE_LAYERS: int = 8


def initialize_seeded_model() -> nn.Module:
    """
    Initialize a minimal seed model for the dynamic depth gating transformer.
    Returns a simple transformer encoder with 2 layers as the base model.
    """
    class SeedTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(1000, 512)
            self.layers = nn.ModuleList([nn.TransformerEncoderLayer(512, 8, 2048) for _ in range(2)])

        def forward(self, x: Tensor) -> Tensor:
            x = self.embed(x)
            for layer in self.layers:
                x = layer(x)
            return x

    return SeedTransformer()


class DynamicDepthGatingTransformer(nn.Module):
    """
    Dynamic Depth Gating Transformer that expands its depth based on task complexity.
    """
    def __init__(self, base_model: nn.Module, max_depth: int = 4, threshold: float = 0.5):
        super().__init__()
        self.base_model = base_model
        self.max_depth = max_depth
        self.threshold = threshold

        # Initialize uncertainty estimator and gating module
        self.uncertainty_estimator = UncertaintyEstimator()
        self.gating_module = GatingModule(self.uncertainty_estimator, threshold)

        # Initialize budget controller
        self.budget_controller = BudgetController()

        # Additional layers for expansion
        self.expansion_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(512, 8, 2048) for _ in range(max_depth)
        ])

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the dynamic depth gating transformer.
        Args:
            x: Input tensor of shape (batch_size, seq_len)
        Returns:
            Output tensor after processing through the dynamic layers.
        """
        # Process through base model
        x = self.base_model(x)

        # Estimate uncertainty
        uncertainty = self.uncertainty_estimator.estimate(x)

        # Generate a 1-D boolean mask indicating which expansion layers to activate
        # Aggregate uncertainty to a scalar (mean across batch and sequence)
        agg_uncertainty = uncertainty.mean()
        # Determine expected number of active layers based on budget
        expected_active = int(self.budget_controller.compute_budget(normalize_distribution(uncertainty)))
        expected_active = min(self.max_depth, max(1, expected_active))

        # Create a 1-D boolean mask of length max_depth
        mask = torch.zeros(self.max_depth, dtype=torch.bool)
        mask[:expected_active] = True  # activate the first `expected_active` layers

        # Apply mask to expansion layers (indexing returns a ModuleList of active layers)
        active_layers = self.expansion_layers[mask]

        # Process through active expansion layers
        for layer in active_layers:
            x = layer(x)

        return x

    def hatch(self, x: Tensor, task_complexity: str) -> Tensor:
        """
        Hatch the model based on task complexity.
        Args:
            x: Input tensor of shape (batch_size, seq_len)
            task_complexity: String indicating task complexity ('simple', 'medium', 'complex')
        Returns:
            Output tensor after hatching the model.
        """
        # Adjust threshold based on task complexity
        if task_complexity == 'simple':
            self.threshold = 0.7
        elif task_complexity == 'medium':
            self.threshold = 0.5
        else:  # complex
            self.threshold = 0.3

        # Update gating module with new threshold
        self.gating_module.threshold = self.threshold

        # Forward pass with hatching
        return self.forward(x)