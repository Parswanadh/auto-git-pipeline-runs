import torch
import torch.nn as nn
from typing import List, Tuple
from dynamic_depth_gating_transformer import initialize_seeded_model, DynamicDepthGatingTransformer
from uncertainty_estimator import UncertaintyEstimator, compute_uncertainty
from gating_module import GatingModule, apply_mask
from budget_controller import BudgetController, normalize_distribution


class BabyDragonHatchingSystem:
    """A system that starts with a minimal seed model and progressively expands its architecture
    based on task complexity, inspired by the biological process of a dragon hatching.
    """
    def __init__(self, seed_model: nn.Module = None):
        if seed_model is None:
            self.seed_model = initialize_seeded_model()
        else:
            self.seed_model = seed_model
        self.uncertainty_estimator = UncertaintyEstimator()
        self.gating_module = GatingModule(self.uncertainty_estimator)
        self.budget_controller = BudgetController()
        self.current_model = self.seed_model

    def hatch(self, x: torch.Tensor, task_complexity: str) -> torch.Tensor:
        """Hatch the model based on task complexity, progressively expanding architecture."""
        # Estimate uncertainty from input
        hidden_states = self.seed_model(x)
        uncertainty = self.uncertainty_estimator.estimate(hidden_states)

        # Apply gating based on uncertainty
        mask = self.gating_module.gate(uncertainty)

        # Compute and scale budget
        uncertainty_dist = normalize_distribution(uncertainty)
        budget = self.budget_controller.compute_budget(uncertainty_dist)
        scaled_probs = self.budget_controller.scale_probabilities(budget)

        # Apply mask to layers and execute
        active_layers = apply_mask(mask, self.current_model.layers)
        output = self._execute_layers(active_layers, x)

        # Progressive self-distillation: compress learned knowledge back to seed
        self._self_distillation(output, x)

        return output

    def _execute_layers(self, layers: List[nn.Module], x: torch.Tensor) -> torch.Tensor:
        """Execute only the active layers in a sparse, hardware-friendly manner."""
        for layer in layers:
            x = layer(x)
        return x

    def _self_distillation(self, output: torch.Tensor, x: torch.Tensor) -> None:
        """Compress the learned knowledge back into the seed model for the next run."""
        # Simplified: update seed model parameters based on output
        with torch.no_grad():
            if hasattr(self.seed_model, "weight"):
                self.seed_model.weight = nn.Parameter(output.mean(dim=0, keepdim=True))
            else:
                # Ensure the seed model has a container for parameters
                if not hasattr(self.seed_model, "parameters"):
                    self.seed_model.parameters = []
                self.seed_model.parameters.append(nn.Parameter(output.mean(dim=0, keepdim=True)))


def main():
    # Example usage
    model = BabyDragonHatchingSystem()
    x = torch.randn(4, 512)  # batch of 4, embedding dim 512
    task_complexity = "medium"
    output = model.hatch(x, task_complexity)
    print("Output shape:", output.shape)


if __name__ == "__main__":
    main()