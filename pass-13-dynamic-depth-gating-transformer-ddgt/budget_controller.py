import torch
from .uncertainty_estimator import UncertaintyEstimator, compute_uncertainty
from .gating_module import GatingModule, apply_mask

BUDGET_TARGET: float = 0.75


def normalize_distribution(logits: torch.Tensor) -> torch.Tensor:
    """Normalize logits into a probability distribution using softmax."""
    return torch.softmax(logits, dim=-1)


class BudgetController:
    """Controls the expected compute budget based on uncertainty distribution."""

    def __init__(self, max_budget: float = 1.0) -> None:
        self.max_budget = max_budget

    def compute_budget(self, uncertainty_dist: torch.Tensor) -> torch.Tensor:
        """
        Compute a budget allocation tensor from an uncertainty distribution.
        The output is a tensor of the same shape as ``uncertainty_dist`` where
        each element is scaled to respect the ``max_budget`` constraint.
        """
        dist = uncertainty_dist.clone().detach().float()
        mean_uncert = dist.mean()
        if mean_uncert > self.max_budget:
            scale = self.max_budget / mean_uncert
            dist = dist * scale
        dist = torch.clamp(dist, min=1e-6)
        return dist

    def scale_probabilities(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Scale a probability tensor so that its expected budget matches the
        target defined by ``BUDGET_TARGET``. The scaling factor is computed
        as the ratio of the target budget to the current expected budget.
        """
        expected_budget = probs.sum()
        if expected_budget == 0:
            return probs
        factor = BUDGET_TARGET / expected_budget
        scaled = probs * factor
        return scaled / scaled.sum()