import torch
import torch.nn as nn

UNCERTAINTY_ESTIMATOR_INPUT_DIM: int = 512

def compute_uncertainty(scores: torch.Tensor) -> torch.Tensor:
    """
    Compute token-level uncertainty from raw model scores.

    Args:
        scores: Tensor of shape (..., hidden_dim) containing raw scores.

    Returns:
        Tensor of shape (...) with per-token uncertainty values.
    """
    # Variance across the hidden dimension as a simple uncertainty proxy
    return scores.var(dim=-1, keepdim=True)

class UncertaintyEstimator(nn.Module):
    """
    Lightweight estimator that maps hidden states to per-token uncertainty scores.
    """
    def __init__(self, hidden_dim: int = 128) -> None:
        """
        Initialise the uncertainty estimator MLP.

        Args:
            hidden_dim: Dimensionality of the hidden representation used by the
                estimator. Must match the input hidden_dim of the calling model.
        """
        super(UncertaintyEstimator, self).__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def estimate(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Estimate uncertainty for each token.

        Args:
            hidden_states: Tensor of shape (batch, seq_len, hidden_dim)
                representing the hidden activations to be evaluated.

        Returns:
            Tensor of shape (batch, seq_len, 1) containing uncertainty scores.
        """
        # First linear transformation
        x = self.fc1(hidden_states)
        # Activation
        x = self.act(x)
        # Final linear layer to produce a scalar per token
        uncertainty = self.fc2(x)
        # Remove the extra dimension introduced by the output layer
        return uncertainty.squeeze(-1)