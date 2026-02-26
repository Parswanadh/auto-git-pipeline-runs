"""surprise_estimator.py

Implements a token-wise surprise estimator based on KL divergence between
the model's output distribution and an exponential moving-average prior.
"""

from __future__ import annotations

import logging
import math
import warnings
from typing import Any, Dict, Union

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Module-level constants
# ----------------------------------------------------------------------
PRIOR_DECAY: float = 0.9
EPS: float = 1e-12
DEFAULT_ALPHA: float = 0.1

# Initialize logger
logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _softmax_with_eps(
    logits: torch.Tensor,
    dim: int = -1,
    eps: float = EPS,
) -> torch.Tensor:
    """
    Compute a numerically stable softmax along the specified dimension.

    This function implements the standard stable-softmax algorithm:
      1. Verify that ``logits`` has at least one dimension.
      2. Compute the maximum value along ``dim`` for numerical stability.
      3. Subtract the maximum value from each logit.
      4. Exponentiate the shifted values.
      5. Sum the exponentials along ``dim`` and add ``eps`` to avoid division-by-zero.
      6. Normalise by dividing the exponentials by the summed values.

    Parameters
    ----------
    logits: torch.Tensor
        Input tensor of arbitrary shape.
    dim: int, optional
        Dimension along which to apply the softmax. Defaults to ``-1``.
    eps: float, optional
        Small constant added to the denominator for stability.

    Returns
    -------
    torch.Tensor
        Tensor of the same shape as ``logits`` containing probabilities that
        sum to one along ``dim``.
    """
    if logits.dim() < 1:
        raise ValueError("logits must be at least 1-dimensional")
    max_val = logits.max(dim=dim, keepdim=True)[0]
    shifted_logits = logits - max_val
    exp_shifted = torch.exp(shifted_logits)
    sum_exp = exp_shifted.sum(dim=dim, keepdim=True)
    softmax = exp_shifted / (sum_exp + eps)
    return softmax


def _kl_divergence(
    probs: torch.Tensor,
    prior: torch.Tensor,
    reduction: str = "sum",
) -> torch.Tensor:
    """
    Compute the element-wise KL divergence ``KL(P || prior)`` and reduce it.

    The implementation follows these steps:
      1. Clamp both ``probs`` and ``prior`` to a minimum value of ``EPS`` to
         avoid taking the logarithm of zero.
      2. Compute the natural logarithms of the clamped tensors.
      3. Calculate the element-wise KL term ``probs * (log(probs) - log(prior))``.
      4. Validate that ``reduction`` is either ``"sum"`` or ``"mean"``.
      5. Reduce the KL terms according to the specified method.
      6. Replace any ``NaN`` or infinite values with zero to prevent
         propagation of numerical errors.

    Parameters
    ----------
    probs: torch.Tensor
        Probability distribution ``P`` over the vocabulary.
    prior: torch.Tensor
        Reference distribution to which ``probs`` are compared.
    reduction: {"sum", "mean"}, optional
        Method to reduce the per-vocabulary KL values. ``"sum"`` (default)
        returns a scalar per batch element, ``"mean"`` returns the mean.

    Returns
    -------
    torch.Tensor
        Reduced KL divergence tensor of shape ``(batch_size,)``.
    """
    probs = probs.clamp_min(EPS)
    prior = prior.clamp_min(EPS)
    log_probs = torch.log(probs)
    log_prior = torch.log(prior)
    kl_terms = probs * (log_probs - log_prior)
    if reduction not in ("sum", "mean"):
        raise ValueError(f"Unsupported reduction: {reduction}")
    if reduction == "sum":
        reduced = kl_terms.sum(dim=-1)
    else:  # mean
        reduced = kl_terms.mean(dim=-1)
    reduced = torch.nan_to_num(
        reduced,
        nan=torch.tensor(0.0, dtype=reduced.dtype, device=reduced.device),
        posinf=torch.tensor(0.0, dtype=reduced.dtype, device=reduced.device),
        neginf=torch.tensor(0.0, dtype=reduced.dtype, device=reduced.device),
    )
    return reduced


# ----------------------------------------------------------------------
# Main class
# ----------------------------------------------------------------------
class SurpriseEstimator:
    """
    Token-wise surprise estimator that maintains an exponential moving average
    (EMA) of probability distributions over the vocabulary.  For each new
    token the KL divergence between the model's output distribution and the
    stored prior is returned as a surprise score.

    The class is deliberately lightweight and does **not** depend on any
    external libraries beyond :pymod:`torch`.  It can be instantiated once
    and reused across training steps.
    """

    # ------------------------------------------------------------------
    # Construction / internal state
    # ------------------------------------------------------------------
    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        *,
        device: Union[str, torch.device, None] = None,
    ) -> None:
        """
        Initialise the surprise estimator.

        The internal EMA prior is initialised to ``None`` and will be
        created on the first call to :meth:`update_prior`.  All tensors
        created by the estimator are placed on the requested ``device``.
        """
        self.alpha: float = alpha
        self._prior: torch.Tensor | None = None
        self.device: torch.device = torch.device(device) if device is not None else torch.device("cpu")
        self._logger = logger

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def compute_surprise(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute token-wise surprise as the KL divergence between the
        current output distribution (softmax of ``logits``) and the
        stored EMA prior.

        Parameters
        ----------
        logits: torch.Tensor
            Unnormalised logits of shape ``(batch_size, sequence_length, vocab_size)``.
        target_ids: torch.Tensor | None, optional
            Ground-truth token ids of shape ``(batch_size, sequence_length)``.
            The argument is accepted for API compatibility but is not used
            directly in the current implementation; it can be leveraged
            by callers to mask or filter surprise scores.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(batch_size, sequence_length)`` containing the
            surprise score for each token position.
        """
        if self._prior is None:
            raise RuntimeError(
                "The prior has not been initialised yet. "
                "Call :meth:`update_prior` at least once before computing surprise."
            )

        # Ensure all tensors are on the correct device
        logits = logits.to(self.device)
        self._prior = self._prior.to(self.device)

        # Compute a stable softmax over the vocabulary dimension
        probs = _softmax_with_eps(logits, dim=-1, eps=EPS)

        # Flatten to (batch * sequence, vocab) for KL computation
        B, S, V = probs.shape
        probs_flat = probs.view(B * S, V)

        # Compute KL divergence with reduction='sum' to get a per-token score
        kl_flat = _kl_divergence(probs_flat, self._prior, reduction="sum")

        # Reshape back to (batch, sequence)
        surprise = kl_flat.view(B, S)

        # Optional: if target_ids are provided, they could be used to mask
        # or select specific positions; currently we return the full tensor.
        return surprise

    def update_prior(
        self,
        new_dist: torch.Tensor,
        *,
        alpha: float | None = None,
    ) -> None:
        """
        Update the internal EMA prior with a new distribution.

        The update follows an exponential moving average where the decay
        factor is the module-level ``PRIOR_DECAY``.  The new distribution
        is first normalised to sum to one (with a small epsilon guard) to
        avoid numerical drift.

        Parameters
        ----------
        new_dist: torch.Tensor
            Raw scores or logits of shape ``(batch_size, vocab_size)`` that
            should be incorporated into the prior.
        alpha: float, optional
            If provided, overrides the stored ``self.alpha`` for this
            update only.  This allows a temporary adaptive decay factor.
        """
        if new_dist.dim() < 2:
            raise ValueError("new_dist must be at least 2-dimensional (batch, vocab).")

        # Move to the correct device
        new_dist = new_dist.to(self.device)

        # Normalise the distribution (guard against zero sums)
        sums = new_dist.sum(dim=-1, keepdim=True)
        sums = sums.clamp_min(EPS)
        normalized = new_dist / sums

        # Determine the decay factor (use provided alpha if given)
        decay = PRIOR_DECAY
        if alpha is not None:
            decay = alpha
            self.alpha = alpha  # update stored alpha for future calls

        # Perform the EMA update
        if self._prior is None:
            self._prior = normalized
        else:
            self._prior = decay * self._prior + (1.0 - decay) * normalized

        # Re-normalise to keep a valid probability distribution
        self._prior = self._prior.clamp_min(EPS)
        self._prior = self._prior / self._prior.sum(dim=-1, keepdim=True)

        # Log the update for debugging purposes
        logger.debug(
            f"Prior updated with decay={decay:.4f}, new prior sum={self._prior.sum().item():.6f}"
        )

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    @property
    def prior(self) -> torch.Tensor | None:
        """
        The current EMA prior as a read-only tensor.

        Returns
        -------
        torch.Tensor
            The prior distribution of shape ``(vocab_size,)`` if the
            estimator has been initialised, otherwise ``None``.
        """
        if self._prior is None:
            return None
        return self._prior.detach().clone()

    def state_dict(self) -> Dict[str, torch.Tensor]:
        """Return a dictionary containing the current prior tensor."""
        if self._prior is not None:
            return {"prior": self._prior.cpu()}
        else:
            return {"prior": torch.empty(0).cpu()}

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        """Load a prior tensor from a state dictionary."""
        prior = state.get("prior", None)
        if prior is not None and prior.numel() > 0:
            self._prior = prior.to(self.device)
        else:
            self._prior = None

    def __repr__(self) -> str:
        prior_info = "None" if self._prior is None else f"size={self._prior.shape[-1]}"
        return (
            f"{self.__class__.__name__}(alpha={self.alpha:.3f}, "
            f"prior_shape={prior_info}, device={self.device})"
        )


# ----------------------------------------------------------------------
# Example usage (can be removed in production)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # Check for CUDA availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Instantiate the SurpriseEstimator
    estimator = SurpriseEstimator(device=device)
    logger.info(f"Estimator: {estimator}")

    # Example vocabulary size and sequence length
    vocab_size = 1000
    batch_size = 4
    seq_len = 7

    # Create dummy data
    dummy_logits = torch.randn(batch_size, seq_len, vocab_size, device=device)
    dummy_target_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    dummy_new = torch.randn(batch_size, vocab_size, device=device)

    # Update the prior with a new distribution
    estimator.update_prior(dummy_new)
    logger.info(f"Updated prior. Prior shape: {estimator.prior.shape if estimator.prior is not None else 'None'}")

    # Compute surprise scores
    try:
        surprise_scores = estimator.compute_surprise(dummy_logits, target_ids=dummy_target_ids)
        logger.info(f"Computed surprise. Surprise shape: {surprise_scores.shape}")
        logger.info(f"Sample surprise values: {surprise_scores[0].flatten()[:5].tolist()}")
    except RuntimeError as e:
        logger.error(f"Error computing surprise: {e}")

    # Save and load state dictionary
    state_dict = estimator.state_dict()
    logger.info(f"State dict keys: {list(state_dict.keys())}")
    estimator2 = SurpriseEstimator(device=device)
    estimator2.load_state_dict(state_dict)
    logger.info("Loaded state dict into a new estimator.")

    if estimator2.prior is not None:
        logger.info(f"New estimator prior shape: {estimator2.prior.shape}")
    else:
        logger.info("New estimator prior is None.")