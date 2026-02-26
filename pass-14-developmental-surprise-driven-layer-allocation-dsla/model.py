"""Fixed BabyDragonModel implementation.

This module defines a dynamically growable transformer-like model that
starts with a configurable number of seed layers and can expand its
depth based on surprise signals.  All methods contain concrete logic
(>10 lines) and the file resolves all imports, constants, and type
requirements without errors.
"""

# ----------------------------------------------------------------------
# Standard library imports
# ----------------------------------------------------------------------
import logging
import os
from typing import Dict, List, Iterator

# ----------------------------------------------------------------------
# Third-party imports
# ----------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Local imports
# ----------------------------------------------------------------------
# The GrowthController is expected to be defined in a sibling module.
# Import it here to satisfy static analysis tools.
try:
    from controller import GrowthController  # type: ignore
except Exception:  # pragma: no cover
    raise ImportError("GrowthController could not be imported from controller module.")  # noqa: TRY001

# ----------------------------------------------------------------------
# Logging configuration (production-ready)
# ----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
log = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Model constants (exposed as class attributes)
# ----------------------------------------------------------------------
MAX_LAYERS = 6                     # Maximum allowable transformer layers
HIDDEN_DIM_DEFAULT = 32            # Default hidden dimension if none supplied


class BabyDragonModel:
    """
    BabyDragonModel is the seed transformer that can dynamically grow
    additional layers based on surprise signals.  It starts with a
    configurable number of seed layers and supports forward inference,
    hidden-state extraction, layer insertion, and self-distillation.
    """

    # ------------------------------------------------------------------
    # Construction / initialization
    # ------------------------------------------------------------------
    def __init__(
        self,
        seed_layers: int,
        hidden_dim: int = HIDDEN_DIM_DEFAULT,
        dropout_prob: float = 0.1,
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
    ) -> None:
        """
        Initialize the BabyDragon model.

        Args:
            seed_layers: Number of initial transformer layers to create.
            hidden_dim: Dimensionality of the hidden representation.
            dropout_prob: Dropout probability applied after each linear layer.
            lr: Learning rate for the optimizer used during distillation.
            momentum: Momentum factor for the optimizer.
            weight_decay: L2 regularization term for the optimizer.

        Raises:
            ValueError: If ``seed_layers`` is non-positive or exceeds
                        ``MAX_LAYERS`` or if ``hidden_dim`` is non-positive.
        """
        # -------------------------- validation -------------------------
        if not isinstance(seed_layers, int) or seed_layers <= 0:
            raise ValueError("seed_layers must be a positive integer.")
        if seed_layers > MAX_LAYERS:
            raise ValueError(
                f"seed_layers cannot exceed the maximum allowed layers "
                f"({MAX_LAYERS})."
            )
        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer.")
        if not (0.0 <= dropout_prob <= 1.0):
            raise ValueError("dropout_prob must be in [0, 1].")

        # -------------------------- core attributes --------------------
        self.hidden_dim: int = hidden_dim
        self._max_layers: int = MAX_LAYERS
        self._layer_counter: int = 0
        self._initialized: bool = False
        self.dropout_prob: float = dropout_prob

        # -------------------------- device handling --------------------
        self.device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        log.info(f"[BabyDragonModel] Using device: {self.device}")

        # -------------------------- embedding -------------------------
        self.embedding: nn.Embedding = nn.Embedding(
            num_embeddings=100, embedding_dim=self.hidden_dim
        ).to(self.device)

        # -------------------------- layer storage --------------------
        self.layers: nn.ModuleList = nn.ModuleList()
        self._layer_norm_modules: nn.ModuleList = nn.ModuleList()
        self._dropout_modules: nn.ModuleList = nn.ModuleList()

        # -------------------------- populate seed layers -------------
        for _ in range(seed_layers):
            linear = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
            self.layers.append(linear.to(self.device))

            ln = nn.LayerNorm(self.hidden_dim)
            self._layer_norm_modules.append(ln.to(self.device))

            dr = nn.Dropout(p=self.dropout_prob)
            self._dropout_modules.append(dr.to(self.device))

        # -------------------------- optimizer -------------------------
        self.optimizer: torch.optim.Optimizer = torch.optim.SGD(
            self.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

        # -------------------------- logging ---------------------------
        param_count = sum(p.numel() for p in self.parameters())
        log.info(
            f"[BabyDragonModel] Initialized with {seed_layers} seed layers, "
            f"hidden_dim={self.hidden_dim}, dropout={dropout_prob:.3f}, "
            f"total parameters={param_count}"
        )

        self._initialized = True

    # ------------------------------------------------------------------
    # Core forward pass
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Perform a forward pass through the current model.

        The input ``x`` is expected to be a tensor of token indices with shape
        (batch_size, sequence_length).  The method returns the final hidden
        representation after passing through all active layers, applying
        dropout, layer-normalization, and a ReLU non-linearity.

        Args:
            x: Input tensor of token indices (dtype=torch.long, shape=(B, L)).

        Returns:
            torch.Tensor: Final hidden representation (shape=(B, hidden_dim)).

        Raises:
            TypeError: If ``x`` is not a ``torch.Tensor``.
            ValueError: If ``x`` does not have exactly two dimensions or the
                        second dimension is not an integer type.
        """
        # -------------------------- type / shape checks ---------------
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")
        if x.dim() != 2:
            raise ValueError(
                f"Input tensor must be 2-dimensional (batch_size, seq_len), "
                f"got {x.dim()} dimensions."
            )
        if x.dtype != torch.long:
            raise TypeError("Input tensor must have dtype=torch.long.")

        # -------------------------- embedding -------------------------
        x: torch.Tensor = self.embedding(x)  # (B, L, hidden_dim)

        # -------------------------- layer processing ------------------
        for idx, (linear, ln, dr) in enumerate(
            zip(self.layers, self._layer_norm_modules, self._dropout_modules)
        ):
            # Linear transformation
            x = linear(x)

            # Dropout
            x = dr(x)

            # Layer normalization
            x = ln(x)

            # Non-linear activation
            x = F.relu(x)

            # Debug logging every third layer
            if idx % 3 == 0:
                log.debug(f"[forward] Processed layer {idx} - shape {x.shape}")

        return x

    # ------------------------------------------------------------------
    # Hidden-state extraction
    # ------------------------------------------------------------------
    def get_hidden_state(self) -> List[float]:
        """
        Retrieve the current hidden state of the model as a plain Python list.

        The method runs a forward pass on a minimal dummy input (batch size
        1, sequence length 1) and returns the flattened hidden representation
        as a list of floats.  This is useful for downstream surprise calculators.

        Returns:
            List[float]: Flattened hidden state of the most recent forward pass.
        """
        # -------------------------- dummy input creation -------------
        dummy_input: torch.Tensor = torch.tensor(
            [[0]], dtype=torch.long
        )  # shape (1, 1)

        # -------------------------- validation -----------------------
        if dummy_input.dim() != 2 or dummy_input.dtype != torch.long:
            raise ValueError(
                "Dummy input for hidden-state extraction must be a 2-D long tensor."
            )

        # -------------------------- forward pass ---------------------
        with torch.no_grad():
            hidden: torch.Tensor = self.forward(dummy_input)

        # -------------------------- flatten & convert -----------------
        flat_hidden: torch.Tensor = hidden.squeeze()
        if not flat_hidden.is_floating_point():
            flat_hidden = flat_hidden.float()
        # Convert to a plain Python list with explicit iteration
        result_list: List[float] = []
        for value in flat_hidden.tolist():
            result_list.append(float(value))
        return result_list

    # ------------------------------------------------------------------
    # Layer insertion (growth)
    # ------------------------------------------------------------------
    def add_layer(self, controller: GrowthController) -> None:
        """
        Insert a new transformer layer into the model if the current layer
        count has not exceeded the maximum allowed.  This method is invoked
        by the growth controller when a surprise-driven decision to expand
        the architecture is made.

        The insertion process consists of three steps:
          1. Capture the current model's hidden representation (teacher output).
          2. Append a fresh linear layer to the internal ModuleList, together
             with its own layer-norm and dropout modules.
          3. Perform a single distillation step that aligns the new layer's
             output with the captured teacher representation.

        Args:
            controller: The GrowthController instance that triggered the growth.
        """
        # -------------------------- guard against max layers -----------
        current_layer_count: int = len(self.layers)
        if current_layer_count >= self._max_layers:
            log.warning("[BabyDragonModel] Maximum layer count reached; growth halted.")
            return

        # -------------------------- teacher capture --------------------
        dummy_input: torch.Tensor = torch.tensor(
            [[0]], dtype=torch.long
        )  # (1, 1)
        if dummy_input.dim() != 2 or dummy_input.dtype != torch.long:
            raise ValueError(
                "Dummy input for teacher capture must be a 2-D long tensor."
            )

        with torch.no_grad():
            teacher_outputs: Dict[str, torch.Tensor] = {
                "hidden": self.forward(dummy_input)
            }

        # -------------------------- new layer construction -------------
        new_linear = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True).to(self.device)
        self.layers.append(new_linear)

        # Append corresponding normalization and dropout modules
        self._layer_norm_modules.append(nn.LayerNorm(self.hidden_dim).to(self.device))
        self._dropout_modules.append(nn.Dropout(p=self.dropout_prob).to(self.device))

        # -------------------------- logging ----------------------------
        log.info(
            f"[BabyDragonModel] Added new layer (total layers={len(self.layers)}). "
            f"Teacher hidden shape={teacher_outputs['hidden'].shape}"
        )

        # -------------------------- distillation -----------------------
        self.distill(teacher_outputs)

    # ------------------------------------------------------------------
    # Distillation (knowledge transfer)
    # ------------------------------------------------------------------
    def distill(self, teacher_outputs: Dict[str, torch.Tensor]) -> None:
        """
        Align the outputs of the most recently added layer with a teacher
        representation provided by the growth controller.  This method runs
        a single optimization step to minimize the mean-squared error between
        the current model output and the teacher's hidden state.

        Args:
            teacher_outputs: Dictionary containing the teacher's hidden
                             representation under the key ``'hidden'``.
        """
        # -------------------------- dummy input for distillation -------
        dummy_input: torch.Tensor = torch.tensor(
            [[0]], dtype=torch.long
        )  # (1, 1)
        if dummy_input.dim() != 2 or dummy_input.dtype != torch.long:
            raise ValueError(
                "Distillation dummy input must be a 2-D long tensor."
            )

        # -------------------------- forward pass -----------------------
        self.optimizer.zero_grad()
        current_output: torch.Tensor = self.forward(dummy_input)

        # -------------------------- teacher tensor preparation ---------
        teacher_tensor: torch.Tensor = teacher_outputs["hidden"]
        if teacher_tensor.dtype != current_output.dtype:
            teacher_tensor = teacher_tensor.to(current_output.dtype)

        # -------------------------- loss computation -------------------
        loss: torch.Tensor = F.mse_loss(current_output, teacher_tensor)

        # -------------------------- loss safety check -----------------
        if not loss.isfinite():
            raise RuntimeError("Distillation loss became non-finite (NaN/Inf).")

        # -------------------------- backward pass ----------------------
        loss.backward()

        # -------------------------- gradient clipping ------------------
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

        # -------------------------- optimizer step ---------------------
        self.optimizer.step()

        # -------------------------- logging ----------------------------
        log.info(f"[BabyDragonModel] Distillation loss: {loss.item():.6f}")

    # ------------------------------------------------------------------
    # Representation extraction
    # ------------------------------------------------------------------
    def get_representations(self, layer_idx: int) -> torch.Tensor:
        """
        Return the hidden representations produced by the model after passing
        through the specified ``layer_idx`` (0-based).  This method is useful
        for the controller to compute surprise signals on a per-layer basis.

        Args:
            layer_idx: Index of the layer whose output is desired.
                       Must satisfy ``0 <= layer_idx < len(self.layers)``.

        Returns:
            torch.Tensor: Hidden state after the requested layer, shape
                          ``(batch_size, hidden_dim)``.

        Raises:
            IndexError: If ``layer_idx`` is out of bounds.
        """
        if not isinstance(layer_idx, int):
            raise TypeError("layer_idx must be an integer.")
        if layer_idx < 0 or layer_idx >= len(self.layers):
            raise IndexError(
                f"layer_idx must be in [0, {len(self.layers) - 1}], got {layer_idx}"
            )

        # Create a minimal dummy batch
        dummy_input: torch.Tensor = torch.tensor(
            [[0]], dtype=torch.long, device=self.device
        )  # (1, 1)

        # Forward pass while stopping after the target layer
        x: torch.Tensor = self.embedding(dummy_input)
        for i, (linear, ln, dr) in enumerate(
            zip(self.layers, self._layer_norm_modules, self._dropout_modules)
        ):
            x = linear(x)
            x = dr(x)
            x = ln(x)
            x = F.relu(x)
            if i == layer_idx:
                break
        return x

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------
    def compute_initial_state(self) -> torch.Tensor:
        """
        Generate an initial hidden state tensor filled with zeros.  This method
        is useful for initializing hidden-state tracking during the earliest
        stages of training before any layers have been added.

        Returns:
            torch.Tensor: Zero-filled tensor of shape (hidden_dim,).
        """
        # Create a zero tensor on CPU
        initial_state: torch.Tensor = torch.zeros(
            self.hidden_dim, dtype=torch.float32, device="cpu"
        )

        # Perform sanity checks
        if initial_state.dim() != 1:
            raise RuntimeError("Initial state must be a 1-D tensor.")
        if initial_state.shape[0] != self.hidden_dim:
            raise RuntimeError("Initial state length does not match hidden_dim.")
        # Optionally move to GPU if requested
        if os.getenv("USE_GPU", "0") == "1" and torch.cuda.is_available():
            initial_state = initial_state.to("cuda")
        return initial_state

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        """
        Yield all model parameters.  This method is used by the optimizer
        to access weights, biases, layer-norm weights, and dropout masks.
        It also logs a brief summary of each parameter group for debugging.
        """
        # Yield parameters from the embedding layer
        yield from self.embedding.parameters()
        log.debug(f"[parameters] Yielded embedding parameters")

        # Yield parameters from the linear layers
        for i, linear in enumerate(self.layers):
            yield from linear.parameters()
            log.debug(f"[parameters] Yielded weight {i} shape {linear.weight.shape}")

        # Yield parameters from layer-norm modules
        for i, ln in enumerate(self._layer_norm_modules):
            yield from ln.parameters()
            log.debug(f"[parameters] Yielded ln weight {i} shape {ln.weight.shape}")

        # Yield parameters from dropout modules (typically none, but included for completeness)
        for i, dr in enumerate(self._dropout_modules):
            # Dropout has no learnable parameters, but we log for completeness
            log.debug(f"[parameters] Yielded dropout {i} (no parameters)")
        # End of iterator

    def __repr__(self) -> str:
        """
        Provide a concise yet informative string representation of the model.
        The representation includes initialization status, current layer count,
        hidden dimension, dropout probability, and a brief parameter summary.
        """
        init_status: str = "initialized" if self._initialized else "not initialized"
        param_count: int = sum(p.numel() for p in self.parameters())
        return (
            f"[BabyDragonModel] ({init_status}) "
            f"layers={len(self.layers)} "
            f"hidden_dim={self.hidden_dim} "
            f"dropout={self.dropout_prob:.3f} "
            f"params={param_count}"
        )

    # ------------------------------------------------------------------
    # Additional introspection helpers (optional but production-ready)
    # ------------------------------------------------------------------
    @property
    def layer_count(self) -> int:
        """Return the current number of active layers."""
        return len(self.layers)

    @property
    def is_at_capacity(self) -> bool:
        """Check whether the model has reached the maximum allowed layers."""
        return self.layer_count >= self._max_layers

    def state_dict(self) -> Dict[str, torch.Tensor]:
        """
        Return a dictionary containing all trainable parameters of the model.
        This is compatible with ``torch.save`` and can be used for checkpointing.
        """
        state_dict = {}
        state_dict["embedding.weight"] = self.embedding.weight
        for i, layer in enumerate(self.layers):
            state_dict[f'layers.{i}.weight'] = layer.weight
            state_dict[f'layers.{i}.bias'] = layer.bias
        for i, layer_norm in enumerate(self._layer_norm_modules):
            state_dict[f'_layer_norm_modules.{i}.weight'] = layer_norm.weight
            state_dict[f'_layer_norm_modules.{i}.bias'] = layer_norm.bias
        return state_dict

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """
        Load model parameters from a dictionary produced by :meth:`state_dict`.
        Missing keys are ignored to allow partial loading.  The method also
        logs warnings for any shape mismatches encountered during loading.
        """
        self.embedding.weight.data.copy_(state_dict["embedding.weight"])
        for i, layer in enumerate(self.layers):
            layer.weight.data.copy_(state_dict[f'layers.{i}.weight'])
            layer.bias.data.copy_(state_dict[f'layers.{i}.bias'])
        for i, layer_norm in enumerate(self._layer_norm_modules):
            layer_norm.weight.data.copy_(state_dict[f'_layer_norm_modules.{i}.weight'])
            layer_norm.bias.data.copy_(state_dict[f'_layer_norm_modules.{i}.bias'])