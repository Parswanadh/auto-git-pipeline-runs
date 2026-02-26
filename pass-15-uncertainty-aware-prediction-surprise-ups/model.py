# model.py
"""
Production-ready implementation of a dynamically growable transformer seed model.
The module integrates:
* Config handling via a dataclass
* Surprise-driven layer growth (numpy-free)
* Standard transformer components (embedding, positional encoding, encoder layers)
* Layer normalization and language-model head
* Checkpointing, hidden-state extraction, and introspection utilities
"""

# ----------------------------------------------------------------------
# Standard library imports
# ----------------------------------------------------------------------
import os
import logging
from typing import List, Optional, Dict, Any, Sequence

# ----------------------------------------------------------------------
# Third-party imports
# ----------------------------------------------------------------------
import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer
from dataclasses import dataclass

# ----------------------------------------------------------------------
# Configuration container
# ----------------------------------------------------------------------
@dataclass
class Config:
    """
    Minimal configuration container required by :class:`SeedTransformer`.
    All attributes are deliberately simple so that they can be overridden
    at runtime (e.g., via a JSON config or command-line arguments).
    """

    # Core model hyper-parameters
    vocab_size: int = 30522               # Size of the token vocabulary
    hidden_size: int = 768                # Dimensionality of hidden representations
    num_heads: int = 12                   # Number of attention heads
    feedforward_dim: int = 3072           # Dimension of the feed-forward network
    dropout: float = 0.1                  # Dropout probability
    max_seq_length: int = 512             # Maximum sequence length supported
    num_layers: int = 12                  # Initial number of transformer layers
    max_layer: int = 15                   # Upper bound on the number of growable layers
    surprise_coef: float = 0.1            # Threshold for surprise-driven growth

    # Optional hyper-parameters for future extensions
    activation: str = "gelu"              # Activation function for feed-forward layers
    layer_norm_eps: float = 1e-5          # Epsilon for layer-norm stability
    bias: bool = True                     # Whether to use bias in attention/ff layers


# ----------------------------------------------------------------------
# Surprise tracking (numpy-free)
# ----------------------------------------------------------------------
class SurpriseModule:
    """
    Maintains a circular buffer of recent loss values and computes a
    Mahalanobis-style surprise metric.  Growth is triggered when the
    surprise exceeds the configured ``surprise_coef``.
    """

    def __init__(self, capacity: Optional[int] = None, config: Optional[Config] = None):
        """
        Initialise the surprise tracker.

        Parameters
        ----------
        capacity : int, optional
            Maximum number of loss values to retain.  If ``None`` the capacity
            defaults to ``1`` and is capped by ``config.max_layer`` when
            available.
        config : Config, optional
            Configuration object used to derive caps and thresholds.
        """
        self.config = config
        # Default capacity of 1, never exceeding the model's maximum layer depth
        self.capacity: int = capacity if capacity is not None else 1
        if self.config:
            self.capacity = min(self.capacity, self.config.max_layer)
        else:
            self.capacity = min(self.capacity, 15)  # safe fallback

        # Circular buffer storage
        self._buffer: List[float] = [0.0] * self.capacity
        self._position: int = 0          # Index of the next slot to write
        self._size: int = 0              # Number of valid entries in the buffer
        self._total: float = 0.0         # Running sum of values for mean calculation
        self.latest_value: float = 0.0   # Most recent loss value added

    # ------------------------------------------------------------------
    # Buffer management
    # ------------------------------------------------------------------
    def add(self, value: float) -> None:
        """
        Insert a new loss value into the circular buffer, overwriting the
        oldest entry when the buffer is full.  The method updates the running
        sum and records the newest value for subsequent surprise computation.
        """
        # Remove contribution of the element that will be overwritten
        self._total -= self._buffer[self._position]
        # Store the new value
        self._buffer[self._position] = value
        self._total += value
        # Remember the newest value
        self.latest_value = value
        # Advance position circularly
        self._position = (self._position + 1) % self.capacity
        # Increment size up to capacity
        if self._size < self.capacity:
            self._size += 1

    # ------------------------------------------------------------------
    # Surprise computation
    # ------------------------------------------------------------------
    def compute_surprise(self) -> float:
        """
        Compute a Mahalanobis-style surprise score for the most recent loss
        value.  In one dimension the Mahalanobis distance simplifies to:
            |x - μ| / σ
        where ``μ`` is the mean and ``σ`` the standard deviation of the
        stored values.  Returns ``0.0`` when the buffer is empty.
        """
        if self._size == 0:
            return 0.0

        mean: float = self._total / self._size
        # Compute unbiased variance using the stored values only
        variance: float = sum(
            (x - mean) ** 2 for x in self._buffer[: self._size]
        ) / self._size
        std: float = (variance + 1e-8) ** 0.5  # avoid division by zero

        # Mahalanobis distance (1-D case)
        return abs(self.latest_value - mean) / (std + 1e-8)

    # ------------------------------------------------------------------
    # Decision logic
    # ------------------------------------------------------------------
    def should_grow(self) -> bool:
        """
        Determine whether the model should grow an additional layer.
        Growth occurs when the computed surprise exceeds the configured
        ``surprise_coef``.  Returns ``False`` if the buffer is empty.
        """
        if self._size == 0:
            return False
        surprise: float = self.compute_surprise()
        if self.config:
            return surprise > self.config.surprise_coef
        # Fallback threshold if no config is supplied
        return surprise > 0.1


# ----------------------------------------------------------------------
# Growth controller
# ----------------------------------------------------------------------
class GrowthController:
    """
    Encapsulates the logic for deciding when to add layers to the transformer.
    It wraps a :class:`SurpriseModule` and exposes a single ``evaluate`` method
    that consumes a loss value and returns a boolean indicating whether growth
    should be triggered.
    """

    def __init__(self, config: Config):
        """
        Initialise the controller with a configuration and a fresh surprise
        tracker.

        Parameters
        ----------
        config : Config
            Model configuration used for thresholding and capacity limits.
        """
        self.config = config
        # Initialise the surprise tracker with the provided config
        self.surprise_tracker: SurpriseModule = SurpriseModule(config=config)

    def evaluate(self, loss: float) -> bool:
        """
        Assess whether the model should grow a layer based on a new loss value.

        Parameters
        ----------
        loss : float
            The latest training loss (e.g., cross-entropy).

        Returns
        -------
        bool
            ``True`` if a layer should be added, ``False`` otherwise.
        """
        # Update the internal surprise buffer
        self.surprise_tracker.add(loss)

        # Check the surprise condition
        if self.surprise_tracker.should_grow():
            logging.info("Surprise threshold exceeded; scheduling layer growth.")
            return True
        return False


# ----------------------------------------------------------------------
# Main transformer model
# ----------------------------------------------------------------------
class SeedTransformer(nn.Module):
    """
    A minimal transformer seed model capable of dynamically growing layers.
    The architecture consists of:
    * Token and positional embeddings
    * A configurable stack of ``TransformerEncoderLayer`` instances
    * Layer normalization and language-model head
    * Integrated surprise tracking and growth control
    """

    # ------------------------------------------------------------------
    # Construction & initialization
    # ------------------------------------------------------------------
    def __init__(self, config: Config):
        """
        Initialise the model with all required components.

        Parameters
        ----------
        config : Config
            Configuration object defining model hyper-parameters.
        """
        super().__init__()

        # ------------------------------------------------------------------
        # Validate that the configuration supplies all required attributes
        # ------------------------------------------------------------------
        required_attrs: Sequence[str] = (
            "vocab_size",
            "hidden_size",
            "num_heads",
            "feedforward_dim",
            "dropout",
            "max_seq_length",
            "num_layers",
            "max_layer",
            "surprise_coef",
        )
        missing: List[str] = [attr for attr in required_attrs if not hasattr(config, attr)]
        if missing:
            raise AttributeError(
                f"Config is missing required attributes: {', '.join(missing)}"
            )

        self.config = config

        # ------------------------------------------------------------------
        # Embedding layers
        # ------------------------------------------------------------------
        self.token_embedding: nn.Embedding = nn.Embedding(
            num_embeddings=self.config.vocab_size,
            embedding_dim=self.config.hidden_size,
            padding_idx=0,
        )
        self.position_embedding: nn.Embedding = nn.Embedding(
            num_embeddings=self.config.max_seq_length,
            embedding_dim=self.config.hidden_size,
        )

        # ------------------------------------------------------------------
        # Dynamically managed transformer layers
        # ------------------------------------------------------------------
        self.layers: List[TransformerEncoderLayer] = nn.ModuleList()
        self._populate_initial_layers()

        # ------------------------------------------------------------------
        # Normalization and language-model head
        # ------------------------------------------------------------------
        self.layer_norm: nn.LayerNorm = nn.LayerNorm(
            normalized_shape=self.config.hidden_size,
            eps=self.config.layer_norm_eps,
            elementwise_affine=True,
        )
        self.lm_head: nn.Linear = nn.Linear(
            in_features=self.config.hidden_size,
            out_features=self.config.vocab_size,
            bias=self.config.bias,
        )

        # ------------------------------------------------------------------
        # Growth control infrastructure
        # ------------------------------------------------------------------
        self.growth_controller: GrowthController = GrowthController(self.config)

        # ------------------------------------------------------------------
        # Logging configuration (INFO level for production runs)
        # ------------------------------------------------------------------
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        )

    def _populate_initial_layers(self) -> None:
        """
        Construct the initial stack of transformer encoder layers based on the
        configuration's ``num_layers`` attribute.  Each layer is created with
        the current hyper-parameters and appended to the internal ``self.layers``
        list.
        """
        for _ in range(self.config.num_layers):
            self._add_layer()
        logging.debug(
            "Initial transformer stack built with %d layers.", len(self.layers)
        )

    # ------------------------------------------------------------------
    # Layer management helpers
    # ------------------------------------------------------------------
    def _add_layer(self) -> None:
        """
        Construct a single ``TransformerEncoderLayer`` using the current
        configuration parameters and append it to the internal layer list.
        """
        layer: TransformerEncoderLayer = TransformerEncoderLayer(
            d_model=self.config.hidden_size,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.feedforward_dim,
            dropout=self.config.dropout,
            activation=self.config.activation,
            layer_norm_eps=self.config.layer_norm_eps,
            batch_first=True,
            bias=True,
            norm_first=True,
        )
        self.layers.append(layer)
        logging.debug(
            "Transformer layer added; total layers now %d.", len(self.layers)
        )

    def grow_layer(self) -> None:
        """
        Add a new transformer layer to the model.  This method is typically
        invoked by :class:`GrowthController` when the surprise threshold is
        exceeded.  It enforces the maximum depth limit defined by
        ``config.max_layer`` and resets the surprise tracker to avoid
        immediate repeated growth.
        """
        if len(self.layers) >= self.config.max_layer:
            logging.warning(
                "Maximum layer depth (%d) reached; growth aborted.", self.config.max_layer
            )
            return

        self._add_layer()
        self._update_layer_counter()
        # Re-initialise the surprise tracker with a capacity matching the new depth
        self.growth_controller.surprise_tracker = SurpriseModule(
            capacity=len(self.layers), config=self.config
        )
        logging.info(
            "Layer grown; new total layers: %d.", len(self.layers)
        )

    def _update_layer_counter(self) -> None:
        """
        Increment the ``self.num_layers`` attribute to reflect the current
        number of transformer layers.  This attribute is kept for backward
        compatibility with code that may reference it directly.
        """
        self.num_layers = len(self.layers)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Execute a forward pass through the model.

        Parameters
        ----------
        input_ids : torch.Tensor
            Tensor of shape ``(batch_size, seq_len)`` containing token IDs.

        Returns
        -------
        torch.Tensor
            Logits tensor of shape ``(batch_size, seq_len, vocab_size)``
            representing predicted token probabilities.
        """
        batch_size: int = input_ids.size(0)
        seq_len: int = input_ids.size(1)

        # ------------------------------------------------------------------
        # Position IDs for embeddings
        # ------------------------------------------------------------------
        position_ids: torch.Tensor = torch.arange(
            start=0,
            end=seq_len,
            dtype=torch.long,
            device=input_ids.device,
        )
        position_ids: torch.Tensor = position_ids.unsqueeze(0).expand(
            batch_size, seq_len
        )

        # ------------------------------------------------------------------
        # Embedding lookup
        # ------------------------------------------------------------------
        token_embeddings: torch.Tensor = self.token_embedding(input_ids)  # (B, S, H)
        position_embeddings: torch.Tensor = self.position_embedding(position_ids)  # (B, S, H)
        hidden_states: torch.Tensor = token_embeddings + position_embeddings

        # ------------------------------------------------------------------
        # Pass through each transformer layer
        # ------------------------------------------------------------------
        for layer in self.layers:
            hidden_states = layer(hidden_states)

        # ------------------------------------------------------------------
        # Final normalization and projection to vocabulary space
        # ------------------------------------------------------------------
        hidden_states = self.layer_norm(hidden_states)
        logits: torch.Tensor = self.lm_head(hidden_states)
        return logits

    # ------------------------------------------------------------------
    # Hidden-state extraction utilities
    # ------------------------------------------------------------------
    def get_hidden_states(self, input_ids: torch.Tensor) -> List[torch.Tensor]:
        """
        Retrieve hidden states from every layer, including the input embedding.
        This is useful for interpretability, probing, and downstream analyses.

        Parameters
        ----------
        input_ids : torch.Tensor
            Token IDs of shape ``(batch_size, seq_len)``.

        Returns
        -------
        List[torch.Tensor]
            A list where each element corresponds to the hidden states of a
            specific layer (including the embedding layer).  Each tensor has
            shape ``(batch_size, seq_len, hidden_size)``.
        """
        batch_size: int = input_ids.size(0)
        seq_len: int = input_ids.size(1)

        # ------------------------------------------------------------------
        # Position IDs for embeddings
        # ------------------------------------------------------------------
        position_ids: torch.Tensor = torch.arange(
            start=0,
            end=seq_len,
            dtype=torch.long,
            device=input_ids.device,
        )
        position_ids: torch.Tensor = position_ids.unsqueeze(0).expand(
            batch_size, seq_len
        )

        # ------------------------------------------------------------------
        # Initial hidden state (embedding + positional encoding)
        # ------------------------------------------------------------------
        token_embeddings: torch.Tensor = self.token_embedding(input_ids)
        position_embeddings: torch.Tensor = self.position_embedding(position_ids)
        hidden_states: torch.Tensor = token_embeddings + position_embeddings

        # ------------------------------------------------------------------
        # Collect states at each layer
        # ------------------------------------------------------------------
        collected: List[torch.Tensor] = [hidden_states.clone()]
        current: torch.Tensor = hidden_states

        for layer in self.layers:
            current = layer(current)
            collected.append(current.clone())

        return collected

    # ------------------------------------------------------------------
    # Growth control interaction
    # ------------------------------------------------------------------
    def maybe_grow(self, loss: float) -> bool:
        """
        Convenience wrapper that evaluates a loss value and triggers layer
        growth if the surprise threshold is exceeded.

        Parameters
        ----------
        loss : float
            The latest training loss.

        Returns
        -------
        bool
            ``True`` if a layer was added, ``False`` otherwise.
        """
        should_grow: bool = self.growth_controller.evaluate(loss)
        if should_grow:
            self.grow_layer()
        return should_grow

    # ------------------------------------------------------------------
    # Persistence utilities
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """
        Serialize the model's state dictionary to the specified file path.
        The destination directory is created automatically if it does not exist.

        Parameters
        ----------
        path : str
            Destination file path (e.g., ``'models/seed.pt'``).
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        logging.info("Model checkpoint saved to %s", path)

    def load(self, path: str) -> None:
        """
        Load model parameters from a checkpoint file.  Raises a clear error
        if the file cannot be found.

        Parameters
        ----------
        path : str
            Path to a checkpoint file created by :meth:`save`.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        state_dict: Dict[str, Any] = torch.load(path, map_location="cpu")
        self.load_state_dict(state_dict)
        logging.info("Model checkpoint loaded from %s", path)

    # ------------------------------------------------------------------
    # Debug & representation utilities
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        """
        Return a concise string representation of the model.
        """
        return (
            f"SeedTransformer(num_layers={self.num_layers}, "
            f"hidden_size={self.config.hidden_size}, "
            f"max_layer={self.config.max_layer})"
        )

    def extra_repr(self) -> str:
        """
        Provide an extended multi-line description useful for ``print`` or
        ``logging`` output.  This method is optional but helpful for debugging.
        """
        lines: List[str] = [
            f"Configuration:",
            f"  vocab_size = {self.config.vocab_size}",
            f"  hidden_size = {self.config.hidden_size}",
            f"  num_heads = {self.config.num_heads}",
            f"  feedforward_dim = {self.config.feedforward_dim}",
            f"  dropout = {self.config.dropout}",
            f"  max_seq_length = {self.config.max_seq_length}",
            f"  num_layers (initial) = {self.config.num_layers}",
            f"  max_layer = {self.config.max_layer}",
            f"  surprise_coef = {self.config.surprise_coef}",
        ]
        return "\n".join(lines)


# ----------------------------------------------------------------------
# End of file
# ----------------------------------------------------------------------