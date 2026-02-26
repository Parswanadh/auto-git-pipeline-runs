# model.py
import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Tuple

class SharedEncoder(nn.Module):
    """
    Shared LSTM-Transformer encoder that captures sequential dependencies
    and long-range context for both aspect and sentiment tasks.
    """
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim * 2,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True
            ),
            num_layers=1  # Single transformer layer on top of LSTM
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
        embedded = self.embedding(input_ids)
        lstm_out, _ = self.lstm(embedded)
        # Apply transformer encoder
        if attention_mask is not None:
            # Convert 0/1 mask to -inf/0 for transformer
            attn_mask = (1 - attention_mask).bool()
            transformer_out = self.transformer(lstm_out, src_key_padding_mask=attn_mask)
        else:
            transformer_out = self.transformer(lstm_out)
        out = self.layer_norm(transformer_out)
        out = self.dropout(out)
        return out


class AspectSentimentModel(nn.Module):
    """
    Joint aspect-sentiment model that shares a common encoder and has
    separate heads for aspect extraction and sentiment classification.
    """
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        num_sentiment_classes: int,
        num_aspect_types: int,
        dropout: float = 0.1
    ):
        super().__init__()
        self.encoder = SharedEncoder(
            vocab_size,
            embedding_dim,
            hidden_dim,
            num_layers,
            num_heads,
            dropout
        )
        # Projection layers for the two tasks
        self.aspect_proj = nn.Linear(hidden_dim * 2, num_aspect_types)
        self.sentiment_proj = nn.Linear(hidden_dim * 2, num_sentiment_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward pass through the shared encoder and both task heads.

        Args:
            input_ids: Tokenized input IDs (batch_size, seq_len)
            attention_mask: Mask for padding tokens (batch_size, seq_len)

        Returns:
            aspect_logits: Token-level aspect predictions (batch_size, seq_len, num_aspect_types)
            sentiment_logits: Sentence-level sentiment predictions (batch_size, num_sentiment_classes)
        """
        encoder_out = self.encoder(input_ids, attention_mask)  # (B, L, hidden*2)
        # Aspect head: token-wise classification
        aspect_logits = self.aspect_proj(encoder_out)  # (B, L, num_aspect_types)
        # Sentiment head: use the first token (CLS) as sentence representation
        cls_representation = encoder_out[:, 0, :]  # (B, hidden*2)
        sentiment_logits = self.sentiment_proj(cls_representation)  # (B, num_sentiment_classes)
        return aspect_logits, sentiment_logits


def initialize_model(config: dict) -> AspectSentimentModel:
    """
    Factory function to create a model from configuration.

    Args:
        config: Dictionary containing model hyperparameters

    Returns:
        Initialized AspectSentimentModel
    """
    return AspectSentimentModel(
        vocab_size=config['vocab_size'],
        embedding_dim=config['embedding_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        num_sentiment_classes=config['num_sentiment_classes'],
        num_aspect_types=config['num_aspect_types'],
        dropout=config['dropout']
    )