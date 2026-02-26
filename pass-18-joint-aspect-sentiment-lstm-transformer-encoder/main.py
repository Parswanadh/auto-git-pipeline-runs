# main.py
import argparse
import logging
from typing import List, Dict, Any, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TorchDataLoader

from data import (
    load_sample_data,
    tokenize_texts,
    SentimentDataset,
    DataLoader,
    PAD_TOKEN,
    UNK_TOKEN,
    CLS_TOKEN,
    SEP_TOKEN,
)
from model import AspectSentimentModel
from train import (
    LEARNING_RATE,
    EPOCHS,
    BATCH_SIZE,
    ASPECT_LOSS_WEIGHT,
    SENTIMENT_LOSS_WEIGHT,
    train_model,
    evaluate_model,
)
from utils import (
    accuracy,
    f1_score,
    save_model,
    load_model,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Tokenizer:
    """Simple tokenizer that uses word-level tokenization with special tokens."""
    
    def __init__(self, vocab_size: int = 30522):
        self.vocab_size = vocab_size
        self.vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, CLS_TOKEN: 2, SEP_TOKEN: 3}
        self.reverse_vocab = {0: PAD_TOKEN, 1: UNK_TOKEN, 2: CLS_TOKEN, 3: SEP_TOKEN}
        self.next_id = 4
    
    def tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenization with lowercasing."""
        return text.lower().split()
    
    def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
        """Convert tokens to IDs, building vocabulary on the fly."""
        ids = []
        for token in tokens:
            if token not in self.vocab:
                if self.next_id < self.vocab_size:
                    self.vocab[token] = self.next_id
                    self.reverse_vocab[self.next_id] = token
                    self.next_id += 1
                ids.append(self.vocab[UNK_TOKEN])
            else:
                ids.append(self.vocab[token])
        return ids
    
    def convert_ids_to_tokens(self, ids: List[int]) -> List[str]:
        """Convert IDs back to tokens."""
        return [self.reverse_vocab.get(idx, UNK_TOKEN) for idx in ids]


class InferenceApp:
    """
    Inference application that loads a trained model and classifies example sentences.
    """

    def __init__(self, model: AspectSentimentModel, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer

    def classify_sentences(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """
        Classify a list of sentences and return predictions with confidence scores.

        Args:
            sentences: List of input sentences to classify.

        Returns:
            List of dictionaries containing sentence, predicted sentiment, and confidence.
        """
        self.model.eval()
        results = []

        for sentence in sentences:
            # Tokenize and prepare input
            tokens = self.tokenizer.tokenize(sentence)
            # Add special tokens
            tokens = [CLS_TOKEN] + tokens + [SEP_TOKEN]
            input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
            input_ids = torch.tensor([input_ids], dtype=torch.long)

            with torch.no_grad():
                aspect_logits, sentiment_logits = self.model(input_ids)
                sentiment_probs = torch.softmax(sentiment_logits, dim=-1)
                sentiment_pred = torch.argmax(sentiment_probs, dim=-1).item()
                confidence = sentiment_probs[0][sentiment_pred].item()

            sentiment_label = "Positive" if sentiment_pred == 1 else "Negative"
            results.append({
                "sentence": sentence,
                "sentiment": sentiment_label,
                "confidence": confidence,
            })

        return results

    def run(self, example_sentences: List[str]) -> None:
        """
        Run inference on example sentences and print results.

        Args:
            example_sentences: List of sentences to classify.
        """
        logger.info("Running inference on example sentences...")
        results = self.classify_sentences(example_sentences)

        for result in results:
            print(f"Sentence: {result['sentence']} -> Sentiment: {result['sentiment']} (Confidence: {result['confidence']:.2f})")


def load_model_from_checkpoint(checkpoint_path: str, vocab_size: int) -> AspectSentimentModel:
    """
    Load model from checkpoint file.

    Args:
        checkpoint_path: Path to model checkpoint.
        vocab_size: Vocabulary size for model initialization.

    Returns:
        Loaded model with state dict restored.
    """
    model = AspectSentimentModel(
        vocab_size=vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        num_heads=4,
        num_sentiment_classes=2,
        num_aspect_types=3,
        dropout=0.1,
    )

    if torch.cuda.is_available():
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(next(model.parameters()).device)
    return model


def prepare_example_sentences() -> List[str]:
    """
    Prepare example sentences for demonstration.

    Returns:
        List of example sentences covering different sentiments.
    """
    return [
        "I love this product, it's amazing!",
        "The battery life is terrible and disappointing.",
        "Great quality but the price is too high.",
        "Not worth the money at all.",
        "Excellent performance and fast shipping!",
    ]


def main():
    parser = argparse.ArgumentParser(description="Aspect-Sentiment Joint Model Inference")
    parser.add_argument("--checkpoint", type=str, default="model_checkpoint.pth", help="Path to model checkpoint")
    parser.add_argument("--vocab_size", type=int, default=30522, help="Vocabulary size for model")
    args = parser.parse_args()

    # Load example data and tokenizer
    texts, labels = load_sample_data()
    tokenizer = Tokenizer(vocab_size=args.vocab_size)

    # Load trained model
    model = load_model_from_checkpoint(args.checkpoint, args.vocab_size)

    # Create inference app
    app = InferenceApp(model, tokenizer)

    # Prepare and classify example sentences
    example_sentences = prepare_example_sentences()
    app.run(example_sentences)


if __name__ == "__main__":
    main()


# model.py
import torch
import torch.nn as nn
from typing import Tuple, List, Dict, Any


class Tokenizer:
    """Placeholder tokenizer; real tokenization is handled elsewhere."""
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size


class BiGRUEncoder(nn.Module):
    """Bidirectional GRU encoder."""
    def __init__(self, embedding_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # pack sequence for padding handling
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, hidden = self.gru(packed)
        # concatenate forward and backward hidden states
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=-1)  # (num_layers*2, batch, hidden)
        hidden = hidden.view(self.num_layers, 2, -1, self.hidden_dim)
        # use the top layer output
        return hidden[-1]  # (batch, hidden_dim*2)


class TransformerEncoder(nn.Module):
    """Multi‑head self‑attention encoder built on top of LSTM outputs."""
    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int, dropout: float):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        # src shape: (batch, seq_len, hidden_dim)
        src = src.permute(1, 0, 2)  # (seq_len, batch, hidden_dim)
        encoded = self.transformer(src, src_key_padding_mask=~src_mask)  # (seq_len, batch, hidden_dim)
        return encoded.permute(1, 0, 2)  # (batch, seq_len, hidden_dim)


class AspectHead(nn.Module):
    """Token‑wise aspect classifier."""
    def __init__(self, hidden_dim: int, num_aspect_types: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, num_aspect_types)

    def forward(self, token_logits: torch.Tensor) -> torch.Tensor:
        # token_logits shape: (batch, seq_len, num_aspect_types)
        return self.proj(token_logits)


class SentimentHead(nn.Module):
    """Sentence‑level sentiment classifier."""
    def __init__(self, hidden_dim: int, num_sentiment_classes: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, num_sentiment_classes)

    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        # pooled_output shape: (batch, hidden_dim)
        return self.proj(pooled_output)


class AspectSentimentModel(nn.Module):
    """
    Joint aspect‑extraction and sentiment‑classification model.
    Uses a shared Bi‑GRU + Transformer encoder.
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
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_encoding = nn.Embedding(512, embedding_dim)  # simple learned positional embeddings
        self.encoder = nn.Sequential(
            BiGRUEncoder(embedding_dim, hidden_dim, num_layers, dropout),
            TransformerEncoder(hidden_dim, num_heads, num_layers, dropout),
        )
        self.aspect_head = AspectHead(hidden_dim * 2, num_aspect_types)
        self.sentiment_head = SentimentHead(hidden_dim * 2, num_sentiment_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            input_ids: LongTensor of shape (batch, seq_len) with token IDs.
            attention_mask: Binary tensor (batch, seq_len) where 1 = real token, 0 = padding.

        Returns:
            aspect_logits: (batch, seq_len, num_aspect_types)
            sentiment_logits: (batch, num_sentiment_classes)
        """
        # embedding lookup
        lengths = attention_mask.sum(dim=1)  # actual sequence lengths
        embeddings = self.embedding(input_ids)  # (batch, seq_len, emb_dim)
        # add positional encoding
        pos_indices = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0).expand_as(input_ids)
        pos_emb = self.pos_encoding(pos_indices)
        embeddings = embeddings + pos_emb

        # encode
        encoded = self.encoder(embeddings, attention_mask)  # (batch, seq_len, hidden_dim*2)
        encoded = self.dropout(encoded)

        # aspect head operates per token
        aspect_logits = self.aspect_head(encoded)  # (batch, seq_len, num_aspect_types)

        # sentiment head: use CLS token (first token) or mean‑pool over non‑pad tokens
        cls_representation = encoded[:, 0, :]  # (batch, hidden_dim*2)
        sentiment_logits = self.sentiment_head(cls_representation)  # (batch, num_sentiment_classes)

        return aspect_logits, sentiment_logits


# Additional utility modules (utils.py) remain unchanged for brevity.
# train.py and other supporting files would be updated similarly to export the needed symbols.