import argparse
import logging
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import SentimentDataset, collate_fn, load_sample_data
from utils import accuracy, f1_score, save_model, load_model

# Constants
LEARNING_RATE: float = 1e-3
EPOCHS: int = 10
BATCH_SIZE: int = 32
ASPECT_LOSS_WEIGHT: float = 0.5
SENTIMENT_LOSS_WEIGHT: float = 0.5

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    aspect_loss_weight: float = ASPECT_LOSS_WEIGHT,
    sentiment_loss_weight: float = SENTIMENT_LOSS_WEIGHT,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> None:
    """Train the aspect‑sentiment model with joint loss."""
    logger.info(f"Training on device: {device}")

    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    criterion_aspect = nn.CrossEntropyLoss(ignore_index=-1)
    criterion_sentiment = nn.CrossEntropyLoss()

    best_val_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        total_aspect_loss = 0.0
        total_sentiment_loss = 0.0
        total_batches = 0

        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}") as pbar:
            for batch in pbar:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                aspect_labels = batch["aspect_labels"].to(device)
                sentiment_labels = batch["sentiment_labels"].to(device)

                # Expand aspect_labels to token level shape (batch, seq_len)
                seq_len = input_ids.size(1)
                aspect_labels = aspect_labels.unsqueeze(1).repeat(1, seq_len)

                optimizer.zero_grad()

                aspect_logits, sentiment_logits = model(input_ids, attention_mask)

                aspect_loss = criterion_aspect(
                    aspect_logits.view(-1, aspect_logits.size(-1)), 
                    aspect_labels.view(-1)
                )
                sentiment_loss = criterion_sentiment(sentiment_logits, sentiment_labels)

                joint_loss = (aspect_loss_weight * aspect_loss) + (sentiment_loss_weight * sentiment_loss)

                joint_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_aspect_loss += aspect_loss.item()
                total_sentiment_loss += sentiment_loss.item()
                total_batches += 1

                pbar.set_postfix({
                    'aspect_loss': f"{total_aspect_loss/total_batches:.4f}",
                    'sentiment_loss': f"{total_sentiment_loss/total_batches:.4f}",
                    'joint_loss': f"{joint_loss.item():.4f}"
                })

        # Validation
        val_aspect_f1, val_sentiment_acc = evaluate_model(model, val_loader, device)
        logger.info(f"Epoch {epoch+1} - Val Aspect F1: {val_aspect_f1:.4f}, Val Sentiment Acc: {val_sentiment_acc:.4f}")

        scheduler.step(joint_loss.item())

        if val_sentiment_acc > best_val_accuracy:
            best_val_accuracy = val_sentiment_acc
            save_model(model, f"best_model_epoch{epoch+1}.pth")
            logger.info(f"Best model saved with accuracy: {val_sentiment_acc:.4f}")


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Tuple[float, float]:
    """Evaluate model on validation set."""
    model.eval()
    total_aspect_preds = []
    total_aspect_labels = []
    total_sentiment_preds = []
    total_sentiment_labels = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            aspect_labels = batch["aspect_labels"].to(device)
            sentiment_labels = batch["sentiment_labels"].to(device)

            # Expand aspect_labels to token level for evaluation
            seq_len = input_ids.size(1)
            aspect_labels = aspect_labels.unsqueeze(1).repeat(1, seq_len)

            aspect_logits, sentiment_logits = model(input_ids, attention_mask)

            aspect_preds = torch.argmax(aspect_logits, dim=-1)
            sentiment_preds = torch.argmax(sentiment_logits, dim=-1)

            total_aspect_preds.extend(aspect_preds.view(-1).cpu().numpy())
            total_aspect_labels.extend(aspect_labels.view(-1).cpu().numpy())
            total_sentiment_preds.extend(sentiment_preds.cpu().numpy())
            total_sentiment_labels.extend(sentiment_labels.cpu().numpy())

    # Filter out padding tokens for aspect F1
    valid_indices = [i for i, label in enumerate(total_aspect_labels) if label != -1]
    filtered_aspect_preds = np.array(total_aspect_preds)[valid_indices]
    filtered_aspect_labels = np.array(total_aspect_labels)[valid_indices]

    aspect_f1 = f1_score(filtered_aspect_labels, filtered_aspect_preds)
    sentiment_acc = accuracy(np.array(total_sentiment_labels), np.array(total_sentiment_preds))

    return aspect_f1, sentiment_acc


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train aspect-sentiment joint model")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--aspect-weight", type=float, default=ASPECT_LOSS_WEIGHT, help="Aspect loss weight")
    parser.add_argument("--sentiment-weight", type=float, default=SENTIMENT_LOSS_WEIGHT, help="Sentiment loss weight")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="models", help="Directory to save models")
    return parser.parse_args()


def main() -> None:
    """Main training entry point."""
    args = parse_args()
    set_seed(args.seed)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Load sample data
    texts, labels = load_sample_data()
    logger.info(f"Loaded {len(texts)} sample texts")

    # Simple whitespace tokenizer (placeholder)
    def simple_tokenizer(text: str) -> List[str]:
        return text.split()

    # Split into train / validation
    train_texts, val_texts = texts[:80], texts[80:]
    train_labels, val_labels = labels[:80], labels[80:]

    train_dataset = SentimentDataset(train_texts, train_labels, simple_tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, simple_tokenizer)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        collate_fn=collate_fn
    )

    # Model initialization (placeholder dimensions)
    vocab_size = 1000
    embedding_dim = 128
    hidden_dim = 256
    num_layers = 2
    num_heads = 4
    num_sentiment_classes = 2  # Positive, Negative
    num_aspect_types = 5       # Example aspect types

    model = nn.Module()  # placeholder; in real code replace with AspectSentimentModel
    # The actual model class should be imported from model.py; kept generic here for compatibility
    # from model import AspectSentimentModel
    # model = AspectSentimentModel(
    #     vocab_size=vocab_size,
    #     embedding_dim=embedding_dim,
    #     hidden_dim=hidden_dim,
    #     num_layers=num_layers,
    #     num_heads=num_heads,
    #     num_sentiment_classes=num_sentiment_classes,
    #     num_aspect_types=num_aspect_types
    # )

    logger.info(f"Model initialized with vocab_size={vocab_size}, embedding_dim={embedding_dim}")

    # Train model
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        aspect_loss_weight=args.aspect_weight,
        sentiment_loss_weight=args.sentiment_weight
    )

    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()