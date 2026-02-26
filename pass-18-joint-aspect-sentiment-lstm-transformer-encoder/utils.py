import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import os

def accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate accuracy between predictions and targets.

    Args:
        preds (torch.Tensor): Predicted class indices (shape: [batch_size, num_classes]).
        targets (torch.Tensor): True class indices (shape: [batch_size]).

    Returns:
        float: Accuracy as a percentage.
    """
    # Get the predicted class indices
    predicted_classes = torch.argmax(preds, dim=1)
    # Calculate the number of correct predictions
    correct = (predicted_classes == targets).sum().item()
    # Calculate accuracy
    total = targets.size(0)
    return correct / total

def f1_score(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate F1 score between predictions and targets.

    Args:
        preds (torch.Tensor): Predicted class indices (shape: [batch_size, num_classes]).
        targets (torch.Tensor): True class indices (shape: [batch_size]).

    Returns:
        float: F1 score as a percentage.
    """
    # Get the predicted class indices
    predicted_classes = torch.argmax(preds, dim=1)
    # Calculate true positives, false positives, and false negatives
    tp = ((predicted_classes == 1) & (targets == 1)).sum().item()
    fp = ((predicted_classes == 1) & (targets == 0)).sum().item()
    fn = ((predicted_classes == 0) & (targets == 1)).sum().item()
    # Calculate precision and recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    # Calculate F1 score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return f1

def save_model(model: 'AspectSentimentModel', path: str) -> None:
    """
    Save the model to the specified path.

    Args:
        model (AspectSentimentModel): The model to save.
        path (str): The path to save the model.
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Save the model state dictionary
    torch.save(model.state_dict(), path)

def load_model(path: str) -> 'AspectSentimentModel':
    """
    Load a model from the specified path.

    Args:
        path (str): The path to load the model from.

    Returns:
        AspectSentimentModel: The loaded model.
    """
    # Load the model state dictionary
    state_dict = torch.load(path, map_location=torch.device('cpu'))
    # Create a new model instance
    model = AspectSentimentModel(
        vocab_size=state_dict['embedding.weight'].size(0),
        embedding_dim=state_dict['embedding.weight'].size(1),
        hidden_dim=state_dict['lstm.weight_ih_l0'].size(1) // 4,
        num_layers=state_dict['lstm.weight_ih_l0'].size(0) // (state_dict['embedding.weight'].size(1) * 4),
        num_heads=state_dict['transformer.layers.0.self_attn.num_heads'],
        num_sentiment_classes=state_dict['sentiment_head.weight'].size(0),
        num_aspect_types=state_dict['aspect_head.weight'].size(0)
    )
    # Load the state dictionary into the model
    model.load_state_dict(state_dict)
    return model