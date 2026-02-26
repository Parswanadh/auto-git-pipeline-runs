import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Tuple
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int = 5000) -> None:
        super().__init__()
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        encoding = self.pe[:, :seq_len, :].to(x.device)
        return x + encoding

class BabyDragonModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        n_layers: int = 1,
        n_heads: int = 1,
        max_seq_len: int = 16,
        surprise_thresh: float = 0.5,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.surprise_thresh = surprise_thresh
        self._layer_counter = n_layers

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.surprise_head = nn.Linear(d_model, 1)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.embedding(input_ids)
        x = self.pos_encoder(x)
        encoded = self.encoder(x)
        surprise = self.compute_surprise(encoded)
        self.maybe_grow_layer(surprise)
        return encoded, surprise

    def compute_surprise(self, logits: torch.Tensor) -> torch.Tensor:
        pooled = logits.mean(dim=1)
        raw_surprise = self.surprise_head(pooled)
        surprise = torch.sigmoid(raw_surprise)
        return surprise

    def maybe_grow_layer(self, surprise: torch.Tensor) -> None:
        if surprise.max().item() > self.surprise_thresh:
            self.add_layer(layer_type="ffn")

    def add_layer(self, layer_type: str = "ffn") -> None:
        if layer_type != "ffn":
            raise ValueError("Only 'ffn' layer type is supported for dynamic growth.")
        new_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            batch_first=True,
            activation="gelu",
        )
        layer_idx = self._layer_counter
        self.add_module(f"encoder_layer_{layer_idx}", new_layer)
        self.encoder.layers.append(new_layer)
        self._layer_counter += 1

    def get_surprise_threshold(self) -> float:
        return self.surprise_thresh

    def set_surprise_threshold(self, new_thresh: float) -> None:
        if new_thresh < 0.0:
            raise ValueError("Surprise threshold must be non-negative.")
        self.surprise_thresh = new_thresh

class GrowthController:
    def __init__(self, model: BabyDragonModel, optimizer: Adam, scheduler: ExponentialLR):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.max_layers = 10
        self.growth_stats = {"layers": 0, "surprise": []}

    def train_step(self, input_ids: torch.Tensor, labels: torch.Tensor) -> None:
        self.model.train()
        output = self.model(input_ids)
        loss = F.mse_loss(output[1], labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        surprise = output[1]
        if surprise.max().item() > self.model.get_surprise_threshold():
            self.model.maybe_grow_layer(surprise)
            self.growth_stats["layers"] += 1
            self.growth_stats["surprise"].append(surprise.max().item())

    def evaluate(self, input_ids: torch.Tensor, labels: torch.Tensor) -> float:
        self.model.eval()
        with torch.no_grad():
            output = self.model(input_ids)
            loss = F.mse_loss(output[1], labels)
        return loss.item()

def init_model(config: Dict) -> BabyDragonModel:
    vocab_size = config.get("vocab_size")
    if vocab_size is None:
        raise ValueError("Configuration must specify 'vocab_size'.")
    d_model = config.get("d_model", 32)
    n_layers = config.get("n_layers", 1)
    n_heads = config.get("n_heads", 1)
    max_seq_len = config.get("max_seq_len", 16)
    surprise_thresh = config.get("surprise_thresh", 0.5)
    model = BabyDragonModel(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
        surprise_thresh=surprise_thresh,
    )
    return model

def count_parameters(model: nn.Module) -> int:
    total_params = 0
    for param in model.parameters():
        if param.requires_grad:
            total_params += param.numel()
    return total_params

def model_summary(model: nn.Module) -> str:
    lines = [
        "BabyDragonModel Summary",
        f"Vocabulary size      : {model.vocab_size}",
        f"Model dimension      : {model.d_model}",
        f"Initial layers       : {model._layer_counter - (model._layer_counter - 1)}",
        f"Number of heads      : {model.n_heads}",
        f"Surprise threshold   : {model.surprise_thresh}",
        f"Positional length    : {model.pos_encoder.pe.shape[1]}",
        f"Total parameters     : {count_parameters(model):,}",
    ]
    return "\n".join(lines)

if __name__ == "__main__":
    config = {
        "vocab_size": 1000,
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 1,
        "max_seq_len": 16,
        "surprise_thresh": 0.5,
    }
    model = init_model(config)
    optimizer = Adam(model.parameters(), lr=1e-4)
    scheduler = ExponentialLR(optimizer, gamma=0.9)
    growth_controller = GrowthController(model, optimizer, scheduler)
    input_ids = torch.randint(0, 1000, (32, 16))
    labels = torch.randn(32, 1)
    for i in range(10):
        growth_controller.train_step(input_ids, labels)
        loss = growth_controller.evaluate(input_ids, labels)
        print(f"Iteration {i+1}, Loss: {loss:.4f}")
    print(model_summary(model))