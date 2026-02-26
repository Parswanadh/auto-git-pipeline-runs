import torch
import torch.nn as nn
from torch.nn import functional as F
from typing import Tuple, Dict

class FusionLayer(nn.Module):
    """
    Multimodal fusion layer that aggregates and integrates input from all shards.

    Args:
        num_shards (int): Number of shards to fuse.
        shard_output_dim (int): Output dimension of each shard.
        fusion_output_dim (int): Output dimension of the fusion layer.

    Attributes:
        linear (nn.Linear): Linear layer to transform shard outputs.
        activation (nn.ReLU): Activation function for the linear layer.
    """

    def __init__(self, num_shards: int, shard_output_dim: int, fusion_output_dim: int):
        super(FusionLayer, self).__init__()
        self.linear = nn.Linear(num_shards * shard_output_dim, fusion_output_dim)
        self.activation = nn.ReLU()

    def forward(self, shard_outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Fuses the outputs of all shards.

        Args:
            shard_outputs (Dict[str, torch.Tensor]): Outputs of all shards, where each key is a shard name and each value is a tensor.

        Returns:
            torch.Tensor: Fused output tensor.
        """
        # Concatenate shard outputs along the last dimension
        fused_output = torch.cat(list(shard_outputs.values()), dim=-1)
        # Apply linear transformation and activation function
        fused_output = self.activation(self.linear(fused_output))
        return fused_output


class MultimodalFusion(nn.Module):
    """
    Multimodal fusion model that integrates vision, text, and audio shards.

    Args:
        vision_shard_dim (int): Output dimension of the vision shard.
        text_shard_dim (int): Output dimension of the text shard.
        audio_shard_dim (int): Output dimension of the audio shard.
        fusion_output_dim (int): Output dimension of the fusion layer.

    Attributes:
        fusion_layer (FusionLayer): Multimodal fusion layer.
    """

    def __init__(self, vision_shard_dim: int, text_shard_dim: int, audio_shard_dim: int, fusion_output_dim: int):
        super(MultimodalFusion, self).__init__()
        self.fusion_layer = FusionLayer(3, max(vision_shard_dim, text_shard_dim, audio_shard_dim), fusion_output_dim)

    def forward(self, vision_output: torch.Tensor, text_output: torch.Tensor, audio_output: torch.Tensor) -> torch.Tensor:
        """
        Fuses the outputs of vision, text, and audio shards.

        Args:
            vision_output (torch.Tensor): Output of the vision shard.
            text_output (torch.Tensor): Output of the text shard.
            audio_output (torch.Tensor): Output of the audio shard.

        Returns:
            torch.Tensor: Fused output tensor.
        """
        shard_outputs = {
            "vision": vision_output,
            "text": text_output,
            "audio": audio_output
        }
        return self.fusion_layer(shard_outputs)


def main():
    # Example usage
    vision_shard_dim = 128
    text_shard_dim = 128
    audio_shard_dim = 128
    fusion_output_dim = 256

    multimodal_fusion = MultimodalFusion(vision_shard_dim, text_shard_dim, audio_shard_dim, fusion_output_dim)

    vision_output = torch.randn(1, vision_shard_dim)
    text_output = torch.randn(1, text_shard_dim)
    audio_output = torch.randn(1, audio_shard_dim)

    fused_output = multimodal_fusion(vision_output, text_output, audio_output)
    print(fused_output.shape)


if __name__ == "__main__":
    main()