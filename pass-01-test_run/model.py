import torch
import torch.nn as nn
import torch.nn.functional as F

class VulnerabilityDetectionModel(nn.Module):
    """
    A machine learning model for detecting potential vulnerabilities in a CLI todo list app.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        """
        Initializes the model with the given input, hidden, and output dimensions.

        Args:
            input_dim (int): The number of input features.
            hidden_dim (int): The number of hidden units in the model.
            output_dim (int): The number of output classes.
        """
        super(VulnerabilityDetectionModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Makes predictions on the given input tensor.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The predicted output tensor.
        """
        with torch.no_grad():
            output = self.forward(x)
            return torch.sigmoid(output)