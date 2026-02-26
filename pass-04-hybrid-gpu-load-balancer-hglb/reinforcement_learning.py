import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple

class ReinforcementLearningModule:
    """
    This class implements the reinforcement learning module for the Hybrid GPU Load Balancer.
    It uses a deep learning framework to continuously optimize task allocation and routing for minimal tail latency.
    """

    def __init__(self, num_experts: int, num_gpus: int, learning_rate: float = 0.001):
        """
        Initialize the reinforcement learning module.

        Args:
        - num_experts (int): The number of expert shards.
        - num_gpus (int): The number of GPUs in the cluster.
        - learning_rate (float, optional): The learning rate for the optimizer. Defaults to 0.001.
        """
        self.num_experts = num_experts
        self.num_gpus = num_gpus
        self.learning_rate = learning_rate
        self.model = self._build_model()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def _build_model(self) -> nn.Module:
        """
        Build the neural network model for the reinforcement learning module.

        Returns:
        - nn.Module: The neural network model.
        """
        model = nn.Sequential(
            nn.Linear(self.num_experts + self.num_gpus, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.num_experts * self.num_gpus)
        )
        return model

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """
        Select an action based on the current state.

        Args:
        - state (np.ndarray): The current state of the system.

        Returns:
        - np.ndarray: The selected action.
        """
        state = torch.tensor(state, dtype=torch.float32)
        q_values = self.model(state)
        q_values = q_values.view(self.num_experts, self.num_gpus)
        action = torch.argmax(q_values, dim=1)
        return action.numpy()

    def update(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray) -> None:
        """
        Update the model based on the experience.

        Args:
        - state (np.ndarray): The current state of the system.
        - action (np.ndarray): The selected action.
        - reward (float): The reward for the action.
        - next_state (np.ndarray): The next state of the system.
        """
        state = torch.tensor(state, dtype=torch.float32)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float32)
        next_state = torch.tensor(next_state, dtype=torch.float32)
        q_values = self.model(state)
        q_values = q_values.view(self.num_experts, self.num_gpus)
        q_value = q_values[range(self.num_experts), action]
        with torch.no_grad():
            next_q_values = self.model(next_state)
            next_q_values = next_q_values.view(self.num_experts, self.num_gpus)
            next_q_value = torch.max(next_q_values, dim=1)[0]
        loss = (q_value - (reward + 0.9 * next_q_value)) ** 2
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

class ExperienceReplay(Dataset):
    """
    This class implements the experience replay buffer for the reinforcement learning module.
    """

    def __init__(self, capacity: int):
        """
        Initialize the experience replay buffer.

        Args:
        - capacity (int): The capacity of the buffer.
        """
        self.capacity = capacity
        self.buffer = []

    def add_experience(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray) -> None:
        """
        Add an experience to the buffer.

        Args:
        - state (np.ndarray): The current state of the system.
        - action (np.ndarray): The selected action.
        - reward (float): The reward for the action.
        - next_state (np.ndarray): The next state of the system.
        """
        experience = (state, action, reward, next_state)
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[np.random.randint(0, self.capacity)] = experience

    def __len__(self) -> int:
        """
        Get the length of the buffer.

        Returns:
        - int: The length of the buffer.
        """
        return len(self.buffer)

    def __getitem__(self, index: int) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """
        Get an experience from the buffer.

        Args:
        - index (int): The index of the experience.

        Returns:
        - Tuple[np.ndarray, np.ndarray, float, np.ndarray]: The experience.
        """
        return self.buffer[index]

def main():
    num_experts = 10
    num_gpus = 5
    rl_module = ReinforcementLearningModule(num_experts, num_gpus)
    experience_replay = ExperienceReplay(1000)
    for _ in range(1000):
        state = np.random.rand(num_experts + num_gpus)
        action = rl_module.select_action(state)
        reward = np.random.rand()
        next_state = np.random.rand(num_experts + num_gpus)
        experience_replay.add_experience(state, action, reward, next_state)
        experience = experience_replay[np.random.randint(0, len(experience_replay))]
        rl_module.update(experience[0], experience[1], experience[2], experience[3])

if __name__ == "__main__":
    main()