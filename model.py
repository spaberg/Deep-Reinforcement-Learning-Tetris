import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from types_ import Observation

class Experience:
    def __init__(self):
        self.state: list[int] = None
        self.action: int = None
        self.reward: float = None
        self.next_state: list[int] = None
        self.done: bool = False

def pre_process(obs: Observation) -> torch.Tensor:
        return (
        torch.from_numpy(obs)
        .permute(2, 0, 1)
        .unsqueeze(0)
        )

class TetrisNet(nn.Module):
    def init(self, n_actions):
        super().init()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, stride=2),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        x = x.float() / 255.0 # RGB values from 0–255 become floats from 0–1
        x = self.features(x) # Input expected as (batch, channels, height, width)
        return self.head(x)

class TetrisAI:
    """
    PyTorch implementation of the TetrisAI class.
    - Loads a saved model if save_file_path is provided.
    - Otherwise, constructs a fresh model.
    - Has methods to save, predict, and train the model.
    """

    def __init__(self):
        # Create the model
        self.model = TetrisNet()

        # Define the optimizer and loss function
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.003)
        self.criterion = nn.MSELoss()

    def predict(self, obs: Observation) -> list[float]:  
        """
        obs: (R, G, B)
        """
        # Convert board to a float tensor with shape [1, 16]
        x = torch.as_tensor(obs)
        x = x.permute(2, 0, 1).unsqueeze(0)
        # Put model in evaluation mode and disable gradient tracking
        with torch.no_grad():
            prediction = self.model(x)

        return prediction

    def train(self, board: list[int], qvalues: list[float]) -> None:
        """
        Trains the model on one step using the given board as input and qvalues as the desired output.
        """
        # Put model in training mode
        self.model.train()

        # Convert data to tensors
        x = torch.tensor([board], dtype=torch.float32)
        y = torch.tensor([qvalues], dtype=torch.float32)

        # Zero the parameter gradients
        self.optimizer.zero_grad()

        # Forward + Backward + Optimize
        predictions = self.model(x)
        loss = self.criterion(predictions, y)
        loss.backward()
        self.optimizer.step()

