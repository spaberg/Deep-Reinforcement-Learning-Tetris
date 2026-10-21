import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from types_ import Observation

class TetrisNet(nn.Module):
    def __init__(self, in_channels=1, n_actions=5):
        super().__init__()

        self.features = nn.Sequential(
            # Input: (B, 1, 84, 84)
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            # Output: (B, 32, 20, 20)

            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            # Output: (B, 64, 9, 9)

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            # Output: (B, 64, 7, 7)
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        x = self.features(x)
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
        x = torch.from_numpy(obs).unsqueeze(0).unsqueeze(0) # convert to torch tensor and add channel and batch dimensions
        with torch.no_grad():
            prediction = self.model(x)
        return prediction

    def train(self, board: list[int], qvalues: list[float]) -> None:
        """
        Trains the model on one step using the given board as input and qvalues as the desired output.
        """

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

