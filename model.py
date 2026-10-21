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

    def __init__(self, batch_size, target_update_frequency, learning_rate):
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TetrisNet.to(self.device)
        self.target_model = TetrisNet.to(self.device)
        #self.target_model.eval()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        self.steps = 0

    def predict(self, obs: Observation) -> list[float]:  
        """
        obs: (R, G, B)
        """
        x = torch.from_numpy(obs).unsqueeze(0).unsqueeze(0) # convert to torch tensor and add channel and batch dimensions
        with torch.no_grad():
            prediction = self.model(x)
        return prediction

    def train(self, q_values, targets):

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=10.0
        )
        self.optimizer.step()

        self.steps += 1

        # Periodically synchronize the target network
        if self.steps % self.target_update_frequency == 0:
            self.target_model.load_state_dict(
                self.model.state_dict()
            )
        return loss.item()


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape=(84, 84)):
        self.capacity = capacity

        self.observations = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_observations = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.uint8)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)

        self.position = 0
        self.size = 0

    def add(self, state, action, reward, next_state, terminated):

        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.terminated[self.position] = terminated

        self.position = (self.position + 1) % self.capacity  # Advance position, overwriting the oldest transition when full.
        self.size = min(self.size + 1, self.capacity)

    def sample_uniform(self, batch_size: int):
        """Uniformly sample a random minibatch."""

        if self.size < batch_size:
            raise ValueError("Not enough transitions to sample.")

        indices = np.random.choice(self.size, size=batch_size, replace=False)

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.terminated[indices],
        )        

    def __len__(self):
        return self.size

