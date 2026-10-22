import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from types_ import Observation

class TetrisNet(nn.Module):
    def __init__(self, in_channels=1, n_actions=5):
        super().__init__()

        self.features = nn.Sequential(
            # Input: (B, 1, 20, 10)
            nn.Conv2d(in_channels, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Output: (B, 8, 10, 5)
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Output: (B, 16, 5, 3)
            nn.AdaptiveAvgPool2d((2, 1)),
            # Output: (B, 16, 2, 1)
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 2 * 1, 32),
            nn.ReLU(),
            nn.Linear(32, n_actions),
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x)


class TetrisAI:
    def __init__(
        self,
        batch_size,
        target_update_frequency,
        learning_rate,
        n_actions,
    ):
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = TetrisNet(n_actions=n_actions).to(self.device)
        self.target_model = TetrisNet(
            n_actions=n_actions
        ).to(self.device)

        self.target_model.load_state_dict(
            self.model.state_dict()
        )
        self.target_model.eval()

        self.optimizer = optim.Adam(
            self.model.parameters(), lr=learning_rate
        )
        self.loss_fn = nn.SmoothL1Loss()
        self.steps = 0

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    def predict(self, obs: Observation, target: bool = False):
        network = self.target_model if target else self.model
        x = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device
        )

        if x.ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 3:
            x = x.unsqueeze(1)
        else:
            raise ValueError(f"Unexpected observation shape: {x.shape}")

        with torch.no_grad():
            return network(x)

    def train(self, q_values, targets):
        loss = self.loss_fn(q_values, targets.detach())

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=10.0
        )
        self.optimizer.step()

        self.steps += 1

        if self.steps % self.target_update_frequency == 0:
            self.target_model.load_state_dict(
                self.model.state_dict()
            )

        return loss.item()


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape=(20, 10)):
        self.capacity = capacity

        self.observations = np.zeros((capacity, *obs_shape), dtype=np.bool_)
        self.next_observations = np.zeros((capacity, *obs_shape), dtype=np.bool_)
        self.actions = np.zeros(capacity, dtype=np.uint8)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)

        self.position = 0
        self.size = 0

    def add(self, observation, action, reward, next_observation, terminated):

        self.observations[self.position] = observation
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_observations[self.position] = next_observation
        self.terminated[self.position] = terminated

        self.position = (self.position + 1) % self.capacity  # Advance position, overwriting the oldest transition when full.
        self.size = min(self.size + 1, self.capacity)

    def sample_uniform(self, batch_size: int):  # supposedly consecutive observations are highly correlated, so we want to sample uniformly at random for faster training
        """Uniformly sample a random minibatch."""

        if self.size < batch_size:
            raise ValueError("Not enough transitions to sample.")

        indices = np.random.choice(self.size, size=batch_size, replace=False)

        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_observations[indices],
            self.terminated[indices],
        )        

    def __len__(self):
        return self.size
