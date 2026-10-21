import numpy as np
import gymnasium as gym
from collections import defaultdict
from tqdm import tqdm
from matplotlib import pyplot as plt
from model import TetrisAI, ReplayBuffer
import ale_py
from types_ import Observation
import torch.nn as nn
from preprocessing import BOARD_COLUMNS, BOARD_ROWS, extract_board


class BoardObservation(gym.ObservationWrapper):
    """Expose the extracted boolean board instead of the raw Atari frame."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=(BOARD_ROWS, BOARD_COLUMNS),
            dtype=np.bool_,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        board = extract_board(observation)
        if board.shape != (BOARD_ROWS, BOARD_COLUMNS):
            raise ValueError(f"Expected board shape {(BOARD_ROWS, BOARD_COLUMNS)}, got {board.shape}")
        if board.dtype != np.bool_ or not np.all(np.isin(board, (False, True))):
            raise ValueError("Extracted board must contain only boolean values")
        return board


class TetrisAgent:
    def __init__(
        self,
        env: gym.Env,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        model: TetrisAI,
        discount_factor: float = 0.95,
    ):
        self.env = env
        self.discount_factor = discount_factor
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        self.model = model

    def get_action(self, obs: np.ndarray) -> int:  # epsilon greedy policy
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        self.model.model.eval()
        q_values = self.model.predict(obs)
        action = q_values.argmax(dim=1).item()
        self.model.model.train()
        return action

    def update(self, batch):
        """
        Perform one DQN gradient update.

        batch = (states, actions, rewards, next_states, terminated)
        Each item contains a minibatch sampled from replay memory.
        """
        observations, actions, rewards, next_observations, terminated = batch
        q_values = self.model.predict(observations).gather(1, actions.unsqueeze(1)).squeeze(1)

        next_q_values = self.target_model.predict(next_observations).max(dim=1).values

        targets = rewards + self.discount_factor * (1.0 - terminated) * next_q_values
        loss = self.model.train(q_values, targets)
        return loss

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(
            self.final_epsilon,
            self.epsilon - self.epsilon_decay,
        )


gym.register_envs(ale_py)

# Create environment and agent
env = gym.make("ALE/Tetris-v5")
env = BoardObservation(env)

n_episodes = 1000
env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)

model = TetrisAI(
    batch_size=32,
    target_update_frequency=1000,
    learning_rate=0.01
)
agent = TetrisAgent(
    env=env,
    initial_epsilon=1.0,
    epsilon_decay=0.001,
    final_epsilon=0.05,
    model=model,
    discount_factor=0.99,
)

replay_buffer = ReplayBuffer(
    capacity=10000,
    obs_shape=(BOARD_ROWS, BOARD_COLUMNS),
)

for episode in tqdm(range(n_episodes)):
    obs, info = env.reset()
    done = False

    while not done:
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        replay_buffer.add(
            state=obs,
            action=action,
            reward=reward,
            next_state=next_obs,
            terminated=terminated,
        )

        if len(replay_buffer) >= model.batch_size:
            batch = replay_buffer.sample_uniform(model.batch_size)
            loss = agent.update(obs, action, reward, terminated, next_obs)
            if model.step % 1000 == 0:
                print(f"Step: {model.step}, Loss: {loss:.4f}")

        done = terminated or truncated
        obs = next_obs

    agent.decay_epsilon()

def get_moving_avgs(arr, window, convolution_mode):
    """Compute moving average to smooth noisy data."""
    return np.convolve(
        np.array(arr).flatten(),
        np.ones(window),
        mode=convolution_mode
    ) / window
"""
# Smooth over a 500-episode window
rolling_length = 500
fig, axs = plt.subplots(ncols=3, figsize=(12, 5))

# Episode rewards (win/loss performance)
axs[0].set_title("Episode rewards")
reward_moving_average = get_moving_avgs(
    env.return_queue,
    rolling_length,
    "valid"
)
axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
axs[0].set_ylabel("Average Reward")
axs[0].set_xlabel("Episode")

# Episode lengths (how many actions per hand)
axs[1].set_title("Episode lengths")
length_moving_average = get_moving_avgs(
    env.length_queue,
    rolling_length,
    "valid"
)
axs[1].plot(range(len(length_moving_average)), length_moving_average)
axs[1].set_ylabel("Average Episode Length")
axs[1].set_xlabel("Episode")

# Training error (how much we're still learning)
axs[2].set_title("Training Error")
training_error_moving_average = get_moving_avgs(
    agent.training_error,
    rolling_length,
    "same"
)
axs[2].plot(range(len(training_error_moving_average)), training_error_moving_average)
axs[2].set_ylabel("Temporal Difference Error")
axs[2].set_xlabel("Step")

plt.tight_layout()
plt.show()"""