import numpy as np
import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing
import torch
import time
from collections import defaultdict
from tqdm import tqdm
from model import TetrisAI, ReplayBuffer
import ale_py
from types_ import Observation
import torch.nn as nn
from preprocessing import BOARD_COLUMNS, BOARD_ROWS, extract_board


class BoardObservation(gym.ObservationWrapper):
    """Expose the extracted boolean board instead of the raw Atari frame."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.preprocessing_seconds = 0.0
        self.preprocessing_calls = 0
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=(BOARD_ROWS, BOARD_COLUMNS),
            dtype=np.bool_,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        start = time.perf_counter()
        board = extract_board(observation)
        self.preprocessing_seconds += time.perf_counter() - start
        self.preprocessing_calls += 1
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
        self.inference_seconds = 0.0
        self.inference_calls = 0
        self.update_seconds = 0.0
        self.update_calls = 0

    def get_action(self, obs: np.ndarray) -> int:  # epsilon greedy policy
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        start = time.perf_counter()
        q_values = self.model.predict(obs)
        self.inference_seconds += time.perf_counter() - start
        self.inference_calls += 1
        action = q_values.argmax(dim=1).item()
        return action
    
    def update(self, batch):
        start = time.perf_counter()
        observations, actions, rewards, next_observations, terminated = batch
        device = self.model.device

        observations = torch.as_tensor(
            observations, dtype=torch.float32, device=device
        ).unsqueeze(1)

        actions = torch.as_tensor(
            actions, dtype=torch.long, device=device
        )
        rewards = torch.as_tensor(
            rewards, dtype=torch.float32, device=device
        )
        next_observations = torch.as_tensor(
            next_observations, dtype=torch.float32, device=device
        ).unsqueeze(1)
        terminated = torch.as_tensor(
            terminated, dtype=torch.float32, device=device
        )

        q_values = self.model.model(observations).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():
            next_q_values = self.model.target_model(
                next_observations
            ).max(dim=1).values

            targets = (
                rewards
                + self.discount_factor
                * (1.0 - terminated)
                * next_q_values
            )

        loss = self.model.train(q_values, targets)
        self.update_seconds += time.perf_counter() - start
        self.update_calls += 1

        """print(
            f"loss={loss:.12e} | "
            f"Q mean={q_values.mean().item():.8f} | "
            f"target mean={targets.mean().item():.8f} | "
            f"TD error max={(targets - q_values).abs().max().item():.8e} | "
            f"reward mean={rewards.mean().item():.4f}"
        )"""

        return loss


    def decay_epsilon(self):
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)

print(torch.cuda.is_available())
gym.register_envs(ale_py)

# Create environment and agent
env = gym.make("ALE/Tetris-v5")
board_env = BoardObservation(env)

n_episodes = 1000
env = gym.wrappers.RecordEpisodeStatistics(board_env, buffer_length=n_episodes)

model = TetrisAI(
    batch_size=32,
    target_update_frequency=1000,
    learning_rate=1e-4,
    n_actions=env.action_space.n,
)
print(
    f"device={model.device} parameters={model.parameter_count()} "
    f"loss={model.loss_fn.__class__.__name__}"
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
    episode_start = time.perf_counter()
    preprocessing_start = board_env.preprocessing_seconds
    inference_start = agent.inference_seconds
    update_start = agent.update_seconds
    update_calls_start = agent.update_calls
    step_count = 0
    obs, info = env.reset()
    done = False
    episode_losses = []
    cumulative_episode_reward = 0.0

    while not done:
        step_count += 1
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        cumulative_episode_reward += reward

        replay_buffer.add(
            observation=obs,
            action=action,
            reward=reward,
            next_observation=next_obs,
            terminated=terminated,
        )

        if len(replay_buffer) >= model.batch_size:
            batch = replay_buffer.sample_uniform(model.batch_size)
            loss = agent.update(batch)
            episode_losses.append(loss)
            """if model.steps % 1000 == 0:
                print(
                    f"Reward min/max: "
                    f"{batch[2].min():.4f} / {batch[2].max():.4f}"
                )
                print(
                    f"Nonzero rewards: "
                    f"{np.count_nonzero(batch[2])}/{len(batch[2])}"
                )"""

        done = terminated or truncated
        obs = next_obs
    
    episode_return = info.get("episode", {}).get("r")
    episode_length = info.get("episode", {}).get("l")

    #print(f"episode reward={cumulative_episode_reward}")

    agent.decay_epsilon()

    elapsed = time.perf_counter() - episode_start
    episode_update_calls = agent.update_calls - update_calls_start
    tqdm.write(
        f"episode={episode} steps={step_count} updates={episode_update_calls} "
        f"time={elapsed:.2f}s ({elapsed / step_count:.4f}s/step) "
        f"env_step={elapsed - (agent.inference_seconds - inference_start) - (agent.update_seconds - update_start):.2f}s "
        f"preprocess={board_env.preprocessing_seconds - preprocessing_start:.2f}s "
        f"inference={agent.inference_seconds - inference_start:.2f}s "
        f"updates={agent.update_seconds - update_start:.2f}s "
        f"loss={np.mean(episode_losses) if episode_losses else float('nan'):.4f} "
        f"epsilon={agent.epsilon:.3f}"
    )
