from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np

import rewards
from preprocessing import BOARD_COLUMNS, BOARD_ROWS, extract_board


class BoardObservation(gym.ObservationWrapper):
    """Expose the extracted boolean board instead of the raw Atari frame."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.preprocessing_seconds = 0.0
        self.preprocessing_calls = 0
        self.observation_space = gym.spaces.MultiBinary(
            n=(BOARD_ROWS, BOARD_COLUMNS),
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        board = extract_board(observation)
        self.preprocessing_calls += 1
        if board.shape != (BOARD_ROWS, BOARD_COLUMNS):
            raise ValueError(
                f"Expected board shape {(BOARD_ROWS, BOARD_COLUMNS)}, "
                f"got {board.shape}"
            )
        if board.dtype != np.bool_:
            raise ValueError("Extracted board must contain boolean values.")
        return board


class ShapedReward(gym.Wrapper):
    """Apply the project's reward shaping consistently to any algorithm."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.reward_calculator: rewards.RewardCalculator | None = None
        self.previous_observation: np.ndarray | None = None
        self.ale_episode_reward = 0.0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.reward_calculator = rewards.RewardCalculator(observation)
        self.previous_observation = observation
        self.ale_episode_reward = 0.0
        return observation, info

    def step(self, action):
        if (
            self.reward_calculator is None
            or self.previous_observation is None
        ):
            raise RuntimeError("The environment must be reset before stepping.")
        next_observation, reward, terminated, truncated, info = self.env.step(
            action
        )
        shaped_reward = self.reward_calculator.calculate(
            float(reward),
            self.previous_observation,
            next_observation,
            terminated=terminated,
        )
        self.previous_observation = next_observation
        info = dict(info)
        info["ale_reward"] = float(reward)
        self.ale_episode_reward += float(reward)
        if terminated or truncated:
            info["ale_episode_reward"] = self.ale_episode_reward
        return next_observation, shaped_reward, terminated, truncated, info


def make_environment(
    *,
    render_mode: str | None = None,
) -> gym.Env:
    gym.register_envs(ale_py)
    env: gym.Env = gym.make("ALE/Tetris-v5", render_mode=render_mode)
    env = BoardObservation(env)
    env = ShapedReward(env)
    return gym.wrappers.RecordEpisodeStatistics(env)


def next_run_number(output_dir: Path, algorithm: str) -> int:
    run_number = 0
    while (
        (output_dir / f"tetris_{algorithm}_{run_number}.pt").exists()
        or (output_dir / f"tetris_{algorithm}_{run_number}.zip").exists()
        or (output_dir / f"training_results_{algorithm}_{run_number}.npz").exists()
    ):
        run_number += 1
    return run_number
