import argparse
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch

from model import TetrisAI
from preprocessing import BOARD_COLUMNS, BOARD_ROWS, extract_board


class BoardObservation(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = gym.spaces.MultiBinary(
            n=(BOARD_ROWS, BOARD_COLUMNS),
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        board = extract_board(observation)
        if board.shape != (BOARD_ROWS, BOARD_COLUMNS):
            raise ValueError(
                f"Expected board shape {(BOARD_ROWS, BOARD_COLUMNS)}, "
                f"got {board.shape}"
            )
        return board


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved Tetris DQN checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/tetris_dqn.pt"),
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Open a game window while evaluating.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/evaluation_results.npz"),
    )
    args = parser.parse_args()

    if args.episodes < 1:
        raise ValueError("The number of evaluation episodes must be at least 1.")

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["config"]

    gym.register_envs(ale_py)
    base_env = gym.make(
        "ALE/Tetris-v5",
        render_mode="human" if args.render else None,
    )
    env = gym.wrappers.RecordEpisodeStatistics(BoardObservation(base_env))
    model = TetrisAI(
        batch_size=config["batch_size"],
        target_update_frequency=config["target_update_frequency"],
        learning_rate=config["learning_rate"],
        n_actions=config["n_actions"],
    )
    model.model.load_state_dict(checkpoint["model_state_dict"])
    model.model.eval()

    rewards = []
    lengths = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset()
            terminated = truncated = False
            reward_total = 0.0
            steps = 0
            while not (terminated or truncated):
                action = model.predict(obs).argmax(dim=1).item()
                obs, reward, terminated, truncated, _ = env.step(action)
                reward_total += float(reward)
                steps += 1
            rewards.append(reward_total)
            lengths.append(steps)
            print(
                f"episode={episode + 1}/{args.episodes} "
                f"reward={reward_total:.2f} steps={steps}"
            )
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        episode_rewards=np.asarray(rewards, dtype=np.float32),
        episode_lengths=np.asarray(lengths, dtype=np.int32),
    )
    print(
        f"Evaluation complete: mean_reward={np.mean(rewards):.2f} "
        f"mean_length={np.mean(lengths):.2f}"
    )
    print(f"Saved evaluation results to {args.output}")


if __name__ == "__main__":
    main()
