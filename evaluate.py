import argparse
import re
import time
from collections import deque
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch

import rewards
from model import TetrisAI
from preprocessing import BOARD_COLUMNS, BOARD_ROWS, extract_board


# Run with --render to visualize evaluation:
# .\.venv\Scripts\python.exe evaluate.py --episodes 1 --render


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


class RenderScale(gym.Wrapper):
    def __init__(self, env: gym.Env, scale: int):
        super().__init__(env)
        if scale < 1:
            raise ValueError("The render scale must be at least 1.")
        self.scale = scale

    def render(self) -> np.ndarray:
        frame = self.env.render()
        if not isinstance(frame, np.ndarray):
            raise RuntimeError("The environment did not return an RGB frame.")
        return np.repeat(
            np.repeat(frame, self.scale, axis=0),
            self.scale,
            axis=1,
        )


def find_latest_checkpoint(checkpoint_dir: Path) -> Path:
    checkpoints = []
    for path in checkpoint_dir.glob("tetris_dqn_*.pt"):
        match = re.fullmatch(r"tetris_dqn_(\d+)", path.stem)
        if match:
            checkpoints.append((int(match.group(1)), path))
    if not checkpoints:
        raise FileNotFoundError(
            f"No numbered model checkpoints found in {checkpoint_dir}."
        )
    return max(checkpoints, key=lambda checkpoint: checkpoint[0])[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved Tetris DQN checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to a checkpoint file; overrides automatic model selection.",
    )
    parser.add_argument(
        "--model",
        type=int,
        help=(
            "Training run number to evaluate, for example --model 2. "
            "Defaults to the checkpoint with the largest run number."
        ),
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Open a game window while evaluating.",
    )
    parser.add_argument(
        "--render-scale",
        type=int,
        default=3,
        help="Integer scale factor for the rendered game window (default: 3).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/evaluation_results.npz"),
    )
    args = parser.parse_args()

    if args.episodes < 1:
        raise ValueError("The number of evaluation episodes must be at least 1.")
    if args.render_scale < 1:
        raise ValueError("The render scale must be at least 1.")
    if args.model is not None and args.model < 0:
        raise ValueError("The model run number must be at least 0.")
    if args.checkpoint is not None and args.model is not None:
        parser.error("--checkpoint and --model cannot be used together.")

    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    elif args.model is not None:
        checkpoint_path = Path("artifacts") / f"tetris_dqn_{args.model}.pt"
    else:
        checkpoint_path = find_latest_checkpoint(Path("artifacts"))

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        # The checkpoint is produced by this project and contains NumPy
        # scalar metadata that is not accepted by PyTorch's restricted loader.
        weights_only=False,
    )
    config = checkpoint["config"]

    gym.register_envs(ale_py)
    base_env = gym.make(
        "ALE/Tetris-v5",
        render_mode="rgb_array" if args.render else None,
    )
    if args.render:
        # Display only the completed frame for each action. Native ALE human
        # rendering can expose the intermediate frames used by frame skipping.
        base_env = RenderScale(base_env, args.render_scale)
        base_env = gym.wrappers.HumanRendering(base_env)
    env = gym.wrappers.RecordEpisodeStatistics(BoardObservation(base_env))
    model = TetrisAI(
        batch_size=config["batch_size"],
        target_update_frequency=config["target_update_frequency"],
        learning_rate=config["learning_rate"],
        n_actions=config["n_actions"],
    )
    model.model.load_state_dict(checkpoint["model_state_dict"])
    model.model.eval()

    shaped_rewards = []
    ale_rewards = []
    lengths = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset()
            reward_calculator = rewards.RewardCalculator(obs)
            terminated = truncated = False
            shaped_reward_total = 0.0
            ale_reward_total = 0.0
            steps = 0
            recent_rewards = deque(maxlen=15)
            while not (terminated or truncated):
                action = model.predict(obs).argmax(dim=1).item()
                next_obs, reward, terminated, truncated, _ = env.step(action)
                shaped_step_reward = reward_calculator.calculate(
                    reward,
                    obs,
                    next_obs,
                    terminated=terminated,
                )
                shaped_reward_total += shaped_step_reward
                ale_reward_total += float(reward)
                if args.render:
                    recent_rewards.append(float(shaped_step_reward))
                    print(
                        f"Latest rewards: {list(recent_rewards)} | "
                        f"Episode total: {shaped_reward_total}",
                        flush=True,
                    )
                obs = next_obs
                steps += 1
            shaped_rewards.append(shaped_reward_total)
            ale_rewards.append(ale_reward_total)
            lengths.append(steps)
            print(
                f"episode={episode + 1}/{args.episodes} "
                f"shaped_reward={shaped_reward_total:.2f} "
                f"ale_reward={ale_reward_total:.2f} steps={steps}"
            )
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        episode_rewards=np.asarray(shaped_rewards, dtype=np.float32),
        ale_episode_rewards=np.asarray(ale_rewards, dtype=np.float32),
        episode_lengths=np.asarray(lengths, dtype=np.int32),
    )
    print(
        f"Evaluation complete: mean_shaped_reward={np.mean(shaped_rewards):.2f} "
        f"mean_ale_reward={np.mean(ale_rewards):.2f} "
        f"mean_length={np.mean(lengths):.2f}"
    )
    print(f"Evaluated model checkpoint {checkpoint_path}")
    print(f"Saved evaluation results to {args.output}")


if __name__ == "__main__":
    main()
