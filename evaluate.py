r"""Evaluate a saved DQN, PPO-clip, or PPO-penalty Tetris checkpoint.

Examples:
    .\.venv\Scripts\python.exe evaluate.py --algorithm ppo --render
    .\.venv\Scripts\python.exe evaluate.py --model 1 --render

Useful options:
    --algorithm dqn|clip|penalty   Select the checkpoint type (default: dqn).
    --model N             Evaluate the numbered checkpoint for the selected algorithm.
    --checkpoint PATH     Evaluate an explicit .pt or .zip checkpoint.
    --episodes N          Number of evaluation episodes (default: 100).
    --render              Show the game while evaluating.
    --render-scale N      Scale the rendered game window (default: 3).

If neither --model nor --checkpoint is supplied, the newest checkpoint for
the selected algorithm is evaluated automatically.
"""

import argparse
import re
from collections import deque
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import pygame
import torch
from stable_baselines3 import PPO

from DQN import TetrisAI
from environment import artifact_directory, make_environment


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
        return np.repeat(np.repeat(frame, self.scale, axis=0), self.scale, axis=1)


class EvaluationWindowClosed(Exception):
    """Signal that the evaluation window was closed by the user."""


class CloseOnQuit(gym.Wrapper):
    def _check_window_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise EvaluationWindowClosed

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._check_window_events()
        return result

    def step(self, action):
        result = self.env.step(action)
        self._check_window_events()
        return result


def find_latest_checkpoint(checkpoint_dir: Path, algorithm: str) -> Path:
    checkpoints = []
    stems = (
        ("dqn",)
        if algorithm == "dqn"
        else (("ppo_clip", "ppo") if algorithm == "clip" else ("ppo_penalty",))
    )
    suffix = "pt" if algorithm == "dqn" else "zip"
    for stem in stems:
        for path in checkpoint_dir.glob(f"tetris_{stem}_*.{suffix}"):
            match = re.fullmatch(rf"tetris_{stem}_(\d+)\.{suffix}", path.name)
            if match:
                checkpoints.append((int(match.group(1)), path))
    if not checkpoints:
        raise FileNotFoundError(
            f"No numbered {algorithm.upper()} checkpoints found in "
            f"{checkpoint_dir}."
        )
    return max(checkpoints, key=lambda checkpoint: checkpoint[0])[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved Tetris model.")
    parser.add_argument(
        "--algorithm",
        choices=("dqn", "clip", "penalty", "ppo"),
        default="dqn",
        help="Algorithm used by the checkpoint (default: dqn).",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", type=int)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-scale", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/evaluation_results.npz"),
    )
    args = parser.parse_args()
    if args.algorithm == "ppo":
        args.algorithm = "clip"
    if args.episodes < 1 or args.render_scale < 1:
        parser.error("episodes and render-scale must be at least 1.")
    if args.model is not None and args.model < 0:
        parser.error("model must be at least 0.")
    if args.checkpoint is not None and args.model is not None:
        parser.error("--checkpoint and --model cannot be used together.")
    return args


def load_dqn(checkpoint_path: Path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint.get("algorithm", "dqn") != "dqn":
        raise ValueError(f"{checkpoint_path} is not a DQN checkpoint.")
    config = checkpoint["config"]
    model = TetrisAI(
        batch_size=config["batch_size"],
        target_update_frequency=config["target_update_frequency"],
        learning_rate=config["learning_rate"],
        n_actions=config["n_actions"],
    )
    model.model.load_state_dict(checkpoint["model_state_dict"])
    model.model.eval()
    return model


def dqn_action(model: TetrisAI, observation: np.ndarray) -> int:
    return model.predict(observation).argmax(dim=1).item()


def ppo_action(model: PPO, observation: np.ndarray) -> int:
    action, _ = model.predict(observation, deterministic=True)
    return int(np.asarray(action).item())


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    elif args.model is not None:
        suffix = "pt" if args.algorithm == "dqn" else "zip"
        if args.algorithm == "dqn":
            stems = ("dqn",)
        elif args.algorithm == "clip":
            stems = ("ppo_clip", "ppo")
        else:
            stems = ("ppo_penalty",)
        checkpoint_dir = artifact_directory(Path("artifacts"), args.algorithm)
        candidates = [
            checkpoint_dir / f"tetris_{stem}_{args.model}.{suffix}"
            for stem in stems
        ]
        checkpoint_path = next(
            (candidate for candidate in candidates if candidate.exists()),
            candidates[0],
        )
    else:
        checkpoint_path = find_latest_checkpoint(
            artifact_directory(Path("artifacts"), args.algorithm),
            args.algorithm,
        )

    render_mode = "rgb_array" if args.render else None
    env = make_environment(render_mode=render_mode)
    if args.render:
        env = gym.wrappers.HumanRendering(RenderScale(env, args.render_scale))
        env = CloseOnQuit(env)

    if args.algorithm == "dqn":
        model = load_dqn(checkpoint_path)
        get_action: Callable[[np.ndarray], int] = lambda observation: dqn_action(
            model, observation
        )
    else:
        if args.algorithm == "penalty":
            from PPOPenalty import PPOPenalty
            model = PPOPenalty.load(checkpoint_path, env=env, device="cpu")
        else:
            model = PPO.load(checkpoint_path, env=env, device="cpu")
        get_action = lambda observation: ppo_action(model, observation)

    shaped_rewards = []
    lengths = []
    try:
        for episode in range(args.episodes):
            observation, _ = env.reset()
            shaped_total = 0.0
            steps = 0
            terminated = truncated = False
            recent_rewards = deque(maxlen=15)
            while not (terminated or truncated):
                action = get_action(observation)
                next_observation, shaped_step_reward, terminated, truncated, _ = (
                    env.step(action)
                )
                shaped_step_reward = float(shaped_step_reward)
                shaped_total += shaped_step_reward
                if args.render:
                    recent_rewards.append(float(shaped_step_reward))
                    print(
                        f"Latest rewards: {list(recent_rewards)} | "
                        f"Episode total: {shaped_total}",
                        flush=True,
                    )
                observation = next_observation
                steps += 1
            shaped_rewards.append(shaped_total)
            lengths.append(steps)
            print(
                f"episode={episode + 1}/{args.episodes} "
                f"reward={shaped_total:.2f} steps={steps}"
            )
    except EvaluationWindowClosed:
        print("Evaluation stopped because the window was closed.")
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        algorithm=np.asarray(args.algorithm),
        episode_rewards=np.asarray(shaped_rewards, dtype=np.float32),
        episode_lengths=np.asarray(lengths, dtype=np.int32),
    )
    print(f"Evaluated {args.algorithm.upper()} checkpoint {checkpoint_path}")
    print(f"Saved evaluation results to {args.output}")


if __name__ == "__main__":
    main()
