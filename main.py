r"""Train a Tetris agent with DQN, PPO-clip, or PPO-penalty.

Examples:
    .\.venv\Scripts\python.exe main.py
    .\.venv\Scripts\python.exe main.py --algorithm dqn --timesteps 1000000
    .\.venv\Scripts\python.exe main.py --algorithm clip --timesteps 1000000
    .\.venv\Scripts\python.exe main.py --algorithm penalty --timesteps 1000000
    .\.venv\Scripts\python.exe main.py --algorithm penalty --continue tetris_ppo_penalty_0.zip --timesteps 1000000

Useful options:
    --algorithm dqn|clip|penalty   Select the training algorithm (default: dqn).
    --timesteps N         Set the environment-step budget (default: 1000000).
    --output-dir PATH     Save checkpoints and results under PATH.
    --continue NAME       Resume a training from a checkpoint.
    --seed N              Use a reproducible random seed.

DQN checkpoints are saved under checkpoints/DQN, while PPO checkpoints are
saved under checkpoints/clip or checkpoints/penalty. Training results are
saved alongside their matching checkpoint.
"""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

from DQN import ReplayBuffer, TetrisAI
from environment import artifact_directory, make_environment, next_run_number


def format_episode_progress(
    *,
    episode: int,
    steps: int,
    updates: int,
    elapsed: float,
    loss: float,
    epsilon: float | None,
    clip_range: float | None,
    shaped_reward: float,
    step_rewards: Sequence[float],
) -> str:
    epsilon_text = f"{epsilon:.3f}" if epsilon is not None else "n/a"
    clip_text = f"{clip_range:.3f}" if clip_range is not None else "n/a"
    return (
        f"episode={episode} steps={steps} updates={updates} "
        f"time={elapsed:.2f}s loss={loss:.7f} "
        f"epsilon={epsilon_text} clip_range={clip_text} "
        f"reward={shaped_reward:.2f} "
        f"step_reward_range=("
        f"{min(step_rewards, default=float('nan')):.2f},"
        f"{max(step_rewards, default=float('nan')):.2f})"
    )


class DQNAgent:
    def __init__(self, env, model: TetrisAI):
        self.env = env
        self.model = model
        self.discount_factor = 0.99
        self.epsilon = 1.0
        self.epsilon_decay = 0.001
        self.final_epsilon = 0.05

    def get_action(self, observation: np.ndarray) -> int:
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        return self.model.predict(observation).argmax(dim=1).item()

    def update(self, batch) -> float:
        observations, actions, batch_rewards, next_observations, terminated = batch
        device = self.model.device
        observations_tensor = torch.as_tensor(
            observations, dtype=torch.float32, device=device
        ).unsqueeze(1)
        actions_tensor = torch.as_tensor(
            actions, dtype=torch.long, device=device
        )
        rewards_tensor = torch.as_tensor(
            batch_rewards, dtype=torch.float32, device=device
        )
        next_observations_tensor = torch.as_tensor(
            next_observations, dtype=torch.float32, device=device
        ).unsqueeze(1)
        terminated_tensor = torch.as_tensor(
            terminated, dtype=torch.float32, device=device
        )
        q_values = self.model.model(observations_tensor).gather(
            1, actions_tensor.unsqueeze(1)
        ).squeeze(1)
        with torch.no_grad():
            next_q_values = self.model.target_model(
                next_observations_tensor
            ).max(dim=1).values
            targets = (
                rewards_tensor
                + self.discount_factor
                * (1.0 - terminated_tensor)
                * next_q_values
            )
        return self.model.train(q_values, targets)

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.final_epsilon,
            self.epsilon - self.epsilon_decay,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Tetris agent.")
    parser.add_argument(
        "--algorithm",
        choices=("dqn", "clip", "penalty", "ppo"),
        default="dqn",
        help="Learning algorithm to train (default: dqn).",
    )
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument(
        "--continue",
        dest="continue_from",
        metavar="NAME",
        help="Checkpoint filename in the selected algorithm's checkpoint directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.algorithm == "ppo":
        args.algorithm = "clip"
    if args.timesteps < 1:
        parser.error("--timesteps must be at least 1.")
    if args.continue_from is not None:
        checkpoint_name = Path(args.continue_from)
        if checkpoint_name.name != args.continue_from:
            parser.error(
                "--continue must be a checkpoint filename, not a path."
            )
        args.continue_from = (
            artifact_directory(args.output_dir, args.algorithm)
            / checkpoint_name
        )
    return args


def train_dqn(args: argparse.Namespace) -> None:
    output_dir = artifact_directory(args.output_dir, "dqn")
    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_environment()
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise TypeError("Tetris requires a discrete action space.")
    if args.continue_from is None:
        model = TetrisAI(
            batch_size=32,
            target_update_frequency=1000,
            learning_rate=1e-4,
            n_actions=env.action_space.n,
        )
    else:
        checkpoint = torch.load(
            args.continue_from,
            map_location="cpu",
            weights_only=False,
        )
        if checkpoint.get("algorithm", "dqn") != "dqn":
            raise ValueError(
                f"{args.continue_from} is not a DQN checkpoint."
            )
        config = checkpoint["config"]
        if config["n_actions"] != env.action_space.n:
            raise ValueError(
                "The checkpoint action space does not match the environment."
            )
        model = TetrisAI(
            batch_size=config["batch_size"],
            target_update_frequency=config["target_update_frequency"],
            learning_rate=config["learning_rate"],
            n_actions=config["n_actions"],
        )
        model.model.load_state_dict(checkpoint["model_state_dict"])
        model.target_model.load_state_dict(
            checkpoint["target_model_state_dict"]
        )
        model.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        model.steps = checkpoint["steps"]
    agent = DQNAgent(env, model)
    if args.continue_from is not None:
        agent.epsilon = checkpoint["epsilon"]
    replay_buffer = ReplayBuffer(capacity=10000)
    episode_rewards = []
    episode_lengths = []
    episode_losses = []

    total_steps = 0
    progress_bar = tqdm(
        total=args.timesteps,
        desc="DQN training",
        unit="step",
    )
    try:
        while total_steps < args.timesteps:
            episode_start = time.perf_counter()
            observation, _ = env.reset(
                seed=args.seed if total_steps == 0 else None
            )
            shaped_total = 0.0
            losses = []
            step_rewards = []
            steps = 0
            terminated = truncated = False
            while (
                not (terminated or truncated)
                and total_steps < args.timesteps
            ):
                action = agent.get_action(observation)
                next_observation, shaped_reward, terminated, truncated, _ = (
                    env.step(action)
                )
                shaped_reward = float(shaped_reward)
                step_rewards.append(shaped_reward)
                replay_buffer.add(
                    observation,
                    action,
                    shaped_reward,
                    next_observation,
                    terminated,
                )
                if len(replay_buffer) >= model.batch_size:
                    losses.append(
                        agent.update(
                            replay_buffer.sample_uniform(model.batch_size)
                        )
                    )
                shaped_total += shaped_reward
                steps += 1
                total_steps += 1
                progress_bar.update(1)
                observation = next_observation
            if terminated or truncated:
                episode_rewards.append(shaped_total)
                episode_lengths.append(steps)
                episode_losses.append(np.mean(losses) if losses else np.nan)
                agent.decay_epsilon()
                tqdm.write(format_episode_progress(
                    episode=len(episode_rewards),
                    steps=steps,
                    updates=model.steps,
                    elapsed=time.perf_counter() - episode_start,
                    loss=episode_losses[-1],
                    epsilon=agent.epsilon,
                    clip_range=None,
                    shaped_reward=shaped_total,
                    step_rewards=step_rewards,
                ))
    finally:
        progress_bar.close()

    run_number = next_run_number(output_dir, "dqn")
    checkpoint_path = output_dir / f"tetris_dqn_{run_number}.pt"
    results_path = output_dir / f"training_results_dqn_{run_number}.npz"
    torch.save(
        {
            "algorithm": "dqn",
            "model_state_dict": model.model.state_dict(),
            "target_model_state_dict": model.target_model.state_dict(),
            "optimizer_state_dict": model.optimizer.state_dict(),
            "steps": model.steps,
            "epsilon": agent.epsilon,
            "episode": len(episode_rewards),
            "config": {
                "batch_size": model.batch_size,
                "target_update_frequency": model.target_update_frequency,
                "learning_rate": model.optimizer.param_groups[0]["lr"],
                "discount_factor": agent.discount_factor,
                "n_actions": env.action_space.n,
            },
        },
        checkpoint_path,
    )
    np.savez(
        results_path,
        algorithm=np.asarray("dqn"),
        episode_rewards=np.asarray(episode_rewards, dtype=np.float32),
        episode_lengths=np.asarray(episode_lengths, dtype=np.int32),
        episode_losses=np.asarray(episode_losses, dtype=np.float32),
    )
    env.close()
    print(f"Saved model checkpoint to {checkpoint_path}")
    print(f"Saved episode results to {results_path}")


def train_ppo(args: argparse.Namespace) -> None:
    from PPO import EpisodeMetricsCallback, create_model, save_results
    from PPOPenalty import PPOPenalty
    from stable_baselines3 import PPO as StablePPO

    output_dir = artifact_directory(args.output_dir, args.algorithm)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_environment()
    resumed = args.continue_from is not None
    if args.continue_from is not None:
        if args.algorithm == "clip":
            model = StablePPO.load(
                args.continue_from,
                env=env,
                device="cpu",
            )
        else:
            model = PPOPenalty.load(
                args.continue_from,
                env=env,
                device="cpu",
            )
    elif args.algorithm == "clip":
        model = create_model(env, learning_rate=3e-4, seed=args.seed)
    else:
        model = PPOPenalty(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            initial_penalty_beta=1.0,
            target_kl=0.01,
            verbose=0,
            seed=args.seed,
            device="cpu",
        )
    requested_timesteps = args.timesteps
    rollout_size = 1024
    total_timesteps = (
        max(requested_timesteps, rollout_size) + rollout_size - 1
    ) // rollout_size * rollout_size
    callback = EpisodeMetricsCallback(
        total_timesteps,
        algorithm=args.algorithm,
        progress_formatter=format_episode_progress,
    )
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        reset_num_timesteps=not resumed,
    )
    run_number = next_run_number(output_dir, f"ppo_{args.algorithm}")
    checkpoint_path = output_dir / f"tetris_ppo_{args.algorithm}_{run_number}"
    results_path = output_dir / f"training_results_ppo_{args.algorithm}_{run_number}.npz"
    model.save(checkpoint_path)
    save_results(results_path, callback)
    env.close()
    print(f"Saved model checkpoint to {checkpoint_path}.zip")
    print(f"Saved episode results to {results_path}")


def main() -> None:
    args = parse_args()
    if args.algorithm == "dqn":
        train_dqn(args)
    else:
        train_ppo(args)


if __name__ == "__main__":
    main()
