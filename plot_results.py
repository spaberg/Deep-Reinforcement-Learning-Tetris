import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def default_results_path() -> Path:
    current = Path("artifacts/training_results_dqn_0.npz")
    if current.exists():
        return current
    return Path("artifacts/training_results_1.npz")


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window < 1:
        raise ValueError("The smoothing window must be at least 1.")
    if len(values) < window:
        return np.array([], dtype=np.float32)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RL training results.")
    parser.add_argument(
        "results",
        nargs="?",
        type=Path,
        default=default_results_path(),
        help="Path to the results .npz file.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=500,
        help="Moving-average window in episodes (default: 500).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for saving the plot instead of only showing it.",
    )
    args = parser.parse_args()

    with np.load(args.results) as results:
        rewards = results["episode_rewards"]
        lengths = results["episode_lengths"]
        losses = results["episode_losses"]
        algorithm = str(results["algorithm"]) if "algorithm" in results else "dqn"

    reward_average = moving_average(rewards, args.window)
    length_average = moving_average(lengths, args.window)

    fig, axes = plt.subplots(ncols=3, figsize=(15, 5))
    axes[0].set_title(f"{algorithm.upper()} episode rewards")
    axes[0].plot(
        np.arange(len(reward_average)) + args.window - 1,
        reward_average,
    )
    axes[0].set_ylabel("Average reward")
    axes[0].set_xlabel("Episode")

    axes[1].set_title("Episode lengths")
    axes[1].plot(
        np.arange(len(length_average)) + args.window - 1,
        length_average,
    )
    axes[1].set_ylabel("Average episode length")
    axes[1].set_xlabel("Episode")

    axes[2].set_title("Training loss")
    axes[2].plot(np.arange(len(losses)), losses)
    axes[2].set_ylabel("Mean Smooth L1 loss")
    axes[2].set_xlabel("Episode")

    fig.tight_layout()
    if args.output is not None:
        fig.savefig(args.output, dpi=150)
        print(f"Saved plot to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
