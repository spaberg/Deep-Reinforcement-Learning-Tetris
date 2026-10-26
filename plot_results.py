import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from environment import artifact_directory

"""
python plot_results.py --algorithm dqn
python plot_results.py --algorithm clip
python plot_results.py --algorithm penalty
"""

def default_results_path(algorithm: str) -> Path:
    output_dir = artifact_directory(Path("artifacts"), algorithm)
    stems = (
        ("dqn",)
        if algorithm == "dqn"
        else (("ppo_clip", "ppo") if algorithm == "clip" else ("ppo_penalty",))
    )
    result_paths = []
    for stem in stems:
        result_paths.extend(output_dir.glob(f"training_results_{stem}_*.npz"))
    result_paths.sort(key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    if result_paths:
        return result_paths[-1]
    if algorithm == "dqn":
        legacy_path = output_dir / "training_results_1.npz"
        if legacy_path.exists():
            return legacy_path
    return output_dir / f"training_results_ppo_{algorithm}_0.npz"


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window < 1:
        raise ValueError("The smoothing window must be at least 1.")
    if len(values) < window:
        return np.array([], dtype=np.float32)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RL training results.")
    parser.add_argument(
        "--algorithm",
        choices=("dqn", "clip", "penalty", "ppo"),
        default="dqn",
        help="Algorithm whose results should be plotted (default: dqn).",
    )
    parser.add_argument(
        "results",
        nargs="?",
        type=Path,
        default=None,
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
    if args.algorithm == "ppo":
        args.algorithm = "clip"
    results_path = (
        args.results
        if args.results is not None
        else default_results_path(args.algorithm)
    )

    with np.load(results_path) as results:
        rewards = results["episode_rewards"]
        lengths = results["episode_lengths"]
        losses = results["episode_losses"]
        algorithm = (
            str(results["algorithm"])
            if "algorithm" in results
            else args.algorithm
        )

    reward_average = moving_average(rewards, args.window)
    length_average = moving_average(lengths, args.window)

    fig, axes = plt.subplots(ncols=3, figsize=(15, 5))
    display_name = {
        "dqn": "DQN",
        "clip": "PPO-clip",
        "penalty": "PPO-penalty",
        "ppo": "PPO-clip",
    }.get(algorithm, algorithm.upper())
    axes[0].set_title(f"{display_name} episode rewards")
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
