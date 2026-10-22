from pathlib import Path
import time
from collections.abc import Callable

import numpy as np
from stable_baselines3 import PPO as StablePPO
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm


class EpisodeMetricsCallback(BaseCallback):
    """Collect the same episode-level values used by the DQN run."""

    def __init__(
        self,
        total_timesteps: int,
        algorithm: str,
        progress_formatter: Callable[..., str],
    ):
        super().__init__()
        self.total_timesteps = total_timesteps
        self.algorithm = algorithm
        self.progress_formatter = progress_formatter
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.episode_losses: list[float] = []
        self.approx_kls: list[float] = []
        self.penalty_betas: list[float] = []
        self.episode_start = 0.0
        self.current_step_rewards: list[float] = []
        self.progress_bar = None
        self.last_progress_timestep = 0

    def _on_training_start(self) -> None:
        self.episode_start = time.perf_counter()
        self.last_progress_timestep = self.num_timesteps
        self.progress_bar = tqdm(
            total=self.total_timesteps,
            desc=f"{self.algorithm.upper()} training",
            unit="step",
        )

    def _on_step(self) -> bool:
        if self.progress_bar is not None:
            progress_delta = self.num_timesteps - self.last_progress_timestep
            self.progress_bar.update(progress_delta)
            self.last_progress_timestep = self.num_timesteps
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        for info, reward in zip(infos, rewards):
            shaped_reward = float(reward)
            self.current_step_rewards.append(shaped_reward)
            episode = info.get("episode")
            if episode is not None:
                elapsed = time.perf_counter() - self.episode_start
                episode_number = len(self.episode_rewards) + 1
                loss = self.episode_losses[-1] if self.episode_losses else np.nan
                if self.progress_bar is not None:
                    self.progress_bar.set_postfix_str(
                        self.progress_formatter(
                        episode=episode_number,
                        steps=int(episode["l"]),
                        updates=self.num_timesteps // 1024,
                        elapsed=elapsed,
                        loss=loss,
                        epsilon=None,
                        clip_range=(
                            0.2 if self.algorithm == "clip" else None
                        ),
                        shaped_reward=float(episode["r"]),
                        step_rewards=self.current_step_rewards,
                        ),
                        refresh=False,
                    )
                self.episode_rewards.append(float(episode["r"]))
                self.episode_lengths.append(int(episode["l"]))
                self.current_step_rewards.clear()
                self.episode_start = time.perf_counter()
        return True

    def _on_training_end(self) -> None:
        approx_kl = self.model.logger.name_to_value.get("train/approx_kl")
        if approx_kl is not None and not self.approx_kls:
            self.approx_kls.append(float(approx_kl))
        penalty_beta = self.model.logger.name_to_value.get("train/penalty_beta")
        if penalty_beta is not None and not self.penalty_betas:
            self.penalty_betas.append(float(penalty_beta))
        if self.progress_bar is not None:
            self.progress_bar.close()

    def _on_rollout_end(self) -> None:
        policy_loss = self.model.logger.name_to_value.get(
            "train/policy_gradient_loss"
        )
        if policy_loss is not None:
            self.episode_losses.append(
                float(policy_loss)
            )
        approx_kl = self.model.logger.name_to_value.get("train/approx_kl")
        if approx_kl is not None:
            self.approx_kls.append(float(approx_kl))
        penalty_beta = self.model.logger.name_to_value.get("train/penalty_beta")
        if penalty_beta is not None:
            self.penalty_betas.append(float(penalty_beta))


def create_model(env, *, learning_rate: float, seed: int | None = None):
    return StablePPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=0,
        seed=seed,
        device="cpu",
    )


def save_results(
    output_path: Path,
    callback: EpisodeMetricsCallback,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        algorithm=np.asarray(callback.algorithm),
        episode_rewards=np.asarray(callback.episode_rewards, dtype=np.float32),
        episode_lengths=np.asarray(callback.episode_lengths, dtype=np.int32),
        episode_losses=np.asarray(callback.episode_losses, dtype=np.float32),
        approx_kls=np.asarray(callback.approx_kls, dtype=np.float32),
        penalty_betas=np.asarray(callback.penalty_betas, dtype=np.float32),
    )
