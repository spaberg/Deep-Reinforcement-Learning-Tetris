from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F
from stable_baselines3.common.utils import explained_variance
from stable_baselines3.ppo import PPO


class PPOPenalty(PPO):
    """PPO with an adaptive KL-divergence penalty instead of clipping."""

    def __init__(
        self,
        *args: Any,
        initial_penalty_beta: float = 1.0,
        target_kl: float = 0.01,
        **kwargs: Any,
    ):
        if initial_penalty_beta <= 0:
            raise ValueError("initial_penalty_beta must be positive.")
        if target_kl <= 0:
            raise ValueError("target_kl must be positive.")
        kwargs["clip_range"] = 0.0
        super().__init__(*args, **kwargs)
        self.penalty_beta = initial_penalty_beta
        self.target_kl = target_kl

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        entropy_losses = []
        pg_losses = []
        value_losses = []
        approx_kl_divs = []

        for _ in range(self.n_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions
                )
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (
                        advantages.std() + 1e-8
                    )

                log_ratio = log_prob - rollout_data.old_log_prob
                ratio = th.exp(log_ratio)
                approx_kl = th.mean((ratio - 1) - log_ratio)
                policy_loss = -(
                    advantages * ratio
                ).mean() + self.penalty_beta * approx_kl
                pg_losses.append(float(policy_loss.item()))
                approx_kl_divs.append(float(approx_kl.detach().cpu().item()))

                values_pred = values
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(float(value_loss.item()))

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(float(entropy_loss.item()))

                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                )
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.policy.optimizer.step()

        mean_kl = float(np.mean(approx_kl_divs))
        if mean_kl > self.target_kl * 1.5:
            self.penalty_beta *= 2.0
        elif mean_kl < self.target_kl / 1.5:
            self.penalty_beta *= 0.5
        self.penalty_beta = float(np.clip(self.penalty_beta, 1e-4, 1e4))

        self._n_updates += 1
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", mean_kl)
        self.logger.record("train/penalty_beta", self.penalty_beta)
        self.logger.record(
            "train/loss",
            pg_losses[-1] + self.ent_coef * entropy_losses[-1]
            + self.vf_coef * value_losses[-1],
        )
        self.logger.record(
            "train/explained_variance",
            explained_variance(
                self.rollout_buffer.values.flatten(),
                self.rollout_buffer.returns.flatten(),
            ),
        )
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
