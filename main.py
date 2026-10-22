import numpy as np
import gymnasium as gym
import torch
import time
from pathlib import Path
from tqdm import tqdm
from model import TetrisAI, ReplayBuffer
import ale_py
from preprocessing import BOARD_COLUMNS, BOARD_ROWS, extract_board
import rewards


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

if not isinstance(env.action_space, gym.spaces.Discrete):
    raise TypeError("Tetris requires a discrete action space.")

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
print(
    "Rewards: shaped reward = ALE reward + survival bonus "
    "- hole/height/bumpiness penalties"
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

# Collect and save training results for later plotting and evaluation.
output_dir = Path("artifacts")
output_dir.mkdir(exist_ok=True)
episode_rewards = []
episode_environment_rewards = []
episode_lengths = []
episode_losses_history = []

# Main DQN training loop: collect transitions and update the network.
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
    cumulative_environment_reward = 0.0
    step_rewards = []
    reward_calculator = rewards.RewardCalculator(obs)

    while not done:
        step_count += 1
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        environment_reward = float(reward)
        new_reward = float(
            reward_calculator.calculate(
                environment_reward,
                obs,
                next_obs,
                terminated=terminated,
            )
        )
        cumulative_environment_reward += environment_reward
        step_rewards.append(new_reward)
        cumulative_episode_reward += new_reward

        replay_buffer.add(
            observation=obs,
            action=action,
            reward=new_reward,
            next_observation=next_obs,
            terminated=terminated,
        )

        if len(replay_buffer) >= model.batch_size:
            batch = replay_buffer.sample_uniform(model.batch_size)
            loss = agent.update(batch)
            episode_losses.append(loss)

        done = terminated or truncated
        obs = next_obs
    
    episode_rewards.append(cumulative_episode_reward)
    episode_environment_rewards.append(cumulative_environment_reward)
    episode_lengths.append(step_count)
    episode_losses_history.append(
        np.mean(episode_losses) if episode_losses else np.nan
    )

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
        f"loss={np.mean(episode_losses) if episode_losses else float('nan'):.7f} "
        f"epsilon={agent.epsilon:.3f} "
        f"shaped_reward={cumulative_episode_reward:.2f} "
        f"ale_reward={cumulative_environment_reward:.2f} "
        f"step_reward_range=({min(step_rewards, default=float('nan')):.2f},"
        f"{max(step_rewards, default=float('nan')):.2f})"
    )

# After training: save the model, persist episode results, and print a summary.
run_number = 1
while True:
    checkpoint_path = output_dir / f"tetris_dqn_{run_number}.pt"
    results_path = output_dir / f"training_results_{run_number}.npz"
    if not checkpoint_path.exists() and not results_path.exists():
        break
    run_number += 1

torch.save(
    {
        "model_state_dict": model.model.state_dict(),
        "target_model_state_dict": model.target_model.state_dict(),
        "optimizer_state_dict": model.optimizer.state_dict(),
        "steps": model.steps,
        "epsilon": agent.epsilon,
        "episode": n_episodes,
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
    episode_rewards=np.asarray(episode_rewards, dtype=np.float32),
    ale_episode_rewards=np.asarray(episode_environment_rewards, dtype=np.float32),
    episode_lengths=np.asarray(episode_lengths, dtype=np.int32),
    episode_losses=np.asarray(episode_losses_history, dtype=np.float32),
)

summary_window = min(100, len(episode_rewards))
recent_rewards = np.asarray(episode_rewards[-summary_window:])
recent_environment_rewards = np.asarray(
    episode_environment_rewards[-summary_window:]
)
print(
    f"\nTraining complete: episodes={n_episodes} updates={model.steps} "
    f"mean_shaped_reward={np.mean(episode_rewards):.2f} "
    f"mean_ale_reward={np.mean(episode_environment_rewards):.2f} "
    f"mean_shaped_reward_last_{summary_window}={np.mean(recent_rewards):.2f} "
    f"mean_ale_reward_last_{summary_window}="
    f"{np.mean(recent_environment_rewards):.2f} "
    f"best_shaped_reward={np.max(episode_rewards):.2f}"
)
print(f"Saved model checkpoint to {checkpoint_path}")
print(f"Saved episode results to {results_path}")

env.close()
