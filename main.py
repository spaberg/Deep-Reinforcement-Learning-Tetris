import numpy as np
import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing
import torch
from tqdm import tqdm
from model import TetrisAI, ReplayBuffer
import ale_py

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

    def get_action(self, obs: np.ndarray) -> int:  # epsilon greedy policy
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        q_values = self.model.predict(obs)
        action = q_values.argmax(dim=1).item()
        return action
    
    def update(self, batch):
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
env = AtariPreprocessing(
    env,
    screen_size=84,
    grayscale_obs=True,
    grayscale_newaxis=False,
    frame_skip=1,
    scale_obs=True, # normalizes pixel values to [0,1] (divide by 255)
)

n_episodes = 1000
env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)

model = TetrisAI(
    batch_size=32,
    target_update_frequency=1000,
    learning_rate=1e-4,
    n_actions=env.action_space.n,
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
    obs_shape=(84, 84),
)

for episode in tqdm(range(n_episodes)):
    obs, info = env.reset()
    done = False
    episode_losses = []
    cumulative_episode_reward = 0.0

    while not done:
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        cumulative_episode_reward += reward

        replay_buffer.add(
            observation=obs,
            action=action,
            reward=reward,
            next_observation=next_obs,
            terminated=terminated,
        )

        if len(replay_buffer) >= model.batch_size:
            batch = replay_buffer.sample_uniform(model.batch_size)
            loss = agent.update(batch)
            episode_losses.append(loss)
            """if model.steps % 1000 == 0:
                print(
                    f"Reward min/max: "
                    f"{batch[2].min():.4f} / {batch[2].max():.4f}"
                )
                print(
                    f"Nonzero rewards: "
                    f"{np.count_nonzero(batch[2])}/{len(batch[2])}"
                )"""

        done = terminated or truncated
        obs = next_obs
    
    episode_return = info.get("episode", {}).get("r")
    episode_length = info.get("episode", {}).get("l")

    #print(f"episode reward={cumulative_episode_reward}")

    agent.decay_epsilon()
