import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing
import ale_py
import numpy as np
import matplotlib.pyplot as plt
from model import pre_process

gym.register_envs(ale_py)

env = gym.make("ALE/Tetris-v5", render_mode="human")
env = AtariPreprocessing(
    env,
    screen_size=84,
    grayscale_obs=True,
    grayscale_newaxis=False,
    frame_skip=1,
    scale_obs=False,
)
obs, info = env.reset(seed=42)
print(obs.shape)
"""
for step in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()
"""
env.close()

plt.figure(figsize=(5, 5))
plt.imshow(obs, cmap="gray", vmin=0, vmax=255)
plt.title(f"Grayscale observation: {obs.shape}")
plt.axis("off")
plt.show()
