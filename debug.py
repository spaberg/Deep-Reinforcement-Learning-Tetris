import gymnasium as gym
import ale_py
import numpy as np
import matplotlib.pyplot as plt

gym.register_envs(ale_py)

env = gym.make("ALE/Tetris-v5", render_mode="human")
obs, info = env.reset(seed=42)

"""for step in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()"""

env.close()

""
def extract_occupancy(obs, x0, y0, cell_w, cell_h,
                      rows=20, cols=10, threshold=35):
    """
    x0, y0: top-left corner of the board in the ORIGINAL obs.
    cell_w, cell_h: cell dimensions in original pixels.

    Returns a (20, 10) binary occupancy grid.
    Calibrate the geometry for your actual observation.
    """
    board = np.zeros((rows, cols), dtype=np.uint8)

    for r in range(rows):
        for c in range(cols):
            x = int(x0 + (c + 0.5) * cell_w)
            y = int(y0 + (r + 0.5) * cell_h)

            pixel = obs[y, x, :3].astype(np.int16)

            # The empty board is approximately gray.
            # This is a baseline heuristic, not a universal detector.
            distance = np.linalg.norm(pixel - np.array([110, 110, 110]))
            board[r, c] = distance > threshold

    return board
"""""

board = extract_occupancy(obs, x0=20, y0=40, cell_w=40, cell_h=50)
plt.imshow(board, cmap="gray_r", vmin=0, vmax=1)
plt.xticks(range(10))
plt.yticks(range(20))
plt.grid()
plt.show()"""