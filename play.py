import ale_py
import gymnasium as gym
import pygame
from gymnasium.utils.play import play


def main() -> None:
    """Open an interactive game controlled by the keyboard."""
    gym.register_envs(ale_py)
    env = gym.make("ALE/Breakout-v5", render_mode="rgb_array")
    # env = gym.make("ALE/Tetris-v5", render_mode="rgb_array")

    # Breakout actions: 0 = NOOP, 1 = FIRE, 2 = RIGHT, 3 = LEFT.
    keys_to_action = {
        (pygame.K_SPACE,): 1,
        (pygame.K_RIGHT,): 2,
        (pygame.K_d,): 2,
        (pygame.K_LEFT,): 3,
        (pygame.K_a,): 3,
    }

    print("Controls: SPACE to serve, LEFT/A to move left, RIGHT/D to move right.")
    print("Close the game window to stop playing.")

    try:
        play(env, keys_to_action=keys_to_action, zoom=4, fps=30)
    finally:
        env.close()


if __name__ == "__main__":
    main()
