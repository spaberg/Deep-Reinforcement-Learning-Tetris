import ale_py
import rewards
import gymnasium as gym
import numpy as np
import pygame
from collections import deque
from pathlib import Path
from preprocessing import (
    BOARD_BOTTOM,
    BOARD_LEFT,
    BOARD_RIGHT,
    BOARD_TOP,
    extract_board,
)

RAW_DISPLAY_SIZE = (480, 630)
PLAYBACK_FPS = 20
DEBUG_DATA_DIR = Path("debug_data")
RAW_CAPTURE_PATH = DEBUG_DATA_DIR / "tetris_raw.png"
BOARD_CAPTURE_PATH = DEBUG_DATA_DIR / "tetris_board.png"


def require_frame(frame: object) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise RuntimeError("The environment did not return an RGB frame.")
    return frame


# Visual debugging only: display the unprocessed Atari frame in Pygame.
def make_surface(image: np.ndarray, size: tuple[int, int]) -> pygame.Surface:
    """Scale an RGB observation for visual comparison only."""
    surface = pygame.surfarray.make_surface(np.transpose(image, (1, 0, 2)))
    return pygame.transform.scale(surface, size)


# Visual debugging only: print the processed board in the terminal.
def print_board(board: np.ndarray) -> None:
    """Print the board directly from its one-value-per-cell representation."""
    rows = ["".join("#" if cell else "." for cell in row) for row in board]
    print("\033[2J\033[H" + "\n".join(rows), flush=True)


# Both: save the raw visual frame and the corresponding preprocessing crop.
def save_observation(raw_frame: np.ndarray, board: np.ndarray) -> None:
    """Save one raw frame and its board crop for offline validation."""
    raw_surface = pygame.surfarray.make_surface(np.transpose(raw_frame, (1, 0, 2)))
    board_frame = raw_frame[
        BOARD_TOP:BOARD_BOTTOM,
        BOARD_LEFT:BOARD_RIGHT,
    ]
    board_surface = pygame.surfarray.make_surface(
        np.transpose(board_frame, (1, 0, 2))
    )
    pygame.image.save(raw_surface, RAW_CAPTURE_PATH)
    pygame.image.save(board_surface, BOARD_CAPTURE_PATH)
    print(f"Saved {RAW_CAPTURE_PATH} and {BOARD_CAPTURE_PATH}", flush=True)
    print_board(board)


# Both: run the game, preprocessing, and all visual debugging outputs.
def main() -> None:
    gym.register_envs(ale_py)
    DEBUG_DATA_DIR.mkdir(exist_ok=True)
    env = gym.make("ALE/Tetris-v5", render_mode="rgb_array")

    pygame.init()
    window = pygame.display.set_mode((520, 700))
    pygame.display.set_caption("Tetris raw observation - board printed in terminal")
    font = pygame.font.Font(None, 20)
    clock = pygame.time.Clock()

    env.reset(seed=42)
    env.step(0)
    raw_frame = require_frame(env.render())
    previous_board = extract_board(raw_frame)
    reward_calculator = rewards.RewardCalculator(previous_board)
    running = True
    paused = False
    rotate_held = False
    recent_rewards = deque(maxlen=15)
    episode_reward = 0.0
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_p:
                        paused = not paused
                    elif paused and event.key == pygame.K_s:
                        save_observation(raw_frame, extract_board(raw_frame))

            keys = pygame.key.get_pressed()
            rotate_pressed = (
                keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]
            )
            if not paused:
                action = 0
                if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                    action = 3
                elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                    action = 2
                elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
                    action = 4
                elif rotate_pressed and not rotate_held:
                    action = 1

                _, reward, terminated, truncated, _ = env.step(action)
                raw_frame = require_frame(env.render())
                current_board = extract_board(raw_frame)
                reward_value = float(
                    reward_calculator.calculate(
                        reward,
                        previous_board,
                        current_board,
                        terminated=terminated,
                    )
                )
                recent_rewards.append(reward_value)
                episode_reward += reward_value

                print_board(current_board)
                print(
                    f"Latest rewards: {list(recent_rewards)} | "
                    f"Episode total: {episode_reward}",
                    flush=True,
                )

                if terminated or truncated:
                    env.reset()
                    env.step(0)
                    raw_frame = require_frame(env.render())
                    previous_board = extract_board(raw_frame)
                    reward_calculator = rewards.RewardCalculator(previous_board)
                    recent_rewards.clear()
                    episode_reward = 0.0
                else:
                    previous_board = current_board

            rotate_held = rotate_pressed
            window.fill((255, 255, 255))
            window.blit(
                font.render(
                    "Paused (P to resume)" if paused else "Playing (P to pause)",
                    True,
                    (0, 0, 0),
                ),
                (20, 15),
            )
            window.blit(make_surface(raw_frame, RAW_DISPLAY_SIZE), (20, 50))
            pygame.display.flip()
            clock.tick(PLAYBACK_FPS)
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
