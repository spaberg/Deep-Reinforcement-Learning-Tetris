import ale_py
import gymnasium as gym
import numpy as np
import pygame
from pathlib import Path


BOARD_TOP = 43
BOARD_BOTTOM = 203
BOARD_LEFT = 24
BOARD_RIGHT = 64
BOARD_ROWS = 20
BOARD_COLUMNS = 10
CELL_HEIGHT = 8
CELL_WIDTH = 4
RAW_DISPLAY_SIZE = (480, 630)
DEBUG_DATA_DIR = Path("debug_data")
RAW_CAPTURE_PATH = DEBUG_DATA_DIR / "tetris_raw.png"
BOARD_CAPTURE_PATH = DEBUG_DATA_DIR / "tetris_board.png"


# Preprocessing only: convert the raw frame into the 20x10 board observation.
def extract_board(raw_frame: np.ndarray) -> np.ndarray:
    """Classify each Atari playfield cell as empty or occupied."""
    board = np.zeros((BOARD_ROWS, BOARD_COLUMNS), dtype=np.uint8)

    for row in range(BOARD_ROWS):
        for column in range(BOARD_COLUMNS):
            cell = raw_frame[
                BOARD_TOP + row * CELL_HEIGHT : BOARD_TOP + (row + 1) * CELL_HEIGHT,
                BOARD_LEFT + column * CELL_WIDTH : BOARD_LEFT + (column + 1) * CELL_WIDTH,
            ]
            center = cell[2:-2, 1:-1]
            board[row, column] = np.any(np.max(center, axis=2) > 140)
    return board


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
    raw_frame = env.render()
    running = True
    paused = False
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

            if not paused:
                keys = pygame.key.get_pressed()
                action = 0
                if keys[pygame.K_LEFT] or keys[pygame.K_a]: action = 3
                elif keys[pygame.K_RIGHT] or keys[pygame.K_d]: action = 2
                elif keys[pygame.K_DOWN] or keys[pygame.K_s]: action = 4
                elif keys[pygame.K_SPACE]: action = 1

                _, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    env.reset()

                raw_frame = env.render()
                print_board(extract_board(raw_frame))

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
            clock.tick(30)
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
