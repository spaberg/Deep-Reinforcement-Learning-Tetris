import numpy as np


BOARD_TOP = 43
BOARD_BOTTOM = 203
BOARD_LEFT = 24
BOARD_RIGHT = 64
BOARD_ROWS = 20
BOARD_COLUMNS = 10
CELL_HEIGHT = 8
CELL_WIDTH = 4


def extract_board(raw_frame: np.ndarray) -> np.ndarray:
    """Convert an RGB Atari frame into a boolean 20x10 board."""
    board_area = raw_frame[
        BOARD_TOP:BOARD_BOTTOM,
        BOARD_LEFT:BOARD_RIGHT,
    ]
    cells = board_area.reshape(
        BOARD_ROWS,
        CELL_HEIGHT,
        BOARD_COLUMNS,
        CELL_WIDTH,
        raw_frame.shape[2],
    )
    centers = cells[:, 2:-2, :, 1:-1, :]
    return np.any(np.max(centers, axis=-1) > 140, axis=(1, 3))
