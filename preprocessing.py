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
    board = np.zeros((BOARD_ROWS, BOARD_COLUMNS), dtype=np.bool_)

    for row in range(BOARD_ROWS):
        for column in range(BOARD_COLUMNS):
            cell = raw_frame[
                BOARD_TOP + row * CELL_HEIGHT : BOARD_TOP + (row + 1) * CELL_HEIGHT,
                BOARD_LEFT + column * CELL_WIDTH : BOARD_LEFT + (column + 1) * CELL_WIDTH,
            ]
            center = cell[2:-2, 1:-1]
            board[row, column] = bool(np.any(np.max(center, axis=2) > 140))

    return board
