import numpy as np


def count_holes(board):
    """Count empty cells with an occupied cell above them."""
    holes = 0

    for col in range(board.shape[1]):
        occupied_rows = np.flatnonzero(board[:, col])

        if len(occupied_rows):
            top = occupied_rows[0]
            holes += np.count_nonzero(board[top:, col] == 0)

    return int(holes)


def column_heights(board):
    """Height of each column, measured from the bottom."""
    heights = []

    for col in range(board.shape[1]):
        occupied_rows = np.flatnonzero(board[:, col])

        if len(occupied_rows):
            heights.append(board.shape[0] - occupied_rows[0])
        else:
            heights.append(0)

    return np.asarray(heights)


def aggregate_height(board):
    return int(column_heights(board).sum())


def line_cleared(
    previous_board: np.ndarray,
    current_board: np.ndarray,
) -> int:
    """
    Estimate lines cleared between two 20x10 binary Tetris boards.

    cells_placed: number of piece cells added during the step.
    """
    previous_board = np.asarray(previous_board)
    current_board = np.asarray(current_board)

    previous_cells = int(np.sum(previous_board))
    current_cells = int(np.sum(current_board))

    # Each cleared line removes 10 cells.
    removed_cells = previous_cells - current_cells

    return max(0, removed_cells // 10)


def bumpiness(board):
    """Sum of height differences between neighboring columns."""
    heights = column_heights(board)
    return int(np.abs(np.diff(heights)).sum())

def reward_features(board):
    """Compute features for the reward function."""
    return {
        "holes": count_holes(board),
        "aggregate_height": aggregate_height(board),
        "bumpiness": bumpiness(board),
    }


class RewardCalculator:
    """Calculate shaped rewards while caching features between steps."""

    def __init__(self, initial_board: np.ndarray):
        self.previous_features = reward_features(initial_board)

    def calculate(
        self,
        environment_reward,
        previous_board: np.ndarray,
        current_board: np.ndarray,
    ):
        """Calculate the shaped reward for a board transition."""
        current_features = reward_features(current_board)

        delta_holes = (
            current_features["holes"] - self.previous_features["holes"]
        )
        delta_height = (
            current_features["aggregate_height"]
            - self.previous_features["aggregate_height"]
        )
        delta_bumpiness = (
            current_features["bumpiness"] - self.previous_features["bumpiness"]
        )

        shaped_reward = (
            float(environment_reward)
            + line_cleared(previous_board, current_board)
            - 0.3 * delta_holes
            - 0.2 * delta_height
            - 0.05 * delta_bumpiness
        )
        self.previous_features = current_features
        return shaped_reward
