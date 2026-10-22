import numpy as np


ENVIRONMENT_REWARD_WEIGHT = 1.0
LINE_CLEARED_REWARD = 1.0
HOLE_WEIGHT = 0.3
ENCLOSED_HOLE_WEIGHT = 1.0
OVERHANG_HOLE_WEIGHT = 0.5
AGGREGATE_HEIGHT_WEIGHT = 0.2
BUMPINESS_WEIGHT = 0.05


def settled_board(board: np.ndarray) -> np.ndarray:
    """Return occupied cells connected to the bottom of the board."""
    occupied = np.asarray(board, dtype=np.bool_)
    settled = np.zeros_like(occupied)
    pending = [
        (occupied.shape[0] - 1, column)
        for column in range(occupied.shape[1])
        if occupied[-1, column]
    ]
    while pending:
        row, column = pending.pop()
        if settled[row, column]:
            continue
        settled[row, column] = True
        for neighbor in (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        ):
            neighbor_row, neighbor_column = neighbor
            if (
                0 <= neighbor_row < occupied.shape[0]
                and 0 <= neighbor_column < occupied.shape[1]
                and occupied[neighbor_row, neighbor_column]
                and not settled[neighbor_row, neighbor_column]
            ):
                pending.append(neighbor)
    return settled


def count_holes(board: np.ndarray) -> float:
    """Calculate weighted hole cells, grouping connected cavities."""
    settled = settled_board(board)

    hole_cells = set()
    for col in range(settled.shape[1]):
        occupied_rows = np.flatnonzero(settled[:, col])
        if len(occupied_rows):
            top = occupied_rows[0]
            hole_cells.update(
                (row, col)
                for row in range(top, settled.shape[0])
                if not settled[row, col]
            )

    holes = 0.0
    while hole_cells:
        component = {hole_cells.pop()}
        pending = list(component)
        while pending:
            row, col = pending.pop()
            for neighbor in (
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1),
            ):
                if neighbor in hole_cells:
                    hole_cells.remove(neighbor)
                    component.add(neighbor)
                    pending.append(neighbor)

        if len(component) > 1:
            holes += len(component) * ENCLOSED_HOLE_WEIGHT
            continue

        row, col = next(iter(component))
        enclosed_left = col == 0 or settled[row, col - 1]
        enclosed_right = col == settled.shape[1] - 1 or settled[row, col + 1]
        holes += (
            ENCLOSED_HOLE_WEIGHT
            if enclosed_left and enclosed_right
            else OVERHANG_HOLE_WEIGHT
        )

    return holes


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

def reward_features(board: np.ndarray):
    """Compute features for the reward function."""
    settled = settled_board(board)
    return {
        "holes": count_holes(settled),
        "aggregate_height": aggregate_height(settled),
        "bumpiness": bumpiness(settled),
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
            ENVIRONMENT_REWARD_WEIGHT * float(environment_reward)
            + LINE_CLEARED_REWARD
            * line_cleared(previous_board, current_board)
            - HOLE_WEIGHT * delta_holes
            - AGGREGATE_HEIGHT_WEIGHT * delta_height
            - BUMPINESS_WEIGHT * delta_bumpiness
        )
        self.previous_features = current_features
        return shaped_reward
