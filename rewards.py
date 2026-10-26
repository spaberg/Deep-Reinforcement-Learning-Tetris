import numpy as np


ENVIRONMENT_REWARD_WEIGHT = 2.0
SURVIVAL_REWARD = 0
BASE_HOLE_WEIGHT = -0.02                               
ENCLOSED_HOLE_WEIGHT = -0.03                           
OVERHANG_HOLE_WEIGHT = -0.02                           
AGGREGATE_HEIGHT_WEIGHT = -0.01
MAX_HEIGHT_WEIGHT = -0.02
BUMPINESS_WEIGHT = -0.03
SPAWN_ROWS = 4


def _get_connected_component(board: np.ndarray, seeds: list) -> np.ndarray:
    occupied = np.asarray(board, dtype=np.bool_)
    component = np.zeros_like(occupied)
    pending = seeds

    while pending:
        row, column = pending.pop()
        if component[row, column]:
            continue
        component[row, column] = True

        for neighbor_row, neighbor_column in (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        ):
            if (
                0 <= neighbor_row < occupied.shape[0]
                and 0 <= neighbor_column < occupied.shape[1]
                and occupied[neighbor_row, neighbor_column]
                and not component[neighbor_row, neighbor_column]
            ):
                pending.append((neighbor_row, neighbor_column))
    return component


def settled_board(board: np.ndarray) -> np.ndarray:
    """Return occupied cells connected to the bottom of the board."""
    seeds = [
        (board.shape[0] - 1, column)
        for column in range(board.shape[1])
        if board[-1, column]
    ]
    return _get_connected_component(board, seeds)


def top_connected_piece(board: np.ndarray) -> np.ndarray:
    """Return the occupied component connected to the spawn area."""
    seeds = [
        (row, column)
        for row in range(min(SPAWN_ROWS, board.shape[0]))
        for column in range(board.shape[1])
        if board[row, column]
    ]
    return _get_connected_component(board, seeds)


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


def max_height(board):
    """Return the height of the tallest settled column."""
    heights = column_heights(board)
    return int(heights.max()) if heights.size else 0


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
        "max_height": max_height(settled),
        "bumpiness": bumpiness(settled),
    }


class SettledBoardTracker:
    """Track settled blocks separately from the currently controlled piece."""

    def __init__(self, initial_board: np.ndarray):
        initial = np.asarray(initial_board, dtype=np.bool_)
        spawned_piece = top_connected_piece(initial)
        self.settled = (
            initial & ~spawned_piece
            if np.any(spawned_piece)
            else settled_board(initial)
        )

    def update(self, board: np.ndarray, environment_reward: float = 0.0) -> np.ndarray:
        current = np.asarray(board, dtype=np.bool_)
        spawned_piece = top_connected_piece(current)
        if np.any(spawned_piece):
            # A falling piece can touch the stack, making the connected
            # component include settled cells. Do not replace the cached
            # stack with that component or a transient frame can create a
            # large artificial improvement in the board features.
            if not np.any(spawned_piece & self.settled):
                self.settled = current & ~spawned_piece
        elif environment_reward > 0:
            # Positive ALE rewards indicate a line clear, the normal case
            # where settled cells are legitimately removed.
            self.settled &= current
        return current & ~self.settled


class RewardCalculator:
    """Calculate shaped rewards while caching features between steps."""

    def __init__(self, initial_board: np.ndarray):
        self.board_tracker = SettledBoardTracker(initial_board)
        self.previous_features = reward_features(self.board_tracker.settled)

    def calculate(
        self,
        environment_reward,
        previous_board: np.ndarray,
        current_board: np.ndarray,
        terminated: bool,
    ):
        """Calculate the shaped reward for a board transition."""
        self.board_tracker.update(current_board, float(environment_reward))
        current_features = reward_features(self.board_tracker.settled)

        delta_holes = (
            current_features["holes"] - self.previous_features["holes"]
        )
        delta_height = (
            current_features["aggregate_height"]
            - self.previous_features["aggregate_height"]
        )
        delta_max_height = (
            current_features["max_height"] - self.previous_features["max_height"]
        )
        delta_bumpiness = (
            current_features["bumpiness"] - self.previous_features["bumpiness"]
        )

        shaped_reward = (
            ENVIRONMENT_REWARD_WEIGHT * float(environment_reward)
            + SURVIVAL_REWARD * float(not terminated)
            + BASE_HOLE_WEIGHT * delta_holes
            + AGGREGATE_HEIGHT_WEIGHT * delta_height
            + MAX_HEIGHT_WEIGHT * delta_max_height
            + BUMPINESS_WEIGHT * delta_bumpiness
        )
        self.previous_features = current_features
        return shaped_reward
