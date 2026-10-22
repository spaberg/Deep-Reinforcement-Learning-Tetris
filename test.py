import numpy as np

from rewards import (
    RewardCalculator,
    SURVIVAL_REWARD,
    SettledBoardTracker,
    count_holes,
    max_height,
    reward_features,
)


def board_from_rows(*rows: str) -> np.ndarray:
    """Create a board from rows ordered from top to bottom."""
    return np.asarray(
        [[cell == "#" for cell in row] for row in rows],
        dtype=np.bool_,
    )

# Tests
def empty_board_has_no_holes() -> None:
    board = board_from_rows(
        "....",
        "....",
        "....",
        "....",
    )

    assert count_holes(board) == 0


def solid_stack_has_no_holes() -> None:
    board = board_from_rows(
        "....",
        ".#..",
        ".#..",
        ".#..",
    )

    assert count_holes(board) == 0


def supported_overhang_counts_as_half_a_hole() -> None:
    board = board_from_rows(
        "....",
        "##..",
        "#...",
        "####",
    )

    assert count_holes(board) == 0.5


def supported_overhangs_count_as_half_each() -> None:
    board = board_from_rows(
        "##..",
        "#...",
        "##..",
        "#...",
        "##..",
        "####",
    )

    assert count_holes(board) == 1.0


def holes_are_counted_across_columns() -> None:
    board = board_from_rows(
        "#.#",
        "###",
        "#.#",
        "###",
    )

    assert count_holes(board) == 1.0


def hole_count_on_real_board() -> None:
    board = board_from_rows(
        "..........",
        ".........#",
        "......####",
        "....###.#.",
        "##..##..##",
        "##...#..##",
    )

    assert count_holes(board) == 6.5


def hole_count_on_real_board_2() -> None:
    board = board_from_rows(
        "........##",
        ".........#",
        "......####",
        "#...###..#",
        "##..##..##",
        "##...#..##",
    )

    assert count_holes(board) == 7


def max_height_uses_the_tallest_column() -> None:
    board = board_from_rows(
        "..........",
        "..........",
        ".#........",
        "###.......",
    )

    assert max_height(board) == 2


def falling_piece_has_no_holes() -> None:
    board = board_from_rows(
        "..........",
        "..........",
        "..........",
        "...##.....",
        "...##.....",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
    )

    assert count_holes(board) == 0


def falling_piece_has_no_holes_when_offset() -> None:
    board = board_from_rows(
        "..........",
        "..........",
        "..........",
        "....##....",
        "...##.....",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
    )

    assert count_holes(board) == 0


def falling_piece_does_not_change_reward_features() -> None:
    settled = board_from_rows(
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "####......",
    )
    falling = settled.copy()
    falling[5:7, 3:5] = True

    assert reward_features(falling) == reward_features(settled)


def falling_piece_gets_survival_reward() -> None:
    previous = board_from_rows(
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "####......",
    )
    current = previous.copy()
    current[5:7, 3:5] = True
    calculator = RewardCalculator(previous)

    assert (
        calculator.calculate(0.0, previous, current, terminated=False)
        == SURVIVAL_REWARD
    )


def losing_step_does_not_get_survival_reward() -> None:
    previous = board_from_rows(
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
    )
    calculator = RewardCalculator(previous)

    assert calculator.calculate(0.0, previous, previous, terminated=True) == 0.0


def transient_board_frame_does_not_create_reward_spike() -> None:
    previous = board_from_rows(
        "..........",
        "..........",
        "..........",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
    )
    transient = previous.copy()
    transient[3, 4] = False
    calculator = RewardCalculator(previous)

    assert (
        calculator.calculate(0.0, previous, transient, terminated=False)
        == SURVIVAL_REWARD
    )


def connected_spawn_component_does_not_erase_stack() -> None:
    settled = board_from_rows(
        "..........",
        "..........",
        "..........",
        "..........",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
    )
    current = settled.copy()
    current[:4, 4] = True
    calculator = RewardCalculator(settled)

    assert (
        calculator.calculate(0.0, settled, current, terminated=False)
        == SURVIVAL_REWARD
    )


def piece_touching_stack_is_still_falling() -> None:
    settled = board_from_rows(
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..##......",
        "####......",
        "##........",
    )
    previous = settled.copy()
    previous[10:12, 2:4] = True
    tracker = SettledBoardTracker(settled)

    tracker.update(previous)

    assert np.array_equal(tracker.settled, settled)


def new_spawn_settles_previous_piece() -> None:
    settled = board_from_rows(
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "####......",
        "##........",
    )
    locked = settled.copy()
    locked[10:12, 2:4] = True
    spawned = locked.copy()
    spawned[0:2, 2:4] = True
    tracker = SettledBoardTracker(settled)

    tracker.update(locked)
    tracker.update(spawned)

    assert np.array_equal(tracker.settled, locked)


def main() -> None:
    tests = [
        empty_board_has_no_holes,
        solid_stack_has_no_holes,
        supported_overhang_counts_as_half_a_hole,
        supported_overhangs_count_as_half_each,
        holes_are_counted_across_columns,
        hole_count_on_real_board,
        hole_count_on_real_board_2,
        max_height_uses_the_tallest_column,
        falling_piece_has_no_holes,
        falling_piece_has_no_holes_when_offset,
        falling_piece_does_not_change_reward_features,
        falling_piece_gets_survival_reward,
        losing_step_does_not_get_survival_reward,
        transient_board_frame_does_not_create_reward_spike,
        connected_spawn_component_does_not_erase_stack,
        piece_touching_stack_is_still_falling,
        new_spawn_settles_previous_piece,
    ]

    for test in tests:
        test()
        print(f"PASS {test.__name__}")

    print(f"All {len(tests)} hole-count tests passed.")


if __name__ == "__main__":
    main()
