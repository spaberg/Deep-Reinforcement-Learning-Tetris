import numpy as np

from features import (
    RewardCalculator,
    SettledBoardTracker,
    count_holes,
    reward_features,
)


def board_from_rows(*rows: str) -> np.ndarray:
    """Create a board from rows ordered from top to bottom."""
    return np.asarray(
        [[cell == "#" for cell in row] for row in rows],
        dtype=np.bool_,
    )


def test_empty_board_has_no_holes() -> None:
    board = board_from_rows(
        "....",
        "....",
        "....",
        "....",
    )

    assert count_holes(board) == 0


def test_solid_stack_has_no_holes() -> None:
    board = board_from_rows(
        "....",
        ".#..",
        ".#..",
        ".#..",
    )

    assert count_holes(board) == 0


def test_supported_overhang_counts_as_half_a_hole() -> None:
    board = board_from_rows(
        "....",
        "##..",
        "#...",
        "####",
    )

    assert count_holes(board) == 0.5


def test_supported_overhangs_count_as_half_each() -> None:
    board = board_from_rows(
        "##..",
        "#...",
        "##..",
        "#...",
        "##..",
        "####",
    )

    assert count_holes(board) == 1.0


def test_holes_are_counted_across_columns() -> None:
    board = board_from_rows(
        "#.#",
        "###",
        "#.#",
        "###",
    )

    assert count_holes(board) == 1.0


def test_hole_count_on_real_board() -> None:
    board = board_from_rows(
        "..........",
        ".........#",
        "......####",
        "....###.#.",
        "##..##..##",
        "##...#..##",
    )

    assert count_holes(board) == 6.5


def test_hole_count_on_real_board_2() -> None:
    board = board_from_rows(
        "........##",
        ".........#",
        "......####",
        "#...###..#",
        "##..##..##",
        "##...#..##",
    )

    assert count_holes(board) == 7


def test_falling_piece_has_no_holes() -> None:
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


def test_falling_piece_has_no_holes_when_offset() -> None:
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


def test_falling_piece_does_not_change_reward_features() -> None:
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


def test_falling_piece_has_no_shaped_reward() -> None:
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

    assert calculator.calculate(0.0, previous, current) == 0.0


def test_piece_touching_stack_is_still_falling() -> None:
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


def test_new_spawn_settles_previous_piece() -> None:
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
        test_empty_board_has_no_holes,
        test_solid_stack_has_no_holes,
        test_supported_overhang_counts_as_half_a_hole,
        test_supported_overhangs_count_as_half_each,
        test_holes_are_counted_across_columns,
        test_hole_count_on_real_board,
        test_hole_count_on_real_board_2,
        test_falling_piece_has_no_holes,
        test_falling_piece_has_no_holes_when_offset,
        test_falling_piece_does_not_change_reward_features,
        test_falling_piece_has_no_shaped_reward,
        test_piece_touching_stack_is_still_falling,
        test_new_spawn_settles_previous_piece,
    ]

    for test in tests:
        test()
        print(f"PASS {test.__name__}")

    print(f"All {len(tests)} hole-count tests passed.")


if __name__ == "__main__":
    main()
