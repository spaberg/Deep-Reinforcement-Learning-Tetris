import numpy as np

from features import count_holes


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


def main() -> None:
    tests = [
        test_empty_board_has_no_holes,
        test_solid_stack_has_no_holes,
        test_supported_overhang_counts_as_half_a_hole,
        test_supported_overhangs_count_as_half_each,
        test_holes_are_counted_across_columns,
        test_hole_count_on_real_board,
        test_hole_count_on_real_board_2,
    ]

    for test in tests:
        test()
        print(f"PASS {test.__name__}")

    print(f"All {len(tests)} hole-count tests passed.")


if __name__ == "__main__":
    main()
