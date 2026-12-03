import pytest

from task_1 import count_islands, read_grid


# fmt: off
@pytest.mark.parametrize("grid, expected", [
    # Test cases from the task
    ([[0, 1, 0],
      [0, 0, 0],
      [0, 1, 1]], 2),

    ([[0, 0, 0, 1],
      [0, 0, 1, 0],
      [0, 1, 0, 0]], 3),       # diagonal cells are separate islands

    ([[0, 0, 0, 1],
      [0, 0, 1, 1],
      [0, 1, 0, 1]], 2),

    # Edge cases
    ([[1, 1, 1, 1],
      [1, 1, 1, 1],
      [1, 1, 1, 1]], 1),       # all land

    ([[0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0]], 0),       # all water

    ([[1]], 1),                # 1x1 map

    ([[0, 1, 1]], 1),          # horizontal neighbours

    ([[1],
      [1],
      [0],
      [1]], 2),                # single column

    ([[1, 0, 1],
      [0, 1, 0],
      [1, 0, 1]], 5),          # checkerboard: nothing touches by a side

    ([[1, 0, 1],
      [1, 0, 1],
      [1, 1, 1]], 1),          # U-shape: the search has to turn corners
])

def test_count_islands(grid, expected):
    assert count_islands(grid) == expected
# fmt: on


def test_input_grid_is_not_modified():
    grid = [[1, 1], [0, 1]]
    count_islands(grid)
    assert grid == [[1, 1], [0, 1]]


def test_read_grid_end_to_end():
    text = "3 3\n0 1 0\n0 0 0\n0 1 1\n"
    assert read_grid(text) == [[0, 1, 0], [0, 0, 0], [0, 1, 1]]
    assert count_islands(read_grid(text)) == 2


@pytest.mark.parametrize(
    "text",
    [
        "",  # empty input
        "3",  # only M, no N
        "33 010 000 011",  # numbers without spaces
        "-1 -2 1 1",  # negative size
        "0 3",  # zero size
        "2 2 0 1 1 11",  # cell is not 0/1
        "1 1 1 1",  # extra numbers
        "2 2 0 1 1",  # missing numbers
        "a b",  # not numbers
    ],
)
def test_bad_input_rejected(text):
    with pytest.raises(ValueError):
        read_grid(text)
