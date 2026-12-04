# Task 1: Counting islands

Count the islands on an M×N map where `1` is land and `0` is water.

Land cells are part of one island only if they touch horizontally or vertically.
Cells that touch only diagonally are separate islands: in the second test case
three diagonal `1`s give 3, not 1.

## Input format

```
M N
<M rows of N values, each 0 or 1>
```

Values can be separated by any whitespace. The input is checked, and a `ValueError`
is raised if:
- `M` or `N` is missing, not an integer, or not positive;
- there are more or fewer than `M × N` values;
- a value is not `0` or `1`.

## How to run

Python 3.10+ and the standard library only, nothing to install.

```bash
printf '3 3\n0 1 0\n0 0 0\n0 1 1\n' | python task1_islands/task_1.py
```

Or from a file:

```bash
python task1_islands/task_1.py < map.txt
```

In Docker, from the repository root:

```bash
docker compose run --rm -T dev python task1_islands/task_1.py < map.txt
```

## Tests

```bash
docker compose run --rm -T dev pytest task1_islands -v
```

21 tests:
- the three cases from the task;
- edge cases: all land, all water, 1×1, one row, one column, checkerboard,
  a U-shaped island;
- the input grid is not modified;
- invalid input is rejected.

| Input | Output |
|---|---|
| `3 3` / `0 1 0` / `0 0 0` / `0 1 1` | 2 |
| `3 4` / `0 0 0 1` / `0 0 1 0` / `0 1 0 0` | 3 |
| `3 4` / `0 0 0 1` / `0 0 1 1` / `0 1 0 1` | 2 |

## Algorithm

1. Scan the cells row by row.
2. On a land cell that is not visited yet, count a new island.
3. Run a breadth-first search (BFS) from that cell and mark the whole island as visited,
   so it is not counted again.

BFS uses a queue (`collections.deque`), not recursion. A recursive DFS would hit
Python's recursion limit (about 1000 calls) on a large island.

**Complexity:** time O(M·N), memory O(M·N).
Each cell must be read at least once, so the time cannot be better than O(M·N).

## Possible improvement for very large maps

The `visited` matrix needs as much memory as the map. If the map does not fit in memory
(for example, a large satellite raster), it can be read row by row, keeping only the
previous row. Islands from neighbouring rows are then merged with a Union-Find
(disjoint set) structure. Memory drops to O(N), and time stays about O(M·N).
