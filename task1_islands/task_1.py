import sys
from collections import deque

Grid = list[list[int]]  # map: rows of 0 (water) / 1 (land)
Cell = tuple[int, int]  # (row, column)


def count_islands(grid: Grid) -> int:
    if not grid:
        return 0
    rows, cols = len(grid), len(grid[0])
    visited: list[list[bool]] = [[False] * cols for _ in range(rows)]
    islands = 0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1 and not visited[r][c]:
                islands += 1
                # Mark a cell when it enters the queue, not when it leaves,
                # so no cell is queued twice.
                visited[r][c] = True
                queue: deque[Cell] = deque([(r, c)])
                while queue:
                    cr, cc = queue.popleft()
                    for nr, nc in (
                        (cr - 1, cc),
                        (cr + 1, cc),
                        (cr, cc - 1),
                        (cr, cc + 1),
                    ):
                        if (
                            0 <= nr < rows
                            and 0 <= nc < cols
                            and grid[nr][nc] == 1
                            and not visited[nr][nc]
                        ):
                            visited[nr][nc] = True
                            queue.append((nr, nc))
    return islands


def read_grid(text: str) -> Grid:
    tokens = text.split()
    if len(tokens) < 2:
        raise ValueError(f"expected at least 2 tokens, got {len(tokens)}")
    m, n = int(tokens[0]), int(tokens[1])
    if m <= 0 or n <= 0:
        raise ValueError(f"M and N must be positive, got {m}, {n}")
    values = list(map(int, tokens[2:]))
    if len(values) != m * n:
        raise ValueError(f"expected {m * n} cells, got {len(values)}")
    if any(v not in (0, 1) for v in values):
        raise ValueError("cells must be 0 or 1")
    return [values[i * n : (i + 1) * n] for i in range(m)]


if __name__ == "__main__":
    print(count_islands(read_grid(sys.stdin.read())))
