"""Dense linear algebra over GF(2); matrices are 0/1 arrays of dtype uint8."""

from __future__ import annotations

import numpy as np

from feed._typing import BitArray


def row_reduce(matrix: BitArray) -> tuple[BitArray, list[int]]:
    """Reduced row echelon form (nonzero rows only) and its pivot columns."""
    reduced = matrix.copy() % 2
    pivots: list[int] = []
    for column in range(reduced.shape[1]):
        row = len(pivots)
        if row == reduced.shape[0]:
            break
        candidates = np.flatnonzero(reduced[row:, column])
        if not len(candidates):
            continue
        reduced[[row, row + candidates[0]]] = reduced[[row + candidates[0], row]]
        others = np.flatnonzero(reduced[:, column])
        reduced[others[others != row]] ^= reduced[row]
        pivots.append(column)
    return reduced[: len(pivots)], pivots


def rank(matrix: BitArray) -> int:
    """Count independent rows over GF(2)."""
    return len(row_reduce(matrix)[1])


def nullspace(matrix: BitArray) -> BitArray:
    """Rows form a basis of {x : matrix x = 0}."""
    reduced, pivots = row_reduce(matrix)
    num_columns = matrix.shape[1]
    free = np.setdiff1d(np.arange(num_columns), pivots)
    basis = np.zeros((len(free), num_columns), dtype=np.uint8)
    basis[np.arange(len(free)), free] = 1
    basis[:, pivots] = reduced[:, free].T
    return basis


def independent_modulo(base: BitArray, candidates: BitArray) -> BitArray:
    """Candidates, scanned in order, that enlarge the span of `base` and of those kept before."""
    # the pivots of the transposed stack are the rows independent of all rows before them
    _, pivots = row_reduce(np.vstack([base, candidates]).T)
    kept = [pivot - len(base) for pivot in pivots if pivot >= len(base)]
    return candidates[kept]


def inverse(matrix: BitArray) -> BitArray:
    """Invert a square binary matrix over GF(2), raising ValueError if singular."""
    size = len(matrix)
    reduced, pivots = row_reduce(np.hstack([matrix, np.eye(size, dtype=np.uint8)]))
    if pivots[:size] != list(range(size)):
        raise ValueError("the matrix is singular")
    return reduced[:, size:]


def multiply(a: BitArray, b: BitArray) -> BitArray:
    """Return the binary matrix product over GF(2)."""
    return (a.astype(np.int64) @ b.astype(np.int64) % 2).astype(np.uint8)
