"""Families of CSS codes as gate schedules for `build_refreshed_memory`.

Surface and color codes have one layer of gates for every direction on the lattice. All others get
their layers from `gate_layers`. For the bivariate bicycle codes of feed.codes see
`ScheduledCode.from_bb`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .._typing import BitArray
from .memory import ScheduledCode

Point = tuple[int, int]
Matrix = Sequence[
    Sequence[Sequence[int]]
]  # of polynomials. Each is the list of its exponents, () is 0


def _from_directions(
    data: Iterable[Point],
    x_checks: Sequence[Point],
    z_checks: Sequence[Point],
    x_order: Sequence[Point],
    z_order: Sequence[Point],
) -> ScheduledCode:
    """Atoms on a lattice. Layer k has the gates of every check with the data atom in direction k
    from it."""
    number = {point: i for i, point in enumerate(data)}
    matrices, layers = [], []
    for checks, order in (x_checks, x_order), (z_checks, z_order):
        layers.append(
            tuple(
                tuple(
                    (i, number[x + dx, y + dy])
                    for i, (x, y) in enumerate(checks)
                    if (x + dx, y + dy) in number
                )
                for dx, dy in order
            )
        )
        h = np.zeros((len(checks), len(number)), np.uint8)
        for layer in layers[-1]:
            h[tuple(zip(*layer, strict=True))] = 1
        matrices.append(h)
    return ScheduledCode.from_matrices(*matrices, layers=(layers[0], layers[1]))


def rotated_surface(distance: int) -> ScheduledCode:
    """[[d^2, 1, d]]. The last two gates of a check are not along the logical operator of their
    error, so that one fault does not halve the distance [Tomita and Svore, Phys. Rev. A 90, 062320
    (2014)]."""
    d = distance
    if d < 2:
        raise ValueError("the distance must be at least 2")
    # A check sits at the first corner of its square. The logical Z is a column, the logical X a
    # row.
    z = [(r, c) for r in range(-1, d) for c in range(d - 1) if (r + c) % 2]
    x = [(r, c) for r in range(d - 1) for c in range(-1, d) if (r + c) % 2 == 0]
    data = [(r, c) for r in range(d) for c in range(d)]
    return _from_directions(
        data, x, z, ((0, 0), (1, 0), (0, 1), (1, 1)), ((0, 0), (0, 1), (1, 0), (1, 1))
    )


def color_code(distance: int) -> ScheduledCode:
    """Triangular 6.6.6 color code [[(3 d^2 + 1) / 4, 1, d]] [Bombin and Martin-Delgado, Phys. Rev.
    Lett. 97, 180501 (2006)]. Atoms and faces are the points of a triangular lattice."""
    if distance < 3 or distance % 2 == 0:
        raise ValueError("the distance must be odd and at least 3")
    side = 3 * (distance - 1) // 2 + 1
    points = [(x, y) for y in range(side) for x in range(side - y)]
    faces = [(x, y) for x, y in points if (x - y) % 3 == 1]
    around = (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)
    return _from_directions([p for p in points if p not in faces], faces, faces, around, around)


def lifted_product(a: Matrix, b: Matrix, lift: int, *, seed: int | None = None) -> ScheduledCode:
    """H_X = [A x 1 | 1 x B] and H_Z = [1 x B* | A* x 1] for matrices over the polynomials with
    x^lift = 1 [Panteleev and Kalachev, arXiv:2012.04068]. 1 by 1 matrices give the generalized
    bicycle codes [Kovalev and Pryadko, arXiv:1212.6703]. The seed is that of `gate_layers`."""
    unit = np.eye(lift, dtype=np.uint8)

    def blocks(matrix: Matrix) -> BitArray:
        return np.array(
            [
                [sum((np.roll(unit, e, axis=1) for e in p), 0 * unit) % 2 for p in row]
                for row in matrix
            ],
            np.uint8,
        )

    def left(m: BitArray, size: int) -> BitArray:  # m x 1
        return np.einsum("ikpq,jl->ijpklq", m, np.eye(size, dtype=np.uint8)).reshape(
            len(m) * size * lift, -1
        )

    def right(size: int, m: BitArray) -> BitArray:  # 1 x m
        return np.einsum("jlpq,ik->ijpklq", m, np.eye(size, dtype=np.uint8)).reshape(
            len(m) * size * lift, -1
        )

    x, y = blocks(a), blocks(b)
    x_star, y_star = (m.transpose(1, 0, 3, 2) for m in (x, y))
    hx = np.hstack([left(x, len(y)), right(len(x), y)])
    hz = np.hstack([right(len(x_star), y_star), left(x_star, len(y_star))])
    return ScheduledCode.from_matrices(hx, hz, seed=seed)


def hypergraph_product(h1: BitArray, h2: BitArray, *, seed: int | None = None) -> ScheduledCode:
    """Product of two classical codes with these checks, n = n1 n2 + m1 m2 [Tillich and Zemor,
    arXiv:0903.0566]."""
    a, b = ([[(0,) if bit else () for bit in row] for row in h] for h in (h1, h2.T))
    return lifted_product(a, b, 1, seed=seed)


def repetition(size: int, *, cyclic: bool = False) -> BitArray:
    """Checks of the repetition code. Its hypergraph product is the unrotated surface code, or the
    toric code."""
    h = np.eye(size, dtype=np.uint8) ^ np.roll(np.eye(size, dtype=np.uint8), 1, axis=1)
    return h if cyclic else h[:-1]


def punctured(
    code: ScheduledCode, atoms: int, seed: int, *, gates: int | None = None
) -> ScheduledCode:
    """An irregular code: some atoms of `code` are measured, in turn in Z and in X, and leave it.

    A measurement in Z takes the atom out of the Z checks and multiplies its X checks in pairs. The
    atoms are drawn at random, but no check changes twice. `gates` is the seed of `gate_layers`.
    """
    h = {"X": code.hx, "Z": code.hz}
    changed = {name: np.zeros(len(rows), bool) for name, rows in h.items()}
    left = np.ones(code.num_data, bool)
    for q in np.random.default_rng(seed).permutation(code.num_data):
        if left.sum() == code.num_data - atoms:
            break
        one, other = "ZX" if left.sum() % 2 else "XZ"
        rows = {name: np.flatnonzero(h[name][:, q]) for name in h}
        if any(changed[name][rows[name]].any() for name in h) or not len(rows[other]):
            continue
        if (h[one][rows[one]].sum(axis=1) < 3).any():  # it would keep a single atom
            continue
        first, *rest = rows[other]
        h[other][rest] ^= h[other][first]
        h[other][first] = 0
        h[one][:, q] = 0
        left[q] = False
        for name in h:
            changed[name][rows[name]] = True
    if left.sum() > code.num_data - atoms:
        raise ValueError("not enough atoms without a common check")
    hx, hz = (m[m.any(axis=1)][:, left] for m in h.values())
    return ScheduledCode.from_matrices(hx, hz, seed=gates)
