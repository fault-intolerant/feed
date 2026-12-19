"""Bivariate bicycle codes [Bravyi et al., Nature 627, 778 (2024)]."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from feed._typing import BitArray
from feed.codes import gf2
from feed.problem import DecodingProblem

# exponents (a, b) of the monomials x^a y^b
Polynomial = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class BivariateBicycleCode:
    """CSS code with H_X = [A | B] and H_Z = [B^T | A^T].

    A and B are sums of monomials x^a y^b acting on an l-by-m torus. Cell (x, y) has index
    x * m + y; qubits 0 .. l*m-1 form the left block and the rest the right block.
    """

    l: int  # noqa: E741  (the conventional name of this period)
    m: int
    a: Polynomial
    b: Polynomial

    @property
    def num_cells(self) -> int:
        """Number of sites on the periodic lattice."""
        return self.l * self.m

    @property
    def num_qubits(self) -> int:
        """Number of data qubits in the two lattice blocks."""
        return 2 * self.num_cells

    @cached_property
    def num_logical(self) -> int:
        """Number of encoded qubits computed from the two binary check ranks."""
        return self.num_qubits - gf2.rank(self.hx) - gf2.rank(self.hz)

    def translate(self, cell: int, shift: tuple[int, int], sign: int = 1) -> int:
        """Shift a cell on the torus, using sign=-1 for a transposed monomial."""
        x, y = divmod(cell, self.m)
        return ((x + sign * shift[0]) % self.l) * self.m + (y + sign * shift[1]) % self.m

    def x_check_support(self, cell: int) -> list[int]:
        """Qubits of an X check, ordered by the monomials A1, A2, A3, B1, B2, B3."""
        left = [self.translate(cell, shift) for shift in self.a]
        right = [self.num_cells + self.translate(cell, shift) for shift in self.b]
        return left + right

    def z_check_support(self, cell: int) -> list[int]:
        """Qubits of a Z check, ordered by the monomials B1, B2, B3, A1, A2, A3."""
        left = [self.translate(cell, shift, -1) for shift in self.b]
        right = [self.num_cells + self.translate(cell, shift, -1) for shift in self.a]
        return left + right

    @cached_property
    def hx(self) -> BitArray:
        """Return the binary X-check matrix [A | B] in cell order."""
        return self._check_matrix([self.x_check_support(c) for c in range(self.num_cells)])

    @cached_property
    def hz(self) -> BitArray:
        """Return the binary Z-check matrix [Bᵀ | Aᵀ] in cell order."""
        return self._check_matrix([self.z_check_support(c) for c in range(self.num_cells)])

    def _check_matrix(self, supports: list[list[int]]) -> BitArray:
        matrix = np.zeros((len(supports), self.num_qubits), dtype=np.uint8)
        for row, support in enumerate(supports):
            np.bitwise_xor.at(matrix[row], support, 1)
        return matrix

    @cached_property
    def logical_z(self) -> BitArray:
        """Independent Z logicals: in ker H_X and not in the row space of H_Z."""
        return gf2.independent_modulo(self.hz, gf2.nullspace(self.hx))

    @cached_property
    def logical_x(self) -> BitArray:
        """X logicals paired with the Z logicals: logical_x @ logical_z.T = identity."""
        candidates = gf2.independent_modulo(self.hx, gf2.nullspace(self.hz))
        pairing = gf2.multiply(candidates, self.logical_z.T)
        return gf2.multiply(gf2.inverse(pairing), candidates)

    def code_capacity_problem(self, error_rate: float) -> DecodingProblem:
        """Independent X errors and perfect syndromes; the X checks serve as DEM stabilizers."""
        return DecodingProblem.from_matrices(self.hz, self.logical_z, error_rate, self.hx)


BIVARIATE_BICYCLE_CODES: dict[str, BivariateBicycleCode] = {
    "[[72,12,6]]": BivariateBicycleCode(6, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))),
    "[[90,8,10]]": BivariateBicycleCode(15, 3, ((9, 0), (0, 1), (0, 2)), ((0, 0), (2, 0), (7, 0))),
    "[[108,8,10]]": BivariateBicycleCode(9, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))),
    "[[144,12,12]]": BivariateBicycleCode(
        12, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))
    ),
    "[[288,12,18]]": BivariateBicycleCode(
        12, 12, ((3, 0), (0, 2), (0, 7)), ((0, 3), (1, 0), (2, 0))
    ),
}
