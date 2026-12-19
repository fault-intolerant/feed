"""Compressed binary matrices over GF(2) in pure NumPy.

The package itself stores matrices as `scipy.sparse` arrays. The conversion helpers accept
dense arrays, nested sequences, `scipy.sparse` matrices (by duck typing) and each other. Repeated
entries of the input are added modulo 2, so only entries of odd multiplicity remain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_array, csr_array

from feed._typing import BitArray, IntArray, MatrixLike


@dataclass(frozen=True, eq=False)
class BinaryCSR:
    """Compressed sparse row binary matrix with sorted int32 indices."""

    indptr: IntArray
    indices: IntArray
    shape: tuple[int, int]

    @classmethod
    def from_matrix(cls, matrix: MatrixLike) -> BinaryCSR:
        """Compress binary entries, cancelling repeated coordinates in pairs."""
        if isinstance(matrix, BinaryCSR):
            return matrix
        (num_rows, num_columns), rows, columns = _odd_entries(matrix)
        indptr, indices = _compress(rows, columns, num_rows, num_columns)
        return cls(indptr, indices, (num_rows, num_columns))

    @classmethod
    def empty(cls, num_rows: int, num_columns: int) -> BinaryCSR:
        """Construct the zero matrix of the requested shape."""
        return cls(
            np.zeros(num_rows + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            (num_rows, num_columns),
        )

    @property
    def nnz(self) -> int:
        """Number of stored ones."""
        return len(self.indices)

    def tocsr(self) -> BinaryCSR:
        """Return the row-compressed matrix, reusing self when already in CSR format."""
        return self

    def tocsc(self) -> BinaryCSC:
        """Return the column-compressed matrix, reusing self when already in CSC format."""
        num_rows, num_columns = self.shape
        if self.nnz == 0:
            return BinaryCSC.empty(num_rows, num_columns)
        rows = np.repeat(np.arange(num_rows, dtype=np.int32), np.diff(self.indptr))
        indptr, indices = _compress(self.indices, rows, num_columns, num_rows)
        return BinaryCSC(indptr, indices, self.shape)

    def to_scipy(self) -> csr_array:
        """Return a SciPy sparse array in the same compressed format."""
        return csr_array((np.ones(self.nnz, np.uint8), self.indices, self.indptr), shape=self.shape)

    def toarray(self) -> BitArray:
        """Expand the stored ones into a dense uint8 matrix."""
        dense = np.zeros(self.shape, dtype=np.uint8)
        dense[np.repeat(np.arange(self.shape[0]), np.diff(self.indptr)), self.indices] = 1
        return dense

    def matvec_mod2(self, vector: BitArray) -> BitArray:
        """Multiply by a binary column vector over GF(2), returning one bit per row."""
        vector = np.asarray(vector, dtype=np.uint8)
        if vector.shape != (self.shape[1],):
            raise ValueError("vector length does not match matrix columns")
        result = np.zeros(self.shape[0], dtype=np.uint8)
        nonempty = np.flatnonzero(np.diff(self.indptr) > 0)
        if len(nonempty):
            sums = np.add.reduceat(vector[self.indices].astype(np.int64), self.indptr[nonempty])
            result[nonempty] = sums & 1
        return result


@dataclass(frozen=True, eq=False)
class BinaryCSC:
    """Compressed sparse column binary matrix with sorted int32 indices."""

    indptr: IntArray
    indices: IntArray
    shape: tuple[int, int]

    @classmethod
    def from_matrix(cls, matrix: MatrixLike) -> BinaryCSC:
        """Compress binary entries, cancelling repeated coordinates in pairs."""
        if isinstance(matrix, BinaryCSC):
            return matrix
        (num_rows, num_columns), rows, columns = _odd_entries(matrix)
        indptr, indices = _compress(columns, rows, num_columns, num_rows)
        return cls(indptr, indices, (num_rows, num_columns))

    @classmethod
    def empty(cls, num_rows: int, num_columns: int) -> BinaryCSC:
        """Construct the zero matrix of the requested shape."""
        return cls(
            np.zeros(num_columns + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            (num_rows, num_columns),
        )

    @property
    def nnz(self) -> int:
        """Number of stored ones."""
        return len(self.indices)

    def tocsc(self) -> BinaryCSC:
        """Return the column-compressed matrix, reusing self when already in CSC format."""
        return self

    def tocsr(self) -> BinaryCSR:
        """Return the row-compressed matrix, reusing self when already in CSR format."""
        num_rows, num_columns = self.shape
        if self.nnz == 0:
            return BinaryCSR.empty(num_rows, num_columns)
        columns = np.repeat(np.arange(num_columns, dtype=np.int32), np.diff(self.indptr))
        indptr, indices = _compress(self.indices, columns, num_rows, num_columns)
        return BinaryCSR(indptr, indices, self.shape)

    def to_scipy(self) -> csc_array:
        """Return a SciPy sparse array in the same compressed format."""
        return csc_array((np.ones(self.nnz, np.uint8), self.indices, self.indptr), shape=self.shape)

    def toarray(self) -> BitArray:
        """Expand the stored ones into a dense uint8 matrix."""
        dense = np.zeros(self.shape, dtype=np.uint8)
        dense[self.indices, np.repeat(np.arange(self.shape[1]), np.diff(self.indptr))] = 1
        return dense

    def matvec_mod2(self, vector: BitArray) -> BitArray:
        """Multiply by a binary column vector over GF(2), returning one bit per row."""
        vector = np.asarray(vector, dtype=np.uint8)
        if vector.shape != (self.shape[1],):
            raise ValueError("vector length does not match matrix columns")
        result = np.zeros(self.shape[0], dtype=np.uint8)
        for column in np.flatnonzero(vector & 1):
            result[self.indices[self.indptr[column] : self.indptr[column + 1]]] ^= 1
        return result


def as_scipy(matrix: MatrixLike) -> MatrixLike:
    """`scipy.sparse` copy of a `BinaryCSR` or `BinaryCSC`; any other input is returned as is."""
    if isinstance(matrix, BinaryCSR | BinaryCSC):
        return matrix.to_scipy()
    return matrix


def has_odd_product(columns: BinaryCSC, rows: BinaryCSR) -> bool:
    """Whether `columns @ rows.T` has an odd entry."""
    if columns.nnz == 0 or rows.nnz == 0:
        return False
    masks = _column_bitmasks(columns, (columns.shape[0] + 63) // 64)
    row_of_entry = np.repeat(np.arange(rows.shape[0], dtype=np.intp), np.diff(rows.indptr))
    sums = np.zeros((rows.shape[0], masks.shape[1]), dtype=np.uint64)
    np.bitwise_xor.at(sums, row_of_entry, masks[rows.indices])
    return bool(sums.any())


def _column_bitmasks(matrix: BinaryCSC, num_words: int) -> np.ndarray:
    """The rows of every column as a bitmask."""
    masks = np.zeros((matrix.shape[1], num_words), dtype=np.uint64)
    column_of_entry = np.repeat(np.arange(matrix.shape[1], dtype=np.intp), np.diff(matrix.indptr))
    bits = matrix.indices
    np.bitwise_xor.at(
        masks, (column_of_entry, bits >> 6), np.uint64(1) << (bits & 63).astype(np.uint64)
    )
    return masks


def _compress(
    major: np.ndarray, minor: np.ndarray, num_major: int, num_minor: int
) -> tuple[IntArray, IntArray]:
    """Offsets and sorted indices of the (major, minor) pairs that occur an odd number of times."""
    if len(major) == 0:
        return np.zeros(num_major + 1, dtype=np.int32), np.zeros(0, dtype=np.int32)
    if np.any((major < 0) | (major >= num_major)) or np.any((minor < 0) | (minor >= num_minor)):
        raise ValueError("sparse index out of bounds")
    keys = major.astype(np.int64) * max(1, num_minor) + minor.astype(np.int64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.flatnonzero(np.concatenate([[True], sorted_keys[1:] != sorted_keys[:-1], [True]]))
    odd = order[starts[:-1][np.diff(starts) % 2 == 1]]
    indptr = np.zeros(num_major + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(np.bincount(major[odd], minlength=num_major), dtype=np.int32)
    return indptr, np.ascontiguousarray(minor[odd], dtype=np.int32)


def _odd_entries(matrix: MatrixLike) -> tuple[tuple[int, int], np.ndarray, np.ndarray]:
    """Shape, rows and columns of the nonzero entries of a 0/1 matrix."""
    if isinstance(matrix, BinaryCSR):
        rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int32), np.diff(matrix.indptr))
        return matrix.shape, rows, matrix.indices
    if isinstance(matrix, BinaryCSC):
        columns = np.repeat(np.arange(matrix.shape[1], dtype=np.int32), np.diff(matrix.indptr))
        return matrix.shape, matrix.indices, columns
    if hasattr(matrix, "tocoo") and hasattr(matrix, "shape"):  # scipy.sparse
        coo = matrix.tocoo()
        data = np.asarray(coo.data)
        if data.size and not np.all((data == 0) | (data == 1)):
            raise ValueError("matrix entries must be 0 or 1")
        nonzero = data != 0
        shape = (int(coo.shape[0]), int(coo.shape[1]))
        return shape, coo.row[nonzero].astype(np.int32), coo.col[nonzero].astype(np.int32)
    dense = np.asarray(matrix)
    if dense.ndim != 2:
        raise ValueError("expected a 2D binary matrix")
    if dense.size and not np.all((dense == 0) | (dense == 1)):
        raise ValueError("matrix entries must be 0 or 1")
    rows, columns = np.nonzero(dense)
    shape = (int(dense.shape[0]), int(dense.shape[1]))
    return shape, rows.astype(np.int32), columns.astype(np.int32)
