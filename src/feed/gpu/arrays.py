"""Flat host arrays of a decoding problem, the common source of every device layout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_array, csr_array

from feed import DecodingProblem

COST_UNIT = 1 << 20  # one unit of log-likelihood in fixed-point costs (cpp/cost_units.hpp)


@dataclass(frozen=True)
class ProblemArrays:
    """Sizes, sparse matrices as (offsets, indices) pairs, and per-column data.

    m checks, n mechanisms (columns), k observables. Indices are sorted within every line.
    cost is the integer weight that OSD, the greedy descent and the estimator use: exact, so
    that sums do not depend on their order. label: see observable_labels.
    key: fixed random words; the hash of a configuration is the XOR of the keys of its columns, so a
    change of the configuration changes the hash by the keys of the changed columns.
    """

    m: int
    n: int
    k: int
    check_offsets: np.ndarray  # int32 [m + 1]
    check_columns: np.ndarray  # int32 [edges], mechanisms of each check
    column_offsets: np.ndarray  # int32 [n + 1]
    column_checks: np.ndarray  # int32 [edges], checks of each mechanism
    move_offsets: np.ndarray  # int32 [moves + 1], DEM stabilizers in problem order
    move_columns: np.ndarray  # int32
    column_move_offsets: np.ndarray  # int32 [n + 1], the transpose of the moves
    column_moves: np.ndarray  # int32
    prior: np.ndarray  # float64 [n]
    cost: np.ndarray  # int64 [n]
    label: np.ndarray  # uint64 [n], of the observables that a mechanism flips
    key: np.ndarray  # uint64 [n]

    @classmethod
    def from_problem(cls, problem: DecodingProblem) -> ProblemArrays:
        checks, columns = _lines(csr_array(problem.checks)), _lines(csc_array(problem.checks))
        moves = _lines(csr_array(problem.dem_stabilizers))
        column_moves = _lines(csc_array(problem.dem_stabilizers))
        label = np.zeros(problem.num_mechanisms, np.uint64)
        observables = csr_array(problem.observables)
        for i, own in enumerate(observable_labels(problem.num_observables)):
            label[observables.indices[observables.indptr[i] : observables.indptr[i + 1]]] ^= own
        # llround of the native code: half away from zero, and weights are nonnegative
        cost = np.floor(problem.weights * COST_UNIT + 0.5).astype(np.int64)
        return cls(
            problem.num_checks,
            problem.num_mechanisms,
            problem.num_observables,
            *checks,
            *columns,
            *moves,
            *column_moves,
            problem.priors.copy(),
            cost,
            label,
            np.random.default_rng(20261222).integers(
                0, 1 << 64, problem.num_mechanisms, np.uint64, endpoint=False
            ),
        )

    @property
    def num_moves(self) -> int:
        return len(self.move_offsets) - 1

    @property
    def words(self) -> int:
        """32-bit words of a bit-packed configuration."""
        return (self.n + 31) // 32


def observable_labels(count: int) -> np.ndarray:
    """The contribution of each observable to a label, uint64 [count], as in cpp/osd_search.hpp.

    The label of a word is the XOR over the observables it flips. Up to 64 observables it is the observables
    themselves, observable i in bit i. Each further one has a fixed pseudorandom vector, so two different classes
    share a label with probability 2^-64.
    """
    z = np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)  # splitmix64
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    exact = min(count, 64)
    z[:exact] = np.uint64(1) << np.arange(exact, dtype=np.uint64)
    return z


def class_labels(flips: np.ndarray) -> np.ndarray:
    """The labels of 0/1 rows of observables, uint64 [rows]."""
    own = observable_labels(flips.shape[1])
    out = np.zeros(len(flips), np.uint64)
    for i in range(flips.shape[1]):
        out[flips[:, i] != 0] ^= own[i]
    return out


def _lines(matrix: csr_array | csc_array) -> tuple[np.ndarray, np.ndarray]:
    matrix.sort_indices()
    return matrix.indptr.astype(np.int32), matrix.indices.astype(np.int32)


def pack_bits(words: np.ndarray) -> np.ndarray:
    """Dense 0/1 rows to uint32 rows, column j in bit j % 32 of word j // 32."""
    padded = np.zeros((*words.shape[:-1], -(-words.shape[-1] // 32) * 32), np.uint8)
    padded[..., : words.shape[-1]] = words
    return np.ascontiguousarray(np.packbits(padded, axis=-1, bitorder="little")).view("<u4")


def unpack_bits(packed: np.ndarray, n: int) -> np.ndarray:
    """The inverse of pack_bits."""
    raw = np.ascontiguousarray(packed).view(np.uint8)
    return np.unpackbits(raw, axis=-1, bitorder="little")[..., :n]
