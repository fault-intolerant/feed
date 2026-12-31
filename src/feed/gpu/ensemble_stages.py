"""What the stages of the ensemble agree on (ensemble.py).

As in stages.py, a lane is one BP run of one shot and does not depend on the other lanes of a call. New here: the rows of
the reliabilities and hard decisions are given by the caller, as a failed run may wait for its search, and BP keeps
the last posteriors of the chains of a shot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Protocol

import numpy as np
from scipy.sparse import csc_array, csr_array

from feed import DecodingProblem
from feed.candidate_generators.ensemble import EnsembleConfig

from .arrays import ProblemArrays
from .stages import BPBatch, OSDBatch, UnsupportedProblem


class UnitRows:
    """Checks with a single column fix its value. This removes them, their columns, and what becomes fixed after them
    from the matrix that BP sees, as UnitRows in cpp/lane_bp.cpp."""

    def __init__(self, problem: DecodingProblem) -> None:
        m, n = problem.num_checks, problem.num_mechanisms
        rows, columns = csr_array(problem.checks), csc_array(problem.checks)
        of_row = np.split(rows.indices, rows.indptr[1:-1])
        of_column = np.split(columns.indices, columns.indptr[1:-1])
        remaining = np.diff(rows.indptr)
        ready = np.flatnonzero(remaining == 1).tolist()
        value: dict[int, set[int]] = {}  # of a fixed column: the sum of these checks
        rest = {}  # what is left of a check: the sum of these

        def left(r: int) -> set[int]:
            return rest.setdefault(r, {r})

        for r in ready:  # which grows
            if remaining[r] != 1:
                continue
            column = next(int(c) for c in of_row[r] if int(c) not in value)
            value[column] = set(left(r))
            for row in of_column[column].tolist():
                rest[row] = left(row) ^ value[column]
                remaining[row] -= 1
                if remaining[row] == 1:
                    ready.append(row)
        self.fixed = np.array(sorted(value), np.int32)
        self.columns = np.setdiff1d(np.arange(n), self.fixed).astype(np.int32)
        self.rows = np.flatnonzero(remaining > 0).astype(np.int32)
        others = [r for r in np.flatnonzero(remaining == 0).tolist() if left(r)]
        self.checks = rows[self.rows][:, self.columns]
        self.kept = _sums([left(r) for r in self.rows.tolist()] + [value[c] for c in self.fixed.tolist()], m)
        self.must_vanish = _sums([left(r) for r in others], m)
        self.changes_nothing = not len(self.fixed) and len(self.rows) == m

    def reduce(self, syndromes: np.ndarray) -> np.ndarray:
        """uint8 [S, checks left + fixed columns]: the syndromes of the checks that are left, and the values of the fixed
        columns. Raises ValueError if no error has one of the syndromes."""
        if self.changes_nothing:
            return syndromes
        if (syndromes.astype(np.int32) @ self.must_vanish & 1).any():
            raise ValueError("no error has this syndrome")
        return np.ascontiguousarray(syndromes.astype(np.int32) @ self.kept & 1).astype(np.uint8, order="C")


def _sums(sets: list[set[int]], size: int) -> csc_array:
    """A matrix with a column for each set."""
    lengths = [len(x) for x in sets]
    index = np.array([i for x in sets for i in sorted(x)], np.int32)
    return csc_array((np.ones(len(index), np.int32), index, np.cumsum([0, *lengths])), shape=(size, len(sets)))


@dataclass(frozen=True)
class EnsemblePlan:
    """What the runs of a shot do. The stages get the problem without the checks that no column has, as `touched`."""

    problem: DecodingProblem
    config: EnsembleConfig  # with a number for every setting that the problem decides
    factors: np.ndarray | None = field(default=None, compare=False)
    """float32 [runs, n]: every shot comes with weights of its own, and run r multiplies them by factors[r]."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "config", self.config.resolved(self.problem))

    @cached_property
    def parts(self) -> np.ndarray:
        """The checks that have a column, int64 [parts, 2]: from the first of a part to before the second."""
        has = np.diff(csr_array(self.problem.checks).indptr) > 0
        return np.flatnonzero(np.diff(has, prepend=False, append=False)).reshape(-1, 2).astype(np.int64)

    @cached_property
    def touched(self) -> DecodingProblem:
        p, rows = self.problem, np.concatenate([np.arange(0), *(np.arange(*part) for part in self.parts)])
        return p if len(rows) == p.num_checks else DecodingProblem.from_matrices(
            csr_array(p.checks)[rows], p.observables, p.priors, p.dem_stabilizers)

    @cached_property
    def arrays(self) -> ProblemArrays:
        return ProblemArrays.from_problem(self.touched)

    @cached_property
    def unit_rows(self) -> UnitRows:
        return UnitRows(self.touched)

    @cached_property
    def reduced(self) -> ProblemArrays:
        """The problem that BP sees. key and label are those of the whole problem."""
        columns, a = self.unit_rows.columns, self.arrays
        if not len(columns) or not len(self.unit_rows.rows):
            raise UnsupportedProblem("the checks fix all columns")
        part = DecodingProblem.from_matrices(self.unit_rows.checks, csr_array((1, len(columns)), dtype=np.uint8),
                                             self.problem.priors[columns])
        found = ProblemArrays.from_problem(part)
        return ProblemArrays(**{**vars(found), "label": a.label[columns], "key": a.key[columns]})

    @cached_property
    def tables(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Weights, or the factors of those of a shot, and memory strengths of the runs, float32 [runs, columns that
        BP sees]."""
        weights, gammas = self.config.tables(self.problem) if self.factors is None else (self.factors, None)
        columns = self.unit_rows.columns
        return tuple(None if x is None else np.ascontiguousarray(x[:, columns])  # type: ignore[return-value]
                     for x in (weights, gammas))

    @property
    def pair_columns(self) -> int:
        return round(self.config.pair_ratio * self.problem.num_checks)

    @property
    def single_columns(self) -> int | None:
        ratio = self.config.single_ratio
        return None if ratio is None else round(ratio * self.problem.num_checks)


@dataclass
class RunBatch:
    """Results of L lanes; hard decisions and reliabilities are in the rows that the caller chose."""

    iterations: np.ndarray  # int32 [L], negative if the run did not converge
    residual: np.ndarray  # int32 [L], checks that the hard decision violates
    hash: np.ndarray  # uint64 [L], of a converged run: equal ones of a shot have the same hard decision


class EnsembleBP(Protocol):
    def reduce(self, syndromes: Any) -> Any:
        """UnitRows.reduce of syndromes on the device."""
        ...

    def reserve(self, shots: int, rows: int) -> None:
        """Room for the chains of so many shots, and for so many rows of results, which it may forget."""
        ...

    def run(self, syndromes: Any, shot: np.ndarray, run: np.ndarray, patience: np.ndarray, row: np.ndarray) -> RunBatch:
        """syndromes: uint8 [S, m + fixed] of UnitRows.reduce, (device). Lane i does the run run[i] of shot[i], after
        the run before in its chain was the last one of the chain at shot[i]. row[i]: where its results go."""
        ...

    def results(self) -> BPBatch:
        """hard, of the rows of converged runs, and reliability, of the others (device)."""
        ...


class EnsembleOSD(Protocol):
    def run(self, syndromes: Any, shot: np.ndarray, bp: BPBatch, row: np.ndarray, lower: np.ndarray) -> OSDBatch:
        """Lane i lowers the hard decision in row[i] if lower[i], else it searches shot[i] with the reliability in
        row[i]."""
        ...
