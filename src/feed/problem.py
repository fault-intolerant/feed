"""The decoding problem: checks, observables, priors and DEM stabilizers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csc_array, csr_array

from feed import _core
from feed._typing import BitArray, FloatArray, MatrixLike
from feed.dem_stabilizers import Coverage, find_dem_stabilizers
from feed.sparse import as_scipy

if TYPE_CHECKING:
    import stim

# (detectors flipped, observables flipped)
Mechanism = tuple[frozenset[int], frozenset[int]]


@dataclass(frozen=True, eq=False)
class DecodingProblem:
    """Independent error mechanisms, the checks and observables they flip, and their priors.

    Attributes:
        checks: binary matrix, one row per check (detector) and one column per mechanism.
        observables: binary matrix, one row per logical observable.
        priors: probability of each mechanism, in (0, 1/2].
        dem_stabilizers: rows are DEM stabilizers, sets of mechanisms that flip no check and no
            observable. The greedy descent and the local entropy use these; having none is valid
            but costs accuracy.
    """

    checks: csc_array
    observables: csr_array
    priors: FloatArray
    dem_stabilizers: csr_array

    def __post_init__(self) -> None:
        # the kernels read the index lists as they are and need them ascending, without repeats
        for name in ("checks", "observables", "dem_stabilizers"):
            matrix = getattr(self, name)
            if not matrix.has_canonical_format:
                matrix = matrix.copy()
                matrix.sum_duplicates()
                if matrix.nnz and not np.all(matrix.data == 1):
                    raise ValueError("matrix entries must be 0 or 1")
                object.__setattr__(self, name, matrix)
        num_columns = self.num_mechanisms
        if self.observables.shape[1] != num_columns or self.dem_stabilizers.shape[1] != num_columns:
            raise ValueError("all matrices must have one column per mechanism")
        if self.priors.shape != (num_columns,):
            raise ValueError("there must be one prior per mechanism")
        if not np.all((self.priors > 0) & (self.priors <= 0.5)):
            raise ValueError("priors must lie in (0, 1/2]; drop impossible mechanisms")
        # the kernels take log((1 - p) / p), which must be finite
        with np.errstate(over="ignore"):
            finite = np.isfinite((1 - self.priors) / self.priors)
        if not np.all(finite):
            raise ValueError("priors below about 5.6e-309 are not supported; drop such mechanisms")
        for name, matrix in (("check", self.checks), ("observable", self.observables)):
            if _has_odd_entry(matrix @ self.dem_stabilizers.T):
                raise ValueError(f"a DEM stabilizer flips a {name}")

    # ---- construction ------------------------------------------------------------------------

    @classmethod
    def from_matrices(
        cls,
        checks: MatrixLike,
        observables: MatrixLike,
        priors: ArrayLike,
        dem_stabilizers: MatrixLike | None = None,
    ) -> DecodingProblem:
        """Build a problem from 0/1 matrices; a scalar prior applies to every column.

        The matrices may be dense, `scipy.sparse`, or `BinaryCSR` / `BinaryCSC` of
        :mod:`feed.sparse`.
        """
        checks = csc_array(_binary(checks))
        checks.sort_indices()
        num_columns = checks.shape[1]
        if dem_stabilizers is None:
            dem_stabilizers = csr_array((0, num_columns), dtype=np.uint8)
        return cls(
            checks=checks,
            observables=_binary(observables),
            priors=np.broadcast_to(np.asarray(priors, dtype=np.float64), (num_columns,)).copy(),
            dem_stabilizers=_binary(dem_stabilizers),
        )

    @classmethod
    def from_mechanisms(
        cls, mechanisms: dict[Mechanism, float], num_checks: int, num_observables: int
    ) -> DecodingProblem:
        """Build a problem from {(checks, observables): probability}, in a canonical order."""
        ordered = sorted(mechanisms, key=lambda m: (sorted(m[0]), sorted(m[1])))
        return cls.from_matrices(
            checks=_matrix_from_columns([sorted(m[0]) for m in ordered], num_checks),
            observables=_matrix_from_columns([sorted(m[1]) for m in ordered], num_observables),
            priors=[mechanisms[m] for m in ordered],
        )

    @classmethod
    def from_dem(cls, dem: stim.DetectorErrorModel) -> DecodingProblem:
        """Build a problem from a stim detector error model, merging equivalent mechanisms."""
        mechanisms: dict[Mechanism, float] = {}
        for instruction in dem.flattened():
            if instruction.type != "error":
                continue
            detectors: set[int] = set()
            observables: set[int] = set()
            for target in instruction.targets_copy():
                if target.is_relative_detector_id():
                    detectors ^= {target.val}
                elif target.is_logical_observable_id():
                    observables ^= {target.val}
            key = (frozenset(detectors), frozenset(observables))
            if key != (frozenset(), frozenset()):
                add_mechanism(mechanisms, key, instruction.args_copy()[0])
        return cls.from_mechanisms(
            {key: p for key, p in mechanisms.items() if p > 0},
            dem.num_detectors,
            dem.num_observables,
        )

    @classmethod
    def from_stim_circuit_text(
        cls, text: str, *, backend: Literal["auto", "stim", "numpy"] = "auto"
    ) -> DecodingProblem:
        """Build a problem from the text of a stim circuit.

        "stim" uses the detector error model of stim, "numpy" a built-in tracker of Pauli frames
        that needs no stim but only knows flat circuits with a few instructions (see
        :mod:`feed._pauli_tracker`); "auto" uses stim if it is installed. The two give
        the same mechanisms in the same order, but priors that can differ in the last digits.
        """
        if backend in ("auto", "stim"):
            try:
                import stim
            except ImportError:
                if backend == "stim":
                    raise
            else:
                return cls.from_dem(stim.Circuit(text).detector_error_model(flatten_loops=True))
        from feed._pauli_tracker import mechanisms_of_stim_text

        mechanisms, num_detectors, num_observables = mechanisms_of_stim_text(text)
        return cls.from_mechanisms(
            {key: p for key, p in mechanisms.items() if p > 0}, num_detectors, num_observables
        )

    @classmethod
    def from_stim_circuit_file(
        cls, path: str | PathLike[str], *, backend: Literal["auto", "stim", "numpy"] = "auto"
    ) -> DecodingProblem:
        """Build a problem from a .stim file, as :meth:`from_stim_circuit_text` does."""
        return cls.from_stim_circuit_text(Path(path).read_text(encoding="utf-8"), backend=backend)

    def with_dem_stabilizers(
        self, max_weight: int = 4, *, coverage: Coverage = "paired", minimal: bool = False
    ) -> DecodingProblem:
        """The same problem with the DEM stabilizers of weight 2 to `max_weight` (2, 3 or 4).

        See :func:`find_dem_stabilizers` for which ones. If no two mechanisms flip the same
        checks and observables, `coverage="complete"` gives every DEM stabilizer of weight 3 and 4;
        "paired" (the default) gives only those of weight 4 that split into two pairs of mechanisms
        sharing a check, and can miss some of weight 3 if there are several observables.
        """
        dem_stabilizers = find_dem_stabilizers(
            self.checks, self.observables, max_weight, coverage=coverage, minimal=minimal
        )
        return replace(self, dem_stabilizers=dem_stabilizers)

    def with_priors(self, priors: ArrayLike) -> DecodingProblem:
        """The same problem with other priors; a scalar applies to every mechanism."""
        values = np.broadcast_to(np.asarray(priors, dtype=np.float64), (self.num_mechanisms,))
        return replace(self, priors=values.copy())

    # ---- storage -----------------------------------------------------------------------------

    def save(self, path: str | PathLike[str]) -> None:
        """Write checks, observables and priors to an .npz file (not the DEM stabilizers)."""
        arrays: dict[str, Any] = {"priors": self.priors}
        for prefix, matrix in (("D", self.checks), ("O", csc_array(self.observables))):
            matrix.sort_indices()
            arrays[f"{prefix}_indices"] = matrix.indices
            arrays[f"{prefix}_indptr"] = matrix.indptr
            arrays[f"{prefix}_shape"] = matrix.shape
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | PathLike[str]) -> DecodingProblem:
        """Read a saved problem. Call with_dem_stabilizers before running FEED on it."""
        with np.load(path) as arrays:

            def matrix(prefix: str) -> csc_array:
                indices = arrays[f"{prefix}_indices"]
                return csc_array(
                    (np.ones(len(indices), np.uint8), indices, arrays[f"{prefix}_indptr"]),
                    shape=tuple(arrays[f"{prefix}_shape"]),
                )

            return cls.from_matrices(matrix("D"), matrix("O"), arrays["priors"])

    # ---- use ---------------------------------------------------------------------------------

    @property
    def num_checks(self) -> int:
        """Number of detector bits in each syndrome."""
        return int(self.checks.shape[0])

    @property
    def num_mechanisms(self) -> int:
        """Number of independent fault mechanisms in a correction vector."""
        return int(self.checks.shape[1])

    @property
    def num_observables(self) -> int:
        """Number of logical flip bits in a prediction."""
        return int(self.observables.shape[0])

    @property
    def num_dem_stabilizers(self) -> int:
        """Number of DEM stabilizers in the problem."""
        return int(self.dem_stabilizers.shape[0])

    @property
    def weights(self) -> FloatArray:
        """Log-likelihood ratios log((1 - p) / p) of the mechanisms."""
        return np.log((1 - self.priors) / self.priors)

    def sample_error(self, rng: np.random.Generator) -> BitArray:
        """Sample one binary configuration from the independent mechanism priors."""
        return (rng.random(self.num_mechanisms) < self.priors).astype(np.uint8)

    def syndrome_of(self, error: BitArray) -> BitArray:
        """Compute D e over GF(2) for a binary fault configuration e."""
        return _parity(self.checks @ error.astype(np.int64))

    def observables_of(self, error: BitArray) -> BitArray:
        """Compute O e over GF(2) in logical observable order."""
        return _parity(self.observables @ error.astype(np.int64))

    def logical_class(self, error: BitArray) -> int:
        """The observables flipped by an error, packed into an integer (bit k: observable k)."""
        bits = np.packbits(self.observables_of(np.asarray(error)), bitorder="little")
        return int.from_bytes(bits.tobytes(), "little")

    def logical_classes_of_supports(self, supports: Sequence[ArrayLike]) -> tuple[int, ...]:
        """:meth:`logical_class` for errors given by their supports (mechanisms flipped, no repeats)."""
        if not supports:
            return ()
        lengths = [len(np.asarray(support)) for support in supports]
        columns = np.concatenate([np.asarray(support, dtype=np.int64) for support in supports])
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        words = csr_array(
            (np.ones(len(columns), np.int64), columns, offsets),
            shape=(len(supports), self.num_mechanisms),
        )
        flipped = _parity((words @ self._observables_by_mechanism).toarray())
        packed = np.packbits(flipped, axis=1, bitorder="little")
        return tuple(int.from_bytes(row.tobytes(), "little") for row in packed)

    @cached_property
    def _observables_by_mechanism(self) -> csr_array:
        """The transposed observable matrix with 64-bit entries, for logical_classes_of_supports()."""
        return csr_array(self.observables.T.astype(np.int64))

    def __getstate__(self) -> dict[str, Any]:
        # caches are rebuilt on demand rather than pickled
        state = dict(self.__dict__)
        state.pop("_observables_by_mechanism", None)
        return state

    def is_logical_failure(self, error: BitArray, correction: BitArray) -> bool:
        """Return whether the residual error flips any logical observable.

        This assumes matching syndromes. Check syndrome_of separately when
        validating a correction from an external decoder.
        """
        return bool(self.observables_of(error ^ correction).any())

    def to_core(self) -> _core.Problem:
        """The native representation used by the kernels."""
        return _core.Problem(
            num_rows=self.num_checks,
            column_offsets=self.checks.indptr,
            column_rows=self.checks.indices,
            observable_offsets=self.observables.indptr,
            observable_columns=self.observables.indices,
            move_offsets=self.dem_stabilizers.indptr,
            move_columns=self.dem_stabilizers.indices,
            priors=self.priors,
        )


def add_mechanism(mechanisms: dict[Mechanism, float], key: Mechanism, probability: float) -> None:
    """Merge an independent mechanism: the pair acts iff exactly one of the two occurs."""
    known = mechanisms.get(key, 0.0)
    mechanisms[key] = known + probability - 2 * known * probability


def _binary(matrix: MatrixLike) -> csr_array:
    """CSR copy with sorted indices, int32 offsets and entries in {0, 1}."""
    result = csr_array(as_scipy(matrix), copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    if result.nnz and not np.all(result.data == 1):
        raise ValueError("matrix entries must be 0 or 1")
    return result.astype(np.uint8)


def _matrix_from_columns(columns: list[list[int]], num_rows: int) -> csc_array:
    offsets = np.cumsum([0] + [len(column) for column in columns])
    indices = np.array([row for column in columns for row in column], dtype=np.int32)
    return csc_array(
        (np.ones(len(indices), np.uint8), indices, offsets), shape=(num_rows, len(columns))
    )


def _parity(counts: np.ndarray) -> BitArray:
    return (counts % 2).astype(np.uint8)


def _has_odd_entry(matrix: Any) -> bool:
    # entries are sums of 8-bit integers: wrapping modulo 256 does not change their parity
    return bool((matrix.data % 2).any())
