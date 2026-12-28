"""Test cases and reproducible samples: Z memories of the BB codes, the problems of the paper, and
other codes, to see that nothing depends on the BB ones.

Block b of a case is BLOCK shots drawn from the merged mechanisms with the NumPy seed
(SEED_ROOT, case key, b). These streams are separate from the Stim seeds of the paper's
evaluation, so nothing here reuses or tunes on an evaluation sample.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import stim
from scipy.sparse import csr_array, eye_array, hstack, kron

from feed import DecodingProblem
from feed.codes import BIVARIATE_BICYCLE_CODES, MemoryNoise, memory_circuit, memory_problems
from feed.codes.gf2 import independent_modulo, nullspace
from feed.gpu.arrays import class_labels

BLOCK = 1024
SEED_ROOT = 20261222


@dataclass(frozen=True)
class Case:
    """A code with its number of noisy rounds, and the noise."""

    family: str
    p: float

    _CODES = {"bb72": ("[[72,12,6]]", 6), "bb144": ("[[144,12,12]]", 12), "bb288": ("[[288,12,18]]", 18),
              "bb72full": ("[[72,12,6]]", 6),  # both types of checks together
              # rotated surface codes with circuit noise from Stim, all detectors, d rounds
              **{f"surface{d}": (d, d) for d in (3, 5, 7, 9, 17)},
              "color7": (7, 7),  # color code (6.6.6), from Stim as well
              # repeated measurements without a circuit; kasai has 580 observables and no DEM stabilizers
              "hgp": ("[[400,16,6]]", 6), "kasai": ("[[1152,580]]", 8)}

    @property
    def name(self) -> str:
        return f"{self.family}:{self.p!r}"

    def problem(self) -> DecodingProblem:
        return _problem(self)


@lru_cache(maxsize=4)
def _problem(case: Case) -> DecodingProblem:
    code, rounds = Case._CODES[case.family]
    if case.family.startswith("surface"):
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=code, rounds=rounds,
            after_clifford_depolarization=case.p, before_round_data_depolarization=case.p,
            before_measure_flip_probability=case.p, after_reset_flip_probability=case.p,
        )
        return DecodingProblem.from_dem(circuit.detector_error_model()).with_dem_stabilizers()
    if case.family.startswith("color"):
        circuit = stim.Circuit.generated(
            "color_code:memory_xyz", distance=code, rounds=rounds,
            after_clifford_depolarization=case.p, before_round_data_depolarization=case.p,
            before_measure_flip_probability=case.p, after_reset_flip_probability=case.p,
        )
        return DecodingProblem.from_dem(circuit.detector_error_model()).with_dem_stabilizers()
    if case.family in ("hgp", "kasai"):
        hx, hz = _hypergraph_product() if case.family == "hgp" else _kasai()
        return repeated_measurements(hx, hz, rounds, case.p).with_dem_stabilizers()
    if case.family.endswith("full"):
        circuit = memory_circuit(BIVARIATE_BICYCLE_CODES[code], rounds, MemoryNoise(case.p))
        return DecodingProblem.from_dem(circuit.detector_error_model()).with_dem_stabilizers()
    problems = memory_problems(BIVARIATE_BICYCLE_CODES[code], rounds, MemoryNoise(case.p))
    return problems["Z"].with_dem_stabilizers()


def repeated_measurements(hx: np.ndarray, hz: np.ndarray, rounds: int, p: float) -> DecodingProblem:
    """The X errors of a CSS code: in every round each qubit is depolarized with probability p and each check
    is read wrongly with probability 4p/3; then one perfect round. Detectors are changes of the checks."""
    logicals = np.asarray(independent_modulo(hz, nullspace(hx)), np.uint8)
    checks, qubits = hz.shape
    data = np.zeros((rounds + 1, rounds), np.uint8)
    data[np.arange(rounds), np.arange(rounds)] = 1
    change = data.copy()
    change[np.arange(1, rounds + 1), np.arange(rounds)] = 1
    detectors = hstack([kron(csr_array(data), csr_array(hz)), kron(csr_array(change), eye_array(checks))])
    flips = hstack([kron(np.ones((1, rounds), np.uint8), csr_array(logicals)),
                    csr_array((len(logicals), rounds * checks), dtype=np.uint8)])
    priors = np.repeat([2 * p / 3, 4 * p / 3], [rounds * qubits, rounds * checks])
    return DecodingProblem.from_matrices(csr_array(detectors), csr_array(flips), priors)


def _hypergraph_product() -> tuple[np.ndarray, np.ndarray]:
    """X and Z checks from a random matrix with 3 ones per column and 4 per row, of distance 6."""
    m, n = 12, 16
    rng = np.random.default_rng(5)
    while True:
        ones = rng.permutation(np.repeat(np.arange(m), 3 * n // m)).reshape(n, 3)
        if all(len(set(row)) == 3 for row in ones):
            break
    h = np.zeros((m, n), np.uint8)
    h[ones, np.arange(n)[:, None]] = 1
    one = lambda size: np.eye(size, dtype=np.uint8)  # noqa: E731
    return np.hstack([np.kron(h, one(n)), np.kron(one(m), h.T)]), np.hstack([np.kron(one(n), h), np.kron(h.T, one(m))])


def _kasai() -> tuple[np.ndarray, np.ndarray]:
    """The [[1152,580]] code of arXiv 2604.16209, Table A1 (P = 96), from affine permutations x -> a x + b."""
    size = 96

    def permutation(a: int, b: int) -> np.ndarray:
        x = np.arange(size)
        matrix = np.zeros((size, size), np.uint8)
        matrix[x, (a * x + b) % size] = 1
        return matrix

    f = [permutation(*x) for x in ((5, 41), (85, 77), (73, 66), (1, 0), (1, 72), (37, 9))]
    g = [permutation(*x) for x in ((61, 15), (1, 24), (89, 62), (25, 22), (85, 93), (25, 78))]
    hx = np.block([[y[(j - r) % 6] for y in (f, g) for j in range(6)] for r in range(3)])
    hz = np.block([[y[(r - j) % 6].T for y in (g, f) for j in range(6)] for r in range(3)])
    return hx, hz


def sample_block(case: Case, block: int, shots: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Syndromes uint8 [shots, m] and the labels of the true observables, uint64 [shots]: the first shots of a block."""
    if not 0 < shots <= BLOCK:
        raise ValueError(f"a block has {BLOCK} shots")
    problem = case.problem()
    rng = np.random.default_rng([SEED_ROOT, zlib.crc32(case.name.encode()), block])
    # Per mechanism, the number of shots it hits is binomial and the shots are a uniform subset.
    hits = rng.binomial(BLOCK, problem.priors)
    column = np.repeat(np.arange(problem.num_mechanisms), hits)
    shot = rng.integers(BLOCK, size=len(column))
    while True:  # redraw the whole subset of a mechanism with a repeat (rejection sampling)
        key = np.sort(column.astype(np.int64) * BLOCK + shot)
        repeated = np.unique(key[1:][key[1:] == key[:-1]] // BLOCK)
        if not len(repeated):
            break
        redo = np.isin(column, repeated)
        shot[redo] = rng.integers(BLOCK, size=int(redo.sum()))
    keep = shot < shots
    errors = csr_array(
        (np.ones(int(keep.sum()), np.int32), (shot[keep], column[keep])),
        shape=(shots, problem.num_mechanisms),
    )
    syndromes = ((errors @ problem.checks.T.astype(np.int32)).toarray() % 2).astype(np.uint8)
    flips = (errors @ problem.observables.T.astype(np.int32)).toarray() % 2
    return np.ascontiguousarray(syndromes), class_labels(flips)
