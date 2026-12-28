"""Logical errors with few faults, found by the decoder itself."""

from collections.abc import Iterator
from weakref import WeakKeyDictionary

import numpy as np
from scipy.sparse import csc_array, csr_array, vstack

from .._typing import BitArray
from ..problem import DecodingProblem

# Observables tried one by one, and random sums of all of them tried after these.
_SINGLE_OBSERVABLES = 8
_RANDOM_SUMS = 8
_SEED = 20260724
# For each problem, by the limit: whether a logical error of so few faults was found.
_known: WeakKeyDictionary[DecodingProblem, dict[int, bool]] = WeakKeyDictionary()


def has_light_logical_error(problem: DecodingProblem, max_faults: int) -> bool:
    """Whether a logical error of at most max_faults faults is found. The answer is kept."""
    known = _known.setdefault(problem, {})
    if max_faults not in known:
        error = light_logical_error(problem, max_faults)
        known[max_faults] = error is not None and num_faults(problem, error) <= max_faults
    return known[max_faults]


def num_faults(problem: DecodingProblem, error: BitArray) -> int:
    """The mechanisms of an error, without those of probability 1/2, which cost no energy."""
    return int(np.count_nonzero(error[problem.priors < 0.5]))


def light_logical_error(problem: DecodingProblem, enough: int = 0) -> BitArray | None:
    """A logical error with few faults: no check is flipped, but some observable is.

    An observable joins the checks as one more row, and the decoder gets the syndrome that violates
    only this row. All mechanisms count alike, whatever their probability, except those of
    probability 1/2. This is done for the first observables and, if there are more, for some random
    sums of all of them. The lightest error found is returned, or the first with at most `enough`
    faults. It is not always the lightest that exists. None if there is no logical error.
    """
    from .ensemble import EnsembleConfig, EnsembleGenerator

    # with votes_after_convergence=None the settings would need the answer of this search
    config = EnsembleConfig(max_runs=32, idle_runs=16, votes_after_convergence=4)
    observables = problem.observables
    priors = np.where(problem.priors < 0.5, 0.001, 0.5)
    no_stabilizers = csr_array((0, problem.num_mechanisms), dtype=np.uint8)
    syndrome = np.zeros(problem.num_checks + 1, np.uint8)
    syndrome[-1] = 1
    best = None
    for row in _tried_rows(observables):
        checks = csc_array(vstack([problem.checks, row]))
        extended = DecodingProblem(checks, observables, priors, no_stabilizers)
        try:
            pool = EnsembleGenerator(extended, config).generate(syndrome)
        except ValueError:  # no error flips this observable and no check
            continue
        for error in pool.dense(problem.num_mechanisms):
            if best is None or num_faults(problem, error) < num_faults(problem, best):
                best = error
        if best is not None and num_faults(problem, best) <= enough:
            break
    return best


def _tried_rows(observables: csr_array) -> Iterator[csr_array]:
    """The first observables and, if these are not all, random sums of all of them, as rows."""
    count = observables.shape[0]
    for k in range(min(count, _SINGLE_OBSERVABLES)):
        yield observables[[k], :]
    if count > _SINGLE_OBSERVABLES:
        chosen = np.random.default_rng(_SEED).integers(0, 2, (_RANDOM_SUMS, count))
        yield from (csr_array(row[None]) for row in (chosen @ observables % 2).astype(np.uint8))
