"""Recombination of two candidates: the child takes the cheaper side of every fragment."""

import numpy as np
import pytest

from feed import DecodingProblem
from feed.config import FreeEnergyConfig
from feed.free_energy import FreeEnergyEstimator


# The columns of a pass are numbered; up to 2048 of them have bitmaps of a fixed width.
@pytest.mark.parametrize("groups", [1, 2, 9, 50, 85, 120, 340, 700])
def test_child_of_two_candidates(groups):
    rng = np.random.default_rng(groups)
    size = 3  # positions of a group; each has two columns that flip the same checks
    n = groups * size
    checks = np.zeros((n + groups, 2 * n), np.uint8)
    for i in range(n):
        checks[[i, n + i // size], 2 * i] = 1
        checks[[i, n + i // size], 2 * i + 1] = 1
    observables = np.zeros((1, 2 * n), np.uint8)
    observables[0, 0] = 1
    priors = rng.uniform(0.001, 0.2, 2 * n)
    problem = DecodingProblem.from_matrices(checks, observables, priors)
    # The candidates differ everywhere. A group is one fragment, through its common check.
    side = rng.integers(0, 2, n)
    first, second = 2 * np.arange(n) + side, 2 * np.arange(n) + 1 - side
    weights = np.log((1 - priors) / priors)
    cost = np.stack([weights[first], weights[second]]).reshape(2, groups, size).sum(axis=2)
    take = np.repeat(np.argmin(cost, axis=0), size)
    expected = np.where(take == 0, first, second)

    estimator = FreeEnergyEstimator(problem, FreeEnergyConfig(margin_gate=0.0))
    result = estimator.estimate_supports([first.tolist(), second.tolist()])
    assert np.array_equal(np.flatnonzero(result.correction), expected)
    assert result.recombination_children == (0 < np.count_nonzero(take) < n)
