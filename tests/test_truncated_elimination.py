"""The search when the elimination stops early: informative LLRs and few single and paired columns."""

import numpy as np
import pytest
from test_osd import _cheapest_words, osd_search

from feed import DecodingProblem, _core
from feed.config import SearchSettings

# (pair_columns, single_columns): with both set, the elimination may stop once it has so many
# free columns and the syndrome is solved
SETTINGS = ((0, 0), (0, 1), (1, 0), (2, 3), (5, 0), (3, 9), (7, 20), (12, 12))


def _graph_like(rng, m):
    """Columns with one or two rows among neighbours, with repeats: the first dependent columns
    come long before the rank is reached, as in a detector error model."""
    n = 4 * m
    checks = np.zeros((m, n), np.uint8)
    for j in range(n):
        r = int(rng.integers(m))
        checks[r, j] = 1
        if rng.random() < 0.8:
            checks[(r + int(rng.integers(1, 4))) % m, j] = 1
    checks[:, n - 1] = checks[:, 0]  # a repeated column
    checks[m - 1] = checks[0] ^ checks[1]  # a dependent row
    return checks


def _informative_llrs(rng, weights, error, ties):
    """Negative on the error and positive elsewhere, so that the syndrome is solved early."""
    llrs = np.abs(weights) * rng.uniform(0.5, 2.0, len(weights))
    llrs[error.astype(bool)] *= -1
    return np.round(llrs) if ties else llrs


@pytest.mark.parametrize("trial", range(8))
def test_the_shortlist_when_the_elimination_stops_early(trial):
    rng = np.random.default_rng(900 + trial)
    m = int(rng.integers(12, 80))
    checks = _graph_like(rng, m)
    n = checks.shape[1]
    priors = np.full(n, 0.05) if trial % 3 == 0 else rng.uniform(0.001, 0.3, n)
    problem = DecodingProblem.from_matrices(
        checks, (rng.random((2, n)) < 0.3).astype(np.uint8), priors
    )
    weights = np.array([round(float(x) * 2**20) for x in np.log((1 - priors) / priors)])
    for pair_columns, single_columns in SETTINGS:
        settings = SearchSettings(
            pair_columns=pair_columns,
            single_columns=single_columns,
            shortlist=9,
            keep_raw_supports=True,
        )
        native = _core.OsdSearch(problem.to_core(), settings.to_core())
        for call in range(4):
            error = (rng.random(n) < 2.0 / n).astype(np.uint8)
            if call == 3:
                error[:] = 0  # the zero syndrome: solved before the first column
            syndrome = (checks @ error % 2).astype(np.uint8)
            llrs = _informative_llrs(rng, weights, error, ties=trial % 2 == 1)
            found = [list(map(int, c.raw_support)) for c in native.search_shortlist(syndrome, llrs)]
            assert found == _cheapest_words(
                checks, weights, syndrome, llrs, pair_columns, single_columns, 9
            )


@pytest.mark.parametrize("trial", range(6))
def test_an_early_stop_with_many_columns_and_float_llrs(trial):
    # With LLRs that are floats and far more columns than the scan is expected to read, only the
    # likeliest columns are sorted before the scan, and the others when the scan gets to them. The
    # shortlist must be that of a complete sort.
    rng = np.random.default_rng(970 + trial)
    m = int(rng.integers(130, 180))
    checks = _graph_like(rng, m)
    n = checks.shape[1]
    priors = np.full(n, 0.05) if trial % 3 == 0 else rng.uniform(0.001, 0.3, n)
    problem = DecodingProblem.from_matrices(
        checks, (rng.random((2, n)) < 0.3).astype(np.uint8), priors
    )
    weights = np.array([round(float(x) * 2**20) for x in np.log((1 - priors) / priors)])
    passed_the_sorted_columns = 0
    for pair_columns, single_columns in ((0, 0), (3, 9), (12, 40)):
        settings = SearchSettings(
            pair_columns=pair_columns,
            single_columns=single_columns,
            shortlist=9,
            keep_raw_supports=True,
        )
        native = _core.OsdSearch(problem.to_core(), settings.to_core())
        for call in range(6):
            error = (rng.random(n) < 2.0 / n).astype(np.uint8)
            syndrome = (checks @ error % 2).astype(np.uint8)
            llrs = _informative_llrs(rng, weights, error, ties=call % 2 == 1)
            if call >= 3 and syndrome.any():
                # every column of one row of the syndrome comes last: it is solved late
                row = int(rng.choice(np.flatnonzero(syndrome)))
                llrs[checks[row].astype(bool)] = llrs.max() + rng.uniform(
                    1, 9, int(checks[row].sum())
                )
                passed_the_sorted_columns += 1
            llrs = llrs.astype(np.float32).astype(np.float64)
            found = [list(map(int, c.raw_support)) for c in native.search_shortlist(syndrome, llrs)]
            assert found == _cheapest_words(
                checks, weights, syndrome, llrs, pair_columns, single_columns, 9
            )
    assert passed_the_sorted_columns > 0


def test_a_syndrome_without_a_solution_with_few_columns(rng):
    checks = _graph_like(rng, 30)
    checks[29] = checks[3]  # rows 3 and 29 always agree
    n = checks.shape[1]
    problem = DecodingProblem.from_matrices(checks, np.zeros((1, n)), rng.uniform(0.02, 0.3, n))
    search = osd_search(problem, pair_columns=2, single_columns=3)
    error = (rng.random(n) < 0.05).astype(np.uint8)
    syndrome = problem.syndrome_of(error)
    llrs = rng.normal(size=n)
    before = search.search_shortlist(syndrome, llrs)
    bad = syndrome.copy()
    bad[29] ^= 1
    with pytest.raises(ValueError, match="no error has this syndrome"):
        search.search_shortlist(bad, llrs)
    after = search.search_shortlist(syndrome, llrs)
    assert [(c.support.tolist(), c.cost) for c in after] == [
        (c.support.tolist(), c.cost) for c in before
    ]
