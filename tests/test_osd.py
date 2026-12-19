"""The ordered-statistics search against brute force and the definitions of its scores."""

from itertools import combinations

import numpy as np
import pytest
from conftest import sample_syndromes

from feed.codes import gf2
from feed.config import SearchSettings
from feed.osd import OSDSearch

COST_UNIT = 2**20  # fixed-point resolution of the costs


def rounded_weights(problem):
    return np.rint(problem.weights * COST_UNIT) / COST_UNIT


def brute_force_order_2(problem, syndrome, llrs, pair_columns=None):
    """Cheapest solution with at most one free column flipped, or two of the first
    `pair_columns` free columns (all if None)."""
    checks = problem.checks.toarray().astype(np.uint8)
    order = np.argsort(llrs, kind="stable")
    reduced, pivots = gf2.row_reduce(np.hstack([checks[:, order], syndrome[:, None]]))
    pivot_columns = order[pivots]
    pivot_set = set(pivots)
    free = [i for i in range(len(order)) if i not in pivot_set]
    paired = free if pair_columns is None else free[:pair_columns]
    weights = rounded_weights(problem)
    best = np.inf
    for flips in [(), *combinations(free, 1), *combinations(paired, 2)]:
        pivot_bits = reduced[:, -1].copy()
        for f in flips:
            pivot_bits ^= reduced[:, f]
        cost = weights[pivot_columns[pivot_bits == 1]].sum() + weights[order[list(flips)]].sum()
        best = min(best, cost)
    return best


def test_order_2_is_exhaustive(random_problem, rng):
    search = OSDSearch(random_problem, SearchSettings(degeneracy_score=False))
    for syndrome in sample_syndromes(random_problem, 15, rng):
        llrs = rng.normal(size=random_problem.num_mechanisms)
        candidate = search.search(syndrome, llrs)
        np.testing.assert_array_equal(random_problem.syndrome_of(candidate.word), syndrome)
        expected = brute_force_order_2(random_problem, syndrome, llrs)
        assert -candidate.score == pytest.approx(expected, rel=1e-12)


def test_order_2_with_dependent_rows_repeated_columns_and_ties(rng):
    # rank below the number of rows, a zero column, a repeated column, and tied LLRs (with both
    # signs of zero): the elimination and the sort must still give the greedy information set
    from feed import DecodingProblem

    checks = (rng.random((12, 30)) < 0.2).astype(np.uint8)
    checks[10] = checks[0] ^ checks[1]
    checks[11] = checks[2]
    checks[:, 5] = 0
    checks[:, 7] = checks[:, 3]
    problem = DecodingProblem.from_matrices(checks, np.zeros((1, 30)), rng.uniform(0.02, 0.3, 30))
    assert gf2.rank(checks) < 12
    search = OSDSearch(problem, SearchSettings(degeneracy_score=False))
    for syndrome in sample_syndromes(problem, 20, rng):
        llrs = rng.choice([-1.0, -0.0, 0.0, 0.5, 2.0], size=30)
        candidate = search.search(syndrome, llrs)
        np.testing.assert_array_equal(problem.syndrome_of(candidate.word), syndrome)
        expected = brute_force_order_2(problem, syndrome, llrs)
        assert -candidate.score == pytest.approx(expected, rel=1e-12)


def test_fewer_pairs_restrict_the_candidates(random_problem, rng):
    # without DEM stabilizers there is no greedy descent, so a smaller list cannot contain a
    # better word
    everything = OSDSearch(random_problem, SearchSettings(None, degeneracy_score=False))
    nothing = OSDSearch(random_problem, SearchSettings(0, degeneracy_score=False))
    differing = 0
    for syndrome in sample_syndromes(random_problem, 50, rng):
        llrs = rng.normal(size=random_problem.num_mechanisms)
        best = everything.search(syndrome, llrs).score
        restricted = nothing.search(syndrome, llrs).score
        assert restricted <= best
        differing += restricted < best
    assert differing > 0


def block_diagonal_problem(rng, blocks=100, rows=8, columns=20):
    """Many small independent blocks of light columns: the combinations of the elimination have
    few bits, so they are sparse among the words of a pivot-space vector."""
    from feed import DecodingProblem

    checks = np.zeros((blocks * rows, blocks * columns), dtype=np.uint8)
    for b in range(blocks):
        block = (rng.random((rows, columns)) < 0.05).astype(np.uint8)
        block[rng.integers(rows, size=columns), np.arange(columns)] = 1
        checks[b * rows : (b + 1) * rows, b * columns : (b + 1) * columns] = block
    priors = rng.uniform(0.01, 0.2, checks.shape[1])
    return DecodingProblem.from_matrices(checks, np.zeros((1, checks.shape[1])), priors)


@pytest.mark.parametrize("kind", ["dense", "sparse"])
@pytest.mark.parametrize("pair_columns", [0, 7])
def test_single_flips_cover_every_free_column(kind, pair_columns, random_problem, rng):
    # order 1 beyond the paired columns, with dense combinations (one word) and with sparse ones
    problem = random_problem if kind == "dense" else block_diagonal_problem(rng)
    search = OSDSearch(problem, SearchSettings(pair_columns, degeneracy_score=False))
    for syndrome in sample_syndromes(problem, 6, rng):
        llrs = rng.normal(size=problem.num_mechanisms)
        candidate = search.search(syndrome, llrs)
        np.testing.assert_array_equal(problem.syndrome_of(candidate.word), syndrome)
        expected = brute_force_order_2(problem, syndrome, llrs, pair_columns)
        assert -candidate.score == pytest.approx(expected, rel=1e-12)


def test_label_packs_the_observables(circuit_problem, rng):
    search = OSDSearch(circuit_problem)
    word = circuit_problem.sample_error(rng)
    observables = circuit_problem.observables_of(word)
    assert search.label(word) == sum(int(bit) << k for k, bit in enumerate(observables))


def test_score_definition(circuit_problem, rng):
    weights = rounded_weights(circuit_problem)
    moves = circuit_problem.dem_stabilizers.toarray()
    word = circuit_problem.sample_error(rng)
    cost_only = OSDSearch(circuit_problem, SearchSettings(degeneracy_score=False))
    assert cost_only.score(word) == pytest.approx(-(weights * word).sum(), rel=1e-12)

    touching = moves[(moves @ word) > 0]
    gains = touching @ ((2.0 * word - 1) * weights)
    totals = touching @ weights
    bonus = (np.log1p(np.exp(gains)) - np.log1p(np.exp(-totals))).sum()
    expected = -(weights * word).sum() + bonus
    assert OSDSearch(circuit_problem).score(word) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("two_step", [False, True])
def test_greedy_descent_keeps_the_class_and_reaches_a_local_minimum(circuit_problem, rng, two_step):
    search = OSDSearch(circuit_problem, SearchSettings(two_step_moves=two_step))
    weights = rounded_weights(circuit_problem)
    moves = circuit_problem.dem_stabilizers.toarray()
    for _ in range(5):
        word = circuit_problem.sample_error(rng)
        word ^= (moves[rng.integers(len(moves), size=8)].sum(axis=0) % 2).astype(np.uint8)
        short = search.greedy_descent(word)
        np.testing.assert_array_equal(
            circuit_problem.syndrome_of(short), circuit_problem.syndrome_of(word)
        )
        assert search.label(short) == search.label(word)
        assert (weights * short).sum() <= (weights * word).sum()
        gains = moves @ ((2.0 * short - 1) * weights)
        assert gains.max() <= 1e-9


def test_triples_replace_the_anchor_only_by_a_better_word_of_another_class(random_problem, rng):
    # order 1 only, so that order 3 has something left to find
    search = OSDSearch(random_problem, SearchSettings(pair_columns=0, degeneracy_score=False))
    replaced = 0
    for syndrome in sample_syndromes(random_problem, 50, rng):
        anchor = search.search(syndrome, rng.normal(size=random_problem.num_mechanisms))
        search.save_information_set()
        best = search.search_triples(anchor)
        np.testing.assert_array_equal(random_problem.syndrome_of(best.word), syndrome)
        if not np.array_equal(best.word, anchor.word):
            assert best.score > anchor.score
            assert best.label != anchor.label
            replaced += 1
    assert replaced > 0


def test_inconsistent_syndrome(capacity_problem):
    syndrome = np.zeros(capacity_problem.num_checks, np.uint8)
    syndrome[0] = 1  # the X-error syndromes of this code obey 6 parity constraints
    with pytest.raises(ValueError, match="no error has this syndrome"):
        OSDSearch(capacity_problem).search(syndrome, np.zeros(capacity_problem.num_mechanisms))
