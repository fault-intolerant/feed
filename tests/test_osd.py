"""The ordered-statistics search against brute force, and the greedy descent."""

from itertools import combinations

import numpy as np
import pytest
from conftest import sample_syndromes

from feed import DecodingProblem, _core, energy
from feed.codes import gf2
from feed.config import SearchSettings

COST_UNIT = 2**20  # fixed-point resolution of the costs


def osd_search(problem, **settings):
    return _core.OsdSearch(problem.to_core(), SearchSettings(**settings).to_core())


def cheapest(search, syndrome, llrs):
    """The cheapest word after the descent."""
    return min(search.search_shortlist(syndrome, llrs), key=lambda word: word.cost)


def dense(problem, support):
    word = np.zeros(problem.num_mechanisms, np.uint8)
    word[support] = 1
    return word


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
    search = osd_search(random_problem)
    for syndrome in sample_syndromes(random_problem, 15, rng):
        llrs = rng.normal(size=random_problem.num_mechanisms)
        candidate = cheapest(search, syndrome, llrs)
        np.testing.assert_array_equal(
            random_problem.syndrome_of(dense(random_problem, candidate.support)), syndrome
        )
        expected = brute_force_order_2(random_problem, syndrome, llrs)
        assert candidate.cost == pytest.approx(expected, rel=1e-12)


def test_order_2_with_dependent_rows_repeated_columns_and_ties(rng):
    # rank below the number of rows, a zero column, a repeated column, and tied LLRs (with both
    # signs of zero): the elimination and the sort must still give the greedy information set
    checks = (rng.random((12, 30)) < 0.2).astype(np.uint8)
    checks[10] = checks[0] ^ checks[1]
    checks[11] = checks[2]
    checks[:, 5] = 0
    checks[:, 7] = checks[:, 3]
    problem = DecodingProblem.from_matrices(checks, np.zeros((1, 30)), rng.uniform(0.02, 0.3, 30))
    assert gf2.rank(checks) < 12
    search = osd_search(problem)
    for syndrome in sample_syndromes(problem, 20, rng):
        llrs = rng.choice([-1.0, -0.0, 0.0, 0.5, 2.0], size=30)
        candidate = cheapest(search, syndrome, llrs)
        np.testing.assert_array_equal(
            problem.syndrome_of(dense(problem, candidate.support)), syndrome
        )
        expected = brute_force_order_2(problem, syndrome, llrs)
        assert candidate.cost == pytest.approx(expected, rel=1e-12)


def test_fewer_pairs_restrict_the_candidates(random_problem, rng):
    # without DEM stabilizers there is no greedy descent, so a smaller list cannot contain a
    # better word
    everything = osd_search(random_problem)
    nothing = osd_search(random_problem, pair_columns=0)
    differing = 0
    for syndrome in sample_syndromes(random_problem, 50, rng):
        llrs = rng.normal(size=random_problem.num_mechanisms)
        best = cheapest(everything, syndrome, llrs).cost
        restricted = cheapest(nothing, syndrome, llrs).cost
        assert restricted >= best
        differing += restricted > best
    assert differing > 0


def block_diagonal_problem(rng, blocks=100, rows=8, columns=20):
    """Many small independent blocks of light columns: the combinations of the elimination have
    few bits, so they are sparse among the words of a pivot-space vector."""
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
    search = osd_search(problem, pair_columns=pair_columns)
    for syndrome in sample_syndromes(problem, 6, rng):
        llrs = rng.normal(size=problem.num_mechanisms)
        candidate = cheapest(search, syndrome, llrs)
        np.testing.assert_array_equal(
            problem.syndrome_of(dense(problem, candidate.support)), syndrome
        )
        expected = brute_force_order_2(problem, syndrome, llrs, pair_columns)
        assert candidate.cost == pytest.approx(expected, rel=1e-12)


def test_label_packs_the_observables(circuit_problem, rng):
    search = osd_search(circuit_problem)
    word = circuit_problem.sample_error(rng)
    observables = circuit_problem.observables_of(word)
    assert search.label(word) == sum(int(bit) << k for k, bit in enumerate(observables))


def test_score_definition(circuit_problem, rng):
    weights = rounded_weights(circuit_problem)
    word = circuit_problem.sample_error(rng)
    score = osd_search(circuit_problem).score(word)
    assert score == pytest.approx(-(weights * word).sum(), rel=1e-12)


def test_greedy_descent_keeps_the_class_and_reaches_a_local_minimum(circuit_problem, rng):
    search = osd_search(circuit_problem)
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


def test_the_shortlist_is_lowered_by_the_greedy_descent(circuit_problem, rng):
    p = circuit_problem
    search = osd_search(p, pair_columns=60, keep_raw_supports=True)
    lowered = 0
    for syndrome in sample_syndromes(p, 25, rng):
        for item in search.search_shortlist(
            syndrome, p.weights * rng.uniform(0, 2, len(p.weights))
        ):
            word = dense(p, item.raw_support)
            assert np.all(np.diff(item.raw_support) > 0)
            np.testing.assert_array_equal(p.syndrome_of(word), syndrome)
            descended = search.greedy_descent(word)
            np.testing.assert_array_equal(np.flatnonzero(descended), item.support)
            assert p.logical_class(word) == p.logical_class(descended) == item.label
            assert energy(p, descended) <= energy(p, word) + 1e-9
            lowered += len(item.support) < len(word.nonzero()[0])
    assert lowered > 25


def test_inconsistent_syndrome(capacity_problem):
    syndrome = np.zeros(capacity_problem.num_checks, np.uint8)
    syndrome[0] = 1  # the X-error syndromes of this code obey 6 parity constraints
    with pytest.raises(ValueError, match="no error has this syndrome"):
        osd_search(capacity_problem).search_shortlist(
            syndrome, np.zeros(capacity_problem.num_mechanisms)
        )


def _cheapest_words(checks, weights, syndrome, llrs, pair_columns, single_columns, shortlist):
    """The shortlist before the descent, from every single flip and pair: plain elimination."""
    m, n = checks.shape
    order = np.argsort(llrs, kind="stable")
    rows = np.concatenate([checks[:, order], syndrome[:, None]], axis=1).astype(np.uint8)
    used = np.zeros(m, bool)
    pivots, leading, free = [], [], []
    for j in range(n):
        candidates = np.flatnonzero(rows[:, j] & ~used)
        if len(candidates) == 0:
            free.append(j)
            continue
        r = candidates[0]
        used[r] = True
        others = np.flatnonzero(rows[:, j])
        rows[others[others != r]] ^= rows[r]
        pivots.append(j)
        leading.append(r)
    pivots, leading, free = np.array(pivots), np.array(leading), np.array(free)
    pivot_weights, free_weights = weights[order[pivots]], weights[order[free]]
    center = rows[leading, n].astype(np.int64)
    dependencies = rows[leading][:, free].astype(np.int64)
    num_paired = len(free) if pair_columns is None else min(pair_columns, len(free))
    num_single = (
        len(free) if single_columns is None else min(max(single_columns, num_paired), len(free))
    )
    single = ((center[:, None] ^ dependencies) * pivot_weights[:, None]).sum(0) + free_weights
    items = [(int(center @ pivot_weights), -1, -1)]
    items += [(int(single[a]), a, -1) for a in range(num_single)]
    for a in range(num_paired):
        with_a = center ^ dependencies[:, a]
        costs = ((with_a[:, None] ^ dependencies[:, :a]) * pivot_weights[:, None]).sum(0)
        items += [(int(costs[b] + free_weights[a] + free_weights[b]), a, b) for b in range(a)]
    words = []
    for _, a, b in sorted(items)[:shortlist]:
        word, columns = center.copy(), []
        for f in (a, b):
            if f >= 0:
                word ^= dependencies[:, f]
                columns.append(order[free[f]])
        columns += list(order[pivots[word.astype(bool)]])
        words.append(sorted(int(c) for c in columns))
    return words


@pytest.mark.parametrize("trial", range(12))
def test_the_whole_shortlist_against_plain_elimination(trial):
    # the bounds that skip pairs must not change which words are kept, nor their order with ties
    rng = np.random.default_rng(100 + trial)
    m = int(rng.integers(8, 70))
    n = int(rng.integers(m + 5, 4 * m))
    checks = (rng.random((m, n)) < rng.uniform(0.08, 0.3)).astype(np.uint8)
    checks[rng.integers(m, size=n), np.arange(n)] = 1
    priors = np.full(n, 0.05) if trial % 3 == 0 else rng.uniform(0.001, 0.3, n)
    if trial % 4 == 1:
        priors = np.round(priors, 1).clip(0.1, 0.4)  # many equal weights
    problem = DecodingProblem.from_matrices(
        checks, (rng.random((2, n)) < 0.3).astype(np.uint8), priors
    )
    weights = np.array([round(float(x) * 2**20) for x in np.log((1 - priors) / priors)])
    for pair_columns, single_columns in ((None, None), (7, None), (30, 45), (5, 0)):
        for shortlist in (1, 12, 40):
            settings = SearchSettings(
                pair_columns=pair_columns,
                single_columns=single_columns,
                shortlist=shortlist,
                keep_raw_supports=True,
            )
            native = _core.OsdSearch(problem.to_core(), settings.to_core())
            for _ in range(3):
                syndrome = (checks @ (rng.random(n) < 0.1) % 2).astype(np.uint8)
                llrs = np.log((1 - priors) / priors) * rng.uniform(-0.5, 2.0, n)
                if trial % 2:
                    llrs = np.round(llrs)  # ties in the order of the columns
                found = [
                    list(map(int, c.raw_support)) for c in native.search_shortlist(syndrome, llrs)
                ]
                assert found == _cheapest_words(
                    checks, weights, syndrome, llrs, pair_columns, single_columns, shortlist
                )


@pytest.mark.parametrize("m, n", [(200, 700), (420, 900), (1050, 1400)])
@pytest.mark.parametrize("weights", ["alike", "uneven", "a few light", "a few heavy"])
def test_the_shortlist_with_many_checks(m, n, weights):
    # the bounds that skip flips and pairs depend on the spread of the weights, and they are taken
    # in blocks of 4, 8 or 16 words
    rng = np.random.default_rng([m, len(weights)])
    checks = np.zeros((m, n), np.uint8)
    checks[rng.integers(m, size=(4, n)), np.arange(n)] = 1
    low, high, others = {
        "alike": (4.0, 7.0, None),
        "uneven": (0.0, 9.0, None),
        "a few light": (4.0, 7.0, 0.05),
        "a few heavy": (0.5, 1.0, 600.0),
    }[weights]
    llrs = rng.uniform(low, high, n)
    if others is not None:
        llrs[rng.choice(n, size=n // 40, replace=False)] = others
    priors = 1 / (1 + np.exp(llrs))
    problem = DecodingProblem.from_matrices(checks, np.zeros((1, n), np.uint8), priors)
    costs = np.array([round(float(x) * COST_UNIT) for x in np.log((1 - priors) / priors)])
    settings = SearchSettings(
        pair_columns=m // 4, single_columns=n, shortlist=12, keep_raw_supports=True
    )
    search = _core.OsdSearch(problem.to_core(), settings.to_core())
    for errors in (0.02,) if m > 1000 else (0.01, 0.1):
        syndrome = (checks @ (rng.random(n) < errors) % 2).astype(np.uint8)
        posterior = llrs * rng.uniform(-0.2, 2.0, n)
        found = [
            list(map(int, c.raw_support)) for c in search.search_shortlist(syndrome, posterior)
        ]
        assert found == _cheapest_words(checks, costs, syndrome, posterior, m // 4, n, 12)


@pytest.mark.parametrize("num_rows, num_columns", [(3, 0), (0, 0), (0, 3), (3, 2)])
def test_an_empty_check_matrix(num_rows, num_columns):
    problem = DecodingProblem.from_matrices(
        np.zeros((num_rows, num_columns), np.uint8),
        np.zeros((1, num_columns), np.uint8),
        np.full(num_columns, 0.1),
    )
    search = osd_search(problem)
    words = search.search_shortlist(np.zeros(num_rows, np.uint8), np.ones(num_columns))
    assert words[0].support.tolist() == []
    if num_rows:
        with pytest.raises(ValueError):
            search.search_shortlist(np.ones(num_rows, np.uint8), np.ones(num_columns))
