"""OSD search: the shortlist against an enumeration, and the calls that depend on earlier ones."""

import numpy as np
import pytest

from feed import DecodingProblem, _core
from feed.config import SearchSettings

COST_UNIT = 1048576.0
COST_INFINITY = (2**63 - 1) // 4


def random_problem(rng, m, n, priors):
    checks = np.zeros((m, n), np.uint8)
    for j in range(n):
        checks[rng.choice(m, size=int(rng.integers(1, min(m, 5) + 1)), replace=False), j] = 1
    observables = (rng.random((2, n)) < 0.3).astype(np.uint8)
    return checks, DecodingProblem.from_matrices(checks, observables, priors)


def column_weights(core, n):
    """The integer weights of the kernel, read through the score of unit words."""
    probe = _core.OsdSearch(core, SearchSettings().to_core())
    weights = []
    for j in range(n):
        word = np.zeros(n, np.uint8)
        word[j] = 1
        value = -probe.score(word) * COST_UNIT
        weights.append(COST_INFINITY if value >= 2.0**60 else int(value))
    return weights


def information_set(checks, llrs, syndrome):
    """Pivots, free columns in scan order, their dependencies and the center, as masks of pivots."""
    m, n = checks.shape
    packed = [sum(1 << r for r in range(m) if checks[r, j]) for j in range(n)]
    basis = {}  # leading row -> (vector, combination)

    def reduce(vector):
        combination = 0
        while vector:
            lead = vector.bit_length() - 1
            if lead not in basis:
                break
            vector ^= basis[lead][0]
            combination ^= basis[lead][1]
        return vector, combination

    pivots, free, dependencies = [], [], []
    for j in sorted(range(n), key=lambda j: (llrs[j], j)):
        rest, combination = reduce(packed[j])
        if rest:
            basis[rest.bit_length() - 1] = (rest, combination | 1 << len(pivots))
            pivots.append(j)
        else:
            free.append(j)
            dependencies.append(combination)
    rest, center = reduce(sum(1 << r for r in range(m) if syndrome[r]))
    assert rest == 0
    return pivots, free, dependencies, center


def cheapest_words(pivots, free, dependencies, center, weights, pair, single, shortlist):
    """The shortlist by enumeration: (sorted support, cost), cheapest first, ties by the flipped columns."""
    paired = len(free) if pair is None else min(pair, len(free))
    singles = len(free) if single is None else min(max(single, paired), len(free))

    def cost(mask):
        return sum(weights[pivots[i]] for i in range(len(pivots)) if mask >> i & 1)

    items = [(cost(center), -1, -1)]
    for a in range(singles):
        with_a = center ^ dependencies[a]
        items.append((cost(with_a) + weights[free[a]], a, -1))
        for b in range(a if a < paired else 0):
            items.append(
                (cost(with_a ^ dependencies[b]) + weights[free[a]] + weights[free[b]], a, b)
            )
    words = []
    for total, a, b in sorted(items)[:shortlist]:
        mask = center
        support = []
        for f in (a, b):
            if f >= 0:
                mask ^= dependencies[f]
                support.append(free[f])
        support += [pivots[i] for i in range(len(pivots)) if mask >> i & 1]
        words.append((sorted(support), total))
    return words


@pytest.mark.parametrize("trial", range(48))
def test_shortlist_is_the_enumeration(trial):
    """Orders 0 to 2 over every setting of the columns, also with the smallest priors accepted."""
    rng = np.random.default_rng(5200 + trial)
    m = int(rng.choice([5, 20, 40, 70, 130]))
    n = int(rng.integers(m + 2, min(4 * m, 150) + 2))
    kind = trial % 4
    priors = (
        np.full(n, 0.05)
        if kind == 0
        else rng.choice([0.01, 0.02], n)
        if kind == 1
        else rng.uniform(0.001, 0.4, n)
        if kind == 2
        else rng.choice([1e-300, 1e-308, 1e-12, 0.1, 0.5], n)
    )
    # the smallest priors that a problem accepts: weights of about 700, far above the others
    heavy = rng.choice(n, size=trial % 4, replace=False)
    priors[heavy] = rng.choice([1e-300, 1e-308], size=len(heavy))
    checks, problem = random_problem(rng, m, n, priors)
    if trial % 3 == 0:
        checks[:, n // 2 :] = checks[:, : n - n // 2]  # repeated columns: cheap pairs, many ties
        problem = DecodingProblem.from_matrices(checks, np.zeros((1, n), np.uint8), priors)
    core = problem.to_core()
    weights = column_weights(core, n)
    for pair, single in (
        (None, None),
        (3, None),
        (None, 5),
        (max(1, int(0.35 * m)), 3 * m),
        (4, 9),
        (6, 2),
        (0, 0),
        (0, 7),
        (n, n),
    ):
        shortlist = int(rng.integers(1, 32))
        settings = SearchSettings(
            pair_columns=pair,
            single_columns=single,
            shortlist=shortlist,
            keep_raw_supports=True,
        )
        search = _core.OsdSearch(core, settings.to_core())
        for _ in range(2):  # the second call reuses the object
            syndrome = ((checks @ (rng.random(n) < 0.08)) % 2).astype(np.uint8)
            with np.errstate(over="ignore"):
                llrs = np.minimum(np.log((1 - priors) / priors), 800.0) * rng.uniform(-0.5, 2.0, n)
            place = int(rng.integers(3))  # the heavy columns: pivots, free, or anywhere
            if place == 0:
                llrs[heavy] = -1000.0 - rng.random(len(heavy))
            if place == 1:
                llrs[heavy] = 2000.0 + rng.random(len(heavy))
            expected = cheapest_words(
                *information_set(checks, llrs, syndrome), weights, pair, single, shortlist
            )
            found = search.search_shortlist(syndrome, llrs)
            assert [list(c.raw_support) for c in found] == [w[0] for w in expected]
            assert [c.cost for c in found] == [w[1] / COST_UNIT for w in expected]


@pytest.mark.parametrize("trial", range(12))
def test_search_after_a_failed_one_and_many_calls(trial):
    """One object used for many syndromes gives what a new object gives for each."""
    rng = np.random.default_rng(6400 + trial)
    m, n = 24, int(rng.integers(40, 120))
    priors = rng.uniform(0.001, 0.3, n)
    checks, problem = random_problem(rng, m, n, priors)
    checks[m - 1] = (
        checks[: m - 1].sum(0) % 2
    )  # a dependent row: half of the syndromes have no solution
    problem = DecodingProblem.from_matrices(
        checks, np.zeros((1, n), np.uint8), priors
    ).with_dem_stabilizers()
    core = problem.to_core()
    settings = SearchSettings(
        pair_columns=5, single_columns=11, shortlist=9, keep_raw_supports=True
    ).to_core()
    used = _core.OsdSearch(core, settings)
    for call in range(60):
        syndrome = ((checks @ (rng.random(n) < 0.05)) % 2).astype(np.uint8)
        if call % 5 == 4:
            syndrome[m - 1] ^= 1
        llrs = np.log((1 - priors) / priors) * rng.uniform(-0.5, 2.0, n)
        fresh = _core.OsdSearch(core, settings)
        if call % 5 == 4:
            with pytest.raises(ValueError):
                used.search_shortlist(syndrome, llrs)
            continue
        a, b = used.search_shortlist(syndrome, llrs), fresh.search_shortlist(syndrome, llrs)
        assert [(list(c.support), c.cost, c.label, list(c.raw_support)) for c in a] == [
            (list(c.support), c.cost, c.label, list(c.raw_support)) for c in b
        ]
