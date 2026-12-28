"""Without limits, the valley search visits each word that DEM stabilizers reach from a seed."""

import numpy as np
from scipy.sparse import csr_array

from feed import DecodingProblem
from feed.codes.gf2 import nullspace
from feed.config import FreeEnergyConfig
from feed.free_energy import FreeEnergyEstimator


def test_each_reachable_word_once():
    # columns on both sides of 65536
    rng = np.random.default_rng(2)
    m, n0, n = 8, 14, 65536 + 60
    window = np.arange(65536 - 60, n)
    base = np.zeros((m, n0), np.uint8)
    for j in range(n0):
        base[rng.choice(m, size=int(rng.integers(1, 4)), replace=False), j] = 1
    base_observables = (rng.random((2, n0)) < 0.4).astype(np.uint8)
    copy_of = np.arange(n) % n0  # column j is a copy of base column j % n0

    def another_copy(a):
        return int(rng.choice(window[(copy_of[window] == copy_of[a]) & (window != a)]))

    moves = set()  # two copies of a base column, or two such pairs
    while len(moves) < 10:
        a = int(rng.choice(window))
        move = {a, another_copy(a)}
        if len(moves) % 3 == 2:
            b = int(rng.choice(window))
            move ^= {b, another_copy(b)}
        if move:
            moves.add(tuple(sorted(move)))
    moves.add(tuple(sorted(set(min(moves)) ^ set(max(moves)))))  # a dependent one
    moves = sorted(moves)
    rows = np.repeat(np.arange(len(moves)), [len(move) for move in moves])
    columns = np.concatenate(moves)
    stabilizers = csr_array((np.ones(len(rows), np.uint8), (rows, columns)), shape=(len(moves), n))
    priors = rng.uniform(0.02, 0.3, n)
    problem = DecodingProblem.from_matrices(
        base[:, copy_of], base_observables[:, copy_of], priors, dem_stabilizers=stabilizers
    )

    # two seeds with the same syndrome in different classes
    logical = next(k for k in nullspace(base) if (base_observables @ k % 2).any())
    first = {moves[0][0], moves[4][-1], moves[7][0]}  # columns that moves can change
    second = set(first)
    for b in np.flatnonzero(logical):
        second ^= {int(rng.choice(window[copy_of[window] == b]))}
    seeds = [frozenset(first), frozenset(second)]

    config = FreeEnergyConfig(
        margin_gate=0.0,
        lone_class_energy_limit=None,
        valley_cutoff=None,
        adaptive_valleys=False,
        valley_max_states=1 << 16,
        valley_max_expansions=1 << 16,
        valley_expand_window=1000.0,
        valley_collect_window=1000.0,
        recombination_passes=0,
        valley_max_seeds=1,
    )
    result = FreeEnergyEstimator(problem, config).estimate_supports([sorted(s) for s in seeds])
    assert len(result.classes) == 2

    weights = np.log((1 - priors) / priors)
    for seed in seeds:
        word = np.zeros(n, np.uint8)
        word[sorted(seed)] = 1
        found = next(c for c in result.classes if c.logical_class == problem.logical_class(word))
        # a move is tried on a word if they share a column
        coset, fresh = {seed}, [seed]
        while fresh:
            support = fresh.pop()
            for move in moves:
                if support & set(move):
                    other = support ^ frozenset(move)
                    if other not in coset:
                        coset.add(other)
                        fresh.append(other)
        energies = np.array([weights[sorted(support)].sum() for support in coset])
        assert len(coset) > 16
        assert found.visited == found.states == found.expansions == len(coset)
        assert abs(found.saddle_energy - energies.min()) < 1e-3
        assert abs(found.local_entropy - np.log(np.exp(energies.min() - energies).sum())) < 1e-3
        assert frozenset(int(c) for c in found.saddle_support) in coset
