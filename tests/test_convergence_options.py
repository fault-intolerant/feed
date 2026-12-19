"""Opt-in options, off by default: search and votes after BP convergence, raw candidates."""

import numpy as np
import pytest
from conftest import sample_syndromes

from feed import FEEDDecoder, PerturbedBP, _core, energy
from feed.config import SearchSettings


def dense(problem, support):
    word = np.zeros(problem.num_mechanisms, np.uint8)
    word[np.asarray(support, np.int64)] = 1
    return word


def test_defaults_and_raw_candidates_change_nothing(circuit_problem, rng):
    p = circuit_problem
    default = FEEDDecoder(p)
    explicit = FEEDDecoder(p, votes_after_convergence=0)
    plain = PerturbedBP(p)
    raw = PerturbedBP(p, keep_raw_candidates=True)
    for s in sample_syndromes(p, 40, rng):
        np.testing.assert_array_equal(default.decode(s), explicit.decode(s))
        a, b = plain.generate(s), raw.generate(s)
        assert a.raw_supports is None
        assert len(b.raw_supports) == len(b.supports)
        assert (a.runs_used, a.converged_runs, a.direct_bp) == (b.runs_used, b.converged_runs, b.direct_bp)
        assert len(a.supports) == len(b.supports)
        for x, y in zip(a.supports, b.supports):
            np.testing.assert_array_equal(x, y)


def test_raw_candidates_descend_to_the_pool(circuit_problem, rng):
    p = circuit_problem
    generator = PerturbedBP(p, keep_raw_candidates=True, search_after_convergence=True)
    search = _core.OsdSearch(p.to_core(), SearchSettings().to_core())
    checked = 0
    for s in sample_syndromes(p, 25, rng):
        pool = generator.generate(s)
        assert not pool.direct_bp
        for raw, shortened in zip(pool.raw_supports, pool.supports):
            word = dense(p, raw)
            assert np.all(np.diff(raw) > 0)
            np.testing.assert_array_equal(p.syndrome_of(word), s)
            descended = search.greedy_descent(word)
            np.testing.assert_array_equal(np.flatnonzero(descended), shortened)
            assert p.logical_class(word) == p.logical_class(descended)
            assert energy(p, descended) <= energy(p, word) + 1e-9
            checked += 1
    assert checked > 25


def test_fixed_number_of_runs(circuit_problem, rng):
    p = circuit_problem
    generator = PerturbedBP(
        p, votes=33, max_runs=32, unanimous_stop=None, search_after_convergence=True
    )
    for s in sample_syndromes(p, 10, rng):
        pool = generator.generate(s)
        assert pool.runs_used == 32 and not pool.direct_bp


def test_votes_after_convergence(circuit_problem, rng):
    p = circuit_problem
    default = PerturbedBP(p, unanimous_stop=6)
    voting = PerturbedBP(p, unanimous_stop=6, votes_after_convergence=2, keep_raw_candidates=True)
    decoder = FEEDDecoder(p, votes_after_convergence=2)
    first_run_converged = 0
    for s in sample_syndromes(p, 60, rng):
        a, b = default.generate(s), voting.generate(s)
        assert not b.direct_bp
        if a.direct_bp and a.runs_used == 1:
            # the first run converged: its hard decision is now one more candidate, and a second
            # vote is needed before stopping
            first_run_converged += 1
            assert b.runs_used >= 2
            assert any(np.array_equal(r, a.supports[0]) for r in b.raw_supports)
        detailed = decoder.decode_detailed(s)
        np.testing.assert_array_equal(decoder.decode(s), detailed.correction)
        assert detailed.estimate is not None
    assert first_run_converged > 0


def test_invalid_options(circuit_problem):
    with pytest.raises(ValueError):
        PerturbedBP(circuit_problem, votes_after_convergence=-1)
    with pytest.raises(ValueError):
        PerturbedBP(circuit_problem, search_after_convergence=1)
    with pytest.raises(ValueError):
        FEEDDecoder(circuit_problem, generator="relay_bp", votes_after_convergence=2)
