"""LaneBP on rows of every small degree, with ties and zeros, against explicit messages."""

import numpy as np
import pytest

from feed import DecodingProblem, FEEDDecoder, _core
from feed.config import FreeEnergyConfig, SearchSettings


def reference(checks, syndrome, weights, scaling, iterations, gamma=None):
    """Check-serial min-sum in single precision with explicit messages, one row after the other."""
    f = np.float32
    scaling = f(scaling)
    rows = [np.flatnonzero(row) for row in checks]
    messages = [np.zeros(len(row), f) for row in rows]
    weights = np.asarray(weights, f)
    llrs = weights.copy()
    field = llrs.copy()
    for t in range(1, iterations + 1):
        if gamma is not None:
            new = weights + np.asarray(gamma, f) * (llrs - weights)
            llrs = llrs + (new - field)
            field = new
        for r, row in enumerate(rows):
            x = llrs[row] - messages[r]
            size, sign = np.abs(x), np.signbit(x)
            total = np.logical_xor.reduce(sign) ^ bool(syndrome[r])
            out = np.empty(len(row), f)
            for k in range(len(row)):
                out[k] = scaling * np.delete(size, k).min()
            messages[r] = np.where(sign ^ total, -out, out)
            llrs[row] = x + messages[r]
        word = np.signbit(llrs)
        if np.array_equal(checks @ word % 2, syndrome):
            return t, np.flatnonzero(word)
    return iterations, None


def problem_with_rows(rng, degrees, num_rows, num_columns):
    checks = np.zeros((num_rows, num_columns), np.uint8)
    for r in range(num_rows):
        checks[r, rng.choice(num_columns, size=degrees[r % len(degrees)], replace=False)] = 1
    for j in np.flatnonzero(checks.sum(0) == 0):  # every column in some row, which changes a degree
        checks[rng.integers(num_rows), j] = 1
    observables = (rng.random((2, num_columns)) < 0.3).astype(np.uint8)
    return DecodingProblem.from_matrices(checks, observables, np.full(num_columns, 0.1)), checks


@pytest.mark.parametrize(
    "degrees", [(2,), (3,), (2, 3), (5,), (4, 7), (8, 9), (2, 3, 4, 5, 6, 7, 16, 17)]
)
@pytest.mark.parametrize("ties", ["none", "two values", "zeros"])
@pytest.mark.parametrize("memory", [False, True])
def test_rows_of_each_degree(degrees, ties, memory):
    rng = np.random.default_rng(len(degrees) * 100 + sum(degrees))
    p, checks = problem_with_rows(rng, degrees, 24, 40)
    n, runs, iterations = p.num_mechanisms, 9, 7  # 9 runs: all four lanes, then one alone
    if ties == "none":
        weights = rng.uniform(0.5, 4.0, (runs, n))
    elif ties == "two values":  # the two smallest magnitudes of a row are often equal
        weights = rng.choice([1.0, 2.0], (runs, n))
    else:
        weights = rng.choice([0.0, 0.0, 1.5, 3.0], (runs, n))
    gammas = rng.uniform(-0.24, 0.66, (runs, n)) if memory else None
    scalings = np.resize([0.85, 1.0, 0.625], runs)
    settings = _core.EnsembleSettings(
        max_iterations=iterations,
        patience=0,
        chains=0,
        search_every=0,
        votes=1000,
        agree_votes=1000,
        lone_votes=1000,
        gap=10.0,
        search_after=0,
        votes_after_convergence=1000,
        idle_runs=0,
        long_patience=0,
        scatter=0.15,
    )
    native = _core.Ensemble(
        p.to_core(),
        SearchSettings(pair_columns=30, shortlist=6).to_core(),
        FreeEnergyConfig().to_core(),
        settings,
        np.asarray(weights, np.float32),
        None if gammas is None else np.asarray(gammas, np.float32),
        scalings=np.asarray(scalings, np.float32),
    )
    for _ in range(20):
        s = p.syndrome_of((rng.random(n) < 0.06).astype(np.uint8))
        if not s.any():
            continue
        used, converged, words = 0, 0, set()
        for r in range(runs):
            t, support = reference(
                checks.astype(int),
                s,
                weights[r],
                scalings[r],
                iterations,
                None if gammas is None else gammas[r],
            )
            used += t
            converged += support is not None
            if support is not None:
                words.add(tuple(support))
        result = native.decode(s)
        assert (result.runs_used, result.bp_iterations, result.converged_runs) == (
            runs,
            used,
            converged,
        )
        if converged:  # no search then, and without DEM stabilizers no descent
            assert {tuple(w.support) for w in native.words()} == words


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp", "hybrid"])
def test_four_and_eight_lanes_agree(generator):
    # decode uses 4 lanes, a batch 8, and helpers groups of 4
    rng = np.random.default_rng(11)
    p, checks = problem_with_rows(rng, (2, 3, 4, 5, 6, 7, 9, 13), 40, 90)
    errors = (rng.random((48, p.num_mechanisms)) < 0.05).astype(np.uint8)
    syndromes = np.array([p.syndrome_of(e) for e in errors])
    decoder = FEEDDecoder(p, generator=generator)
    one = np.array([decoder.decode(s) for s in syndromes])
    np.testing.assert_array_equal(decoder.decode_batch(syndromes), one)
    several = FEEDDecoder(p, generator=generator, threads=3)
    np.testing.assert_array_equal(several.decode_batch(syndromes), one)
    np.testing.assert_array_equal(np.array([several.decode(s) for s in syndromes]), one)
