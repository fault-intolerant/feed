"""Public FEED contract and independent checks of the physics."""

from dataclasses import replace

import numpy as np
import pytest
import stim

from feed import (
    DecodingProblem,
    EnsembleConfig,
    FEEDDecoder,
    FreeEnergyConfig,
    FreeEnergyEstimator,
    energy,
)
from feed.candidate_generators.ensemble import EnsembleGenerator


def test_one_class_can_win_by_local_entropy():
    # The singleton with energy 1 wins by energy. Its competitor has two states at 1.3.
    # Repeated candidates must not count as extra states. A third class is above cutoff.
    weights = np.array([1, 1.3, 1.3, 1.6, 1.6])
    observable = [[0, 1, 1, 0, 0], [0, 0, 0, 1, 1]]
    p = DecodingProblem.from_matrices([[1] * 5], observable, 1 / (1 + np.exp(weights)), observable)
    c = FreeEnergyConfig(margin_gate=0, recombination_passes=0, valley_cutoff=0.4)
    words = np.eye(5, dtype=np.uint8)[[0, 0, 0, 1, 2, 3, 4]]
    result = FreeEnergyEstimator(p, c).estimate(words, syndrome=[1])
    assert result.logical_class == 1
    assert result.distinct_candidates == 5
    assert result.candidate_count == 7
    assert [v.states for v in result.classes] == [1, 2]
    for v in result.classes:
        assert v.local_free_energy == pytest.approx(v.saddle_energy - v.local_entropy)
    assert result.local_free_energy == pytest.approx(1.3 - np.log(2), abs=1e-6)
    assert energy(p, result.saddle_point) == pytest.approx(1.3)
    minimum = FreeEnergyEstimator(p, replace(c, adaptive_valleys=False, valley_min=True))
    assert minimum.estimate(words).logical_class == 0


def test_greedy_descent_preserves_class():
    p = DecodingProblem.from_matrices([[1, 1, 0], [0, 1, 1]], [[1, 1, 0]], 0.1, [[1, 1, 1]])
    e = np.array([1, 0, 1], np.uint8)
    low = FreeEnergyEstimator(p).greedy_descent(e)
    assert energy(p, low) < energy(p, e)
    np.testing.assert_array_equal(p.syndrome_of(low), p.syndrome_of(e))
    assert p.logical_class(low) == p.logical_class(e)


def test_different_syndromes_and_bad_shapes_are_rejected(random_problem):
    p = random_problem
    estimator = FreeEnergyEstimator(p)
    with pytest.raises(ValueError, match="syndrome"):
        estimator.estimate_supports([[], [0]])
    with pytest.raises(ValueError, match="syndrome"):
        estimator.estimate_supports([[]], syndrome=np.ones(p.num_checks))
    with pytest.raises(ValueError, match="duplicate"):
        estimator.estimate_supports([[1, 1]])
    with pytest.raises(ValueError, match="binary"):
        FEEDDecoder(p).decode(np.full(p.num_checks, 2))
    with pytest.raises(ValueError, match="syndrome"):
        FEEDDecoder(p).decode(np.zeros(p.num_checks + 1))
    with pytest.raises(ValueError, match="generator"):
        FEEDDecoder(p, generator="unknown")


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp", "hybrid"])
def test_stim_dem(generator):
    dem = stim.DetectorErrorModel("""
        error(0.03) D0 L1
        error(0.04) D1
        error(0.10) D0 D1 L0
        error(0.02) D0 L1
    """)
    d = FEEDDecoder.from_dem(dem, generator=generator)
    assert d.problem.num_mechanisms == 3
    syndromes = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.uint8)
    for s, e in zip(syndromes, d.decode_batch(syndromes), strict=True):
        result = d.decode_detailed(s)
        np.testing.assert_array_equal(e, result.correction)
        np.testing.assert_array_equal(d.problem.syndrome_of(e), s)
        np.testing.assert_array_equal(d.predict_observables(s), result.observables)
        assert result.logical_class == int(result.observables[0]) + 2 * int(result.observables[1])


@pytest.mark.parametrize("adaptive", [True, False])
def test_fused_and_separate_paths_match(adaptive, circuit_problem, rng):
    p = circuit_problem
    config = FreeEnergyConfig(adaptive_valleys=adaptive)
    dec = FEEDDecoder(p, free_energy=config)
    parallel = FEEDDecoder(p, free_energy=config, threads=2)
    for _ in range(20):
        s = p.syndrome_of(p.sample_error(rng))
        r = dec.decode_detailed(s)
        for w in r.candidates.dense(p.num_mechanisms):
            np.testing.assert_array_equal(p.syndrome_of(w), s)
        np.testing.assert_array_equal(r.correction, dec.decode(s))
        np.testing.assert_array_equal(r.correction, parallel.decode(s))
        assert r.estimate.logical_class == r.logical_class == p.logical_class(r.correction)


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp", "hybrid"])
def test_candidates_of_competing_classes(generator, capacity_problem):
    p = capacity_problem
    decoder = FEEDDecoder(p, generator=generator)
    rng = np.random.default_rng(821)
    competing = 0
    for _ in range(40):
        s = p.syndrome_of(p.sample_error(rng))
        pool = decoder.generator.generate(s)
        competing += len(set(p.logical_classes_of_supports(pool.supports))) > 1
        assert len({tuple(v) for v in pool.supports}) == len(pool)
        for candidate in pool.dense(p.num_mechanisms):
            np.testing.assert_array_equal(p.syndrome_of(candidate), s)
        result = decoder.estimator.estimate(pool, syndrome=s)
        np.testing.assert_array_equal(result.correction, decoder.decode(s))
    assert competing > 0


def test_recombination_classes(circuit_problem):
    rng = np.random.default_rng(23)
    p = circuit_problem
    limits = {
        k: FreeEnergyEstimator(
            p,
            FreeEnergyConfig(margin_gate=0.0, recombination_parents=2, recombination_classes=k),
        )
        for k in (None, 0, 1000)
    }
    fewer = 0
    generator = EnsembleGenerator(p, EnsembleConfig(max_runs=6, votes=99, agree_votes=99))
    for _ in range(40):
        pool = generator.generate(p.syndrome_of(p.sample_error(rng))).supports
        a = limits[None].estimate_supports(pool)
        b = limits[1000].estimate_supports(pool)  # more classes than there are: no limit
        np.testing.assert_array_equal(a.correction, b.correction)
        assert a.recombination_children == b.recombination_children
        c = limits[0].estimate_supports(pool)
        fewer += c.recombination_children < a.recombination_children
    assert fewer > 0
    with pytest.raises(ValueError, match="recombination_classes"):
        FreeEnergyConfig(recombination_classes=-1)
