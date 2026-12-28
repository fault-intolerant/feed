"""The generator of the decoder: by name or as an object."""

from dataclasses import replace
from typing import get_args

import numpy as np
import pytest
from conftest import sample_syndromes

from feed import (
    CandidatePool,
    DecodingProblem,
    EnsembleConfig,
    FEEDDecoder,
    FreeEnergyConfig,
    FreeEnergyEstimator,
)
from feed.candidate_generators.ensemble import EnsembleGenerator, GeneratorName


def test_three_generators(random_problem):
    assert set(get_args(GeneratorName)) == {"perturbed_bp", "relay_bp", "hybrid"}
    for name in get_args(GeneratorName):
        generator = FEEDDecoder(random_problem, generator=name).generator
        assert isinstance(generator, EnsembleGenerator)
        assert generator.config == EnsembleConfig.of(name)


def test_settings_through_the_decoder(circuit_problem, rng):
    p = circuit_problem
    config = EnsembleConfig(max_runs=5, shortlist=3, votes=4)
    decoder = FEEDDecoder(p, ensemble=config)
    assert decoder.generator.config == config
    searched = 0
    for s in sample_syndromes(p, 40, rng):
        r = decoder.decode_detailed(s)
        np.testing.assert_array_equal(r.correction, decoder.decode(s))
        pool = r.candidates
        assert pool.runs_used <= 5
        assert len(pool) <= pool.converged_runs + 3 * pool.posterior_osd_calls or not s.any()
        searched += pool.posterior_osd_calls > 0
    assert searched


@pytest.mark.parametrize("name", get_args(GeneratorName))
def test_generator_object_gives_the_same_decisions(circuit_problem, rng, name):
    p = circuit_problem
    # The settings of FEED in the object do not matter: those of the decoder must be used.
    settings = FreeEnergyConfig(recombination_passes=0, margin_gate=2.0)
    by_name = FEEDDecoder(p, generator=name, free_energy=settings)
    by_object = FEEDDecoder(
        p, generator=EnsembleGenerator(p, EnsembleConfig.of(name)), free_energy=settings
    )
    for s in sample_syndromes(p, 25, rng):
        np.testing.assert_array_equal(by_object.decode(s), by_name.decode(s))
        np.testing.assert_array_equal(by_object.decode_detailed(s).correction, by_name.decode(s))


@pytest.mark.parametrize("generator", get_args(GeneratorName))
def test_mechanisms_without_a_detector(generator):
    """Empty columns at the end, or no detector at all. A hardened standard library checks more."""
    unit = np.hstack([np.tile(np.eye(3, dtype=np.uint8), 12), np.zeros((3, 1), np.uint8)])
    for checks in (unit, np.zeros((0, 5), np.uint8)):
        m, n = checks.shape
        p = DecodingProblem.from_matrices(checks, np.ones((1, n), np.uint8), 0.05)
        decoder = FEEDDecoder(p, generator=generator)
        s = np.ones(m, np.uint8)
        correction = decoder.decode(s)
        np.testing.assert_array_equal(checks @ correction % 2, s)
        assert correction.sum() == m
        np.testing.assert_array_equal(decoder.decode_batch(np.array([s, s])), [correction] * 2)


def test_custom_generator(circuit_problem, random_problem, rng):
    class TwoWords:
        """The cheapest word of one run and the same word moved by a DEM stabilizer."""

        def __init__(self, problem):
            self.problem = problem
            self.inner = EnsembleGenerator(problem, EnsembleConfig(max_runs=1, shortlist=1))

        def generate(self, syndrome):
            a = self.inner.generate(syndrome).supports[0]
            move = self.problem.dem_stabilizers[[0]].indices
            return CandidatePool((a, np.setxor1d(a, move).astype(np.int32)), 1, 0)

    p = circuit_problem
    generator = TwoWords(p)
    decoder = FEEDDecoder(p, generator=generator)
    syndromes = sample_syndromes(p, 10, rng)
    for s in syndromes:
        expected = FreeEnergyEstimator(p).estimate(generator.generate(s), syndrome=s)
        np.testing.assert_array_equal(decoder.decode(s), expected.correction)
        np.testing.assert_array_equal(p.syndrome_of(decoder.decode(s)), s)
    np.testing.assert_array_equal(
        decoder.decode_batch(np.array(syndromes)), [decoder.decode(s) for s in syndromes]
    )
    for kwargs in ({"threads": 2}, {"votes_after_convergence": 2}, {"ensemble": EnsembleConfig()}):
        with pytest.raises(ValueError, match="given by name"):
            FEEDDecoder(p, generator=generator, **kwargs)
    with pytest.raises(ValueError, match="checks and observables"):
        FEEDDecoder(random_problem, generator=generator)


def test_ensemble_fits_the_generator(random_problem):
    for name in ("hybrid", "relay_bp"):
        with pytest.raises(ValueError, match=f"EnsembleConfig.{name}"):
            FEEDDecoder(random_problem, generator=name, ensemble=EnsembleConfig())
        config = replace(getattr(EnsembleConfig, name)(), shortlist=6)
        FEEDDecoder(random_problem, generator=name, ensemble=config)
