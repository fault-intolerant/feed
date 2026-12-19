"""Public FEED selectors and compatibility with explicit posterior projections."""

from typing import get_args

import numpy as np
import pytest
import stim
from conftest import sample_syndromes

from feed import (
    CandidatePool,
    FEEDDecoder,
    FreeEnergyConfig,
    FreeEnergyEstimator,
    Hybrid,
    PerturbedBP,
    PerturbedBPConfig,
    RelayBP,
    RelayBPConfig,
)
from feed.decoder import GeneratorName


def test_three_generators_and_no_implicit_hybrid(random_problem):
    assert set(get_args(GeneratorName)) == {"perturbed_bp", "relay_bp", "hybrid"}
    default = FEEDDecoder(random_problem).generator
    assert isinstance(default, PerturbedBP)
    assert default.config == PerturbedBPConfig(25, 15, 1.0)
    raw = FEEDDecoder(random_problem, generator="relay_bp").generator
    assert type(raw) is RelayBP
    assert raw.config == RelayBPConfig()
    assert (raw.config.stop_nconv, raw.config.competitive_nconv) == (5, 10)
    assert raw.config.posterior_osd == 0
    hybrid = FEEDDecoder(random_problem, generator="hybrid").generator
    assert isinstance(hybrid, Hybrid)
    assert hybrid.config == RelayBPConfig.reliability()
    assert hybrid.config.ordering == "sum"
    assert hybrid.config.pre_iter == hybrid.config.set_max_iter == 10
    assert hybrid.config.num_sets + 1 == hybrid.config.posterior_osd == 4


@pytest.mark.parametrize("preset", ["feed", "fixed"])
@pytest.mark.parametrize("cfg", [None, RelayBPConfig.projected()])
def test_hybrid_matches_explicit_projection(preset, cfg):
    dem = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D0")
    new = FEEDDecoder.from_dem(dem, generator="hybrid", relay=cfg, preset=preset)
    expected = cfg or RelayBPConfig.reliability()
    old = FEEDDecoder(new.problem, generator="relay_bp", relay=expected, preset=preset)
    assert new.generator.config == expected
    for syndrome in ([1], [0]):
        a = new.decode_detailed(syndrome)
        b = RelayBP(new.problem, expected).generate(syndrome)
        assert a.candidates.posterior_osd_calls == b.posterior_osd_calls
        assert a.candidates.fallback_used == b.fallback_used
        assert [x.tolist() for x in a.candidates.supports] == [x.tolist() for x in b.supports]
        np.testing.assert_array_equal(a.correction, old.decode(syndrome))
        np.testing.assert_array_equal(a.correction, new.decode(syndrome))
        np.testing.assert_array_equal(new.problem.syndrome_of(a.correction), syndrome)


def test_hybrid_requires_projections_and_single_worker(random_problem):
    with pytest.raises(ValueError, match="posterior_osd"):
        FEEDDecoder(random_problem, generator="hybrid", relay=RelayBPConfig())
    with pytest.raises(ValueError, match="single worker"):
        FEEDDecoder(random_problem, generator="hybrid", workers=2)
    with pytest.raises(ValueError, match="perturbed"):
        FEEDDecoder(random_problem, generator="hybrid", perturbed=PerturbedBPConfig())


def test_paper_settings_through_the_decoder(circuit_problem, rng):
    p = circuit_problem
    cfg = PerturbedBPConfig(max_runs=5, shortlist=3, votes=4)
    decoder = FEEDDecoder(p, perturbed=cfg)
    direct = PerturbedBP(p, max_runs=5, shortlist=3, votes=4)
    assert decoder.generator.config == direct.config == cfg
    # Arguments of the generator take precedence over its config.
    assert PerturbedBP(p, config=cfg, votes=2).config == PerturbedBPConfig(
        max_runs=5, shortlist=3, votes=2
    )
    searched = 0
    for s in sample_syndromes(p, 40, rng):
        r = decoder.decode_detailed(s)
        np.testing.assert_array_equal(r.correction, decoder.decode(s))
        assert r.candidates.runs_used <= 5
        if not r.candidates.direct_bp:
            searched += 1
            assert len(r.candidates) == 3 * r.candidates.runs_used
    assert searched
    for field in ("max_runs", "shortlist", "votes"):
        with pytest.raises(ValueError, match=field):
            PerturbedBPConfig(**{field: 0})


@pytest.mark.parametrize("name", get_args(GeneratorName))
def test_generator_object_gives_the_same_decisions(circuit_problem, rng, name):
    p = circuit_problem
    # The object carries no FEED settings: those of the decoder must be used.
    settings = FreeEnergyConfig(recombination_passes=0, margin_gate=2.0)
    by_name = FEEDDecoder(p, generator=name, free_energy=settings)
    made = {"perturbed_bp": PerturbedBP, "relay_bp": RelayBP, "hybrid": Hybrid}[name](p)
    by_object = FEEDDecoder(p, generator=made, free_energy=settings)
    for s in sample_syndromes(p, 25, rng):
        np.testing.assert_array_equal(by_object.decode(s), by_name.decode(s))
        np.testing.assert_array_equal(by_object.decode_detailed(s).correction, by_name.decode(s))


def test_custom_generator(circuit_problem, random_problem, rng):
    class TwoWords:
        """The cheapest word of one BP-OSD run and the same word moved by a DEM stabilizer."""

        def __init__(self, problem):
            self.problem = problem
            self.inner = PerturbedBP(problem, max_runs=1, shortlist=1)

        def generate(self, syndrome):
            a = self.inner.generate(syndrome).supports[0]
            move = self.problem.dem_stabilizers[[0]].indices
            return CandidatePool((a, np.setxor1d(a, move).astype(np.int32)), 1, 0)

    p = circuit_problem
    generator = TwoWords(p)
    decoder = FEEDDecoder(p, generator=generator)
    for s in sample_syndromes(p, 10, rng):
        expected = FreeEnergyEstimator(p).estimate(generator.generate(s), syndrome=s)
        np.testing.assert_array_equal(decoder.decode(s), expected.correction)
        np.testing.assert_array_equal(p.syndrome_of(decoder.decode(s)), s)
    for kwargs in (
        {"workers": 2},
        {"votes_after_convergence": 2},
        {"perturbed": PerturbedBPConfig()},
        {"relay": RelayBPConfig()},
    ):
        with pytest.raises(ValueError, match="given by name"):
            FEEDDecoder(p, generator=generator, **kwargs)
    with pytest.raises(ValueError, match="checks and observables"):
        FEEDDecoder(random_problem, generator=generator)
