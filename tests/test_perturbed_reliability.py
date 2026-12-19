"""Check serial BP trajectories, OSD ordering, stopping and native fusion separately."""

from dataclasses import replace

import numpy as np
import pytest
import stim
from scipy.sparse import csr_array

from feed import FEEDDecoder, PerturbedBP, PerturbedBPConfig, _core
from feed.config import SearchSettings, restart_runs


def engine(p, run, steps):
    rows = csr_array(p.checks)
    return _core.SerialMinSum(
        rows.indptr,
        rows.indices,
        run.perturbed(p.priors),
        run.scaling,
        steps,
        run.schedule(p.num_mechanisms),
    )


@pytest.mark.parametrize("fixture", ["capacity_problem", "random_problem", "circuit_problem"])
@pytest.mark.parametrize("decay", [0.0, 0.6, 0.9, 1.0])
def test_prefix_replay_matches_accumulator_without_changing_bp(request, fixture, decay, rng):
    m = request.getfixturevalue(fixture)
    run = restart_runs(2)[1]
    bp = engine(m, run, 8)
    bp.set_llr_decay(decay)
    prefixes = [engine(m, run, k) for k in range(1, 9)]
    for _ in range(5):
        s = m.syndrome_of(m.sample_error(rng))
        history = None
        for ref in prefixes:
            success = ref.decode(s)
            history = (
                ref.posterior_llrs if history is None else decay * history + ref.posterior_llrs
            )
            if success:
                break
        assert bp.decode(s) == success
        assert bp.iterations == ref.iterations
        np.testing.assert_array_equal(bp.hard_decision, ref.hard_decision)
        assert bp.posterior_llrs.tobytes() == ref.posterior_llrs.tobytes()
        np.testing.assert_array_equal(bp.osd_reliability, history)


def test_osd_uses_temporal_vector_and_resets_on_restart(random_problem, rng):
    p = random_problem
    cfg = PerturbedBPConfig(first_iterations=6, restart_iterations=4, llr_decay=0.9)
    gen = PerturbedBP(p, max_runs=2, votes=2, unanimous_stop=None, config=cfg)
    search = _core.OsdSearch(
        p.to_core(), SearchSettings(pair_columns=60, degeneracy_score=False).to_core()
    )
    checked = 0
    for _ in range(20):
        s = p.syndrome_of(p.sample_error(rng))
        r = gen._native.decode(s, keep_shortlists=True, estimate=False)
        total = 0
        for i, run in enumerate(restart_runs(2)[: r.runs_used]):
            bp = engine(p, run, 4 if i else 6)
            bp.set_llr_decay(0.9)
            success = bp.decode(s)
            total += bp.iterations
            if success:
                break
            expected = search.search_shortlist(s, bp.osd_reliability)
            got = [w for w, j in zip(r.shortlists, r.shortlist_runs, strict=True) if i == j]
            assert [tuple(w.support) for w in got] == [tuple(w.support) for w in expected]
            if i:
                checked += 1
        assert total == r.bp_iterations
    assert checked > 0


@pytest.mark.parametrize(
    "cfg",
    [
        PerturbedBPConfig(),
        PerturbedBPConfig(55, 25, 0.0),
        PerturbedBPConfig(15, 10, 1.0),
        PerturbedBPConfig(25, 15, 0.9),
    ],
)
def test_temporal_serial_parallel_and_diagnostics(circuit_problem, cfg, rng):
    p = circuit_problem
    single = FEEDDecoder(p, perturbed=cfg)
    parallel = FEEDDecoder(p, perturbed=cfg, workers=3)
    for _ in range(15):
        s = p.syndrome_of(p.sample_error(rng))
        result = single.decode_detailed(s)
        other = parallel.decode_detailed(s)
        np.testing.assert_array_equal(single.decode(s), result.correction)
        np.testing.assert_array_equal(other.correction, result.correction)
        assert result.candidates.runs_used == other.candidates.runs_used
        assert result.candidates.bp_iterations == other.candidates.bp_iterations
        assert (
            result.candidates.bp_iterations
            <= cfg.first_iterations + (result.candidates.runs_used - 1) * cfg.restart_iterations
        )


def test_settings_and_constructor():
    dem = stim.DetectorErrorModel("error(0.1) D0 L0")
    cfg = PerturbedBPConfig()
    assert FEEDDecoder.from_dem(dem).generator.config == cfg
    assert (
        FEEDDecoder.from_dem(dem, perturbed=replace(cfg, llr_decay=0)).generator.config.llr_decay
        == 0
    )
    with pytest.raises(ValueError, match="perturbed"):
        FEEDDecoder.from_dem(dem, perturbed=cfg, generator="relay_bp")
    for kwargs in (
        {"llr_decay": float("nan")},
        {"llr_decay": -0.1},
        {"llr_decay": 1.1},
        {"first_iterations": 0},
        {"restart_iterations": 1.5},
    ):
        with pytest.raises(ValueError):
            replace(cfg, **kwargs)
