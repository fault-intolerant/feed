"""The history statistics affect only OSD and never feed back into BP."""

from dataclasses import replace

import numpy as np
import pytest

from feed import DecodingProblem, FEEDDecoder, RelayBP, RelayBPConfig, _core
from feed.candidate_generators.relay_bp import _ORDERINGS


def test_reliability_against_truncated_prefixes(random_problem, rng):
    # An isolated unsatisfied row keeps the leg running for every requested prefix.
    p = random_problem
    p = DecodingProblem.from_matrices(
        np.vstack([p.checks.toarray(), np.zeros(p.num_mechanisms)]), p.observables, p.priors
    )
    s = p.syndrome_of(p.sample_error(rng))
    s[-1] = 1
    relay = _core.RelayBP(p.to_core())

    def trial(length, mode):
        result = relay.generate(
            s,
            0,
            0.125,
            -0.24,
            0.66,
            0.9,
            length,
            10,
            0,
            1,
            posterior_osd=1,
            ordering=_ORDERINGS[mode],
        )
        assert result.iterations == length
        return result.posteriors[0]

    trace = np.array([trial(t, "final") for t in range(1, 11)])
    residual = [np.count_nonzero(p.syndrome_of((v <= 0).astype(np.uint8)) != s) for v in trace]
    assert np.any(trace < 0)
    expected = {
        "sum": trace.sum(axis=0),
        "min": trace.min(axis=0),
        "best": trace[np.argmin(residual)],
        "blend": 0.5 * (trace.min(axis=0) + trace.mean(axis=0)),
    }
    for name, order in expected.items():
        np.testing.assert_allclose(trial(10, name), order, rtol=1e-14, atol=1e-14)


def test_reset_control_and_leg_local_history():
    m = DecodingProblem.from_matrices([[1, 1]], [[0, 1]], 0.1)
    relay = _core.RelayBP(m.to_core())
    s = np.array([1], np.uint8)
    # The initial posterior is symmetric. In leg 1, the asymmetry only matters
    # on the first iteration if the initial posterior is carried forward.
    g = np.array([[0.5, 0.0], [0.0, 0.5]])

    def run(carry):
        return relay.generate(
            s,
            0,
            0.0,
            -0.24,
            0.66,
            0.9,
            1,
            1,
            2,
            3,
            g,
            posterior_osd=3,
            ordering=_ORDERINGS["sum"],
            carry_posterior=carry,
        )

    assert run(True).converged_legs == [1, 2]
    reset = run(False)
    assert not reset.supports
    assert len(reset.posteriors) == 3
    for v in reset.posteriors:
        np.testing.assert_allclose(v, 0.1 * m.weights)


def test_same_bp_history_and_legal_projections(capacity_problem, rng):
    m = capacity_problem
    cfg = RelayBPConfig.reliability()
    engines = [RelayBP(m, replace(cfg, ordering=mode)) for mode in _ORDERINGS]
    for _ in range(16):
        s = m.syndrome_of(m.sample_error(rng))
        pools = [g.generate(s) for g in engines]
        reference = pools[0]
        for pool in pools:
            assert pool.relay_iterations == reference.relay_iterations
            assert pool.relay_convergences == reference.relay_convergences
            assert pool.relay_convergences + pool.posterior_osd_calls == pool.relay_legs
            assert pool.relay_iterations <= 40
            assert pool.relay_unique == reference.relay_unique
            assert [tuple(a) for a in pool.supports[: pool.relay_unique]] == [
                tuple(a) for a in reference.supports[: reference.relay_unique]
            ]
            for e in pool.dense(m.num_mechanisms):
                np.testing.assert_array_equal(m.syndrome_of(e), s)
    assert FEEDDecoder(m).generator.__class__.__name__ == "PerturbedBP"


def test_invalid_combinations():
    with pytest.raises(ValueError, match="ordering"):
        RelayBPConfig(ordering="unknown")
    with pytest.raises(ValueError, match="posterior_osd"):
        RelayBPConfig(ordering="sum")
    with pytest.raises(ValueError, match="native"):
        RelayBPConfig(backend="upstream", carry_posterior=False)
