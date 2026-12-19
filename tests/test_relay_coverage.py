"""Incremental Relay candidate generation, including leg scheduling and attribution."""

from dataclasses import replace

import numpy as np
import pytest

from feed import DecodingProblem, FEEDDecoder, RelayBP, RelayBPConfig, _core


def two_columns(competing):
    return DecodingProblem.from_matrices([[1, 1]], [[0, int(competing)]], 0.1)


@pytest.mark.parametrize("competing", [False, True])
def test_extension_depends_on_logical_class_not_support(competing):
    p = two_columns(competing)
    schedule = np.array([[0.5, 0], [0, 0.5], [0.5, 0]])
    native = _core.RelayBP(p.to_core())
    raw = native.generate(
        np.ones(1, np.uint8), 0, 0.0, -0.24, 0.66, 0.9, 1, 1, 3, 2, schedule, competitive_nconv=3
    )
    assert raw.extended == competing
    assert raw.legs == (4 if competing else 3)
    assert [v.tolist() for v in raw.supports[:2]] == [[0], [1]]
    assert len(raw.supports) == (3 if competing else 2)


def test_failed_leg_reliabilities_are_usable_but_hard_decisions_are_not():
    p = two_columns(True)
    cfg = RelayBPConfig(
        pre_iter=1,
        set_max_iter=1,
        num_sets=2,
        gamma0=0,
        gamma_interval=(0.0, 0.01),
        posterior_osd=2,
        fallback="raise",
    )
    pool = RelayBP(p, cfg).generate([1])
    assert pool.relay_legs == 3
    assert pool.relay_convergences == pool.relay_unique == 0
    assert pool.posterior_osd_calls == 2
    assert not pool.fallback_used
    assert {tuple(x) for x in pool.supports} == {(0,), (1,)}
    for e in pool.dense(p.num_mechanisms):
        np.testing.assert_array_equal(p.syndrome_of(e), [1])
    with pytest.raises(RuntimeError, match="converged"):
        RelayBP(p, replace(cfg, posterior_osd=0)).generate([1])


def test_save_only_low_residuals_with_stable_ties(random_problem, rng):
    p = random_problem
    engine = _core.RelayBP(p.to_core())
    s = p.syndrome_of(p.sample_error(rng))
    schedule = rng.uniform(-0.24, 0.66, size=(15, p.num_mechanisms))

    def run(k):
        return engine.generate(
            s, 0, 0.125, -0.24, 0.66, 0.9, 6, 6, 15, 16, schedule, posterior_osd=k
        )

    all_legs = run(16)
    few = run(3)
    assert len(all_legs.residuals) > 3
    assert sorted(all_legs.residuals)[:3] == few.residuals
    np.testing.assert_array_equal(all_legs.posteriors[:3], few.posteriors)
    for rank, posterior in zip(few.residuals, few.posteriors, strict=True):
        e = (posterior <= 0).astype(np.uint8)
        assert rank == np.count_nonzero(p.syndrome_of(e) != s)
        assert rank > 0
    assert all_legs.converged_legs == few.converged_legs


def test_shortlist_preserves_relay_prefix_and_resets(capacity_problem, rng):
    p = capacity_problem
    cfg = RelayBPConfig(
        pre_iter=4,
        set_max_iter=4,
        num_sets=10,
        stop_nconv=3,
        competitive_nconv=7,
        trajectories=2,
        seed=121,
    )
    pure = RelayBP(p, cfg)
    projected = RelayBP(p, replace(cfg, posterior_osd=2))
    mixed = 0
    for _ in range(20):
        s = p.syndrome_of(p.sample_error(rng))
        a = pure.generate(s)
        b = projected.generate(s)
        assert a.relay_iterations == b.relay_iterations
        assert a.relay_unique == b.relay_unique
        assert a.relay_convergences == b.relay_convergences
        assert a.relay_extended == b.relay_extended
        assert b.posterior_osd_calls <= 4
        if not a.fallback_used and s.any():
            assert [x.tobytes() for x in b.supports[: b.relay_unique]] == [
                x.tobytes() for x in a.supports
            ]
            mixed += int(len(b) > len(a))
        assert len(b) == len({tuple(x) for x in b.supports})
        for word in b.dense(p.num_mechanisms):
            np.testing.assert_array_equal(p.syndrome_of(word), s)
    assert mixed > 0


def test_projection_guardrails_and_zero_syndrome(capacity_problem):
    p = capacity_problem
    for kw in (
        {"competitive_nconv": 5},
        {"competitive_nconv": 2.5},
        {"posterior_osd": -1},
        {"posterior_osd": True},
        {"backend": "upstream", "posterior_osd": 2},
        {"backend": "upstream", "competitive_nconv": 8},
    ):
        with pytest.raises(ValueError):
            RelayBPConfig(**kw)
    pool = RelayBP(p, RelayBPConfig(posterior_osd=2)).generate(np.zeros(p.num_checks))
    assert pool.relay_unique == pool.posterior_osd_calls == 0
    assert not pool.fallback_used


def test_projected_profile_and_detailed_path(capacity_problem, rng):
    cfg = RelayBPConfig.projected()
    assert cfg == RelayBPConfig(
        num_sets=12,
        pre_iter=40,
        set_max_iter=24,
        stop_nconv=3,
        competitive_nconv=10,
        posterior_osd=4,
    )
    decoder = FEEDDecoder(capacity_problem, generator="hybrid", relay=cfg)
    for _ in range(12):
        syndrome = capacity_problem.syndrome_of(capacity_problem.sample_error(rng))
        result = decoder.decode_detailed(syndrome)
        np.testing.assert_array_equal(decoder.decode(syndrome), result.correction)
        np.testing.assert_array_equal(capacity_problem.syndrome_of(result.correction), syndrome)
        assert result.candidates.posterior_osd_calls <= 4
