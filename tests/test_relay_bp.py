"""Check trajectory semantics, pool contents and the optional external reference."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from feed import DecodingProblem, FEEDDecoder, RelayBP, RelayBPConfig, _core


def test_collect_all_single_trajectory_and_reset(capacity_problem):
    p = capacity_problem
    cfg = RelayBPConfig(trajectories=1, num_sets=30, stop_nconv=8, seed=123)
    g = RelayBP(p, cfg)
    rng = np.random.default_rng(821)
    diverse = False
    for _ in range(30):
        s = p.syndrome_of(p.sample_error(rng))
        if not s.any():
            continue
        pool = g.generate(s)
        assert pool.runs_used == 1
        assert pool.relay_legs <= 31
        assert pool.relay_convergences <= 8
        if pool.fallback_used:
            assert pool.relay_convergences == 0
            continue
        assert pool.converged_runs == 1
        assert len(pool) <= pool.relay_convergences
        assert pool.relay_legs == 31 or pool.relay_convergences == 8
        for e in pool.dense(p.num_mechanisms):
            np.testing.assert_array_equal(p.syndrome_of(e), s)
        if len(set(p.logical_classes_of_supports(pool.supports))) > 1:
            diverse = True
            g.generate(p.syndrome_of(p.sample_error(rng)))
            again = g.generate(s)
            np.testing.assert_array_equal(
                again.dense(p.num_mechanisms), pool.dense(p.num_mechanisms)
            )
            assert again.relay_iterations == pool.relay_iterations
            break
    assert diverse


def test_a_repeated_solution_is_one_configuration():
    p = DecodingProblem.from_matrices([[1, 1]], [[0, 1]], [0.01, 0.2])
    g = RelayBP(p, RelayBPConfig(gamma_interval=(0, 0.01), stop_nconv=5, trajectories=2))
    pool = g.generate([1])
    assert len(pool) == 1
    assert pool.relay_convergences == 10
    assert pool.relay_legs == 10
    assert pool.converged_runs == 2
    assert not pool.fallback_used


@pytest.mark.parametrize("fallback", ["raise", "osd1", "perturbed_bp"])
def test_all_legs_fail_with_equal_priors(fallback):
    # With tiny memory and one step per leg both posteriors stay positive.
    p = DecodingProblem.from_matrices([[1, 1]], [[0, 1]], 0.1)
    cfg = RelayBPConfig(
        pre_iter=1,
        set_max_iter=1,
        num_sets=2,
        gamma0=0.0,
        gamma_interval=(0.0, 0.01),
        fallback=fallback,
    )
    d = FEEDDecoder(p, generator="relay_bp", relay=cfg)
    if fallback == "raise":
        with pytest.raises(RuntimeError, match="converged"):
            d.decode([1])
    else:
        r = d.decode_detailed([1])
        assert r.candidates.fallback_used
        assert r.candidates.relay_convergences == 0
        assert r.candidates.relay_iterations == 3
        np.testing.assert_array_equal(p.syndrome_of(r.correction), [1])
        np.testing.assert_array_equal(r.correction, d.decode([1]))


@pytest.mark.parametrize("alpha", [1.0, 0.9])
@pytest.mark.parametrize("fixture", ["capacity_problem", "circuit_problem"])
def test_upstream_f64_with_shared_memory_schedule(request, fixture, alpha):
    upstream = pytest.importorskip("relay_bp")
    p = request.getfixturevalue(fixture)
    m = csr_matrix(p.checks)
    engine = _core.RelayBP(p.to_core())
    rng = np.random.default_rng(7112)
    # Version 0.2.2 uses explicit_gammas[leg % rows] for legs starting at one.
    for _ in range(12):
        s = p.syndrome_of(p.sample_error(rng))
        table = rng.uniform(-0.24, 0.66, (7, p.num_mechanisms))
        kw = dict(pre_iter=8, set_max_iter=18, num_sets=7, stop_nconv=3, alpha=alpha, gamma0=0.125)
        native = engine.generate(s, seed=0, low=-0.24, high=0.66, schedule=table, **kw)
        reference = upstream.RelayDecoderF64(
            m, p.priors, explicit_gammas=np.roll(table, 1, axis=0), **kw
        ).decode_detailed(s)
        assert reference.iterations == native.iterations
        assert reference.success == bool(native.supports)
        if native.supports:
            best = min(native.supports, key=lambda a: sum(p.weights[a]))
            np.testing.assert_array_equal(np.flatnonzero(reference.decoding), best)
            for leg, support in zip(native.converged_legs, native.supports, strict=True):
                assert 0 <= leg <= 7
                e = np.zeros(p.num_mechanisms, np.uint8)
                e[support] = 1
                np.testing.assert_array_equal(s, p.syndrome_of(e))


def test_native_validation_and_zero(capacity_problem):
    p = capacity_problem
    cfg = RelayBPConfig()
    for kw in (
        dict(alpha=0),
        dict(trajectories=0),
        dict(seed=-1),
        dict(num_sets=-1),
        dict(stop_nconv=0),
        dict(backend="oops"),
        dict(gamma_interval=(0.5, 0.5)),
    ):
        with pytest.raises(ValueError):
            replace(cfg, **kw)
    g = RelayBP(p)
    with pytest.raises(ValueError):
        g.generate(np.ones(p.num_checks) * 2)
    pool = g.generate(np.zeros(p.num_checks))
    assert pool.relay_legs == 0
    assert len(pool) == 1
    assert not pool.supports[0].size
    with pytest.raises(ValueError, match="schedule"):
        g._native.generate(
            np.zeros(p.num_checks),
            0,
            0.125,
            -0.24,
            0.66,
            1.0,
            8,
            18,
            5,
            3,
            np.zeros((4, p.num_mechanisms)),
        )


def test_one_leg_can_succeed_only_with_the_previous_posterior():
    # Symmetric priors, one iteration per leg. The initial leg fails, then the
    # carried posterior and opposing memory fields select alternating solutions.
    p = DecodingProblem.from_matrices([[1, 1]], [[0, 1]], 0.1)
    solver = _core.RelayBP(p.to_core())
    schedule = np.array([[0.5, 0], [0, 0.5], [0.5, 0]])
    s = np.array([1], np.uint8)
    raw = solver.generate(s, 0, 0.0, -0.24, 0.66, 0.9, 1, 1, 3, 3, schedule)
    assert raw.converged_legs == [1, 2, 3]
    assert [v.tolist() for v in raw.supports] == [[0], [1], [0]]
    assert raw.iterations == 4
    assert raw.legs == 4
    prefix = solver.generate(s, 0, 0.0, -0.24, 0.66, 0.9, 1, 1, 3, 2, schedule)
    assert prefix.converged_legs == [1, 2]
    assert prefix.iterations == 3
