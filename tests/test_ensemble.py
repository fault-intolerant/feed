"""LaneBP against a plain implementation, and that a result does not depend on what else is decoded."""

from dataclasses import replace

import numpy as np
import pytest

from feed import DecodingProblem, EnsembleConfig, FEEDDecoder, _core
from feed.candidate_generators import logical_errors
from feed.candidate_generators.logical_errors import light_logical_error, num_faults
from feed.codes import BIVARIATE_BICYCLE_CODES
from feed.config import FreeEnergyConfig, SearchSettings


def build(problem, weights, scalings, gammas=None, threads=1, **changes):
    settings = {
        "max_iterations": 9,
        "patience": 0,
        "chains": 0,
        "search_every": 0,
        "votes": 1000,
        "agree_votes": 1000,
        "lone_votes": 1000,
        "gap": 10.0,
        "search_after": 0,
        "votes_after_convergence": 1000,
        "idle_runs": 0,
        "long_patience": 0,
        "scatter": 0.15,
    }
    search = SearchSettings(pair_columns=60, shortlist=12)
    return _core.Ensemble(
        problem.to_core(),
        search.to_core(),
        FreeEnergyConfig().to_core(),
        _core.EnsembleSettings(**(settings | changes)),
        np.asarray(weights, np.float32),
        None if gammas is None else np.asarray(gammas, np.float32),
        scalings=np.asarray(scalings, np.float32),
        threads=threads,
    )


def reference(checks, syndrome, weights, scaling, iterations, gamma=None, posterior=None):
    """Check-serial min-sum in single precision with explicit messages, one row after the other."""
    f = np.float32
    scaling = f(scaling)
    rows = [np.flatnonzero(row) for row in checks]
    messages = [np.zeros(len(row), f) for row in rows]
    weights = np.asarray(weights, f)
    llrs = weights.copy() if posterior is None else np.asarray(posterior, f).copy()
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
            return t, np.flatnonzero(word), llrs
    return iterations, None, llrs


@pytest.mark.parametrize("memory", [False, True])
def test_against_explicit_messages(capacity_problem, memory):
    p = capacity_problem
    n, runs = p.num_mechanisms, 11
    rng = np.random.default_rng(5)
    weights = p.weights * rng.uniform(0.8, 1.2, (runs, n))
    gammas = rng.uniform(-0.24, 0.66, (runs, n)) if memory else None
    scalings = np.resize([0.85, 0.7, 0.8], runs)
    chains = 3 if memory else 0
    native = build(p, weights, scalings, gammas, chains=chains)
    checks = p.checks.toarray().astype(int)
    for _ in range(12):
        s = p.syndrome_of(p.sample_error(rng))
        if not s.any():
            continue
        iterations, converged, ends, words = 0, 0, [], set()
        for r in range(runs):
            first = r < max(1, chains)
            used, support, llrs = reference(
                checks,
                s,
                weights[r],
                scalings[r],
                9,
                None if gammas is None else gammas[r],
                ends[r - chains] if memory and not first else None,
            )
            ends.append(llrs)
            iterations += used
            converged += support is not None
            if support is not None:
                words.add(tuple(support))
        result = native.decode(s)
        assert (result.runs_used, result.bp_iterations, result.converged_runs) == (
            runs,
            iterations,
            converged,
        )
        if converged:  # no search then, and without DEM stabilizers no descent
            assert {tuple(w.support) for w in native.words()} == words


@pytest.mark.parametrize("chains", [0, 3])
def test_a_result_depends_only_on_the_syndrome(random_problem, chains):
    p = random_problem
    rng = np.random.default_rng(6)
    runs = 13
    weights = p.weights * rng.uniform(0.8, 1.2, (runs, p.num_mechanisms))
    gammas = rng.uniform(-0.24, 0.66, weights.shape)
    changes = {"votes": 4, "agree_votes": 2, "lone_votes": 2, "votes_after_convergence": 2}
    changes |= {"search_every": 2, "chains": chains}
    native = build(p, weights, np.full(runs, 0.8), gammas, **changes)
    syndromes = np.array([p.syndrome_of(p.sample_error(rng)) for _ in range(60)])
    single = np.zeros((60, p.num_mechanisms), np.uint8)
    for word, s in zip(single, syndromes, strict=True):
        word[native.decode(s).support] = 1
        np.testing.assert_array_equal(p.syndrome_of(word), s)
    order = rng.permutation(60)
    for threads in (1, 2, 5):
        native = build(p, weights, np.full(runs, 0.8), gammas, threads, **changes)
        np.testing.assert_array_equal(native.decode_batch(syndromes), single)
        np.testing.assert_array_equal(native.decode_batch(syndromes[order]), single[order])


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp", "hybrid"])
def test_every_generator(random_problem, circuit_problem, generator):
    rng = np.random.default_rng(7)
    for p in (random_problem, circuit_problem):
        decoder = FEEDDecoder(p, generator=generator, threads=3)
        syndromes = np.array([p.syndrome_of(p.sample_error(rng)) for _ in range(40)])
        batch = decoder.decode_batch(syndromes)
        flips = decoder.predict_observables_batch(syndromes)
        for s, word, flip in zip(syndromes, batch, flips, strict=True):
            np.testing.assert_array_equal(p.syndrome_of(word), s)
            np.testing.assert_array_equal(decoder.decode(s), word)
            np.testing.assert_array_equal(p.observables_of(word), flip)
            detail = decoder.decode_detailed(s)  # the estimator called on the pool
            np.testing.assert_array_equal(detail.correction, word)
            pool = detail.candidates
            if generator == "relay_bp" and pool.posterior_osd_calls:
                # only if the first four runs have failed
                assert pool.converged_runs <= pool.runs_used - 4
        if generator == "relay_bp":  # without OSD, unless no run converges
            config = replace(EnsembleConfig.relay_bp(), search_every=0)
            pure = FEEDDecoder(p, generator=generator, ensemble=config)
            for s in syndromes:
                pool = pure.decode_detailed(s).candidates
                assert pool.posterior_osd_calls == (0 if pool.converged_runs or not s.any() else 1)


def test_a_run_ends_without_progress(random_problem):
    p = random_problem
    weights = np.tile(p.weights, (1, 1))
    rng = np.random.default_rng(8)
    long = build(p, weights, [0.9], max_iterations=60)
    short = build(p, weights, [0.9], max_iterations=60, patience=4)
    saved = 0
    for _ in range(80):
        s = p.syndrome_of(p.sample_error(rng))
        if not s.any():
            continue
        a, b = long.decode(s), short.decode(s)
        assert b.bp_iterations <= a.bp_iterations
        if b.converged_runs:
            assert a.bp_iterations == b.bp_iterations
        saved += a.bp_iterations - b.bp_iterations
    assert saved > 0


def test_arguments(random_problem):
    p = random_problem
    with pytest.raises(ValueError, match="threads must be at least 1"):
        build(p, p.weights[None], [0.9], threads=0)
    for bad in (
        {"max_runs": 0},
        {"shortlist": 0},
        {"votes": 0},
        {"noise": 1.0},
        {"early_noise": -0.1},
        {"votes_after_convergence": -1},
        {"scaling": 0.0},
        {"chains": 2},
        {"gap": -1.0},
        {"scatter": 2.0},
    ):
        with pytest.raises(ValueError):
            EnsembleConfig(**bad)
    with pytest.raises(ValueError, match="no error has this syndrome"):
        checks = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1]], np.uint8)
        q = type(p).from_matrices(checks, np.array([[1, 0, 0]], np.uint8), 0.1)
        FEEDDecoder(q).decode(np.array([1, 0, 0], np.uint8))


def runs_needed(runs, votes, agree_votes, lone_votes, gap, votes_after_convergence, idle_runs):
    """The stopping rule, from (converged, words) of every run on its own."""
    tally, lowest, found_by_convergence = {}, {}, set()
    many = votes_after_convergence > 1
    cheapest, found = np.inf, 0
    for used, (converged, words) in enumerate(runs, 1):
        best = min(words, key=lambda word: word.cost)
        for word in words:
            tally.setdefault(word.label, 0)
            lowest[word.label] = min(lowest.get(word.label, np.inf), word.cost)
        if converged:
            found_by_convergence.add(best.label)
        tally[best.label] += max(agree_votes, lone_votes) if converged and not many else 1
        if best.cost < cheapest:
            cheapest, found = best.cost, used
        lead = min(lowest, key=lowest.get)
        others = [label for label in lowest if label != lead]
        far = all(lowest[k] - lowest[lead] >= gap and tally[k] == 0 for k in others)
        limits = [votes, lone_votes, agree_votes]
        if many and lead in found_by_convergence:
            v = votes_after_convergence
            limits = [max(votes, v), v, max(agree_votes, v)]
        if (
            tally[lead] >= limits[0]
            or (not others and tally[lead] >= limits[1])
            or (others and far and tally[lead] >= limits[2])
            or (idle_runs and used - found >= max(idle_runs, found))
        ):
            return used
    return len(runs)


def test_stopping_rule(circuit_problem):
    p = circuit_problem
    rng = np.random.default_rng(9)
    runs = 24
    weights = p.weights * rng.uniform(0.6, 1.4, (runs, p.num_mechanisms))
    alone = [build(p, weights[r : r + 1], [0.9], search_every=1) for r in range(runs)]
    settings = ("votes", "agree_votes", "lone_votes", "gap", "votes_after_convergence", "idle_runs")
    rules = [
        dict(zip(settings, values, strict=True))
        for values in (
            (8, 3, 3, 10.0, 3, 0),
            (8, 3, 3, 4.0, 0, 0),
            (30, 25, 25, 10.0, 25, 5),
            # the default with other votes after convergence
            *((8, 5, 4, 10.0, v, 0) for v in (0, 1, 2, 4, 9)),
        )
    ]
    natives = [build(p, weights, [0.9] * runs, search_every=1, **rule) for rule in rules]
    seen = [set() for _ in rules]
    for _ in range(80):
        s = p.syndrome_of(p.sample_error(rng))
        if not s.any():
            continue
        each = [(d.decode(s).converged_runs == 1, d.words()) for d in alone]
        for k, (rule, native) in enumerate(zip(rules, natives, strict=True)):
            expected = runs_needed(each, **rule)
            assert native.decode(s).runs_used == expected
            seen[k].add(expected)
    assert all(len(values) > 1 for values in seen)
    assert seen[3] == seen[4]  # 0 and 1 are the same rule
    assert min(seen[3]) == 1 and min(seen[5]) == 2 and min(seen[7]) == 4


@pytest.mark.parametrize(
    ("generator", "changes"),
    [
        ("perturbed_bp", {}),
        ("hybrid", {}),
        ("relay_bp", {}),
        ("hybrid", {"search_after": 3}),
        ("perturbed_bp", {"search_after": 6}),
        ("perturbed_bp", {"search_every": 3}),
        ("perturbed_bp", {"long_patience": 20, "scatter": 0.7}),
        ("hybrid", {"long_patience": 20, "scatter": 0.7}),
        ("relay_bp", {"long_patience": 20, "scatter": 0.7}),
    ],
)
def test_threads_within_a_shot(circuit_problem, generator, changes):
    p = circuit_problem
    rng = np.random.default_rng(10)
    # many runs per shot, so that searches are cancelled, taken back and waited for
    config = replace(EnsembleConfig.of(generator), agree_votes=9, lone_votes=6, votes=12, **changes)
    one, *several = (
        FEEDDecoder(p, generator=generator, ensemble=config, threads=k) for k in (1, 2, 5)
    )
    for _ in range(120):
        s = p.syndrome_of(p.sample_error(rng))
        a = one.decode_detailed(s)
        for decoder in several:
            np.testing.assert_array_equal(decoder.decode(s), a.correction)
            b = decoder.decode_detailed(s).candidates
            assert (b.runs_used, b.converged_runs, b.bp_iterations, b.posterior_osd_calls) == (
                a.candidates.runs_used,
                a.candidates.converged_runs,
                a.candidates.bp_iterations,
                a.candidates.posterior_osd_calls,
            )
            assert len(b) == len(a.candidates)
            for x, y in zip(b.supports, a.candidates.supports, strict=True):
                np.testing.assert_array_equal(x, y)


def test_long_patience(circuit_problem):
    """A run is patient if no class had a large share of the votes when 7 runs before it were left."""
    p = circuit_problem
    rng = np.random.default_rng(13)
    runs, share = 40, 0.5
    weights = p.weights * rng.uniform(0.6, 1.4, (runs, p.num_mechanisms))
    base = {"search_every": 1, "max_iterations": 100}
    alone = [
        [build(p, weights[r : r + 1], [0.9], patience=k, **base) for r in range(runs)]
        for k in (3, 12)
    ]
    settings = base | {"patience": 3, "long_patience": 12, "scatter": share}
    native = build(p, weights, [0.9] * runs, **settings)
    syndromes = np.array([p.syndrome_of(p.sample_error(rng)) for _ in range(60)])
    syndromes = syndromes[syndromes.any(axis=1)]
    single = np.zeros((len(syndromes), p.num_mechanisms), np.uint8)
    lengths = set()
    for s, row in zip(syndromes, single, strict=True):
        votes, iterations, patient, scattered = {}, 0, 0, []
        for r in range(runs):
            long = r >= 8 and scattered[r - 8]
            one = alone[long][r]
            result = one.decode(s)
            patient += long
            iterations += result.bp_iterations
            best = min(one.words(), key=lambda word: word.cost)
            votes[best.label] = votes.get(best.label, 0) + 1
            scattered.append(max(votes.values()) <= share * sum(votes.values()))
        result = native.decode(s)
        assert (result.runs_used, result.bp_iterations) == (runs, iterations)
        row[result.support] = 1
        lengths.add(patient)
    assert 0 in lengths and len(lengths) > 3
    for threads in (1, 3):
        native = build(p, weights, [0.9] * runs, threads=threads, **settings)
        np.testing.assert_array_equal(native.decode_batch(syndromes), single)


def test_threads_report_an_impossible_syndrome(random_problem):
    checks = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1]], np.uint8)
    q = type(random_problem).from_matrices(checks, np.array([[1, 0, 0]], np.uint8), 0.1)
    decoder = FEEDDecoder(q, threads=3)
    for _ in range(20):
        with pytest.raises(ValueError, match="no error has this syndrome"):
            decoder.decode(np.array([1, 0, 0], np.uint8))
        s = np.array([1, 1, 0], np.uint8)
        np.testing.assert_array_equal(q.syndrome_of(decoder.decode(s)), s)


def test_search_after(circuit_problem):
    p = circuit_problem
    rng = np.random.default_rng(11)
    config = replace(EnsembleConfig.hybrid(), agree_votes=9, lone_votes=6, votes=12)
    plain, waiting = (
        FEEDDecoder(p, generator="hybrid", ensemble=c)
        for c in (config, replace(config, search_after=5))
    )
    kinds = set()
    for _ in range(300):
        s = p.syndrome_of(p.sample_error(rng))
        if not s.any():
            continue
        a, b = (d.decode_detailed(s).candidates for d in (plain, waiting))
        if b.posterior_osd_calls:  # only if the first five runs, or all, have failed
            assert b.runs_used >= 5
            assert b.converged_runs <= b.runs_used - 5
        kinds.add(b.posterior_osd_calls > 0)
    assert kinds == {False, True}


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp", "hybrid"])
def test_detectors_with_one_mechanism(generator):
    # rows with a single column fix its value before BP, one after the other
    chain = DecodingProblem.from_matrices(
        [[1, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]], [[1, 1, 1]], 0.1
    )
    for threads in (1, 3):
        decoder = FEEDDecoder(chain, generator=generator, threads=threads)
        for bits in range(1, 8):
            word = np.array([bits >> i & 1 for i in range(3)], np.uint8)
            np.testing.assert_array_equal(decoder.decode(chain.syndrome_of(word)), word)
        with pytest.raises(ValueError, match="no error has this syndrome"):
            decoder.decode(np.array([1, 0, 0, 1], np.uint8))
    # a fixed column next to a part for BP, an empty row and a column without a check
    checks = np.array(
        [[1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0], [0, 1, 0, 1, 0, 0], [0, 0, 1, 1, 0, 0], [0] * 6],
        np.uint8,
    )
    mixed = DecodingProblem.from_matrices(
        checks, [[1, 0, 1, 0, 1, 1]], [0.05, 0.1, 0.07, 0.2, 0.1, 0.3]
    )
    decoder = FEEDDecoder(mixed, generator=generator, threads=2)
    syndromes = np.array(
        [mixed.syndrome_of(np.array([b >> i & 1 for i in range(6)], np.uint8)) for b in range(64)]
    )
    batch = decoder.decode_batch(syndromes)
    for s, word in zip(syndromes, batch, strict=True):
        np.testing.assert_array_equal(mixed.syndrome_of(word), s)
        np.testing.assert_array_equal(decoder.decode(s), word)
        np.testing.assert_array_equal(decoder.decode_detailed(s).correction, word)
        assert word[0] == s[0] and not word[4] and not word[5]
    with pytest.raises(ValueError, match="no error has this syndrome"):
        decoder.decode(np.array([0, 0, 0, 0, 1], np.uint8))


def test_a_batch_with_an_impossible_syndrome(random_problem):
    checks = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1], [0, 0, 1, 1]], np.uint8)
    q = DecodingProblem.from_matrices(checks, [[1, 0, 0, 1]], [0.1, 0.2, 0.1, 0.15])
    good = np.array([q.syndrome_of(np.array(w, np.uint8)) for w in ([1, 0, 0, 0], [0, 1, 1, 0])])
    expected = FEEDDecoder(q).decode_batch(np.tile(good, (6, 1)))
    bad = np.tile(good, (6, 1))
    bad[7] = [1, 0, 0, 0]
    for threads in (1, 3):
        decoder = FEEDDecoder(q, threads=threads)
        with pytest.raises(ValueError, match="no error has this syndrome"):
            decoder.decode_batch(bad)
        np.testing.assert_array_equal(decoder.decode_batch(np.tile(good, (6, 1))), expected)


def test_no_words_before_a_shot(random_problem):
    p = random_problem
    weights = np.tile(p.weights, (2, 1))
    native = build(p, weights, [0.9, 0.9])
    assert native.words() == []
    with pytest.raises(ValueError, match="chains need memory strengths"):
        build(p, weights, [0.9, 0.9], chains=1)


def test_tables_with_nan_are_rejected():
    checks = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)
    problem = DecodingProblem.from_matrices(
        checks, np.array([[1, 0, 0]], np.uint8), np.full(3, 0.1)
    )
    weights = np.full((1, 3), 2.0, np.float32)
    build(problem, weights, [1.0])
    weights[0, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        build(problem, weights, [1.0])
    with pytest.raises(ValueError, match="NaN"):
        build(problem, np.full((1, 3), 2.0, np.float32), [np.nan])


def test_long_patience_must_not_shorten_a_run():
    with pytest.raises(ValueError, match="long_patience"):
        EnsembleConfig(patience=8, long_patience=4)
    with pytest.raises(ValueError, match="long_patience"):
        EnsembleConfig(patience=0, long_patience=24)
    EnsembleConfig(patience=8, long_patience=8)
    EnsembleConfig(patience=0)
    EnsembleConfig(patience=2**31 - 1)


def test_long_patience_is_twice_the_patience_by_default(circuit_problem):
    p = circuit_problem
    rng = np.random.default_rng(14)
    # every shot counts as scattered, and the stop rules leave it many runs
    base = replace(EnsembleConfig(), patience=3, scatter=1.0, agree_votes=9, lone_votes=9, votes=12)
    default, twice, off = (
        FEEDDecoder(p, ensemble=replace(base, long_patience=k)) for k in (None, 6, 0)
    )
    iterations = np.zeros(3, int)
    for _ in range(60):
        s = p.syndrome_of(p.sample_error(rng))
        a, b, c = (d.decode_detailed(s).candidates for d in (default, twice, off))
        assert (a.runs_used, a.bp_iterations) == (b.runs_used, b.bp_iterations)
        iterations += [a.bp_iterations, b.bp_iterations, c.bp_iterations]
    assert iterations[0] == iterations[1] != iterations[2]


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp", "hybrid"])
def test_noise_of_the_runs(circuit_problem, generator):
    p = circuit_problem
    config = replace(EnsembleConfig.of(generator), max_runs=40)
    weights, gammas = config.tables(p)
    factors = weights / p.weights
    np.testing.assert_allclose(factors[0], 1, rtol=1e-6)
    for runs, noise in ((factors[1:8], 0.35), (factors[8:], config.noise)):
        size = np.abs(runs - 1).max(axis=1)
        assert (size <= noise + 1e-6).all() and (size >= 0.95 * noise).all()
    # each kind of noise leaves the other runs and the memory strengths as they are
    for changes, same in (({"early_noise": 0.0}, slice(8, None)), ({"noise": 0.2}, slice(8))):
        others, strengths = replace(config, **changes).tables(p)
        np.testing.assert_array_equal(others[same], weights[same])
        if gammas is not None and "noise" not in changes:
            np.testing.assert_array_equal(strengths, gammas)
    plain = replace(config, early_noise=0.0).tables(p)[0]
    np.testing.assert_array_equal(plain[1:8], np.tile(plain[0], (7, 1)))
    assert len(replace(config, max_runs=3).tables(p)[0]) == 3


def repetition(n, priors=0.1):
    """The only error without syndrome flips all n bits, and with them the observable."""
    checks = np.eye(n - 1, n, dtype=np.uint8) + np.eye(n - 1, n, 1, dtype=np.uint8)
    return DecodingProblem.from_matrices(checks, np.eye(1, n, dtype=np.uint8), priors)


def test_light_logical_error(circuit_problem):
    p = circuit_problem
    error = light_logical_error(p)
    assert error.sum() == 6
    assert not p.syndrome_of(error).any() and p.observables_of(error).any()
    # the probabilities do not matter, except that a mechanism of probability 1/2 is not counted
    np.testing.assert_array_equal(light_logical_error(p.with_priors(0.2)), error)
    for priors, faults in ((0.1, 8), ([0.5, 0.5] + [0.1] * 6, 6), (0.5, 0)):
        q = repetition(8, priors)
        assert light_logical_error(q).all()
        assert num_faults(q, light_logical_error(q)) == faults


def test_no_logical_error():
    checks = repetition(5).checks
    for observables in (
        np.zeros((0, 5), np.uint8),
        np.zeros((1, 5), np.uint8),
        np.array([[1, 1, 0, 0, 0]], np.uint8),  # a check
    ):
        q = DecodingProblem.from_matrices(checks, observables, 0.1)
        assert light_logical_error(q) is None
        assert EnsembleConfig().resolved(q).votes_after_convergence == 0
        decoder = FEEDDecoder(q)
        for bit in range(5):
            error = np.eye(5, dtype=np.uint8)[bit]
            np.testing.assert_array_equal(decoder.decode(q.syndrome_of(error)), error)


def test_a_light_logical_error_beyond_the_first_observables():
    # ten repetition codes, of which only the last is short: found by the random sums
    parts = [repetition(n) for n in [9] * 9 + [5]]
    checks = np.zeros((sum(q.num_checks for q in parts), sum(q.num_mechanisms for q in parts)))
    observables = np.zeros((10, checks.shape[1]))
    row = column = 0
    for k, q in enumerate(parts):
        m, n = q.checks.shape
        checks[row : row + m, column : column + n] = q.checks.toarray()
        observables[k, column : column + n] = q.observables.toarray()
        row, column = row + m, column + n
    q = DecodingProblem.from_matrices(checks, observables, 0.05)
    assert light_logical_error(q, enough=6).sum() == 5
    assert EnsembleConfig().resolved(q).votes_after_convergence == 8


def test_votes_after_convergence_by_the_code(circuit_problem, monkeypatch):
    config = EnsembleConfig()
    expected = replace(config, votes_after_convergence=8, long_patience=16)
    assert config.resolved(circuit_problem) == expected
    assert config.resolved(repetition(6)).votes_after_convergence == 8
    assert replace(config, votes=11).resolved(repetition(6)).votes_after_convergence == 11
    assert config.resolved(repetition(7)).votes_after_convergence == 0
    bb144 = BIVARIATE_BICYCLE_CODES["[[144,12,12]]"].code_capacity_problem(0.05)
    assert config.resolved(bb144).votes_after_convergence == 0
    given = replace(config, votes_after_convergence=3, long_patience=0)
    assert given.resolved(circuit_problem) == given

    generator = FEEDDecoder(circuit_problem).generator
    assert generator.config == config
    assert generator.resolved_config == config.resolved(circuit_problem)

    # the search runs once for a problem, and only if it is asked for
    def fail(*args):
        raise AssertionError("searched again")

    monkeypatch.setattr(logical_errors, "light_logical_error", fail)
    config.resolved(circuit_problem)
    given.resolved(repetition(4))
    with pytest.raises(AssertionError, match="searched again"):
        config.resolved(repetition(4))


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp", "hybrid"])
def test_votes_after_convergence(generator):
    p = BIVARIATE_BICYCLE_CODES["[[144,12,12]]"].code_capacity_problem(0.04)
    rng = np.random.default_rng(15)
    values = (None, 0, 1, 2, 4, 9)
    decoders = [FEEDDecoder(p, generator=generator, votes_after_convergence=v) for v in values]
    # lone_votes above agree_votes must not keep the first converged run from ending the shot
    config = replace(EnsembleConfig.of(generator), lone_votes=7, votes_after_convergence=0)
    decoders.append(FEEDDecoder(p, generator=generator, ensemble=config))
    first = 0
    for _ in range(60):
        s = p.syndrome_of(p.sample_error(rng))
        pools = [d.decode_detailed(s).candidates for d in decoders]
        runs = [pool.runs_used for pool in pools]
        assert runs[0] == runs[1] == runs[2]  # by the code: no light logical error
        if s.any() and pools[0].converged_runs == 1 and runs[0] == 1:
            assert runs[3] >= 2 and runs[4] >= 4 and runs[5] >= 9 and runs[6] == 1
            first += 1
    assert first > 30


def test_votes_after_convergence_as_an_argument(circuit_problem):
    p = circuit_problem

    def config(argument, setting):
        ensemble = EnsembleConfig(votes_after_convergence=setting)
        decoder = FEEDDecoder(p, votes_after_convergence=argument, ensemble=ensemble)
        return decoder.generator.resolved_config.votes_after_convergence

    assert [config(*x) for x in ((None, None), (0, None), (3, None), (None, 4), (6, 6))] == [
        *(8, 0, 3, 4, 6)
    ]
    for argument, setting in ((0, 2), (2, 0), (3, 4)):
        with pytest.raises(ValueError, match="differs from the one in ensemble"):
            config(argument, setting)
    with pytest.raises(ValueError, match="nonnegative"):
        config(-1, None)


def weighted_pair(problem, runs, seed):
    """Factors for each run, and weights for each of six shots."""
    rng = np.random.default_rng(seed)
    # Such weights are costs without rounding
    weights = np.round(rng.uniform(0.5, 6, (6, problem.num_mechanisms)) * 1024) / 1024
    weights = weights.astype(np.float32)
    factors = rng.uniform(0.8, 1.2, (runs, problem.num_mechanisms)).astype(np.float32)
    return factors, weights


@pytest.mark.parametrize(
    "changes",
    [{}, {"search_every": 1}, {"search_every": 1, "votes": 2, "agree_votes": 2}],
)
def test_weights_of_a_shot(capacity_problem, changes):
    """Candidates with the weights of a shot are those of an ensemble for these weights."""
    p, runs, first = capacity_problem, 12, 3
    factors, weights = weighted_pair(p, runs, 11)
    rng = np.random.default_rng(12)
    syndromes = np.array([p.syndrome_of(p.sample_error(rng)) for _ in weights], np.uint8)
    scalings = np.resize([0.85, 0.7, 0.8], runs)
    ensemble = build(p, factors, scalings, **changes)
    together = ensemble.candidates(syndromes, weights, first, max_runs=runs - first)
    for s, w, found in zip(syndromes, weights, together, strict=True):
        own = replace(p, priors=1 / (1 + np.exp(w.astype(float))))
        other = build(own, (w * factors)[first:], scalings[first:], **changes)
        used = other.decode(s)
        for one in (found, *ensemble.candidates(s[None], w[None], first, max_runs=runs - first)):
            assert (one.runs_used, one.converged_runs, one.searches) == (
                used.runs_used,
                used.converged_runs,
                used.searches,
            )
            assert [(list(x.support), x.cost, x.label) for x in one.words] == [
                (list(x.support), x.cost, x.label) for x in other.words()
            ]
            assert sorted(x for x, _ in one.classes) == sorted({x.label for x in one.words})


def test_candidates_of_wrong_input(capacity_problem):
    p, runs = capacity_problem, 4
    factors, weights = weighted_pair(p, runs, 1)
    ensemble = build(p, factors, np.full(runs, 0.8))
    s, w = np.zeros((1, p.num_checks), np.uint8), weights[:1]
    for first, most in ((-1, 1), (0, 0), (0, runs + 1), (runs, 1)):
        with pytest.raises(ValueError):
            ensemble.candidates(s, w, first, max_runs=most)
    for bad in (-w, np.full_like(w, np.nan), np.full_like(w, np.inf), w[:, 1:], weights[:2]):
        with pytest.raises(ValueError):
            ensemble.candidates(s, bad, max_runs=1)
    with pytest.raises(ValueError):
        ensemble.candidates(s[:, 1:], w, max_runs=1)
