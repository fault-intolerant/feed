"""The decoder on the GPU against feed.FEEDDecoder and the CPU stages, for all three generators."""

import gc
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csc_array

from feed import DecodingProblem, EnsembleConfig, FEEDDecoder
from feed.gpu import ensemble
from feed.gpu.ensemble_stages import EnsemblePlan
from feed.gpu.stages import BPBatch

from . import needs_gpu
from .cases import Case, sample_block
from .reference_stages import ReferenceEnsembleOSD, make_ensemble

CPU = {"bp": "cpu", "others": "cpu"}

GENERATORS = ("perturbed_bp", "hybrid", "relay_bp")
CASES = {"bb72": (Case("bb72", 0.005), 60), "surface5": (Case("surface5", 0.01), 60),
         "color7": (Case("color7", 0.004), 30), "hgp": (Case("hgp", 0.02), 40)}
# settings that are not the defaults of a generator: some searches only, searches late, none, no votes for all runs
UNUSUAL = {"every": {"search_every": 3}, "late": {"search_after": 6}, "none": {"search_every": 0, "max_runs": 40},
           "idle": {"idle_runs": 5, "votes": 30, "agree_votes": 30, "lone_votes": 30, "max_runs": 64},
           # the patience changes with the first vote, also of runs that have started early
           "patience": {"scatter": 1.0, "votes": 30, "agree_votes": 30, "lone_votes": 30, "max_runs": 64},
           # more equal runs than fit into a round, and then a longer patience
           "same": {"scatter": 1.0, "votes_after_convergence": 12},
           **{f"after{v}": {"votes_after_convergence": v} for v in (0, 1, 2, 4, 9)}}


def samples(name, first=80_000):
    case, shots = CASES[name]
    return case.problem(), sample_block(case, first, shots)[0]


def assert_same(got, expected):
    for name in ("label", "explored", "runs_used", "converged_runs", "searches_used", "bp_iterations", "words"):
        np.testing.assert_array_equal(getattr(got, name), getattr(expected, name), name)
    if got.supports is not None and expected.supports is not None:
        for a, b in zip(got.supports, expected.supports, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("settings", ["default", *UNUSUAL])
@pytest.mark.parametrize("generator", GENERATORS)
def test_rules_are_those_of_feed(generator, settings):
    """The schedule and the rules of ballots.hpp with the CPU stages: the same corrections as feed, bit for bit."""
    problem, syndromes = samples("bb72")
    config = replace(EnsembleConfig.of(generator), **UNUSUAL.get(settings, {}))
    feed = FEEDDecoder(problem, ensemble=config)
    decoder = make_ensemble(problem, config, **CPU, window=17)
    # a few shots alone as well: their runs start early
    found = [decoder.decode(part, corrections=True) for part in np.split(syndromes, [50, 54])]
    supports = [support for part in found for support in part.supports]
    counts = np.concatenate([np.stack([x.runs_used, x.converged_runs, x.searches_used, x.bp_iterations], 1) for x in found])
    for s, syndrome in enumerate(syndromes):
        one = feed.decode_detailed(syndrome)
        word = np.zeros(problem.num_mechanisms, np.uint8)
        word[supports[s]] = 1
        np.testing.assert_array_equal(word, one.correction)
        made = one.candidates
        assert tuple(counts[s]) == (
            made.runs_used, made.converged_runs, made.posterior_osd_calls, made.bp_iterations or 0)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("name", CASES)
def test_osd_and_estimator(name, generator):
    """BP on the CPU, the rest on the GPU: nothing may change."""
    needs_gpu()
    problem, syndromes = samples(name)
    expected = make_ensemble(problem, generator, **CPU).decode(syndromes, corrections=True)
    assert_same(make_ensemble(problem, generator, bp="cpu").decode(syndromes, corrections=True), expected)


@pytest.mark.parametrize("settings", UNUSUAL)
def test_unusual_settings(settings):
    needs_gpu()
    problem, syndromes = samples("bb72")
    config = replace(EnsembleConfig.of("hybrid"), **UNUSUAL[settings])
    expected = make_ensemble(problem, config, **CPU).decode(syndromes, corrections=True)
    assert_same(make_ensemble(problem, config, bp="cpu").decode(syndromes, corrections=True), expected)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("name", CASES)
def test_schedules_agree(name, generator):
    """Windows, workers and runs ahead of need change the time only."""
    needs_gpu()
    problem, syndromes = samples(name)
    syndromes = np.concatenate([syndromes, np.zeros_like(syndromes[:3]), syndromes])
    decoder = make_ensemble(problem, generator)
    expected = decoder.decode(syndromes, corrections=True)
    for s, support in zip(syndromes, expected.supports, strict=True):
        word = np.zeros(problem.num_mechanisms, np.uint8)
        word[support] = 1
        np.testing.assert_array_equal(problem.syndrome_of(word), s)
    for options in ({"workers": 1, "room": 0}, {"workers": 1, "window": 7, "together": 3, "room": 40},
                    {"workers": 3, "window": 30, "ahead": 3}):
        assert_same(make_ensemble(problem, generator, **options).decode(syndromes, corrections=True), expected)
    assert_same(decoder.decode(syndromes), expected)


@pytest.mark.parametrize("name", [*CASES, "bb144", "surface7", "kasai", "bb288"])
def test_search_alone(name):
    """The searches of single runs, and words that are only lowered, against feed's OsdSearch: all words, bit for bit."""
    cp = needs_gpu()
    from feed.gpu.osd import GpuOSD

    case, lanes = {"bb144": (Case("bb144", 0.005), 60), "surface7": (Case("surface7", 0.008), 60),
                   "kasai": (Case("kasai", 0.02), 24), "bb288": (Case("bb288", 0.006), 12)}.get(name) or CASES[name]
    problem = case.problem()
    plan = EnsemblePlan(problem, EnsembleConfig.of("perturbed_bp"))
    syndromes, rng = sample_block(case, 80_000, lanes)[0], np.random.default_rng(5)
    shot = np.arange(lanes, dtype=np.int32)
    row = rng.permutation(lanes).astype(np.int32)
    # reliabilities as after some iterations: the prior and noise, with ties
    reliability = np.empty((lanes, problem.num_mechanisms), np.float32)
    reliability[row] = np.round(np.log(1 / problem.priors - 1) * rng.uniform(-0.2, 1.2, reliability.shape), 1)
    none, hard = np.zeros(0), np.zeros((lanes, plan.arrays.words), np.uint32)
    lower = np.zeros(lanes, bool)
    expected = ReferenceEnsembleOSD(plan).run(syndromes, shot, BPBatch(none, none, none, hard, reliability), row, lower)
    osd = GpuOSD(problem, pair_columns=plan.pair_columns, single_columns=plan.single_columns,
                 shortlist=plan.config.shortlist)
    found = osd.run(cp.asarray(syndromes), shot, BPBatch(none, none, none, cp.asarray(hard), cp.asarray(reliability)),
                    row, lower)
    np.testing.assert_array_equal(found.count, expected.count)
    used = np.arange(expected.cost.shape[1]) < expected.count[:, None]
    for field in ("cost", "hash", "label"):
        width = expected.cost.shape[1]
        np.testing.assert_array_equal(getattr(found, field)[:, :width][used], getattr(expected, field)[used], field)


def random_problem(checks, columns, weights, seed):
    rng = np.random.default_rng(seed)
    rows = [np.sort(rng.choice(checks, rng.choice(weights), replace=False)) for _ in range(columns)]
    starts = np.cumsum([0, *map(len, rows)])
    matrix = csc_array((np.ones(starts[-1], np.uint8), np.concatenate(rows), starts), shape=(checks, columns))
    problem = DecodingProblem.from_matrices(matrix, (rng.random((2, columns)) < 0.2).astype(np.uint8),
                                            np.exp(rng.uniform(np.log(1e-4), np.log(0.1), columns)))
    errors = rng.random((60, columns)) < 0.05
    return problem, np.ascontiguousarray((errors.astype(np.int32) @ matrix.astype(np.int32).T) & 1).astype(np.uint8)


# checks, columns, weights, paired and single columns; one of them has more rows in the lists of a column than a panel. In
# the last ones the words of a lane have to be lowered a few at a time, for lack of room.
@pytest.mark.parametrize("sizes, room", [
    ((31, 100, [2, 3], 0, 10), None), ((63, 256, [3], 63, 64), None), ((97, 511, [3], 65, 70), None),
    ((400, 1200, [12], 140, 700), None), ((97, 511, [3], 65, 70), {"UMAX": 51}), ((97, 511, [3], 65, 70), {"PMAX": 3})])
def test_search_of_random_problems(sizes, room):
    cp = needs_gpu()
    from feed.gpu.osd import GpuOSD
    from feed.gpu.reference import ReferenceOSD

    checks, columns, weights, pairs, singles = sizes
    problem, syndromes = random_problem(checks, columns, weights, 14)
    lanes, rng = np.arange(len(syndromes), dtype=np.int32), np.random.default_rng(5)
    reliability = (np.log(1 / problem.priors - 1) * rng.uniform(-0.3, 1.2, (len(lanes), columns))).astype(np.float32)
    none, hard = np.zeros(0), np.zeros((len(lanes), -(-columns // 32)), np.uint32)
    lower, limits = np.zeros(len(lanes), bool), {"pair_columns": pairs, "single_columns": singles, "shortlist": 12}
    expected = ReferenceOSD(problem, **limits).run(syndromes, lanes, BPBatch(none, none, none, hard, reliability), lanes,
                                                   lower)
    osd = GpuOSD(problem, limits=room, **limits)
    found = osd.run(
        cp.asarray(syndromes), lanes, BPBatch(none, none, none, cp.asarray(hard), cp.asarray(reliability)), lanes, lower)
    assert not room or osd.fallbacks == 0 and not osd.fallback_causes
    np.testing.assert_array_equal(found.count, expected.count)
    used = np.arange(13) < expected.count[:, None]
    for field in ("cost", "hash", "label"):
        np.testing.assert_array_equal(getattr(found, field)[used], getattr(expected, field)[used], field)


def test_too_little_memory(monkeypatch):
    """A second worker leaves, then the window shrinks until the arrays fit. The results stay the same."""
    problem, syndromes = samples("bb72")
    decoder = make_ensemble(problem, **CPU)
    expected = decoder.decode(syndromes)
    small = make_ensemble(problem, **CPU)
    bp = small.workers[0].bp
    reserve = bp.reserve

    def limited(shots, rows):
        if shots > 20:
            raise MemoryError
        reserve(shots, rows)

    monkeypatch.setattr(bp, "reserve", limited)
    small.window = 4096
    with pytest.raises(MemoryError):
        small.decode(syndromes)  # 64 shots at least
    monkeypatch.setattr(bp, "reserve", lambda shots, rows: limited(shots // 4, rows))
    assert_same(small.decode(syndromes), expected)
    two = make_ensemble(problem, **CPU, workers=2)
    reserve_one = two.workers[0].bp.reserve

    def for_one(shots, rows):
        if len(two.workers) > 1:
            raise MemoryError
        reserve_one(shots, rows)

    monkeypatch.setattr(two.workers[0].bp, "reserve", for_one)
    assert_same(two.decode(syndromes), expected)
    assert len(two.workers) == 1


def test_little_memory_for_the_searches(monkeypatch):
    """The arrays of the searches can be what does not fit. Then fewer of them are at work at once."""
    needs_gpu()
    case = Case("bb72", 0.005)
    problem, syndromes = case.problem(), sample_block(case, 80_020)[0][:600]
    expected = make_ensemble(problem, workers=1).decode(syndromes)
    decoder = make_ensemble(problem, workers=1)
    osd = decoder.workers[0].osd
    reserve = osd._reserve_workspace

    def limited(lanes):
        if osd._seats > 40:
            raise MemoryError
        reserve(lanes)

    monkeypatch.setattr(osd, "_reserve_workspace", limited)
    assert_same(decoder.decode(syndromes), expected)
    assert 16 <= osd._seats <= 40
    monkeypatch.setattr(osd, "_reserve_workspace", lambda lanes: limited(lanes) if osd._seats > 40 else 1 / 0)
    osd.release()
    with pytest.raises(ZeroDivisionError):
        decoder.decode(syndromes)
    monkeypatch.setattr(osd, "_reserve_workspace", reserve)
    assert_same(decoder.decode(syndromes), expected)


def with_empty_checks(problem, syndromes):
    """The same with checks that no column has: at both ends, and one and three together between others."""
    m = problem.num_checks
    place = np.insert(np.ones(m, bool), [0, 0, 7, m // 2, m // 2, m // 2, m], False)
    checks = np.zeros((len(place), problem.num_mechanisms), np.uint8)
    checks[place] = problem.checks.toarray()
    out = np.zeros((len(syndromes), len(place)), np.uint8)
    out[:, place] = syndromes
    return DecodingProblem.from_matrices(checks, problem.observables, problem.priors, problem.dem_stabilizers), out, place


@pytest.mark.parametrize("generator", GENERATORS)
def test_checks_without_columns(generator):
    """They cost nothing on the GPU, and only the sizes that are ratios to the number of checks count them."""
    small, short = samples("bb72")
    problem, syndromes, place = with_empty_checks(small, short)
    decoder = make_ensemble(problem, generator, **CPU, workers=1)
    assert decoder.arrays.m == len(place) and decoder.plan.arrays.m == small.num_checks
    feed = FEEDDecoder(problem, generator=generator)
    expected = decoder.decode(syndromes, corrections=True)
    for i, syndrome in enumerate(syndromes[:60]):
        np.testing.assert_array_equal(np.flatnonzero(feed.decode(syndrome)), expected.supports[i])
    wrong = syndromes[:3].copy()
    wrong[2, np.flatnonzero(~place)[3]] = 1
    alone = np.zeros_like(wrong[:1])
    alone[0, -1] = 1
    with pytest.raises(ValueError, match="no error"):
        decoder.decode(wrong)
    needs_gpu()
    gpu = make_ensemble(problem, generator, bp="cpu", workers=1)
    assert_same(gpu.decode(syndromes, corrections=True), expected)
    config = decoder.plan.config
    ratio = len(place) / small.num_checks
    config = replace(config, pair_ratio=ratio * config.pair_ratio,
                     single_ratio=None if config.single_ratio is None else ratio * config.single_ratio)
    expected = make_ensemble(small, config).decode(short, corrections=True)
    decoder = make_ensemble(problem, generator)
    assert_same(decoder.decode(syndromes, corrections=True), expected)
    for i, syndrome in enumerate(syndromes[:60]):
        assert_same(decoder.decode(syndrome[None], corrections=True),
                    SimpleNamespace(**{k: v[i : i + 1] for k, v in vars(expected).items() if isinstance(v, (np.ndarray, list))}))
    assert decoder._single is not None and not decoder.decode(np.zeros_like(alone)).label[0]
    for bad in (wrong, wrong[2:], alone):
        with pytest.raises(ValueError, match="no error"):
            decoder.decode(bad)
        assert decoder.decode(syndromes[5:6]).label[0] == expected.label[5]
    with pytest.raises(ValueError, match="shape"):
        decoder.decode(short)


@pytest.mark.parametrize("shots, step", [(3000, 1), (1, 6)], ids=["batch", "single"])
def test_each_allocation_fails_once(shots, step):
    """Whichever allocation of a call finds no memory, on the GPU or page-locked, the call and those after it give the
    same results: no array, address or number of the attempt before is left. The batch before it is larger than half of
    this one, so that the second attempt could do with the arrays that are there already."""
    cp = needs_gpu()
    case = Case("bb72", 0.005)
    problem, syndromes = case.problem(), np.concatenate([sample_block(case, 80_010 + b)[0] for b in range(3)])[:3000]
    expected = make_ensemble(problem, window=3000, workers=1).decode(syndromes)
    hard = np.flatnonzero(expected.explored)
    left, there = None, {"gpu": cp.get_default_memory_pool(), "host": cp.get_default_pinned_memory_pool()}

    def allocator(kind):
        def allocate(size):
            nonlocal left
            if left is not None and size:
                left -= 1
                if left < 0:
                    left = None
                    if kind == "gpu":
                        raise MemoryError(kind)
                    raise cp.cuda.runtime.CUDARuntimeError(2)  # cudaErrorMemoryAllocation, as CuPy
            return there[kind].malloc(size)
        return allocate

    def check(decoder, some):
        got = decoder.decode(syndromes[some])
        np.testing.assert_array_equal(got.label, expected.label[some])
        np.testing.assert_array_equal(got.explored, expected.explored[some])

    cp.cuda.set_allocator(allocator("gpu"))
    cp.cuda.set_pinned_memory_allocator(allocator("host"))
    try:
        number, failed = 0, True
        while failed:
            decoder = None
            gc.collect()  # the exception of the last one may hold its arrays
            decoder = make_ensemble(problem, window=3000, workers=1)
            check(decoder, np.arange(1600))
            left = number
            check(decoder, hard[:1] if shots == 1 else np.arange(shots))
            failed, left = left is None, None
            check(decoder, hard[1:2])
            check(decoder, np.arange(1000, 2600))
            check(decoder, hard[2:3])
            number += step
        assert number > 20 * step
    finally:
        cp.cuda.set_allocator(there["gpu"].malloc)
        cp.cuda.set_pinned_memory_allocator(there["host"].malloc)


def test_interrupted_batch(monkeypatch):
    """Ctrl-C while the threads decode: they stop before the call ends, and the next one gives the same as ever."""
    problem, syndromes = samples("bb72")
    decoder = make_ensemble(problem, **CPU, workers=2, window=16, threads=2)
    expected = decoder.decode(syndromes, corrections=True)
    wait, jobs = ensemble.wait, []

    def interrupted(some):
        if not jobs:
            jobs.extend(some)
            raise KeyboardInterrupt
        return wait(some)

    monkeypatch.setattr(ensemble, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        decoder.decode(np.tile(syndromes, (20, 1)))
    assert len(jobs) == 2 and all(job.done() for job in jobs)
    assert_same(decoder.decode(syndromes, corrections=True), expected)


@pytest.mark.parametrize("wide", [False, True])
def test_interrupted_launch(wide, monkeypatch):
    """Ctrl-C between a launch and the line that counts its lanes."""
    needs_gpu()
    problem, syndromes = samples("bb72")
    syndromes = np.tile(syndromes, (20, 1))
    decoder = make_ensemble(problem, workers=1)
    if wide:
        from feed.gpu.ensemble_bp import GpuEnsembleBP

        decoder.workers[0].bp = GpuEnsembleBP(decoder.plan, wide={"lanes": 8, "threads": 256, "widest": 8})
    expected = decoder.decode(syndromes, corrections=True)
    bp, launches = decoder.workers[0].bp, []

    def interrupted(kernel):
        def launch(*args, **options):
            kernel(*args, **options)
            launches.append(None)
            if len(launches) == 2:
                raise KeyboardInterrupt
        return launch

    for owner in [bp.wide] if bp.wide else {id(x): x for x in (bp.few, bp.many)}.values():
        monkeypatch.setattr(owner, "kernel", interrupted(owner.kernel))
    with pytest.raises(KeyboardInterrupt):
        decoder.decode(syndromes)
    monkeypatch.undo()
    assert_same(decoder.decode(syndromes, corrections=True), expected)
