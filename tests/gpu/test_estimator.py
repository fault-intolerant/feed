"""The GPU estimator against the plain model of its rules (bit for bit) and against the native code."""

import gc

import numpy as np
import pytest

from feed import FreeEnergyConfig
from feed.gpu.arrays import ProblemArrays
from feed.gpu.reference import ReferenceEstimator
from feed.gpu.stages import EstimateBatch, WordBatch

from . import needs_gpu
from .cases import Case, sample_block
from .estimator_model import EstimatorModel
from .reference_stages import make_ensemble

cp = needs_gpu()
import feed.gpu.estimator  # noqa: E402
from feed.gpu.estimator import SMALL, GpuEstimator, _first_of_each, _order, _Uploads  # noqa: E402

# case, shots, and how many of the explored ones the model decides too
CASES = {"bb72": (Case("bb72", 0.005), 100, 60), "bb144": (Case("bb144", 0.005), 400, 40),
         "bb288": (Case("bb288", 0.006), 64, 6),
         "surface5": (Case("surface5", 0.01), 200, 40), "bb72full": (Case("bb72full", 0.005), 60, 24),
         "hgp": (Case("hgp", 0.025), 200, 20), "kasai": (Case("kasai", 0.02), 300, 9)}
BLOCK = 71_000  # a tuning block
# for what depends on the settings and the capacities more than on the problem, since each of them compiles kernels
few_problems = pytest.mark.parametrize("setup", ["bb72", "hgp", "kasai"], indirect=True)


class Recorder:
    """Keeps the words of all calls instead of comparing them."""

    def __init__(self):
        self.calls = []

    def run(self, words, *, corrections=False):
        shots, columns = len(words.start) - 1, (np.diff(words.start), words.cost, words.label, words.hash)
        self.calls.append([x.copy() for x in (*columns, *words.supports(np.arange(words.start[-1])))])
        return EstimateBatch(np.zeros(shots, np.uint64), np.zeros(shots, bool))

    def words(self, columns: int) -> WordBatch:
        """As one batch, with the supports on the GPU as GpuWords has them."""
        width = max(call[4].shape[1] for call in self.calls)
        for call in self.calls:
            call[4] = np.pad(call[4], ((0, 0), (0, width - call[4].shape[1])))
        sizes, cost, label, hash, rows, length = map(np.concatenate, zip(*self.calls, strict=True))
        there = cp.asarray(rows, np.uint16 if columns <= 1 << 16 else np.int32)
        return WordBatch(np.cumsum([0, *sizes]), cost, label, hash, lambda i: (rows[i], length[i]),
                         lambda i: (there.data.ptr + i.astype(np.uint64) * np.uint64(there.strides[0]), length[i]))


def some(words: WordBatch, shots) -> WordBatch:
    index = np.concatenate([np.arange(words.start[s], words.start[s + 1]) for s in shots])
    sizes = [words.start[s + 1] - words.start[s] for s in shots]
    return WordBatch(np.cumsum([0, *sizes]), words.cost[index], words.label[index], words.hash[index],
                     lambda k: words.supports(index[k]))


def supports_of(words: WordBatch, shot: int) -> list[np.ndarray]:
    support, length = words.supports(np.arange(words.start[shot], words.start[shot + 1]))
    return [row[:size] for row, size in zip(support, length, strict=True)]


@pytest.fixture(scope="module", params=CASES)
def setup(request):
    """problem, estimator, the words of many shots, the shots explored, and a number of them."""
    case, shots, few = CASES[request.param]
    problem, recorder = case.problem(), Recorder()
    decoder = make_ensemble(problem, workers=1, window=shots)
    decoder.workers[0].estimator = recorder
    decoder.decode(sample_block(case, BLOCK)[0][:shots])
    del decoder
    gc.collect()  # its memory on the GPU
    estimator, words = GpuEstimator(problem), recorder.words(problem.num_mechanisms)
    explored = np.flatnonzero(estimator.run(words).explored)
    assert len(explored) >= few
    return problem, estimator, words, explored, few


def assert_equals_model(estimator, problem, words, shots) -> tuple[int, int]:
    """Every pooled word, every explored class and every decision."""
    arrays = ProblemArrays.from_problem(problem)
    model = EstimatorModel(arrays, estimator.config)
    children = compared = 0
    for s in shots:
        given = supports_of(words, s)
        word, explored, pool, classes = model.decide(given)
        estimator.trace = []
        got = estimator.run(some(words, [s]), corrections=True)
        trace, estimator.trace = estimator.trace, None
        assert got.explored[0] == explored and got.label[0] == model.class_of(word)
        np.testing.assert_array_equal(got.supports[0], sorted(word))
        if not explored:
            continue
        found = trace[0]["pool"]
        assert found.cost.tolist() == [e[0] for e in pool]
        assert found.slot.tolist() == [e[1] for e in pool]
        assert found.hash.tolist() == [int(np.bitwise_xor.reduce(arrays.key[list(e[2])])) for e in pool]
        assert found.label.tolist() == [model.class_of(e[2]) for e in pool]
        children += len(pool) - len({w.tobytes() for w in given})
        assert len(trace) == 1 + bool(classes)
        if classes:
            compared += 1
            assert trace[1]["label"].tolist() == [label for label, _ in classes]
            for name in ("minimum", "size", "expanded"):
                assert trace[1]["classes"][name].tolist() == [c[name] for _, c in classes]
            np.testing.assert_allclose(trace[1]["score"], [c["score"] for _, c in classes], atol=1e-10)
    return children, compared


def test_equals_model(setup):
    problem, estimator, words, explored, few = setup
    some_explored = np.random.default_rng(0).permutation(explored)[:few]  # the first ones had easy decisions
    children, compared = assert_equals_model(estimator, problem, words, some_explored)
    assert estimator.fallbacks == 0
    assert children > 0 and (compared > 0 or problem.num_checks > 1000)


@few_problems
def test_other_settings(setup):
    problem, _, words, explored, few = setup
    for options in ({"adaptive_valleys": False, "valley_max_expansions": 20, "valley_max_states": 150,
                     "valley_max_seeds": 3, "recombination_parents": 4, "valley_cutoff": 14.0},
                    {"recombination_passes": 0, "margin_gate": 0.0},
                    {"valley_cutoff": None, "lone_class_energy_limit": None}):
        estimator = GpuEstimator(problem, FreeEnergyConfig(**options))
        assert_equals_model(estimator, problem, words, explored[: few // 3])
        assert estimator.fallbacks == 0


@pytest.mark.parametrize("setup", ["bb72"], indirect=True)
def test_many_seeds(setup):
    """More words of a class than explore has threads."""
    problem, _, words, explored, _ = setup
    arrays, config = ProblemArrays.from_problem(problem), FreeEnergyConfig(
        adaptive_valleys=False, valley_max_seeds=600, valley_max_states=1200, recombination_passes=0, valley_cutoff=None,
        lone_class_energy_limit=None, margin_gate=1e6)
    model = EstimatorModel(arrays, config)
    given = [set(map(int, word)) for word in supports_of(words, explored[0])]
    moves = [set(move.tolist()) for move in np.split(arrays.move_columns, arrays.move_offsets[1:-1])]
    many = sorted({tuple(sorted(word ^ move)) for word in given for move in moves[:700]})
    support = np.zeros((len(many), max(map(len, many))), np.int64)
    for row, word in zip(support, many, strict=True):
        row[: len(word)] = word
    length = np.array(list(map(len, many)), np.int32)
    batch = WordBatch(np.array([0, len(many)]), np.array([arrays.cost[list(word)].sum() for word in many], np.int64),
                      np.array([model.class_of(word) for word in many], np.uint64),
                      np.array([np.bitwise_xor.reduce(arrays.key[list(word)]) for word in many], np.uint64),
                      lambda i: (support[i], length[i]))
    assert np.unique(batch.label, return_counts=True)[1].max() > 512
    assert_equals_model(GpuEstimator(problem, config), problem, batch, [0])


@pytest.mark.parametrize("setup", ["bb288"], indirect=True)  # its shots have many children
def test_words_without_room(setup):
    """Words beyond the capacity of the store leave the memory behind its arrays alone."""
    problem, _, words, explored, _ = setup
    small, guard = GpuEstimator(problem, limits={"WORDS": 40}), cp.full(1 << 20, 0xFFFFFFFF, np.uint32)
    small._children["origin"] = guard[:40]
    small.run(words)
    assert small.fallback_causes["words"] > 0
    assert bool((guard[40:] == 0xFFFFFFFF).all())


def test_refused(setup):
    problem = setup[0]
    with pytest.raises(ValueError, match="below 128"):
        GpuEstimator(problem, FreeEnergyConfig(valley_collect_window=128))


def test_batches(setup):
    """A shot does not depend on the others of the call."""
    problem, estimator, words, explored, few = setup
    together = estimator.run(words, corrections=True)
    for s in explored[:: max(1, len(explored) // 30)]:
        alone = estimator.run(some(words, [s]), corrections=True)
        assert alone.label[0] == together.label[s]
        np.testing.assert_array_equal(alone.supports[0], together.supports[s])
    again = estimator.run(words)
    np.testing.assert_array_equal(again.label, together.label)


@few_problems
@pytest.mark.parametrize("limits, options", [
    *((limits, {}) for limits in ({}, {"SIFT": 16}, {"LONG": 16}, {"KEPT": 8, "QUEUE": 128}, {"TEAM": 1}, {"ROOMS": 64},
                                  {"CAP": 256, "RECORDS": 2}, {"WORDS": 400}, {"PAIRS": 300, "ALONE": 300},
                                  {"PAIRS": 300, "PART": 100}, {"CLASSES": 5}, {"CAP": 24})),
    ({}, {"recombination_passes": 0, "margin_gate": 0.0}),
    ({}, {"recombination_parents": 4, "valley_max_seeds": 3, "valley_cutoff": 14.0})])
def test_host_in_cpp(setup, limits, options):
    """batch.cpp against NumPy, with and without shots that exceed a capacity."""
    problem, _, words, _, _ = setup
    sizes = {"ROOMS": 256, **limits}  # little memory
    python, native = (GpuEstimator(problem, FreeEnergyConfig(**options), limits=sizes) for _ in range(2))
    assert words.on_gpu and native._pools
    python._pools = None
    expected = python.run(words)
    for _ in range(2):
        got = native.run(words)
        np.testing.assert_array_equal(got.explored, expected.explored)
        np.testing.assert_array_equal(got.label, expected.label)
    if set(limits) <= {"SIFT", "LONG", "KEPT", "QUEUE", "TEAM", "ROOMS", "PART", "PAIRS"} and "ALONE" not in limits:
        assert native.fallbacks == python.fallbacks == 0


def test_gate_alone(setup):
    """settle(), then run() for the shots that it leaves: the same as run() for all."""
    problem, estimator, words, explored, _ = setup
    gate, whole = estimator.settle(words), estimator.run(words)
    np.testing.assert_array_equal(np.flatnonzero(gate.explored), explored)
    np.testing.assert_array_equal(gate.explored, whole.explored)
    left = some(words, explored)
    gate.label[explored] = estimator.run(left).label
    np.testing.assert_array_equal(gate.label, whole.label)


@pytest.mark.parametrize("window", [None, 1e9])  # 1e9: every state may be expanded
def test_all_phases_in_one_launch(setup, window):
    """compare_classes against a launch of explore for each phase: every class, not only the best ones."""
    problem, estimator, words, _, _ = setup
    config = None if window is None else FreeEnergyConfig(valley_expand_window=window)
    host = GpuEstimator(problem, config)
    if window is not None:
        estimator = GpuEstimator(problem, config)
    host.trace = []
    expected, got = host.run(words, corrections=True), estimator.run(words)
    np.testing.assert_array_equal(got.label, expected.label)
    traces = [x for x in host.trace if "classes" in x]
    if not traces:
        return
    classes, score, shot = (np.concatenate([x[name] for x in traces]) for name in ("classes", "score", "shot"))
    store, number = estimator._contest_store, np.unique(shot, return_inverse=True)[1]
    header = store["header"][: classes.nbytes].get().view(classes.dtype)
    done = estimator._winner[number] >= 0  # the others are left to explore
    assert done.mean() > 0.9 or problem.num_checks > 1000 or window is not None
    for name in ("minimum", "size", "expanded", "slots", "best", "empty"):
        np.testing.assert_array_equal(header[name][done], classes[name][done])
    np.testing.assert_allclose(store["score"][: len(classes)].get()[done], score[done], rtol=1e-14)


def test_small_uploads(setup):
    """The room for the arrays of a launch may end anywhere: they are used only when all are there."""
    _, estimator, words, _, _ = setup
    expected = estimator.run(words)
    for size in range(12, 20):
        estimator._uploads = _Uploads(1 << size)
        got = estimator.run(words)
        np.testing.assert_array_equal(got.label, expected.label)
    assert estimator.fallbacks == 0


def test_memory_error(setup, monkeypatch):
    """After an allocation that fails, whichever it is, the next call gives the results as if nothing had happened."""
    _, estimator, words, _, _ = setup
    expected = {corrections: estimator.run(words, corrections=corrections) for corrections in (False, True)}

    def forget():
        estimator._classes = estimator._num_rooms = estimator._contest_classes = 0
        estimator._uploads = _Uploads(1 << 12)

    def failing(function, left):
        def allocate(*args, **kwargs):
            left[0] -= 1
            if left[0] == 0:
                raise MemoryError
            return function(*args, **kwargs)
        return allocate

    for corrections, whole in expected.items():
        for number in range(1, 60):
            forget()
            left = [number]
            with monkeypatch.context() as patch:
                for module, name in ((cp, "empty"), (cp, "zeros"), (cp, "arange"), (cp, "asarray"),
                                     (feed.gpu.estimator, "_pinned")):
                    patch.setattr(module, name, failing(getattr(module, name), left))
                try:
                    estimator.run(words, corrections=corrections)
                except MemoryError:
                    pass
            got = estimator.run(words, corrections=corrections)
            np.testing.assert_array_equal(got.label, whole.label)
            if corrections:
                assert all(map(np.array_equal, got.supports, whole.supports))
            if left[0] > 0:
                break
        assert 1 < number < 59
    assert estimator.fallbacks == 0


def test_against_native(setup):
    problem, estimator, words, explored, _ = setup
    before = estimator.fallbacks
    native, gpu = ReferenceEstimator(problem, threads=8).run(words), estimator.run(words, corrections=True)
    np.testing.assert_array_equal(gpu.explored, native.explored)
    assert np.mean(gpu.label == native.label) > 0.97
    arrays = ProblemArrays.from_problem(problem)
    for s, support in enumerate(gpu.supports):
        syndrome = lambda word: np.asarray(problem.checks[:, word].sum(axis=1)).ravel() % 2  # noqa: E731
        assert np.bitwise_xor.reduce(arrays.label[support], initial=np.uint64(0)) == gpu.label[s]
        if s % 8 == 0:
            np.testing.assert_array_equal(syndrome(support), syndrome(supports_of(words, s)[0]))
    assert estimator.fallbacks == before


@few_problems
def test_expansions_together(setup):
    """States expanded together or one by one, in blocks of either size: the same search."""
    problem, estimator, words, explored, _ = setup
    few = some(words, explored[:100])
    expected, traces = None, []
    for ahead, processors in ((4, 0), (4, 1 << 20), (1, 0)):
        other = GpuEstimator(problem, limits={"AHEAD": ahead})
        other._processors, other.trace = processors, []  # which kernel explores
        got = other.run(few, corrections=True)
        assert other.fallbacks == 0
        expected = expected or got
        assert np.array_equal(got.label, expected.label)
        assert all(map(np.array_equal, got.supports, expected.supports))
        traces.append(other.trace)
    for trace in traces[1:]:
        assert len(trace) == len(traces[0])
        for a, b in zip(trace, traces[0], strict=True):
            if "pool" in a:
                assert np.array_equal(a["pool"].hash, b["pool"].hash)
            else:
                assert np.array_equal(a["score"], b["score"])
                for name in ("minimum", "size", "expanded"):
                    assert np.array_equal(a["classes"][name], b["classes"][name])


def test_host_sorting():
    rng = np.random.default_rng(0)
    for size in (0, 1, 50, 3 * SMALL):
        shot, slot = rng.integers(0, 40, size), rng.integers(0, 60, size)
        cost, value = rng.integers(0, 50, size), rng.integers(0, 9, size).astype(np.uint64)
        assert np.array_equal(_order(shot, cost, slot), np.lexsort((slot, cost, shot)))
        first = {}
        for i, key in enumerate(zip(shot, value, strict=True)):
            first.setdefault(key, i)
        assert sorted(_first_of_each(shot, value)) == sorted(first.values())


@pytest.mark.parametrize("setup, limits, cause", [
    ("bb72", {"DMAX": 16, "SIFT": 16}, "difference"), ("bb72", {"PMAX": 1, "SIFT": 16}, "moves"),
    ("kasai", {"CAP": 256, "RECORDS": 2}, "support"), ("kasai", {"WORDS": 40}, "words"),
    ("bb72", {"PAIRS": 60, "ALONE": 60}, "pairs"), ("bb72", {"CLASSES": 2}, "classes")], indirect=["setup"])
def test_fallback(setup, limits, cause):
    """Shots that exceed a capacity are decided by the native code, the others are not affected."""
    problem, estimator, words, explored, _ = setup
    small = GpuEstimator(problem, limits=limits)
    part = some(words, explored[:60])
    gpu, native = estimator.run(part), ReferenceEstimator(problem, threads=8).run(part)
    got = small.run(part)
    assert small.fallback_causes[cause] > 0
    assert np.all((got.label == gpu.label) | (got.label == native.label))
    np.testing.assert_array_equal(got.explored, native.explored)
