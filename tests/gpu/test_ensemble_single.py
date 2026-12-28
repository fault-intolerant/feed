"""Single shots of the ensemble: the same decisions as in a batch, whatever starts ahead of need."""

import ctypes
import dataclasses
import re
import threading

import numpy as np
import pytest

from feed import EnsembleConfig

from . import needs_gpu
from .cases import Case, sample_block
from .reference_stages import make_ensemble

cupy = needs_gpu()
from feed.gpu import single_ensemble  # noqa: E402
from feed.gpu.ensemble_bp import GpuEnsembleBP  # noqa: E402
from feed.gpu.single_ensemble import SingleEnsemble  # noqa: E402

from .test_ensemble_wide import sparse_problem  # noqa: E402

FIELDS = ("label", "explored", "runs_used", "converged_runs", "searches_used", "bp_iterations", "words")
CASES = {"bb72": (Case("bb72", 0.005), 200), "surface5": (Case("surface5", 0.01), 150),
         "color7": (Case("color7", 0.005), 100), "kasai": (Case("kasai", 0.02), 60)}


def make(case, generator, **changes):
    decoder = make_ensemble(case.problem(), dataclasses.replace(EnsembleConfig.of(generator), **changes))
    return decoder, single(decoder)


def single(decoder, **options):
    stages = decoder.workers[0]
    return SingleEnsemble(decoder.plan, stages.bp, stages.osd, stages.estimator, **options)


def assert_same(one, syndromes, expected, *, most_given_back=0):
    given_back = 0
    for i, syndrome in enumerate(syndromes):
        got = one.decode(syndrome, corrections=True)
        if got is None:
            given_back += 1
            continue
        for name in FIELDS:
            assert getattr(got, name) == getattr(expected, name)[i], (i, name)
        np.testing.assert_array_equal(got.support, expected.supports[i])
        without = one.decode(syndrome)
        assert without.support is None and without.label == got.label
    one.finish()
    assert given_back <= most_given_back


@pytest.mark.parametrize("generator", ["perturbed_bp", "hybrid", "relay_bp"])
@pytest.mark.parametrize("name", CASES)
def test_same_as_batch(name, generator):
    case, shots = CASES[name]
    decoder, one = make(case, generator)
    syndromes = sample_block(case, 80_000)[0][:shots]
    expected = decoder.decode(syndromes, corrections=True)
    assert_same(one, syndromes, expected, most_given_back=shots // 20)
    again = decoder.decode(syndromes, corrections=True)  # they share the stages
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(again, name), getattr(expected, name))


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp"])
@pytest.mark.parametrize("changes", [
    {"search_every": 2}, {"search_every": 0}, {"max_runs": 1}, {"max_runs": 5}, {"max_runs": 23}, {"patience": 2},
    {"votes_after_convergence": 0}, {"votes_after_convergence": 4}])
def test_settings(generator, changes):
    case = Case("bb72", 0.006)
    decoder, one = make(case, generator, **changes)
    syndromes = sample_block(case, 80_001)[0][:80]
    assert_same(one, syndromes, decoder.decode(syndromes, corrections=True))


@pytest.mark.parametrize("scatter, votes", [(0.15, 8), (0.5, 30), (1.0, 30)])
def test_both_patiences(scatter, votes):
    """Runs whose patience is not known yet start with both. Whichever is right, the shot does not start again as often,
    and the decision is that of a batch. With more scatter the patience changes sooner and more than once."""
    case = Case("bb72", 0.008)
    decoder, one = make(case, "perturbed_bp", scatter=scatter, votes=votes, agree_votes=min(votes, 5))
    syndromes = sample_block(case, 80_011)[0][:300]
    expected = decoder.decode(syndromes, corrections=True)
    assert_same(one, syndromes, expected, most_given_back=15)
    count = {"others": 0, "restarts": 0}
    for syndrome in syndromes:
        one.decode(syndrome)
        for name in count:
            count[name] += one.last[name]
    one.finish()
    assert count["others"] > 300 and count["restarts"] < 150


@pytest.mark.parametrize("options", [
    {"ahead": 1}, {"ahead": 200}, {"growth": 30}, {"early": 1}, {"early": 99}, {"prepare": False}])
def test_schedules(options):
    case = Case("bb72", 0.006)
    decoder, _ = make(case, "hybrid")
    syndromes = sample_block(case, 80_002)[0][:80]
    assert_same(single(decoder, **options), syndromes, decoder.decode(syndromes, corrections=True))


@pytest.mark.parametrize("room", ["enough", "little"])
@pytest.mark.parametrize("name", ["bb72", "color7"])
def test_classes_in_one_launch(name, room, monkeypatch):
    """The two ways to compare the classes, whichever is sooner."""
    case = CASES[name][0]
    decoder = make_ensemble(case.problem(), workers=1)
    stage = decoder.workers[0].estimator
    if room == "little":
        monkeypatch.setitem(stage._many, "LONG", 2)  # columns of a word
    one, syndromes = single(decoder), sample_block(case, 80_005)[0][:300]
    expected, settings = decoder.decode(syndromes), one._estimator._settings
    compared = np.flatnonzero(expected.explored)
    assert len(compared) > 20
    for spent in ((1, 0), (0, 1)):  # seconds of the trials: in phases, in one launch
        settings.tried, settings.spent[:] = 1 << 20, spent
        for i in compared:
            assert one.decode(syndromes[i]).label == expected.label[i]
    settings.tried, settings.spent[:] = 0, (0, 0)
    for i in compared:
        assert one.decode(syndromes[i]).label == expected.label[i]
    assert settings.tried > 5 and (room == "enough" or settings.spent[0] < settings.spent[1])
    one.finish()


@pytest.mark.parametrize("generator", ["perturbed_bp", "hybrid", "relay_bp"])
def test_too_large_for_shared_memory(generator):
    """BP of the batches is another kernel then, see ensemble_wide.py."""
    problem, syndromes = sparse_problem(700, 50_500, 3, 4e-4, 60)
    decoder = make_ensemble(problem, generator, workers=1, window=32)
    assert decoder.workers[0].bp.wide
    assert_same(single(decoder), syndromes, decoder.decode(syndromes, corrections=True), most_given_back=3)


@pytest.mark.parametrize("halves, lanes, blocks", [(True, 4, None), (True, 2, 3), (True, 8, 7), (False, 4, 5)])
@pytest.mark.parametrize("generator", ["perturbed_bp", "hybrid", "relay_bp"])
@pytest.mark.parametrize("name", ["bb72", "surface5", "color7"])
def test_team_of_blocks(name, generator, halves, lanes, blocks, monkeypatch):
    """The kernel for problems like the one above, with columns that are fixed by a check, few lanes, other numbers."""
    case = CASES[name][0]
    decoder = make_ensemble(case.problem(), generator, workers=1)
    stages = decoder.workers[0]
    options = {} if halves else {"compact": False, "posterior": np.float32}
    if not halves:
        stages.bp = GpuEnsembleBP(decoder.plan, wide={"halves": False}, **options)
    layer = (stages.bp.wide or stages.bp.layout).layer
    bp = GpuEnsembleBP(decoder.plan, wide={"layer": layer, "halves": halves}, **options)
    with monkeypatch.context() as patch:
        patch.setattr(single_ensemble, "TEAM_RUNS", lanes)
        if blocks:
            make = single_ensemble._Team.__init__
            patch.setattr(single_ensemble._Team, "__init__",
                          lambda self, plan, teams, _, mail: make(self, plan, teams, blocks, mail))
        one = SingleEnsemble(decoder.plan, bp, stages.osd, stages.estimator)
    syndromes = sample_block(case, 80_010)[0][:80]
    assert_same(one, syndromes, decoder.decode(syndromes, corrections=True), most_given_back=4)


@pytest.mark.parametrize("options", [{"ahead": 1}, {"ahead": 200}, {"growth": 30}, {"early": 1}, {"early": 99}])
def test_schedules_of_a_team(options):
    case = Case("bb72", 0.006)
    decoder = make_ensemble(case.problem(), "hybrid", workers=1)
    stages = decoder.workers[0]
    bp = GpuEnsembleBP(decoder.plan, wide={"layer": stages.bp.layout.layer})
    syndromes = sample_block(case, 80_002)[0][:80]
    assert_same(SingleEnsemble(decoder.plan, bp, stages.osd, stages.estimator, **options), syndromes,
                decoder.decode(syndromes, corrections=True))


@pytest.mark.parametrize("team, processors", [(False, 17), (False, 20), (True, 5), (True, 6), (True, 12)])
def test_few_processors(team, processors, monkeypatch):
    """Of a smaller GPU, as far as this one can pretend: without room for the runs beside the searches it decodes in
    batches of one shot."""
    case = Case("bb72", 0.006)
    decoder = make_ensemble(case.problem(), "perturbed_bp", workers=1)
    stages, syndromes = decoder.workers[0], sample_block(case, 80_011)[0][:30]
    expected = decoder.decode(syndromes, corrections=True)
    if team:
        stages.bp = GpuEnsembleBP(decoder.plan, wide={"layer": stages.bp.layout.layer})
    monkeypatch.setattr(stages.osd, "_processors", processors)
    if processors in (5, 17):
        with pytest.raises(ValueError, match="processors"):
            single(decoder)
        assert decoder.decode(syndromes[:1]).label == expected.label[:1] and not decoder.overlap
    else:
        assert_same(single(decoder), syndromes, expected, most_given_back=2)


@pytest.mark.parametrize("change", {
    "elimination": (r"(kCancelled;\n +if \(s.overflow)\) return kLongList;", r"\1 || round == 2) return kLongList;"),
    "log": (r"if \(round == ROUNDS\) return kLongLog;", "if (round == 2) return kLongLog;"),
    "large": (r"(constexpr bool QUICK = )", r"\1false && "),
    "columns": (r"if \(num_pivots == RANK \|\| enough\) return kReady;\n"
                r"(?=    if \(lane.sorted == N\) return kRankTooLow;\n    return syndrome_left\(m, syndrome, s\))",
                "if (num_pivots == RANK || enough) return lane.sorted < N ? kFewColumns : kReady;\n"),
    "words": (r"if \(size > WORD_GAINS\)", "if (size > 0)"),
}.items(), ids=lambda change: change[0])
def test_little_room(change, monkeypatch):
    """What a search does if it exceeds the room of its faster steps."""
    make_module, (old, new) = cupy.RawModule, change[1]
    changed = 0

    def module(code, **options):
        nonlocal changed
        code, count = re.subn(old, new, code)
        changed += count
        return make_module(code=code, **options)

    case = CASES["bb72"][0]
    decoder = make_ensemble(case.problem(), "perturbed_bp")
    with monkeypatch.context() as patch:
        patch.setattr("feed.gpu.single_ensemble.cp.RawModule", module)
        one = single(decoder)
    assert changed == 1
    syndromes = sample_block(case, 80_004)[0][:60]
    assert_same(one, syndromes, decoder.decode(syndromes, corrections=True), most_given_back=3)


def test_decoder_takes_the_way_for_one_shot():
    case = Case("bb72", 0.005)
    decoder = make_ensemble(case.problem())
    syndromes = sample_block(case, 80_001)[0][:40]
    expected = decoder.decode(syndromes, corrections=True)
    for i in range(len(syndromes)):
        got = decoder.decode(syndromes[i : i + 1], corrections=True)
        for name in FIELDS:
            assert getattr(got, name)[0] == getattr(expected, name)[i], (i, name)
        np.testing.assert_array_equal(got.supports[0], expected.supports[i])
        if i == 20:  # batches in between
            np.testing.assert_array_equal(decoder.decode(syndromes).label, expected.label)
    assert decoder._single is not None


def test_decoders_in_turns():
    """The kernels of a decoder do not wait while another one works. All decisions are those of a batch."""
    case = Case("bb72", 0.004)
    decoders = [make_ensemble(case.problem(), g, workers=1)
                for g in ("perturbed_bp", "hybrid", "relay_bp")]
    syndromes = sample_block(case, 80_007)[0][:300]
    expected = [d.decode(syndromes).label for d in decoders]
    waiting = lambda d: any(  # noqa: E731
        x > 0 for group in d._single._groups for x in (group.bp_leaves, group.osd_leaves))
    for portion in (1, 7):
        for i, syndrome in enumerate(syndromes):
            k = i // portion % 3
            assert decoders[k].decode(syndrome[None]).label[0] == expected[k][i]
            assert not any(waiting(d) for j, d in enumerate(decoders) if j != k and d._single is not None)
    decoders[1].decode(syndromes[:20])
    assert not any(waiting(d) for d in decoders)


def test_no_memory(monkeypatch):
    """The arrays of the estimator may find no room: the shot is decoded as a batch then, and the next ones too."""
    case = Case("bb72", 0.005)
    decoder, one = make(case, "perturbed_bp")
    syndromes = sample_block(case, 80_002)[0][:40]
    expected = decoder.decode(syndromes, corrections=True)

    def claim():
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(one._estimator, "claim", claim)
        for _ in range(2):
            with pytest.raises(MemoryError):
                one.decode(syndromes[0])
    assert_same(one, syndromes, expected)
    decoder.decode(syndromes[:1])
    decoder.decode(syndromes)  # the kernels for single shots leave
    monkeypatch.setattr(decoder._single._estimator, "claim", claim)
    for i in range(3):
        assert decoder.decode(syndromes[i : i + 1]).label[0] == expected.label[i]
    assert decoder._single is None
    np.testing.assert_array_equal(decoder.decode(syndromes).label, expected.label)


def test_made_again_after_no_memory():
    """A new object for single shots waits for its own launches of the estimator, not for those of the one before."""
    case = Case("bb72", 0.006)
    decoder = make_ensemble(case.problem(), workers=1)
    syndromes = sample_block(case, 80_003)[0][:200]
    expected = decoder.decode(syndromes)
    hard = np.flatnonzero(expected.explored)
    assert len(hard) >= 10
    for i in hard:
        got = decoder.decode(syndromes[i : i + 1])
        assert (got.label[0], got.explored[0]) == (expected.label[i], expected.explored[i])
        decoder._single.finish()
        decoder._single = None


@pytest.mark.parametrize("name", ["bb72", "color7"])
def test_pairs_on_the_host(name, monkeypatch):
    """As many pairs of words as there are, not only a few, are looked at on the host first."""
    monkeypatch.setattr("feed.gpu.single_ensemble.FEW", 1 << 20)
    case, shots = CASES[name]
    decoder, one = make(case, "perturbed_bp")
    syndromes = sample_block(case, 80_003)[0][:shots]
    assert_same(one, syndromes, decoder.decode(syndromes, corrections=True), most_given_back=shots // 20)


def holder():
    """A kernel that holds half a processor with each block for some time, a stream for it, and the processors."""
    code = """extern "C" __global__ void hold(long long time) {
        extern __shared__ volatile char room[];
        long long start, now;
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(start));
        do asm volatile("mov.u64 %0, %globaltimer;" : "=l"(now)); while (now - start < time);
        room[threadIdx.x] = 0;
    }"""
    kernel, stream = cupy.RawModule(code=code).get_function("hold"), cupy.cuda.Stream()

    def hold(blocks, milliseconds):
        with stream:
            kernel((blocks,), (1024,), (np.int64(milliseconds * 1_000_000),), shared_mem=48 << 10)

    return hold, stream, cupy.cuda.Device().attributes["MultiProcessorCount"]


def test_processors_taken():
    """The first block of a kernel may be alone on the GPU for longer than it waits for work, as those of other decoders
    hold the processors: the other blocks still do their runs when they get there."""
    hold, stream, processors = holder()
    decoder, one = make(Case("bb72", 0.005), "perturbed_bp")
    syndromes = sample_block(Case("bb72", 0.005), 80_004)[0][:12]
    expected = decoder.decode(syndromes)
    pairs = [group.pair for group in one._groups]
    for i, syndrome in enumerate(syndromes):
        one.finish()  # so that the shot needs new kernels
        hold(2 * processors - 1 - i % 6, 40)  # two blocks on a processor, but for a few
        got = one.decode(syndrome)
        assert got is not None and got.label == expected.label[i]
        stream.synchronize()
    # late blocks of a kernel are gone before the next one with the same memory starts
    assert pairs == [group.pair for group in one._groups] == [k % 3 for k in range(len(pairs))]


def test_runs_that_go_on_from_others():
    """A run that goes on from another one may get onto the GPU only when the shot is over and the memory of that one has
    a run of the next shot: it must not wait for it."""
    hold, stream, processors = holder()
    decoder, _ = make(Case("bb72", 0.005), "hybrid", votes_after_convergence=0)
    one = single(decoder, prepare=False, early=99, growth=1)
    syndromes = sample_block(Case("bb72", 0.005), 80_004)[0][:200]
    expected = decoder.decode(syndromes)
    easy = np.flatnonzero(expected.runs_used == 1)[:9]
    settings = one._settings
    blocks = settings.step + settings.searchers
    for k in range(0, len(easy), 3):
        for i, ahead in zip(easy[k : k + 3], (8, 17, 8), strict=True):
            if ahead > 8:  # the first group is on the GPU, and there is no room for the second one
                hold(2 * (processors - blocks), 40)
            settings.ahead = ahead
            assert one.decode(syndromes[i]).label == expected.label[i]
        end = threading.Thread(target=one.finish, daemon=True)
        end.start()
        end.join(20)
        assert not end.is_alive()
        stream.synchronize()


def test_too_large_for_the_kernel(monkeypatch):
    make_module = cupy.RawModule
    monkeypatch.setattr("feed.gpu.single_ensemble.cp.RawModule", lambda code, **options: make_module(
        code=code.replace("static_assert(sizeof(Board) <= BOARD_BYTES", "static_assert(sizeof(Board) < 9"), **options))
    case = Case("bb72", 0.005)
    decoder = make_ensemble(case.problem(), workers=1)
    syndromes = sample_block(case, 80_002)[0][:3]
    assert decoder.decode(syndromes[:1]).label[0] == decoder.decode(syndromes).label[0]
    assert decoder._single is None and not decoder.overlap


def test_no_memory_for_a_launch():
    """If other programs have the memory of the GPU, a launch may fail: the shot is decoded as a batch then."""
    case = Case("bb72", 0.005)
    decoder = make_ensemble(case.problem(), workers=1)
    syndromes = sample_block(case, 80_002)[0][:12]
    expected = decoder.decode(syndromes)
    launch, left = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, *[ctypes.c_uint] * 7, *[ctypes.c_void_p] * 3), 0

    def fails(*args):
        nonlocal left
        left -= 1
        return 2 if left < 0 else right(*args)

    for k in range(len(syndromes)):
        decoder.overlap = True
        decoder.decode(syndromes[:1])
        settings = decoder._single._settings
        decoder._single.finish()
        right, wrong, left = launch(settings.launch), launch(fails), k % 4
        settings.launch = ctypes.cast(wrong, ctypes.c_void_p)
        for i in range(k, len(syndromes)):
            assert decoder.decode(syndromes[i : i + 1]).label[0] == expected.label[i]
        assert decoder._single is None
