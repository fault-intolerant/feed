"""The GPU OSD stage against the native search (ReferenceOSD): equal bit for bit, order included."""

import numpy as np
import pytest

from feed.gpu.arrays import ProblemArrays, pack_bits
from feed.gpu.reference import ReferenceOSD
from feed.gpu.stages import BPBatch, OSDBatch

from . import needs_gpu
from .cases import Case, sample_block
from .reference_stages import bp_outcomes, make_ensemble

cupy = needs_gpu()
from feed.gpu.osd import GpuOSD  # noqa: E402

CASES = {"bb72": (Case("bb72", 0.005), 160), "bb144": (Case("bb144", 0.005), 48),
         "bb288": (Case("bb288", 0.004), 12), "surface3": (Case("surface3", 0.01), 40),
         "surface7": (Case("surface7", 0.005), 40), "bb72full": (Case("bb72full", 0.004), 12),
         "hgp": (Case("hgp", 0.01), 60), "kasai": (Case("kasai", 0.02), 12),
         "surface17": (Case("surface17", 0.004), 12)}  # so many checks that some arrays leave shared memory
BLOCK = 70_000  # a tuning block


def assert_equal(got: OSDBatch, expected: OSDBatch) -> None:
    np.testing.assert_array_equal(got.count, expected.count)
    for i, count in enumerate(expected.count):
        np.testing.assert_array_equal(got.cost[i, :count], expected.cost[i, :count])
        np.testing.assert_array_equal(got.label[i, :count], expected.label[i, :count])
        np.testing.assert_array_equal(got.length[i, :count], expected.length[i, :count])
        np.testing.assert_array_equal(got.hash[i, :count], expected.hash[i, :count])
        for j in range(count):
            size = expected.length[i, j]
            np.testing.assert_array_equal(got.support[i, j, :size], expected.support[i, j, :size])


def on_gpu(bp: BPBatch) -> BPBatch:
    return BPBatch(bp.converged, bp.iterations, bp.label, cupy.asarray(bp.hard),
                   cupy.asarray(bp.reliability))


def check(gpu, reference, syndromes, shot, bp, row, extra) -> OSDBatch:
    shot, row = np.asarray(shot, np.int32), np.asarray(row, np.int32)
    expected = reference.run(syndromes, shot, bp, row, extra)
    got = gpu.run(cupy.asarray(syndromes), shot, on_gpu(bp), row, extra)
    assert got.count.dtype == np.int32 and got.cost.dtype == np.int64
    assert got.label.dtype == np.uint64 and got.length.dtype == np.int32
    assert got.support.dtype == np.int32
    assert_equal(got, expected)
    return got


@pytest.fixture(scope="module", params=CASES)
def setup(request):
    """problem, stages, syndromes, and BP outcomes of several runs: some converged, most not."""
    case, lanes = CASES[request.param]
    problem = case.problem()
    syndromes, _ = sample_block(case, BLOCK)
    shot = np.arange(256, dtype=np.int32)
    first = bp_outcomes(problem, syndromes, shot, np.zeros(256, np.int32))
    hard = np.concatenate([shot[~first.converged], shot[first.converged][:lanes // 4]])
    shot = np.repeat(hard, 3)[:lanes].astype(np.int32)
    run = np.tile(np.arange(3, dtype=np.int32), len(hard))[:lanes]
    return problem, GpuOSD(problem), ReferenceOSD(problem), syndromes, shot, bp_outcomes(problem, syndromes, shot, run)


def test_equals_reference(setup):
    problem, gpu, reference, syndromes, shot, bp = setup
    rng = np.random.default_rng(1)
    row = rng.permutation(len(shot)).astype(np.int32)  # rows of bp are not the lanes
    # extra also on lanes that did not converge: the descent does not need the syndrome
    check(gpu, reference, syndromes, shot[row], bp, row, rng.random(len(row)) < 0.5)
    assert gpu.fallbacks == 0


@pytest.mark.parametrize("step", [20, 200])
def test_ties(setup, step):
    """Rounded reliabilities have many ties, among them -0 and +0."""
    problem, gpu, reference, syndromes, shot, bp = setup
    few = slice(0, min(len(shot), 16))
    rel = np.round(bp.reliability[few] / step).astype(np.float32)
    assert np.signbit(rel[rel == 0]).any() and not np.signbit(rel[rel == 0]).all()
    rel[1] = 0.0
    rel[2] = np.where(np.arange(rel.shape[1]) % 2, -0.0, 0.0)
    rounded = BPBatch(bp.converged[few], bp.iterations[few], bp.label[few], bp.hard[few], rel)
    row = np.arange(len(rel))
    check(gpu, reference, syndromes, shot[few], rounded, row, np.zeros(len(row), bool))


def test_random_order(setup):
    """Reliabilities without any structure: long scans, heavy candidates, long descents."""
    problem, gpu, reference, syndromes, shot, _ = setup
    a, rng = ProblemArrays.from_problem(problem), np.random.default_rng(2)
    lanes, both = 6, np.arange(12) % 6
    rel = rng.normal(size=(lanes, a.n)).astype(np.float32)
    hard = pack_bits((rng.random((lanes, a.n)) < 0.01).astype(np.uint8))
    bp = BPBatch(np.zeros(lanes, bool), np.zeros(lanes, np.int32), np.zeros(lanes, np.uint64), hard, rel)
    check(gpu, reference, syndromes, shot[both], bp, both, np.arange(12) >= lanes)


FIELDS = ("count", "cost", "label", "length", "support", "hash")


@pytest.mark.parametrize("lanes", [1, 16, 300])
def test_batch_sizes(setup, lanes):
    """A lane does not depend on the others of the call."""
    problem, gpu, reference, syndromes, shot, bp = setup
    if lanes > 60 and len(shot) < 40:
        lanes = 130  # more lanes than processors is what matters
    row = np.arange(lanes) % len(shot)
    base = np.arange(min(lanes, len(shot)))
    extra = np.arange(len(shot)) % 3 == 0
    expected = reference.run(syndromes, shot[base], bp, base, extra[base])
    for _ in range(4 if lanes > 60 else 1):  # races show only now and then, with many lanes
        got = gpu.run(cupy.asarray(syndromes), shot[row], on_gpu(bp), row.astype(np.int32), extra[row])
        for start in range(0, lanes, len(shot)):
            part = slice(start, min(start + len(shot), lanes))
            size = part.stop - part.start
            assert_equal(OSDBatch(*(getattr(got, f)[part] for f in FIELDS)),
                         OSDBatch(*(getattr(expected, f)[:size] for f in FIELDS)))


def test_no_lanes_and_no_solution(setup):
    problem, gpu, reference, syndromes, shot, bp = setup
    empty = np.zeros(0, np.int32)
    assert len(gpu.run(cupy.asarray(syndromes), empty, on_gpu(bp), empty, empty.astype(bool)).count) == 0
    # flipping one check of a dependent set leaves a syndrome without an error
    wrong = np.repeat(syndromes[shot[:1]], problem.num_checks + 1, axis=0)
    wrong[np.arange(problem.num_checks), np.arange(problem.num_checks)] ^= 1
    index = np.arange(problem.num_checks + 1)[-24:]
    row = np.zeros(len(index), np.int32)
    got = check(gpu, reference, wrong, index, bp, row, np.zeros(len(index), bool))
    assert got.count[-1] > 0


@pytest.mark.parametrize("setup", ["bb72", "hgp"], indirect=True)
def test_fallback(setup):
    """Lanes that exceed a table of the kernel are searched by the native code. Little room for moves alone does not lead
    there as a rule: the words are lowered a few at a time."""
    problem, _, reference, syndromes, shot, bp = setup
    lanes = np.arange(8)
    for limits in ({"TMAX": 8, "PMAX": 2}, {"LOG": 8}):
        small = GpuOSD(problem, limits=limits)
        check(small, reference, syndromes, shot[lanes], bp, lanes, np.zeros(8, bool))
    assert small.fallbacks > 0
    assert set(small.fallback_causes) == {"log"}


@pytest.mark.parametrize("setup", ["bb72", "surface3", "hgp"], indirect=True)
def test_other_sizes(setup):
    problem, _, _, syndromes, shot, bp = setup
    lanes = np.arange(16) % 8
    for sizes in ({"pair_columns": 10, "shortlist": 5}, {"pair_columns": 0, "shortlist": 1},
                  {"shortlist": 24}, {"shortlist": 31}):
        gpu, reference = GpuOSD(problem, **sizes), ReferenceOSD(problem, **sizes)
        check(gpu, reference, syndromes, shot[lanes], bp, lanes, np.arange(16) >= 8)


def test_second_attempt(setup):
    """The kernel with more room, on all lanes."""
    problem, _, reference, syndromes, shot, bp = setup
    lanes = np.arange(130) % min(len(shot), 24)
    gpu = GpuOSD(problem, roomy=True)
    check(gpu, reference, syndromes, shot[lanes], bp, lanes, np.arange(130) % 3 == 0)
    assert gpu.fallbacks == 0


def test_strong_noise():
    """Long lists and descents: the first kernel lowers their words a few at a time. One with little room for the moves
    of a word leaves some lanes to the second attempt."""
    case, lanes = Case("bb288", 0.006), 400
    problem, (syndromes, _) = case.problem(), sample_block(case, BLOCK)
    row = np.arange(lanes, dtype=np.int32)
    bp = bp_outcomes(problem, syndromes, row, row % 16)
    small = GpuOSD(problem, limits={"PMAX": 8})
    small._second = GpuOSD(problem, roomy=True)
    for gpu in (GpuOSD(problem), small):
        check(gpu, ReferenceOSD(problem), syndromes, row, bp, row, bp.converged)
        assert gpu.fallbacks == 0
    assert 0 < small.fallback_causes["moves"] < lanes


@pytest.mark.parametrize("columns", [40, 1.5])
def test_few_bits_for_the_costs(columns, monkeypatch):
    """The largest cost in a key is that of so many columns, and all above it count as equal. Real words have fewer than
    40, so nothing changes; with 1.5 the order among the candidates is lost, but the words are still right."""
    from feed.gpu import osd

    case = Case("bb72", 0.004)
    problem, syndromes = case.problem(), sample_block(case, 90_000)[0][:200]
    expected = make_ensemble(problem).decode(syndromes, corrections=True)
    normal, changed = osd.GpuOSD.__init__, []

    def init(self, problem, **options):
        for bits in (64, None):
            if bits is None:  # as many as this one needs
                bits = self.size["AB"] + self.size["BB"] + int(columns * self.size["WEIGHTIEST"]).bit_length()
            with monkeypatch.context() as patch:
                patch.setattr(osd, "KEY_BITS", bits)
                patch.setattr(osd, "LEAST_COLUMNS", 0)
                normal(self, problem, **options)
        changed.append(self.size["MOST_COST"])

    monkeypatch.setattr(osd.GpuOSD, "__init__", init)
    decoder = make_ensemble(problem)
    got = decoder.decode(syndromes, corrections=True)
    assert changed
    matrix = problem.checks.T.tocsr()
    for syndrome, support in zip(syndromes, got.supports, strict=True):
        np.testing.assert_array_equal(np.asarray(matrix[support].sum(0)).ravel() % 2, syndrome)
    if columns == 40:
        np.testing.assert_array_equal(got.label, expected.label)
        assert all(np.array_equal(a, b) for a, b in zip(got.supports, expected.supports, strict=True))
    one = [decoder.decode(x[None], corrections=True) for x in syndromes[:100]]
    np.testing.assert_array_equal([x.label[0] for x in one], got.label[:100])
