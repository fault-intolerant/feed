"""BP of the ensemble by teams of blocks: with float32 against the CPU code, with float16 against its steps in NumPy
and against kernels/bp_tasks.cu, which does the same another way."""

import numpy as np
import pytest
from scipy.sparse import csr_array

from feed import DecodingProblem, EnsembleConfig
from feed.gpu.arrays import pack_bits
from feed.gpu.ensemble_stages import EnsemblePlan

from . import needs_gpu
from .cases import Case, sample_block
from .reference_stages import ReferenceEnsembleBP

cp = needs_gpu()
from feed.gpu.ensemble_bp import GpuEnsembleBP  # noqa: E402

from .test_ensemble_bp import HalfReference, lanes_of, results  # noqa: E402

# checks of many and of few columns, fixed columns; blocks of one team, of several
SHAPES = [{}, {"lanes": 32, "threads": 256, "blocks": 3, "widest": 32}, {"lanes": 8, "threads": 256, "widest": 8},
          {"lanes": 16, "threads": 256, "blocks": 1, "teams": 3}]


def prepared(problem, syndromes, generator, **options):
    plan = EnsemblePlan(problem, EnsembleConfig.of(generator))
    return plan, GpuEnsembleBP(plan, **options), plan.unit_rows.reduce(syndromes[syndromes.any(1)])


def sparse_problem(checks, columns, weight, p, shots):
    """A random matrix, and syndromes of errors with probability p."""
    rng = np.random.default_rng(3)
    rows = np.argpartition(rng.random((columns, checks), np.float32), weight, axis=1)[:, :weight]
    matrix = csr_array((np.ones(columns * weight, np.int32), (rows.ravel(), np.repeat(np.arange(columns), weight))),
                       shape=(checks, columns))
    flips = csr_array((rng.random((4, columns)) < 0.02).astype(np.uint8))
    problem = DecodingProblem.from_matrices(matrix.astype(np.uint8), flips, rng.uniform(p / 2, 2 * p, columns))
    errors = csr_array((rng.random((shots, columns), np.float32) < p).astype(np.int32))
    return problem, ((errors @ matrix.T).toarray() & 1).astype(np.uint8)


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp"])
@pytest.mark.parametrize("shape", range(len(SHAPES)))
@pytest.mark.parametrize("case", [Case("bb72", 0.005), Case("surface5", 0.01), Case("color7", 0.005)])
def test_float32_equals_cpu(case, generator, shape):
    plan, stage, syndromes = prepared(case.problem(), sample_block(case, 12, 60)[0], generator, compact=False,
                                      posterior=np.float32, wide={**SHAPES[shape], "halves": False})
    runs = plan.config.chains or 3
    reference = ReferenceEnsembleBP(plan, order=stage.order)
    for x in (stage, reference):
        x.reserve(len(syndromes), len(syndromes) * runs)
    device = cp.asarray(syndromes)
    for first in (0, runs, 2 * runs):  # runs of a chain go on from those before
        lanes = lanes_of(len(syndromes), runs, first)
        a, b = stage.run(device, *lanes), reference.run(syndromes, *lanes)
        ok = b.iterations > 0
        assert np.array_equal(a.iterations, b.iterations) and np.array_equal(a.residual, b.residual)
        assert np.array_equal(a.hash[ok], b.hash[ok])
        (hard, reliability), expected = results(stage, lanes[3]), reference.results()
        assert np.array_equal(hard[ok], expected.hard[lanes[3]][ok])
        assert np.array_equal(reliability[~ok], expected.reliability[lanes[3]][~ok])


@pytest.mark.parametrize("generator", ["perturbed_bp", "relay_bp"])
@pytest.mark.parametrize("case, shape", [(Case("surface5", 0.01), k) for k in range(len(SHAPES))]
                         + [(Case("bb72", 0.005), 0), (None, 0), (None, 1)])
def test_float16_equals_numpy(case, generator, shape):
    problem, syndromes = sparse_problem(900, 70_000, 3, 3e-4, 4) if case is None else (
        case.problem(), sample_block(case, 12, 20)[0])
    plan, stage, syndromes = prepared(problem, syndromes, generator, wide=SHAPES[shape])
    runs, unit, a = plan.config.chains or 3, plan.unit_rows, plan.reduced
    stage.reserve(len(syndromes), len(syndromes) * runs)
    reference, device = HalfReference(plan, stage.order), cp.asarray(syndromes)
    with np.errstate(over="ignore", invalid="ignore"):
        for first in (0, runs):
            shot, run, patience, row = lanes_of(len(syndromes), runs, first)
            out = stage.run(device, shot, run, patience, row)
            iterations, residual, hard, history = reference.run(syndromes, shot, run, patience)
            ok = iterations > 0
            assert np.array_equal(out.iterations, iterations) and np.array_equal(out.residual, residual)
            key = [np.bitwise_xor.reduce(a.key[h], initial=np.uint64(0)) for h in hard]
            assert np.array_equal(out.hash[ok], np.array(key, np.uint64)[ok])
            bits, reliability = results(stage, row)
            whole = np.zeros((len(shot), plan.arrays.n), np.uint8)
            whole[:, unit.columns], whole[:, unit.fixed] = hard, syndromes[shot, a.m :]
            assert np.array_equal(bits[ok], np.stack([pack_bits(x) for x in whole])[ok])
            assert np.array_equal(reliability[:, unit.columns][~ok], history[~ok])


@pytest.mark.parametrize("generator", ["perturbed_bp", "hybrid", "relay_bp"])
@pytest.mark.parametrize("case", [Case("bb72full", 0.004), Case("surface9", 0.006), Case("hgp", 0.02), None])
def test_equals_blocks(case, generator):
    """Many lanes, so that they take the places of others. The last problem does not fit into shared memory."""
    problem, syndromes = sparse_problem(1500, 70_000, 4, 6e-4, 300) if case is None else (
        case.problem(), sample_block(case, 40, 700)[0])
    plan, alone, syndromes = prepared(problem, syndromes, generator, threads=None if case else 512)
    assert alone.halves and alone.wide is None
    teams = GpuEnsembleBP(plan, wide={"layer": alone.layout.layer})
    runs, device = plan.config.chains or 2, cp.asarray(syndromes)
    for x in (teams, alone):
        x.reserve(len(syndromes), len(syndromes) * runs)
    for first in (0, runs):
        lanes = lanes_of(len(syndromes), runs, first)
        a, b = teams.run(device, *lanes), alone.run(device, *lanes)
        ok = b.iterations > 0
        assert np.array_equal(a.iterations, b.iterations) and np.array_equal(a.residual, b.residual)
        assert np.array_equal(a.hash[ok], b.hash[ok])
        row = cp.asarray(lanes[3])
        c, d = teams.results(), alone.results()
        good = cp.asarray(ok)
        assert bool((c.hard[row] == d.hard[row])[good].all())
        assert bool((c.reliability[row] == d.reliability[row])[~good].all())
