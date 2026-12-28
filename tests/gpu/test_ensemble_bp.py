"""BP of the ensemble on the GPU: with float32 against the CPU code, with float16 against its steps in NumPy."""

import numpy as np
import pytest

from feed import EnsembleConfig
from feed.gpu.arrays import pack_bits
from feed.gpu.ensemble_stages import EnsemblePlan

from . import needs_gpu
from .cases import Case, sample_block
from .reference_stages import ReferenceEnsembleBP

cp = needs_gpu()
from feed.gpu.ensemble_bp import GpuEnsembleBP  # noqa: E402

CASES = [Case("bb72", 0.005), Case("surface5", 0.01), Case("bb288", 0.006)]
GENERATORS = ["perturbed_bp", "hybrid"]  # without and with memory and chains
SUM_UNIT = 1 / 64


def lanes_of(shots, runs, first):
    """All of `runs` runs from `first` on for every shot, with two values of the patience, in random slots."""
    shot = np.repeat(np.arange(shots), runs).astype(np.int32)
    run = np.tile(np.arange(first, first + runs), shots).astype(np.int32)
    row = np.random.default_rng(first).permutation(len(shot)).astype(np.int32)
    return shot, run, np.where(run % 3 == 0, 16, 8).astype(np.int32), row


def prepared(case, generator, shots, **options):
    plan = EnsemblePlan(case.problem(), EnsembleConfig.of(generator))
    syndromes, _ = sample_block(case, 12, shots)
    stage = GpuEnsembleBP(plan, **options)
    return plan, stage, plan.unit_rows.reduce(syndromes[syndromes.any(1)]), plan.config.chains or 3


def results(stage, row):
    out = stage.results()
    return out.hard.get()[row], out.reliability.get()[row]


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("case, shots", [  # blocks for few lanes and for many
    (CASES[0], 20), (CASES[0], 250), (CASES[1], 20), (CASES[1], 250), (CASES[2], 20), (CASES[2], 60)])
def test_float32_equals_cpu(case, shots, generator):
    plan, stage, syndromes, runs = prepared(case, generator, shots, compact=False, posterior=np.float32)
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


class HalfReference:
    """The steps of kernels/bp_tasks.cu with HALVES for all lanes at once, in the order `order` of the checks."""

    def __init__(self, plan, order):
        a = plan.reduced
        self.plan, self.order = plan, order
        self.lines = [a.check_columns[a.check_offsets[r] : a.check_offsets[r + 1]] for r in range(a.m)]
        self.matrix = np.zeros((a.m, a.n), np.float32)
        for r, line in enumerate(self.lines):
            self.matrix[r, line] = 1
        self.chain = None

    def run(self, syndromes, shot, run, patience):
        plan, half, single = self.plan, np.float16, np.float32
        a, c, lanes = plan.reduced, plan.config, len(shot)
        weights, gammas = plan.tables
        if self.chain is None:
            self.chain = np.zeros((len(syndromes), max(1, c.chains), a.n), single)
        given, llr = syndromes[shot, : a.m] != 0, weights[run]
        go_on = (run >= c.chains)[:, None] if c.chains else np.False_
        x = np.where(go_on, self.chain[shot, run % max(1, c.chains)], llr).astype(half)
        field, sums, message = x.copy(), np.zeros((lanes, a.n), half), [None] * a.m
        alive, fewest, progress = np.ones(lanes, bool), np.full(lanes, a.m + 1), np.zeros(lanes, int)
        iterations, residual = np.zeros(lanes, int), np.zeros(lanes, int)
        hard, last, history = np.zeros((lanes, a.n), bool), x.copy(), sums.copy()
        scaling, step = single(c.scaling), 0
        while alive.any():
            if gammas is not None:
                w, g = llr.astype(half), gammas[run].astype(half)
                following = (w.astype(np.float64) + g.astype(np.float64) * (x - w)).astype(half)
                x, field = x + (following - field), following
            met = np.zeros(lanes, int)
            for r in self.order:
                line = self.lines[r]
                before = x[:, line]
                met += (np.signbit(before).sum(1) + given[:, r]) & 1
                inputs = before if message[r] is None else before - message[r]
                size = np.abs(inputs)
                padded = np.pad(size, ((0, 0), (0, 1)), constant_values=np.inf)
                two = np.partition(padded, 1, axis=1)[:, :2]
                stored = (scaling * np.minimum(two.astype(single), single(65500))).astype(half)
                new = np.where(size == two[:, :1], stored[:, 1:], stored[:, :1])
                odd = (np.signbit(inputs).sum(1) + given[:, r]) & 1
                message[r] = np.where(np.signbit(inputs) ^ (odd == 1)[:, None], -new, new)
                x[:, line] = inputs + message[r]
            sums = (sums.astype(np.float64) + x.astype(np.float64) * SUM_UNIT).astype(half)
            step += 1
            wrong = ((np.signbit(x).astype(np.float32) @ self.matrix.T).astype(int) + given) & 1
            better = met < fewest
            fewest, progress = np.where(better, met, fewest), np.where(better, step, progress)
            stop = ~wrong.any(1) | (step >= c.max_iterations) | ((patience > 0) & (step - progress >= patience))
            now = alive & stop
            iterations[now] = np.where(wrong.any(1), -step, step)[now]
            residual[now], hard[now], last[now], history[now] = wrong.sum(1)[now], np.signbit(x)[now], x[now], sums[now]
            alive &= ~stop
        if c.chains:
            self.chain[shot, run % c.chains] = last
        return iterations, residual, hard, history.astype(single) / single(SUM_UNIT)


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("case, shots", [(CASES[0], 20), (CASES[0], 200), (CASES[1], 20), (CASES[1], 200), (CASES[2], 6)])
def test_float16_equals_numpy(case, shots, generator):
    plan, stage, syndromes, runs = prepared(case, generator, shots)
    assert stage.halves
    stage.reserve(len(syndromes), len(syndromes) * runs)
    reference, device = HalfReference(plan, stage.order), cp.asarray(syndromes)
    unit, a = plan.unit_rows, plan.reduced
    with np.errstate(over="ignore", invalid="ignore"):
        for first in (0, runs, 2 * runs):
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
