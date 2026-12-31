"""The belief propagation (joint_inference.cpp, loss_times.cpp) on random factor graphs without
loops, where it must be exact.

A factor graph has up to 12 columns in two sectors. Its factors are detectors of one sector, Pauli
sources that flip a column in each, and lost atoms with 2 to 4 loss times that cover some of their
columns with fair bits. Every new factor meets the old graph in one column. The bias that the code
gives to a column after 80 iterations, from everything but its own detectors, is compared with the
sum over all columns and loss times. This tests the messages of the detectors, alone and in blocks,
of the sources and of the atoms together.
"""

import ctypes as ct
from itertools import product

import numpy as np
from compiled import library

CODE = r"""
#include "joint_inference.cpp"
#include "loss_times.cpp"
using namespace feed::atom_loss;
extern "C" void infer(const int* sizes, const int** ints, const double** doubles,
                      const uint8_t* syndrome, const double* quiet, int iterations, int block,
                      float* out) {
    LossGraph g{};
    g.n_cols = sizes[0], g.n_checks = sizes[1], g.n_epochs = sizes[2], g.n_pairs = sizes[3];
    g.n_primary = sizes[4], g.n_primary_checks = sizes[5];
    const int** to[] = {&g.row_offsets, &g.row_cols, &g.col_offsets, &g.col_rows,
                        &g.time_offsets, &g.partners, &g.mask_offsets, &g.mask_cols,
                        &g.active_offsets, &g.active_slots, &g.guard_sources, &g.pair_cols};
    for (int i = 0; i < 12; ++i) *to[i] = ints[i];
    g.time_prior = doubles[0], g.ratios = doubles[1];
    g.private_bias = doubles[2], g.pair_bias = doubles[3];
    LossTimes times(g);
    const std::vector<uint8_t> flags(g.n_epochs, 1);
    times.start(flags.data());
    const JointInference::Settings settings{iterations, block};
    JointInference bp(g, times, settings);
    bp.start(syndrome, {quiet, size_t(g.n_cols)}, whole(g));
    bp.run(iterations, whole(g));
    std::ranges::copy(bp.biases(whole(g)), out);
}
"""


class Tree:
    def __init__(self, rng):
        self.n, self.checks, self.pairs, self.atoms = 1, [], [], []
        size, sector = rng.integers(4, 13), [0]
        while self.n < size:
            old, kind = int(rng.integers(self.n)), rng.integers(3)
            new = 1 if kind == 1 else int(rng.integers(1, min(3, size - self.n) + 1))
            columns = [old, *range(self.n, self.n + new)]
            self.n += new
            if kind == 0:
                sector += [sector[old]] * new
            elif kind == 1:
                sector.append(1 - sector[old])
            else:
                sector += rng.integers(0, 2, new).tolist()
            if kind == 0:
                self.checks.append(columns)
            elif kind == 1:
                self.pairs.append(columns)
            else:  # some loss times can cover the same
                covers = rng.random((rng.integers(2, 5), len(columns))) < 0.5
                self.atoms.append((columns, rng.dirichlet(np.ones(len(covers))), covers))
        # The columns and the checks of the first sector come first
        place = np.argsort(np.argsort(sector, kind="stable")).tolist()
        self.first = sector.count(0)
        self.checks = sorted(sorted(place[j] for j in columns) for columns in self.checks)
        self.pairs = [sorted(place[j] for j in columns) for columns in self.pairs]
        self.atoms = [([place[j] for j in columns], p, covers) for columns, p, covers in self.atoms]
        self.private = 1 - 2 * rng.uniform(0.001, 0.3, self.n)
        self.sources = 1 - 2 * rng.uniform(0.001, 0.3, len(self.pairs))
        self.syndrome = rng.integers(0, 2, len(self.checks)).astype(np.uint8)

    def exact(self):
        n, all_sets = self.n, np.arange(1 << self.n)
        bits = all_sets[:, None] >> np.arange(n) & 1
        fourier = np.prod(np.where(bits, self.private, 1), 1)
        for (i, j), s in zip(self.pairs, self.sources, strict=True):
            fourier *= np.where(bits[:, i] ^ bits[:, j], s, 1)
        total = np.zeros(1 << n)
        for times in product(*(range(len(p)) for _, p, _ in self.atoms)):
            weight, covered = 1.0, np.zeros(n, bool)
            for t, (columns, p, covers) in zip(times, self.atoms, strict=True):
                weight *= p[t]
                covered[np.array(columns)[covers[t]]] = True
            total += weight * ~bits[:, covered].any(1)
        x = (fourier * total).reshape([2] * n)
        for axis in range(n):
            a, b = np.split(x, 2, axis)
            x = np.concatenate([a + b, a - b], axis)
        x = x.reshape(-1)
        out = np.empty(n)
        for j in range(n):
            fits = np.ones(1 << n, bool)
            for columns, s in zip(self.checks, self.syndrome, strict=True):
                if j not in columns:
                    fits &= bits[:, columns].sum(1) % 2 == s
            out[j] = (x * fits * (1 - 2 * bits[:, j])).sum() / (x * fits).sum()
        return out

    def by_code(self, infer, block, iterations=80):
        of_column = [[r for r, c in enumerate(self.checks) if j in c] for j in range(self.n)]

        def offsets(rows):
            return np.cumsum([0, *map(len, rows)])

        def flat(rows):
            return [x for r in rows for x in r]

        lengths = [len(p) + 1 for _, p, _ in self.atoms]  # with survival
        starts, quiet = np.cumsum([0, *lengths]), np.ones(self.n)
        masks, columns_of, active = [], [], []
        for (columns, p, covers), start in zip(self.atoms, starts, strict=False):
            here = [k for k in range(len(columns)) if covers[:, k].any()]
            columns_of.append([columns[k] for k in here])
            masks += here
            active += [(start + np.flatnonzero(covers[:, k])).tolist() for k in here]
            for k, j in enumerate(columns):
                quiet[j] *= 1 - p[covers[:, k]].sum()
        slots = int(starts[-1])
        lost, stays = np.zeros(slots), np.zeros(slots)
        for (_, p, _), start in zip(self.atoms, starts, strict=False):
            lost[start : start + len(p)], stays[start + len(p)] = p, 1
        ints = [
            offsets(self.checks), flat(self.checks), offsets(of_column), flat(of_column),
            starts, [-1] * 2 * slots, offsets(columns_of), flat(columns_of),
            offsets(active), flat(active), [-1] * 2 * len(masks), flat(self.pairs),
        ]  # fmt: skip
        ints = [np.array([*x, 0], np.int32) for x in ints]
        doubles = [
            np.concatenate([stays, lost, [0]]), np.ones(3 * slots + 1),
            self.private.copy(), np.append(self.sources, 0.0),
        ]  # fmt: skip
        first_checks = sum(c[0] < self.first for c in self.checks)
        counts = (
            self.n,
            len(self.checks),
            len(self.atoms),
            len(self.pairs),
            self.first,
            first_checks,
        )
        sizes = np.array(counts, np.int32)
        out, syndrome = np.empty(self.n, np.float32), np.append(self.syndrome, np.uint8(0))

        def p(a):
            return a.ctypes.data_as(ct.c_void_p)

        def lists(arrays):
            return (ct.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))

        infer.restype = None
        infer(
            p(sizes), lists(ints), lists(doubles), p(syndrome), p(quiet), iterations, block, p(out)
        )
        return out


def test_messages_are_exact_without_loops():
    infer, rng = library(CODE, "-O2").infer, np.random.default_rng(11070)
    without_iterations = 0.0
    for _ in range(500):
        tree = Tree(rng)
        want = tree.exact()
        for block in 1, 6:
            assert np.abs(tree.by_code(infer, block) - want).max() < 1e-4
        without_iterations = max(without_iterations, np.abs(tree.by_code(infer, 6, 0) - want).max())
    assert without_iterations > 0.1
