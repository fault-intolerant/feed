"""Exact class probabilities for small CSS memories, with any number of rounds and of lost atoms.

`ExactCircuit` sums over all combinations of loss times and needs 2^n numbers for n detectors. Here
the circuit is followed in time instead. Between two gates the atoms are in a stabilizer state with
Pauli errors, mixed over the possible lost atoms. The results that were read are known, so the state
needs 2^(atoms) numbers for each set of lost atoms, however long the circuit is. Two histories that
lead to the same lost atoms and the same stabilizer group are added at once, so the number of sets
stays small. The loss flags must be exact.

A decoder gets the detectors and not the results themselves. Without losses this is the same,
because the results that are random without errors are independent of everything else. With losses
it is not: if two checks lose the atoms in which they differ, their results agree. So we sum over
these free bits. They are part of the state, like atoms, as long as some readout needs them.
"""

import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np
from compiled import library

CODES = (
    "R",
    "RX",
    "CX",
    "X_ERROR",
    "Z_ERROR",
    "DEPOLARIZE1",
    "DEPOLARIZE2",
    "LOSS1",
    "LOSS2",
    "M",
    "MX",
    "forget",
)
OP = np.dtype(
    [(n, "i4") for n in ("code", "a", "b", "measurement", "flag_a", "flag_b")]
    + [("p", "f8"), ("q", "f8"), ("free", "u8")]
)


@cache
def _library():
    made = library(Path(__file__).with_name("filter.cpp").read_text(), "-O3")
    made.exact_filter.restype = None
    return made


def _pointer(array):
    return array.ctypes.data_as(ct.c_void_p)


def _reduced(v, used, pivots):
    """Adds pivots to the bit set v until it is empty or has a highest bit without a pivot. used:
    which sets are in v."""
    while v and (h := v.bit_length()) in pivots:
        v, used = v ^ pivots[h][0], used ^ pivots[h][1]
    return v, used


def _solve(rows, targets, columns):
    """For every target a set of columns whose sum over GF(2) is the target. rows: bit sets of
    columns."""
    pivots = {}
    for c in columns:
        v, used = _reduced(sum((row >> c & 1) << r for r, row in enumerate(rows)), 1 << c, pivots)
        if v:
            pivots[v.bit_length()] = v, used
    solved = [_reduced(v, 0, pivots) for v in targets]
    return None if any(v for v, _ in solved) else [used for _, used in solved]


def _free_bits(rows, columns):
    """A basis of the sets of columns whose sum over GF(2) is zero, each over a short stretch of the
    list of columns."""
    pivots, out = {}, []
    for i, c in enumerate(columns):
        v, used = _reduced(sum((row >> c & 1) << r for r, row in enumerate(rows)), 1 << i, pivots)
        if v:
            pivots[v.bit_length()] = v, used
        else:
            out.append(used)
    # Different last columns by construction. Make the first ones different too.
    first = {}
    for w in sorted(out, key=int.bit_length):
        while (low := w & -w) in first:
            if first[low].bit_length() > w.bit_length():
                first[low], w = w, first[low]
            w ^= first[low]
        first[low] = w
    return list(first.values())


class ExactFilter:
    """The probabilities P(detectors, aux detectors, observables, loss flags) of one circuit.

    known_state=False: every observable begins with + or - with equal probability, and the classes
    are the changes of the observables. This is what a memory for unknown states needs. The circuit
    itself always begins with the same state, and a decoder that uses this has an advantage. For
    example, new atoms that replace a lost block can be in this state again.
    """

    def __init__(self, circuit, known_state=True):
        if circuit.false_positive or circuit.false_negative:
            raise ValueError("the loss flags must be exact")
        self.circuit = circuit
        rows = [x.targets for x in circuit.instructions if x.op == "DETECTOR"] + list(
            circuit.aux_detectors
        )
        self.checks = len(rows)
        logical = [[] for _ in range(circuit.num_observables)]
        for x in circuit.instructions:
            if x.op == "OBSERVABLE_INCLUDE":
                logical[int(x.arg)] += x.targets
        parities = [0] * (self.checks + len(logical))
        for i, row in enumerate([*rows, *logical]):
            for m in row:
                parities[i] ^= 1 << m
        # Codes with dependent checks have detectors that follow from others.
        kept, self.follows, pivots = [], [], {}
        for i, v in enumerate(parities):
            v, used = _reduced(v, 1 << i, pivots)
            if v:
                pivots[v.bit_length()] = v, used
                kept.append(i)
            elif i < self.checks:
                self.follows.append([used >> j & 1 for j in range(self.checks)])
            else:
                raise ValueError("an observable follows from the detectors")
        self.kept = [i for i in kept if i < self.checks]
        parities = [parities[i] for i in kept]
        size = len(self.kept)
        n = self.measurements = circuit.num_measurements
        single = self._singles()
        # The results that differ between the classes are in the last readout, if possible.
        unit = [1 << i for i in range(len(parities))]
        last = max((x for x in single if x[0] in ("M", "MX")), key=lambda x: x[3])[6]
        flips = _solve(parities, unit[size:], last) or _solve(parities, unit[size:], range(n))
        solved = _solve(parities, unit[:size], range(n))
        self.solve, self.flips = (
            np.array([[w >> m & 1 for m in range(n)] for w in sets], np.uint8).reshape(-1, n)
            for sets in (solved, flips)
        )
        order = self._order(single)
        starts = [] if known_state else self._starts(parities, size)
        self.scale = 2.0 ** (n - len(parities))
        order = self._with_free_bits(order, parities, starts)
        self.ops = np.array(
            [(CODES.index(op), a, b, m, f, g, p, q, w) for op, (a, b), (p, q), m, f, g, w in order],
            OP,
        )
        depends = self.flips.any(0)
        read = [k for k, x in enumerate(order) if x[3] >= 0 and depends[x[3]]]
        self.split = min(read)

    def _singles(self):
        """The operations on one or two atoms: name, atoms, arguments, measurement, numbers of the
        flags, readout group."""
        out, opened = [], {}
        measured = flag = 0
        for x in self.circuit.instructions:
            if x.op in ("DETECTOR", "OBSERVABLE_INCLUDE"):
                continue
            args = x.arg, x.arg2
            if x.op in ("CX", "DEPOLARIZE2", "LOSS2"):
                for pair in zip(x.targets[::2], x.targets[1::2], strict=True):
                    out.append([x.op, pair, args, -1, -1, -1, ()])
                    for q in pair:
                        opened[q].append(out[-1])
                continue
            group = range(measured, measured + len(x.targets))
            for q in x.targets:
                if x.op in ("R", "RX"):
                    opened[q] = []
                read = x.op in ("M", "MX")
                out.append(
                    [x.op, (q, -1), args, measured if read else -1, -1, -1, group if read else ()]
                )
                opened[q].append(out[-1])
                if read:
                    if not x.flag_loss:
                        raise ValueError("every readout must report loss")
                    for o in opened.pop(q):
                        o[4 + (o[1][0] != q)] = flag
                    measured, flag = measured + 1, flag + 1
        return out

    def _order(self, ops):
        """Another order with the same result that reads atoms early and prepares them late."""
        before, last = [], {}
        for i, x in enumerate(ops):
            atoms = [q for q in x[1] if q >= 0]
            before.append({last[q] for q in atoms if q in last})
            for q in atoms:
                last[q] = i
        done, out = set(), []
        left = [i for i, x in enumerate(ops) if x[3] >= 0]

        def needed(i):
            stack, need = [i], set()
            while stack:
                j = stack.pop()
                if j not in need and j not in done:
                    need.add(j)
                    stack.extend(before[j])
            return need

        while left:
            sets = {i: needed(i) for i in left[:64]}
            i = min(sets, key=lambda i: (sum(ops[j][0] in ("R", "RX") for j in sets[i]), i))
            out += [ops[j] for j in sorted(sets[i])]
            done |= sets[i]
            left.remove(i)
        return out

    def _starts(self, parities, size):
        """For every observable the first atoms whose other initial states change it, and no
        detector."""
        flips = [
            sum((row >> m & 1) << i for i, row in enumerate(parities))
            for m in range(self.measurements)
        ]
        x, z, atoms, last = {}, {}, [], self.measurements
        for i in range(len(self.circuit.instructions) - 1, -1, -1):
            op, q = self.circuit.instructions[i].op, self.circuit.instructions[i].targets
            if op in ("M", "MX"):
                last -= len(q)
                x |= {a: flips[last + k] if op == "M" else 0 for k, a in enumerate(q)}
                z |= {a: flips[last + k] if op == "MX" else 0 for k, a in enumerate(q)}
            elif op == "CX":
                for a, b in zip(q[::2], q[1::2], strict=True):
                    x[a] ^= x[b]
                    z[b] ^= z[a]
            elif op in ("R", "RX"):
                atoms += [(i, a, (x if op == "R" else z)[a]) for a in reversed(q)]
        atoms.reverse()
        rows = [
            sum((v >> i & 1) << k for k, (_, _, v) in enumerate(atoms))
            for i in range(len(parities))
        ]
        sets = _solve(rows, [1 << i for i in range(size, len(parities))], range(len(atoms)))
        if sets is None:
            raise ValueError("an observable does not depend on the initial state")
        count, name = {}, []  # atom, and how often it was prepared before
        for _, a, _ in atoms:
            name.append((a, count.setdefault(a, 0)))
            count[a] += 1
        return [{name[k] for k in range(len(atoms)) if w >> k & 1} for w in sets]

    def _with_free_bits(self, ops, parities, starts):
        """Adds to every readout the free bits that change its result, and a step after the last use
        of each. An observable without a known start also has a free bit, which changes the first
        states of some atoms."""
        read = [i for i, x in enumerate(ops) if x[3] >= 0]
        sets = sorted(_free_bits(parities, [ops[i][3] for i in read]), key=lambda w: w & -w)
        masks, ends, names, busy = (
            [0] * len(ops),
            [[] for _ in ops],
            list(range(64 - len(starts))),
            [],
        )
        for k, atoms in enumerate(starts):
            bit, count = 1 << (63 - k), {}
            for i, x in enumerate(ops):
                if x[0] in ("R", "RX"):
                    a = x[1][0]
                    masks[i] |= bit * ((a, count.setdefault(a, 0)) in atoms)
                    count[a] += 1
                if x[3] >= 0 and self.flips[k][x[3]]:
                    masks[i] ^= bit
                    end = i
            ends[end].append(bit)
        for w in sets:
            uses = [read[k] for k in range(len(read)) if w >> k & 1]
            for end, name in [b for b in busy if b[0] < uses[0]]:
                busy.remove((end, name))
                names.append(name)
            name = names.pop(0)
            busy.append((uses[-1], name))
            for i in uses:
                masks[i] ^= 1 << name
            ends[uses[-1]].append(1 << name)
        out = []
        for x, mask, end in zip(ops, masks, ends, strict=True):
            out.append([*x[:6], mask])
            out += [["forget", (-1, -1), (0, 0), -1, -1, -1, e] for e in end]
        return out

    def probabilities(self, detectors, aux, flags, threads=1):
        """P(detectors, aux, class, flags) for every shot and class. Bit k of a class is observable
        k."""
        flags = np.ascontiguousarray(flags, np.uint8)
        y = np.concatenate([detectors, aux], 1).astype(np.int64)
        possible = ~((y @ np.array(self.follows, np.int64).reshape(-1, self.checks).T) & 1).any(1)
        y = y[:, self.kept]
        k = len(self.flips)
        classes = np.arange(1 << k)[:, None] >> np.arange(k) & 1
        results = ((y @ self.solve.astype(np.int64)) & 1)[:, None] ^ (
            (classes @ self.flips.astype(np.int64)) & 1
        )[None]
        results, out = np.ascontiguousarray(results, np.uint8), np.zeros(results.shape[:2])
        ops, shots, classes = self.ops, len(flags), len(classes)
        _library().exact_filter(
            len(ops), _pointer(ops), self.measurements, flags.shape[1], shots, classes, self.split,
            _pointer(results), _pointer(flags), self.circuit.lost_results == "random", threads,
            _pointer(out),
        )  # fmt: skip
        return out * self.scale * possible[:, None]
