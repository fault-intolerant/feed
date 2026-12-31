"""The exact reference for circuits written as instruction lists.

Works on any object with the attributes of feed.atom_loss.LossCircuit and its instructions, but
imports nothing from the decoder. A history maps the index of the readout of every lost atom to the
instruction at which it was lost.
"""

import itertools
import math
from collections import defaultdict

from .model import distribution

PAIRS = ("CX", "DEPOLARIZE2", "LOSS2")
SINGLES = ("R", "RX", "X_ERROR", "Z_ERROR", "DEPOLARIZE1", "LOSS1")


def _pairs(targets):
    return list(zip(targets[::2], targets[1::2], strict=True))


class ExactCircuit:
    """Fault columns, loss priors and exact output distributions of one circuit.

    Output bits: detectors, then auxiliary detectors, then observables. An atom must be
    reset before it is used again after a readout, and every readout reports loss.
    """

    def __init__(self, circuit):
        self.ops = list(circuit.instructions)
        self.false_positive, self.false_negative = circuit.false_positive, circuit.false_negative
        self.random_results = circuit.lost_results == "random"
        rows = [i.targets for i in self.ops if i.op == "DETECTOR"]
        self.primary = len(rows)
        rows += circuit.aux_detectors
        logical = defaultdict(list)
        self.sites, self.readouts = [], []
        opened = {}
        measured = 0
        self.start = []  # measurement offset of each instruction
        for i, op in enumerate(self.ops):
            self.start.append(measured)
            if op.op == "OBSERVABLE_INCLUDE":
                logical[int(op.arg)] += op.targets
            elif op.op in ("R", "RX"):
                for q in op.targets:
                    opened[q] = (i, [])
            elif op.op in ("LOSS1", "LOSS2"):
                for q in op.targets:
                    opened[q][1].append(i)
            elif op.op in ("M", "MX"):
                if not op.flag_loss:
                    raise ValueError("every readout must report loss")
                for q in op.targets:
                    begin, sites = opened.pop(q)
                    self.readouts.append((q, begin, i))
                    self.sites.append(sites)
                measured += len(op.targets)
            elif op.op not in PAIRS + SINGLES + ("DETECTOR",):
                raise ValueError(f"unsupported instruction {op.op}")
        self.ns = len(rows)
        rows += [logical[k] for k in range(len(logical))]
        self.k = len(logical)
        self.parities = rows  # distribution() only needs the number of outputs
        self.signature = [0] * measured
        for i, row in enumerate(rows):
            for m in row:
                self.signature[m] ^= 1 << i

    def _absent(self, history):
        """absent(q, i): the atom at q is already gone when instruction i starts."""
        gone = defaultdict(list)
        for h, site in history.items():
            q, _, end = self.readouts[h]
            if site not in self.sites[h]:
                raise ValueError("not a loss site of this atom")
            gone[q].append((site, end))
        return lambda q, i: any(site < i <= end for site, end in gone[q])

    def log_prior(self, history):
        """Log probability that the atoms are lost exactly as in the history."""
        absent = self._absent(history)
        hit = {(self.readouts[h][0], site) for h, site in history.items()}
        total = 0.0
        for i, op in enumerate(self.ops):
            if op.op == "LOSS1":
                for q in op.targets:
                    if not absent(q, i):
                        total += math.log(op.arg if (q, i) in hit else 1 - op.arg)
            elif op.op == "LOSS2":
                p, a = op.arg, op.arg2
                both = a * p + (1 - a) * p * p
                for pair in _pairs(op.targets):
                    here = [q for q in pair if not absent(q, i)]
                    lost = sum((q, i) in hit for q in here)
                    if len(here) == 2:
                        total += math.log((1 - 2 * p + both, p - both, both)[lost])
                    elif here:
                        total += math.log(p if lost else 1 - p)
        return total

    def columns(self, history):
        """Fair coin columns and (fault column, probability) pairs at fixed loss times."""
        absent = self._absent(history)
        x, z = defaultdict(int), defaultdict(int)
        fair, faults = [], []

        def single(q, p):
            r = 0.5 * (1 - (1 - 4 * p / 3) ** 0.5)
            faults.extend((v, r) for v in (x[q], z[q], x[q] ^ z[q]))

        for i in reversed(range(len(self.ops))):
            op = self.ops[i]
            here = {q: not absent(q, i) for q in op.targets} if op.op in PAIRS + SINGLES else {}
            if op.op in ("M", "MX"):
                for m, q in enumerate(op.targets, self.start[i]):
                    x[q] = z[q] = 0
                    if absent(q, i):  # its result is 0, or random
                        fair.append(self.signature[m] if self.random_results else 0)
                        continue
                    faults.append((self.signature[m], op.arg))
                    (x if op.op == "M" else z)[q] = self.signature[m]
            elif op.op in ("R", "RX"):
                for q in op.targets:
                    fair.append((z if op.op == "R" else x)[q])
                    x[q] = z[q] = 0
            elif op.op in ("LOSS1", "LOSS2"):
                pass  # the frame of a lost atom is already zero, see CX and M
            elif op.op == "CX":
                for c, t in _pairs(op.targets):
                    if here[c] and here[t]:
                        x[c] ^= x[t]
                        z[t] ^= z[c]
            elif op.op == "DEPOLARIZE1":
                for q in op.targets:
                    if here[q]:
                        single(q, op.arg)
            elif op.op in ("X_ERROR", "Z_ERROR"):
                for q in op.targets:
                    if here[q]:
                        faults.append(((x if op.op == "X_ERROR" else z)[q], op.arg))
            elif op.op == "DEPOLARIZE2":
                r = 0.5 * (1 - (1 - 16 * op.arg / 15) ** 0.125)
                for a, b in _pairs(op.targets):
                    if here[a] and here[b]:
                        for u in (0, x[a], z[a], x[a] ^ z[a]):
                            for v in (0, x[b], z[b], x[b] ^ z[b]):
                                faults.append((u ^ v, r))
                    elif op.arg2 and (here[a] or here[b]):
                        single(a if here[a] else b, 0.8 * op.arg)
        return [v for v in fair if v], [(v, p) for v, p in faults if v and p]

    def intervals(self, h):
        """Loss sites of one atom, grouped by the gates that ran before the loss."""
        q, begin, end = self.readouts[h]
        groups = defaultdict(list)
        gates = 0
        for i in range(begin, end):
            if self.ops[i].op == "CX" and q in self.ops[i].targets:
                gates += 1
            elif i in self.sites[h]:
                groups[gates].append(i)
        return list(groups.values())

    def lost_sets(self, flags, missed):
        """[(probability of the flags, lost atoms)]: some of the raised flags can be wrong, and at
        most `missed` lost atoms have none. A wrong flag changes nothing in the circuit."""
        alarm, miss = self.false_positive, self.false_negative
        flags = tuple(flags)
        others = [h for h, sites in enumerate(self.sites) if sites and h not in flags]
        out = []
        for right in range(len(flags) + 1) if alarm else (len(flags),):
            for wrong in range(missed + 1) if miss else (0,):
                quiet = len(self.readouts) - len(flags) - wrong
                p = (
                    (1 - miss) ** right
                    * alarm ** (len(flags) - right)
                    * miss**wrong
                    * (1 - alarm) ** quiet
                )
                for a in itertools.combinations(flags, right):
                    out += [(p, a + b) for b in itertools.combinations(others, wrong)]
        return out

    def mixture(self, flags, missed=0):
        """All `parts` in a list."""
        return list(self.parts(flags, missed))

    def parts(self, flags, missed=0):
        """(weight, [logical, syndrome] array) for the lost atoms and their distinguishable loss
        times, one by one.

        Sites between the same two gates give the same circuit. The weights are joint
        probabilities of the loss times and the flags. If flags can be missing, the sum leaves out
        more than `missed` lost atoms without one.
        """
        for p, lost in self.lost_sets(flags, missed):
            for cell in itertools.product(*[self.intervals(h) for h in lost]):
                weight = p * sum(
                    math.exp(self.log_prior(dict(zip(lost, sites, strict=True))))
                    for sites in itertools.product(*cell)
                )
                history = dict(zip(lost, (c[-1] for c in cell), strict=True))
                yield weight, distribution(self, *self.columns(history))
