"""The sum over the loss times against an exact one, made from the loss probabilities of the
circuit."""

import numpy as np
import pytest
from loss_exact import refreshed_surface3

from feed.atom_loss import AtomLossFEED, CSSLossSimulator
from feed.atom_loss.memory import BLT_ORDER, ScheduledCode, UniformNoise, build_refreshed_memory
from feed.atom_loss.mid_swap import build_mid_swap_memory
from feed.codes import BIVARIATE_BICYCLE_CODES


def log_total(tables):
    """ln of the sum over all variables of a product of tables. The keys are the variables of each
    table.

    None if this needs a table of more than a million numbers.
    """
    tables, total = dict(tables), 0.0
    while any(tables):
        size = {v: n for key, t in tables.items() for v, n in zip(key, t.shape, strict=True)}
        near = {v: set().union(*(key for key in tables if v in key)) for v in size}
        cells = {v: np.prod([float(size[u]) for u in near[v]]) for v in near}
        v = min(cells, key=cells.get)
        if cells[v] > 1e6:
            return None
        names = sorted(near[v])
        operands = []
        for key in [key for key in tables if v in key]:
            operands += [tables.pop(key), [names.index(u) for u in key]]
        rest = [i for i, u in enumerate(names) if u != v]
        table = np.einsum(*operands, rest, optimize=True)
        key = tuple(names[i] for i in rest)
        tables[key] = tables.get(key, 1.0) * table / table.max()
        total += np.log(table.max())
    return total + np.log(tables[()])


class ExactTimes:
    """The histories of one shot, as tables over the loss sites of one or more atoms.

    If an atom may not be lost, or if it can be lost without a flag, "not lost" is its last
    site."""

    def __init__(self, decoder, flags):
        t, shift = decoder.graph.template, decoder.graph.n_primary
        wrong = {0: t.false_negative, 1: t.false_positive}  # by flag
        self.atoms = [h for h, f in enumerate(flags) if t.atoms[h] and (f or wrong[0])]
        self.size = {h: len(t.atoms[h]) + (not flags[h] or wrong[1] > 0) for h in self.atoms}
        pairs = {a: (b, gate.alpha) for gate in t.pairs for a, b in (gate.ends, gate.ends[::-1])}
        self.tables = {(h,): np.ones(self.size[h]) for h in self.atoms}
        for h in self.atoms:
            lost = np.arange(self.size[h]) < len(t.atoms[h])
            self.tables[(h,)] *= np.where(
                lost == flags[h], 1 - wrong[1 - flags[h]], wrong[flags[h]]
            )
            for k, site in enumerate(t.atoms[h]):
                partner, alpha = pairs.get((h, k), (None, 0.0))
                p, both = site.p, alpha * site.p + (1 - alpha) * site.p**2
                at, later = np.arange(self.size[h]) == k, np.arange(self.size[h]) > k
                if not partner:
                    self.tables[(h,)] *= np.where(at, p, np.where(later, 1 - p, 1))
                elif (other := partner[0]) not in self.atoms:  # this atom comes through
                    lost, kept = (p - both) / (1 - p), (1 - 2 * p + both) / (1 - p)
                    self.tables[(h,)] *= np.where(at, lost, np.where(later, kept, 1))
                elif h < other:
                    place = np.arange(self.size[other]) - partner[1]
                    a = np.where(at, 1, np.where(later, 0, 2))[
                        :, None
                    ]  # 1 lost here, 0 not yet, 2 before
                    b = np.where(place == 0, 1, np.where(place > 0, 0, 2))[None, :]
                    one = np.where(np.minimum(a, b) == 1, p, 1 - p)
                    two = np.choose(
                        np.minimum(a, 1) + np.minimum(b, 1), [1 - 2 * p + both, p - both, both]
                    )
                    gate = np.where((a == 2) & (b == 2), 1, np.where((a == 2) | (b == 2), one, two))
                    self.tables[h, other] = self.tables.get((h, other), 1.0) * gate
        self.guards = {(g.atom, g.column + shift * g.sector): (g.source, g.first) for g in t.guards}
        self.covers = {}  # by column: every atom with the loss sites that cover it
        for h in self.atoms:
            for k, site in enumerate(t.atoms[h]):
                for j in (
                    int(c) + shift * i for i, columns in enumerate(site.columns) for c in columns
                ):
                    self.covers.setdefault(j, {}).setdefault(h, []).append(k)

    def source(self, h, j):
        """The lost atom and its first site with which atom h covers column j, or None if h needs no
        other."""
        source = self.guards.get((h, j), (None, 0))
        return source if source[0] in self.atoms else None

    def always(self, j):
        return any(
            len(k) == self.size[h] and not self.source(h, j) for h, k in self.covers[j].items()
        )

    def log_sum(self, biases):
        tables = dict(self.tables)
        for j, covers in self.covers.items():
            if self.always(j):
                continue
            sources = {h: s for h in covers if (s := self.source(h, j))}
            names = tuple(sorted({*covers, *(h for h, _ in sources.values())}))
            sites = dict(zip(names, np.ix_(*(range(self.size[h]) for h in names)), strict=True))
            covered = False
            for h, own in covers.items():
                on = np.isin(sites[h], own)
                if h in sources:
                    on = on & (sites[sources[h][0]] >= sources[h][1])
                covered = covered | on
            tables[names] = tables.get(names, 1.0) * np.where(covered, 1 / (1 + biases[j]), 1)
        return log_total(tables)

    def quiet(self, biases, j):
        """The probability that nothing covers column j, given all others."""
        if j not in self.covers or self.always(j):
            return float(j not in self.covers)
        half, one = (
            self.log_sum(np.where(np.arange(len(biases)) == j, x, biases)) for x in (0.0, 1.0)
        )
        # The sums are quiet + covered and quiet + covered / 2.
        return 2 * np.exp(one - half) - 1


def memory(name, rounds, p, basis, period):
    code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES[name], BLT_ORDER)
    return build_refreshed_memory(code, rounds, UniformNoise(p), basis=basis, period=period)


def two_large_checks(p):
    """[[6,4,2]]: every check touches all atoms."""
    code = ScheduledCode.from_matrices(np.ones((1, 6), np.uint8), np.ones((1, 6), np.uint8))
    return build_refreshed_memory(code, 12, UniformNoise(p, loss_share=0.8), basis="X", period=None)


def with_wrong_flags(circuit, rate):
    circuit.false_positive, circuit.false_negative = rate, rate / 2
    return circuit


@pytest.mark.parametrize(
    "circuit, shots, error",
    [
        (refreshed_surface3(0.02, period=2), 30, 0.01),
        (refreshed_surface3(0.02, basis="X", period=None), 30, 0.01),
        (memory("[[144,12,12]]", 12, 0.007, "Z", 4), 3, 0.05),
        # Large groups of atoms
        (memory("[[72,12,6]]", 12, 0.007, "Z", None), 10, 0.01),
        # Columns that many atoms can cover, at up to 13 times each. In a quarter of the shots the
        # sum goes atom by atom.
        (two_large_checks(0.01), 60, 0.15),
        # Here all atoms are in the sum, and there are many loops.
        (with_wrong_flags(refreshed_surface3(0.04, rounds=1, period=None), 0.02), 20, 0.02),
        (with_wrong_flags(refreshed_surface3(0.02, rounds=1, basis="X", period=1), 0.02), 20, 0.02),
        (build_mid_swap_memory(3, 1, 0.05, 1), 20, 0.02),
        (build_mid_swap_memory(3, 1, 0.03, 0.5), 20, 0.02),
    ],
)
def test_sum_over_the_loss_times(circuit, shots, error):
    decoder = AtomLossFEED.from_circuit(circuit)
    rng, used = np.random.default_rng(2), 0
    flags = CSSLossSimulator(circuit).sample(shots, 4).loss_flags
    for f in flags[flags.any(axis=1)]:
        exact = ExactTimes(decoder, f)
        # Some columns have a fault or a random syndrome, and most of them are quiet.
        biases = np.where(rng.random(decoder.graph.n_cols) < 0.02, -1, 1) * rng.uniform(
            0.5, 0.999, decoder.graph.n_cols
        )
        if (log_sum := exact.log_sum(biases)) is None:
            continue
        used += 1
        total, quiet = decoder.sum_loss_times(f, biases)
        assert total == pytest.approx(log_sum, abs=error)
        for j in rng.choice(sorted(exact.covers), 5):
            assert quiet[j] == pytest.approx(exact.quiet(biases, j), abs=error)
    assert used > shots / 3
