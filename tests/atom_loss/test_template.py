"""The columns that a lost atom makes random, against the fair coins of the exact circuit."""

from dataclasses import replace

import numpy as np
import pytest
from loss_exact import ExactCircuit, refreshed_surface3

from feed.atom_loss import LossCircuit
from feed.atom_loss.template import TemplateDEM


def basis(vectors):
    """An echelon form of the span over GF(2), by the highest bit."""
    rows = {}
    for v in vectors:
        if v := reduce(v, rows):
            rows[v.bit_length()] = v
    return rows


def reduce(v, rows):
    while v and v.bit_length() in rows:
        v ^= rows[v.bit_length()]
    return v


class Coins:
    """The random columns of the template at fixed loss times, as bit masks of the outputs of
    ExactCircuit."""

    def __init__(self, circuit):
        self.exact = exact = ExactCircuit(circuit)
        t = TemplateDEM.from_circuit(circuit)
        shifts = np.arange(exact.primary), exact.primary + np.arange(exact.ns - exact.primary)
        self.sectors = []
        for k, (p, rows) in enumerate(zip(t.problems, shifts, strict=False)):
            masks = [sum(1 << int(r) for r in rows[c != 0]) for c in p.checks.toarray().T]
            if k == 0:
                flips = p.observables.toarray()[0] != 0
                masks = [m | int(f) << exact.ns for m, f in zip(masks, flips, strict=True)]
            atoms = [[site.columns[k] for site in sites] for sites in t.atoms]
            sources = {(g.atom, g.column): (g.source, g.first) for g in t.guards if g.sector == k}
            self.sectors.append((masks, atoms, sources))
        self.slot = [{x.instruction: k for k, x in enumerate(sites)} for sites in t.atoms]
        # Of the sites between the same two gates, one.
        self.sites = [[cell[-1] for cell in exact.intervals(h)] for h in range(len(self.slot))]

    def columns(self, history):
        slots = {h: self.slot[h][site] for h, site in history.items()}
        for masks, atoms, sources in self.sectors:
            for h, k in slots.items():
                for j in atoms[h][k].tolist():
                    source, first = sources.get((h, j), (None, 0))
                    if source not in slots or slots[source] >= first:
                        yield masks[j]

    def certain(self, history, columns):
        """How many independent parities of detectors contain only lost atoms, and flip with some of
        the columns.

        If a lost result is 0, they are always 0. The coins of the template can flip them. This is
        no error, because it divides the probabilities by the same number at all loss times."""
        n, rows = self.exact.ns, self.exact.parities
        lost = sum(1 << h for h in history)
        read = [
            (sum(1 << m for m in set(row)) & ~lost) << n | 1 << i for i, row in enumerate(rows[:n])
        ]
        sets = [v for h, v in basis(read).items() if h <= n]
        return len(
            basis(sum(((u & c).bit_count() & 1) << k for k, u in enumerate(sets)) for c in columns)
        )

    def compare(self, history):
        """The dimensions of the span in the circuit, in the template, and of both together."""
        fair, model = self.exact.columns(history)[0], list(self.columns(history))
        less = 0 if self.exact.random_results else self.certain(history, model)
        return len(basis(fair)), len(basis(model)) - less, len(basis(fair + model)) - less


@pytest.mark.parametrize("results", ["zero", "random"])
@pytest.mark.parametrize("memory", ["Z", "X"])
@pytest.mark.parametrize("period", [2, None])
def test_random_columns(memory, period, results):
    coins = Coins(
        replace(refreshed_surface3(0.02, basis=memory, period=period), lost_results=results)
    )
    for h, sites in enumerate(coins.sites):
        for site in sites:
            fair, model, both = coins.compare({h: site})
            assert fair == model == both
            assert both > 0 or results == "zero"
    # Two atoms: no direction is missing, and few are too many. A random bit can reach both atoms.
    rng, extra = np.random.default_rng(1), 0
    for _ in range(1000):
        pair = rng.choice(len(coins.sites), 2, replace=False)
        fair, model, both = coins.compare({int(h): int(rng.choice(coins.sites[h])) for h in pair})
        assert both == model
        extra += model > fair
    assert extra < 40


def test_a_lost_result_that_is_certain():
    """All results are certain without errors. A rule with a coin for the lost result of atom 2
    would make that of atom 0 random."""
    c = LossCircuit()
    c.append("RX", [0, 1, 2])
    for gate in (0, 2), (2, 1), (0, 2):
        c.append("CX", gate)
        c.append("LOSS1", [2], 0.1)
    c.append("MX", [0, 1, 2], flag_loss=True)
    for m in range(3):
        c.append("DETECTOR", [m])
    c.append("OBSERVABLE_INCLUDE", [1], 0)
    coins = Coins(c)
    for site in coins.sites[2]:
        assert coins.compare({2: site}) == (0, 0, 0)


@pytest.mark.parametrize("memory", ["Z", "X"])
@pytest.mark.parametrize("period", [2, None])
def test_no_random_bit_from_a_missing_source(memory, period):
    """Some columns need another atom: if that one is lost too early, the random bit never comes."""
    coins, used = Coins(refreshed_surface3(0.02, basis=memory, period=period)), 0
    for _, atoms, sources in coins.sectors:
        for (h, j), (source, first) in sources.items():
            for a in coins.sites[h]:
                for b in coins.sites[source]:
                    if j in atoms[h][coins.slot[h][a]] and coins.slot[source][b] < first:
                        fair, model, both = coins.compare({h: a, source: b})
                        assert fair == model == both
                        used += 1
    assert used > 10
