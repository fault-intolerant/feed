"""The energies of single configurations against sums over all loss times and sources of the
faults."""

import itertools

import numpy as np
import pytest
from loss_exact import refreshed_surface3
from test_loss_times import ExactTimes

from feed.atom_loss import AtomLossFEED
from feed.atom_loss.loss_graph import _pauli_bits


class ExactWeights:
    """ln of the weight of a configuration with few faults, in the lowest order of their rates."""

    def __init__(self, decoder, flags):
        own, pairs, both = _pauli_bits(decoder.graph.template)
        self.times = ExactTimes(decoder, flags)
        self.own = (1 - own) / 2
        self.sources = [
            {} for _ in own
        ]  # by column: the rate of the common source with every partner
        for (a, b), bias in zip(pairs.reshape(-1, 2).tolist(), both, strict=True):
            self.sources[a][b] = self.sources[b][a] = (1 - bias) / 2

    def histories(self):
        """The probability of every choice of the loss times, and the columns with a random bit."""
        t = self.times
        for choice in itertools.product(*(range(t.size[h]) for h in t.atoms)):
            site = dict(zip(t.atoms, choice, strict=True))
            covered = {
                j
                for j, covers in t.covers.items()
                for h, own in covers.items()
                if site[h] in own and (not (s := t.source(h, j)) or site[s[0]] >= s[1])
            }
            yield (
                np.prod([table[tuple(site[h] for h in key)] for key, table in t.tables.items()]),
                covered,
            )

    def explain(self, faults, covered):
        """The first fault has a source of its own, or a common one: with a covered column, or with
        another fault."""
        if not faults:
            return 1.0
        j, rest = faults[0], faults[1:]
        sources = self.sources[j]
        total = (self.own[j] + sum(sources[k] for k in covered & sources.keys())) * self.explain(
            rest, covered
        )
        for k in rest:
            if k in sources:
                total += sources[k] * self.explain([i for i in rest if i != k], covered)
        return total

    def log_weight(self, word):
        return np.log(
            sum(
                p * 0.5 ** len(c) * self.explain([j for j in word if j not in c], c)
                for p, c in self.histories()
            )
        )


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("lost", [1, 2])
def test_common_sources_near_lost_atoms(basis, lost):
    """Two faults with a common source, alone and with a third fault, which tells something about
    the loss times."""
    decoder = AtomLossFEED.from_circuit(refreshed_surface3(0.001, basis=basis, period=2))
    rng, errors = np.random.default_rng(1), []
    for _ in range(12):
        flags = np.zeros(decoder.graph.num_loss_flags, np.uint8)
        flags[rng.choice(len(flags), lost, replace=False)] = 1
        exact = ExactWeights(decoder, flags)
        near = sorted(exact.times.covers)
        pairs = [(a, b) for a in near for b in exact.sources[a] if a < b or b not in near]
        words = [[]]
        for i in rng.choice(len(pairs), min(8, len(pairs)), replace=False):
            others = [j for j in near if j not in pairs[i]]
            words += [pairs[i], *([*pairs[i], int(j)] for j in rng.permutation(others)[:3])]
        weights = np.array([exact.log_weight(word) for word in words])
        errors.extend(decoder.energies(flags, words) + weights - weights[0])
    assert len(errors) > 150
    assert np.sqrt(np.mean(np.square(errors))) < 0.1
    assert np.abs(errors).max() < 0.5
