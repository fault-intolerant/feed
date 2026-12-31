"""What the faults and the lost atoms of a circuit can flip.

Every CSS sector is a decoding problem. Its columns are the Pauli faults, and everything that a lost
atom flips with probability 1/2. If a gate that would bring a random bit is skipped, then the
detectors that compare this bit with others see a fair coin. The same holds for the bits that the
atom had when it was lost, and for its result if that is filled in at random
(LossCircuit.lost_results). A loss at a given place makes a set of columns random.

For two or more lost atoms this is approximate: two of the coins can be the same, and a coin can be
missing because the other atom is lost too. A `Guard` treats the most frequent case.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import accumulate

import numpy as np

from .._typing import FloatArray, IntArray
from ..problem import DecodingProblem
from .circuit import Instruction, LossCircuit, pauli_faults

_LEAST_PRIOR = 1e-7  # of columns that only a lost atom flips


@dataclass(frozen=True)
class LossSite:
    """An instruction that can lose the atom, with probability p if it is still there.

    survival: the probability that no earlier site has lost it. columns: for every sector the
    columns that a loss here makes random.
    """

    instruction: int
    p: float
    survival: float
    columns: tuple[IntArray, ...]


@dataclass(frozen=True)
class PairLoss:
    """A gate that can lose both atoms at once. ends: the numbers of both atoms and of their
    sites."""

    ends: tuple[tuple[int, int], tuple[int, int]]
    p: float
    alpha: float


@dataclass(frozen=True)
class Guard:
    """The random bit of this column comes from the atom `source`, if that one is not lost before
    its site `first`."""

    sector: int
    atom: int
    column: int
    source: int
    first: int


@dataclass
class TemplateDEM:
    """The decoding problems of the first sector and, if the circuit has its detectors, of the
    second one.

    An atom here lasts from its reset to the readout that says whether it is lost; its number is
    that of the loss flag. atoms: its loss sites, the instructions that can lose it. fault_columns:
    the column of every Pauli fault in each sector, -1 if it flips nothing there. The faults are
    independent and have the probabilities fault_rates. false_positive, false_negative: see
    LossCircuit.
    """

    problems: tuple[DecodingProblem, ...]
    atoms: tuple[tuple[LossSite, ...], ...]
    pairs: tuple[PairLoss, ...]
    guards: tuple[Guard, ...]
    fault_columns: IntArray
    fault_rates: FloatArray
    false_positive: float = 0.0
    false_negative: float = 0.0

    @classmethod
    def from_circuit(cls, circuit: LossCircuit) -> TemplateDEM:
        """Follows every fault and every lost atom through the circuit. Refuses a circuit in which
        an atom can be lost without a loss flag, see LossCircuit."""
        if not (0 <= circuit.false_positive < 1 and 0 <= circuit.false_negative < 1):
            raise ValueError("the rates of wrong loss flags must be at least 0 and below 1")
        sectors = [_Sector(0, circuit.num_detectors, circuit.num_observables)]
        if circuit.num_aux_detectors:
            sectors.append(_Sector(sectors[0].stop, circuit.num_aux_detectors, 0))
        faults, rates, frames = _follow_back(circuit)
        for s in sectors:
            s.add_faults(faults, rates)
        lives, pairs = _follow_atoms(circuit)
        results = circuit.lost_results == "random"
        random = [[_random_masks(life, s, frames, results) for life in lives] for s in sectors]
        for s, masks in zip(sectors, random, strict=True):
            s.finish(m for sites, _ in masks for site in sites for m in site)

        def columns(h: int, k: int) -> tuple[IntArray, ...]:
            return tuple(s.columns(r[h][0][k]) for s, r in zip(sectors, random, strict=True))

        atoms = []
        for h, life in enumerate(lives):
            left = accumulate((1.0 - p for _, p in life.sites), lambda a, b: a * b, initial=1.0)
            atoms.append(
                tuple(
                    LossSite(i, p, survival, columns(h, k))
                    for k, ((i, p), survival) in enumerate(zip(life.sites, left, strict=False))
                )
            )
        guards = [
            Guard(k, h, s.column[mask], source.number, first)
            for k, (s, r) in enumerate(zip(sectors, random, strict=True))
            for h, (_, rules) in enumerate(r)
            for mask, source, first in rules
        ]
        of_faults = np.array([[s.column.get(f, -1) for f in s.faults] for s in sectors], np.int32)
        return cls(
            tuple(s.problem for s in sectors),
            tuple(atoms),
            tuple(pairs),
            tuple(guards),
            of_faults.reshape(len(sectors), -1),
            np.array(rates, np.float64),
            circuit.false_positive,
            circuit.false_negative,
        )


class _Sector:
    """The bits from `start` on in the sets of detectors and observables, and the columns made from
    them."""

    def __init__(self, start: int, detectors: int, observables: int):
        self.start, self.stop = start, start + detectors + observables
        self.all = (1 << (detectors + observables)) - 1
        self.detectors, self.observables = detectors, observables
        self.rates: dict[int, float] = {}
        self.column: dict[int, int] = {}

    def part(self, mask: int) -> int:
        return mask >> self.start & self.all

    def add_faults(self, faults: list[int], rates: list[float]) -> None:
        self.faults = [self.part(f) for f in faults]
        for mask, p in zip(self.faults, rates, strict=True):
            if mask:
                known = self.rates.get(mask, 0.0)
                self.rates[mask] = known + p - known * (2.0 * p)

    def finish(self, random: Iterator[int]) -> None:
        rates = dict.fromkeys(random, _LEAST_PRIOR) | {
            m: max(p, _LEAST_PRIOR) for m, p in self.rates.items()
        }
        split = {m: self._split(m) for m in rates}
        self.problem = DecodingProblem.from_mechanisms(
            {(frozenset(d), frozenset(o)): rates[m] for m, (d, o) in split.items()},
            self.detectors,
            self.observables,
        )
        # The order of the columns in this problem
        self.column = {m: j for j, m in enumerate(sorted(split, key=split.__getitem__))}

    def _split(self, mask: int) -> tuple[list[int], list[int]]:
        bits, n = _bits(mask), self.detectors
        return [b for b in bits if b < n], [b - n for b in bits if b >= n]

    def columns(self, masks: set[int]) -> IntArray:
        return np.array(sorted(map(self.column.__getitem__, masks)), np.int32)


def _bits(mask: int) -> list[int]:
    found = []
    while mask:
        found.append((mask & -mask).bit_length() - 1)
        mask &= mask - 1
    return found


def _rate(inst: Instruction) -> float:
    """The probability of each of its faults, if they are independent of each other."""
    if inst.op == "DEPOLARIZE1":
        return 0.5 * (1.0 - float(np.sqrt(1.0 - (4.0 / 3.0) * inst.arg)))
    if inst.op == "DEPOLARIZE2":
        return 0.5 * (1.0 - float((1.0 - (16.0 / 15.0) * inst.arg) ** 0.125))
    return inst.arg


# By instruction and atom: what an X and a Z flip.
Frames = dict[tuple[int, int], tuple[int, int]]


def _follow_back(circuit: LossCircuit) -> tuple[list[int], list[float], Frames]:
    """What each Pauli fault flips, their probabilities, and the frames right after every gate and
    loss site, and before every readout."""
    flips = [0] * circuit.num_measurements
    detectors = [x.targets for x in circuit.instructions if x.op == "DETECTOR"]
    observables = [
        (len(detectors) + int(x.arg), x.targets)
        for x in circuit.instructions
        if x.op == "OBSERVABLE_INCLUDE"
    ]
    second = enumerate(circuit.aux_detectors, len(detectors) + circuit.num_observables)
    for bit, targets in [*enumerate(detectors), *observables, *second]:
        for m in targets:
            flips[m] ^= 1 << bit
    faults: list[int] = []
    rates: list[float] = []
    frames: Frames = {}
    for i, inst, x, z, own in circuit.backwards(flips):
        if inst.op in ("CX", "LOSS1", "LOSS2"):
            frames.update({(i, q): (x[q], z[q]) for q in inst.targets})
        elif inst.op == "M":
            frames.update(
                {(i, q): (x[q] ^ f, z[q]) for q, f in zip(inst.targets, own, strict=True)}
            )
        elif inst.op == "MX":
            frames.update(
                {(i, q): (x[q], z[q] ^ f) for q, f in zip(inst.targets, own, strict=True)}
            )
        if inst.arg > 0 and (found := pauli_faults(inst, x, z, own)):
            faults += found
            rates += [_rate(inst)] * len(found)
    return faults, rates, frames


@dataclass
class _Life:
    """An atom from its reset to the readout that says whether it is lost."""

    qubit: int
    number: int = -1  # of its loss flag
    absorbs_z: bool = True  # the reset: in Z, or in X
    present: bool = True  # False from a readout with a flag to the next reset
    needs_flag: bool = False  # whether it was used after a site
    readout: tuple[int, bool] = (-1, False)  # the instruction, and whether it reads X
    sites: list[tuple[int, float]] = field(
        default_factory=list
    )  # every loss site: the instruction, and p
    gates: list[_Gate] = field(default_factory=list)


@dataclass
class _Gate:
    """What a CX brings to one of its atoms: to the target the bit in Z of the control, to the
    control the bit in X of the target."""

    instruction: int
    in_x: bool
    partner: _Life
    partner_sites: int  # so many loss sites had the partner before


def _follow_atoms(circuit: LossCircuit) -> tuple[list[_Life], list[PairLoss]]:
    """The atoms by the number of their loss flags, and the gates that can lose two of them at
    once."""
    now = [_Life(q) for q in range(circuit.num_qubits)]
    lives: list[_Life] = []
    pairs = []

    def use(q: int) -> None:
        if not now[q].present:
            raise ValueError(f"atom {q} needs a reset after the readout that flags its loss")
        now[q].needs_flag |= bool(now[q].sites)

    def end(q: int) -> None:
        if now[q].needs_flag:
            raise ValueError(f"atom {q} can be lost, but no readout has flag_loss=True for it")

    for i, inst in enumerate(circuit.instructions):
        t = inst.targets
        if inst.op in ("R", "RX"):
            for q in t:
                end(q)
                now[q] = _Life(q, absorbs_z=inst.op == "R")
        elif inst.op == "CX":
            for q in t:
                use(q)
            for c, d in zip(t[::2], t[1::2], strict=True):
                now[d].gates.append(_Gate(i, False, now[c], len(now[c].sites)))
                now[c].gates.append(_Gate(i, True, now[d], len(now[d].sites)))
        elif inst.op in ("LOSS1", "LOSS2") and inst.arg > 0:
            if inst.op == "LOSS2" and inst.arg2 > 0:
                for c, d in zip(t[::2], t[1::2], strict=True):
                    pairs.append((now[c], len(now[c].sites), now[d], len(now[d].sites), inst))
            for q in t:
                now[q].sites.append((i, inst.arg))
        elif inst.op in ("M", "MX"):
            for q in t:
                use(q)
                if inst.flag_loss:
                    now[q].number, now[q].readout = len(lives), (i, inst.op == "MX")
                    lives.append(now[q])
                    now[q] = _Life(q, present=False)
    for q in range(circuit.num_qubits):
        end(q)
    return lives, [
        PairLoss(((a.number, j), (b.number, k)), inst.arg, inst.arg2)
        for a, j, b, k, inst in pairs
        if min(a.number, b.number) >= 0
    ]


def _random_masks(
    life: _Life, sector: _Sector, frames: Frames, random_result: bool
) -> tuple[list[set[int]], list[tuple[int, _Life, int]]]:
    """What the coins of a lost atom flip in a sector: a set for every loss site. Also the rules for
    `Guard`: such a mask, the atom from which the bit comes, and its first site at which a loss is
    late enough."""

    def flipped(instruction: int, in_x: bool) -> int:
        """What an error flips in the result in Z (an X) or in X (a Z)."""
        return sector.part(frames[instruction, life.qubit][in_x])

    result = flipped(*life.readout)
    after = {result} - {0} if random_result else set()  # and by the gates that are skipped
    # The first gates bring only the Pauli that the reset absorbs. Until the last of them the other
    # Pauli has no coin. The readout is the last gate here. It brings the Pauli that does not change
    # its result.
    brings = [g.in_x for g in life.gates] + [not life.readout[1]]
    first_other = next((k for k, in_x in enumerate(brings) if in_x != life.absorbs_z), len(brings))
    sites: list[set[int]] = []
    masks = [flipped(g.instruction, g.in_x) for g in life.gates]
    left = list(zip(masks, life.gates, strict=True))
    for instruction, _ in reversed(life.sites):
        while left and left[-1][1].instruction >= instruction:
            after = after | {left.pop()[0]} - {0}
        now = {
            flipped(instruction, in_x)
            for in_x in (False, True)
            if in_x == life.absorbs_z or len(left) >= first_other
        }
        sites.append(after | now - {0})
    sites.reverse()
    # This Pauli first comes from the partner of one gate. If the partner is lost before, it does
    # not come. A rule is only possible if no other gate flips the same.
    rules = []
    if (
        first_other < len(masks)
        and (mask := masks[first_other]) not in (0, result)
        and masks.count(mask) == 1
    ):
        gate, covered = life.gates[first_other], [mask in s for s in sites]
        up_to_a_site = any(covered) and covered == sorted(covered, reverse=True)
        if up_to_a_site and gate.partner.number >= 0 and gate.partner_sites:
            rules.append((mask, gate.partner, gate.partner_sites))
    return sites, rules
