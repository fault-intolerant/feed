"""CSS memory whose data atoms are replaced by one-bit teleportation.

The noise is the uniform model of arXiv:2612.30843, Sec. II C. One rate p gives, per operation:
  reset              flip p/2, loss p/2
  single-qubit gate  depolarizing p/2, loss p/2
  two-qubit gate     depolarizing p/2, then each atom alone p/4 and both p/4
  idle time step     depolarizing p/20, loss p/20
  measurement        flip p/2, no loss, exact loss flag
A gate with a missing atom does nothing, but its depolarizing channel still acts on the survivor.
Only Z resets and measurements are native, so the X basis costs a Hadamard. UniformNoise can also
share p between Pauli errors and losses in another way.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import reduce
from typing import Literal

import numpy as np

from .._typing import BitArray
from ..codes import BivariateBicycleCode, gf2
from .circuit import LossCircuit

Layers = tuple[tuple[tuple[int, int], ...], ...]
Order = Sequence[int]
Basis = Literal["X", "Z"]

# Order of the terms (a1, a2, a3, b1, b2, b3) of an X check and (b1, b2, b3, a1, a2, a3) of a
# Z check in the gross-code circuit of the BLT decoder (arXiv:2612.30843). The paper does not list
# it, so it was read from the circuit in the authors' public code, github.com/caltech-practical-qec.
# No code was taken from there.
BLT_ORDER: tuple[Order, Order] = ((0, 2, 1, 5, 4, 3), (2, 1, 0, 3, 5, 4))


@dataclass(frozen=True)
class UniformNoise:
    """Channel strengths of the uniform model at physical rate p.

    Losses have the share `loss_share` of p, Pauli errors the rest. 1/2 is the model of
    arXiv:2612.30843, whose rates are listed in the module feed.atom_loss.memory.
    With pair_loss=False a gate loses its two atoms independently, each with the same probability as
    before.
    """

    p: float
    loss_share: float = 0.5
    pair_loss: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.p <= 0.5 and 0.0 <= self.loss_share <= 1.0):
            raise ValueError("p must lie in [0, 0.5], and the share of the losses in [0, 1]")

    @property
    def pauli(self) -> float:
        return self.p * (1 - self.loss_share)

    @property
    def loss(self) -> float:
        return self.p * self.loss_share

    @property
    def gate_loss(self) -> tuple[float, float]:
        """LOSS2 arguments for three independent draws: atom 1, atom 2 and both, half of `loss`
        each."""
        keep = 1 - self.loss / 2
        single = 1 - keep**2
        if not single or not self.pair_loss:
            return single, 0.0
        both = 1 - 2 * keep**2 + keep**3
        return single, (both - single**2) / (single * (1 - single))


def gate_layers(checks: BitArray, seed: int | None = None) -> Layers:
    """Layers of (check, data) pairs in which every atom has at most one gate.

    There are as many as the largest weight of a row or a column, which is the least possible number
    [Koenig 1916]. The seed gives another order of the gates.
    """
    rows, n = checks.shape
    gates = np.argwhere(checks) + [0, rows]  # the nodes are the checks and then the data
    if seed is not None:
        np.random.default_rng(seed).shuffle(gates)
    partner = np.full((rows + n, max([*checks.sum(0), *checks.sum(1)], default=0)), -1)
    for c, q in gates.tolist():
        # a layer that is free at c, and one that is free at q
        a, b = (int(np.argmin(partner[v])) for v in (c, q))
        path = [q]  # exchange both layers on the path of their gates from q. It never comes to c
        while (v := int(partner[path[-1], a if len(path) % 2 else b])) >= 0:
            path.append(v)
        partner[np.ix_(path, [a, b])] = partner[np.ix_(path, [b, a])]
        partner[c, a], partner[q, a] = q, c
    return tuple(
        tuple((c, int(q) - rows) for c, q in enumerate(layer) if q >= 0)
        for layer in partner[:rows].T
    )


@dataclass(frozen=True)
class ScheduledCode:
    """CSS code with parallel gate layers of (check, data) pairs, X checks first. Make one with
    from_matrices, from_bb or the functions of feed.atom_loss.codes."""

    num_data: int
    x_layers: Layers
    z_layers: Layers
    logical_x: BitArray
    logical_z: BitArray
    num_x: int
    num_z: int

    @property
    def hx(self) -> BitArray:
        return self._matrix(self.x_layers, self.num_x)

    @property
    def hz(self) -> BitArray:
        return self._matrix(self.z_layers, self.num_z)

    def _matrix(self, layers: Layers, rows: int) -> BitArray:
        h = np.zeros((rows, self.num_data), np.uint8)
        for layer in layers:
            for gate in layer:
                h[gate] = 1
        return h

    @classmethod
    def from_matrices(
        cls,
        hx: BitArray,
        hz: BitArray,
        *,
        layers: tuple[Layers, Layers] | None = None,
        seed: int | None = None,
    ) -> ScheduledCode:
        """Any CSS code. Without `layers` for the X and the Z checks, they come from
        `gate_layers`."""
        hx, hz = (np.atleast_2d(np.asarray(h, np.uint8)) for h in (hx, hz))
        if hx.shape[1] != hz.shape[1] or gf2.multiply(hx, hz.T).any():
            raise ValueError("the X and the Z checks must commute")
        x_layers, z_layers = layers or (gate_layers(hx, seed), gate_layers(hz, seed))
        for h, rows in (hx, x_layers), (hz, z_layers):
            gates = sorted(gate for layer in rows for gate in layer)
            if gates != list(map(tuple, np.argwhere(h).tolist())):
                raise ValueError("the layers must have one gate for every one of the check matrix")
            if any(
                len(set(atoms)) < len(atoms) for layer in rows for atoms in zip(*layer, strict=True)
            ):
                raise ValueError("an atom has two gates in one layer")
        z = gf2.independent_modulo(hz, gf2.nullspace(hx))
        x = gf2.independent_modulo(hx, gf2.nullspace(hz))
        if not len(z):
            raise ValueError("the code has no logical qubit")
        x = gf2.multiply(gf2.inverse(gf2.multiply(x, z.T)), x)  # x @ z.T = identity
        return cls(hx.shape[1], x_layers, z_layers, x, z, len(hx), len(hz))

    @classmethod
    def from_bb(
        cls, code: BivariateBicycleCode, order: tuple[Order, Order] = BLT_ORDER
    ) -> ScheduledCode:
        """One layer per term of a check, in the given order for X and Z checks. The default is the
        order of the gross-code circuit of arXiv:2612.30843."""
        weights = len(code.x_check_support(0)), len(code.z_check_support(0))
        if [sorted(k) for k in order] != [list(range(w)) for w in weights]:
            raise ValueError("each order must list every term of a check once")
        cells = range(code.num_cells)
        x = [code.x_check_support(c) for c in cells]
        z = [code.z_check_support(c) for c in cells]
        return cls(
            code.num_qubits,
            tuple(tuple((c, x[c][k]) for c in cells) for k in order[0]),
            tuple(tuple((c, z[c][k]) for c in cells) for k in order[1]),
            code.logical_x,
            code.logical_z,
            code.num_cells,
            code.num_cells,
        )


class _Timeline:
    """Collect single-atom noise between the gates of an atom and emit it once.

    A loss only matters relative to the next gate or readout of the atom, and a Pauli
    fault before a loss in the same interval has no effect. Merging is therefore exact.
    """

    def __init__(self, num_qubits: int, noise: UniformNoise):
        self.circuit = LossCircuit()
        self.noise = noise
        self.pauli = np.ones(num_qubits)  # Bloch vector shrinkage
        self.alive = np.ones(num_qubits)
        self.active: set[int] = set()
        self.touched: set[int] = set()

    def _wait(self, qubits: Iterable[int], part: int) -> None:
        """One step. Its noise is that of a gate divided by `part`."""
        qs = list(qubits)
        self.pauli[qs] *= 1 - 4 * (self.noise.pauli / part) / 3
        self.alive[qs] *= 1 - self.noise.loss / part

    def _flush(self, qubits: Iterable[int]) -> None:
        for op, state, scale in (("DEPOLARIZE1", self.pauli, 0.75), ("LOSS1", self.alive, 1.0)):
            groups: dict[float, list[int]] = defaultdict(list)
            for q in qubits:
                groups[round(scale * (1 - state[q]), 15)].append(q)
                state[q] = 1.0
            for p, qs in sorted(groups.items()):
                if p:
                    self.circuit.append(op, qs, p)  # type: ignore[arg-type]

    def tick(self) -> None:
        self._wait(self.active - self.touched, 10)
        self.touched = set()

    def rotate(self, qubits: Sequence[int]) -> None:
        self._wait(qubits, 1)
        self.touched |= set(qubits)

    def reset(self, groups: Sequence[tuple[Sequence[int], Basis]]) -> None:
        """Reset in one step. X groups get their Hadamards in the next step."""
        every = [q for qs, _ in groups for q in qs]
        if self.touched & set(every):
            self.tick()
        for qs, basis in groups:
            self.circuit.append("R" if basis == "Z" else "RX", qs)
            if self.noise.pauli:
                self.circuit.append("X_ERROR" if basis == "Z" else "Z_ERROR", qs, self.noise.pauli)
            self.alive[qs] *= 1 - self.noise.loss
        self.active |= set(every)
        self.touched |= set(every)
        rotated = [q for qs, basis in groups if basis == "X" for q in qs]
        if rotated:
            self.tick()
            self.rotate(rotated)
        self.tick()

    def gates(self, pairs: Sequence[tuple[int, int]]) -> None:
        targets = [q for pair in pairs for q in pair]
        self._flush(targets)
        self.circuit.append("CX", targets)
        if self.noise.pauli:
            self.circuit.append("DEPOLARIZE2", targets, self.noise.pauli, 1)
        if self.noise.loss:
            self.circuit.append("LOSS2", targets, *self.noise.gate_loss)
        self.touched |= set(targets)
        self.tick()

    def measure(self, groups: Sequence[tuple[Sequence[int], Basis]]) -> list[list[int]]:
        """Measure in one step, which stays open for the next resets."""
        rotated = [q for qs, basis in groups if basis == "X" for q in qs]
        if rotated:
            self.rotate(rotated)
            self.tick()
        self._flush([q for qs, _ in groups for q in qs])
        out = []
        for qs, basis in groups:
            op = "M" if basis == "Z" else "MX"
            out.append(self.circuit.append(op, qs, self.noise.pauli, flag_loss=True))
            self.active -= set(qs)
            self.touched |= set(qs)
        return out


def build_refreshed_memory(
    code: ScheduledCode,
    rounds: int,
    noise: UniformNoise,
    *,
    basis: Basis = "Z",
    period: int | None = 4,
) -> LossCircuit:
    """Memory of `rounds` rounds in the given basis. Every `period`-th round moves the state to new
    atoms. The first sector has the checks of this basis: with basis="Z" the Z checks and the
    logical Z operators.

    A teleportation round measures the X checks of the old block and the Z checks of a new
    block in |+>, applies CX from new to old, and reads the old block in Z. This replaces
    the Z round. period=None keeps the data atoms until the end.
    """
    if rounds < 1 or basis not in ("X", "Z") or (period is not None and period < 1):
        raise ValueError("invalid rounds, basis or period")
    n = code.num_data
    blocks = [list(range(n)), list(range(n, 2 * n))][: 1 if period is None else 2]
    first = n * len(blocks)
    xs = list(range(first, first + code.num_x))
    zs = list(range(first + code.num_x, first + code.num_x + code.num_z))
    t = _Timeline(zs[-1] + 1 if zs else first + code.num_x, noise)
    other: Basis = "X" if basis == "Z" else "Z"
    support = {
        name: [[q for layer in layers for c, q in layer if c == row] for row in range(size)]
        for name, layers, size in (
            ("X", code.x_layers, code.num_x),
            ("Z", code.z_layers, code.num_z),
        )
    }
    # The measurements that a noiseless next outcome of each check must agree with.
    last: dict[str, list[set[int]] | None] = {basis: [set() for _ in support[basis]], other: None}
    frame: list[set[int]] = [set() for _ in code.logical_z]
    detectors: dict[str, list[set[int]]] = {"X": [], "Z": []}

    def compare(name: str, outcome: list[set[int]], following: list[set[int]]) -> None:
        previous = last[name]
        if previous is None:  # the outcomes are random, but the parity of dependent checks is not
            for row in gf2.nullspace((code.hx if name == "X" else code.hz).T):
                detectors[name].append(
                    reduce(set.symmetric_difference, (outcome[c] for c in np.flatnonzero(row)))
                )
        else:
            detectors[name] += [a ^ b for a, b in zip(outcome, previous, strict=True)]
        last[name] = following

    def parity(read: list[int], rows: Iterable[Iterable[int]]) -> list[set[int]]:
        return [{read[q] for q in row} for row in rows]

    def x_pairs(k: int, block: list[int]) -> list[tuple[int, int]]:
        return [(xs[c], block[q]) for c, q in code.x_layers[k]] if k < len(code.x_layers) else []

    def z_pairs(k: int, block: list[int]) -> list[tuple[int, int]]:
        return [(block[q], zs[c]) for c, q in code.z_layers[k]] if k < len(code.z_layers) else []

    live = blocks[0]
    start: list[tuple[Sequence[int], Basis]] = [(live, basis)]
    for r in range(1, rounds + 1):
        if period is None or r % period:
            t.reset([*start, (xs, "X")])
            for k in range(len(code.x_layers)):
                t.gates(x_pairs(k, live))
            (mx,) = t.measure([(xs, "X")])
            t.reset([(zs, "Z")])
            for k in range(len(code.z_layers)):
                t.gates(z_pairs(k, live))
            (mz,) = t.measure([(zs, "Z")])
            compare("X", [{m} for m in mx], [{m} for m in mx])
            compare("Z", [{m} for m in mz], [{m} for m in mz])
        else:
            new = blocks[0] if live is blocks[1] else blocks[1]
            t.reset([*start, (new, "X"), (zs, "Z"), (xs, "X")])
            for k in range(max(len(code.x_layers), len(code.z_layers))):
                t.gates(z_pairs(k, new) + x_pairs(k, live))
            mz, mx = t.measure([(zs, "Z"), (xs, "X")])
            t.tick()
            t.gates(list(zip(new, live, strict=True)))
            (old,) = t.measure([(live, "Z")])
            compare("X", [{m} for m in mx], [{m} for m in mx])
            outcome = [a ^ {m} for a, m in zip(parity(old, support["Z"]), mz, strict=True)]
            compare("Z", outcome, [{m} for m in mz])
            if basis == "Z":
                rows = parity(old, map(np.flatnonzero, code.logical_z))
                frame = [a ^ b for a, b in zip(frame, rows, strict=True)]
            live = new
        start = []
    t.tick()
    (final,) = t.measure([(live, basis)])
    compare(basis, parity(final, support[basis]), [])

    out = t.circuit
    for row in detectors[basis]:
        out.append("DETECTOR", sorted(row))
    for row in detectors[other]:
        out.append_aux_detector(sorted(row))
    logicals = code.logical_z if basis == "Z" else code.logical_x
    for i, row in enumerate(parity(final, map(np.flatnonzero, logicals))):
        out.append("OBSERVABLE_INCLUDE", sorted(row ^ frame[i]), i)
    return out
