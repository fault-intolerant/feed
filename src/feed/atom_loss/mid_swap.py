"""Memory of the rotated surface code with the circuit and the noise of arXiv:2612.40386
("Mid-SWAP").

After the first of the four layers of gates in a round, the two atoms of every gate change places.
They are in a state that is symmetric under this, so the round goes on as before, but the old data
atom is now read out at its end. A check at the boundary without a gate in this layer keeps its
atom.

The total rate p has the loss share eta. Pauli errors: p (1 - eta) for a gate or an idle data atom
(depolarizing), a reset and a readout (flip). Loss: eta p / 2 for every atom after a gate, a reset
or an idle step. A loss flag is wrong with the same probability eta p / 2, in both directions. The
survivor of a gate with a missing atom keeps its noise. The result of a lost atom is a random bit.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .circuit import LossCircuit
from .codes import rotated_surface

_LEAST_PAULI = 1e-8  # share of the Pauli errors in p, as in the paper


def build_mid_swap_memory(distance: int, rounds: int, p: float, loss_share: float) -> LossCircuit:
    """Z memory of the rotated surface code. The X checks are measured once before the `rounds`
    rounds. The distance must be odd. Losses have the share `loss_share` of the total rate p, Pauli
    errors the rest, see the module feed.atom_loss.mid_swap."""
    if (
        distance < 3
        or distance % 2 == 0
        or rounds < 1
        or not 0 <= p <= 0.5
        or not 0 <= loss_share <= 1
    ):
        raise ValueError("invalid distance, rounds, p or loss share")
    d, data = distance, range(distance**2)
    pauli, loss = p * max(1 - loss_share, _LEAST_PAULI), p * loss_share / 2
    code = rotated_surface(distance)
    layers = {"Z": code.z_layers, "X": code.x_layers}
    places = {"Z": range(d * d, d * d + code.num_z), "X": range(d * d + code.num_z, 2 * d * d - 1)}
    atom = list(
        range(2 * d * d - 1)
    )  # at every place: the data, then the Z checks, then the X checks
    out = LossCircuit(false_positive=loss, false_negative=loss, lost_results="random")

    def reset(kind: str, where: Iterable[int]) -> None:
        atoms = [atom[q] for q in where]
        out.append("R" if kind == "Z" else "RX", atoms)
        out.append("X_ERROR" if kind == "Z" else "Z_ERROR", atoms, pauli)
        out.append("LOSS1", atoms, loss)

    def measure(kind: str, where: Iterable[int]) -> list[int]:
        return out.append(
            "M" if kind == "Z" else "MX", [atom[q] for q in where], pauli, flag_loss=True
        )

    def layer(kinds: str, k: int) -> list[tuple[int, int]]:
        """One gate of every check, controlled by the X checks and by the data. Returns the places
        of the pairs."""
        pairs = [
            (places[kind][i], q) if kind == "X" else (q, places[kind][i])
            for kind in kinds
            for i, q in layers[kind][k]
        ]
        busy = {q for pair in pairs for q in pair}
        atoms, idle = (
            [atom[q] for pair in pairs for q in pair],
            [atom[q] for q in data if q not in busy],
        )
        out.append("CX", atoms)
        out.append("DEPOLARIZE2", atoms, pauli, 1)
        out.append("DEPOLARIZE1", idle, pauli)
        out.append("LOSS1", atoms + idle, loss)
        return pairs

    reset("Z", data)
    reset("X", places["X"])
    for k in range(4):
        layer("X", k)
    last = {"Z": [set[int]() for _ in places["Z"]], "X": [{m} for m in measure("X", places["X"])]}
    for r in range(rounds):
        for kind in "ZX":
            reset(kind, places[kind])
        for k in (3, 2, 1, 0) if r % 2 else range(4):
            pairs = layer("ZX", k)
            if k == (3 if r % 2 else 0):
                for a, b in pairs:
                    atom[a], atom[b] = atom[b], atom[a]
        now = {kind: [{m} for m in measure(kind, places[kind])] for kind in "ZX"}
        for a, b in zip(now["Z"], last["Z"], strict=True):
            out.append("DETECTOR", sorted(a | b))
        for a, b in zip(now["X"], last["X"], strict=True):
            out.append_aux_detector(sorted(a | b))
        last = now
    final = measure("Z", data)
    for row, before in zip(code.hz, last["Z"], strict=True):
        out.append("DETECTOR", sorted({final[q] for q in np.flatnonzero(row)} | before))
    out.append("OBSERVABLE_INCLUDE", [final[r * d] for r in range(d)], 0)
    return out
