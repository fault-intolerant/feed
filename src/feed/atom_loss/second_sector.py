"""Classes of the errors of the second CSS sector, which no measurement tells apart."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from .._typing import BitArray
from ..codes import gf2
from .circuit import LossCircuit, pauli_faults
from .template import TemplateDEM


def _conjugate_logicals(circuit: LossCircuit) -> tuple[int, BitArray]:
    """The last data readout, and for each observable a conjugate operator on its atoms.

    An operator commutes with the checks that the readout completes, and anticommutes with its own
    observable only. It is fixed up to stabilizers.
    """
    last = max(i for i, x in enumerate(circuit.instructions) if x.op in ("M", "MX"))
    size = len(circuit.instructions[last].targets)
    start = circuit.num_measurements - size
    checks, observables = [], np.zeros((circuit.num_observables, size), np.uint8)
    for x in circuit.instructions:
        if x.op not in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            continue
        row = np.zeros(size, np.uint8)
        for m in x.targets:
            if m >= start:
                row[m - start] ^= 1
        if x.op == "OBSERVABLE_INCLUDE":
            observables[int(x.arg)] ^= row
        elif row.any():
            checks.append(row)
    kernel = gf2.nullspace(np.array(checks, np.uint8).reshape(-1, size))
    pairing = gf2.multiply(kernel, observables.T)
    rows: list[int] = []
    for i in range(len(kernel)):
        if gf2.rank(pairing[[*rows, i]]) > len(rows):
            rows.append(i)
    if len(rows) != circuit.num_observables:
        raise ValueError(
            "the observables are not independent logical operators of the last readout"
        )
    return last, gf2.multiply(gf2.inverse(pairing[rows]), kernel[rows])


def _frames(circuit: LossCircuit, side: dict[str, list[int]]) -> dict[int, int]:
    """The readouts whose results are part of the operators in `side`, as bit masks of these
    operators.

    If the state moves to new atoms, an operator on them is one on the old atoms times results of
    readouts. Backwards in time it must act on no new atom before its preparation, up to the first
    readout of the circuit.
    """
    m = circuit.num_measurements
    first = next(i for i, x in enumerate(circuit.instructions) if x.op in ("M", "MX"))
    operators = {k: [v << m for v in values] for k, values in side.items()}
    rows: dict[int, int] = {}
    for i, inst, x, z, _ in circuit.backwards([1 << k for k in range(m)], **operators):
        if i < first or inst.op not in ("R", "RX"):
            continue
        for q in inst.targets:
            row = z[q] if inst.op == "R" else x[q]
            while (results := row & ((1 << m) - 1)) and (pivot := results.bit_length() - 1) in rows:
                row ^= rows[pivot]
            if results:
                rows[pivot] = row
            elif row:
                raise ValueError(
                    "the second sector is not kept from the first readout to the last one"
                )
    out: dict[int, int] = {}
    for pivot in sorted(rows):
        row = rows[pivot]
        value = row >> m
        rest = row & ((1 << pivot) - 1)
        while rest:
            low = rest & -rest
            value ^= out.get(low.bit_length() - 1, 0)
            rest ^= low
        if value:
            out[pivot] = value
    return out


def second_sector_labels(circuit: LossCircuit, template: TemplateDEM) -> NDArray[np.int64]:
    """For every column of the second sector, a bit mask of the conjugate logicals that it flips.

    If faults with the same syndrome have different labels, the column gets the label of most of its
    faults.
    """
    if len(template.problems) < 2:
        raise ValueError("the circuit has no detectors of the second sector")
    last, logicals = _conjugate_logicals(circuit)
    n = circuit.num_aux_detectors
    flips = [0] * circuit.num_measurements
    for k, targets in enumerate(circuit.aux_detectors):
        for m in targets:
            flips[m] ^= 1 << k
    # The logicals come after the detectors. They act on what the last readout does not measure.
    readout, hidden = circuit.instructions[last], [0] * circuit.num_qubits
    for k, q in enumerate(readout.targets):
        hidden[q] = sum(1 << (n + int(r)) for r in np.flatnonzero(logicals[:, k]))
    side = {"z" if readout.op == "M" else "x": hidden}
    for k, operators in _frames(circuit, side).items():
        flips[k] ^= operators
    votes: defaultdict[int, Counter[int]] = defaultdict(Counter)
    for _, inst, x, z, own in circuit.backwards(flips, **side):
        if inst.op in ("LOSS1", "LOSS2"):
            inst = replace(inst, op="DEPOLARIZE1")
        for mask in pauli_faults(inst, x, z, own):
            votes[mask & ((1 << n) - 1)][mask >> n] += 1
    checks = template.problems[1].checks
    labels = np.zeros(checks.shape[1], np.int64)
    for j, (a, b) in enumerate(zip(checks.indptr, checks.indptr[1:], strict=False)):
        if count := votes.get(sum(1 << int(r) for r in checks.indices[a:b])):
            labels[j] = count.most_common(1)[0][0]
    return labels
