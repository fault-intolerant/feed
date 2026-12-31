"""Draws shots of a circuit with Pauli errors and lost atoms.

A CSS circuit needs two bits for each atom, what a readout in Z and in X would give, and one bit
that says whether the atom is lost [Gidney and Jones, arXiv:2611.14944; Hou and Ravi,
arXiv:2611.26173]. This is exact. The C++ code does it for 256 shots at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate, chain
from operator import index

import numpy as np

from .. import _core
from .._typing import BitArray, IntArray
from .circuit import LossCircuit

# In the order of SimOp in cpp/atom_loss/simulator.hpp
_OPS = (
    "R", "RX", "CX", "X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "LOSS1", "LOSS2",
    "M", "MX",
)  # fmt: skip


@dataclass(frozen=True)
class SampleBatch:
    """One row for each shot. loss_flags: one for each atom that is read out with a flag, 1 if it is
    reported missing. aux_detectors: the detectors of the second sector, if there are any. lost_at:
    only with record_loss_times, the number of the instruction that lost the atom of each flag, -1
    if it is not lost."""

    detectors: BitArray
    observables: BitArray
    loss_flags: BitArray
    aux_detectors: BitArray | None
    lost_at: IntArray | None


class CSSLossSimulator:
    """Samples the detectors, the observables and the loss flags of a circuit."""

    def __init__(self, circuit: LossCircuit) -> None:
        self.circuit = c = circuit
        used = [(i, x) for i, x in enumerate(c.instructions) if x.op in _OPS]
        detectors = [x.targets for x in c.instructions if x.op == "DETECTOR"]
        observables: list[list[int]] = [[] for _ in range(c.num_observables)]
        for x in c.instructions:
            if x.op == "OBSERVABLE_INCLUDE":
                observables[int(x.arg)] += x.targets
        parities = [*detectors, *c.aux_detectors, *observables]
        self._native = _core.LossSimulator(
            num_qubits=c.num_qubits,
            num_measurements=c.num_measurements,
            num_flags=c.num_loss_flags,
            random_if_lost=c.lost_results == "random",
            instructions=np.array(
                [(_OPS.index(x.op), x.flag_loss, i, len(x.targets)) for i, x in used], np.int32
            ).reshape(-1, 4),
            arguments=np.array([(x.arg, x.arg2) for _, x in used], np.float64).reshape(-1, 2),
            targets=np.fromiter(chain.from_iterable(x.targets for _, x in used), np.int32),
            num_parities=(c.num_detectors, c.num_aux_detectors, c.num_observables),
            parity_offsets=np.fromiter(accumulate(map(len, parities), initial=0), np.int32),
            measurements=np.fromiter(chain.from_iterable(parities), np.int32),
        )

    def sample(
        self, shots: int, seed: int = 0, *, record_loss_times: bool = False, threads: int = 1
    ) -> SampleBatch:
        """Draws shots. They depend on the seed, not on the number of threads. With
        record_loss_times, the result has lost_at."""
        if shots < 0:
            raise ValueError("the number of shots must not be negative")
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        c, seed = self.circuit, index(seed) % 2**64
        detectors, aux, observables, flags, onsets = self._native.sample(
            shots, seed, onsets=record_loss_times, threads=threads
        )
        if c.false_positive or c.false_negative:
            rng = np.random.default_rng(seed)
            for i in range(0, shots, 256):
                part = flags[i : i + 256]
                part ^= rng.random(part.shape) < np.where(part, c.false_negative, c.false_positive)
        return SampleBatch(
            detectors, observables, flags, aux if c.num_aux_detectors else None, onsets
        )
