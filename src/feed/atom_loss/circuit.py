"""CSS circuits with Pauli errors and atoms that can be lost."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

Op = Literal[
    "R", "RX", "CX", "M", "MX", "X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2",
    "LOSS1", "LOSS2", "DETECTOR", "OBSERVABLE_INCLUDE",
]  # fmt: skip
_PAIRS = "CX", "DEPOLARIZE2", "LOSS2"
# The largest probabilities. More noise than that is not possible for a depolarizing channel, and an
# error that is more likely than not would be a wrong circuit.
_LARGEST = {
    "R": 0, "RX": 0, "CX": 0, "X_ERROR": 1 / 2, "Z_ERROR": 1 / 2, "M": 1 / 2, "MX": 1 / 2,
    "DEPOLARIZE1": 3 / 4, "DEPOLARIZE2": 15 / 16, "LOSS1": 1, "LOSS2": 1, "DETECTOR": 0,
}  # fmt: skip


@dataclass(frozen=True)
class Instruction:
    """The names are those of Stim, except LOSS1 and LOSS2. The targets of a gate are c0, t0, c1, t1
    and so on.

    R, RX: a reset also puts a new atom in the place of a lost one.
    CX: nothing happens if one of its atoms is missing. There are no other gates.
    X_ERROR, Z_ERROR, DEPOLARIZE1: `arg` is the probability of an error, as in Stim.
    LOSS1, LOSS2: every atom is lost with probability `arg`. With LOSS2, `arg2` is the correlation
      alpha of a pair: both are lost with probability alpha p + (1 - alpha) p^2.
    DEPOLARIZE2: if one atom is missing, the other one has no error, or with arg2=1 its share of the
      channel.
    M, MX: `arg` is the probability of a wrong result. For a missing atom see
      LossCircuit.lost_results. With `flag_loss`, the readout also gives a loss flag for every atom,
      which says whether it is missing.
    DETECTOR, OBSERVABLE_INCLUDE: the targets are the numbers of the measurements, counted from the
      start of the circuit as LossCircuit.append returns them. `arg` is the observable.
    """

    op: Op
    targets: tuple[int, ...]
    arg: float = 0.0
    arg2: float = 0.0
    flag_loss: bool = False


@dataclass
class LossCircuit:
    """A CSS circuit as a list of instructions, see `append`.

    The X and the Z checks of a CSS code have separate detectors, two sectors. The detectors and the
    observables are of the first sector, `aux_detectors` are the detectors of the second one. With
    detectors of both, the decoder needs a memory: the last M or MX reads all data atoms together,
    and the observables are independent logical operators of this readout.

    num_loss_flags: one for each atom that is read out with flag_loss=True, in their order.

    false_positive, false_negative: the probabilities that a loss flag is raised for an atom that is
    there, and that it is not raised for a lost one. Nothing else is wrong then: the first atom
    gives its result, the other one that of a lost atom.

    lost_results: the result of a missing atom is 0, or a random bit. Its flag says that there is no
    result, so 0 can be filled in, and random bits only hide what the other results tell. They are
    for comparisons with work that uses them.

    An atom that can be lost needs a readout with flag_loss=True before its next reset and before
    the end, or the decoder refuses the circuit. After this readout it needs a reset before it is
    used again, which puts a new atom in its place.
    """

    num_qubits: int = 0
    instructions: list[Instruction] = field(default_factory=list)
    num_measurements: int = 0
    num_loss_flags: int = 0
    num_detectors: int = 0
    num_observables: int = 0
    aux_detectors: list[tuple[int, ...]] = field(default_factory=list)
    false_positive: float = 0.0
    false_negative: float = 0.0
    lost_results: Literal["zero", "random"] = "zero"

    @property
    def num_aux_detectors(self) -> int:
        return len(self.aux_detectors)

    def _measurements(self, targets: Sequence[int]) -> tuple[int, ...]:
        targets = tuple(map(int, targets))
        if any(not 0 <= m < self.num_measurements for m in targets):
            raise ValueError("there is no such measurement")
        return targets

    def append_aux_detector(self, targets: Sequence[int]) -> None:
        """Appends a detector of the second sector, given by the numbers of its measurements."""
        self.aux_detectors.append(self._measurements(targets))

    def append(
        self,
        op: Op,
        targets: Sequence[int],
        arg: float = 0.0,
        arg2: float = 0.0,
        *,
        flag_loss: bool = False,
    ) -> list[int]:
        """Appends an instruction, see Instruction. Returns the numbers of the measurements of M and
        MX, for detectors and observables."""
        targets, measured = tuple(map(int, targets)), []
        if op not in Op.__args__:
            raise ValueError(f"unknown instruction {op!r}")
        if op == "OBSERVABLE_INCLUDE":
            if arg < 0 or arg != int(arg):
                raise ValueError("the observable must be a number from 0 on")
        elif not 0 <= arg <= _LARGEST[op]:
            raise ValueError(f"the argument of {op} must be between 0 and {_LARGEST[op]}")
        if not 0 <= arg2 <= (op in ("LOSS2", "DEPOLARIZE2")):
            raise ValueError("arg2 must be between 0 and 1, and only LOSS2 and DEPOLARIZE2 have it")
        if flag_loss and op not in ("M", "MX"):
            raise ValueError("only a readout can flag the loss")
        if op == "DETECTOR":
            targets = self._measurements(targets)
            self.num_detectors += 1
        elif op == "OBSERVABLE_INCLUDE":
            targets = self._measurements(targets)
            self.num_observables = max(self.num_observables, int(arg) + 1)
        else:
            if min(targets, default=0) < 0:
                raise ValueError("the numbers of the atoms start at 0")
            if op in _PAIRS and (
                len(targets) % 2
                or any(a == b for a, b in zip(targets[::2], targets[1::2], strict=True))
            ):
                raise ValueError(f"{op} needs pairs of two different atoms")
            if op == "DEPOLARIZE2" and arg2 not in (0, 1):
                raise ValueError("arg2 of DEPOLARIZE2 must be 0 or 1")
            self.num_qubits = max(self.num_qubits, *(q + 1 for q in targets), 0)
            if op in ("M", "MX"):
                start = self.num_measurements
                self.num_measurements += len(targets)
                self.num_loss_flags += len(targets) * flag_loss
                measured = list(range(start, self.num_measurements))
        self.instructions.append(Instruction(op, targets, float(arg), float(arg2), flag_loss))
        return measured

    def backwards(
        self, flips: Sequence[int], x: Sequence[int] | None = None, z: Sequence[int] | None = None
    ) -> Iterator[tuple[int, Instruction, list[int], list[int], list[int]]]:
        """Every instruction from the last to the first with its number, and what faults right after
        it flip.

        A set of detectors and observables is the bits of an integer. flips: for every measurement
        what a wrong result flips. x[q], z[q]: what an X and a Z on atom q flip, at the end those
        that are given. The last list is the flips of the targets of M and MX. The lists change with
        the next step.
        """
        x, z = list(x or [0] * self.num_qubits), list(z or [0] * self.num_qubits)
        m = self.num_measurements
        for i in range(len(self.instructions) - 1, -1, -1):
            inst = self.instructions[i]
            t, own = inst.targets, []
            if inst.op in ("M", "MX"):
                m -= len(t)
                own = [flips[k] for k in range(m, m + len(t))]
            yield i, inst, x, z, own
            if inst.op in ("R", "RX"):
                for q in t:
                    x[q] = z[q] = 0
            elif inst.op in ("M", "MX"):
                seen = x if inst.op == "M" else z
                for q, flip in zip(t, own, strict=True):
                    seen[q] ^= flip
            elif inst.op == "CX":
                for a, b in zip(t[-2::-2], t[::-2], strict=True):
                    x[a] ^= x[b]
                    z[b] ^= z[a]


def pauli_faults(inst: Instruction, x: list[int], z: list[int], own: list[int]) -> list[int]:
    """What each of the possible faults of an instruction flips. The lists are those of
    `backwards`."""
    t = inst.targets
    match inst.op:
        case "M" | "MX":
            return own
        case "X_ERROR":
            return [x[q] for q in t]
        case "Z_ERROR":
            return [z[q] for q in t]
        case "DEPOLARIZE1":
            return [f for q in t for f in (x[q], z[q], x[q] ^ z[q])]
        case "DEPOLARIZE2":
            paulis = [(0, x[q], z[q], x[q] ^ z[q]) for q in t]
            pairs = zip(paulis[::2], paulis[1::2], strict=True)
            return [f for a, b in pairs for f in [u ^ v for u in a for v in b][1:]]
    return []
