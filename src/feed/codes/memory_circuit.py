"""Circuit-level noise for bivariate bicycle memories with the depth-7 syndrome cycle.

The syndrome cycle follows Bravyi et al., Nature 627, 778 (2024). The noisy rounds are enclosed
between perfect measurements of all checks and of the logical operators, the latter together
with noiseless reference qubits, so that one circuit tests both the X and the Z observables.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from feed.codes.bivariate_bicycle import BivariateBicycleCode
from feed.problem import DecodingProblem, Mechanism, add_mechanism

if TYPE_CHECKING:
    import stim

Sector = Literal["Z", "X", "XYZ"]
_FlipModel = Literal["flip", "depolarize"]

# Position in the check's support that interacts at each time step (None: idle). See
# BivariateBicycleCode.x_check_support and z_check_support for the order of the support.
_X_CHECK_STEPS = (None, 1, 4, 3, 5, 0, 2)
_Z_CHECK_STEPS = (3, 5, 0, 1, 2, 4, None)


@dataclass(frozen=True)
class MemoryNoise:
    """Circuit noise of strength p: two-qubit depolarizing after CNOTs, one-qubit on idle data.

    Attributes:
        p: noise strength.
        preparation: after preparing an ancilla, the harmful flip or one-qubit depolarizing.
        measurement: the same before measuring an ancilla.
        data_noise: extra noise on all data qubits before the first round, after the last one, or
            none.
    """

    p: float
    preparation: _FlipModel = "flip"
    measurement: _FlipModel = "flip"
    data_noise: Literal["none", "start", "end"] = "none"


def memory_circuit(code: BivariateBicycleCode, rounds: int, noise: MemoryNoise) -> stim.Circuit:
    """Memory experiment whose observables are the Z logicals followed by the X logicals."""
    return _MemoryCircuitBuilder(code, noise).build(rounds)


def memory_problems(
    code: BivariateBicycleCode, rounds: int, noise: MemoryNoise
) -> dict[Sector, DecodingProblem]:
    """Decoding problems of a memory experiment.

    "Z" uses the Z-check detectors and the Z observables only (X errors), "X" the others; both
    ignore the correlations due to Y errors. "XYZ" is the joint problem.
    """
    joint = DecodingProblem.from_dem(
        memory_circuit(code, rounds, noise).detector_error_model(flatten_loops=True)
    )
    half, k = joint.num_checks // 2, code.num_logical
    return {
        "Z": _sector(joint, range(half), range(k)),
        "X": _sector(joint, range(half, 2 * half), range(k, 2 * k)),
        "XYZ": joint,
    }


def _sector(joint: DecodingProblem, checks: range, observables: range) -> DecodingProblem:
    """Restrict a problem to some checks and observables, merging indistinguishable mechanisms."""
    check_columns = joint.checks[checks.start : checks.stop].tocsc()
    observable_columns = joint.observables[observables.start : observables.stop].tocsc()
    mechanisms: dict[Mechanism, float] = {}
    for column, prior in enumerate(joint.priors):
        key = (
            frozenset(_column_support(check_columns, column)),
            frozenset(_column_support(observable_columns, column)),
        )
        if key == (frozenset(), frozenset()):
            continue
        if not key[0]:
            raise ValueError("a single mechanism flips an observable without being detected")
        add_mechanism(mechanisms, key, float(prior))
    return DecodingProblem.from_mechanisms(mechanisms, len(checks), len(observables))


def _column_support(matrix: object, column: int) -> list[int]:
    indptr, indices = matrix.indptr, matrix.indices  # type: ignore[attr-defined]
    return list(map(int, indices[indptr[column] : indptr[column + 1]]))


class _MemoryCircuitBuilder:
    """Emits the circuit and remembers where every measurement record is."""

    def __init__(self, code: BivariateBicycleCode, noise: MemoryNoise) -> None:
        import stim

        self._stim = stim
        self.code = code
        self.noise = noise
        self.circuit = stim.Circuit()
        self.records: dict[tuple[object, ...], int] = {}

        n, cells, k = code.num_qubits, code.num_cells, code.num_logical
        self.data = list(range(n))
        self.x_ancillas = list(range(n, n + cells))
        self.z_ancillas = list(range(n + cells, n + 2 * cells))
        self.references = list(range(n + 2 * cells, n + 2 * cells + k))

    def build(self, rounds: int) -> stim.Circuit:
        circuit = self.circuit
        circuit.append("R", self.data + self.x_ancillas + self.z_ancillas + self.references)
        self._measure_everything_perfectly("first")
        circuit.append("R", self.x_ancillas + self.z_ancillas)
        if self.noise.data_noise == "start":
            self._add_data_noise()
        for round_index in range(rounds):
            self._syndrome_cycle(round_index)
        if self.noise.data_noise == "end":
            self._add_data_noise()
        self._measure_everything_perfectly("last")
        self._add_detectors(rounds)
        self._add_observables()
        return circuit

    # ---- noise -------------------------------------------------------------------------------

    def _flip(self, model: _FlipModel, channel: str, qubits: list[int]) -> None:
        self.circuit.append(
            "DEPOLARIZE1" if model == "depolarize" else channel, qubits, self.noise.p
        )

    def _add_data_noise(self) -> None:
        for channel in ("DEPOLARIZE1", "X_ERROR", "Z_ERROR"):
            self.circuit.append(channel, self.data, self.noise.p)

    # ---- syndrome cycle ----------------------------------------------------------------------

    def _syndrome_cycle(self, round_index: int) -> None:
        circuit, noise = self.circuit, self.noise
        # the Z ancillas of later rounds are prepared at the end of the preceding one
        circuit.append("RX", self.x_ancillas)
        if round_index == 0:
            circuit.append("R", self.z_ancillas)
        self._flip(noise.preparation, "Z_ERROR", self.x_ancillas)
        if round_index == 0:
            self._flip(noise.preparation, "X_ERROR", self.z_ancillas)

        for x_step, z_step in zip(_X_CHECK_STEPS, _Z_CHECK_STEPS, strict=True):
            self._cnot_layer(x_step, z_step)
        self._flip(noise.measurement, "X_ERROR", self.z_ancillas)
        self._record_round("M", self.z_ancillas, "Z", round_index)

        circuit.append("DEPOLARIZE1", self.data, noise.p)
        self._flip(noise.measurement, "Z_ERROR", self.x_ancillas)
        self._record_round("MX", self.x_ancillas, "X", round_index)
        circuit.append("R", self.z_ancillas)
        self._flip(noise.preparation, "X_ERROR", self.z_ancillas)

    def _cnot_layer(self, x_step: int | None, z_step: int | None) -> None:
        targets: list[int] = []
        busy: set[int] = set()
        for cell in range(self.code.num_cells):
            if x_step is not None:
                qubit = self.code.x_check_support(cell)[x_step]
                targets += [self.x_ancillas[cell], qubit]
                busy.add(qubit)
            if z_step is not None:
                qubit = self.code.z_check_support(cell)[z_step]
                targets += [qubit, self.z_ancillas[cell]]
                busy.add(qubit)
        self.circuit.append("CX", targets)
        self.circuit.append("DEPOLARIZE2", targets, self.noise.p)
        idle = [qubit for qubit in self.data if qubit not in busy]
        if idle:
            self.circuit.append("DEPOLARIZE1", idle, self.noise.p)

    def _record_round(
        self, instruction: str, ancillas: list[int], basis: str, round_index: int
    ) -> None:
        start = self.circuit.num_measurements
        self.circuit.append(instruction, ancillas)
        for cell in range(len(ancillas)):
            self.records["round", round_index, basis, cell] = start + cell

    # ---- perfect measurements ----------------------------------------------------------------

    def _measure_everything_perfectly(self, when: str) -> None:
        for basis, checks in (("X", self.code.hx), ("Z", self.code.hz)):
            for cell, row in enumerate(checks):
                self._measure_product(basis, np.flatnonzero(row).tolist(), (when, basis, cell))
        for i, reference in enumerate(self.references):
            for basis, logicals in (("Z", self.code.logical_z), ("X", self.code.logical_x)):
                support = [*np.flatnonzero(logicals[i]).tolist(), reference]
                self._measure_product(basis, support, (when, f"logical {basis}", i))

    def _measure_product(self, basis: str, support: list[int], key: tuple[object, ...]) -> None:
        self.records[key] = self.circuit.num_measurements
        product = "*".join(f"{basis}{qubit}" for qubit in support)
        self.circuit.append_from_stim_program_text(f"MPP {product}")

    # ---- detectors and observables -----------------------------------------------------------

    def _target(self) -> Callable[[tuple[object, ...]], stim.GateTarget]:
        total = self.circuit.num_measurements
        return lambda key: self._stim.target_rec(self.records[key] - total)

    def _add_detectors(self, rounds: int) -> None:
        target = self._target()
        for sector, basis in enumerate("ZX"):
            for t in range(rounds + 1):
                for cell in range(self.code.num_cells):
                    before = ("first", basis, cell) if t == 0 else ("round", t - 1, basis, cell)
                    after = ("last", basis, cell) if t == rounds else ("round", t, basis, cell)
                    self.circuit.append(
                        "DETECTOR", [target(after), target(before)], (sector, t, cell)
                    )

    def _add_observables(self) -> None:
        target = self._target()
        k = self.code.num_logical
        for offset, basis in ((0, "Z"), (k, "X")):
            for i in range(k):
                keys = [(when, f"logical {basis}", i) for when in ("last", "first")]
                self.circuit.append("OBSERVABLE_INCLUDE", [target(key) for key in keys], offset + i)
