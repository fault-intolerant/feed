"""Error mechanisms of a flat stim circuit without stim, by tracking Pauli frames backwards.

Supports resets, measurements (optionally noisy, with reset), H, S, S_DAG, CX, CZ and the Pauli,
DEPOLARIZE1 and DEPOLARIZE2 channels; no REPEAT blocks, MPP or other instructions. Depolarizing
channels are split into independent Pauli channels as stim does, but the probabilities are merged
in a different order, so they can differ from stim's in the last digits.

The mechanisms and the order in which their probabilities are merged are fixed, so that a circuit
always gives the same problem, bit for bit.
"""

from __future__ import annotations

import numpy as np

from feed.problem import Mechanism, add_mechanism

_QUBIT_INSTRUCTIONS = frozenset(
    {
        "R",
        "RX",
        "H",
        "S",
        "S_DAG",
        "CX",
        "CNOT",
        "CZ",
        "X_ERROR",
        "Y_ERROR",
        "Z_ERROR",
        "DEPOLARIZE1",
        "DEPOLARIZE2",
    }
)

# (instruction, its first argument, targets)
_Instruction = tuple[str, float | None, list[str]]
# (detectors and observables flipped as a bit string, probability)
_Event = tuple[bytes, float]


def mechanisms_of_stim_text(text: str) -> tuple[dict[Mechanism, float], int, int]:
    """Mechanisms with their probabilities, the number of detectors and that of observables."""
    instructions = _parse(text)

    num_qubits, num_measurements, num_detectors, num_observables = 0, 0, 0, 0
    measurement_offsets: list[int] = []
    for name, argument, targets in instructions:
        measurement_offsets.append(num_measurements)
        if name in ("M", "MX", "MR", "MRX"):
            num_measurements += len(targets)
            num_qubits = max([num_qubits, *(int(t) + 1 for t in targets)])
        elif name in _QUBIT_INSTRUCTIONS:
            num_qubits = max([num_qubits, *(int(t) + 1 for t in targets)])
        elif name == "DETECTOR":
            num_detectors += 1
        elif name == "OBSERVABLE_INCLUDE":
            assert argument is not None
            num_observables = max(num_observables, int(argument) + 1)
    num_bits = num_detectors + num_observables
    num_words = max(1, (num_bits + 63) // 64)

    # the detectors and observables that each measurement enters
    flipped_by_measurement = np.zeros((num_measurements, num_words), dtype=np.uint64)
    detector = 0
    for index, (name, argument, targets) in enumerate(instructions):
        if name == "DETECTOR":
            bit = detector
            detector += 1
        elif name == "OBSERVABLE_INCLUDE":
            assert argument is not None
            bit = num_detectors + int(argument)
        else:
            continue
        for target in targets:
            if target.startswith("rec["):
                measurement = measurement_offsets[index] + int(target[4:-1])
                flipped_by_measurement[measurement, bit >> 6] ^= np.uint64(1) << np.uint64(bit & 63)

    events = _backward_pass(instructions, measurement_offsets, flipped_by_measurement, num_qubits)

    mechanisms: dict[Mechanism, float] = {}
    for instruction_events in events:
        for key, probability in instruction_events:
            words = np.frombuffer(key, dtype=np.uint64).astype("<u8")
            unpacked = np.unpackbits(words.view(np.uint8), bitorder="little")[:num_bits]
            bits = np.flatnonzero(unpacked).tolist()
            detectors = frozenset(b for b in bits if b < num_detectors)
            observables = frozenset(b - num_detectors for b in bits if b >= num_detectors)
            if detectors or observables:
                add_mechanism(mechanisms, (detectors, observables), probability)
    return mechanisms, num_detectors, num_observables


def _parse(text: str) -> list[_Instruction]:
    instructions: list[_Instruction] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        head, *targets = line.split()
        argument: float | None = None
        if "(" in head:
            head, arguments = head.split("(", 1)
            first = arguments.rstrip(")").split(",")[0].strip()
            argument = float(first) if first else None
        instructions.append((head, argument, targets))
    return instructions


def _backward_pass(
    instructions: list[_Instruction],
    measurement_offsets: list[int],
    flipped_by_measurement: np.ndarray,
    num_qubits: int,
) -> list[list[_Event]]:
    """Events of every noisy instruction, in circuit order.

    `x_frame[q]` holds the detectors and observables that an X error on qubit q flips at the
    current point of the circuit, `z_frame[q]` the same for a Z error.
    """
    num_words = flipped_by_measurement.shape[1]
    x_frame = np.zeros((num_qubits, num_words), dtype=np.uint64)
    z_frame = np.zeros((num_qubits, num_words), dtype=np.uint64)
    events: list[list[_Event]] = []

    for index in range(len(instructions) - 1, -1, -1):
        name, argument, targets = instructions[index]
        found: list[_Event] = []

        def record(flipped: np.ndarray, probability: float, found: list[_Event] = found) -> None:
            if probability > 0.0 and np.any(flipped):
                found.append((flipped.tobytes(), probability))

        if name in ("TICK", "DETECTOR", "OBSERVABLE_INCLUDE"):
            pass
        elif name in ("R", "RX"):
            qubits = [int(t) for t in targets]
            x_frame[qubits] = 0
            z_frame[qubits] = 0
        elif name in ("M", "MR", "MX", "MRX"):
            probability = argument or 0.0
            # a Z measurement is flipped by X errors before it, an X measurement by Z errors
            frame = x_frame if name in ("M", "MR") else z_frame
            for offset, target in enumerate(targets):
                qubit = int(target)
                if name in ("MR", "MRX"):
                    x_frame[qubit] = 0
                    z_frame[qubit] = 0
                flipped = flipped_by_measurement[measurement_offsets[index] + offset]
                if probability > 0.0:
                    record(flipped, probability)
                frame[qubit] ^= flipped
        elif name == "H":
            for target in targets:
                qubit = int(target)
                swapped = x_frame[qubit].copy()
                x_frame[qubit] = z_frame[qubit]
                z_frame[qubit] = swapped
        elif name in ("S", "S_DAG"):
            for target in targets:
                x_frame[int(target)] ^= z_frame[int(target)]
        elif name in ("CX", "CNOT"):
            qubits = [int(t) for t in targets]
            for i in range(len(qubits) - 2, -1, -2):
                control, target_qubit = qubits[i], qubits[i + 1]
                x_frame[control] ^= x_frame[target_qubit]
                z_frame[target_qubit] ^= z_frame[control]
        elif name == "CZ":
            qubits = [int(t) for t in targets]
            for i in range(len(qubits) - 2, -1, -2):
                a, b = qubits[i], qubits[i + 1]
                x_frame[a] ^= z_frame[b]
                x_frame[b] ^= z_frame[a]
        elif name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
            assert argument is not None
            for target in targets:
                qubit = int(target)
                frames = {
                    "X_ERROR": x_frame[qubit],
                    "Y_ERROR": x_frame[qubit] ^ z_frame[qubit],
                    "Z_ERROR": z_frame[qubit],
                }
                record(frames[name], float(argument))
        elif name == "DEPOLARIZE1":
            assert argument is not None
            # each of X, Y and Z independently, with the probability that reproduces the channel
            probability = 0.5 * (1.0 - float(np.sqrt(1.0 - (4.0 / 3.0) * float(argument))))
            for target in targets:
                qubit = int(target)
                record(x_frame[qubit], probability)
                record(x_frame[qubit] ^ z_frame[qubit], probability)
                record(z_frame[qubit], probability)
        elif name == "DEPOLARIZE2":
            assert argument is not None
            probability = 0.5 * (1.0 - float((1.0 - (16.0 / 15.0) * float(argument)) ** 0.125))
            qubits = [int(t) for t in targets]
            zero = np.zeros(num_words, dtype=np.uint64)
            for i in range(0, len(qubits), 2):
                a, b = qubits[i], qubits[i + 1]
                paulis_a = (zero, x_frame[a], x_frame[a] ^ z_frame[a], z_frame[a])
                paulis_b = (zero, x_frame[b], x_frame[b] ^ z_frame[b], z_frame[b])
                for i_a in range(4):
                    for i_b in range(4):
                        if i_a or i_b:
                            record(paulis_a[i_a] ^ paulis_b[i_b], probability)
        else:
            raise ValueError(f"instruction {name!r} needs stim")

        if found:
            events.append(found)

    events.reverse()
    return events
