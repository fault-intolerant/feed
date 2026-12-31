"""Circuits that the simulator and the decoder would understand in different ways are refused."""

import numpy as np
import pytest

from feed.atom_loss import AtomLossFEED, CSSLossSimulator, LossCircuit, TemplateDEM


def circuit(*instructions):
    out = LossCircuit()
    for op, targets, *arguments in instructions:
        flag = arguments and arguments[-1] == "flag"
        out.append(op, targets, *(arguments[:-1] if flag else arguments), flag_loss=bool(flag))
    return out


def test_every_lost_atom_needs_a_flag():
    lost = ("R", [0, 1]), ("LOSS1", [0], 0.1), ("CX", [0, 1])
    for rest in ([("M", [0, 1])], [("R", [0]), ("M", [0, 1])]):
        with pytest.raises(ValueError, match="atom 0 can be lost"):
            TemplateDEM.from_circuit(circuit(*lost, *rest))
    TemplateDEM.from_circuit(circuit(*lost, ("M", [0], 0, 0, "flag"), ("M", [1])))
    # A loss that nothing sees is no problem
    TemplateDEM.from_circuit(circuit(("R", [0]), ("M", [0]), ("LOSS1", [0], 0.1)))


def test_a_flagged_readout_needs_a_reset():
    first = ("R", [0, 1]), ("LOSS1", [0], 0.1), ("M", [0], 0, 0, "flag")
    for use in ("M", [0]), ("CX", [0, 1]):
        with pytest.raises(ValueError, match="atom 0 needs a reset"):
            TemplateDEM.from_circuit(circuit(*first, use))
        TemplateDEM.from_circuit(circuit(*first, ("LOSS1", [0], 0.1), ("R", [0]), use))


@pytest.mark.parametrize(
    "instruction",
    [
        ("X_ERROR", [0, -1], 0.1),
        ("X_ERROR", [0], -0.1),
        ("X_ERROR", [0], 0.6),
        ("Z_ERROR", [0], float("nan")),
        ("LOSS1", [0], 1.5),
        ("LOSS1", [0], 0.1, 0.1),
        ("LOSS2", [0, 1], 0.1, 2),
        ("LOSS2", [0, 0], 0.1),
        ("DEPOLARIZE1", [0], 0.8),
        ("DEPOLARIZE2", [0, 1], 0.99),
        ("DEPOLARIZE2", [0, 1], 0.1, 0.5),
        ("CX", [0, 0]),
        ("CX", [0]),
        ("CX", [0, 1], 0.1),
        ("R", [0], 0.1),
        ("M", [0], 0.7),
        ("R", [0], 0, 0, "flag"),
        ("OBSERVABLE_INCLUDE", [], -1),
        ("OBSERVABLE_INCLUDE", [], 0.7),
        ("H", [0]),
    ],
)
def test_instructions_out_of_range(instruction):
    with pytest.raises(ValueError):
        circuit(instruction)


def test_largest_probabilities_are_allowed():
    noise = circuit(
        ("R", [0, 1]),
        ("DEPOLARIZE1", [0], 0.75),
        ("DEPOLARIZE2", [0, 1], 15 / 16),
        ("LOSS2", [0, 1], 1, 1),
        ("M", [0, 1], 0.5, 0, "flag"),
    )
    noise.append("DETECTOR", [0])
    noise.append("OBSERVABLE_INCLUDE", [1], 0)
    shots = CSSLossSimulator(noise).sample(10, np.int64(3))
    assert shots.loss_flags.all()
    AtomLossFEED.from_circuit(noise).decode_batch(shots.detectors, shots.loss_flags)
