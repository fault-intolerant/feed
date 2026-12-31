"""The filter over time against the sum over all loss times."""

import copy
from dataclasses import replace

import numpy as np
import pytest
from loss_exact import ExactCircuit, ExactFilter, refreshed_surface3

from feed.atom_loss import CSSLossSimulator
from feed.atom_loss.codes import hypergraph_product, repetition, rotated_surface
from feed.atom_loss.memory import ScheduledCode, UniformNoise, build_refreshed_memory

ICEBERG = ScheduledCode.from_matrices(
    np.ones((1, 4), np.uint8), np.ones((1, 4), np.uint8)
)  # [[4,2,2]]


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize(
    "code, rounds, period",
    [(rotated_surface(3), 2, None), (rotated_surface(3), 2, 2), (ICEBERG, 6, 3)],
)
@pytest.mark.parametrize("lost", [0, 1, 2, 3])
def test_same_as_sum_over_loss_times(code, rounds, period, basis, lost):
    circuit = build_refreshed_memory(code, rounds, UniformNoise(0.02), basis=basis, period=period)
    long, short = ExactCircuit(circuit), ExactFilter(circuit)
    shots = CSSLossSimulator(circuit).sample(4000, 7)
    chosen = np.flatnonzero(shots.loss_flags.sum(1) == lost)[: 6 if lost < 2 else 2]
    assert len(chosen)
    p = short.probabilities(
        shots.detectors[chosen], shots.aux_detectors[chosen], shots.loss_flags[chosen]
    )
    bits = np.concatenate([shots.detectors, shots.aux_detectors], 1)[chosen].astype(np.int64)
    for row, syndrome, flags in zip(
        p, bits @ (1 << np.arange(bits.shape[1])), shots.loss_flags[chosen], strict=True
    ):
        exact = sum(w * d[:, syndrome] for w, d in long.mixture(np.flatnonzero(flags)))
        np.testing.assert_allclose(row, exact, rtol=1e-8)


def test_dependent_checks():
    """The toric code has checks that follow from others. A syndrome that breaks this has
    probability 0."""
    ring = repetition(2, cyclic=True)
    circuit = build_refreshed_memory(hypergraph_product(ring, ring), 3, UniformNoise(0.01))
    shots = CSSLossSimulator(circuit).sample(20, 9)
    exact = ExactFilter(circuit)
    p = exact.probabilities(shots.detectors, shots.aux_detectors, shots.loss_flags)
    assert p.shape == (20, 4) and (p > 0).all()
    shots.detectors[:, 0] ^= 1
    assert not exact.probabilities(shots.detectors, shots.aux_detectors, shots.loss_flags).any()


def test_unknown_state():
    """The same as the mean over both logical states, where the other one is made by a logical
    operator at the start."""
    circuit = refreshed_surface3(0.01, basis="X", rounds=2, period=2)
    first = next(
        i for i, x in enumerate(circuit.instructions) if x.op == "RX" and len(x.targets) >= 9
    )
    other = copy.copy(circuit)
    exact = ExactFilter(circuit, known_state=False)
    shots = CSSLossSimulator(circuit).sample(400, 10)
    shots = [
        a[shots.loss_flags.sum(1) > 1]
        for a in (shots.detectors, shots.aux_detectors, shots.loss_flags)
    ]
    p = [ExactFilter(circuit).probabilities(*shots)]
    for atoms in (range(3), range(0, 9, 3)):  # one of them is the logical Z, the other one is not
        flip = replace(circuit.instructions[first], op="Z_ERROR", targets=tuple(atoms), arg=1.0)
        other.instructions = [
            *circuit.instructions[: first + 1],
            flip,
            *circuit.instructions[first + 1 :],
        ]
        p.append(ExactFilter(other).probabilities(*shots)[:, ::-1])
    good = [
        np.allclose(exact.probabilities(*shots), (p[0] + q) / 2, rtol=1e-8, atol=0) for q in p[1:]
    ]
    assert sorted(good) == [False, True]
    assert not np.allclose(
        p[0] / p[0].sum(1, keepdims=True), exact.probabilities(*shots) / p[0].sum(1, keepdims=True)
    )
