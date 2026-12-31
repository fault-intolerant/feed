"""Loss flags that can be wrong, and the Mid-SWAP memory of the surface code, which has them."""

from dataclasses import replace

import numpy as np
import pytest
import stim
from loss_exact import ExactCircuit
from test_uniform_noise import goodness, pack

from feed.atom_loss import AtomLossFEED, CSSLossSimulator
from feed.atom_loss.mid_swap import build_mid_swap_memory


def small_circuit():
    """One round, and flags that are wrong more often than in the noise model."""
    circuit = build_mid_swap_memory(3, 1, 0.03, 0.5)
    return replace(circuit, false_positive=0.03, false_negative=0.1)


@pytest.mark.parametrize("distance, rounds", [(3, 1), (3, 4), (5, 7)])
def test_the_circuit(distance, rounds):
    quiet = CSSLossSimulator(build_mid_swap_memory(distance, rounds, 0, 1)).sample(64, 1)
    assert not any(
        x.any() for x in (quiet.detectors, quiet.aux_detectors, quiet.observables, quiet.loss_flags)
    )
    p = 0.01
    circuit = build_mid_swap_memory(distance, rounds, p, 0.4)
    checks = distance**2 // 2
    assert circuit.num_detectors == checks * (rounds + 1)
    assert circuit.num_aux_detectors == checks * rounds
    assert circuit.num_loss_flags == distance**2 + checks * (2 * rounds + 1)
    assert circuit.false_positive == circuit.false_negative == pytest.approx(0.002)
    # An atom lives for at most three rounds: the reset, and four gates or idle steps in each.
    assert max(map(len, ExactCircuit(circuit).sites)) <= 13
    lines, compared, n = [], [], circuit.num_measurements
    for x in circuit.instructions:
        if x.op in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            name = "DETECTOR" if x.op == "DETECTOR" else "OBSERVABLE_INCLUDE(0)"
            compared.append(" ".join([name, *(f"rec[{t - n}]" for t in x.targets)]))
        elif not x.op.startswith("LOSS"):
            lines.append(" ".join([f"{x.op}({x.arg})" if x.arg else x.op, *map(str, x.targets)]))
    lines += compared
    dem = stim.Circuit("\n".join(lines)).detector_error_model(
        decompose_errors=True
    )  # checks the detectors too
    assert len(dem.shortest_graphlike_error()) == distance


def test_simulator_and_reference():
    circuit = small_circuit()
    model = ExactCircuit(circuit)
    shots = 4000000
    s = CSSLossSimulator(circuit).sample(shots, 21)
    bits = np.hstack((s.detectors, s.aux_detectors, s.observables))
    for flags, missed in (
        ((), 2),
        ((13,), 1),
    ):  # more lost atoms without a flag are rarer than the statistical error
        keep = (s.loss_flags == np.isin(np.arange(circuit.num_loss_flags), flags)).all(axis=1)
        assert keep.sum() > 2000
        joint = sum(w * d for w, d in model.mixture(flags, missed)).reshape(-1)
        assert keep.mean() == pytest.approx(joint.sum(), abs=5 * (joint.sum() / shots) ** 0.5)
        assert goodness(joint / joint.sum(), pack(bits[keep]), floor=5) < 1.3


@pytest.mark.parametrize("loss_share", [0.5, 0.95])
@pytest.mark.parametrize("flags", [(), (13,), (4,)])
def test_decisions_are_nearly_optimal(flags, loss_share):
    circuit = build_mid_swap_memory(3, 1, 0.03, loss_share)
    model = ExactCircuit(circuit)
    joint = sum(w * d for w, d in model.mixture(flags, 1))
    s = np.argsort(-joint.sum(axis=0))[
        :400
    ]  # the likeliest syndromes. The others take most of the time
    bits = ((s[:, None] >> np.arange(model.ns)) & 1).astype(np.uint8)
    x, z = (np.ascontiguousarray(b) for b in np.split(bits, [model.primary], axis=1))
    raised = np.tile(
        np.isin(np.arange(circuit.num_loss_flags), flags).astype(np.uint8), (len(s), 1)
    )
    found = (
        AtomLossFEED.from_circuit(circuit, threads=2).decode_batch(x, raised, z).observables[:, 0]
    )
    assert joint[1 - found.astype(int), s].sum() < 1.01 * joint[:, s].min(axis=0).sum()


def test_rates_are_checked():
    circuit = small_circuit()
    for bad in {"false_positive": -0.1}, {"false_negative": 1.5}:
        with pytest.raises(ValueError):
            AtomLossFEED.from_circuit(replace(circuit, **bad))
