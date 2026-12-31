"""Schedules for any CSS code, and the code families."""

import numpy as np
import pytest
import stim
from loss_exact import ExactCircuit, distribution, refreshed_surface3

from feed.atom_loss import CSSLossSimulator
from feed.atom_loss.codes import (
    color_code,
    hypergraph_product,
    lifted_product,
    punctured,
    repetition,
    rotated_surface,
)
from feed.atom_loss.memory import ScheduledCode, UniformNoise, build_refreshed_memory, gate_layers
from feed.codes import BIVARIATE_BICYCLE_CODES, gf2

RING = repetition(4, cyclic=True)
SIMPLEX = np.array(
    [np.roll([1, 1, 0, 1, 0, 0, 0], i) for i in range(7)], np.uint8
)  # the [7, 3, 4] code
BASE = [[0, 0, 0, 0], [0, 1, 2, 5], [0, 6, 3, 1]]  # of LP04 with L = 7, arXiv:2111.07029, Eq. (18)

# n and k from the literature
FAMILIES = {
    "rotated surface d=4": (lambda: rotated_surface(4), 16, 1),
    "rotated surface d=5": (lambda: rotated_surface(5), 25, 1),
    "Steane": (lambda: color_code(3), 7, 1),
    "color d=7": (lambda: color_code(7), 37, 1),
    "unrotated surface d=3": (lambda: hypergraph_product(repetition(3), repetition(3)), 13, 1),
    "toric d=4": (lambda: hypergraph_product(RING, RING), 32, 2),
    "simplex x repetition": (lambda: hypergraph_product(SIMPLEX, repetition(4)), 49, 3),
    "generalized bicycle": (lambda: lifted_product([[(0, 2, 8)]], [[(0, 1, 4)]], 15), 30, 8),
    "lifted product": (
        lambda: lifted_product(
            [[(e,) for e in r] for r in BASE],
            [[(-e,) for e in r] for r in zip(*BASE, strict=True)],
            7,
        ),
        175,
        19,
    ),
    "BB": (lambda: ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[72,12,6]]"]), 72, 12),
    "punctured BB": (
        lambda: punctured(ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[72,12,6]]"]), 4, 1),
        68,
        12,
    ),
    "punctured surface d=7": (lambda: punctured(rotated_surface(7), 5, 1), 44, 1),
}


def busy_twice(layer):
    return any(len(set(atoms)) < len(layer) for atoms in zip(*layer, strict=True))


@pytest.mark.parametrize("seed", [None, 3])
def test_layers_are_as_few_as_possible(seed):
    rng = np.random.default_rng(1)
    for shape in ((1, 5), (6, 6), (12, 30), (40, 25)):
        for density in (0.1, 0.4, 1.0):
            h = (rng.random(shape) < density).astype(np.uint8)
            layers = gate_layers(h, seed)
            assert len(layers) == max(h.sum(axis=0).max(), h.sum(axis=1).max())
            assert sorted(g for layer in layers for g in layer) == list(
                map(tuple, np.argwhere(h).tolist())
            )
            assert not any(map(busy_twice, layers))
            assert layers == gate_layers(h, seed)
    assert gate_layers(np.zeros((0, 4), np.uint8), seed) == ()


@pytest.mark.parametrize("name", FAMILIES)
def test_families(name):
    build, n, k = FAMILIES[name]
    code = build()
    assert (code.num_data, len(code.logical_x), len(code.logical_z)) == (n, k, k)
    assert not gf2.multiply(code.hx, code.hz.T).any()
    assert (
        not gf2.multiply(code.hx, code.logical_z.T).any()
        and not gf2.multiply(code.hz, code.logical_x.T).any()
    )
    assert np.array_equal(gf2.multiply(code.logical_x, code.logical_z.T), np.eye(k))
    for basis in "ZX":
        circuit = build_refreshed_memory(code, 5, UniformNoise(0), basis=basis, period=2)
        s = CSSLossSimulator(circuit).sample(64, 5)
        assert s.detectors.shape[1] and s.aux_detectors.shape[1]
        assert not any(x.any() for x in (s.detectors, s.aux_detectors, s.loss_flags, s.observables))


def test_matrices_are_checked():
    hx, hz = rotated_surface(3).hx, rotated_surface(3).hz
    layers = rotated_surface(3).x_layers, rotated_surface(3).z_layers
    for bad in (
        dict(hx=np.roll(hx, 1, axis=1), hz=hz),  # they do not commute
        dict(hx=hx, hz=np.vstack([hz, rotated_surface(3).logical_z])),  # no logical qubit is left
        dict(hx=hx, hz=hz, layers=layers[::-1]),
        dict(hx=hx, hz=hz, layers=((sum(layers[0], ()),), layers[1])),  # all gates at once
    ):
        with pytest.raises(ValueError):
            ScheduledCode.from_matrices(**bad)


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("period", [2, None])
def test_against_the_schedule_of_stim(basis, period):
    """Stim has other corners first, but the best decoder makes nearly as many errors. Orders that
    put the last two gates of a check along a logical operator make about 30% more in one basis."""
    code, noise = rotated_surface(3), UniformNoise(0.02)
    circuits = [refreshed_surface3(noise.p, basis=basis, period=period)]
    for x in code, ScheduledCode.from_matrices(code.hx, code.hz):
        circuits.append(build_refreshed_memory(x, 2, noise, basis=basis, period=period))
    models = map(ExactCircuit, circuits)
    stims, ours, other = (distribution(m, *m.columns({})).min(axis=0).sum() for m in models)
    assert ours == pytest.approx(stims, rel=0.01)
    assert other / stims == pytest.approx(1 if basis == "X" else 1.3, rel=0.05)


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_every_order_loses_the_same_atoms(basis):
    """In a regular code an atom has as many gates and idle steps in every schedule."""
    bb = BIVARIATE_BICYCLE_CODES["[[72,12,6]]"]
    codes = (
        ScheduledCode.from_bb(bb),
        *(ScheduledCode.from_matrices(bb.hx, bb.hz, seed=s) for s in (None, 1)),
    )
    survival = []
    for code in codes:
        model = ExactCircuit(
            build_refreshed_memory(code, 5, UniformNoise(0.01), basis=basis, period=2)
        )
        survival.append([np.prod([1 - model.ops[i].arg for i in sites]) for sites in model.sites])
    np.testing.assert_allclose(survival[1:], [survival[0]] * 2, rtol=1e-12)


def stim_circuit(circuit):
    """Without the losses, and with the detectors of both sectors."""
    lines, n = [], circuit.num_measurements
    for x in circuit.instructions:
        if x.op not in ("DETECTOR", "OBSERVABLE_INCLUDE", "LOSS1", "LOSS2") and x.targets:
            lines.append(" ".join([f"{x.op}({x.arg})" if x.arg else x.op, *map(str, x.targets)]))
    rows = [("DETECTOR", x.targets) for x in circuit.instructions if x.op == "DETECTOR"]
    rows += [("DETECTOR", targets) for targets in circuit.aux_detectors]
    rows += [
        (f"OBSERVABLE_INCLUDE({int(x.arg)})", x.targets)
        for x in circuit.instructions
        if x.op == "OBSERVABLE_INCLUDE"
    ]
    return stim.Circuit(
        "\n".join(lines + [" ".join([op, *(f"rec[{m - n}]" for m in ms)]) for op, ms in rows])
    )


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("period", [None, 1, 2])
def test_no_certain_parity_is_missing(basis, period):
    """The detectors and observables give every parity of the results that is certain without
    errors. The checks of the toric code depend on each other, and in the first round of the other
    sector only their parity is certain."""
    ring = repetition(3, cyclic=True)
    circuit = build_refreshed_memory(
        hypergraph_product(ring, ring), 4, UniformNoise(0), basis=basis, period=period
    )
    n = circuit.num_measurements
    results = stim_circuit(circuit).compile_sampler(seed=1).sample(n + 50).astype(np.uint8)
    random = n - len(gf2.nullspace(results ^ results[0]))
    rows = [x.targets for x in circuit.instructions if x.op in ("DETECTOR", "OBSERVABLE_INCLUDE")]
    rows += circuit.aux_detectors
    parities = np.array([np.isin(np.arange(n), row) for row in rows], np.uint8)
    assert not gf2.multiply(results ^ results[0], parities.T).any()
    assert random + n - len(gf2.nullspace(parities)) == n


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize(
    "name, distance", [("rotated", 3), ("rotated", 5), ("unrotated", 3), ("toric", 4)]
)
def test_distance_of_the_circuit(name, distance, basis):
    code = {
        "rotated": lambda: rotated_surface(distance),
        "unrotated": lambda: hypergraph_product(repetition(distance), repetition(distance)),
        "toric": lambda: hypergraph_product(RING, RING),
    }[name]()
    for period in (None, 2):
        circuit = build_refreshed_memory(
            code, 3, UniformNoise(0.001, 0), basis=basis, period=period
        )
        faults = stim_circuit(circuit).shortest_graphlike_error(ignore_ungraphlike_errors=True)
        assert len(faults) == distance
