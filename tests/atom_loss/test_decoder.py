"""The decoder against the exact probabilities, and its limits."""

import _thread
import base64
import ctypes as ct
import itertools
import signal
import subprocess
import sys
import threading
import zlib
from dataclasses import replace

import numpy as np
import pytest
from compiled import library
from loss_exact import ExactFilter, refreshed_surface3

from feed import EnsembleConfig
from feed.atom_loss import (
    AtomLossFEED,
    CSSLossSimulator,
    SearchConfig,
    second_sector_labels,
)
from feed.atom_loss.codes import color_code, hypergraph_product, repetition, rotated_surface
from feed.atom_loss.memory import BLT_ORDER, ScheduledCode, UniformNoise, build_refreshed_memory
from feed.codes import BIVARIATE_BICYCLE_CODES


@pytest.mark.parametrize(
    "loss_share, cases, error",
    [
        (
            0.5,
            [(rotated_surface(3), 3, 2), (rotated_surface(3), 3, None), (color_code(3), 3, 2)],
            0.4,
        ),
        # The error is 0.3, and it is 0.4 if columns with a common source count as independent.
        (0, [(color_code(3), 4, 2)], 0.35),
    ],
)
def test_weights_of_classes_are_close_to_exact(loss_share, cases, error):
    """ln of the ratio of the two likeliest classes, and the errors that the best decoder does not
    make."""
    errors, excess, least = [], 0.0, 0.0
    for (code, rounds, period), basis in itertools.product(cases, "ZX"):
        circuit = build_refreshed_memory(
            code, rounds, UniformNoise(0.01, loss_share), basis=basis, period=period
        )
        s = CSSLossSimulator(circuit).sample(6000, 2)
        chosen = np.flatnonzero(s.loss_flags.sum(axis=1) >= (2 if loss_share else 0))[:500]
        detectors, aux, flags = (x[chosen] for x in (s.detectors, s.aux_detectors, s.loss_flags))
        p = ExactFilter(circuit, known_state=False).probabilities(detectors, aux, flags, 2)
        p /= p.sum(axis=1, keepdims=True)
        found = AtomLossFEED.from_circuit(circuit, threads=2).decode_batch(detectors, flags, aux)
        first, second = p[np.arange(len(p)), found.labels[:, :2].T.astype(int)]
        known = (found.checks > 0) & np.isfinite(found.scores[:, 1])
        errors.extend((found.scores[:, 0] - found.scores[:, 1] - np.log(first / second))[known])
        excess += (p.max(axis=1) - first).sum()
        least += (1 - p.max(axis=1)).sum()
    assert len(errors) > 500
    assert np.sqrt(np.mean(np.square(errors))) < error
    assert np.median(np.abs(errors)) < 0.1
    assert excess < 0.01 * least


def test_a_circuit_with_one_sector():
    """The detectors of the second sector can be missing. The loss flags then say everything about
    the other sector."""
    circuit = replace(refreshed_surface3(0.02, period=2), aux_detectors=[])
    s = CSSLossSimulator(circuit).sample(1000, 3)
    assert s.aux_detectors is None
    p = ExactFilter(circuit, known_state=False).probabilities(
        s.detectors, np.zeros((1000, 0), np.uint8), s.loss_flags, 2
    )
    p /= p.sum(axis=1, keepdims=True)
    found = AtomLossFEED.from_circuit(circuit).decode_batch(s.detectors, s.loss_flags)
    first = p[np.arange(1000), found.labels[:, 0].astype(int)]
    assert (found.checks > 0).sum() > 100
    assert (p.max(axis=1) - first).sum() < 0.02 * (1 - p.max(axis=1)).sum()


def test_results_belong_to_the_shot():
    """They depend neither on the other shots nor on the number of threads, in a batch or alone."""
    circuit = refreshed_surface3(0.02, period=2)
    s = CSSLossSimulator(circuit).sample(300, 5)
    data = s.detectors, s.loss_flags, s.aux_detectors
    decoder = AtomLossFEED.from_circuit(circuit)
    a = decoder.decode_batch(*data)
    assert 0 < np.count_nonzero(a.checks) < 300
    assert (
        a.checks != 1
    ).all()  # the first sweep always lowers the energy, so it is not the last one
    more = AtomLossFEED.from_circuit(circuit, threads=3)
    single = np.flatnonzero(a.checks)[0]
    for part in slice(100, 300), slice(single, single + 1), slice(100, 102), slice(0, 0):
        b = more.decode_batch(*(x[part] for x in data))
        for key, value in vars(b).items():
            np.testing.assert_array_equal(getattr(a, key)[part], value)
    np.testing.assert_array_equal(a.observables[:, 0], a.labels[:, 0])
    assert (np.diff(a.scores[:, :2], axis=1) <= 0).all()
    # A search ends if the lead times the number of searches is at least `lead`, and more if the
    # votes disagree. Or if there is no new configuration to hold, which happens after two sweeps on
    # this small code.
    c = decoder.settings
    lead = np.minimum(-a.scores[:, 1], c.lead)
    enough = lead * (c.first_searches + 2 * a.checks) >= c.lead
    assert enough[a.checks == 0].all() and (a.checks[~enough] == 2).all()


def test_many_checks():
    """More than 1024 checks in a sector, so that the elimination needs more than two blocks of
    bits."""
    code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[72,12,6]]"], BLT_ORDER)
    circuit = build_refreshed_memory(code, 32, UniformNoise(0.002), basis="Z", period=4)
    s = CSSLossSimulator(circuit).sample(8, 1)
    assert s.detectors.shape[1] > 1024
    found = AtomLossFEED.from_circuit(circuit).decode_batch(
        s.detectors, s.loss_flags, s.aux_detectors
    )
    np.testing.assert_array_equal(found.observables, s.observables)


SUM_OF_SETS = """
#include "connected_parts.hpp"
using namespace feed::atom_loss;
extern "C" double sum_of_sets(int count, const double* costs, const int* ends, const int* checks,
                              int num_checks) {
    std::vector<Change> changes;
    for (int i = 0; i < count; ++i)
        changes.push_back({costs[i], {}, {checks + ends[i], checks + ends[i + 1]},
                           checks[ends[i + 1] - 1]});
    const Links links{num_checks, {}};
    return SumOfSets(links)(changes);
}
"""


@pytest.fixture(scope="module")
def native_sum():
    native = library(SUM_OF_SETS, "-O2").sum_of_sets
    native.restype = ct.c_double
    return native


def sum_of_sets(native, changes, checks):
    """ln of the sum over the sets of changes (cost, checks) that share no check: of the decoder,
    and all sets one by one."""
    ends = np.cumsum([0, *(len(c) for _, c in changes)], dtype=np.int32)
    costs = np.array([e for e, _ in changes])
    members = np.concatenate([sorted(c) for _, c in changes]).astype(np.int32)
    arrays = (x.ctypes.data_as(ct.c_void_p) for x in (costs, ends, members))
    found = native(len(changes), *arrays, checks)
    total = {frozenset(): 1.0}
    for cost, c in changes:
        for used, weight in list(total.items()):
            if not used & c:
                total[used | c] = total.get(used | c, 0) + weight * np.exp(-cost)
    return found, np.log(sum(total.values()))


def test_changes_that_share_a_check_exclude_each_other(native_sum):
    # Two stabilizers with a common fault and their sum, and the same with the checks in reverse
    # order
    a, b, both = {0, 1, 2}, {0, 1, 3}, {0, 1, 2, 3}
    for checks in ((a, b, both), [{3 - r for r in c} for c in (a, b, both)]):
        changes = list(zip((2.0, 2.0, 2.5), map(frozenset, checks), strict=True))
        found, exact = sum_of_sets(native_sum, changes, 4)
        assert found == pytest.approx(exact, abs=1e-12)
        assert exact == pytest.approx(np.log(1 + 2 * np.exp(-2) + np.exp(-2.5)))
    rng = np.random.default_rng(1)
    errors = []
    for _ in range(200):
        sizes = rng.integers(2, 5, 14)
        changes = [
            (rng.uniform(1, 6.5), frozenset(rng.choice(16, k, replace=False).tolist()))
            for k in sizes
        ]
        found, exact = sum_of_sets(native_sum, changes, 16)
        errors.append(found - exact)
    assert np.abs(errors).max() < 0.04 and abs(np.mean(errors)) < 0.005


@pytest.fixture
def ctrl_c():
    """Starts a timer for Ctrl-C, also where the process ignores it, as in the background."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(0.05, _thread.interrupt_main)
    yield timer.start
    timer.cancel()  # if the test was over before
    signal.signal(signal.SIGINT, before)


def test_ctrl_c_ends_the_simulator(ctrl_c):
    circuit = build_refreshed_memory(rotated_surface(5), 10, UniformNoise(0.01), period=4)
    simulator = CSSLossSimulator(circuit)
    with pytest.raises(KeyboardInterrupt):
        ctrl_c()
        simulator.sample(1_500_000)


def test_ctrl_c_ends_a_batch(ctrl_c):
    code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[72,12,6]]"])
    circuit = build_refreshed_memory(code, 8, UniformNoise(0.01), basis="Z", period=4)
    s = CSSLossSimulator(circuit).sample(3000, 1)
    decoder = AtomLossFEED.from_circuit(circuit, threads=2)
    with pytest.raises(KeyboardInterrupt):
        ctrl_c()
        decoder.decode_batch(s.detectors, s.loss_flags, s.aux_detectors)
    # The decoder can still be used.
    few = s.detectors[:5], s.loss_flags[:5], s.aux_detectors[:5]
    expected = AtomLossFEED.from_circuit(circuit).decode_batch(*few)
    np.testing.assert_array_equal(decoder.decode_batch(*few).scores, expected.scores)


def test_the_import_needs_no_stim():
    code = """
import sys
sys.modules["stim"] = None  # an import fails
import feed
assert "feed.atom_loss" not in sys.modules
from feed.atom_loss import AtomLossFEED, CSSLossSimulator, build_mid_swap_memory
circuit = build_mid_swap_memory(3, 2, 0.01, 0.5)
s = CSSLossSimulator(circuit).sample(10)
AtomLossFEED.from_circuit(circuit).decode_batch(s.detectors, s.loss_flags, s.aux_detectors)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_inputs_are_checked():
    circuit = refreshed_surface3(0.02, period=2)
    decoder = AtomLossFEED.from_circuit(circuit)
    s = CSSLossSimulator(circuit).sample(4, 1)
    good = s.detectors, s.loss_flags, s.aux_detectors
    decoder.decode_batch(*good)
    for i, name in enumerate(("syndromes", "loss_flags", "aux_syndromes")):
        for bad in good[i][:, 1:], good[i] + 2:
            with pytest.raises(ValueError, match=name):
                decoder.decode_batch(*good[:i], bad, *good[i + 1 :])
        with pytest.raises(ValueError, match="number of shots"):
            decoder.decode_batch(*good[:i], good[i][1:], *good[i + 1 :])
    with pytest.raises(ValueError, match="aux_syndromes are required"):
        decoder.decode_batch(*good[:2])
    with pytest.raises(ValueError, match="loss_flags"):
        decoder.energies(s.loss_flags[0, 1:], [[0]])
    for word in [-1], [decoder.graph.n_cols], [2, 2]:
        with pytest.raises(ValueError):
            decoder.energies(s.loss_flags[0], [word])
    with pytest.raises(ValueError, match="biases"):
        decoder.sum_loss_times(s.loss_flags[0], np.zeros(3))
    # Without loss no flag is possible.
    quiet = build_refreshed_memory(rotated_surface(3), 2, UniformNoise(0.01, 0), period=2)
    with pytest.raises(ValueError, match="an atom that cannot be lost"):
        AtomLossFEED.from_circuit(quiet).decode_batch(*good)


def test_a_sector_without_stabilizers():
    """Without noise there are no faults at all. The bits of a repetition code in X memory have no
    detectors."""
    noiseless = build_refreshed_memory(rotated_surface(3), 3, UniformNoise(0), basis="Z", period=2)
    checks = repetition(3)
    bits = ScheduledCode.from_matrices(np.zeros((0, 3), np.uint8), checks)
    for circuit in (
        noiseless,
        build_refreshed_memory(bits, 2, UniformNoise(0.001), basis="X", period=None),
    ):
        s = CSSLossSimulator(circuit).sample(20, 1)
        found = AtomLossFEED.from_circuit(circuit).decode_batch(
            s.detectors, s.loss_flags, s.aux_detectors
        )
        assert (found.observables == s.observables).mean() > 0.9


def test_settings_are_checked():
    small = (
        *({name: 0} for name in ("beam", "sweeps", "repeats", "window", "lead")),
        {"free_words": -1},
    )
    many, memory = (
        {"candidates": EnsembleConfig(max_runs=257)},
        {"candidates": EnsembleConfig.hybrid()},
    )
    for bad in (*small, many, memory, {"window": np.inf}, {"block_size": 9}):
        with pytest.raises(ValueError):
            SearchConfig(**bad)
    circuit = refreshed_surface3(0.02, period=2)
    for threads in 0, 1.5:
        with pytest.raises(ValueError, match="threads"):
            AtomLossFEED.from_circuit(circuit, threads=threads)
        with pytest.raises(ValueError, match="threads"):
            CSSLossSimulator(circuit).sample(1, threads=threads)
    every = np.ones((1, 36), np.uint8)
    wide = ScheduledCode.from_matrices(every, every)  # 34 logical qubits
    with pytest.raises(ValueError, match="at most 32 observables"):
        AtomLossFEED.from_circuit(
            build_refreshed_memory(wide, 1, UniformNoise(0.01), basis="Z", period=None)
        )


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_second_sector_labels(basis):
    """Errors without a syndrome mostly keep the class, and each logical operator has its bit."""
    code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[72,12,6]]"], BLT_ORDER)
    circuit = build_refreshed_memory(code, 4, UniformNoise(0.005), basis=basis, period=2)
    template = AtomLossFEED.from_circuit(circuit).graph.template
    labels = second_sector_labels(circuit, template)
    assert np.bitwise_or.reduce(labels) == 2**12 - 1
    # Also those before the refresh, where the operator contains results of the old atoms
    assert np.count_nonzero(labels) > 0.4 * len(labels)
    rows = template.problems[1].with_dem_stabilizers().dem_stabilizers
    parity = [
        np.bitwise_xor.reduce(labels[rows.indices[a:b]])
        for a, b in zip(rows.indptr, rows.indptr[1:], strict=False)
    ]
    assert len(parity) > 5000
    # Some columns stand for faults of different classes.
    assert np.count_nonzero(parity) < 0.2 * len(parity)


# A shot of the gross code, X memory, 12 rounds, p = 0.7%: detectors, loss flags and detectors of
# the second sector.
LONG_DESCENT = (
    "eNpNkLtKQ0EQhv/dbOIeE2XACEGCbC5FiggxNiIWJ1FJBAUDFtod1ELEIi8gbFDhIBGCpkhhcRSFlGKnnVbp"
    "rUXzBj6C55KLw15mdna++XcBJhDhCvHnb8CudJ2j9+6tk1caTDc/2xPUh4TgSUslXyybR3GMNGe6HMXkLIuH"
    "NuvTqzRVIDqXH5QCUBEFnUWunLBI1/JK1ntWYTehcvL6J1asmiK1GFlCYMqbGiA/MjkwSigwwAJ56YE1/NWL"
    "JZCGgIkWWM4gQ8H2wmUfCEbeJkZ1AWEMHx35bSWGHfyK0tB1B/NgCAuuQq4zBpj/5IuRZw59NkAoAsbqA23E"
    "QVqGBTIJl2lL/wdkII7L8VNLGZewk6H0ZaSUfeo/6Pnsa2yhc6Bn1reUPtUum8dveu5VZ1vjd62DTt36utu/"
    "P6NWyq6u1NO0AUnVoqEeCRc1a86QbULzzLmqnLy19xqHf1tVRSA="
)


def test_a_long_descent_ends_in_a_class():
    """Here the sum over a local minimum moves to a lower one more than four times."""
    code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[144,12,12]]"], BLT_ORDER)
    circuit = build_refreshed_memory(code, 12, UniformNoise(0.007), basis="X", period=4)
    del circuit.aux_detectors[
        :6
    ]  # the parities of dependent checks, which the stored shot does not have
    sizes = [936, 2304, 792]
    bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(LONG_DESCENT)), np.uint8))
    data = [x[None] for x in np.split(bits[: sum(sizes)], np.cumsum(sizes[:2]))]
    found = AtomLossFEED.from_circuit(circuit, threads=2).decode_batch(*data)
    assert found.scores[0, 0] == 0
    # The class of the errors that the simulator drew.
    np.testing.assert_array_equal(
        np.flatnonzero(found.observables[0]), [0, 1, 2, 4, 6, 7, 8, 9, 10]
    )


# One shot each with 12 rounds and refresh every 4 rounds, stored as above: toric code with d = 4, X
# memory, p = 1.2%, and color code with d = 7, Z memory, p = 0.5%, where lost atoms gave random
# results.
RING = repetition(4, cyclic=True)
CHEAP_CHANGES = {
    "toric": (
        (hypergraph_product(RING, RING), 0.012, "X", [208, 512, 177]),
        "eNpjYFBi0BLhUD8ixp3ifFnMQcS/gWcCw1whAcGABgYgYGJgYGRgyGBhZGBqZhDgEOhQYBAAibMwcIBIxgYWEI8RzAMBAQE2"
        "holgDqOHs/uCrAdMOmxabH1sB1i4WnhbvF0bAG4OED4=",
    ),
    "color": (
        (color_code(7), 0.005, "Z", [234, 580, 198]),
        "eNpj9HLhm8DQwODDwADGLAcYOhgYirpYPBRZGhyYgCIMDgww0ACUZ2BkQAJgBSIMDBwCUAEBuBQHAwNjgwKQAcS+DkwCXGoN"
        "UK05DBwNTI4Mggc+MAAAFC4L1Q==",
    ),
}


@pytest.mark.parametrize("name", CHEAP_CHANGES)
def test_the_sum_over_a_class_ends(name):
    """With many lost atoms some changes cost nothing, and the list of their sums grows without end.
    For the toric shot 2 GB are not enough if there is no limit. This tests the limit and not the
    time."""
    (code, p, basis, sizes), shot = CHEAP_CHANGES[name]
    circuit = build_refreshed_memory(code, 12, UniformNoise(p), basis=basis, period=4)
    bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(shot)), np.uint8))
    data = [x[None] for x in np.split(bits[: sum(sizes)], np.cumsum(sizes[:2]))]
    found = AtomLossFEED.from_circuit(circuit).decode_batch(*data)
    assert found.checks[0] > 0
    assert 0 < found.sums[0] <= 500
