"""Host-side parts: arrays, layers and samples."""

import numpy as np
import pytest

from feed.gpu.arrays import COST_UNIT, ProblemArrays, class_labels, pack_bits, unpack_bits
from feed.gpu.layers import check_layers, neighbours
from feed.gpu.reference import ReferenceOSD

from .cases import BLOCK, Case, sample_block

BB72, BB144 = Case("bb72", 0.005), Case("bb144", 0.005)
HGP, KASAI = Case("hgp", 0.01), Case("kasai", 0.015)  # KASAI: 580 observables, no DEM stabilizers


@pytest.mark.parametrize("case", [BB72, HGP, KASAI])
def test_arrays_match_the_native_kernel(case):
    problem = case.problem()
    a = ProblemArrays.from_problem(problem)
    osd = ReferenceOSD(problem)
    rng = np.random.default_rng(0)
    for _ in range(20):
        word = (rng.random(a.n) < 0.05).astype(np.uint8)
        assert -osd._search.score(word) * COST_UNIT == a.cost[word != 0].sum()
        assert osd._search.label(word) == np.bitwise_xor.reduce(a.label[word != 0])
        assert osd._search.label(word) == class_labels(problem.observables_of(word)[None])[0]
    np.testing.assert_array_equal(unpack_bits(pack_bits(word), a.n), word)


def test_layers():
    for case in (BB72, HGP):
        a = ProblemArrays.from_problem(case.problem())
        for room in (8, a.m):
            layer = check_layers(neighbours(a), room)
            assert np.bincount(layer).max() <= room
            for v in range(a.n):
                layers = layer[a.column_checks[a.column_offsets[v] : a.column_offsets[v + 1]]]
                assert len(set(layers.tolist())) == len(layers)


def test_samples():
    problem = BB144.problem()
    s, label = sample_block(BB144, 0)
    again = sample_block(BB144, 0, shots=10)
    np.testing.assert_array_equal(s[:10], again[0])
    np.testing.assert_array_equal(label[:10], again[1])
    assert not np.array_equal(s, sample_block(BB144, 1)[0])
    # P(check r fires) = (1 - prod(1 - 2 p)) / 2 over its mechanisms
    log = problem.checks @ np.log1p(-2 * problem.priors)
    expected = ((1 - np.exp(log)) / 2).sum()
    counts = np.array([sample_block(BB144, b)[0].sum() for b in range(8)]) / BLOCK
    assert abs(counts.mean() - expected) < 6 * counts.std(ddof=1) / np.sqrt(8)


def test_many_observables():
    """Labels tell the classes apart as well as the observables do."""
    assert KASAI.problem().num_observables == 580
    flips = np.unique(np.random.default_rng(1).random((5000, 580)) < 0.01, axis=0)
    assert len(np.unique(class_labels(flips))) == len(flips)
