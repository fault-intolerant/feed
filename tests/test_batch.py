"""Many shots at once: the number of threads changes the time only."""

from dataclasses import replace

import numpy as np
import pytest
import stim
from conftest import sample_syndromes

from feed import DecodingProblem, EnsembleConfig, FEEDDecoder, FreeEnergyConfig
from feed.candidate_generators.ensemble import EnsembleGenerator


def surface_problem() -> DecodingProblem:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.02,
        before_measure_flip_probability=0.02,
    )
    return DecodingProblem.from_dem(circuit.detector_error_model()).with_dem_stabilizers()


@pytest.fixture(params=["circuit", "capacity", "random", "surface"])
def problem(request) -> DecodingProblem:
    """Several kinds of codes, with and without DEM stabilizers."""
    if request.param == "surface":
        return surface_problem()
    return request.getfixturevalue(f"{request.param}_problem")


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"free_energy": FreeEnergyConfig(adaptive_valleys=False)},
        {"votes_after_convergence": 2},
        {"ensemble": EnsembleConfig(max_iterations=4, max_runs=7, shortlist=3)},
    ],
)
def test_threads_change_no_correction(problem, rng, options):
    p = problem
    syndromes = np.array(sample_syndromes(p, 60, rng))
    single = FEEDDecoder(p, **options)
    expected = np.array([single.decode(s) for s in syndromes])
    flips = np.array([p.observables_of(e) for e in expected])
    for threads in (1, 3, 8):
        decoder = FEEDDecoder(p, threads=threads, **options)
        # Up, down and up again: the buffers of the threads are kept between batches, and with
        # fewer shots than threads some threads have nothing to do. Single shots come in between.
        for shots in (60, 2, 60):
            some = syndromes[:shots]
            np.testing.assert_array_equal(decoder.decode_batch(some), expected[:shots])
            np.testing.assert_array_equal(decoder.predict_observables_batch(some), flips[:shots])
            for s, e, flip in zip(some[:20], expected, flips, strict=False):
                np.testing.assert_array_equal(decoder.decode(s), e)
                np.testing.assert_array_equal(decoder.predict_observables(s), flip)


@pytest.mark.parametrize(
    "options",
    [
        {"generator": "perturbed_bp"},
        {"generator": "relay_bp"},
        {"generator": "hybrid"},
        # few short runs, so that some shots have only the word of OSD
        {"ensemble": replace(EnsembleConfig.relay_bp(), max_iterations=2, max_runs=3)},
    ],
)
def test_native_flow_matches_the_separate_parts(problem, rng, options):
    p = problem
    syndromes = np.array(sample_syndromes(p, 40, rng))
    decoder = FEEDDecoder(p, **options)
    # decode_detailed generates and estimates in Python, one after the other
    expected = np.array([decoder.decode_detailed(s).correction for s in syndromes])
    flips = np.array([p.observables_of(e) for e in expected])
    for threads in (1, 4):
        decoder = FEEDDecoder(p, threads=threads, **options)
        np.testing.assert_array_equal(decoder.decode_batch(syndromes), expected)
        np.testing.assert_array_equal(decoder.predict_observables_batch(syndromes), flips)
        for s, e in zip(syndromes, expected, strict=True):
            np.testing.assert_array_equal(decoder.decode(s), e)


def test_small_batches(circuit_problem, rng):
    p = circuit_problem
    decoder = FEEDDecoder(p, threads=5)
    assert decoder.decode_batch(np.empty((0, p.num_checks))).shape == (0, p.num_mechanisms)
    syndromes = np.array(sample_syndromes(p, 2, rng))
    out = decoder.decode_batch(syndromes.astype(bool))
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, [decoder.decode(s) for s in syndromes])
    assert decoder.predict_observables_batch(syndromes[:0]).shape == (0, p.num_observables)


def test_first_bad_syndrome_is_reported_and_the_decoder_survives():
    # Two equal rows: a syndrome with different bits there belongs to no error.
    checks = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1]], np.uint8)
    p = DecodingProblem.from_matrices(checks, np.array([[1, 0, 0]], np.uint8), 0.1)
    good = np.array([[0, 0, 0], [1, 1, 0], [1, 1, 1], [0, 0, 1]], np.uint8)
    syndromes = np.tile(good, (20, 1))
    expected = FEEDDecoder(p).decode_batch(syndromes)
    bad = syndromes.copy()
    bad[[37, 50, 51]] = [1, 0, 0]
    for threads in (1, 4):
        decoder = FEEDDecoder(p, threads=threads)
        with pytest.raises(ValueError, match="no error has this syndrome"):
            decoder.decode_batch(bad)
        np.testing.assert_array_equal(decoder.decode_batch(syndromes), expected)


def test_arguments(circuit_problem, random_problem):
    decoder = FEEDDecoder(random_problem)
    syndromes = np.zeros((3, random_problem.num_checks), np.uint8)
    for threads in (0, -1, 2.0, True):
        with pytest.raises(ValueError, match="threads"):
            FEEDDecoder(random_problem, threads=threads)
    with pytest.raises(ValueError, match="binary"):
        decoder.decode_batch(syndromes + 2)
    with pytest.raises(ValueError, match="one column per detector"):
        decoder.decode_batch(syndromes[0])
    other = FEEDDecoder(random_problem, generator=EnsembleGenerator(random_problem))
    assert not other.predict_observables_batch(syndromes).any()


@pytest.mark.parametrize("generator", ["perturbed_bp", "hybrid"])
def test_a_batch_on_a_large_matrix(rng, generator):
    """With many threads such a batch runs in 4 lanes instead of 8, unless the cache is huge."""
    n = 1024
    rows = np.arange(n)
    checks = np.zeros((n, n), np.uint8)
    for k in range(64):
        checks[rows, (rows + k * (k + 1) // 2) % n] = 1
    p = DecodingProblem.from_matrices(checks, np.eye(1, n, dtype=np.uint8), np.full(n, 0.005))
    syndromes = np.array(sample_syndromes(p, 18, rng))
    default = EnsembleConfig.of(generator)
    for config in (default, replace(default, long_patience=16, scatter=0.5)):
        single = FEEDDecoder(p, ensemble=config)
        expected = np.array([single.decode(s) for s in syndromes])
        for threads in (1, 18):
            decoder = FEEDDecoder(p, ensemble=config, threads=threads)
            for shots in (18, 2, 18):  # few shots need less memory, and the lanes can change
                batch = decoder.decode_batch(syndromes[:shots])
                np.testing.assert_array_equal(batch, expected[:shots])
