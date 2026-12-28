"""Construction, validation and storage of decoding problems."""

import numpy as np
import pytest
import stim

from feed import DecodingProblem


def test_from_dem_merges_equivalent_mechanisms():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0 D1
        error(0.2) D1 D0
        error(0.05) D0 ^ D1 L0
        error(0.0) D1
        error(0.3) D2 D2
        repeat 2 {
            error(0.01) D2 L1
            shift_detectors 1
        }
    """)
    problem = DecodingProblem.from_dem(dem)
    assert (problem.num_checks, problem.num_observables) == (4, 2)
    columns = {
        (
            tuple(np.flatnonzero(problem.checks.toarray()[:, j])),
            tuple(np.flatnonzero(problem.observables.toarray()[:, j])),
        ): problem.priors[j]
        for j in range(problem.num_mechanisms)
    }
    assert columns == pytest.approx(
        {((0, 1), ()): 0.26, ((0, 1), (0,)): 0.05, ((2,), (1,)): 0.01, ((3,), (1,)): 0.01}
    )


def test_sampling_matches_the_definition(random_problem, rng):
    error = random_problem.sample_error(rng)
    checks = random_problem.checks.toarray().astype(int)
    np.testing.assert_array_equal(random_problem.syndrome_of(error), checks @ error % 2)
    assert not random_problem.is_logical_failure(error, error)


def test_save_and_load(circuit_problem, tmp_path):
    path = tmp_path / "problem.npz"
    circuit_problem.save(path)
    loaded = DecodingProblem.load(path).with_dem_stabilizers()
    for name in ("checks", "observables", "dem_stabilizers"):
        assert (getattr(loaded, name) != getattr(circuit_problem, name)).nnz == 0
    np.testing.assert_array_equal(loaded.priors, circuit_problem.priors)


@pytest.mark.parametrize("prior", [0.0, -0.1, 0.6, np.nan])
def test_rejects_bad_priors(prior):
    with pytest.raises(ValueError, match="priors"):
        DecodingProblem.from_matrices(np.eye(3), np.ones((1, 3)), [0.1, prior, 0.1])


def test_rejects_bad_shapes_and_entries():
    with pytest.raises(ValueError, match="one column per mechanism"):
        DecodingProblem.from_matrices(np.eye(3), np.ones((1, 4)), 0.1)
    with pytest.raises(ValueError, match="0 or 1"):
        DecodingProblem.from_matrices(2 * np.eye(3), np.ones((1, 3)), 0.1)


def test_any_number_of_observables():
    problem = DecodingProblem.from_matrices(np.eye(70), np.eye(70)[:65], 0.1)
    assert problem.num_observables == 65
    error = np.zeros(70, dtype=np.uint8)
    error[[3, 64, 69]] = 1
    assert problem.logical_class(error) == (1 << 3) | (1 << 64)
    assert problem.logical_classes_of_supports([[3, 64, 69], []]) == ((1 << 3) | (1 << 64), 0)


def test_rejects_moves_that_are_not_dem_stabilizers():
    checks = np.array([[1, 1, 0], [0, 1, 1]])
    with pytest.raises(ValueError, match="flips a check"):
        DecodingProblem.from_matrices(checks, np.zeros((1, 3)), 0.1, [[1, 0, 0]])
    with pytest.raises(ValueError, match="flips a observable"):
        DecodingProblem.from_matrices(checks, [[1, 0, 0]], 0.1, [[1, 1, 1]])


def test_with_priors_and_num_dem_stabilizers(circuit_problem):
    assert circuit_problem.num_dem_stabilizers == circuit_problem.dem_stabilizers.shape[0] > 0
    changed = circuit_problem.with_priors(0.01)
    np.testing.assert_array_equal(changed.priors, np.full(circuit_problem.num_mechanisms, 0.01))
    assert changed.dem_stabilizers is circuit_problem.dem_stabilizers
    with pytest.raises(ValueError, match="priors"):
        circuit_problem.with_priors(0.7)


def test_from_matrices_accepts_binary_csr_and_csc(random_problem):
    from feed.sparse import BinaryCSC, BinaryCSR

    problem = DecodingProblem.from_matrices(
        BinaryCSC.from_matrix(random_problem.checks),
        BinaryCSR.from_matrix(random_problem.observables),
        random_problem.priors,
    )
    for name in ("checks", "observables"):
        assert (getattr(problem, name) != getattr(random_problem, name)).nnz == 0


def _flat_stim_text(circuit: stim.Circuit) -> str:
    """The circuit without loops and coordinates, as the built-in tracker needs it."""
    lines = str(circuit.flattened()).splitlines()
    return "\n".join(line for line in lines if not line.startswith(("QUBIT_COORDS", "SHIFT")))


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_x", "repetition_code:memory"])
def test_numpy_backend_agrees_with_stim(task, tmp_path):
    circuit = stim.Circuit.generated(
        task,
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.01,
        before_round_data_depolarization=0.005,
        before_measure_flip_probability=0.02,
        after_reset_flip_probability=0.003,
    )
    path = tmp_path / "circuit.stim"
    path.write_text(_flat_stim_text(circuit))
    with_stim = DecodingProblem.from_stim_circuit_file(path, backend="stim")
    with_numpy = DecodingProblem.from_stim_circuit_file(path, backend="numpy")
    assert with_stim.checks.shape == with_numpy.checks.shape
    for name in ("checks", "observables"):
        assert (getattr(with_stim, name) != getattr(with_numpy, name)).nnz == 0
    np.testing.assert_allclose(with_numpy.priors, with_stim.priors, rtol=1e-12)


def test_numpy_backend_rejects_unknown_instructions():
    text = "SQRT_X 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]"
    with pytest.raises(ValueError, match="needs stim"):
        DecodingProblem.from_stim_circuit_text(text, backend="numpy")


@pytest.mark.parametrize("prior", [5e-324, 1e-310])
def test_priors_without_a_finite_weight_are_rejected(prior):
    checks = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)
    observables = np.array([[1, 0, 0]], np.uint8)
    with pytest.raises(ValueError, match="priors below"):
        DecodingProblem.from_matrices(checks, observables, np.array([0.1, prior, 0.1]))


def test_index_lists_become_ascending():
    from dataclasses import replace

    from scipy.sparse import csr_array

    checks = np.array([[1, 1, 0], [0, 0, 1]], np.uint8)
    problem = DecodingProblem.from_matrices(
        checks, np.array([[1, 1, 0]], np.uint8), np.full(3, 0.1)
    )
    ones = np.ones(2, np.uint8)
    unsorted = csr_array((ones, np.array([1, 0]), np.array([0, 2])), shape=(1, 3))
    assert not unsorted.has_canonical_format
    changed = replace(problem, dem_stabilizers=unsorted)
    assert changed.dem_stabilizers.indices.tolist() == [0, 1]
    assert unsorted.indices.tolist() == [1, 0]
    repeated = csr_array((ones, np.array([1, 1]), np.array([0, 2])), shape=(1, 3))
    with pytest.raises(ValueError, match="0 or 1"):
        replace(problem, dem_stabilizers=repeated)
