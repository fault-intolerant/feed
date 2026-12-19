"""Low-weight DEM stabilizers against exhaustive enumeration."""

from itertools import combinations

import numpy as np
import pytest

from feed import DecodingProblem, find_dem_stabilizers


def brute_force(checks, observables, max_weight, coverage="paired"):
    """Supports that the search promises to find, in its order."""
    stacked = np.vstack([checks, observables])
    num_columns = stacked.shape[1]
    first_of = {}
    for j in range(num_columns):
        first_of.setdefault(stacked[:, j].tobytes(), j)
    is_first = [first_of[stacked[:, j].tobytes()] == j for j in range(num_columns)]

    touches_no_check = ~checks.any(axis=0)

    def good_pair(a, b):
        if not (is_first[a] and is_first[b]):
            return False
        if coverage == "complete" and touches_no_check[a] and touches_no_check[b]:
            return True
        return (checks[:, a] & checks[:, b]).any()

    found = []
    for weight in range(2, max_weight + 1):
        for support in combinations(range(num_columns), weight):
            if (stacked[:, support].sum(axis=1) % 2).any():
                continue
            if weight == 3 and not any(good_pair(a, b) for a, b in combinations(support, 2)):
                continue
            if weight == 4 and coverage == "complete":
                if not all(is_first[j] for j in support):
                    continue
            elif weight == 4:
                a, b, c, d = support
                splits = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]
                if not any(good_pair(*p) and good_pair(*q) for p, q in splits):
                    continue
            found.append(list(support))
    return found


@pytest.mark.parametrize("max_weight", [2, 3, 4])
@pytest.mark.parametrize("seed", range(5))
def test_matches_exhaustive_enumeration(seed, max_weight):
    rng = np.random.default_rng(seed)
    checks = (rng.random((6, 22)) < 0.35).astype(np.uint8)
    observables = (rng.random((1, 22)) < 0.2).astype(np.uint8)
    found = find_dem_stabilizers(checks, observables, max_weight)
    supports = [
        found.indices[found.indptr[i] : found.indptr[i + 1]].tolist() for i in range(found.shape[0])
    ]
    expected = brute_force(checks, observables, max_weight)
    assert supports == expected
    assert len({len(s) for s in expected}) >= min(2, max_weight - 1)  # the test is not vacuous


def supports_of(found):
    return [
        found.indices[found.indptr[i] : found.indptr[i + 1]].tolist() for i in range(found.shape[0])
    ]


def is_minimal(stacked, support):
    return not any(
        not (stacked[:, list(subset)].sum(axis=1) % 2).any()
        for size in range(1, len(support))
        for subset in combinations(support, size)
    )


def awkward_matrices(seed):
    """Random matrices with duplicate columns, columns without checks and an empty column."""
    rng = np.random.default_rng([7, seed])
    num_checks, num_columns = rng.integers(3, 7), rng.integers(10, 18)
    checks = (rng.random((num_checks, num_columns)) < rng.uniform(0.15, 0.4)).astype(np.uint8)
    observables = (rng.random((3, num_columns)) < 0.3).astype(np.uint8)
    columns = rng.permutation(num_columns)
    checks[:, columns[:2]] = 0
    checks[:, columns[2]], observables[:, columns[2]] = (
        checks[:, columns[3]],
        observables[:, columns[3]],
    )
    checks[:, columns[4]], observables[:, columns[4]] = (
        checks[:, columns[0]],
        observables[:, columns[0]],
    )
    if seed % 2:
        checks[:, columns[5]], observables[:, columns[5]] = 0, 0
    return checks, observables


@pytest.mark.parametrize("coverage", ["paired", "complete"])
@pytest.mark.parametrize("seed", range(40))
def test_complete_coverage_matches_exhaustive_enumeration(seed, coverage):
    checks, observables = awkward_matrices(seed)
    stacked = np.vstack([checks, observables])
    for max_weight in (3, 4):
        expected = brute_force(checks, observables, max_weight, coverage)
        found = find_dem_stabilizers(checks, observables, max_weight, coverage=coverage)
        assert supports_of(found) == expected
        minimal = find_dem_stabilizers(
            checks, observables, max_weight, coverage=coverage, minimal=True
        )
        assert supports_of(minimal) == [s for s in expected if is_minimal(stacked, s)]


def test_complete_coverage_is_not_vacuous():
    """Over the random cases, "complete" finds more than "paired", and minimality matters."""
    extra = non_minimal = 0
    for seed in range(40):
        checks, observables = awkward_matrices(seed)
        complete = supports_of(find_dem_stabilizers(checks, observables, coverage="complete"))
        paired = supports_of(find_dem_stabilizers(checks, observables))
        assert set(map(tuple, paired)) <= set(map(tuple, complete))
        extra += len(complete) - len(paired)
        minimal = find_dem_stabilizers(checks, observables, coverage="complete", minimal=True)
        non_minimal += len(complete) - minimal.shape[0]
    assert extra > 50
    assert non_minimal > 10


def test_star():
    """A column with three checks and three columns with one each: no two pairs share a check."""
    checks = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], dtype=np.uint8)
    observables = np.zeros((1, 4), dtype=np.uint8)
    assert find_dem_stabilizers(checks, observables).shape[0] == 0
    found = find_dem_stabilizers(checks, observables, coverage="complete")
    assert supports_of(found) == [[0, 1, 2, 3]]


def kernel_vectors_up_to_weight_four(problem):
    """Exhaustive: weight 3 is a pair whose sum is a column, weight 4 two pairs with equal sums."""
    stacked = np.vstack([problem.checks.toarray(), problem.observables.toarray()]).astype(bool)
    columns = [int.from_bytes(np.packbits(column).tobytes(), "big") for column in stacked.T]
    found = {}
    for a, b in combinations(range(len(columns)), 2):
        found.setdefault(columns[a] ^ columns[b], []).append((a, b))
    triples = {
        tuple(sorted((a, b, c)))
        for c, column in enumerate(columns)
        for a, b in found.get(column, [])
        if c not in (a, b)
    }
    quadruples = {
        tuple(sorted({*p, *q}))
        for pairs in found.values()
        for p, q in combinations(pairs, 2)
        if not set(p) & set(q)
    }
    return sorted(triples) + sorted(quadruples)


@pytest.mark.parametrize(
    ("task", "distance", "rounds"),
    [("repetition_code:memory", 3, 3), ("surface_code:rotated_memory_z", 3, 2)],
)
def test_complete_coverage_on_circuits(task, distance, rounds):
    stim = pytest.importorskip("stim")
    circuit = stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.01,
        before_round_data_depolarization=0.01,
    )
    problem = DecodingProblem.from_dem(circuit.detector_error_model())
    complete = problem.with_dem_stabilizers(coverage="complete")
    expected = kernel_vectors_up_to_weight_four(problem)
    assert [tuple(s) for s in supports_of(complete.dem_stabilizers)] == expected
    paired = problem.with_dem_stabilizers().dem_stabilizers
    assert set(map(tuple, supports_of(paired))) <= set(expected)
    if task.startswith("surface"):
        assert paired.shape[0] < len(expected)  # stars at the boundary


def test_complete_coverage_in_chunks(monkeypatch, circuit_problem):
    from feed import dem_stabilizers

    checks, observables = circuit_problem.checks, circuit_problem.observables
    expected = find_dem_stabilizers(checks, observables, coverage="complete")
    monkeypatch.setattr(dem_stabilizers, "_CANDIDATES_PER_CHUNK", 1000)
    found = find_dem_stabilizers(checks, observables, coverage="complete")
    np.testing.assert_array_equal(found.indptr, expected.indptr)
    np.testing.assert_array_equal(found.indices, expected.indices)
    paired = circuit_problem.dem_stabilizers
    assert set(map(tuple, supports_of(paired))) <= set(map(tuple, supports_of(found)))


def test_no_dem_stabilizers():
    found = find_dem_stabilizers(np.eye(4, dtype=np.uint8), np.zeros((1, 4), np.uint8))
    assert found.shape == (0, 4)
    assert find_dem_stabilizers(np.zeros((3, 0)), np.zeros((1, 0))).shape == (0, 0)
    empty = find_dem_stabilizers(np.zeros((3, 0)), np.zeros((1, 0)), coverage="complete")
    assert empty.shape == (0, 0)
    found = find_dem_stabilizers(
        np.eye(4, dtype=np.uint8), np.zeros((1, 4), np.uint8), coverage="complete"
    )
    assert found.shape == (0, 4)


def test_accepts_binary_csc(rng):
    from feed.sparse import BinaryCSC, BinaryCSR

    checks = (rng.random((6, 22)) < 0.35).astype(np.uint8)
    observables = (rng.random((1, 22)) < 0.2).astype(np.uint8)
    expected = find_dem_stabilizers(checks, observables)
    found = find_dem_stabilizers(BinaryCSC.from_matrix(checks), BinaryCSR.from_matrix(observables))
    np.testing.assert_array_equal(found.indptr, expected.indptr)
    np.testing.assert_array_equal(found.indices, expected.indices)


def test_rejects_other_weights():
    with pytest.raises(ValueError, match="max_weight"):
        find_dem_stabilizers(np.eye(2), np.zeros((1, 2)), 5)
    with pytest.raises(ValueError, match="coverage"):
        find_dem_stabilizers(np.eye(2), np.zeros((1, 2)), coverage="all")
    with pytest.raises(ValueError, match="same number of columns"):
        find_dem_stabilizers(np.eye(2), np.zeros((1, 3)))
