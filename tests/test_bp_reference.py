"""The native serial min-sum kernel against a plain Python reference."""

import math
import sys

import numpy as np
import pytest
from conftest import sample_syndromes
from scipy.sparse import csr_array

from feed import DecodingProblem, _core
from feed.codes import BIVARIATE_BICYCLE_CODES

SCALING = 0.8


def rows_of(problem: DecodingProblem) -> csr_array:
    rows = csr_array(problem.checks)
    rows.sort_indices()
    return rows


def native(problem, schedule, max_iterations, priors=None):
    rows = rows_of(problem)
    priors = problem.priors if priors is None else priors
    return _core.SerialMinSum(rows.indptr, rows.indices, priors, SCALING, max_iterations, schedule)


def channel_llrs(priors) -> list[float]:
    return [math.log((1 - p) / p) for p in priors.tolist()]


def min_sum_by_the_rules(problem, channel_llrs, schedule, max_iterations, syndrome):
    """Serial min-sum in plain Python, with the floating-point operations of the native kernel.

    Returns (converged, iterations, number of unsatisfied checks, hard decision, posterior LLRs).
    """
    rows = rows_of(problem)
    offsets, columns = rows.indptr.tolist(), rows.indices.tolist()
    edges_of = [[] for _ in range(problem.num_mechanisms)]  # (edge, row) by increasing row
    for r in range(problem.num_checks):
        for e in range(offsets[r], offsets[r + 1]):
            edges_of[columns[e]].append((e, r))
    to_check = [0.0] * len(columns)
    for v, edges in enumerate(edges_of):
        for e, _ in edges:
            to_check[e] = channel_llrs[v]
    posterior = [0.0] * problem.num_mechanisms
    hard = np.zeros(problem.num_mechanisms, np.uint8)
    for iteration in range(1, max_iterations + 1):
        for v in schedule:
            incoming = []
            for e, r in edges_of[v]:
                magnitude, negatives = sys.float_info.max, int(syndrome[r])
                for other in range(offsets[r], offsets[r + 1]):
                    if other != e:
                        magnitude = min(magnitude, abs(to_check[other]))
                        negatives += to_check[other] <= 0
                sign = -1.0 if negatives & 1 else 1.0
                incoming.append(SCALING * sign * magnitude)
            llr = channel_llrs[v]
            for (e, _), message in zip(edges_of[v], incoming, strict=True):
                to_check[e] = llr
                llr += message
            posterior[v] = llr
            hard[v] = llr <= 0
            suffix = 0.0
            for (e, _), message in zip(edges_of[v][::-1], incoming[::-1], strict=True):
                to_check[e] += suffix
                suffix += message
        unsatisfied = int(np.count_nonzero(problem.syndrome_of(hard) != syndrome))
        if unsatisfied == 0 or iteration == max_iterations:
            return unsatisfied == 0, iteration, unsatisfied, hard, np.array(posterior)
    raise AssertionError("unreachable")


def outcome(bp, syndrome):
    converged = bp.decode(syndrome)
    return converged, bp.iterations, bp.num_unsatisfied, bp.hard_decision, bp.posterior_llrs


def assert_same_outcome(ours, expected):
    assert ours[:3] == expected[:3]
    np.testing.assert_array_equal(ours[3], expected[3])
    assert ours[4].tobytes() == expected[4].tobytes()  # bit for bit, signed zeros included


def wide_problem(rng) -> DecodingProblem:
    """Long rows exercise the prefix and suffix scans."""
    checks = (rng.random((12, 300)) < 0.08).astype(np.uint8)
    checks[rng.integers(12, size=300), np.arange(300)] = 1
    return DecodingProblem.from_matrices(checks, np.zeros((1, 300)), rng.uniform(0.01, 0.2, 300))


@pytest.fixture(params=["short rows", "regular", "long rows", "circuit"])
def problem(request, rng, random_problem, circuit_problem) -> DecodingProblem:
    if request.param == "short rows":
        assert random_problem.checks.nnz < 12 * random_problem.num_checks
        return random_problem
    if request.param == "regular":
        return BIVARIATE_BICYCLE_CODES["[[72,12,6]]"].code_capacity_problem(0.08)
    if request.param == "long rows":
        problem = wide_problem(rng)
        assert problem.checks.nnz >= 12 * problem.num_checks
        return problem
    return circuit_problem


def test_native_kernel_follows_the_rules(problem, rng):
    n = problem.num_mechanisms
    schedule = rng.permutation(n)
    # priors above 1/2 and equal to 1/2 give negative and zero LLRs
    priors = rng.uniform(0.001, 0.9, n)
    priors[rng.random(n) < 0.05] = 0.5
    bp = native(problem, schedule, 12, priors)
    for syndrome in sample_syndromes(problem, 8, rng):
        expected = min_sum_by_the_rules(problem, channel_llrs(priors), schedule, 12, syndrome)
        assert_same_outcome(outcome(bp, syndrome), expected)


def test_invalid_arguments(random_problem):
    n = random_problem.num_mechanisms
    with pytest.raises(ValueError, match="every column once"):
        native(random_problem, np.r_[0, np.arange(n - 1)], 5)
    with pytest.raises(ValueError, match="every column once"):
        native(random_problem, np.r_[np.arange(n - 1), n], 5)


def test_scan_excludes_the_current_edge_at_every_degree(rng):
    """Equal minima, zero LLRs and a trailing degree-zero column in schedule order."""
    degrees = np.tile(np.arange(1, 7), 8)
    checks = np.zeros((6, len(degrees) + 1), np.uint8)
    for column, degree in enumerate(degrees):
        checks[rng.choice(6, degree, replace=False), column] = 1
    problem = DecodingProblem.from_matrices(checks, np.zeros((1, checks.shape[1])), 0.1)
    schedule = np.r_[rng.permutation(len(degrees)), len(degrees)]
    priors = rng.choice([0.1, 0.25, 0.5, 0.75, 0.9], size=len(schedule))
    bp = native(problem, schedule, 5, priors)
    for syndrome in sample_syndromes(problem, 5, rng):
        expected = min_sum_by_the_rules(problem, channel_llrs(priors), schedule, 5, syndrome)
        assert_same_outcome(outcome(bp, syndrome), expected)
