"""Belief propagation must agree bit for bit with ldpc."""

import numpy as np
import pytest
from conftest import sample_syndromes
from ldpc import BpDecoder
from scipy.sparse import csr_matrix

from feed import DecodingProblem
from feed.bp import SerialMinSumDecoder
from feed.codes import BIVARIATE_BICYCLE_CODES
from feed.config import BPRunSettings


def assert_matches_ldpc(
    problem: DecodingProblem,
    settings: BPRunSettings,
    syndromes: list[np.ndarray],
) -> None:
    ours = SerialMinSumDecoder(problem, settings)
    reference = BpDecoder(
        csr_matrix(problem.checks),
        error_channel=settings.perturbed(problem.priors).tolist(),
        bp_method="minimum_sum",
        schedule="serial",
        ms_scaling_factor=settings.scaling,
        max_iter=settings.max_iterations,
        serial_schedule_order=settings.schedule(problem.num_mechanisms).tolist(),
    )
    for syndrome in syndromes:
        hard = ours.decode(syndrome)
        if not syndrome.any():  # ldpc answers without running BP, so its LLRs are stale
            assert ours.converged
            assert not hard.any()
            continue
        np.testing.assert_array_equal(hard, reference.decode(syndrome))
        assert ours.converged == reference.converge
        np.testing.assert_array_equal(ours.posterior_llrs, reference.log_prob_ratios)


SETTINGS = [
    BPRunSettings(0.85, 55),
    BPRunSettings(0.625, 10, seed=3),
    BPRunSettings(0.8, 25, seed=4, weight_noise=0.2),
]


@pytest.mark.parametrize("settings", SETTINGS)
def test_regular_matrix(settings, rng):
    problem = BIVARIATE_BICYCLE_CODES["[[144,12,12]]"].code_capacity_problem(0.07)
    assert_matches_ldpc(problem, settings, sample_syndromes(problem, 60, rng))


@pytest.mark.parametrize("settings", SETTINGS)
def test_long_rows(settings, circuit_problem, rng):
    assert circuit_problem.checks.nnz >= 12 * circuit_problem.num_checks
    assert_matches_ldpc(circuit_problem, settings, sample_syndromes(circuit_problem, 40, rng))


@pytest.mark.parametrize("settings", SETTINGS)
def test_irregular_short_rows(settings, random_problem, rng):
    assert random_problem.checks.nnz < 12 * random_problem.num_checks
    assert_matches_ldpc(random_problem, settings, sample_syndromes(random_problem, 200, rng))


@pytest.mark.parametrize("settings", SETTINGS)
def test_long_rows_with_ties_and_rows_of_one_or_two_entries(settings, rng):
    # few distinct priors give tied magnitudes; rows of one or two entries have no second minimum;
    # random syndromes keep BP from converging, so the row minima change often
    checks = (rng.random((40, 300)) < 0.15).astype(np.uint8)
    checks[:3] = 0
    checks[0, 7] = checks[1, 8] = checks[1, 250] = checks[2, 9] = checks[2, 299] = 1
    priors = rng.choice([0.001, 0.01, 0.05, 0.2], size=300)
    problem = DecodingProblem.from_matrices(checks, np.zeros((1, 300)), priors)
    assert problem.checks.nnz >= 12 * problem.num_checks
    syndromes = sample_syndromes(problem, 20, rng)
    syndromes += [rng.integers(0, 2, 40).astype(np.uint8) for _ in range(20)]
    assert_matches_ldpc(problem, settings, syndromes)


def test_converged_hard_decision_reproduces_the_syndrome(circuit_problem, rng):
    decoder = SerialMinSumDecoder(circuit_problem, BPRunSettings(0.85, 55))
    converged = 0
    for syndrome in sample_syndromes(circuit_problem, 100, rng):
        hard = decoder.decode(syndrome)
        reproduced = np.array_equal(circuit_problem.syndrome_of(hard), syndrome)
        assert decoder.converged == reproduced
        assert decoder.iterations <= 55
        converged += decoder.converged
    assert 0 < converged < 100


def test_columns_of_large_degree(rng):
    # about 90 messages per column
    checks = (rng.random((100, 30)) < 0.9).astype(np.uint8)
    problem = DecodingProblem.from_matrices(checks, np.zeros((1, 30)), 0.05)
    assert_matches_ldpc(problem, BPRunSettings(0.85, 5), sample_syndromes(problem, 20, rng))


def test_wrong_syndrome_length(random_problem):
    decoder = SerialMinSumDecoder(random_problem, BPRunSettings(0.85, 5))
    with pytest.raises(ValueError, match="length 20"):
        decoder.decode(np.zeros(19, np.uint8))
