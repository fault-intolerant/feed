"""Shared fixtures."""

import numpy as np
import pytest

from feed import DecodingProblem
from feed.codes import BIVARIATE_BICYCLE_CODES, MemoryNoise, memory_problems


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture(scope="session")
def capacity_problem() -> DecodingProblem:
    return BIVARIATE_BICYCLE_CODES["[[72,12,6]]"].code_capacity_problem(0.08)


@pytest.fixture(scope="session")
def circuit_problems() -> dict[str, DecodingProblem]:
    """Sector problems of a 6-round memory of the [[72,12,6]] code, with DEM stabilizers."""
    code = BIVARIATE_BICYCLE_CODES["[[72,12,6]]"]
    problems = memory_problems(code, rounds=6, noise=MemoryNoise(0.006))
    return {sector: problems[sector].with_dem_stabilizers() for sector in ("Z", "X")}


@pytest.fixture(scope="session")
def circuit_problem(circuit_problems: dict[str, DecodingProblem]) -> DecodingProblem:
    return circuit_problems["Z"]


@pytest.fixture
def random_problem(rng: np.random.Generator) -> DecodingProblem:
    """An irregular problem with short rows, nonuniform priors and no DEM stabilizers."""
    checks = (rng.random((20, 45)) < 0.12).astype(np.uint8)
    checks[rng.integers(20, size=45), np.arange(45)] = 1
    observables = (rng.random((3, 45)) < 0.3).astype(np.uint8)
    return DecodingProblem.from_matrices(checks, observables, rng.uniform(0.01, 0.2, 45))


def sample_syndromes(
    problem: DecodingProblem, count: int, rng: np.random.Generator
) -> list[np.ndarray]:
    return [problem.syndrome_of(problem.sample_error(rng)) for _ in range(count)]
