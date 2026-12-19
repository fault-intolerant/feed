"""Code parameters and circuit-level problems."""

import numpy as np
import pytest

from feed import DecodingProblem
from feed.codes import (
    BIVARIATE_BICYCLE_CODES,
    MemoryNoise,
    gf2,
    memory_circuit,
    memory_problems,
)

K = {
    "[[72,12,6]]": 12,
    "[[90,8,10]]": 8,
    "[[108,8,10]]": 8,
    "[[144,12,12]]": 12,
    "[[288,12,18]]": 12,
}


@pytest.mark.parametrize("name", K)
def test_code(name):
    code = BIVARIATE_BICYCLE_CODES[name]
    assert code.num_logical == K[name]
    assert not gf2.multiply(code.hx, code.hz.T).any()
    assert not gf2.multiply(code.hx, code.logical_z.T).any()
    assert not gf2.multiply(code.hz, code.logical_x.T).any()
    np.testing.assert_array_equal(
        gf2.multiply(code.logical_x, code.logical_z.T), np.eye(K[name], dtype=np.uint8)
    )


def test_gf2(rng):
    matrix = (rng.random((8, 15)) < 0.4).astype(np.uint8)
    matrix[7] = matrix[0] ^ matrix[1]
    null = gf2.nullspace(matrix)
    assert not gf2.multiply(matrix, null.T).any()
    assert gf2.rank(null) == len(null) == 15 - gf2.rank(matrix)
    extra = gf2.independent_modulo(matrix, np.eye(15, dtype=np.uint8))
    assert len(extra) == 15 - gf2.rank(matrix)
    with pytest.raises(ValueError, match="singular"):
        gf2.inverse(np.ones((2, 2), np.uint8))


def test_memory_circuit_is_deterministic_without_noise():
    code = BIVARIATE_BICYCLE_CODES["[[72,12,6]]"]
    circuit = memory_circuit(code, 2, MemoryNoise(0.01)).without_noise()
    detectors, observables = circuit.compile_detector_sampler().sample(
        20, separate_observables=True
    )
    assert not detectors.any()
    assert not observables.any()


@pytest.mark.parametrize(
    "noise",
    [MemoryNoise(0.004), MemoryNoise(0.004, "depolarize", data_noise="start")],
)
def test_memory_problems(noise):
    code = BIVARIATE_BICYCLE_CODES["[[72,12,6]]"]
    problems = memory_problems(code, rounds=6, noise=noise)
    assert problems["XYZ"].checks.shape == (2 * 7 * 36, 17928)
    assert problems["XYZ"].num_observables == 24
    for sector in ("Z", "X"):
        assert problems[sector].checks.shape == (7 * 36, 2232)
        assert problems[sector].num_observables == 12


def test_sector_frames_agree_with_joint_frames():
    """Marginal detector rates of a sector equal those of the joint problem."""
    code = BIVARIATE_BICYCLE_CODES["[[72,12,6]]"]
    problems = memory_problems(code, rounds=2, noise=MemoryNoise(0.004))

    def detector_rates(problem: DecodingProblem) -> np.ndarray:
        log_bias = np.log(1 - 2 * problem.priors)
        return (1 - np.exp(problem.checks @ log_bias)) / 2

    joint = detector_rates(problems["XYZ"])
    np.testing.assert_allclose(
        np.concatenate([detector_rates(problems["Z"]), detector_rates(problems["X"])]), joint
    )
