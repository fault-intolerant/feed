"""Fault configurations and their independent-mechanism energy, in nats (units of T_eff)."""

import numpy as np
from numpy.typing import ArrayLike

from ._typing import BitArray
from .problem import DecodingProblem


def binary_vector(values: ArrayLike, size: int, name: str) -> BitArray:
    """Validate a length-size binary vector and return contiguous uint8 data."""
    x = np.asarray(values)
    if x.shape != (size,) or not np.all((x == 0) | (x == 1)):
        raise ValueError(f"{name} must be a binary vector of length {size}")
    return np.ascontiguousarray(x, dtype=np.uint8)


def energy(problem: DecodingProblem, configuration: ArrayLike) -> float:
    """Return the channel energy sum_j w_j e_j, before native fixed-point rounding."""
    e = binary_vector(configuration, problem.num_mechanisms, "configuration")
    return float(problem.weights @ e)
