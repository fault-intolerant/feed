"""The interface between a candidate generator and FEED, in merged DEM mechanism coordinates."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from .._typing import BitArray, IntArray
from ..problem import DecodingProblem


@dataclass(frozen=True)
class CandidatePool:
    """Configurations with a common syndrome, stored as sorted mechanism indices.

    Each entry in supports is one candidate. The estimator merges repeated
    candidates. runs_used counts BP runs and converged_runs those with a solution.
    posterior_osd_calls counts OSD searches, and bp_iterations the BP iterations of
    the runs used (None: unknown).
    """

    supports: tuple[IntArray, ...]
    runs_used: int
    converged_runs: int
    posterior_osd_calls: int = 0
    bp_iterations: int | None = None

    def __len__(self) -> int:
        return len(self.supports)

    def dense(self, num_mechanisms: int) -> BitArray:
        """Expand the sparse supports to binary rows of width num_mechanisms."""
        words = np.zeros((len(self), num_mechanisms), dtype=np.uint8)
        for word, support in zip(words, self.supports, strict=True):
            word[support] = 1
        return words


class CandidateGenerator(Protocol):
    """Generate a pool of configurations for one syndrome in problem coordinates."""

    problem: DecodingProblem

    def generate(self, syndrome: ArrayLike) -> CandidatePool:
        """Return configurations satisfying D e = syndrome."""
        ...
