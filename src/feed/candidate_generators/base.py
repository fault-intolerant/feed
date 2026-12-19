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

    Each entry in supports is one candidate. The estimator merges
    repeated candidates. runs_used counts BP runs or Relay-BP trajectories.
    converged_runs counts runs with a solution, excluding projections and rescue.
    direct_bp signals a final BP decision, which skips FEED. fallback_used marks a
    rescue when Relay-BP leaves no candidate. The native Relay-BP stores its unique
    raw words before any projections, so supports[:relay_unique] isolates them.
    A zero syndrome needs no Relay-BP legs. Unavailable counters are None.
    raw_supports, if not None, holds each configuration of supports before
    the greedy descent, in the same order (perturbed BP with keep_raw_candidates;
    a direct BP decision is its own raw word).
    """

    supports: tuple[IntArray, ...]
    runs_used: int
    converged_runs: int
    fallback_used: bool = False
    direct_bp: bool = False
    # Relay-BP diagnostics count repetitions before support deduplication. The upstream
    # adapter only reports total iterations, so unavailable counts remain None.
    relay_legs: int | None = None
    relay_convergences: int | None = None
    relay_iterations: int | None = None
    # The first relay_unique supports are raw Relay-BP solutions. Extra supports
    # may be valid OSD candidates from failed legs, or the explicit fallback.
    relay_unique: int | None = None
    relay_extended: int = 0
    posterior_osd_calls: int = 0
    raw_supports: tuple[IntArray, ...] | None = None
    bp_iterations: int | None = None  # Sum of serial BP sweeps in consumed runs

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
