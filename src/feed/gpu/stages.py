"""The contract between the BP stage, the OSD stage, the estimator and the decoder (ensemble.py).

A lane is one BP run of one shot. Both stages take many lanes at once and treat each on its
own: the result of a lane must not depend on the other lanes of the call. One shot with several
runs (latency) and many shots with one run each (throughput) are the same call.

Arrays marked (device) belong to the array module `xp` of the stage that made them, numpy or
cupy; the others are numpy. The decoder moves arrays between stages with different `xp`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class UnsupportedProblem(ValueError):
    """A GPU stage has no room for this problem. The CPU stages take every problem."""


@dataclass
class BPBatch:
    """Results of L lanes. A lane converged if its hard decision has the syndrome of its shot."""

    converged: np.ndarray  # bool [L]
    iterations: np.ndarray  # int32 [L]
    label: np.ndarray  # uint64 [L], observables flipped by the hard decision
    hard: Any  # (device) uint32 [L, words], see arrays.pack_bits
    reliability: Any  # (device) float32 [L, n], the signed sum of posterior LLRs


@dataclass
class OSDBatch:
    """The candidates of L lanes after the greedy descent, in the order of the CPU shortlist.

    Entries past count[i], and columns past length[i, j], are undefined. supports are sorted.
    count is 0 if no error has the syndrome.
    """

    count: np.ndarray  # int32 [L]
    cost: np.ndarray  # int64 [L, K], in units of 2**-20
    label: np.ndarray  # uint64 [L, K]
    length: np.ndarray  # int32 [L, K]
    support: np.ndarray  # int32 [L, K, any width]
    hash: np.ndarray  # uint64 [L, K], XOR of ProblemArrays.key over the support


@dataclass
class WordBatch:
    """The candidates of S shots, repeats included, for the estimator. Words start[s] to start[s + 1] - 1
    belong to shot s, in the order of their slots: by run, then as in OSDBatch. Each shot has one."""

    start: np.ndarray  # int64 [S + 1]
    cost: np.ndarray  # int64 [W]
    label: np.ndarray  # uint64 [W]
    hash: np.ndarray  # uint64 [W]
    supports: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    """Word indices [K] to supports int32 [K, any width], undefined past the lengths int32 [K]."""
    on_gpu: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    """If the OSD stage left them there: word indices to the addresses of the supports, uint64 [K], and lengths."""


@dataclass
class EstimateBatch:
    label: np.ndarray  # uint64 [S], the class that FEED decides for
    explored: np.ndarray  # bool [S], beyond the margin gate
    supports: list[np.ndarray] | None = None  # sorted columns of its best word, if asked for


class EstimatorStage(Protocol):
    def run(self, words: WordBatch, *, corrections: bool = False) -> EstimateBatch:
        """FEED (margin gate, recombination, local entropy) for each shot. All words are local minima of
        the greedy descent, as those of an OSDBatch."""
        ...


def asnumpy(array: Any) -> np.ndarray:
    """A host copy of a numpy or cupy array."""
    return array if isinstance(array, np.ndarray) else array.get()
