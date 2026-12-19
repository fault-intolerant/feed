"""Estimate the local free energy of competing logical classes.

All energies are in units of the effective temperature T_eff of the paper.
The weight of mechanism j is w_j = log((1 - p_j) / p_j) = 1 / T_j, and the
energy of a configuration e is sum_j w_j e_j = E(e) / T_eff, which is
log[P(0) / P(e)] in nats. beta = 1 means T = T_eff.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from . import _core
from ._typing import BitArray, IntArray
from .candidate_generators import CandidatePool
from .config import FreeEnergyConfig
from .energy import binary_vector
from .problem import DecodingProblem


@dataclass(frozen=True)
class ClassEstimate:
    """The estimate for one logical class. Energies are in units of T_eff.

    In the paper, saddle_energy is E_l / T_eff, local_entropy S_l and
    local_free_energy F_l / T_eff, all for the low-lying configurations V_l.

    seed_energy is the lowest pooled energy before exploration. saddle_energy
    is the lowest energy found, with mechanism indices in saddle_support.
    states counts distinct configurations in the collection window, visited
    includes states outside it, and expansions counts search steps.
    local_entropy is log of the partition sum relative to saddle_energy.
    local_free_energy subtracts local_entropy / beta from saddle_energy.
    Both local quantities are None for energy-only decisions.
    """

    logical_class: int
    saddle_support: IntArray
    seed_energy: float
    saddle_energy: float
    local_entropy: float | None
    local_free_energy: float | None
    states: int
    visited: int
    expansions: int


@dataclass(frozen=True)
class FreeEnergyEstimate:
    """Winning correction and diagnostics from the local class search.

    candidate_count includes repetitions. distinct_candidates counts pooled
    words after descent and before recombination. recombination_children counts
    the new words it adds. classes lists the compared classes. A margin-gate exit
    sets settled_by_gate and leaves classes empty. local_free_energy is None when no
    local entropy was computed.
    """

    correction: BitArray
    logical_class: int
    local_free_energy: float | None
    classes: tuple[ClassEstimate, ...]
    candidate_count: int
    distinct_candidates: int
    recombination_children: int
    total_expansions: int
    deep_search: bool
    settled_by_gate: bool

    @property
    def saddle_point(self) -> BitArray:
        """Lowest-energy configuration found for the selected class."""
        return self.correction


class FreeEnergyEstimator:
    """FEED of the paper: choose a logical class among given candidates.

    The candidates are configurations with a common syndrome, from any generator.

    Use the problem's original channel to lower candidate energies. If the
    decision remains open, recombine candidates and explore local fluctuations
    in each competing class. Search budgets and energy windows truncate the sum.
    """

    def __init__(self, problem: DecodingProblem, config: FreeEnergyConfig | None = None) -> None:
        self.problem = problem
        self.config = config or FreeEnergyConfig()
        self._native = _core.FreeEnergyEstimator(problem.to_core(), self.config.to_core())

    def greedy_descent(self, configuration: ArrayLike) -> BitArray:
        """Greedy descent by the DEM stabilizers of the problem. Preserves D e and O e."""
        e = binary_vector(configuration, self.problem.num_mechanisms, "configuration")
        support, _, _, _ = self._native.estimate_supports([np.flatnonzero(e).astype(np.int32)])
        result = np.zeros_like(e)
        result[support] = 1
        return result

    def estimate(
        self, candidates: CandidatePool | ArrayLike, *, syndrome: ArrayLike | None = None
    ) -> FreeEnergyEstimate:
        """Score a CandidatePool, a single binary vector or a matrix of row vectors.

        Each vector has num_mechanisms entries. All must reproduce the same
        syndrome. Pass syndrome to check that it also matches the intended shot.
        """
        if isinstance(candidates, CandidatePool):
            return self.estimate_supports(candidates.supports, syndrome=syndrome)
        words = np.asarray(candidates)
        if words.ndim == 1:
            words = words[None, :]
        if words.ndim != 2 or words.shape[1] != self.problem.num_mechanisms:
            raise ValueError("expected a matrix with one column per fault mechanism")
        if not np.all((words == 0) | (words == 1)):
            raise ValueError("candidate configurations must be binary")
        return self.estimate_supports([np.flatnonzero(e) for e in words], syndrome=syndrome)

    def estimate_supports(
        self, supports: Sequence[ArrayLike], *, syndrome: ArrayLike | None = None
    ) -> FreeEnergyEstimate:
        """Score a nonempty sequence of supports, one per configuration.

        Each support lists distinct zero-based mechanism indices in any order.
        An empty support denotes the zero configuration. The native kernel
        checks that all supports share a syndrome. Duplicate configurations
        contribute once to the local partition sum.
        """
        if len(supports) == 0:
            raise ValueError("at least one candidate is required")
        n = self.problem.num_mechanisms
        columns = []
        for support in supports:
            a = np.asarray(support)
            if a.ndim != 1 or (
                a.size and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n)
            ):
                raise ValueError("each support must be a vector of mechanism indices in range")
            a = np.sort(a.astype(np.int32))
            if np.any(a[1:] == a[:-1]):
                raise ValueError("duplicate indices in a support")
            columns.append(a)
        if syndrome is not None:
            target = binary_vector(syndrome, self.problem.num_checks, "syndrome")
            if not np.array_equal(self.problem.syndrome_of(self._dense(columns[0])), target):
                raise ValueError("candidates do not reproduce the requested syndrome")
        support, score, _, report = self._native.estimate_supports(columns)
        correction = self._dense(support)
        with_entropy = report.valleys_ran and not self.config.valley_min
        classes = tuple(
            ClassEstimate(
                logical_class=self.problem.logical_class(self._dense(c.best_support)),
                saddle_support=c.best_support,
                seed_energy=c.seed_energy,
                saddle_energy=c.saddle_energy,
                local_entropy=c.log_z if with_entropy else None,
                local_free_energy=-c.score if with_entropy else None,
                states=c.states,
                visited=c.visited,
                expansions=c.expansions,
            )
            for c in report.classes
        )
        return FreeEnergyEstimate(
            correction,
            self.problem.logical_class(correction),
            -score if with_entropy else None,
            classes,
            report.candidates,
            report.pool_size,
            report.children,
            report.total_expansions,
            report.deep_search,
            report.settled_by_gate,
        )

    def _dense(self, support: IntArray) -> BitArray:
        e = np.zeros(self.problem.num_mechanisms, np.uint8)
        e[support] = 1
        return e
