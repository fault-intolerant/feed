"""Perturbed BP: BP-OSD restarted with perturbed priors, the generator of perturbed BP-FEED."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from .. import _core
from ..config import (
    FIRST_ITERATIONS,
    RESTART_ITERATIONS,
    FreeEnergyConfig,
    SearchSettings,
    restart_runs,
)
from ..energy import binary_vector
from ..problem import DecodingProblem
from .base import CandidatePool


@dataclass(frozen=True)
class PerturbedBPConfig:
    """Settings of the perturbed BP generator.

    max_runs, shortlist and votes are R, M and v in the paper. At most max_runs
    BP-OSD runs are made, each unsuccessful run adds its shortlist cheapest OSD
    candidates, and the runs stop once votes of them agree with the cheapest
    candidate so far on its class. See PerturbedBP for the other stopping rules.

    first_iterations limits the first BP run. restart_iterations applies to
    each subsequent run. The OSD ordering vector starts at zero for each run
    and updates as h = L + llr_decay * h after each sweep with posterior L.
    The default sums all signed posteriors. Zero selects the final posterior.
    The original channel still determines the energy.
    """

    first_iterations: int = FIRST_ITERATIONS
    restart_iterations: int = RESTART_ITERATIONS
    llr_decay: float = 1.0
    max_runs: int = 32
    shortlist: int = 12
    votes: int = 8

    def __post_init__(self) -> None:
        for name in ("first_iterations", "restart_iterations", "max_runs", "shortlist", "votes"):
            v = getattr(self, name)
            if type(v) is not int or not 1 <= v < 2**31:
                raise ValueError(f"{name} must be a positive 32-bit integer")
        if not 0 <= self.llr_decay <= 1:
            raise ValueError("llr_decay must be in [0, 1]")


class PerturbedBP:
    """Propose candidates by BP-OSD runs with perturbed priors.

    A converged BP run returns its hard decision. Otherwise each run votes for
    the class of its cheapest candidate after the greedy descent. Stop at
    max_runs or once the class of the cheapest candidate so far has enough
    votes. The optional unanimous check applies once, after unanimous_stop
    runs: all must agree and, by default, the lowest energy must have occurred
    at least twice. Votes limit the work. FEED scores the pooled shortlists
    separately.

    votes, max_runs and shortlist override the fields of config if given.

    Further options, all off by default:
    search_after_convergence keeps going after a converged run: OSD also runs
    on its posterior and its hard decision joins that run's shortlist.
    votes_after_convergence = V > 0 implies it; if the first run converges,
    the runs stop once the class of the best word has V votes instead of
    votes. With votes above max_runs and search_after_convergence, every
    shot uses all max_runs runs. keep_raw_candidates also returns every
    shortlisted word before the greedy descent (CandidatePool.raw_supports).
    """

    def __init__(
        self,
        problem: DecodingProblem,
        *,
        config: PerturbedBPConfig | None = None,
        votes: int | None = None,
        max_runs: int | None = None,
        shortlist: int | None = None,
        pair_columns: int = 60,
        unanimous_stop: int | None = 6,
        require_repeated_minimum: bool = True,
        workers: int = 1,
        free_energy: FreeEnergyConfig | None = None,
        search_after_convergence: bool = False,
        votes_after_convergence: int = 0,
        keep_raw_candidates: bool = False,
    ) -> None:
        if unanimous_stop is not None and unanimous_stop < 1:
            raise ValueError("unanimous_stop must be positive or None")
        if type(votes_after_convergence) is not int or not 0 <= votes_after_convergence < 2**31:
            raise ValueError("votes_after_convergence must be a nonnegative integer (0: off)")
        for name, flag in (
            ("search_after_convergence", search_after_convergence),
            ("keep_raw_candidates", keep_raw_candidates),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be a boolean")
        self.keep_raw_candidates = keep_raw_candidates
        if pair_columns < 0:
            raise ValueError("pair_columns must be nonnegative")
        self.problem = problem
        given = {"votes": votes, "max_runs": max_runs, "shortlist": shortlist}
        self.config = replace(
            config or PerturbedBPConfig(), **{k: v for k, v in given.items() if v is not None}
        )
        search = SearchSettings(
            pair_columns=pair_columns,
            shortlist=self.config.shortlist,
            degeneracy_score=False,
            keep_raw_supports=keep_raw_candidates,
        )
        self._native = _core.PerturbedBP(
            problem.to_core(),
            search.to_core(),
            [
                _core.BpRun(
                    r.scaling,
                    self.config.first_iterations if i == 0 else self.config.restart_iterations,
                    r.schedule(problem.num_mechanisms),
                    r.perturbed(problem.priors),
                    self.config.llr_decay,
                )
                for i, r in enumerate(restart_runs(self.config.max_runs))
            ],
            self.config.votes,
            workers,
            estimator=free_energy.to_core() if free_energy else None,
            search_after_convergence=search_after_convergence,
            votes_after_convergence=votes_after_convergence,
            unanimous_stop=unanimous_stop or 0,
            unanimous_require_repeat=require_repeated_minimum,
        )

    def generate(self, syndrome: ArrayLike) -> CandidatePool:
        """Return the converged word or the OSD shortlists after the greedy descent, in run order.

        A direct BP decision replaces earlier shortlists and sets direct_bp.
        Otherwise the estimator merges repeated configurations across runs.
        """
        s = binary_vector(syndrome, self.problem.num_checks, "syndrome")
        r = self._native.decode(s, keep_shortlists=True, estimate=False)
        # A converged run takes precedence over the OSD shortlists of earlier runs.
        supports = (
            (np.flatnonzero(r.correction).astype(np.int32),)
            if r.bp_converged
            else tuple(word.support for word in r.shortlists)
        )
        raw = None
        if self.keep_raw_candidates:
            raw = (
                supports
                if r.bp_converged
                else tuple(word.raw_support for word in r.shortlists)
            )
        return CandidatePool(
            supports,
            r.runs_used,
            r.converged_runs,
            direct_bp=r.bp_converged,
            bp_iterations=r.bp_iterations,
            raw_supports=raw,
        )
