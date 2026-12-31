"""Many BP runs side by side: the three candidate generators given by name."""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .. import _core
from ..config import FreeEnergyConfig, SearchSettings
from ..energy import binary_vector
from ..problem import DecodingProblem
from .base import CandidatePool
from .logical_errors import has_light_logical_error

GeneratorName = Literal["perturbed_bp", "relay_bp", "hybrid"]

_SEED = 20260724
# Runs with early_noise, run 0 included.
_EARLY_RUNS = 8
# With a logical error of so few faults, all early runs may converge into the same wrong class.
_LIGHT_LOGICAL_ERROR = 6


@dataclass(frozen=True)
class EnsembleConfig:
    """Settings of an EnsembleGenerator. The fields have the values for perturbed BP.

    A shot gets at most max_runs BP runs with check-serial min-sum updates. They
    run side by side in the lanes of SIMD instructions and are used in a fixed
    order, so the result does not depend on how many of them run at once.

    A run ends when it converges, after max_iterations, or once the number of
    violated checks has not fallen for patience iterations. No code needs an
    iteration number of its own. patience = 0 turns that rule off; with memory
    strengths the numbers of BP can then overflow after some 60 iterations.

    A run waits long_patience iterations instead of patience while the votes of
    the shot scatter, that is, while no class holds more than the share scatter
    of them. The searches then meet a new class nearly every time, and none of
    them is likely to be right, so that better input for the next ones is worth
    more iterations. Run r looks at the votes of the first r - 7 runs, so the
    first eight runs always have the normal patience; and since one class then
    holds every vote, a share scatter needs at least 1 / scatter votes.
    long_patience is twice the patience if None, and 0 turns the rule off;
    another value must not be below patience, and needs patience > 0.

    Each run multiplies the log-likelihood ratios of the channel by random
    factors: within 1 +- early_noise in the runs 1 to 7, which decide most
    shots and must not all find the same wrong class, and within 1 +- noise in
    the later ones. Run 0 has none.

    The three generators differ in where a run starts. In perturbed BP every
    run starts from the channel. With a gamma_interval each run has random
    memory strengths from it (run 0 has gamma0 everywhere), and run r continues
    from the posterior of run r - chains.

    A converged run gives its word and at least one vote for its class. What
    more it takes to stop depends on votes_after_convergence = V:
    - 0 (or 1): the first converged run ends the shot, unless another class has
      a vote or a word that costs less than gap more. In the votes below it
      counts as many as agree_votes or lone_votes ask for, whichever is larger.
    - V > 1: it has one vote, like any other run, and a class that a converged
      run has found needs V votes instead of lone_votes, and at least V where
      votes or agree_votes apply. More votes cost time and save failures, since
      several runs can converge into the same wrong class.
    - None: by the code, the number votes if a logical error of at most six
      faults is found, else 0. With such a light one the first converged run is
      wrong too often. The search for it takes a moment when the decoder is
      built, once for each problem.

    A failed run goes to OSD, which orders the columns by the posterior summed
    over the iterations of the run and gives one vote to the class of its
    cheapest word. OSD flips single columns among the single_ratio * checks
    likeliest free ones (None: all) and pairs among the pair_ratio * checks
    likeliest, and keeps the shortlist cheapest words. With search_every = k,
    every k-th failure starts one search, of the failed run with the fewest
    violated checks that has had none (0: no search, unless no run leaves a
    word).
    With search_after = K, OSD waits until the first K runs have all failed and
    then begins with these runs; a shot in which one of them converges has no
    OSD at all.

    The runs stop once the class of the cheapest word so far has enough votes:
    votes in general, agree_votes if no other class has a vote and every known
    word of another class costs at least gap more, and lone_votes if no word of
    another class is known. They also stop once the cheapest word has not
    changed for max(idle_runs, r) runs, where r is the number of runs used when
    it was found (idle_runs = 0: off).
    """

    max_runs: int = 256
    scaling: float = 0.9
    max_iterations: int = 100
    patience: int = 8
    long_patience: int | None = None
    scatter: float = 0.15
    noise: float = 0.15
    early_noise: float = 0.35
    gamma_interval: tuple[float, float] | None = None
    gamma0: float = 0.0
    chains: int = 0
    search_every: int = 1
    search_after: int = 0
    votes: int = 8
    agree_votes: int = 5
    lone_votes: int = 4
    gap: float = 10.0
    votes_after_convergence: int | None = None
    idle_runs: int = 64
    pair_ratio: float = 0.35
    single_ratio: float | None = 3.0
    shortlist: int = 12
    seed: int = 0

    @classmethod
    def perturbed_bp(cls) -> "EnsembleConfig":
        """Restarts from the channel with noise, and OSD on the failed runs."""
        return cls()

    @classmethod
    def relay_bp(cls) -> "EnsembleConfig":
        """Four chains of runs with memory. OSD only if the first four runs all fail."""
        return cls(noise=0.0, gamma_interval=(-0.2, 0.2), chains=4, search_after=4)

    @classmethod
    def hybrid(cls) -> "EnsembleConfig":
        """Four chains of runs with memory, and OSD on the failed runs."""
        return cls(noise=0.0, gamma_interval=(-0.2, 0.2), chains=4)

    @classmethod
    def of(cls, generator: GeneratorName) -> "EnsembleConfig":
        """The settings for a generator by its name."""
        return {"perturbed_bp": cls.perturbed_bp, "relay_bp": cls.relay_bp, "hybrid": cls.hybrid}[
            generator
        ]()

    def __post_init__(self) -> None:
        for name in (
            "max_runs",
            "max_iterations",
            "votes",
            "agree_votes",
            "lone_votes",
            "shortlist",
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value < 2**31:
                raise ValueError(f"{name} must be a positive 32-bit integer")
        for name in (
            "patience",
            "long_patience",
            "votes_after_convergence",
            "chains",
            "search_every",
            "search_after",
            "idle_runs",
            "seed",
        ):
            value = getattr(self, name)
            if name in ("long_patience", "votes_after_convergence") and value is None:
                continue
            if type(value) is not int or not 0 <= value < 2**31:
                raise ValueError(f"{name} must be a nonnegative 32-bit integer")
        if not 0 < self.scaling <= 1:
            raise ValueError("scaling must lie in (0, 1]")
        for name in ("noise", "early_noise"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must lie in [0, 1)")
        if not self.gap >= 0:
            raise ValueError("gap must be nonnegative")
        if not 0 <= self.pair_ratio < np.inf:
            raise ValueError("pair_ratio must be finite and nonnegative")
        if self.single_ratio is not None and not 0 <= self.single_ratio < np.inf:
            raise ValueError("single_ratio must be None or finite and nonnegative")
        if not 0 <= self.scatter <= 1:
            raise ValueError("scatter must lie in [0, 1]")
        if self.long_patience and not self.long_patience >= self.patience > 0:
            raise ValueError("long_patience must be at least patience, which must be positive")
        if self.gamma_interval is None:
            if self.chains:
                raise ValueError("chains require a gamma_interval")
        else:
            low, high = self.gamma_interval
            if not (np.isfinite([low, high, self.gamma0]).all() and low < high):
                raise ValueError("use finite gamma values and an increasing gamma_interval")

    def resolved(self, problem: DecodingProblem) -> "EnsembleConfig":
        """The same settings with numbers for long_patience and votes_after_convergence.

        Every implementation of the ensemble takes its numbers from here.
        """
        long_patience, votes = self.long_patience, self.votes_after_convergence
        if long_patience is None:
            long_patience = min(2 * self.patience, 2**31 - 1)
        if votes is None:
            votes = self.votes if has_light_logical_error(problem, _LIGHT_LOGICAL_ERROR) else 0
        return replace(self, long_patience=long_patience, votes_after_convergence=votes)

    def to_core(
        self, problem: DecodingProblem
    ) -> tuple[_core.SearchSettings, _core.EnsembleSettings]:
        """The native settings of OSD and of the runs, for this problem."""
        c, checks = self.resolved(problem), problem.num_checks
        search = SearchSettings(
            pair_columns=round(c.pair_ratio * checks),
            single_columns=None if c.single_ratio is None else round(c.single_ratio * checks),
            shortlist=c.shortlist,
        )
        settings = _core.EnsembleSettings(
            max_iterations=c.max_iterations,
            patience=c.patience,
            chains=c.chains,
            search_every=c.search_every,
            search_after=c.search_after,
            votes=c.votes,
            agree_votes=c.agree_votes,
            lone_votes=c.lone_votes,
            gap=c.gap,
            votes_after_convergence=c.votes_after_convergence,
            idle_runs=c.idle_runs,
            long_patience=c.long_patience,
            scatter=c.scatter,
        )
        return search.to_core(), settings

    def tables(self, problem: DecodingProblem) -> tuple[np.ndarray, np.ndarray | None]:
        """The log-likelihood ratios and memory strengths of every run, in single precision."""
        shape = (self.max_runs, problem.num_mechanisms)
        rng = np.random.default_rng([_SEED, self.seed])
        weights = np.tile(problem.weights, (self.max_runs, 1))
        if self.noise:
            weights[1:] *= rng.uniform(1 - self.noise, 1 + self.noise, shape)[1:]
        # random numbers of their own: early_noise changes nothing in the later runs
        early = weights[1:_EARLY_RUNS]
        factors = np.random.default_rng([_SEED, self.seed, 1]).uniform(-1, 1, early.shape)
        early[:] = problem.weights * (1 + self.early_noise * factors)
        if self.gamma_interval is None:
            return weights.astype(np.float32), None
        gammas = rng.uniform(*self.gamma_interval, shape)
        gammas[0] = self.gamma0
        return weights.astype(np.float32), gammas.astype(np.float32)


class EnsembleGenerator:
    """The candidates of an ensemble of BP runs. Do not share between threads.

    With several threads, up to four of them work on the shot. This changes only its time.
    """

    def __init__(
        self,
        problem: DecodingProblem,
        config: EnsembleConfig | None = None,
        free_energy: FreeEnergyConfig | None = None,
        threads: int = 1,
    ) -> None:
        self.problem = problem
        self.config = config or EnsembleConfig()
        # with a number for every setting that the problem decides
        self.resolved_config = c = self.config.resolved(problem)
        weights, gammas = c.tables(problem)
        search, settings = c.to_core(problem)
        self._native = _core.Ensemble(
            problem.to_core(),
            search,
            (free_energy or FreeEnergyConfig()).to_core(),
            settings,
            weights,
            gammas,
            scalings=np.full(c.max_runs, c.scaling, np.float32),
            threads=threads,
        )

    def generate(self, syndrome: ArrayLike) -> CandidatePool:
        """The words of the converged runs and of OSD, after the greedy descent, in run order."""
        s = binary_vector(syndrome, self.problem.num_checks, "syndrome")
        if not s.any():
            return CandidatePool((np.empty(0, np.int32),), 0, 0, bp_iterations=0)
        result = self._native.decode(s)
        return CandidatePool(
            tuple(word.support for word in self._native.words()),
            runs_used=result.runs_used,
            converged_runs=result.converged_runs,
            posterior_osd_calls=result.searches,
            bp_iterations=result.bp_iterations,
        )
