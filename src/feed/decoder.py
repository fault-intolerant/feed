"""A candidate generator followed by FEED, the free energy estimator for decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._typing import BitArray
from .candidate_generators import (
    CandidateGenerator,
    CandidatePool,
    Hybrid,
    PerturbedBP,
    PerturbedBPConfig,
    RelayBP,
    RelayBPConfig,
)
from .config import FreeEnergyConfig
from .energy import binary_vector
from .free_energy import FreeEnergyEstimate, FreeEnergyEstimator
from .problem import DecodingProblem

if TYPE_CHECKING:
    import stim

GeneratorName = Literal["perturbed_bp", "relay_bp", "hybrid"]
Preset = Literal["feed", "fixed"]


@dataclass(frozen=True)
class DecodeResult:
    """One shot in problem coordinates. Bit k of logical_class is observables[k].

    candidates records the candidates before recombination. Those of OSD are listed
    after the greedy descent. Converged Relay-BP solutions and the candidates of a
    custom generator are listed as proposed. estimate is None only when the
    generator returns a converged hard decision directly (direct_bp).
    """

    correction: BitArray
    logical_class: int
    observables: BitArray
    candidates: CandidatePool
    estimate: FreeEnergyEstimate | None


class FEEDDecoder:
    """A candidate generator followed by FEED. Use one instance per calling thread.

    The default generator perturbed_bp gives the perturbed BP-FEED of the paper.
    It restarts serial BP with OSD. Its workers may run ahead, but their votes
    are consumed in restart order. relay_bp (Relay BP-FEED) collects converged
    words. hybrid (Hybrid-FEED) also uses failed legs to order OSD. These two
    selectors require workers=1 and accept a RelayBPConfig.

    generator also accepts any CandidateGenerator for the same checks and
    observables. Its settings are its own, so relay, perturbed, workers and
    votes_after_convergence must keep their defaults. FEED always uses this
    decoder's free_energy settings.

    The feed preset enables the six-vote exit for perturbed BP and uses
    adaptive valley budgets by default. The fixed preset disables that exit
    and requires fixed budgets. An explicit free_energy config sets the
    settings of FEED. The greedy descent and the local entropy need a problem with
    DEM stabilizers (DecodingProblem.with_dem_stabilizers).

    votes_after_convergence = V > 0 (perturbed_bp only; off by default):
    no converged run returns directly. OSD also runs on its posterior, its
    lowered hard decision joins the candidates, and it votes like any other
    run. If the first run converges, the runs stop once the class of the best
    word has V votes instead of the configured votes; otherwise votes applies.
    """

    def __init__(
        self,
        problem: DecodingProblem,
        *,
        generator: GeneratorName | CandidateGenerator = "perturbed_bp",
        preset: Preset = "feed",
        relay: RelayBPConfig | None = None,
        perturbed: PerturbedBPConfig | None = None,
        workers: int = 1,
        free_energy: FreeEnergyConfig | None = None,
        votes_after_convergence: int = 0,
    ) -> None:
        if preset not in ("feed", "fixed"):
            raise ValueError("preset must be 'feed' or 'fixed'")
        if workers < 1:
            raise ValueError("workers must be positive")
        self.problem = problem
        self.preset = preset
        self.config = free_energy or FreeEnergyConfig(adaptive_valleys=preset == "feed")
        if preset == "fixed" and self.config.adaptive_valleys:
            raise ValueError("fixed preset requires fixed valley budgets")
        self.generator: CandidateGenerator
        self._estimator: FreeEnergyEstimator | None = None
        # Set if the generator runs FEED natively with self.config.
        self._fused: PerturbedBP | None = None
        if not isinstance(generator, str):
            if relay is not None or perturbed is not None or votes_after_convergence:
                raise ValueError("relay and perturbed settings require a generator given by name")
            if workers != 1:
                raise ValueError("workers requires a generator given by name")
            _require_same_matrices(problem, generator.problem)
            self.generator = generator
            return
        if generator == "perturbed_bp":
            if relay is not None:
                raise ValueError("relay settings require generator='relay_bp' or 'hybrid'")
            self._fused = self.generator = PerturbedBP(
                problem,
                config=perturbed,
                unanimous_stop=6 if preset == "feed" else None,
                workers=workers,
                free_energy=self.config,
                votes_after_convergence=votes_after_convergence,
            )
        elif generator in ("relay_bp", "hybrid"):
            if perturbed is not None or votes_after_convergence:
                raise ValueError("perturbed settings require generator='perturbed_bp'")
            if workers != 1:
                raise ValueError("Relay-BP currently uses a single worker")
            # A positive posterior_osd makes relay_bp the hybrid generator too.
            hybrid = generator == "hybrid" or (relay is not None and relay.posterior_osd > 0)
            self.generator = Hybrid(problem, relay) if hybrid else RelayBP(problem, relay)
        else:
            raise ValueError(
                "generator must be 'perturbed_bp', 'relay_bp', 'hybrid' or a CandidateGenerator"
            )

    @classmethod
    def from_dem(
        cls,
        dem: stim.DetectorErrorModel,
        *,
        generator: GeneratorName | CandidateGenerator = "perturbed_bp",
        preset: Preset = "feed",
        relay: RelayBPConfig | None = None,
        perturbed: PerturbedBPConfig | None = None,
        workers: int = 1,
        free_energy: FreeEnergyConfig | None = None,
        votes_after_convergence: int = 0,
    ) -> FEEDDecoder:
        """Merge equivalent Stim mechanisms and find the low-weight DEM stabilizers.

        Corrections index the resulting problem columns. Use predict_observables
        to obtain logical flips in the original DEM observable order.
        """
        problem = DecodingProblem.from_dem(dem).with_dem_stabilizers()
        return cls(
            problem,
            generator=generator,
            preset=preset,
            relay=relay,
            perturbed=perturbed,
            workers=workers,
            free_energy=free_energy,
            votes_after_convergence=votes_after_convergence,
        )

    @property
    def estimator(self) -> FreeEnergyEstimator:
        """Reuse the estimator for this problem and its configured valley budgets."""
        if self._estimator is None:
            self._estimator = FreeEnergyEstimator(self.problem, self.config)
        return self._estimator

    def decode(self, syndrome: ArrayLike) -> BitArray:
        """Map one binary syndrome of length num_checks to a correction of length num_mechanisms."""
        s = binary_vector(syndrome, self.problem.num_checks, "syndrome")
        if self._fused is not None and self.generator is self._fused:
            # Fused execution avoids copying OSD shortlists through Python.
            return self._fused._native.decode(s).correction
        return self._choose(s)[0]

    def predict_observables(self, syndrome: ArrayLike) -> BitArray:
        """Return the predicted observable flips, one bit per observable in ascending order."""
        return self.problem.observables_of(self.decode(syndrome))

    def decode_detailed(self, syndrome: ArrayLike) -> DecodeResult:
        """Expose the pool and class diagnostics. A direct BP decision skips FEED."""
        s = binary_vector(syndrome, self.problem.num_checks, "syndrome")
        correction, pool, estimate = self._choose(s)
        return DecodeResult(
            correction,
            self.problem.logical_class(correction),
            self.problem.observables_of(correction),
            pool,
            estimate,
        )

    def _choose(self, s: BitArray) -> tuple[BitArray, CandidatePool, FreeEnergyEstimate | None]:
        """Generate candidates, then return a direct BP decision or run FEED on them."""
        pool = self.generator.generate(s)
        if pool.direct_bp:
            return pool.dense(self.problem.num_mechanisms)[0], pool, None
        estimate = self.estimator.estimate(pool, syndrome=s)
        return estimate.correction, pool, estimate

    def decode_batch(self, syndromes: ArrayLike) -> BitArray:
        """Decode binary rows of shape (shots, num_checks) in input order.

        Return a uint8 array of shape (shots, num_mechanisms). Each row is
        decoded independently. The workers setting applies within a shot.
        """
        ss = np.asarray(syndromes)
        if ss.ndim != 2 or ss.shape[1] != self.problem.num_checks:
            raise ValueError("expected a matrix with one column per detector")
        out = np.empty((len(ss), self.problem.num_mechanisms), dtype=np.uint8)
        for i, s in enumerate(ss):
            out[i] = self.decode(s)
        return out


def _require_same_matrices(ours: DecodingProblem, theirs: DecodingProblem) -> None:
    """Candidates index mechanisms, so both problems need the same columns in the same order."""
    if ours is theirs:
        return
    for a, b in ((ours.checks, theirs.checks), (ours.observables, theirs.observables)):
        if a.shape != b.shape or (a != b).nnz:
            raise ValueError("the generator must use the checks and observables of the problem")
