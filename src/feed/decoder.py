"""A candidate generator followed by FEED, the free energy estimator for decoding."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from . import _core
from ._typing import BitArray
from .candidate_generators import CandidateGenerator, CandidatePool, EnsembleConfig
from .candidate_generators.ensemble import EnsembleGenerator, GeneratorName
from .config import FreeEnergyConfig
from .energy import binary_vector
from .free_energy import FreeEnergyEstimate, FreeEnergyEstimator
from .problem import DecodingProblem

if TYPE_CHECKING:
    import stim

    from .gpu.decoder import GpuEnsemble

Device = Literal["cpu", "gpu"]
_DEFAULT_GENERATOR: GeneratorName = "perturbed_bp"


@dataclass(frozen=True)
class DecodeResult:
    """One shot in problem coordinates. Bit k of logical_class is observables[k].

    candidates records the candidates before recombination. Those of a generator
    given by name are listed after the greedy descent, those of a custom
    generator as proposed.
    """

    correction: BitArray
    logical_class: int
    observables: BitArray
    candidates: CandidatePool
    estimate: FreeEnergyEstimate


class FEEDDecoder:
    """A candidate generator followed by FEED. Use one instance per calling thread.

    decode and predict_observables take one shot, decode_batch and
    predict_observables_batch many. With threads = N the CPU decodes with N threads:
    in a batch each takes shots of its own, and on a single shot up to four of them
    work together. This changes only the time.

    A generator given by name makes many short BP runs side by side and lets OSD
    search the failed ones. In perturbed_bp every run starts from the channel, with
    random factors on its weights. In hybrid the runs form chains with memory.
    relay_bp has the same chains, but OSD only if the first runs all fail. The
    settings are those of EnsembleConfig.of(name), or ensemble if it is given.

    generator also accepts any CandidateGenerator for the same checks and
    observables. Its settings are its own, so threads, votes_after_convergence
    and ensemble must keep their defaults. FEED always uses this decoder's
    free_energy settings. The greedy descent and the local entropy need a problem
    with DEM stabilizers (DecodingProblem.with_dem_stabilizers).

    device = "gpu" decodes on an NVIDIA GPU, with CuPy (docs/gpu.md). It takes the
    generators given by name. BP visits the checks in another order there, so
    single corrections can differ from those of the CPU. What is not on the GPU
    raises a ValueError: threads, a generator of your own, decode_detailed,
    generator and estimator.

    votes_after_convergence = V asks for more votes after a converged run, which
    costs time and can save failures. It sets the field of the same name in
    EnsembleConfig. By default (None) the code decides.
    """

    def __init__(
        self,
        problem: DecodingProblem,
        *,
        generator: GeneratorName | CandidateGenerator = _DEFAULT_GENERATOR,
        threads: int = 1,
        free_energy: FreeEnergyConfig | None = None,
        votes_after_convergence: int | None = None,
        ensemble: EnsembleConfig | None = None,
        device: Device = "cpu",
    ) -> None:
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        if device not in get_args(Device):
            raise ValueError("device must be 'cpu' or 'gpu'")
        if device == "gpu" and (threads != 1 or not isinstance(generator, str)):
            raise ValueError("threads and a generator of your own need device='cpu'")
        self.problem = problem
        self.config = free_energy or FreeEnergyConfig()
        self.device = device
        self._generator: CandidateGenerator | None = None
        self._estimator: FreeEnergyEstimator | None = None
        # Generation and FEED with self.config in one call, for a generator given by name.
        self._native: _core.Ensemble | GpuEnsemble | None = None
        if not isinstance(generator, str):
            if threads != 1 or votes_after_convergence is not None or ensemble is not None:
                raise ValueError(
                    "threads, votes_after_convergence and ensemble require a generator "
                    "given by name"
                )
            _require_same_matrices(problem, generator.problem)
            self._generator = generator
            return
        if generator not in get_args(GeneratorName):
            raise ValueError(
                "generator must be 'perturbed_bp', 'relay_bp', 'hybrid' or a CandidateGenerator"
            )
        if ensemble is not None and generator != "perturbed_bp" and not ensemble.chains:
            raise ValueError(
                f"ensemble has the settings of perturbed_bp: start from EnsembleConfig.{generator}()"
            )
        settings = ensemble or EnsembleConfig.of(generator)
        if votes_after_convergence is not None:
            if settings.votes_after_convergence not in (None, votes_after_convergence):
                raise ValueError("votes_after_convergence differs from the one in ensemble")
            settings = replace(settings, votes_after_convergence=votes_after_convergence)
        if device == "gpu":
            from .gpu.decoder import GpuEnsemble

            self._native = GpuEnsemble(problem, settings, self.config)
            return
        self._generator = own = EnsembleGenerator(problem, settings, self.config, threads)
        self._native = own._native

    @classmethod
    def from_dem(
        cls,
        dem: stim.DetectorErrorModel,
        *,
        generator: GeneratorName | CandidateGenerator = _DEFAULT_GENERATOR,
        threads: int = 1,
        free_energy: FreeEnergyConfig | None = None,
        votes_after_convergence: int | None = None,
        ensemble: EnsembleConfig | None = None,
        device: Device = "cpu",
    ) -> FEEDDecoder:
        """Merge equivalent Stim mechanisms and find the low-weight DEM stabilizers.

        Corrections index the resulting problem columns. Use predict_observables
        to obtain logical flips in the original DEM observable order.
        """
        return cls(
            DecodingProblem.from_dem(dem).with_dem_stabilizers(),
            generator=generator,
            threads=threads,
            free_energy=free_energy,
            votes_after_convergence=votes_after_convergence,
            ensemble=ensemble,
            device=device,
        )

    @property
    def generator(self) -> CandidateGenerator:
        """The candidate generator, which can be used alone."""
        if self._generator is None:
            raise ValueError("the candidates stay on the GPU; generator needs device='cpu'")
        return self._generator

    @property
    def estimator(self) -> FreeEnergyEstimator:
        """Reuse the estimator for this problem and its configured valley budgets."""
        if self.device == "gpu":
            raise ValueError("estimator needs device='cpu'")
        if self._estimator is None:
            self._estimator = FreeEnergyEstimator(self.problem, self.config)
        return self._estimator

    def decode(self, syndrome: ArrayLike) -> BitArray:
        """Map one binary syndrome of length num_checks to a correction of length num_mechanisms."""
        s = binary_vector(syndrome, self.problem.num_checks, "syndrome")
        if self._native is not None:
            # One call avoids copying the candidates through Python.
            return self._native.decode_batch(s[None])[0]
        return self.estimator.estimate(self.generator.generate(s), syndrome=s).correction

    def predict_observables(self, syndrome: ArrayLike) -> BitArray:
        """Return the predicted observable flips, one bit per observable in ascending order."""
        if self._native is not None:
            s = binary_vector(syndrome, self.problem.num_checks, "syndrome")
            return self._native.decode_batch(s[None], True)[0]
        return self.problem.observables_of(self.decode(syndrome))

    def decode_detailed(self, syndrome: ArrayLike) -> DecodeResult:
        """Expose the pool and class diagnostics. Needs device="cpu"."""
        if self.device == "gpu":
            raise ValueError("the candidates stay on the GPU; decode_detailed needs device='cpu'")
        s = binary_vector(syndrome, self.problem.num_checks, "syndrome")
        pool = self.generator.generate(s)
        estimate = self.estimator.estimate(pool, syndrome=s)
        return DecodeResult(
            estimate.correction,
            estimate.logical_class,
            self.problem.observables_of(estimate.correction),
            pool,
            estimate,
        )

    def decode_batch(self, syndromes: ArrayLike) -> BitArray:
        """Decode binary rows of shape (shots, num_checks).

        Return a uint8 array of shape (shots, num_mechanisms), one correction
        per row in input order. Each row gets the correction of decode.

        On problems whose BP would not fit into the shared cache otherwise, at
        most one thread per core is used. The decoder keeps the buffers of its
        threads for the next batch.
        """
        return self._decode_rows(syndromes, observables=False)

    def predict_observables_batch(self, syndromes: ArrayLike) -> BitArray:
        """Return the predicted observable flips, of shape (shots, num_observables).

        The same as decode_batch, but the corrections are not kept, which would
        take one byte per shot and mechanism.
        """
        return self._decode_rows(syndromes, observables=True)

    def _decode_rows(self, syndromes: ArrayLike, *, observables: bool) -> BitArray:
        ss = np.asarray(syndromes)
        if ss.ndim != 2 or ss.shape[1] != self.problem.num_checks:
            raise ValueError("expected a matrix with one column per detector")
        if not np.all((ss == 0) | (ss == 1)):
            raise ValueError("syndromes must be binary")
        if self._native is not None:
            return self._native.decode_batch(np.ascontiguousarray(ss, dtype=np.uint8), observables)
        width = self.problem.num_observables if observables else self.problem.num_mechanisms
        out = np.empty((len(ss), width), dtype=np.uint8)
        for i, s in enumerate(ss):
            out[i] = self.predict_observables(s) if observables else self.decode(s)
        return out


def _require_same_matrices(ours: DecodingProblem, theirs: DecodingProblem) -> None:
    """Candidates index mechanisms, so both problems need the same columns in the same order."""
    if ours is theirs:
        return
    for a, b in ((ours.checks, theirs.checks), (ours.observables, theirs.observables)):
        if a.shape != b.shape or (a != b).nnz:
            raise ValueError("the generator must use the checks and observables of the problem")
