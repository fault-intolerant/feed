"""Collect converged Relay-BP configurations before energy-based selection."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from .. import _core
from .._typing import BitArray, IntArray
from ..config import SearchSettings
from ..energy import binary_vector
from ..osd import OSDSearch
from ..problem import DecodingProblem
from .base import CandidatePool
from .perturbed_bp import PerturbedBP

_ORDERINGS = {"final": 0, "min": 1, "sum": 2, "best": 3, "blend": 4}


@dataclass(frozen=True)
class RelayBPConfig:
    """Each trajectory starts with one uniform leg and up to num_sets random legs.

    stop_nconv counts convergences, including duplicates, within one trajectory.
    competitive_nconv raises the target when more than one logical class has
    appeared by stop_nconv. posterior_osd selects up to this many failed
    legs per trajectory for OSD-2. The default "auto" extends five to ten
    for native, unprojected Relay-BP. Other initial targets, projections and
    upstream calls default to fixed stopping. Pass None for a fixed target.
    ordering changes the within-leg LLR statistic used for OSD, never FEED energies.
    Set carry_posterior=False for the independent memory-BP control.
    The native backend keeps every distinct solution. The optional upstream
    backend exposes only one best solution per trajectory.
    """

    trajectories: int = 1
    seed: int = 0
    gamma0: float = 0.125
    gamma_interval: tuple[float, float] = (-0.24, 0.66)
    pre_iter: int = 80
    set_max_iter: int = 60
    num_sets: int = 300
    stop_nconv: int = 5
    fallback: Literal["osd1", "perturbed_bp", "raise"] = "osd1"
    alpha: float = 0.9
    backend: Literal["native", "upstream"] = "native"
    competitive_nconv: int | None | Literal["auto"] = "auto"
    posterior_osd: int = 0
    ordering: Literal["final", "min", "sum", "best", "blend"] = "final"
    carry_posterior: bool = True

    @classmethod
    def reliability(cls) -> "RelayBPConfig":
        """Four short legs, each contributing a solution or a time-summed OSD ordering."""
        return cls(
            pre_iter=10, set_max_iter=10, num_sets=3, stop_nconv=4, posterior_osd=4, ordering="sum"
        )

    @classmethod
    def projected(cls) -> "RelayBPConfig":
        """Short native Relay-BP trajectory plus at most four posterior-guided OSD-2 searches."""
        return cls(
            num_sets=12,
            pre_iter=40,
            set_max_iter=24,
            stop_nconv=3,
            competitive_nconv=10,
            posterior_osd=4,
        )

    @classmethod
    def upstream_reference(cls) -> "RelayBPConfig":
        """Five independent trajectories of the relay-bp 0.2.2 package."""
        return cls(backend="upstream", trajectories=5, num_sets=60, stop_nconv=2, alpha=1.0)

    def __post_init__(self) -> None:
        for name in ("trajectories", "pre_iter", "set_max_iter", "num_sets", "stop_nconv"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value < 2**31 - 1:
                raise ValueError(f"{name} must be a positive 32-bit integer")
        if not isinstance(self.seed, int) or self.seed < 0 or self.seed + self.trajectories > 2**64:
            raise ValueError("trajectory seeds must fit unsigned 64-bit integers")
        lo, hi = self.gamma_interval
        if not np.isfinite([lo, hi, hi - lo, self.gamma0]).all() or lo >= hi:
            raise ValueError("use finite gamma values and an increasing gamma_interval")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must lie in (0, 1]")
        if self.fallback not in ("osd1", "perturbed_bp", "raise"):
            raise ValueError("unknown Relay-BP fallback")
        if self.competitive_nconv == "auto":
            # Resolve once so diagnostics and serialized configurations record the actual budget.
            adaptive = self.backend == "native" and self.stop_nconv == 5 and not self.posterior_osd
            object.__setattr__(self, "competitive_nconv", 10 if adaptive else None)
        if self.competitive_nconv is not None and (
            type(self.competitive_nconv) is not int
            or not self.stop_nconv < self.competitive_nconv < 2**31
        ):
            raise ValueError("competitive_nconv must exceed stop_nconv")
        if type(self.posterior_osd) is not int or not 0 <= self.posterior_osd < 2**31:
            raise ValueError("posterior_osd must be a nonnegative integer")
        if not isinstance(self.carry_posterior, bool):
            raise ValueError("carry_posterior must be a boolean")
        if not self.carry_posterior and self.backend != "native":
            raise ValueError("disabling posterior transfer requires the native backend")
        if self.ordering not in _ORDERINGS:
            raise ValueError("unknown Relay-BP reliability ordering")
        if self.ordering != "final" and not self.posterior_osd:
            raise ValueError("trajectory ordering requires posterior_osd > 0")
        if self.backend == "upstream" and (
            self.competitive_nconv is not None or self.posterior_osd
        ):
            raise ValueError("leg-level options require the native backend")
        if self.backend not in ("native", "upstream"):
            raise ValueError("unknown Relay-BP backend")


class RelayBP:
    """Generate a deterministic pool for each syndrome. Do not share between threads."""

    def __init__(self, problem: DecodingProblem, config: RelayBPConfig | None = None) -> None:
        self.problem = problem
        self.config = config or RelayBPConfig()
        self._native: _core.RelayBP | None = None
        self._osd: OSDSearch | None = None
        self._projection = None
        if self.config.posterior_osd:
            settings = SearchSettings(pair_columns=60, shortlist=12, degeneracy_score=False)
            self._projection = _core.OsdSearch(problem.to_core(), settings.to_core())
        self._perturbed: PerturbedBP | None = None
        if self.config.backend == "native":
            self._native = _core.RelayBP(problem.to_core())
        else:
            try:
                from relay_bp import RelayDecoderF64
            except ImportError as exc:
                raise ImportError('The upstream reference requires pip install ".[relay]"') from exc
            self._solver = RelayDecoderF64
            self._checks = csr_matrix(problem.checks)

    def _reference(self, s: BitArray, seed: int) -> tuple[list[IntArray], int]:
        cfg = self.config
        solver = self._solver(
            self._checks,
            error_priors=self.problem.priors,
            seed=seed,
            pre_iter=cfg.pre_iter,
            set_max_iter=cfg.set_max_iter,
            num_sets=cfg.num_sets,
            gamma0=cfg.gamma0,
            gamma_dist_interval=cfg.gamma_interval,
            stop_nconv=cfg.stop_nconv,
            alpha=None if cfg.alpha == 1 else cfg.alpha,
            logging=False,
        )
        result = solver.decode_detailed(s)
        if not result.success:
            return [], int(result.iterations)
        word = binary_vector(result.decoding, self.problem.num_mechanisms, "Relay-BP candidate")
        return [np.flatnonzero(word).astype(np.int32)], int(result.iterations)

    def _rescue(self, s: BitArray) -> tuple[IntArray, ...]:
        if self.config.fallback == "raise":
            raise RuntimeError("No Relay-BP trajectory converged")
        if self.config.fallback == "perturbed_bp":
            if self._perturbed is None:
                self._perturbed = PerturbedBP(self.problem)
            return self._perturbed.generate(s).supports
        if self._osd is None:
            self._osd = OSDSearch(
                self.problem, SearchSettings(pair_columns=0, shortlist=1, degeneracy_score=False)
            )
        word = self._osd.search(s, self.problem.weights).word
        if not np.array_equal(self.problem.syndrome_of(word), s):
            raise RuntimeError("OSD fallback returned the wrong syndrome")
        return (np.flatnonzero(word).astype(np.int32),)

    def generate(self, syndrome: ArrayLike) -> CandidatePool:
        """Return raw solutions followed by any distinct OSD projections.

        Each trajectory starts with a fresh seed derived from the configuration.
        If the combined pool is empty, use the configured fallback or raise
        RuntimeError for fallback="raise". A zero syndrome returns the zero
        configuration without running a trajectory.
        """
        p, cfg = self.problem, self.config
        s = binary_vector(syndrome, p.num_checks, "syndrome")
        if not s.any():
            return CandidatePool(
                (np.empty(0, np.int32),),
                0,
                0,
                relay_legs=0,
                relay_convergences=0,
                relay_iterations=0,
                relay_unique=0,
            )
        # The estimator receives only complete, distinct words. Preserve first-hit order.
        unique: dict[bytes, IntArray] = {}
        successful = legs = convergences = iterations = extended = calls = 0
        projected: dict[bytes, IntArray] = {}
        for run in range(cfg.trajectories):
            seed = cfg.seed + run
            if self._native is not None:
                result = self._native.generate(
                    s,
                    seed,
                    cfg.gamma0,
                    *cfg.gamma_interval,
                    cfg.alpha,
                    cfg.pre_iter,
                    cfg.set_max_iter,
                    cfg.num_sets,
                    cfg.stop_nconv,
                    competitive_nconv=int(cfg.competitive_nconv or 0),
                    posterior_osd=cfg.posterior_osd,
                    ordering=_ORDERINGS[cfg.ordering],
                    carry_posterior=cfg.carry_posterior,
                )
                extended += int(result.extended)
                if self._projection is not None:
                    for posterior in result.posteriors:
                        calls += 1
                        for word in self._projection.search_shortlist(s, posterior):
                            support = word.support
                            projected.setdefault(support.tobytes(), support)
                supports = result.supports
                iterations += result.iterations
                legs += result.legs
                convergences += len(supports)
            else:
                supports, used = self._reference(s, seed)
                iterations += used
            successful += int(bool(supports))
            for support in supports:
                key = support.tobytes()
                if key in unique:
                    continue
                e = np.zeros(p.num_mechanisms, np.uint8)
                e[support] = 1
                if not np.array_equal(p.syndrome_of(e), s):
                    raise RuntimeError("Relay-BP returned a candidate with the wrong syndrome")
                unique[key] = support
        # Raw solutions precede projected ones regardless of trajectory order.
        raw_count = len(unique)
        for key, support in projected.items():
            unique.setdefault(key, support)
        return CandidatePool(
            tuple(unique.values()) if unique else self._rescue(s),
            cfg.trajectories,
            successful,
            fallback_used=not unique,
            relay_legs=legs if self._native is not None else None,
            relay_convergences=convergences if self._native is not None else None,
            relay_iterations=iterations,
            relay_unique=raw_count,
            relay_extended=extended,
            posterior_osd_calls=calls,
        )


class Hybrid(RelayBP):
    """A few short Relay-BP legs, then OSD-2 on the legs that do not converge."""

    def __init__(self, problem: DecodingProblem, config: RelayBPConfig | None = None) -> None:
        settings = config or RelayBPConfig.reliability()
        if not settings.posterior_osd:
            raise ValueError("the hybrid generator requires posterior_osd > 0")
        super().__init__(problem, settings)
