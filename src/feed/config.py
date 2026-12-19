"""Settings of BP, OSD and FEED."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from feed import _core
from feed._typing import FloatArray, IntArray


@dataclass(frozen=True)
class BPRunSettings:
    """One run of serial normalized min-sum BP.

    Attributes:
        scaling: factor applied to the check-to-column messages.
        max_iterations: iteration limit.
        seed: seed of the random column order; None updates the columns in their natural order.
        weight_noise: every weight log((1 - p) / p) is multiplied by exp(weight_noise * z) with z
            standard normal. Perturbed weights are only seen by BP, never by the OSD scores.
    """

    scaling: float
    max_iterations: int
    seed: int | None = None
    weight_noise: float = 0.0

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if self.weight_noise and self.seed is None:
            raise ValueError("weight_noise requires a seed")

    def schedule(self, num_columns: int) -> IntArray:
        """Return the serial BP column order, using the configured seed for restarts."""
        if self.seed is None:
            return np.arange(num_columns, dtype=np.int32)
        return np.random.default_rng(self.seed).permutation(num_columns).astype(np.int32)

    def perturbed(self, priors: FloatArray) -> FloatArray:
        """Convert the perturbed channel weights back to error probabilities."""
        if not self.weight_noise or self.seed is None:
            return priors
        z = np.random.default_rng(self.seed + 1).standard_normal(len(priors))
        weights = np.log((1 - priors) / priors)
        return np.asarray(1 / (1 + np.exp(weights * np.exp(self.weight_noise * z))))


@dataclass(frozen=True)
class SearchSettings:
    """Ordered-statistics search.

    Attributes:
        pair_columns: order 2 covers pairs among this many of the likeliest free columns; None means
            all of them. Orders 0 and 1 always cover every free column.
        shortlist: number of cheapest candidates that are lowered by the greedy descent and scored.
        degeneracy_score: add the estimated weight of equivalent errors to the score.
        two_step_moves: also descend by pairs of overlapping DEM stabilizers (twice the
            time, no significant gain measured).
        keep_raw_supports: diagnostics only; also record every shortlisted word before
            the greedy descent. Changes no result.
    """

    pair_columns: int | None = None
    shortlist: int = 12
    degeneracy_score: bool = True
    two_step_moves: bool = False
    keep_raw_supports: bool = False

    def to_core(self) -> _core.SearchSettings:
        """Convert these settings to their native representation."""
        return _core.SearchSettings(
            pair_columns=-1 if self.pair_columns is None else self.pair_columns,
            shortlist=self.shortlist,
            degeneracy_score=self.degeneracy_score,
            two_step_moves=self.two_step_moves,
            keep_raw_supports=self.keep_raw_supports,
        )


@dataclass(frozen=True)
class FreeEnergyConfig:
    """Controls the saddle-point search, recombination and local entropy sum.

    Windows and thresholds are in natural log-likelihood units, that is, in
    units of the paper's T_eff. With adaptive_valleys enabled, the 24/96/192
    expansion schedule uses strict class separation and beta = 1.
    Disable adaptive_valleys when specifying custom budgets or temperature.

    In the paper, margin_gate is Delta / T_eff and valley_cutoff is E_cut / T_eff.

    margin_gate permits an energy-only decision for a sufficiently large
    class gap or a lone class below lone_class_energy_limit. Set margin_gate
    to zero to disable both shortcuts. valley_cutoff filters classes by
    their excess energy. valley_expand_window and valley_collect_window
    limit which configurations are expanded and summed relative to the saddle-point
    energy of each class.
    valley_min ranks by minimum energy alone.
    """

    recombination_passes: int = 2
    recombination_within_class: bool = False
    recombination_parents: int = 36
    margin_gate: float = 7.5
    valley_cutoff: float | None = 10.0
    valley_expand_window: float = 4.2
    valley_collect_window: float = 6.5
    valley_max_expansions: int = 96
    valley_max_states: int = 4096
    beta: float = 1.0
    valley_min: bool = False
    lone_class_energy_limit: float | None = 36.0
    valley_max_seeds: int = 16
    adaptive_valleys: bool = True
    adaptive_gap: float = 5.3

    def __post_init__(self) -> None:
        if not self.adaptive_gap >= 0:
            raise ValueError("adaptive_gap must be nonnegative")
        if self.adaptive_valleys and (
            self.valley_max_expansions != 96
            or self.valley_max_states != 4096
            or self.valley_min
            or self.beta != 1
        ):
            raise ValueError(
                "adaptive_valleys requires valley_min=False, 96 expansions, 4096 states and beta=1"
            )
        if self.recombination_passes < 0:
            raise ValueError("recombination_passes must be non-negative")
        if self.recombination_parents < 2:
            raise ValueError("recombination_parents must be at least 2")
        if self.valley_max_expansions < 0:
            raise ValueError("valley_max_expansions must be non-negative")
        if self.valley_max_states < 1:
            raise ValueError("valley_max_states must be at least 1")
        if self.valley_max_seeds < 1:
            raise ValueError("valley_max_seeds must be at least 1")
        if not self.valley_min and not (0 < self.beta < float("inf")):
            raise ValueError(
                "beta must be positive and finite; use valley_min for zero temperature"
            )
        for name in (
            "margin_gate",
            "valley_cutoff",
            "valley_expand_window",
            "valley_collect_window",
            "lone_class_energy_limit",
        ):
            value = getattr(self, name)
            if name.startswith("valley_") and value is not None and value < 0:
                raise ValueError(f"{name} must be nonnegative")
            if value is not None and math.isnan(value):
                raise ValueError(f"{name} must not be NaN")

    def to_core(self) -> _core.FreeEnergySettings:
        """Convert these settings to their native representation."""
        return _core.FreeEnergySettings(
            recombination_passes=self.recombination_passes,
            recombination_within_class=self.recombination_within_class,
            recombination_parents=self.recombination_parents,
            margin_gate=self.margin_gate,
            valley_cutoff=math.inf if self.valley_cutoff is None else self.valley_cutoff,
            valley_expand_window=self.valley_expand_window,
            valley_collect_window=self.valley_collect_window,
            valley_max_expansions=self.valley_max_expansions,
            valley_max_states=self.valley_max_states,
            beta=self.beta,
            valley_min=self.valley_min,
            lone_class_energy_limit=(
                -math.inf if self.lone_class_energy_limit is None else self.lone_class_energy_limit
            ),
            valley_max_seeds=self.valley_max_seeds,
            adaptive_valleys=self.adaptive_valleys,
            adaptive_gap=self.adaptive_gap,
        )


FIRST_ITERATIONS = 25
RESTART_ITERATIONS = 15
FIRST_RUN = BPRunSettings(scaling=0.85, max_iterations=FIRST_ITERATIONS)
# (scaling, iterations, weight noise), cycled through by the restarts
RESTART_VARIANTS = (
    (0.7, RESTART_ITERATIONS, 0.1),
    (0.8, RESTART_ITERATIONS, 0.1),
    (0.8, RESTART_ITERATIONS, 0.2),
)
RESTART_SEED = 20000


def restart_runs(max_runs: int) -> tuple[BPRunSettings, ...]:
    """A plain first run followed by short, randomized and perturbed restarts."""
    if max_runs < 1:
        raise ValueError("max_runs must be at least 1")
    runs = [FIRST_RUN]
    for k in range(max_runs - 1):
        scaling, iterations, noise = RESTART_VARIANTS[k % len(RESTART_VARIANTS)]
        runs.append(BPRunSettings(scaling, iterations, RESTART_SEED + k, noise))
    return tuple(runs[:max_runs])
