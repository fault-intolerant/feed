"""The words of shots that each have weights of their own, as from a noise model that depends on the shot:
feed._core.Ensemble.candidates on a GPU. The runs, the searches and the rules that stop a shot are those of the decoder
(ensemble.py), but its words are the result, without the free energy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cupy as cp
import numpy as np

from feed import DecodingProblem, EnsembleConfig

from .arrays import COST_UNIT
from .decoder import _clear_errors
from .ensemble import _Ballots, _rows_of_shot
from .ensemble_bp import GpuEnsembleBP
from .ensemble_stages import EnsemblePlan
from .osd import COST_LIMIT, GpuOSD, _addresses, _pinned

_costs = cp.ElementwiseKernel("float32 weight, float64 unit", "int32 cost", "cost = (int)floor(weight * unit + 0.5)",
                              "costs_of_weights")


@dataclass
class Candidates:
    """Of S shots. Shot s has the words start[s] to start[s + 1] - 1, in the order in which its runs found them, and the
    classes class_start[s] to class_start[s + 1] - 1. Word w has the columns columns[offset[w] : offset[w] + length[w]],
    sorted."""

    start: np.ndarray  # int64 [S + 1]
    offset: np.ndarray  # int64 [W]
    length: np.ndarray  # int32 [W]
    columns: np.ndarray  # uint16 or int32
    class_start: np.ndarray  # int64 [S + 1]
    label: np.ndarray  # uint64 [C], see arrays.observable_labels
    votes: np.ndarray  # int64 [C]


class GpuCandidates:
    """factors: float32 [table, n]. Run r of a shot multiplies its weights by factors[first_run + r]. The priors of the
    problem are not used. most: the most shots at once. bp: options of GpuEnsembleBP. Not thread-safe; use one object per
    thread."""

    def __init__(self, problem: DecodingProblem, config: EnsembleConfig, factors: np.ndarray, *, most: int = 512,
                 bp: dict[str, Any] | None = None) -> None:
        if config.gamma_interval is not None:
            raise ValueError("weights of the shots need runs without memory strengths")
        self.most = most
        with _clear_errors():
            self._make(problem, config, np.ascontiguousarray(factors, np.float32), bp or {})

    def _make(self, problem: DecodingProblem, config: EnsembleConfig, factors: np.ndarray, bp: dict[str, Any]) -> None:
        self.plan = plan = EnsemblePlan(problem, config, factors)
        most, self._table = self.most, len(factors)
        self._bp = GpuEnsembleBP(plan, **{"launches": 1, **bp})
        self._osd = GpuOSD(plan.touched, pair_columns=plan.pair_columns, single_columns=plan.single_columns,
                           shortlist=plan.config.shortlist, own_costs=True)
        self._ballots = _Ballots(plan, most)
        kept, lanes = _rows_of_shot(plan.config)
        self._lanes, self._rows = most * lanes, most * (kept + lanes)
        self._host = _pinned((most, problem.num_mechanisms), np.float32)
        self._stream, self._over = cp.cuda.Stream(), cp.cuda.Event(block=True, disable_timing=True)
        cp.cuda.get_current_stream().synchronize()  # other streams use the tables
        self._checks = np.concatenate([np.arange(0), *(np.arange(*part) for part in plan.parts)])

    def run(self, syndromes: np.ndarray, weights: np.ndarray, first_run: np.ndarray) -> Candidates:
        """syndromes: uint8 [S, m]. weights: log((1 - p) / p) of every column, float32 [S, n], in [0, 64). first_run:
        int [S]. Raises ValueError if no error has one of the syndromes."""
        p, shots = self.plan.problem, len(syndromes)
        if syndromes.shape != (shots, p.num_checks) or weights.shape != (shots, p.num_mechanisms):
            raise ValueError("a shot needs one entry per check and one weight per column")
        if not 0 < shots <= self.most:
            raise ValueError("no shots, or too many at once")
        if first_run.min() < 0 or first_run.max() + self.plan.config.max_runs > self._table:
            raise ValueError("the runs of a shot must be in the table")
        if not (weights.min() >= 0 and weights.max() < COST_LIMIT / COST_UNIT):  # also NaN
            raise ValueError("weights must not be negative, and below 64")
        if len(self._checks) < p.num_checks:
            if np.delete(syndromes, self._checks, axis=1).any():
                raise ValueError("no error has this syndrome")
            syndromes = syndromes[:, self._checks]
        with _clear_errors(), self._stream:
            try:
                return self._run(syndromes, weights, first_run)
            except BaseException:
                self._stream.synchronize()  # before the arrays are used again
                self._bp.restart()
                self._osd.release()
                raise

    def _run(self, syndromes: np.ndarray, weights: np.ndarray, first_run: np.ndarray) -> Candidates:
        bp, osd, ballots, shots = self._bp, self._osd, self._ballots, np.arange(len(syndromes))
        self._host[: len(shots)] = weights
        given = cp.empty(weights.shape, np.float32)
        given.data.copy_from_host_async(self._host.ctypes.data, given.nbytes)
        whole = cp.asarray(syndromes)
        reduced, of_slots, costs = bp.reduce(whole), bp.by_slot(given), _costs(given, float(COST_UNIT))
        bp.reserve(self.most, self._rows)
        ballots.rows(self._rows)
        ballots.begin(shots)
        active, owners = shots, []
        while len(active):
            shot, run, patience, row = ballots.runs(active, 0, self._lanes)
            runs = self._waited(bp.begin(reduced, shot, first_run[shot] + run, patience, row, of_slots))
            of, at, lower = ballots.searches(active, shot, run, row, runs, self._rows + len(shot))
            found = self._waited(osd.begin(whole, of, bp.results(), at, lower, costs))
            address, more = _addresses(found, osd._support, flat=True)
            owners += more
            active = active[~ballots.consume(active, found, address)]
        start, _, _, _, address, length = ballots.words(shots, int(ballots.counts(shots)[:, 4].sum()))
        return Candidates(start, *_fetched(owners, address, length), *ballots.classes(shots))

    def _waited(self, result: Callable[[], Any]) -> Any:
        """The result of kernels that are running. Other threads can use the processor until then."""
        self._over.record(self._stream)
        self._over.synchronize()
        return result()


def _fetched(owners: list[cp.ndarray], address: np.ndarray, length: np.ndarray) -> tuple[np.ndarray, ...]:
    """offset, length and columns as in Candidates, of the words at these addresses in some of the arrays."""
    offset, parts, size = np.zeros(len(address), np.int64), [], 0
    for owner in owners:
        begin = np.uint64(owner.data.ptr)
        mine = (address >= begin) & (address < begin + np.uint64(owner.nbytes))
        if not mine.any():
            continue
        place = (address[mine] - begin).astype(np.int64) // owner.itemsize
        first, end = int(place.min()), int((place + length[mine]).max())
        offset[mine] = size + place - first
        parts.append(owner.reshape(-1)[first:end].get())
        size += end - first
    return offset, length, np.concatenate(parts) if parts else np.zeros(0, np.int32)
