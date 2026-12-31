"""CPU stages with the native kernels of feed: the reference for the GPU stages."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import ModuleType
from typing import Any

import numpy as np

from feed import DecodingProblem, FreeEnergyConfig, _core
from feed.config import SearchSettings

from .arrays import COST_UNIT, ProblemArrays, unpack_bits
from .stages import BPBatch, EstimateBatch, OSDBatch, WordBatch


class ReferenceOSD:
    """OSD of order 2 and greedy descent (feed._core.OsdSearch), one lane after another."""

    xp: ModuleType = np

    def __init__(self, problem: DecodingProblem, *, pair_columns: int = 60, single_columns: int | None = None,
                 shortlist: int = 12) -> None:
        self.arrays = ProblemArrays.from_problem(problem)
        settings = SearchSettings(
            pair_columns=pair_columns, single_columns=single_columns, shortlist=shortlist
        )
        self._problem, self._settings = problem, settings.to_core()
        self._search = _core.OsdSearch(problem.to_core(), self._settings)
        self._size = shortlist + 1

    def run(
        self, syndromes: Any, shot: np.ndarray, bp: BPBatch, row: np.ndarray, extra: np.ndarray,
        costs: np.ndarray | None = None
    ) -> OSDBatch:
        """extra: lanes that have the hard decision of BP, lowered, in place of a search. costs: int32 [shots, n], if every
        shot has its own."""
        a, lanes = self.arrays, len(shot)
        cost, search = a.cost, self._search
        found: list[list[tuple[int, int, np.ndarray]]] = []
        for s, i, lower in zip(shot, row, extra, strict=True):
            if costs is not None:
                cost, search = costs[s].astype(np.int64), self._search_with(costs[s])
            if lower:
                support = np.flatnonzero(search.greedy_descent(unpack_bits(bp.hard[i], a.n)))
                label = np.bitwise_xor.reduce(a.label[support], initial=np.uint64(0))
                found.append([(int(cost[support].sum()), int(label), support)])
                continue
            try:
                shortlist = search.search_shortlist(syndromes[s], np.asarray(bp.reliability[i], np.float64))
            except ValueError:  # no error has this syndrome
                shortlist = []
            found.append([(round(w.cost * COST_UNIT), int(w.label), w.support) for w in shortlist])
        width = max((len(w[2]) for words in found for w in words), default=0)
        batch = OSDBatch(
            np.array([len(words) for words in found], np.int32),
            np.zeros((lanes, self._size), np.int64),
            np.zeros((lanes, self._size), np.uint64),
            np.zeros((lanes, self._size), np.int32),
            np.zeros((lanes, self._size, max(width, 1)), np.int32),
            np.zeros((lanes, self._size), np.uint64),
        )
        for i, words in enumerate(found):
            for j, (cost, label, support) in enumerate(words):
                batch.cost[i, j], batch.label[i, j] = cost, label
                batch.length[i, j] = len(support)
                batch.support[i, j, : len(support)] = support
                batch.hash[i, j] = np.bitwise_xor.reduce(a.key[support], initial=np.uint64(0))
        return batch


    def _search_with(self, costs: np.ndarray) -> Any:
        """With the costs of a shot. Slow, for the few lanes that need it."""
        priors = 1 / (1 + np.exp(costs / COST_UNIT))
        return _core.OsdSearch(replace(self._problem, priors=priors).to_core(), self._settings)


class ReferenceEstimator:
    """FEED with the native estimator of the package (feed._core.FreeEnergyEstimator)."""

    def __init__(
        self, problem: DecodingProblem, config: FreeEnergyConfig | None = None, *, threads: int = 1
    ) -> None:
        self.arrays = ProblemArrays.from_problem(problem)
        core, settings = problem.to_core(), (config or FreeEnergyConfig()).to_core()
        self._estimators = [_core.FreeEnergyEstimator(core, settings) for _ in range(threads)]
        self._pool = ThreadPoolExecutor(threads) if threads > 1 else None

    def run(self, words: WordBatch, *, corrections: bool = False) -> EstimateBatch:
        shots, label = len(words.start) - 1, self.arrays.label
        out = EstimateBatch(np.zeros(shots, np.uint64), np.zeros(shots, bool),
                            [np.empty(0, np.int32)] * shots if corrections else None)

        def work(thread: int) -> None:
            for s in range(thread, shots, len(self._estimators)):
                support, length = words.supports(np.arange(words.start[s], words.start[s + 1]))
                word = [row[:size] for row, size in zip(support, length, strict=True)]
                best, _, out.explored[s], _ = self._estimators[thread].estimate_supports(word)
                out.label[s] = np.bitwise_xor.reduce(label[best], initial=np.uint64(0))
                if out.supports is not None:
                    out.supports[s] = best

        if self._pool is None or shots < 2:
            for thread in range(len(self._estimators)):
                work(thread)
        else:
            list(self._pool.map(work, range(len(self._estimators))))
        return out
