"""Makes the runs of the ensemble for all shots at work together, in place of the threads that
decode them."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from threading import Thread
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ... import _core
from ...candidate_generators import EnsembleConfig
from ...problem import DecodingProblem

THREADS = 2  # one prepares its searches while the GPU works for the other


class Runs(Protocol):
    """Makes the runs in one sector: feed.gpu.candidates.GpuCandidates. most: the most searches at
    once."""

    most: int

    def run(
        self, syndromes: NDArray[Any], weights: NDArray[Any], first_run: NDArray[Any]
    ) -> Any: ...


class RunServer:
    """Threads that take the searches of a native decoder and give the words, see
    cpp/atom_loss/run_queue.hpp.

    runs: for each thread, the Runs of each sector.
    """

    def __init__(self, queue: _core.RunQueue, runs: Sequence[Sequence[Runs]]) -> None:
        self._queue = queue
        self._threads = [Thread(target=_serve, args=(queue, x), daemon=True) for x in runs]
        for thread in self._threads:
            thread.start()

    def close(self) -> None:
        """Ends the threads. The decoder cannot decode any more."""
        self._queue.close()
        for thread in self._threads:
            thread.join()


def _serve(queue: _core.RunQueue, runs: Sequence[Runs]) -> None:
    most = min(x.most for x in runs)
    while (searches := queue.take(most)) is not None:
        try:
            x = runs[searches.sector].run(searches.syndromes, searches.weights, searches.first_runs)
            queue.give(
                searches, x.start, x.offset, x.length, x.columns, x.class_start, x.label, x.votes
            )
        except BaseException as problem:  # the thread that waits for the answer raises it
            queue.fail(searches, f"{type(problem).__name__}: {problem}")


def sector_problem(problem: DecodingProblem, labels: NDArray[Any]) -> DecodingProblem:
    """One sector as the native decoder sees it: with the bits of the labels of its columns as
    observables, and the moves that keep the class. All weights are 1."""
    bits = max(1, int(labels.max(initial=0)).bit_length())
    observables = (np.asarray(labels, np.int64) >> np.arange(bits)[:, None] & 1).astype(np.uint8)
    moves = problem.dem_stabilizers
    keeps = ~(moves.astype(np.int64) @ observables.T & 1).any(axis=1)
    return DecodingProblem.from_matrices(
        problem.checks, observables, 1 / (1 + np.e), moves[np.flatnonzero(keeps)]
    )


def serve(
    owner: Any,
    decoder: _core.AtomLossDecoder,
    problems: Sequence[DecodingProblem],
    labels: Sequence[NDArray[Any]],
    config: EnsembleConfig,
    factors: Sequence[NDArray[np.float32]],
    make: Callable[[DecodingProblem, EnsembleConfig, NDArray[np.float32]], Runs],
) -> None:
    """Makes the runs of a native decoder as long as its owner lives. make: the Runs of a sector."""
    sectors = [sector_problem(*x) for x in zip(problems, labels, strict=True)]
    settings = [config.resolved(p) for p in problems]
    runs = [
        [make(*x) for x in zip(sectors, settings, factors, strict=True)] for _ in range(THREADS)
    ]
    server = RunServer(decoder.serve_runs(), runs)
    weakref.finalize(owner, server.close)


def serve_on_gpu(*decoder: Any) -> None:
    """decoder: the arguments of serve() without the last one."""
    from feed.gpu.decoder import require_gpu

    require_gpu()
    from feed.gpu.candidates import GpuCandidates

    serve(*decoder, GpuCandidates)
