"""The decoder on the GPU: many short BP runs per shot, for all three generators.

What a shot computes is that of feed.FEEDDecoder on the CPU: its runs, their searches and the rules that stop it
(cpp/ensemble.cpp; cpp/gpu/ballots.hpp has the rules). Only BP on the GPU has another order of the checks (ensemble_bp.py).
With stages on the CPU the corrections are those of feed.FEEDDecoder bit for bit (tests/gpu/test_ensemble.py).

Batches advance in rounds. A round computes for every shot the runs that the rules cannot do without, the searches of the
runs that failed, and the descent of the words that converged. Shots that are done make room for new ones.
"""

from __future__ import annotations

import gc
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from threading import Lock
from time import perf_counter
from types import ModuleType
from typing import Any

import numpy as np

from feed import DecodingProblem, EnsembleConfig, FreeEnergyConfig

from .arrays import ProblemArrays
from .ensemble_stages import EnsembleBP, EnsembleOSD, EnsemblePlan
from .native import library, pointers
from .reference import ReferenceEstimator
from .stages import BPBatch, EstimatorStage, OSDBatch, WordBatch
from .waiting import Waiting

_SETTINGS = np.dtype([(name, np.float64) for name in ("gap", "scatter")] + [(name, np.int64) for name in (
    "max_runs", "chains", "search_every", "search_after", "votes", "agree_votes", "lone_votes",
    "votes_after_convergence", "idle_runs", "patience", "long_patience")])
_LANE_BITS = np.uint64(32)  # in the addresses of words that are on the host
BRIEF = 0.004  # seconds of a round
EARLY = 64  # runs of the next round that start beside the searches of a round with so few
MOST_SHOTS = 8192  # of a worker at a time: more do not make the launches faster
LEAST_SEARCHES = 16  # at work at once on the GPU, however little memory there is
FEW_SHOTS = 2048  # of a worker: with fewer, two workers are not worth their memory
OTHER_STAGES = 3 * 2**30  # bytes of a worker on the GPU for OSD and the estimator


@dataclass
class EnsembleResult:
    """label: the observables flipped by the correction of each shot, observable i in bit i; with more than 64 a
    fingerprint of them, to compare with arrays.class_labels. supports: the corrections, sorted columns, only with
    decode(..., corrections=True). The others are those of feed.FEEDDecoder's result for the shot."""

    label: np.ndarray  # uint64 [S]
    explored: np.ndarray  # bool [S], FEED went beyond the margin gate
    runs_used: np.ndarray  # int32 [S]
    converged_runs: np.ndarray  # int32 [S]
    searches_used: np.ndarray  # int32 [S]
    bp_iterations: np.ndarray  # int32 [S]
    words: np.ndarray  # int32 [S], distinct ones before recombination
    lanes: int = 0  # BP runs computed, including those never used
    searches: int = 0  # OSD searches computed
    rounds: int = 0  # of all workers
    supports: list[np.ndarray] | None = None
    _lock: Any = field(default_factory=Lock, repr=False)

    def add(self, lanes: int, searches: int) -> None:
        with self._lock:
            self.lanes += lanes
            self.searches += searches
            self.rounds += 1


@dataclass
class EnsembleWorker:
    """What a host thread needs of its own."""

    bp: EnsembleBP
    osd: EnsembleOSD
    estimator: EstimatorStage


class _Queue:
    """Hands out the shots 0, 1, ... to the workers."""

    def __init__(self, shots: int) -> None:
        self.shots, self._next, self._lock = shots, 0, Lock()

    def take(self, count: int) -> range:
        with self._lock:
            start = self._next
            self._next = min(self.shots, start + count)
            return range(start, self._next)

    def left(self) -> int:
        with self._lock:
            return self.shots - self._next


class _Ballots:
    """struct Ballots of ballots.hpp."""

    def __init__(self, plan: EnsemblePlan, shots: int) -> None:
        host = library()
        c, settings = plan.config, np.zeros((), _SETTINGS)
        for name in _SETTINGS.names or ():
            settings[name] = getattr(c, name)
        self.host, self._settings, self._parts = host, settings, plan.parts
        self._ballots = host.ballots_new(shots, settings.ctypes.data)

    def __del__(self) -> None:
        if hasattr(self, "_ballots"):
            self.host.ballots_delete(self._ballots)

    def rows(self, count: int) -> None:
        self.host.ballots_rows(self._ballots, count)

    def begin(self, shots: np.ndarray) -> None:
        self.host.ballots_begin(self._ballots, len(shots), shots.ctypes.data)

    def nonzero(self, table: np.ndarray, copy: np.ndarray) -> np.ndarray:
        """Copies the rows of a uint8 table that are not all 0, only the checks that have a column. Returns their numbers.
        """
        if table.shape[1] > 1 and table.strides[1] != 1:
            table = np.ascontiguousarray(table)
        rows = np.empty(len(table), np.int64)
        count = self.host.ballots_nonzero(*table.shape, table.strides[0], table.ctypes.data, len(self._parts),
                                          self._parts.ctypes.data, copy.ctypes.data, rows.ctypes.data)
        if count < 0:
            raise ValueError("no error has this syndrome")
        return rows[:count]

    def runs(self, shots: np.ndarray, ahead: int, most: int, *, early: bool = False) -> tuple[np.ndarray, ...]:
        """shot, run, patience and row of the lanes of the next round. early: before the searches of this one are done."""
        out = np.empty((4, most), np.int32)
        lanes = self.host.ballots_runs(self._ballots, len(shots), shots.ctypes.data, early, ahead, most, *pointers(*out))
        return tuple(out[:, :lanes])

    def searches(self, shots: np.ndarray, shot: np.ndarray, run: np.ndarray, row: np.ndarray, found: Any, most: int
                 ) -> tuple[np.ndarray, ...]:
        """shot, row and lower of the lanes for OSD."""
        job_shot, job_row = np.empty((2, most), np.int32)
        lower = np.empty(most, bool)
        jobs = self.host.ballots_searches(self._ballots, len(shots), shots.ctypes.data, len(shot), *pointers(
            shot, run, found.iterations, found.residual, found.hash, row, job_shot, job_row, lower))
        return job_shot[:jobs], job_row[:jobs], lower[:jobs]

    def consume(self, shots: np.ndarray, found: OSDBatch, address: np.ndarray) -> np.ndarray:
        """Whether each shot is done."""
        flat = getattr(found, "flat", None)
        if flat is None:
            layout = len(found.count), found.cost.shape[1]
            fields = found.cost, found.label, found.length, found.hash
        else:  # one word for each lane that only lowers one
            layout, fields = found.packed, tuple(flat[name] for name in ("cost", "label", "length", "hash"))
        table = np.array([*layout, *pointers(found.count, *fields, address)], np.int64)
        done = np.empty(len(shots), bool)
        if self.host.ballots_consume(self._ballots, len(shots), *pointers(shots, table, done)):
            raise ValueError("no error has this syndrome")
        return done

    def counts(self, shots: np.ndarray) -> np.ndarray:
        """[S, 5]: runs used, converged ones, searches, iterations, words."""
        out = np.empty((len(shots), 5), np.int64)
        self.host.ballots_counts(self._ballots, len(shots), *pointers(shots, out))
        return out

    def words(self, shots: np.ndarray, count: int) -> tuple[np.ndarray, ...]:
        """start, cost, label, hash, address, length."""
        out = (np.empty(len(shots) + 1, np.int64), np.empty(count, np.int64),
               *(np.empty(count, np.uint64) for _ in range(3)), np.empty(count, np.int32))
        self.host.ballots_words(self._ballots, len(shots), *pointers(shots, *out))
        return out

    def classes(self, shots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """start, label, votes."""
        here = len(shots), shots.ctypes.data
        count = self.host.ballots_classes(self._ballots, *here, 0, 0, 0)
        out = np.empty(len(shots) + 1, np.int64), np.empty(count, np.uint64), np.empty(count, np.int64)
        self.host.ballots_classes(self._ballots, *here, *pointers(*out))
        return out

    def places(self, shots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Address and length of all words of these shots."""
        count = self.host.ballots_places(self._ballots, len(shots), shots.ctypes.data, 0, 0, 0)
        address, length = np.empty(count, np.uint64), np.empty(count, np.int32)
        self.host.ballots_places(self._ballots, len(shots), shots.ctypes.data, 0, *pointers(address, length))
        return address, length

    def move(self, shots: np.ndarray, address: np.ndarray) -> None:
        self.host.ballots_places(self._ballots, len(shots), shots.ctypes.data, 1, address.ctypes.data, 0)


class _HostWords:
    """The words of OSD stages on the CPU. Address: number of the batch and place in it."""

    def __init__(self) -> None:
        self.batches: list[np.ndarray] = []

    def add(self, found: OSDBatch) -> np.ndarray:
        shape = found.cost.shape
        self.batches.append(found.support.reshape(shape[0] * shape[1], found.support.shape[2]))
        return (np.uint64(len(self.batches) - 1) << _LANE_BITS) + np.arange(shape[0] * shape[1], dtype=np.uint64
                                                                            ).reshape(shape)

    def load(self, address: np.ndarray, length: np.ndarray) -> np.ndarray:
        out = np.zeros((len(address), max(1, int(length.max(initial=0)))), np.int32)
        batch, place = (address >> _LANE_BITS).astype(np.int64), (address & np.uint64(0xFFFFFFFF)).astype(np.int64)
        for b in np.unique(batch):
            mine = batch == b
            part = self.batches[b][place[mine]][:, : out.shape[1]]
            out[np.flatnonzero(mine), : part.shape[1]] = part
        return out

    def keep(self, ballots: _Ballots, shots: np.ndarray) -> None:
        pass


class _Estimates:
    """The decided shots of a worker that are with the estimator: one batch at a time, in a thread and a stream of its own,
    so that it does not hold up the rounds of the other shots."""

    def __init__(self, xp: ModuleType) -> None:
        self._thread = ThreadPoolExecutor(1)
        self._stream: Any = nullcontext() if xp is np else xp.cuda.Stream()
        self.job: Future[None] | None = None
        self._places = np.empty(0, np.int64)

    def start(self, places: np.ndarray, work: Callable[[], None]) -> None:
        """Only without a job, as after ended(wait=True). places: of its shots."""

        def run() -> None:
            with self._stream:
                try:
                    work()
                except BaseException:
                    if hasattr(self._stream, "synchronize"):  # before the arrays are used again
                        self._stream.synchronize()
                    raise

        self.job, self._places = self._thread.submit(run), places

    def ended(self, wait: bool = False) -> np.ndarray:
        """The places that have become free since the last call."""
        if self.job is None or not (wait or self.job.done()):
            return np.empty(0, np.int64)
        job, self.job = self.job, None
        job.result()
        return self._places

    def drop(self) -> None:
        """Waits for the job after an error elsewhere."""
        if self.job is not None:
            wait([self.job])
            self.job = None


class EnsembleDecoder:
    """workers: one set of stages for each host thread that decodes a part of a batch.

    window: the most shots of a worker at a time; by default as many as fit into the memory of the GPU, up to MOST_SHOTS.
    ahead: the most runs of a shot in a round beyond what it needs, if there is room.
    room: lanes that take no longer together than one of them; by default those that BP has at work at a time, up to 1024.
    together: decided shots that the margin gate does not settle wait until there are so many of them, or no others, as
        one large batch of the estimator is faster than several small ones.
    threads: the host threads that share the workers. By default one for each worker, but only one if the rounds of the last
        batch were brief: then threads would wait for each other more than for the GPU.
    overlap: decode single shots with overlapping stages, see single_ensemble.py; by default if they are on the GPU.
    Not thread-safe.
    """

    def __init__(self, plan: EnsemblePlan, workers: Sequence[EnsembleWorker], *, window: int | None = None, ahead: int = 8,
                 room: int | None = None, together: int = 2048, overlap: bool | None = None,
                 threads: int | None = None) -> None:
        if not workers or window is not None and window < 1 or ahead < 0:
            raise ValueError("workers and window must be positive")
        self.plan, self.workers = plan, list(workers)
        self.arrays = plan.arrays if plan.touched is plan.problem else ProblemArrays.from_problem(plan.problem)
        self.ahead, self.together = ahead, together
        self.room = min(1024, getattr(self.workers[0].bp, "at_once", 1024)) if room is None else room
        c = plan.config
        # rows of the results of BP that a shot may keep for later: of failed runs which may still be searched
        self._kept, self._most = _rows_of_shot(c)
        self.window = window or (4096 if self.workers[0].bp.xp is np else  # type: ignore[attr-defined]
                                 gpu_window(plan, len(self.workers)))
        self._ballots: list[_Ballots | None] = [None] * len(self.workers)
        xp = self.workers[0].bp.xp  # type: ignore[attr-defined]
        self._streams = [nullcontext() if xp is np else xp.cuda.Stream() for _ in self.workers]
        self._estimates = [_Estimates(xp) for _ in self.workers]
        self._early = [nullcontext() if xp is np else xp.cuda.Stream() for _ in self.workers]  # for runs beside searches
        self.threads = threads
        self._brief = False
        self._threads = ThreadPoolExecutor(len(self.workers)) if len(self.workers) > 1 and threads != 1 else None
        on_gpu = not isinstance(self.workers[0].estimator, ReferenceEstimator) and all(
            stage.xp is not np for stage in (self.workers[0].bp, self.workers[0].osd))  # type: ignore[attr-defined]
        if overlap and not on_gpu:
            raise ValueError("overlapping stages must be on the GPU")
        self.overlap = on_gpu if overlap is None else overlap
        self._single: Any = None

    def decode(self, syndromes: np.ndarray, *, corrections: bool = False) -> EnsembleResult:
        """Decode uint8 syndromes [S, m]. Raises ValueError if no error has one of them."""
        if syndromes.ndim != 2 or syndromes.shape[1] != self.arrays.m:
            raise ValueError(f"syndromes must have the shape [shots, {self.arrays.m}], not {syndromes.shape}")
        if len(syndromes) == 1 and self.overlap and (one := self._decode_one(syndromes[0], corrections)) is not None:
            return one
        if self._single is not None:
            self._single.finish()  # its kernels wait for the next shot
        Waiting.turn(None)
        while True:
            window = self._window_of(len(syndromes))
            try:
                return self._decode(syndromes, corrections)
            except MemoryError:  # of the GPU as well
                if self._single is None and window <= 64 and len(self.workers) == 1 and not self._can_shrink():
                    raise
            # here, as the exception keeps the arrays of the attempt
            self._save_memory(window)

    def _window_of(self, shots: int) -> int:
        """Shots that a worker has at once in a batch of so many."""
        return min(self.window, max(1, -(-shots // self._busy(shots))))

    def _busy(self, shots: int) -> int:
        """Workers that take part."""
        return min(len(self.workers), max(1, shots // 64))

    def _save_memory(self, window: int) -> None:
        """After an attempt with so many shots of a worker at once that needed too much."""
        shrink = False  # the searches of a launch that are at work at once
        if self._single is not None:
            self._single = None  # it is made again for the next single shot
        elif len(self.workers) > 1 and window < 2 * FEW_SHOTS:  # one worker with many shots is faster than two with few
            for left in (self.workers, self._streams, self._early, self._estimates, self._ballots):
                left.pop()
        else:  # whichever takes more
            shrink = self._can_shrink() and (window <= 64 or self.workers[0].osd.workspace_bytes  # type: ignore[attr-defined]
                                             > window * _bytes_of_shot(self.plan))
            if not shrink:
                self.window = max(64, window // 2)
        gc.collect()
        for stages in self.workers:
            if hasattr(stages.osd, "release"):
                stages.osd.release(shrink=shrink)
            if hasattr(stages.bp, "release"):
                stages.bp.release()

    def _can_shrink(self) -> bool:
        return getattr(self.workers[0].osd, "_seats", 0) > LEAST_SEARCHES

    def _decode(self, syndromes: np.ndarray, corrections: bool) -> EnsembleResult:
        shots = len(syndromes)
        result = EnsembleResult(np.zeros(shots, np.uint64), np.zeros(shots, bool),
                                *(np.zeros(shots, np.int32) for _ in range(5)),
                                supports=[np.empty(0, np.int32)] * shots if corrections else None)
        todo = _Queue(shots)
        workers, window = self._busy(shots), self._window_of(shots)
        threads = min(self.threads or (1 if self._brief else workers), workers)
        shares, begin = [range(t, workers, threads) for t in range(threads)], perf_counter()
        if len(shares) == 1:
            self._work(shares[0], syndromes, todo, window, result)
        elif self._threads is not None:
            jobs = [self._threads.submit(self._work, share, syndromes, todo, window, result) for share in shares]
            try:
                wait(jobs)  # all of them, also if one fails
            except BaseException:  # as by Ctrl-C: nobody may still work with the stages when this returns
                todo.take(todo.shots)
                wait(jobs)
                raise
            for job in jobs:
                job.result()
        if result.rounds:
            self._brief = (perf_counter() - begin) * workers / result.rounds < BRIEF
        return result

    def _decode_one(self, syndrome: np.ndarray, corrections: bool) -> EnsembleResult | None:
        """None if the shot has to be decoded as a batch, with the same result."""
        if self._single is None:
            from .single_ensemble import SingleEnsemble

            stages = self.workers[0]
            try:
                self._single = SingleEnsemble(self.plan, stages.bp, stages.osd, stages.estimator)
            except (ValueError, MemoryError):  # too many chains, or no room beside the batches
                self.overlap = False
                return None
        try:
            one = self._single.decode(syndrome, corrections=corrections)
        except MemoryError:
            self.overlap = False
        if not self.overlap:  # only here, as the exception keeps the arrays of the attempt
            self._single = None
            gc.collect()
            return None
        return one and EnsembleResult(
            np.array([one.label], np.uint64), np.array([one.explored]),
            *(np.array([x], np.int32) for x in (one.runs_used, one.converged_runs, one.searches_used,
                                                one.bp_iterations, one.words)),
            supports=[one.support] if corrections else None, lanes=one.lanes, searches=one.searches_used)

    def _work(self, workers: Iterable[int], syndromes: np.ndarray, todo: _Queue, window: int, result: EnsembleResult
              ) -> None:
        """Decode shots of the queue until it is empty, with these workers in turns: one works on the host while the
        others wait for the GPU. Each writes other entries of result."""
        try:
            turns = deque((self._streams[w], self._rounds(w, syndromes, todo, window, result)) for w in workers)
            while turns:
                stream, rounds = turns.popleft()
                with stream:
                    if next(rounds, True) is None:
                        turns.append((stream, rounds))
        except BaseException:
            todo.take(todo.shots)  # stop the other threads
            for w in workers:
                self._estimates[w].drop()
                self._ballots[w] = None
                for stream in (self._streams[w], self._early[w]):
                    if hasattr(stream, "synchronize"):  # before the arrays are used again
                        stream.synchronize()
                stages = self.workers[w]
                if hasattr(stages.bp, "restart"):  # both count the lanes of all launches
                    stages.bp.restart()
                if hasattr(stages.osd, "release"):
                    stages.osd.release()
            raise

    def _rounds(self, worker: int, syndromes: np.ndarray, todo: _Queue, window: int, result: EnsembleResult
                ) -> Iterator[None]:
        """Yields when it has to wait for the GPU."""
        stages, estimates, unit_rows = self.workers[worker], self._estimates[worker], self.plan.unit_rows
        xp, on_osd = stages.bp.xp, stages.osd.xp  # type: ignore[attr-defined]
        ballots = self._ballots[worker]
        if ballots is None:
            ballots = self._ballots[worker] = _Ballots(self.plan, self.window)
        most = max(window * self._most, self.room)
        rows = window * self._kept + most + EARLY
        stages.bp.reserve(window, rows)
        ballots.rows(rows)
        store: Any = _HostWords() if on_osd is np else stages.osd.store()  # type: ignore[attr-defined]
        reduced = xp.empty((window, self.plan.reduced.m + len(unit_rows.fixed)), np.uint8)
        same = unit_rows.changes_nothing and on_osd is xp
        checks = self.plan.arrays.m
        whole = reduced if same else on_osd.empty((window, checks), np.uint8)
        upload = _Syndromes(xp, min(window, todo.shots), checks)
        # the shots at work, and the place of each in the arrays above and in ballots; the same of those decided
        active, at = np.empty(0, np.int64), np.empty(0, np.int64)
        waiting, their_places = active, at
        free, together = np.arange(window), min(self.together, max(1, window // 2))
        early: Any = None  # the lanes of runs that have started early, and the function that waits for them
        while True:
            free = np.concatenate([free, estimates.ended()])
            fresh = todo.take(len(free))
            if len(fresh):
                part = syndromes[fresh.start : fresh.stop]
                shots, part = upload(ballots, part)  # the others are decoded already
                shots += fresh.start
                places, free = free[: len(shots)], free[len(shots) :]
                ballots.begin(places)
                if len(shots):
                    reduced[xp.asarray(places)] = stages.bp.reduce(part)
                    if not same:
                        whole[on_osd.asarray(places)] = _between(part, xp, on_osd)
                active, at = np.concatenate([active, shots]), np.concatenate([at, places])
            if len(waiting) >= together or not len(active) and len(waiting):
                free = np.concatenate([free, estimates.ended(wait=True)])
                words = self._words(ballots, result, waiting, their_places)
                estimates.start(their_places, partial(self._estimate, stages, store, result, waiting, words))
                waiting = their_places = np.empty(0, np.int64)
                continue
            if not len(active):
                if early is not None:  # nobody needs them
                    early[1]()
                    early = None
                    ballots.rows(rows)
                if estimates.job is not None:
                    free = np.concatenate([free, estimates.ended(wait=True)])
                elif todo.left() == 0:
                    break
                continue
            if early is None:
                lanes = ballots.runs(at, min(self.ahead, self.room // len(active)), most)
                wait = _started(stages.bp, reduced, *lanes)
            else:
                (lanes, wait), early = early, None
            shot, run, _, row = lanes
            yield
            runs = wait()
            job_shot, job_row, lower = ballots.searches(at, shot, run, row, runs, rows + len(shot))
            result.add(len(shot), int((~lower).sum()))
            wait = _started(stages.osd, whole, job_shot, _moved(stages.bp.results(), xp, on_osd), job_row, lower)
            if self.ahead and len(shot) <= EARLY and todo.left() == 0:
                lanes = ballots.runs(at, self.ahead, EARLY, early=True)
                if len(lanes[0]):
                    with self._early[worker]:
                        early = lanes, _started(stages.bp, reduced, *lanes)
            yield
            found = wait()
            done = ballots.consume(at, found, store.add(found))
            if done.any():
                shots, places = active[done], at[done]
                active, at = active[~done], at[~done]
                left = self._settle(stages, ballots, result, shots, places)
                waiting, their_places = np.concatenate([waiting, shots[left]]), np.concatenate([their_places, places[left]])
                free = np.concatenate([free, places[~left]])
            if estimates.job is None:  # else it may still read words, which this moves
                store.keep(ballots, np.concatenate([at, their_places]))

    def _settle(self, stages: EnsembleWorker, ballots: _Ballots, result: EnsembleResult, shots: np.ndarray,
                at: np.ndarray) -> np.ndarray:
        """Ends the decided shots that the estimator would not explore. Returns which are left."""
        settle = getattr(stages.estimator, "settle", None)
        if settle is None or result.supports is not None:
            return np.ones(len(shots), bool)
        start, cost, label, hash, address, length = self._words(ballots, result, shots, at)
        found = settle(WordBatch(start, cost, label, hash, lambda i: (address[i], length[i])))
        result.label[shots], result.explored[shots] = found.label, found.explored
        return found.explored

    def _words(self, ballots: _Ballots, result: EnsembleResult, shots: np.ndarray, at: np.ndarray
               ) -> tuple[np.ndarray, ...]:
        """The words of decided shots, and their counts into the result."""
        counts = ballots.counts(at)
        for k, target in enumerate((result.runs_used, result.converged_runs, result.searches_used,
                                    result.bp_iterations, result.words)):
            target[shots] = counts[:, k]
        return ballots.words(at, int(counts[:, 4].sum()))

    @staticmethod
    def _estimate(stages: EnsembleWorker, store: Any, result: EnsembleResult, shots: np.ndarray,
                  words_of: tuple[np.ndarray, ...]) -> None:
        start, cost, label, hash, address, length = words_of
        words = WordBatch(start, cost, label, hash, lambda i: (store.load(address[i], length[i]), length[i]))
        if not isinstance(store, _HostWords):
            words.on_gpu = lambda i: (address[i], length[i])
        found = stages.estimator.run(words, corrections=result.supports is not None)
        result.label[shots], result.explored[shots] = found.label, found.explored
        if result.supports is not None and found.supports is not None:
            for s, support in zip(shots, found.supports, strict=True):
                result.supports[s] = support


class _Syndromes:
    """Sends syndromes to the stages for BP, by page-locked memory if they are on the GPU."""

    def __init__(self, xp: Any, shots: int, checks: int) -> None:
        self.xp, self.checks, self._sent = xp, checks, None
        if xp is np:
            self._host = np.empty(shots * checks, np.uint8)
        else:
            from .osd import _pinned

            self._host = _pinned((shots * checks,), np.uint8)

    def __call__(self, ballots: _Ballots, syndromes: np.ndarray) -> tuple[np.ndarray, Any]:
        """The numbers of the rows that are not all 0, and these rows, there until the next call."""
        if self._sent is not None:
            self._sent.synchronize()
        rows = ballots.nonzero(syndromes, self._host)
        size, shape = len(rows) * self.checks, (len(rows), self.checks)
        if self.xp is np or not size:
            return rows, self.xp.asarray(self._host[:size].reshape(shape))
        there = self.xp.empty(shape, np.uint8)
        there.data.copy_from_host_async(self._host.ctypes.data, size)
        self._sent = self.xp.cuda.get_current_stream().record()
        return rows, there


def _started(stage: Any, *args: Any) -> Callable[[], Any]:
    """Starts stage.run(*args). Returns the function that waits for the results."""
    return stage.begin(*args) if hasattr(stage, "begin") else lambda: stage.run(*args)


def _rows_of_shot(c: EnsembleConfig) -> tuple[int, int]:
    """Results of BP that a shot has at most at a time: kept from earlier rounds, and of its lanes in a round."""
    kept = 0 if c.search_every == 1 and c.search_after <= 1 else (
        min(c.max_runs, c.search_after) if c.search_every == 1 else c.max_runs)
    return kept, min(c.max_runs, max(1, c.votes_after_convergence or 0), c.chains or c.max_runs)


def _memory(xp: Any) -> int:
    """Bytes of the GPU that this process has or can get. More would be taken from the host, which is far slower.
    A limit of CuPy's memory pool counts (CUPY_GPU_MEMORY_LIMIT in the environment, or set_limit)."""
    pool = xp.get_default_memory_pool()
    memory = int(xp.cuda.Device().mem_info[0] + pool.total_bytes())
    return min(memory, pool.get_limit() or memory)


def gpu_window(plan: EnsemblePlan, workers: int) -> int:
    """Shots of a worker whose arrays for BP fit into the GPU. The rest of the memory is for the other stages."""
    import cupy as cp

    return int(min(MOST_SHOTS, max(64, (0.85 * _memory(cp) / workers - OTHER_STAGES) // _bytes_of_shot(plan))))


def _bytes_of_shot(plan: EnsemblePlan) -> float:
    """In the arrays for BP."""
    return sum(_rows_of_shot(plan.config)) * 4.125 * plan.arrays.n + 2 * plan.config.chains * plan.reduced.n


def _between(array: Any, source: Any, target: Any) -> Any:
    """An array where another stage works."""
    return array if source is target else target.asarray(array) if source is np else source.asnumpy(array)


def _moved(bp: BPBatch, source: Any, target: Any) -> BPBatch:
    """The results of BP where the OSD stage works; both on the same side but in tests."""
    if source is target:
        return bp
    return BPBatch(bp.converged, bp.iterations, bp.label, *(_between(x, source, target) for x in (
        bp.hard, bp.reliability)))


def make_ensemble(problem: DecodingProblem, config: EnsembleConfig, *, free_energy: FreeEnergyConfig | None = None,
                  workers: int | None = None, bp: dict[str, Any] | None = None, **options: Any) -> EnsembleDecoder:
    """The decoder on the GPU.

    workers: by default 2, where one works on the host while the stages of the other run, if there is memory for both,
    else 1. bp: options of GpuEnsembleBP. options: see EnsembleDecoder."""
    from .ensemble_bp import GpuEnsembleBP
    from .estimator import GpuEstimator
    from .osd import GpuOSD

    plan = EnsemblePlan(problem, config)
    config = plan.config

    def stages() -> EnsembleWorker:
        osd = GpuOSD(plan.touched, pair_columns=plan.pair_columns, single_columns=plan.single_columns,
                     shortlist=config.shortlist)
        return EnsembleWorker(GpuEnsembleBP(plan, **{"launches": workers, **(bp or {})}), osd,
                              GpuEstimator(plan.touched, free_energy))

    if workers is None:
        workers = 2 if gpu_window(plan, 2) >= FEW_SHOTS else 1
    return EnsembleDecoder(plan, [stages() for _ in range(workers)], **options)
