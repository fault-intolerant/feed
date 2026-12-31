"""OSD of order 2 and the greedy descent on a GPU: the result of feed._core.OsdSearch, bit for bit.

One kernel launch does a whole call, since a launch costs more than a stage of the search. A block does one lane
after another, all by itself.

1. Sort of the columns by (reliability, column), as far as it is needed: by counting if there is room for that in shared
   memory, else a radix sort.
2. Information set. Only the undecided part of the elimination is kept: for every pivot row the short
   list of rows without pivot in its image. Dependent columns are skipped by a 64-bit linear fingerprint of the
   lists (an independent column has fingerprint zero with probability 2**-64, or 2**-48 with SHORT_PRINTS), the
   others are eliminated in panels of 64. The pivot row is one with few holders, which keeps the lists short. The
   pivot columns are the first independent ones in the sorted order, whatever rows are chosen.
3. Search. Orders 0, 1 and 2, as 64-bit keys (cost, a, b). The matrix T, the images of all unit vectors in terms of the
   pivots, would be most of the work, so it is not formed. The changes of the elimination are logged, and the log applied
   backwards solves for 64 vectors at once: the syndrome and the paired columns, which give
   a limit for the shortlist, and at the end its words. Any other column gets a lower bound for its cost, from the
   pivots of the center and then from more and more of the others. It is dropped above the limit, and
   solved for if few are left. No column that belongs to the shortlist can be lost.
4. Descent. All words of a lane at once: a bit mask per column, one scan for the moves that lower a word,
   and then one warp per word that keeps the list of these moves up to date.

Costs are integers, so nothing depends on the order of the additions. The arrays of the kernel have
fixed capacities (`limits`). A lane that exceeds one, which strong noise makes likely, is searched once more by a
kernel with more room in slower memory, and by the native code if that is not enough, counted in `fallbacks`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any
from weakref import WeakValueDictionary

import cupy as cp
import numpy as np
from cupy.cuda import pinned_memory

from feed import DecodingProblem

from .arrays import ProblemArrays
from .kernels import compiled, get_kernel
from .pairs import pair_tables
from .reference import ReferenceOSD
from .stages import BPBatch, OSDBatch, UnsupportedProblem

SOURCE = Path(__file__).with_name("kernels") / "osd.cu"
# enum Status of the kernel from kManyChanges on
OVERFLOWS = ("changes", "log", "list", "rank", "columns", "moves", "support", "sum")
MAX_WORKSPACE = 3 << 30  # bytes
# Blocks on a processor at once, and sizes with which they fit into its shared memory: it holds 4 of them up to 24,576
# bytes each, 3 up to about 33,000 (measured). The first ones that a problem fits into are the fastest: more threads
# hide more of the latency, but not if arrays have to leave shared memory for them.
CROWDS = (
    (4, {"SHARED_ROOM": 24_576, "SIGN_BITS": 4}),
    (3, {"SHARED_ROOM": 33_024, "SIGN_BITS": 4}),
    (3, {"SHARED_ROOM": 33_024, "SIGN_BITS": 4, "SHORT_PRINTS": 1, "TMAX": 512}),
    (2, {"SIGN_BITS": 4}),
)
MOST_FLIPPED = 32  # columns of a move: one for each thread of a warp
CAPACITY = 16384  # lanes of a launch
KEY_BITS = 64  # of a key of the search: the cost and two indices
LEAST_UNION = 128  # columns of the words of a lane, below which too many lanes would need a second attempt
LEAST_COLUMNS = 100  # of the largest cost, which a key should be able to tell apart
COST_LIMIT = 1 << 26  # of a column: 64 in ln P

_TABLES = ("checks", "cost", "cost_kind", "label", "key", "column_moves", "move_columns", "move_costs",
           "pair_slots", "pair_moves", "lone_start", "lone_move")
# capacities of the second attempt
_ROOMY = {"LIST": 256, "UMAX": 4096, "PMAX": 2048, "CAP": 2048}
_FIELDS = (
    *_TABLES, "arrays", "descent", "syndromes", "reliability", "hard", "shot", "row", "extra",
    "status", "count", "out_cost", "out_label", "out_length", "out_hash", "out_support",
    "bell", "relay",  # 0, but for single_ensemble.py
    "ticket", "first_ticket", "lanes", "heap_used", "out_offset", "heap", "searches",
)
# of a launch, one array after the other in a piece of memory: for each lane, or for each word
_INPUTS = {"heap_used": np.uint32, "shot": np.int32, "row": np.int32, "extra": np.uint8}
_WORDS = {"out_cost": np.int64, "out_label": np.uint64, "out_hash": np.uint64, "out_length": np.int32, "out_offset": np.uint32}
_OUTPUTS = {"count": np.int32, "status": np.int32}
_ARGS = np.dtype(
    [(name, {"first_ticket": np.uint32, "lanes": np.int32, "heap": np.uint32, "searches": np.int32}.get(name, np.uintp))
     for name in _FIELDS],
    align=True,
)


def _descent_bytes(size: dict[str, int], shortlist: int, support: int) -> int:
    """An upper bound of sizeof(DescentSpace) of the kernel. support: bytes of the number of a column."""
    return 320 + 8 * (shortlist + 1) * (size["PMAX"] + 4) + (16 + 2 * support) * size["UMAX"]


class GpuOSD:
    """OSD and descent for many lanes at once, the EnsembleOSD of ensemble_stages.py: each lane is searched, or the hard
    decision of BP is lowered in place of that. Not thread-safe; use one object per thread.

    single_columns: order 1 covers this many of the likeliest free columns, and at least the paired ones; None: all.
    own_costs: every shot brings costs of its own, and those of the problem are not used.
    """

    xp: ModuleType = cp

    def __init__(
        self,
        problem: DecodingProblem,
        *,
        pair_columns: int = 60,
        single_columns: int | None = None,
        shortlist: int = 12,
        own_costs: bool = False,
        limits: dict[str, int] | None = None,
        roomy: bool = False,
    ) -> None:
        if pair_columns < 0 or not 1 <= shortlist <= 31:
            raise ValueError("pair_columns must not be negative, and shortlist in 1..31")
        self.arrays = a = ProblemArrays.from_problem(problem)
        self.own_costs = own_costs
        if own_costs:  # for all bounds
            a = replace(a, cost=np.full(a.n, COST_LIMIT - 1))
        self._reference = ReferenceOSD(problem, pair_columns=pair_columns, single_columns=single_columns,
                                       shortlist=shortlist)
        rank = self._reference._search.rank
        pair_columns = min(pair_columns, a.n - rank)
        words = (a.m + 31) // 32
        column_bits = int(a.n).bit_length()  # of position + 1 <= n
        pair_bits = int(pair_columns).bit_length()
        if a.m >= 1 << 15 or a.cost.min() < 0 or a.cost.max() >= COST_LIMIT:
            raise UnsupportedProblem("too many checks, or a prior out of range")
        # A word has at most rank + 2 columns. Few have so many expensive ones: with less room, larger costs count as one.
        most_cost = None
        if (int(a.cost.max()) * (rank + 2)).bit_length() + column_bits + pair_bits > KEY_BITS - 1:
            most_cost = (1 << max(0, KEY_BITS - column_bits - max(pair_bits, 1))) - 2  # so that no key is NONE
            if most_cost < LEAST_COLUMNS * int(a.cost.max()):
                raise UnsupportedProblem("the costs do not fit into the keys of the search")
        moves, move_costs = _padded_moves(a)
        if moves.shape[1] > MOST_FLIPPED:
            raise UnsupportedProblem(f"a DEM stabilizer of more than {MOST_FLIPPED} mechanisms")
        column_moves = _padded(a.column_move_offsets, a.column_moves)
        pairs = pair_tables(a)
        checks = _padded(a.column_offsets, a.column_checks).astype(np.int16)
        costs, kind = np.unique(a.cost, return_inverse=True)
        self._support = np.dtype(np.uint16 if a.n <= 1 << 16 else np.int32)
        size = {
            "NT": 256, "UMAX": 1024, "PMAX": 128, "CAP": min(a.n, 512),
            "TMAX": a.m, "ROUNDS": 4 * -(-a.m // 64) + 32, "LOG": 8 * a.m, "LIST": 64,
            "ROOMY": int(roomy), **(_ROOMY if roomy else {}), **(limits or {}),
        }
        if not roomy and not limits:  # a long shortlist leaves less room for the rest of DescentSpace
            for smaller in ({"UMAX": 512}, {"PMAX": 64}):
                if _descent_bytes(size, shortlist, self._support.itemsize) > 49_152:
                    size |= smaller
        size["OWN_COSTS"] = int(own_costs)
        size["SPILL"] = int(8 * a.m > 24_000)  # with many checks, no fingerprints in shared memory
        size |= {"TOGETHER": 1, "SHARED_ROOM": 49_152, "SIGN_BITS": 8, "COMMON": 1, "SHORT_PRINTS": 0, "FOLLOWED": 0}
        size |= {
            "M": a.m, "N": a.n, "DC": checks.shape[1], "DM": column_moves.shape[1],
            "MW": moves.shape[1], "MOVES": a.num_moves, "RANK": rank, "WM": words, "WN": a.words,
            "PAIRS": pair_columns, "KEEP": shortlist, "AB": column_bits, "BB": max(pair_bits, 1),
            "SINGLES": min(a.n - rank, a.n if single_columns is None else single_columns),
            "WEIGHTIEST": int(a.cost.max()), "COSTS": len(costs) if len(costs) <= 16 and not own_costs else 0,
            "SINGLE": int(own_costs or pairs.lone_start[-1] > 0), "PAIR_BITS": pairs.bits,
            **({} if most_cost is None else {"MOST_COST": most_cost}),
        }
        size["DESCENT"] = _descent_bytes(size, shortlist, self._support.itemsize) // 128 * 128 if roomy else 0
        if words > size["NT"]:
            raise UnsupportedProblem("too many checks")
        self.size = size
        size["LANE_BYTES"] = self._lane_bytes()
        self._limited = bool(limits)
        self._word_room = 256  # columns per word kept free
        tables = (checks, a.cost.astype(np.int32), kind.astype(np.uint8), a.label, a.key, column_moves, moves, move_costs,
                  pairs.slots, pairs.moves, pairs.lone_start, pairs.lone_move)
        self._tables = {
            name: _table(table)
            for name, table in zip(_TABLES, tables, strict=True)
        }
        self._processors = cp.cuda.Device().attributes["MultiProcessorCount"]
        bytes_per_lane = sum(count * np.dtype(t).itemsize for count, t in self._lane_arrays().values())
        # A block takes one lane after another, each with the same memory again, which is then in the
        # cache. More of them than the GPU can hold at once would be of no use.
        self._seats = max(self._processors, min(CROWDS[0][0] * self._processors, MAX_WORKSPACE // bytes_per_lane))
        self._capacity = CAPACITY
        self._compile_kernels()  # fails here if the problem is too large
        self._place = _Place()
        # for the lanes that exceed a capacity, with more room in slower memory
        self._second = None if roomy or limits else GpuOSD(
            problem, pair_columns=pair_columns, single_columns=single_columns, shortlist=shortlist,
            own_costs=own_costs, roomy=True)
        self.fallbacks = 0
        self.fallback_causes: Counter[str] = Counter()

    # ---- EnsembleOSD -----------------------------------------------------------------------------

    def run(
        self, syndromes: Any, shot: np.ndarray, bp: BPBatch, row: np.ndarray, extra: np.ndarray, costs: Any = None
    ) -> OSDBatch:
        lanes, a, size = len(shot), self.arrays, self.size["KEEP"] + 1
        if lanes and (syndromes.shape[1] != a.m or bp.reliability.shape[1] != a.n):
            raise ValueError("the shapes do not match the problem")
        if (extra[:-1] > extra[1:]).any():  # start() wants the searches first
            order = np.argsort(extra, kind="stable")
            back = np.argsort(order)
            batch = self.run(syndromes, shot[order], bp, row[order], extra[order], costs)
            assert isinstance(batch, GpuOSDBatch)
            return GpuOSDBatch(*(getattr(batch, name)[back] for name in ("count", *GpuOSDBatch.FIELDS)), batch.owners)
        parts = []
        for start in range(0, lanes, self._capacity):
            part = slice(start, min(start + self._capacity, lanes))
            parts.append(self.start(syndromes, shot[part], bp, row[part], extra[part], costs).wait())
        if len(parts) == 1 and isinstance(parts[0], GpuOSDBatch):
            return parts[0]
        empty = OSDBatch(np.zeros(0, np.int32), np.zeros((0, size), np.int64),
                         np.zeros((0, size), np.uint64), np.zeros((0, size), np.int32),
                         np.zeros((0, size, 1), np.int32), np.zeros((0, size), np.uint64))
        if not parts:
            return empty
        fields = [np.concatenate([getattr(p, f) for p in parts]) for f in ("count", "cost", "label", "length", "hash")]
        words = [_addresses(p, self._support) for p in parts]
        return GpuOSDBatch(*fields, np.concatenate([x[0] for x in words]), sum((x[1] for x in words), []))

    def begin(
        self, syndromes: Any, shot: np.ndarray, bp: BPBatch, row: np.ndarray, extra: np.ndarray, costs: Any = None
    ) -> Callable[[], OSDBatch]:
        """Launches the lanes, those with an extra word last. Returns the function that waits for the results.
        costs: int32 [shots, n] on the GPU, below COST_LIMIT, if every shot has its own."""
        if not 0 < len(shot) <= self._capacity:
            return lambda: self.run(syndromes, shot, bp, row, extra, costs)
        return self.start(syndromes, shot, bp, row, extra, costs).wait

    def store(self) -> Any:
        """Where the ensemble keeps the words of this stage."""
        from .words import GpuWords

        return GpuWords(self._support)

    # ---- internal --------------------------------------------------------------------------------

    def _lane_bytes(self) -> int:
        """An upper bound of sizeof(Arrays) of the kernels."""
        s = self.size
        m, n, rounds, first = s["M"], s["N"], s["ROUNDS"], min(s["PAIRS"], 63)
        long = (2 * n + s["LOG"] + n + first * (first - 1) // 2 + 2 + 2 * m
                + (m + 1) * (s["PAIRS"] // 64 + 1) + s["PAIRS"] + 1)
        short = 3 * n + s["WN"] + 6 * m + 4 * rounds + s["PAIRS"] + 4
        half = m * (s["LIST"] + 9) + s["LOG"] + rounds * 64 * (s["DC"] + 2) + 65 * m
        return -(-(8 * long + 4 * short + 2 * half + 128) // 256) * 256

    def _lane_arrays(self) -> dict[str, tuple[int, Any]]:
        """Length and type of the device arrays of a lane; see struct Lane."""
        s = self.size
        return {"arrays": (s["LANE_BYTES"], np.uint8), "descent": (s["DESCENT"], np.uint8)}

    @property
    def workspace_bytes(self) -> int:
        """Of the largest workspace."""
        return self._seats * sum(count * np.dtype(t).itemsize for count, t in self._lane_arrays().values())

    def release(self, *, shrink: bool = False) -> None:
        """Gives back the workspace; no job may be at work. shrink: from now on half as many blocks at once."""
        for stage in (self, self._second):
            if stage is not None:
                stage._place.workspace.clear()
                stage._place.lanes, stage._place.heap = 0, None
        if shrink:
            self._seats = max(1, self._seats // 2)

    def _reserve_workspace(self, lanes: int) -> None:
        place = self._place
        if lanes <= place.lanes:
            return
        lanes = min(self._capacity, max(lanes, self._processors, 2 * place.lanes))
        place.workspace.clear()
        place.lanes = 0  # until all arrays are there
        seats = min(lanes, self._seats)
        place.workspace = {
            name: (cp.zeros if name == "arrays" else cp.empty)(seats * count, dtype)
            for name, (count, dtype) in self._lane_arrays().items()
        }
        args = np.zeros((), _ARGS)
        place.ticket, place.first_ticket = cp.zeros(1, np.uint32), 0
        args["ticket"] = place.ticket.data.ptr
        for name, table in {**self._tables, **place.workspace}.items():
            args[name] = table.data.ptr
        place.args, place.lanes = args, lanes

    def _reserve_host(self) -> None:
        """Page-locked arrays that the kernel with more room uses directly."""
        place = self._place
        lanes, keep, cap = place.lanes, self.size["KEEP"] + 1, self.size["CAP"]
        if place.host and len(place.host["shot"]) == lanes:
            return
        shapes = {**dict.fromkeys((*_INPUTS, *_OUTPUTS), (lanes,)), **dict.fromkeys(_WORDS, (lanes, keep))}
        place.host = {}  # until all arrays are there
        place.host = {name: _pinned(shapes[name], dtype) for name, dtype in (_INPUTS | _OUTPUTS | _WORDS).items()} | {
            "out_support": _pinned((lanes, keep, cap), self._support)}

    def _compile_kernels(self) -> None:
        """With as many blocks on a processor as its memory allows."""
        if self.size["ROOMY"]:
            self._search = get_kernel(self._module({}), "osd")
            return
        for blocks, sizes in CROWDS:
            sizes = {"TOGETHER": blocks, "COMMON": int(self.size["PAIRS"] < 64), **({} if self._limited else sizes)}
            if "SHARED_ROOM" in sizes:  # as many columns of the words as there is room for
                size = {**self.size, **sizes, "UMAX": 0}
                rest = sizes["SHARED_ROOM"] - _descent_bytes(size, size["KEEP"], self._support.itemsize)
                sizes["UMAX"] = min(self.size["UMAX"], rest // (16 + 2 * self._support.itemsize))
                if sizes["UMAX"] < LEAST_UNION:
                    continue
            try:
                module = self._module(sizes)
                break
            except UnsupportedProblem as error:
                failure = error
        else:
            raise failure
        self._seats = min(self._seats, blocks * self._processors)
        self._search = get_kernel(module, "osd")
        self._lower = get_kernel(module, "osd_lower")  # for single warps that lower words from BP

    def _module(self, sizes: dict[str, int]) -> Any:
        threads = self.size["NT"]
        for ahead in (2 * threads, threads):
            options = [f"-D{k}={v}" for k, v in {**self.size, "AHEAD": ahead, **sizes}.items()]
            options.append("-DOUT=" + ("u16" if self._support == np.uint16 else "int"))
            try:
                return _compile(SOURCE, options)
            except UnsupportedProblem:
                if ahead == threads:
                    raise

    def start(self, syndromes: Any, shot: np.ndarray, bp: BPBatch, row: np.ndarray, extra: np.ndarray, costs: Any = None
              ) -> OSDJob:
        """Launch at most `_capacity` lanes, on the current stream, those with an extra word last. Waits for the job
        before."""
        lanes, place = len(shot), self._place
        if not 0 < lanes <= self._capacity:
            raise ValueError("no lanes, or more than a job can have")
        if (costs is not None) != self.own_costs:
            raise ValueError("costs come with the shots if and only if own_costs is set")
        if place.job is not None:
            place.job.finish()
        self._reserve_workspace(lanes)
        args = place.args
        syndromes = cp.ascontiguousarray(syndromes)
        reliability, hard = cp.ascontiguousarray(bp.reliability), cp.ascontiguousarray(bp.hard)
        args["syndromes"] = syndromes.data.ptr
        if costs is not None:
            costs = cp.ascontiguousarray(costs)
            args["cost"] = costs.data.ptr
        args["reliability"], args["hard"] = reliability.data.ptr, hard.data.ptr
        if reliability.dtype != np.float32:
            raise ValueError("reliabilities must be float32")
        roomy = bool(self.size["ROOMY"])
        # words only to be lowered, by a kernel of its own; that with more room does these as well
        words = 0 if roomy else int(np.count_nonzero(extra))
        searches = lanes - words
        blocks = min(searches, self._seats)
        args["lanes"], args["searches"] = searches if blocks < searches else 0, searches
        args["first_ticket"] = place.first_ticket
        place.heap = None
        if roomy:
            self._reserve_host()
            place.out = place.host
            for name, values in zip(_INPUTS, (0, shot, row, extra), strict=True):
                place.host[name][:lanes] = values
            for name, buffer in place.host.items():  # page-locked, so that the kernel can use it directly
                args[name] = buffer.ctypes.data
        else:
            # Copies on the GPU: many small accesses to the host would slow the blocks down.
            stream, keep = cp.cuda.get_current_stream().ptr, self.size["KEEP"]
            place.given.reserve(4 + 9 * lanes)
            parts, size = place.given.parts({**dict.fromkeys(_INPUTS, lanes), "heap_used": 1}, _INPUTS, args)
            for array, values in zip(parts.values(), (0, shot, row, extra), strict=True):
                array[:] = values
            place.given.copy(0, size, 1, stream)
            entries = searches * (keep + 1) + words
            place.found.reserve(32 * entries + 8 * lanes)
            sizes = {**dict.fromkeys(_WORDS, entries), **dict.fromkeys(_OUTPUTS, lanes)}
            place.out, size = place.found.parts(sizes, _WORDS | _OUTPUTS, args)
            # small launches could all have long words
            room = self.size["CAP"] if lanes < 256 else self._word_room
            args["heap"] = heap = (searches * keep + words) * room
            place.heap = cp.empty(heap, self._support)
            args["out_support"] = place.heap.data.ptr
            if words:
                self._lower((words,), (32,), (_opaque(args),))
        if blocks:
            self._search((blocks,), (self.size["NT"],), (_opaque(args),))
        if blocks < searches:  # every block takes a ticket when it ends, and the lanes past the first of each block one
            place.first_ticket = (place.first_ticket + searches) % (1 << 32)
        if not roomy:
            place.found.copy(0, size, 2, stream)
        inputs = (syndromes, shot, bp, row, extra, costs, reliability, hard)
        place.job = OSDJob(self, place, lanes, searches, inputs, cp.cuda.get_current_stream())
        return place.job

    def _collect(self, place: _Place, lanes: int, searches: int, inputs: tuple[Any, ...]) -> OSDBatch:
        h, keep = place.out, self.size["KEEP"] + 1
        count, status = h["count"][:lanes].copy(), h["status"][:lanes]
        batch: OSDBatch
        if place.heap is not None:
            cost, label, hash, length, offset = (h[name].copy() for name in _WORDS)
            address = place.heap.data.ptr + offset * np.uint64(self._support.itemsize)
            batch = GpuOSDBatch(count, cost, label, length, hash, address, [place.heap], (searches, keep))
            place.heap = None
            # room for the next words, by the length of these
            full = (status == 2 + OVERFLOWS.index("support")).any()
            room = 2 * self._word_room if full else int(2 * length.sum() / max(1, count.sum()))
            self._word_room = min(self.size["CAP"], max(32, room, self._word_room * 3 // 4))
        else:
            length = h["out_length"][:lanes].copy()
            width = max(1, int(length.max()))  # the kernel clears the lengths past the last candidate
            support = h["out_support"][:lanes, :, :width].astype(np.int32)
            batch = OSDBatch(count, h["out_cost"][:lanes].copy(), h["out_label"][:lanes].copy(), length, support,
                             h["out_hash"][:lanes].copy())
        if status.max() >= 2:
            overflow = np.flatnonzero(status >= 2)
            self.fallback_causes.update(OVERFLOWS[k - 2] for k in status[overflow])
            batch = self._search_again(batch, overflow, *inputs[:6])
        return batch

    def _search_again(
        self, batch: OSDBatch, lanes: np.ndarray, syndromes: Any, shot: np.ndarray, bp: BPBatch,
        row: np.ndarray, extra: np.ndarray, costs: Any,
    ) -> OSDBatch:
        if self._second is not None:
            found = self._second.run(syndromes, shot[lanes], bp, row[lanes], np.asarray(extra)[lanes], costs)
            self.fallbacks = self._second.fallbacks
        else:
            self.fallbacks += len(lanes)
            index = np.arange(len(lanes))
            rows = cp.asarray(row[lanes])
            few = BPBatch(bp.converged, bp.iterations, bp.label, bp.hard[rows].get(),
                          bp.reliability[rows].get())
            mine = cp.asarray(shot[lanes])
            found = self._reference.run(syndromes[mine].get(), index, few, index, np.asarray(extra)[lanes],
                                        None if costs is None else costs[mine].get())
        for name in ("count", "cost", "label", "length", "hash"):
            getattr(batch, name)[lanes] = getattr(found, name)
        if isinstance(batch, GpuOSDBatch):
            address = batch.address
            batch.flat = None  # only the arrays by lane are right now
            address[lanes], owners = _addresses(found, self._support)
            batch.owners += owners
            return batch
        width = max(batch.support.shape[2], found.support.shape[2])
        support = np.zeros((*batch.support.shape[:2], width), np.int32)
        support[:, :, : batch.support.shape[2]] = batch.support
        support[lanes, :, : found.support.shape[2]] = found.support
        batch.support = support
        return batch


class GpuOSDBatch(OSDBatch):
    """An OSDBatch whose words are still on the GPU, at address[i, j]; owners: the arrays with them.

    packed: the arrays are given as `flat`, those of the first packed[0] lanes with packed[1] entries each and those of the
    others with one, and spread over [L, K] when somebody wants them so."""

    FIELDS = "cost", "label", "length", "hash", "address"

    def __init__(self, count: np.ndarray, cost: np.ndarray, label: np.ndarray, length: np.ndarray, hash: np.ndarray,
                 address: np.ndarray, owners: list[cp.ndarray], packed: tuple[int, int] | None = None) -> None:
        self.count, self.owners, self.packed = count, owners, packed
        self.flat = dict(zip(self.FIELDS, (cost, label, length, hash, address), strict=True))
        if packed is None:
            self.__dict__ |= self.flat
            self.flat = None

    def __getattr__(self, name: str) -> Any:
        if name not in self.FIELDS or self.packed is None or self.flat is None:
            raise AttributeError(name)
        values, (long, keep) = self.flat[name], self.packed
        out = np.zeros((len(self.count), keep), values.dtype)
        out[:long] = values[: long * keep].reshape(long, keep)
        out[long:, 0] = values[long * keep :]
        self.__dict__[name] = out
        return out

    @cached_property
    def support(self) -> np.ndarray:  # type: ignore[override]
        """int32 [L, K, width] on the host."""
        here = np.arange(self.length.shape[1]) < self.count[:, None]
        length = np.where(here, self.length, 0)
        words = load_words(self.owners, self.address.reshape(-1), length.reshape(-1))
        return words.reshape(*length.shape, -1)


def load_words(owners: list[cp.ndarray], address: np.ndarray, length: np.ndarray) -> np.ndarray:
    """The words at these addresses in some of the arrays, int32 [K, width] on the host.

    Undefined past their lengths."""
    out = np.zeros((len(length), max(1, int(length.max(initial=0)))), np.int32)
    for owner in owners:
        begin = np.uint64(owner.data.ptr)
        mine = np.flatnonzero((length > 0) & (address >= begin) & (address < begin + np.uint64(owner.nbytes)))
        if not len(mine):
            continue
        offset, size = (address[mine] - begin).astype(np.int64) // owner.itemsize, length[mine]
        first = int(offset.min())
        values = owner.reshape(-1)[first : int((offset + size).max())].get()
        word = np.repeat(np.arange(len(mine)), size)
        k = np.arange(len(word)) - np.repeat(np.cumsum(size) - size, size)
        out[mine[word], k] = values[offset[word] - first + k]
    return out


def _addresses(batch: OSDBatch, dtype: np.dtype, flat: bool = False) -> tuple[np.ndarray, list[cp.ndarray]]:
    """Of the words of a batch on the GPU, uint64 [L, K], or as its flat arrays if it has them, and the arrays that have
    to stay alive."""
    if isinstance(batch, GpuOSDBatch):
        if flat and batch.flat is not None:
            return batch.flat["address"], batch.owners
        return batch.address, batch.owners
    lanes, keep, width = batch.support.shape
    copy = cp.asarray(batch.support.astype(dtype))
    cp.cuda.get_current_stream().synchronize()
    index = np.arange(lanes * keep, dtype=np.uint64).reshape(lanes, keep)
    return copy.data.ptr + index * np.uint64(width * copy.itemsize), [copy]


@dataclass
class _Place:
    """Memory for one job at a time."""

    workspace: dict[str, cp.ndarray] = field(default_factory=dict)
    host: dict[str, np.ndarray] = field(default_factory=dict)  # for the kernel with more room, else these two:
    given: _Mail = field(default_factory=lambda: _Mail())
    found: _Mail = field(default_factory=lambda: _Mail())
    out: dict[str, np.ndarray] = field(default_factory=dict)  # the results of the job
    args: Any = None
    lanes: int = 0  # capacity
    job: OSDJob | None = None
    ticket: Any = None  # counts the lanes that blocks have taken, on the GPU; first_ticket: its value now
    first_ticket: int = 0
    heap: Any = None  # the words of the job, if they stay on the GPU


@dataclass
class OSDJob:
    """Lanes on their way."""

    stage: GpuOSD
    place: _Place
    lanes: int
    searches: int  # the lanes after these are words to lower
    inputs: tuple[Any, ...]  # which the kernel still reads
    stream: Any  # None once finished

    def finish(self) -> None:
        if self.stream is not None:
            self.stream.synchronize()
            self.stream = None

    def batch(self) -> OSDBatch:
        return self.stage._collect(self.place, self.lanes, self.searches, self.inputs)

    def wait(self) -> OSDBatch:
        self.finish()
        batch, self.inputs = self.batch(), ()  # which may be large
        return batch


def _compile(source: Path, options: list[str]) -> Any:
    return compiled("".join(
        path.read_text() for path in (source.with_name("bell.cu"), source.with_name("pairs.cu"), source)), options)


class _Mail:
    """Page-locked memory and a copy on the GPU, for several arrays one after the other."""

    def __init__(self) -> None:
        self.host, self.near = np.zeros(0, np.uint8), cp.empty(0, np.uint8)

    def reserve(self, size: int) -> None:
        if size > len(self.host):
            self.host, self.near = _pinned((2 * size,), np.uint8), cp.empty(2 * size, np.uint8)
            self._address = self.host.ctypes.data

    def parts(self, sizes: dict[str, int], types: dict[str, Any], args: np.ndarray) -> tuple[dict[str, np.ndarray], int]:
        """The arrays on the host, and the bytes of all; their places on the GPU go to args. Those of larger types first."""
        out, at, near = {}, 0, self.near.data.ptr
        for name, size in sizes.items():
            out[name] = np.frombuffer(self.host.data, types[name], size, at)
            args[name] = near + at
            at += out[name].nbytes
        return out, at

    def copy(self, at: int, size: int, direction: int, stream: int) -> None:
        """To the GPU (1) or from there (2)."""
        pointers = self.near.data.ptr + at, self._address + at
        if size:
            cp.cuda.runtime.memcpyAsync(*(pointers if direction == 1 else pointers[::-1]), size, direction, stream)


def _opaque(args: np.ndarray) -> np.ndarray:
    """The same bytes without field names, which NumPy would describe again, slowly, at every launch."""
    return args.view(f"V{args.dtype.itemsize}")


_shared: WeakValueDictionary[tuple[Any, ...], cp.ndarray] = WeakValueDictionary()


def _table(values: np.ndarray) -> cp.ndarray:
    """A copy on the GPU, never to be written to: stages with equal tables, such as those of several workers,
    have one together. These take gigabytes for the largest problems."""
    values = np.ascontiguousarray(values)
    if values.nbytes < 1 << 20:
        return cp.asarray(values)
    key = cp.cuda.Device().id, values.shape, values.dtype.str, sha256(values.data).digest()
    table = _shared.get(key)
    if table is None:
        _shared[key] = table = cp.asarray(values)
        cp.cuda.get_current_stream().synchronize()  # others may use other streams
    return table


def _pinned(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """Page-locked memory of the host. MemoryError if there is none left, where CuPy raises an error of CUDA."""
    count = int(np.prod(shape))
    try:
        memory = pinned_memory.alloc_pinned_memory(count * np.dtype(dtype).itemsize)
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status != 2:  # cudaErrorMemoryAllocation
            raise
        raise MemoryError("no page-locked memory left") from error
    return np.frombuffer(memory, dtype, count).reshape(shape)


def _padded(offsets: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Sparse lines as an int32 matrix, -1 past the end of a line."""
    size = np.diff(offsets)
    table = np.full((len(size), max(1, size.max(initial=0))), -1, np.int32)
    table[np.arange(table.shape[1]) < size[:, None]] = indices
    return table


def _padded_moves(a: ProblemArrays) -> tuple[np.ndarray, np.ndarray]:
    moves = _padded(a.move_offsets, a.move_columns)
    if not len(moves):
        moves = np.full((1, 1), -1, np.int32)
    return moves, np.where(moves >= 0, a.cost[moves], 0).astype(np.int32)
