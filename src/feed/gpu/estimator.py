"""FEED on a GPU: recombination and local entropy of many shots at once.

The rules are those of the native estimator (cpp/free_energy.cpp). It leaves the order of words of equal
cost and slot to std::sort and to a heap; here every tie has a fixed rule, so the result is a function of
the input: words are ordered by (cost, slot, order of discovery), states by (cost, order of discovery).
One rule is simpler: when an expansion finds neighbours below the minimum of the class, only the cheapest
one is lowered by the greedy descent. tests/gpu/estimator_model.py states all this in plain Python, which the
kernels follow bit for bit.

The host keeps the pool of each shot (cost, slot, class and hash of its words), sorts it and chooses the parents;
supports stay on the GPU.

1. Margin gate and removal of repeats, on the host from the costs, classes and hashes of the OSD stage. The
   words are lowered already, which the native estimator does again.
2. Recombination, one wait per pass. A warp takes one pair of parents: columns in only one of them, fragments by
   passing the smallest index through shared checks, the cheaper side of each. A hash table, shared by all shots,
   lets only the first warp go on that finds a child. As the first parent is a local minimum, the descent starts
   from the moves that meet a changed column. Pairs of parents of the pass before are skipped, as they give the
   same children. sift_pairs has room for up to SIFT columns in only one parent, so that many warps fit on a
   processor; it leaves the other pairs to combine_pairs. find_origins and hand_over give the host what is new.
3. Local entropy. Hashes are linear, so a neighbour is looked up without being built. A state is a move applied to
   an expanded state; only expanded states are stored in full. The partition function is summed in integers. Some
   of the cheapest open states are expanded together, and those are kept that one after the other would have been
   expanded too: up to the first that a new state or a new minimum comes before.
   compare_classes does all phases of the budget (24, 96, 192 expansions) of all shots in one launch: a block takes
   class after class, and the last one of a phase of a shot decides which classes go on. A class has one of ROOMS
   pieces of memory until its shot is done. Shots with a word longer than LONG columns, or with a class that needs
   more shared memory, are left to explore (_compare): one block per class and one launch per phase. That way also
   gives the corrections. Single shots use both, see single_classes.py.

The room for words and pairs is shared by the shots of a call: if it is not enough, those left out are done again
with fewer others. A shot that exceeds a capacity by itself is decided by the native code, counted in `fallbacks`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from ctypes import c_int64, c_void_p
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np

from feed import DecodingProblem, FreeEnergyConfig

from .arrays import COST_UNIT, ProblemArrays
from .kernels import compiled, get_kernel
from .native import Pools, _view, library, pointers
from .osd import MOST_FLIPPED, _opaque, _padded, _padded_moves, _pinned, _table
from .pairs import PairTables, pair_tables
from .reference import ReferenceEstimator
from .stages import EstimateBatch, UnsupportedProblem, WordBatch

SOURCE = Path(__file__).with_name("kernels") / "estimator.cu"
CAUSES = ("", "difference", "moves", "support", "words", "states", "pairs", "classes")  # enum Status
FAR = np.int64(1) << 50  # above every cost
SHOTS = 4096  # recombined together at most
WIDE = 512  # threads of a block if there are few classes
HEAD = 1 << 16  # bytes before the store of words, for what is copied to the GPU together with the words of a shot
SMALL = 4096  # words that are sorted as fast with fewer calls of NumPy
FIRST_EXPANSIONS = 24  # of every class with adaptive_valleys, as in the native code

_CHILDREN = ("out_cost", "out_hash", "out_label", "out_shot")  # of _PAIRS, as hand_over takes them
_HOST = ("PAIRS", "ALONE", "PART", "ROOMS")  # sizes that the kernels do not know

_TABLES = ("checks", "cost", "label", "key", "near_start", "near_move", "near_columns", "near_costs", "near_key",
           "move_columns", "move_costs", "move_key", "near_of", "cheap_start", "cheap",
           "pair_slots", "pair_moves", "lone_start", "lone_move",
           "rows", "filters", "about", "entries", "facts", "weight")
_PAIRS = (
    *_TABLES, "table", "first", "word", "support", "length", "record", "counters", "pairs", "parents",
    "salt", "parent_word", "parent_cost", "parent_hash", "parent_label", "parent_old", "new_hash",
    "new_shot", "status", "out_cost", "out_hash", "out_label", "out_shot", "out_record",
    "out_counters", ("shots", np.int32), ("num_new", np.int32), ("number", np.int32), ("heads", np.int32),
    ("chunks", np.int32), "staged", "target", "staged_words", "staged_length", "turns",
    ("begin", np.uint32), ("end", np.uint32), "queue", "origin",
)
_VALLEYS = (
    *_TABLES, "support", "length", "rooms", "num_seeds", "seed_word", "seed_cost", "seed_hash", "task", "reset",
    "out", "out_sum", "out_length", "out_support", ("expand_window", np.int64),
    ("collect_window", np.int64), ("max_expansions", np.int32), ("max_states", np.int32),
    ("num_words", np.int32),
)
_HEADER = np.dtype([("minimum", np.int64), *((name, np.int32) for name in
                    ("size", "expanded", "slots", "best", "status", "empty"))])
_CONTEST = (  # after the Valleys
    ("shots", np.int32), ("classes", np.int32), ("rooms", np.int32), ("phases", np.int32),
    ("first_expansions", np.int32), ("budget", np.int32), ("states", np.int32), ("gap", np.float64), "first", "shot",
    "slot", "first_seed", "order", "header", "sum", "score", "room", "pending", "initial", "ready", "counters",
    "empty_rooms", "ring", "winner",
)


def _struct(fields: tuple[Any, ...]) -> np.dtype:
    return np.dtype([(f, np.uintp) if isinstance(f, str) else f for f in fields], align=True)


@dataclass
class _Pool:
    """Distinct words of the shots, in the order (shot, cost, slot, discovery) once sorted."""

    shot: np.ndarray
    cost: np.ndarray
    slot: np.ndarray
    label: np.ndarray
    hash: np.ndarray
    word: np.ndarray  # number in the store on the GPU
    old: np.ndarray  # was a parent already

    def take(self, index: np.ndarray) -> _Pool:
        return _Pool(*(getattr(self, name)[index] for name in self.__dataclass_fields__))

    def append(self, other: _Pool) -> _Pool:
        return _Pool(*(np.concatenate([getattr(self, name), getattr(other, name)])
                       for name in self.__dataclass_fields__))

    def ordered(self) -> _Pool:
        return self.take(_order(self.shot, self.cost, self.slot))


class GpuEstimator:
    """The EstimatorStage of stages.py. Not thread-safe; use one object per thread."""

    def __init__(
        self,
        problem: DecodingProblem,
        config: FreeEnergyConfig | None = None,
        *,
        limits: dict[str, int] | None = None,
    ) -> None:
        self.arrays = a = ProblemArrays.from_problem(problem)
        self.config = c = config or FreeEnergyConfig()
        if c.valley_min or c.beta != 1.0:
            raise UnsupportedProblem("valley_min and other beta need the CPU estimator")
        if _cost(c.valley_collect_window) >= 1 << 27:  # CHANGE_BITS of the kernel
            raise UnsupportedProblem("valley_collect_window must be below 128")
        if a.m >= 1 << 15 or a.cost.max() >= 1 << 26:
            raise UnsupportedProblem("too many checks, or a prior out of range")
        self._reference = ReferenceEstimator(problem, c)
        self.config = c = replace(  # as FreeEnergyConfig does for the native code
            c, valley_cutoff=np.inf if c.valley_cutoff is None else c.valley_cutoff,
            lone_class_energy_limit=-np.inf if c.lone_class_energy_limit is None else c.lone_class_energy_limit)
        # classes within this cost of the cheapest word are explored. Without DEM stabilizers there is nothing to
        # explore: no class is, and the cheapest word wins, as in the native code
        self.cutoff = _cost(c.valley_cutoff) if a.num_moves else -1
        budget, states = c.valley_max_expansions, c.valley_max_states
        self._phases = 2 if c.adaptive_valleys else 1  # the last one doubles both
        self._budget, self._limit = budget, states
        moves, move_costs = _padded_moves(a)
        if moves.shape[1] > MOST_FLIPPED:
            raise UnsupportedProblem(f"a DEM stabilizer of more than {MOST_FLIPPED} mechanisms")
        pad = ((0, 0), (0, -moves.shape[1] % 4))  # vector loads
        moves, move_costs = np.pad(moves, pad, constant_values=-1), np.pad(move_costs, pad)
        keys = np.concatenate([a.key, [np.uint64(0)]])  # -1 of the padding: the last one
        move_key = np.bitwise_xor.reduce(keys[moves], axis=1)
        expansions, seeds = self._phases * budget, max(1, c.valley_max_seeds)
        size = {
            "M": a.m, "N": a.n, "WN": a.words, "MW": moves.shape[1], "NT": 256, "WARPS": 4,
            "HASH": 1 << 23, "WORDS": 1 << 17, "RECORDS": 1 << 21, "CAP": 512, "DMAX": 512, "PMAX": 128,
            "SEEDS": seeds, "STATES": self._phases * states + expansions + seeds + 1,
            "SLOTS": 2 * expansions + seeds + 1, "PAIRS": 1 << 24, "ALONE": 1 << 31, "PART": 1 << 23,
            "CLASSES": 1024, "AHEAD": 4,
            "SIFT": 255, "ROOMS": 2048, "LONG": 128, "QUEUE": 512, "KEPT": 128, "TEAM": 4, "SEATS": 4,
            "EARLIEST": 512,
            **(limits or {}),
        }  # PAIRS: of a pass, with several shots; ALONE: of one shot; PART: of a launch, which should end in a second
        # SIFT to EARLIEST: see kernels/estimator.cu; ROOMS: classes of compare_classes with memory
        # the entries of the moves in the lists of their columns, and those that cost little for a word with one of them
        owner, of = np.repeat(np.arange(a.n), np.diff(a.column_move_offsets)), a.column_moves
        near_of = np.zeros(moves.shape, np.int32)
        near_of[of, np.argmax(moves[of] == owner[:, None], axis=1)] = np.arange(len(of))
        cheap = np.flatnonzero(move_costs[of].sum(axis=1, dtype=np.int64) - 2 * a.cost[owner].astype(np.int64)
                               <= _cost(c.valley_collect_window))
        cheap_change = move_costs[of[cheap]].sum(axis=1, dtype=np.int64) - 2 * a.cost[owner[cheap]]
        cheap = cheap[np.lexsort((cheap, cheap_change, owner[cheap]))]
        cheap_change = move_costs[of[cheap]].sum(axis=1, dtype=np.int64) - 2 * a.cost[owner[cheap]]
        pairs = pair_tables(a)
        self._column = np.dtype(np.uint16 if a.n <= 1 << 16 else np.int32)
        row_bits, rows, filters, first_pair, entries = _rows(pairs, moves, move_costs, move_key, a.cost, self._column)
        size["ROW"], size["ROW_BITS"] = 1 << row_bits - 5, row_bits
        window = _cost(c.valley_collect_window)
        size["WEIGHTS"] = int(window < 1 << 24)
        level = np.minimum(np.maximum(cheap_change, 0) * 4 // (window + 1), 3)
        levels = np.cumsum([np.bincount(owner[cheap[level == k]], minlength=a.n) for k in range(4)], axis=0)
        cheap_start = np.concatenate([[0], np.cumsum(np.bincount(owner[cheap], minlength=a.n))]).astype(np.int32)
        about = np.stack([first_pair, len(entries) + cheap_start[:-1], levels[0] | levels[1] << 16,
                          levels[2] | levels[3] << 16], axis=1)
        alone = _entries(owner[cheap], None, of[cheap], moves, move_costs, move_key, a.cost, self._column)
        entries = np.concatenate([entries, _words(alone)])
        size["PAIR_BITS"] = pairs.bits
        size["VISITED"] = 1 << int(2 * size["STATES"] - 1).bit_length()
        checks = _padded(a.column_offsets, a.column_checks).astype(np.int16)
        size["DC"] = checks.shape[1]
        facts = np.hstack([a.cost.astype(np.int32)[:, None].view(np.int16), checks])
        facts = np.pad(facts, ((0, 0), (0, -facts.shape[1] % 8)), constant_values=-1)  # vector loads
        size["FACTS"] = facts.shape[1] // 4
        tables = (
            checks, a.cost.astype(np.int32), a.label,
            a.key, a.column_move_offsets.astype(np.int32), a.column_moves.astype(np.int32), moves[a.column_moves],
            move_costs[a.column_moves], move_key[a.column_moves], moves, move_costs, move_key,
            near_of, cheap_start,
            np.append(cheap, 0).astype(np.int32), pairs.slots, pairs.moves, pairs.lone_start, pairs.lone_move,
            rows, filters, about.astype(np.uint32).astype(np.int32), entries, facts,
            np.zeros(1, np.uint64),
        )
        most = int(np.diff(a.column_move_offsets).max())
        # numbers of the states and of the neighbours of one more, in a key with a cost below 2**35
        size["STATE_BITS"] = int(self._phases * states + size["CAP"] * most).bit_length()
        if size["STATE_BITS"] > 28 or budget < 1:
            raise UnsupportedProblem("the budget of the exploration is not supported")
        if not limits or "PMAX" not in limits:
            size["PMAX"] = 128 if most <= 64 else 512
        warp = (self._column.itemsize + 2) * size["DMAX"] + 8 * size["PMAX"] + max(
            2 * a.m, 8 * size["DMAX"], 4 * a.words)
        size["WARPS"] = min(4, 48_000 // warp)
        # struct Search: smaller tables if a set of columns is large, then the states expanded at once
        fixed = (self._column.itemsize + 12) * (size["CAP"] + size["MW"]) + 8 * size["PMAX"] + 16 * 512 + 300
        state = 4 * a.words + 80 + 8 * size["MW"]
        size["TRIES"] = next((x for x in (32768, 16384) if fixed + x // 4 + state <= 49_152), 0)
        if not size["WARPS"] or not size["TRIES"]:
            raise UnsupportedProblem("more shared memory than a block can have")
        size["AHEAD"] = max(1, min(size["AHEAD"], (49_152 - fixed - size["TRIES"] // 4) // state))
        self.size = size
        self._tables = {name: _table(table)
                        for name, table in zip(_TABLES, tables, strict=True)}
        sift = min(size.pop("SIFT"), max(1, (2**31 - 1) // max(1, int(a.cost.max()))))  # so that sums of costs fit

        def module(threads: int, **changes: Any) -> Any:
            defines = {**size, "NT": threads, **changes}
            return compiled(SOURCE.with_name("pairs.cu").read_text() + SOURCE.read_text(),
                            (*(f"-D{k}={v}" for k, v in defines.items() if k not in _HOST),
                             "-DCOLUMN=" + ("u16" if self._column == np.uint16 else "int")))

        many = {k: size.pop(k) for k in ("ROOMS", "LONG", "QUEUE", "KEPT", "TEAM", "SEATS", "EARLIEST")}
        many["VISITED"] = 1 << int(1.25 * size["STATES"]).bit_length()
        many["ROOM_CAP"] = many["LONG"]
        size["ROOM_CAP"] = size["CAP"]
        # struct Crew: fewer warps if a set of columns is large; one always fits where explore does
        warp = (4 * a.words + 36 * size["ROW"] + (self._column.itemsize + 1) * (many["LONG"] + size["MW"])
                + 16 * many["KEPT"] + 760)
        many["TEAM"] = max(1, min(many["TEAM"], (49_152 - 8 * many["QUEUE"] - 4 * many["EARLIEST"] - 512) // warp))
        self._room_type = _room({**size, **many}, self._column)
        rooms = max(64, min(many["ROOMS"], (1 << 30) // self._room_type.itemsize))
        many["ROOMS"] = 1 << int(rooms).bit_length() - 1  # a power of 2: the numbers of a ring may overflow
        modules = [module(threads) for threads in (size["NT"], WIDE)]
        self._many = many
        self._compare_classes = get_kernel(module(32 * many["TEAM"], **many), "compare_classes")
        self._sift = get_kernel(module(32, SIFT=sift), "sift_pairs")
        self._queue = cp.empty(min(size["PART"], max(size["PAIRS"], size["ALONE"])), np.uint32)
        self._enter, self._combine, self._find_origins, self._hand_over, self._fetch = (
            get_kernel(modules[0], name)
            for name in ("enter_words", "combine_pairs", "find_origins", "hand_over", "fetch_words"))
        self._explore_classes, self._explore_few = (get_kernel(module, "explore") for module in modules)
        if size["WEIGHTS"]:
            self._tables["weight"] = _weights(window, get_kernel(modules[0], "fill_weights"))
        self._processors = cp.cuda.Device().attributes["MultiProcessorCount"]
        words, records, cap = size["WORDS"], size["RECORDS"], size["CAP"]
        support = cp.empty(HEAD + words * cap * self._column.itemsize, np.uint8)  # the head: for single_estimate.py
        self._store = {
            "table": cp.empty(size["HASH"], np.uint64), "first": cp.empty(size["HASH"], np.uint32),
            "word": cp.empty(size["HASH"], np.uint32), "support": support[HEAD:].view(self._column).reshape(words, cap),
            "length": cp.empty(words, np.int32), "record": cp.empty(2 * records, np.uint32),
        }
        self._keys = size["HASH"]  # in the table: to be cleared
        self._found = {
            "out_cost": _pinned((words,), np.int64), "out_hash": _pinned((words,), np.uint64),
            "out_label": _pinned((words,), np.uint64), "out_shot": _pinned((words,), np.int32),
            "out_record": _pinned((max(records, words), 2), np.uint32), "out_counters": _pinned((5,), np.uint32),
            "status": _pinned((SHOTS,), np.int32),
        }
        self._children = {name: cp.empty(words, self._found[name].dtype) for name in _CHILDREN}
        self._children["origin"] = cp.empty(words, np.uint32)
        self._args = {}
        for kind, fields in (("pairs", _PAIRS), ("valleys", _VALLEYS)):
            self._args[kind] = np.zeros((), _struct(fields))
            for name, table in self._tables.items():
                self._args[kind][name] = table.data.ptr
        for name, array in self._store.items():
            self._args["pairs"][name] = array.data.ptr
        for name in ("support", "length"):
            self._args["valleys"][name] = self._store[name].data.ptr
        for name, buffer in self._found.items():
            self._args["pairs"][name] = buffer.ctypes.data
        windows = (c.valley_expand_window, c.valley_collect_window)
        self._args["valleys"]["expand_window"], self._args["valleys"]["collect_window"] = map(_cost, windows)
        self._args["contest"] = np.zeros((), _struct((("v", self._args["valleys"].dtype), *_CONTEST)))
        self._classes = 0  # capacity of the arrays of the exploration
        self._contest_store: dict[str, cp.ndarray] = {
            "counters": cp.zeros(5, np.uint32), "initial": cp.empty(SHOTS, np.int32)}
        self._num_rooms = self._contest_classes = 0  # capacities of its other arrays
        self._winner = _pinned((SHOTS,), np.int32)
        self._uploads = _Uploads()
        self._rng = np.random.default_rng(0)
        self._parents = max(2, c.recombination_parents)
        # and the cheapest word of so many other classes; 1 << 40: all
        self._classes_beside = 1 << 40 if c.recombination_classes is None else c.recombination_classes
        self._pools = _Pools(self._parents, self._classes_beside, seeds, self.cutoff)
        self.fallbacks = 0
        self.fallback_causes: Counter[str] = Counter()
        self.trace: list[dict[str, Any]] | None = None  # for the tests: pools and explored classes

    # ---- EstimatorStage --------------------------------------------------------------------------

    def run(self, words: WordBatch, *, corrections: bool = False) -> EstimateBatch:
        if self._pools is not None and words.on_gpu and not corrections and self.trace is None:  # None: in a test
            return self._run_native(words)
        c, shots, start = self.config, len(words.start) - 1, words.start[:-1]
        shot = np.repeat(np.arange(shots), np.diff(words.start))
        # the first of the cheapest words of each shot
        lead = np.flatnonzero(words.cost == np.minimum.reduceat(words.cost, start)[shot])
        lead = lead[np.diff(shot[lead], prepend=-1) != 0]
        cost, label = words.cost[lead], words.label[lead]
        out = EstimateBatch(label, np.zeros(shots, bool), None)
        # nothing to compare if all words are equal
        settled = np.logical_and.reduceat(words.hash == words.hash[lead][shot], start)
        if c.margin_gate > 0:
            second = np.where(words.label == label[shot], FAR, words.cost)
            second = np.minimum.reduceat(second, start)
            settled |= np.where(second == FAR, cost / COST_UNIT < c.lone_class_energy_limit,
                                (second - cost) / COST_UNIT > c.margin_gate)
        if corrections:
            support, length = words.supports(lead)
            out.supports = [row[:size].copy() for row, size in zip(support, length, strict=True)]
        todo = np.flatnonzero(~settled)
        for part in self._chunks(words, todo):
            self._explore(words, shot, part, out)
        return out

    def _run_native(self, words: WordBatch) -> EstimateBatch:
        """The same with the host side of batch.cpp."""
        out = self.settle(words)
        todo = np.flatnonzero(out.explored)
        for part in self._chunks(words, todo):
            self._explore_native(words, part, out)
        return out

    def settle(self, words: WordBatch) -> EstimateBatch:
        """The margin gate alone, on the host: the class of the cheapest word of each shot, which is final unless
        `explored`. The shots left are faster in run() if many of them come together."""
        c, shots = self.config, len(words.start) - 1
        out = EstimateBatch(np.empty(shots, np.uint64), np.empty(shots, bool), None)
        library().settle(shots, *pointers(words.start, words.cost, words.label, words.hash), c.margin_gate,
                         c.lone_class_energy_limit, *pointers(out.label, out.explored))
        return out

    def _chunks(self, words: WordBatch, todo: np.ndarray) -> Iterator[np.ndarray]:
        """The shots in parts whose words leave most of the store to their children."""
        before = np.concatenate([[0], np.cumsum(np.diff(words.start)[todo])])
        first = 0
        while first < len(todo):
            last = int(np.searchsorted(before, before[first] + self.size["WORDS"] // 2, "right")) - 1
            last = min(max(last, first + 1), first + SHOTS)
            yield todo[first:last]
            first = last

    def _explore_native(self, words: WordBatch, todo: np.ndarray, out: EstimateBatch) -> None:
        pools, shots = self._pools, len(todo)
        assert words.on_gpu
        failed, label = np.zeros(shots, np.int32), out.label[todo]
        index, shot = pools.start(todo, words.start, words.cost, words.label, words.hash)
        if len(index) > self.size["WORDS"]:
            failed[:] = CAUSES.index("words")
        else:
            count, (address, length) = len(index), words.on_gpu(index)
            failed[shot[length > self.size["CAP"]]] = CAUSES.index("support")
            salt = self._enter_words(shots, (address, length), True, words.hash[index], shot)
            for _ in range(self.config.recombination_passes):
                pairs, parents = pools.parents(self.size["PAIRS" if shots > 1 else "ALONE"], failed)
                if not pairs:
                    break
                total = self._combine_parents(shots, count, pairs, salt, parents, failed)
                if total == count:
                    break
                pools.children(count, total, 0, self._found, failed)
                count = total
            left = self._contest(failed, label)
            of, class_label, slot, *seeds = pools.classes(np.where(left, failed, 1).astype(np.int32), label)
            seeds = dict(zip(("num_seeds", "seed_word", "seed_cost", "seed_hash"), seeds, strict=True))
            for part in self._parts(of, failed):
                for i, x, _ in self._compare(of[part], class_label[part], slot[part],
                                             {k: v[part] for k, v in seeds.items()}, failed, False):
                    label[i] = x
            out.label[todo] = label
        self._fall_back(words, todo, failed, out)

    # ---- host side -------------------------------------------------------------------------------

    def _explore(self, words: WordBatch, shot: np.ndarray, todo: np.ndarray, out: EstimateBatch) -> None:
        """FEED beyond the margin gate, for a few shots with at least two distinct words each."""
        local = np.full(len(words.start) - 1, -1)
        local[todo] = np.arange(len(todo))
        index = np.flatnonzero(local[shot] >= 0)
        # the first of equal words
        s, h = local[shot[index]], words.hash[index]
        index = index[np.sort(_first_of_each(s, h))]
        s = local[shot[index]]
        out.explored[todo] = True
        failed = np.zeros(len(todo), np.int32)
        size = self.size["WORDS"]
        if len(index) > size:
            failed[:] = CAUSES.index("words")
            return self._fall_back(words, todo, failed, out)
        pool = _Pool(s, words.cost[index], index - words.start[shot[index]], words.label[index],
                     words.hash[index], np.arange(len(index)), np.zeros(len(index), bool))
        pool = self._recombine(pool, words, index, failed)
        winner = np.full(len(todo), -1)
        first = np.flatnonzero(np.diff(pool.shot, prepend=-1))
        winner[pool.shot[first]] = pool.word[first]
        out.label[todo[pool.shot[first]]] = pool.label[first]
        chosen = self._valleys(pool, failed, out.supports is not None)
        for i, label, support in chosen:
            out.label[todo[i]] = label
            if out.supports is not None:
                out.supports[todo[i]] = support
                winner[i] = -1
        if out.supports is not None:
            rows = np.flatnonzero((winner >= 0) & (failed == 0))
            numbers = cp.asarray(winner[rows])
            support = self._store["support"][numbers].get()
            length = self._store["length"][numbers].get()
            for i, row, size in zip(rows, support, length, strict=True):
                out.supports[todo[i]] = row[:size].astype(np.int32)
        self._fall_back(words, todo, failed, out)

    def _fall_back(
        self, words: WordBatch, todo: np.ndarray, failed: np.ndarray, out: EstimateBatch
    ) -> None:
        shots = todo[failed != 0]
        if not len(shots):
            return
        # the room for words and pairs is shared: once more with fewer shots
        crowded = np.isin(failed, [CAUSES.index("words"), CAUSES.index("pairs")])
        if len(todo) > 1 and crowded.any():
            again, shot = todo[crowded], np.repeat(np.arange(len(words.start) - 1), np.diff(words.start))
            for part in np.array_split(again, min(len(again), 4)):
                self._explore(words, shot, part, out)
            return self._fall_back(words, todo[~crowded], failed[~crowded], out)
        self.fallbacks += len(shots)
        self.fallback_causes.update(CAUSES[k] for k in failed[failed != 0])
        index = np.concatenate([np.arange(words.start[s], words.start[s + 1]) for s in shots])
        start = np.concatenate([[0], np.cumsum(words.start[shots + 1] - words.start[shots])])
        few = WordBatch(start, words.cost[index], words.label[index], words.hash[index],
                        lambda k: words.supports(index[k]))
        found = self._reference.run(few, corrections=out.supports is not None)
        out.label[shots], out.explored[shots] = found.label, found.explored
        if out.supports is not None and found.supports is not None:
            for s, support in zip(shots, found.supports, strict=True):
                out.supports[s] = support

    def _recombine(
        self, pool: _Pool, words: WordBatch, index: np.ndarray, failed: np.ndarray
    ) -> _Pool:
        """The pool with the children, in order; without the shots that failed."""
        shots = len(failed)
        source = (words.on_gpu or words.supports)(index)  # addresses, or the supports
        length = source[1]
        if length.max() > self.size["CAP"]:
            failed[pool.shot[length > self.size["CAP"]]] = CAUSES.index("support")
        passes = self.config.recombination_passes
        salt = self._enter_words(shots, source, words.on_gpu is not None, pool.hash, pool.shot.astype(np.int32))
        pool = pool.ordered()
        count = len(length)  # words in the store
        for _ in range(passes):
            pool = pool.take(failed[pool.shot] == 0)
            if not len(pool.shot):
                break
            # the cheapest words, and the cheapest one of each of the next classes
            start = np.searchsorted(pool.shot, np.arange(shots + 1))
            chosen = np.arange(len(pool.shot)) - start[pool.shot] < self._parents
            chosen[_first_of_each(pool.shot, pool.label)] = True
            before = np.concatenate([[0], np.cumsum(chosen)])
            chosen &= before[:-1] - before[start[pool.shot]] < self._parents + self._classes_beside
            fresh = np.bincount(pool.shot[chosen & ~pool.old], minlength=shots) > 0
            chosen &= fresh[pool.shot]
            parents = pool.take(chosen)
            number = np.bincount(parents.shot, minlength=shots)
            pairs = number * (number - 1) // 2
            room = self.size["PAIRS" if shots > 1 else "ALONE"]
            if pairs.sum() > room or number.max() > 1 << 16:
                over = (np.cumsum(pairs) > room) | (number > 1 << 16)
                failed[over & (pairs > 0)] = CAUSES.index("pairs")
                parents = parents.take(~over[parents.shot])
                number[over] = pairs[over] = 0
            if not pairs.sum():
                break
            pool.old = np.where(fresh[pool.shot], chosen, pool.old)  # a parent of the last pass
            first_parent = np.concatenate([[0], np.cumsum(number)])
            total = self._combine_parents(shots, count, int(pairs.sum()), salt, {
                "pairs": np.concatenate([[0], np.cumsum(pairs)]), "parents": first_parent.astype(np.int32),
                "parent_word": parents.word.astype(np.int32), "parent_cost": parents.cost,
                "parent_hash": parents.hash, "parent_label": parents.label, "parent_old": parents.old,
            }, failed)
            if total == count:
                break
            pair = self._found["out_record"].reshape(-1)[count:total]
            found = {k: self._found[k][count:total] for k in ("out_shot", "out_cost", "out_label", "out_hash")}
            order = np.lexsort((pair, found["out_shot"]))
            s = found["out_shot"][order].astype(np.int64)
            good = failed[s] == 0
            order, s = order[good], s[good]
            u, v = (first_parent[s] + part for part in (pair[order] >> 16, pair[order] & 0xFFFF))
            children = _Pool(
                s, found["out_cost"][order], np.minimum(parents.slot[u], parents.slot[v]),
                found["out_label"][order], found["out_hash"][order], count + order,
                np.zeros(len(order), bool),
            )
            count = total
            pool = pool.append(children).ordered()
        pool = pool.take(failed[pool.shot] == 0)
        if self.trace is not None:
            self.trace.append({"pool": pool})
        return pool

    def _valleys(
        self, pool: _Pool, failed: np.ndarray, corrections: bool
    ) -> list[tuple[int, np.uint64, np.ndarray | None]]:
        """Shot, class and best word of the shots that have at least two classes to compare."""
        if not len(pool.shot):
            return []
        seeds = self.size["SEEDS"]
        # by class, and within a class in the order of the pool
        key = _mixed(pool.shot, pool.label)
        order = np.argsort(key)
        fresh = np.r_[True, np.diff(key[order]) != 0]
        order = np.sort((np.cumsum(fresh) << 32) | order) & 0xFFFFFFFF
        begin = np.flatnonzero(fresh)
        lead = order[begin]  # the cheapest word of each class
        lowest = np.full(len(failed), FAR)
        np.minimum.at(lowest, pool.shot, pool.cost)
        open_ = pool.cost[lead] <= lowest[pool.shot[lead]] + self.cutoff
        compared = np.bincount(pool.shot[lead[open_]], minlength=len(failed)) > 1
        keep = np.flatnonzero(open_ & compared[pool.shot[lead]])
        if not len(keep):
            return []
        keep = keep[np.argsort(lead[keep])]  # classes by shot, then in the order of their cheapest words
        size = np.diff(np.append(begin, len(order)))[keep]
        slot = np.minimum.reduceat(pool.slot[order], begin)[keep]
        lead, begin = lead[keep], begin[keep]
        shot = pool.shot[lead]
        place = begin[:, None] + np.minimum(np.arange(seeds), size[:, None] - 1)
        seed = order[place]
        seeds_of = {
            "num_seeds": np.minimum(size, seeds).astype(np.int32), "seed_word": pool.word[seed].astype(np.int32),
            "seed_cost": pool.cost[seed], "seed_hash": pool.hash[seed],
        }
        out: list[tuple[int, np.uint64, np.ndarray | None]] = []
        for part in self._parts(shot, failed):
            out += self._compare(shot[part], pool.label[lead[part]], slot[part],
                                 {k: v[part] for k, v in seeds_of.items()}, failed, corrections)
        return out

    def _compare(
        self, shot: np.ndarray, label: np.ndarray, slot: np.ndarray, seeds: dict[str, np.ndarray], failed: np.ndarray,
        corrections: bool,
    ) -> list[tuple[int, np.uint64, np.ndarray | None]]:
        """The best class of each shot. seeds: of every class, for the kernel."""
        classes = len(shot)
        self._reserve(classes)
        score, everyone = np.zeros(classes), np.arange(classes)
        result = self._valley_out["out"]

        def advance(some: np.ndarray, expansions: int, states: int, reset: np.ndarray) -> None:
            if not len(some):
                return
            few = len(some) <= self._processors
            kernel, threads = (self._explore_few, WIDE) if few else (self._explore_classes, self.size["NT"])
            self._launch(kernel, self._args["valleys"], len(some), threads, {
                **seeds, "task": some.astype(np.int32), "reset": reset.astype(np.uint8),
            }, {"max_expansions": expansions, "max_states": states})
            self._uploads.synchronize()
            with np.errstate(divide="ignore"):
                score[some] = (np.log(self._valley_out["out_sum"][some])
                               - result["minimum"][some] / COST_UNIT)
            bad = some[result["status"][some] != 0]
            failed[shot[bad]] = result["status"][bad]

        def ranking() -> np.ndarray:
            """Classes by shot, the best first: by score, slot, order of discovery."""
            return np.lexsort((slot, -score, shot))

        begin = np.flatnonzero(np.diff(shot, prepend=-1))
        group = np.repeat(np.arange(len(begin)), np.diff(np.append(begin, classes)))
        fresh = np.ones(classes, bool)
        if self._phases == 1:
            advance(everyone, self._budget, self._limit, fresh)
        else:
            advance(everyone, FIRST_EXPANSIONS, self._limit, fresh)
            initial = ranking()[begin]
            near = score >= (score[initial] - self.config.adaptive_gap)[group]
            more = np.flatnonzero(near & (result["empty"][:classes] == 0)
                                  & (result["size"][:classes] < self._limit))
            advance(more, self._budget, self._limit, ~fresh[more])
            order = ranking()
            a, b = order[begin], order[begin + 1]
            deep = (initial != a) | (score[a] - score[b] < 1.5)
            both = np.concatenate([a[deep], b[deep]])
            # a full table of states may have cut an expansion short: start again
            full = result["size"][both] >= self._limit
            again = full | (result["empty"][both] == 0)
            advance(both[again], 2 * self._budget, 2 * self._limit, full[again])
        best = ranking()[begin]
        if self.trace is not None:
            self.trace.append({"shot": shot, "label": label, "score": score.copy(),
                               "classes": result[:classes].copy()})
        out = []
        if not corrections:
            return [(i, x, None) for i, x in zip(shot[best].tolist(), label[best], strict=True)]
        for i in best:
            columns = self._valley_out["out_support"][i, : self._valley_out["out_length"][i]]
            unique, count = np.unique(columns, return_counts=True)
            out.append((int(shot[i]), label[i], unique[count == 1].astype(np.int32)))
        return out

    def _parts(self, shot: np.ndarray, failed: np.ndarray) -> Iterator[slice]:
        """The classes of as many shots at a time as there is room for."""
        members = np.bincount(shot, minlength=len(failed))
        first = 0
        while first < len(shot):
            last = first
            while last < len(shot) and last + members[shot[last]] - first <= self.size["CLASSES"]:
                last += members[shot[last]]
            if last == first:
                failed[shot[first]] = CAUSES.index("classes")
                last += members[shot[first]]
            else:
                yield slice(first, last)
            first = last

    # ---- device ----------------------------------------------------------------------------------

    def _enter_words(
        self, shots: int, source: tuple[np.ndarray, np.ndarray], on_gpu: bool, hash: np.ndarray, shot: np.ndarray
    ) -> np.ndarray:
        """The words of the call into the store; the salt of the shots. source: addresses or supports, and lengths."""
        cap, args, length = self.size["CAP"], self._args["pairs"], source[1]
        if self._keys > self.size["HASH"] // 4:
            for name in ("table", "first"):
                self._store[name].data.memset_async(0xFF, self._store[name].nbytes)
            self._keys = 0
        salt = self._rng.integers(0, 1 << 64, shots, np.uint64)
        self._found["status"][:shots] = 0
        # rows of the store: the kernels read words from there only
        if on_gpu:
            sources = map(np.uint64, self._uploads.send(list(source)))
            self._fetch((-(-len(length) // 8),), (256,), (
                *sources, np.int32(len(length)), self._store["support"], self._store["length"]))
        else:
            rows = self._uploads.reserve((len(length), cap), self._column)
            width = min(source[0].shape[1], cap)
            rows[:, :width] = source[0][:, :width]
            self._uploads.copy(rows, self._store["support"])
            self._uploads.copy(length, self._store["length"])
        if self.config.recombination_passes > 0:
            self._launch(self._enter, args, max(1, min(len(length) // 256, 64)), 256, {
                "salt": salt, "new_hash": hash, "new_shot": shot}, {"shots": shots, "num_new": len(length)})
            self._keys += 2 * len(length)
        return salt

    def _combine_parents(self, shots: int, count: int, pairs: int, salt: np.ndarray, parents: dict[str, np.ndarray],
                         failed: np.ndarray) -> int:
        """The words in the store after a pass, count before it. The first pair of each: out_record, flat."""
        args = self._args["pairs"]
        self._send(args, {"counters": np.array([0, count, 0, 0, 0, 0, 0], np.uint32), "salt": salt, **parents},
                   {"shots": shots})
        host = [np.uint64(self._found[name].ctypes.data) for name in _CHILDREN]
        for name in _CHILDREN:
            args[name] = self._children[name].data.ptr
        args["queue"], args["origin"] = self._queue.data.ptr, self._children["origin"].data.ptr
        try:
            self._launch_pairs(args, pairs)
            self._find_origins((2 * self._processors,), (256,), (_opaque(args),))
            self._hand_over((8,), (256,), (_opaque(args), *host, np.uint32(count)))
        finally:  # as single_estimate.cpp needs them, also after Ctrl-C
            for name, pointer in zip(_CHILDREN, host, strict=True):
                args[name] = pointer
            args["begin"] = args["end"] = args["queue"] = args["origin"] = 0
        self._uploads.synchronize()
        failed[:] = np.where(failed, failed, self._found["status"][:shots])
        _, total, _, keys = map(int, self._found["out_counters"][:4])
        self._keys += keys
        return min(total, self.size["WORDS"])

    def _launch_pairs(self, args: np.ndarray, pairs: int) -> None:
        # one launch after the other, each for a part of the pairs
        for begin in range(0, pairs, self.size["PART"]):
            if begin:  # the next pair, and the queue
                stream = cp.cuda.get_current_stream().ptr
                cp.cuda.runtime.memsetAsync(int(args["counters"]), 0, 4, stream)
                cp.cuda.runtime.memsetAsync(int(args["counters"]) + 20, 0, 8, stream)
            args["begin"], args["end"] = begin, min(pairs, begin + self.size["PART"])
            blocks = int(args["end"]) - begin
            self._sift((min(-(-blocks // 4), 24 * self._processors),), (32,), (_opaque(args),))
            self._combine((min(-(-blocks // self.size["WARPS"]), 4 * self._processors),), (32 * self.size["WARPS"],),
                          (_opaque(args),))

    def _contest(self, failed: np.ndarray, label: np.ndarray) -> np.ndarray:
        """Compares the classes of the shots in the pools by one launch. Sets label to that of the cheapest word or the
        best class of each shot; returns the shots that are left to _compare."""
        left = np.zeros(len(failed), bool)
        # the classes of a shot must fit into the rooms, as they wait there for each other
        index, first, shot, slot, class_label, first_seed, *seeds = self._pools.contest(
            failed, label, min(self.size["CLASSES"], self._many["ROOMS"]))
        shots, classes, many = len(index), len(shot), self._many
        store, args = self._contest_store, self._args["contest"]
        left[self._pools.crowded] = True
        if not shots:
            return left
        # a capacity is set when all arrays are there: if the memory does not suffice, the next call allocates them again
        if self._num_rooms < min(classes, many["ROOMS"]):  # one per class is enough
            rooms = min(many["ROOMS"], max(64, 1 << int(classes).bit_length()))
            self._num_rooms = 0
            store.pop("rooms", None)
            store["rooms"] = cp.zeros(rooms * self._room_type.itemsize, np.uint8)  # nothing is visited
            store["empty_rooms"] = cp.arange(rooms, dtype=np.uint32)
            store["ring"] = cp.asarray([0, 0, rooms], np.uint32)
            self._num_rooms = rooms
        if self._contest_classes < classes:
            self._contest_classes = 0
            for name, width, kind in (("header", _HEADER.itemsize, np.uint8), ("sum", 1, np.float64),
                                      ("score", 1, np.float64), ("room", 1, np.int32), ("ready", 2, np.uint32)):
                store[name] = cp.empty(2 * classes * width, kind)
            self._contest_classes = 2 * classes
        store["counters"].data.memset_async(0, 20)
        store["ready"].data.memset_async(0xFF, 8 * classes)
        args["v"] = self._args["valleys"]
        args["v"]["rooms"] = store["rooms"].data.ptr
        for name in store.keys() - {"rooms"}:
            args[name] = store[name].data.ptr
        args["winner"] = self._winner.ctypes.data
        names = ("first", "shot", "slot", "first_seed", "order", "pending", "seed_word", "seed_cost", "seed_hash")
        # in one piece: the next one may take the place of this one before the launch
        addresses = self._uploads.send([first, shot, slot, first_seed, self._pools.order, np.diff(first), *seeds])
        for name, pointer in zip(names, addresses, strict=True):
            (args["v"] if name in ("seed_word", "seed_cost", "seed_hash") else args)[name] = pointer
        for name, value in (("shots", shots), ("classes", classes), ("rooms", self._num_rooms), ("phases", self._phases),
                            ("first_expansions", FIRST_EXPANSIONS), ("budget", self._budget), ("states", self._limit),
                            ("gap", self.config.adaptive_gap)):
            args[name] = value
        blocks = min(classes, many["SEATS"] * self._processors)
        self._compare_classes((blocks,), (32 * many["TEAM"],), (_opaque(args),))
        self._uploads.synchronize()
        winner = self._winner[:shots]
        done = winner >= 0
        label[index[done]] = class_label[winner[done]]
        left[index[~done]] = True
        return left

    def _reserve(self, classes: int) -> None:
        if classes <= self._classes:
            return
        s, classes = self.size, min(self.size["CLASSES"], max(classes, 64, 2 * self._classes))
        self._room = _room(s, self._column)
        rooms = cp.zeros(classes * self._room.itemsize, np.uint8)
        valley_out = {
            "out": _pinned((classes,), _HEADER), "out_sum": _pinned((classes,), np.float64),
            "out_length": _pinned((classes,), np.int32),
            "out_support": _pinned((classes, s["CAP"] + s["MW"]), self._column),
        }
        # only now: if the memory did not suffice, the next call allocates them again
        self._classes, self._rooms, self._valley_out = classes, rooms, valley_out
        self._args["valleys"]["rooms"] = rooms.data.ptr
        for name, buffer in valley_out.items():
            self._args["valleys"][name] = buffer.ctypes.data

    def _launch(
        self, kernel: Any, args: np.ndarray, blocks: int, threads: int, arrays: dict[str, np.ndarray],
        numbers: dict[str, int],
    ) -> None:
        self._send(args, arrays, numbers)
        kernel((blocks,), (threads,), (_opaque(args),))

    def _send(self, args: np.ndarray, arrays: dict[str, np.ndarray], numbers: dict[str, int]) -> None:
        for name, pointer in zip(arrays, self._uploads.send(list(arrays.values())), strict=True):
            args[name] = pointer
        for name, value in numbers.items():
            args[name] = value


def _room(s: dict[str, int], column: np.dtype) -> np.dtype:
    """struct Room of the kernels."""
    room = np.dtype([
        ("visited", np.uint64, s["VISITED"]), ("cost", np.int64, s["STATES"]), ("open", np.int64, s["STATES"]),
        ("state", [("hash", np.uint64), ("from", np.int32), ("move", np.int32)], s["STATES"]),
        ("header", _HEADER), ("use", np.uint32), ("seeds", np.int32), ("word", np.int32, s["SEEDS"]),
        ("length", np.int32, s["SLOTS"]), ("stored", column, (s["SLOTS"], s["ROOM_CAP"]))], align=True)
    return np.dtype({"names": room.names, "formats": [room[name] for name in room.names],
                     "offsets": [room.fields[name][1] for name in room.names],
                     "itemsize": -(-room.itemsize // 16) * 16})  # states are loaded as vectors


class _Pools(Pools):
    def contest(self, failed: np.ndarray, label: np.ndarray, most: int) -> tuple[np.ndarray, ...]:
        """Sets label; the arrays of struct Contest in batch.cpp. crowded: the shots with more than `most` classes.
        order: in which the classes are started."""
        function = self._library.pools_contest
        function.restype, function.argtypes = None, [c_void_p, c_int64, c_void_p, c_void_p, c_int64, c_void_p]
        out = np.zeros(15, np.int64)
        function(self._pools, len(failed), *pointers(failed, label), most, *pointers(out))
        (shots, classes, seeds, crowded), at = out[:4].tolist(), out[4:].tolist()
        fields = ((shots, np.int64), (shots + 1, np.int32), (classes, np.int32), (classes, np.int32), (classes, np.uint64),
                  (classes + 1, np.int32), (seeds, np.int32), (seeds, np.int64), (seeds, np.uint64), (crowded, np.int32),
                  (classes, np.int32))
        *views, self.crowded, self.order = (_view(a, count, dtype) for a, (count, dtype) in zip(at, fields, strict=True))
        return tuple(views)


class _Uploads:
    """Copies of host arrays on the GPU that live until the next synchronize(), and that of reserve() if there is no room:
    all arrays of a launch have to come by one send()."""

    def __init__(self, size: int = 1 << 22) -> None:
        self._resize(size)

    def _resize(self, size: int) -> None:
        self._host, self._device = _pinned((size,), np.uint8), cp.empty(size, np.uint8)  # both or none
        self._used = 0

    def reserve(self, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        """An uninitialized host array for copy()."""
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if self._used + size > len(self._host):
            self.synchronize()
            if size > len(self._host):
                self._resize(2 * size)
        start = self._used
        self._used += -(-size // 16) * 16
        return self._host[start : start + size].view(dtype).reshape(shape)

    def copy(self, array: np.ndarray, target: cp.ndarray) -> None:
        """To the start of a device array. Arrays that reserve() did not make are staged."""
        if not np.may_share_memory(array, self._host):
            staged = self.reserve(array.shape, array.dtype)
            staged[...] = array
            array = staged
        target.data.copy_from_host_async(array.ctypes.data, array.nbytes)

    def send(self, arrays: list[np.ndarray]) -> list[int]:
        """One copy of all arrays; their addresses."""
        sizes = [-(-array.nbytes // 16) * 16 for array in arrays]
        block = self.reserve((sum(sizes),), np.uint8)
        offsets = np.cumsum([0, *sizes[:-1]])
        for offset, array in zip(offsets, arrays, strict=True):
            block[offset : offset + array.nbytes] = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        start = block.ctypes.data - self._host.ctypes.data
        device = self._device.data + start
        device.copy_from_host_async(block.ctypes.data, block.nbytes)
        return [device.ptr + int(offset) for offset in offsets]

    def synchronize(self) -> None:
        cp.cuda.get_current_stream().synchronize()
        self._used = 0


def _cost(value: float) -> int:
    """to_cost of the native code, limited to values that leave room for a sum."""
    return int(np.floor(min(value * COST_UNIT, float(FAR)) + 0.5))


def _first_of_each(shot: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Index of the first word of every value of every shot, in no particular order."""
    if len(shot) < SMALL:
        order = np.lexsort((value, shot))
        s, x, first = shot[order], value[order], np.ones(len(order), bool)
        first[1:] = (s[1:] != s[:-1]) | (x[1:] != x[:-1])
        return order[first]
    key = _mixed(shot, value)
    order = np.argsort(key)
    return np.minimum.reduceat(order, np.flatnonzero(np.r_[True, np.diff(key[order]) != 0]))


def _mixed(shot: np.ndarray, value: np.ndarray) -> np.ndarray:
    """One 64-bit number for a shot and a 64-bit value. Different ones agree with a probability of 2**-64."""
    x = value.astype(np.uint64) + shot.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        x = (x ^ (x >> np.uint64(shift))) * np.uint64(factor)
    return x ^ (shot.astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93))


def _order(shot: np.ndarray, cost: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """np.lexsort((slot, cost, shot)) of numbers that are not negative; the sort of one key is much faster."""
    if len(shot) < SMALL:
        return np.lexsort((slot, cost, shot))
    bits = [int(x.max()).bit_length() for x in (cost, slot)]
    if int(shot.max()).bit_length() + sum(bits) > 63:
        return np.lexsort((slot, cost, shot))
    key = (shot.astype(np.int64) << sum(bits)) | (cost << bits[1]) | slot
    order = np.argsort(key)
    key = key[order]
    same = key[1:] == key[:-1]
    if same.any():  # equal keys in the order of their indices
        some = np.flatnonzero(np.r_[same, False] | np.r_[False, same])
        order[some] = order[some][np.lexsort((order[some], key[some]))]
    return order


def _entries(c: np.ndarray, d: np.ndarray | None, move: np.ndarray, moves: np.ndarray, move_costs: np.ndarray,
             move_key: np.ndarray, cost: np.ndarray, column: np.dtype) -> np.ndarray:
    """struct Entry of the kernels for moves with the columns c, and d."""
    width = moves.shape[1]
    head = width * column.itemsize
    out = np.zeros(len(move), np.dtype({
        "names": ["other", "more", "change", "move", "first", "next", "key"],
        "formats": [(column, width - 1), column, np.int32, np.int32, np.int32, np.int32, np.uint64],
        "offsets": [0, head - column.itemsize, head, head + 4, head + 8, head + 12, head + 16],
        "itemsize": -(-(head + 24) // 16) * 16}))
    if not len(move):
        return out
    of, c = moves[move], c[:, None]
    other = (of >= 0) & (of != c) & (True if d is None else of != d[:, None])
    of = np.take_along_axis(np.where(other, of, c), np.argsort(~other, axis=1, kind="stable"), axis=1)
    change = move_costs[move].sum(axis=1, dtype=np.int64) - 2 * cost[c[:, 0]].astype(np.int64)
    if d is None:
        out["other"] = of[:, : width - 1]
    else:
        out["other"][:, 0], out["other"][:, 1:] = d, of[:, : width - 2]
        change -= 2 * cost[d].astype(np.int64)
    out["change"], out["move"], out["key"] = change, move, move_key[move]
    return out


def _rows(pairs: PairTables, moves: np.ndarray, move_costs: np.ndarray, move_key: np.ndarray, cost: np.ndarray,
          column: np.dtype) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Of struct Problem in the kernels: ROW_BITS, rows, filters, the first entry of each column, entries of the pairs."""
    n, found = len(cost), pairs.slots[pairs.slots[:, 0] >= 0].astype(np.int64)
    bits = max(8, int(8 * len(found) // n).bit_length())
    bit = (found[:, 1].astype(np.uint32) * np.uint32(0x9E3779B1)) >> np.uint32(32 - bits)
    order = np.lexsort((found[:, 1], bit, found[:, 0]))
    follows = (np.diff(found[order, 0], prepend=-1) == 0) & (np.diff(bit[order].astype(np.int64), prepend=-1) == 0)
    firsts = np.count_nonzero(~follows)
    number = np.where(follows, firsts + np.cumsum(follows), np.cumsum(~follows)) - 1  # of the entries
    after = np.append(np.where(follows, number, 0)[1:], 0)
    to = np.argsort(number)
    (c, d, first, count), bit, after = found[order[to]].T, bit[order[to]], after[to]
    rows = np.zeros((n, 1 << bits - 5), np.uint32)
    np.bitwise_or.at(rows, (c, bit >> 5), np.uint32(1) << (bit & 31))
    filters, other = np.zeros((n, 8), np.uint32), (d.astype(np.uint32) * np.uint32(0x85EBCA77)) >> np.uint32(24)
    np.bitwise_or.at(filters, (c, other >> 5), np.uint32(1) << (other & 31))
    if count.max(initial=0) - 1 > np.iinfo(column).max:
        raise UnsupportedProblem("too many moves with the same two columns")
    of = pairs.moves[np.minimum(first, len(pairs.moves) - 1)]
    pair = _entries(c, d, of, moves, move_costs, move_key, cost, column)
    more = count - 1
    before = np.cumsum(more) - more
    pair["more"], pair["first"], pair["next"] = more, len(pair) + before, after
    rest = np.repeat(np.arange(len(c)), more)
    of = pairs.moves[first[rest] + 1 + np.arange(len(rest)) - before[rest]]
    others = _entries(c[rest], d[rest], of, moves, move_costs, move_key, cost, column)
    entries = np.concatenate([_words(pair), _words(others)])
    return bits, rows, filters, np.searchsorted(c[:firsts], np.arange(n)), entries


def _words(entries: np.ndarray) -> np.ndarray:
    """uint32 [entries, ...]: NumPy does not keep the layout of a structure when it joins arrays."""
    return entries.view(np.uint32).reshape(len(entries), entries.itemsize // 4)


_filled: dict[tuple[int, int], cp.ndarray] = {}


def _weights(window: int, kernel: Any) -> cp.ndarray:
    """Problem::weight, for all objects with this window."""
    key = cp.cuda.Device().id, window
    if key not in _filled:
        table = cp.empty(window + 1, np.uint64)
        kernel((1024,), (256,), (table, np.int32(window + 1)))
        cp.cuda.get_current_stream().synchronize()
        _filled[key] = table
    return _filled[key]
