"""Single shots of the ensemble: the decisions of EnsembleDecoder, sooner.

    single = SingleEnsemble(plan, bp, osd, estimator)   # the stages of an EnsembleWorker, all on the GPU
    found = single.decode(syndrome)                     # None: left to EnsembleDecoder, which is rare
    single.finish()                                     # before anything else uses the stages

The rounds of ensemble.py compute the runs that a shot needs for certain, one launch after the other. Here many runs
start at once, as the GPU has room for them, and those not needed are dropped (single_ensemble.cpp). A run and its
search are blocks of two kernels (kernels/single_bp.cu, single_osd.cu), and the search starts on the GPU as soon as the
run ends.
"""

from __future__ import annotations

import ctypes
import re
import warnings
from contextlib import suppress
from ctypes import c_double, c_int64, c_uint64, c_void_p
from dataclasses import dataclass
from typing import Any

import cupy as cp
import numpy as np

from .ensemble import _Ballots
from .ensemble_bp import Programs, divide
from .ensemble_stages import EnsemblePlan
from .ensemble_wide import Teams
from .kernels import KERNELS, SHARED_BYTES, compiled, get_kernel, most_shared
from .native import library
from .osd import _ARGS, _pinned
from .single_classes import OneContest
from .single_estimate import OUT_OF_MEMORY, SingleEstimate, _Bell, failure
from .stages import BPBatch, UnsupportedProblem
from .waiting import Waiting

DECIDED, NO_ERROR, GIVEN_BACK, MORE_ROOM, EMPTY, LATE = 0, 1, 2, 4, 5, 6  # of single_ensemble.cpp
GROUPS = 6
STREAMS = 6  # as in single_ensemble.cpp
FIRST = 16  # runs of the first two groups of a shot: each has a block for its BP and one that waits to search it
LANES = 32  # runs of the others, at most 32: the same blocks take them one after the other
BP_THREADS, BP_BESIDE = 512, 1  # of a run, and runs on a processor
WIDEST = 16  # edges of a thread in BP, if 32 threads are enough for a check
HELPERS = 23  # blocks that only help with the searches of others
TEAM_RUNS = 4  # the same as FIRST for problems whose BP is done by a team of blocks, which has so many lanes
THREADS = 512  # of a search: a processor has one at a time, so more of them than in a batch
BESIDE = 1  # searches on a processor, for the number of registers
ROWS = 4096  # words that the estimator takes, at most

_BP_JOB = np.dtype([(name, {
    "serial": np.int64, "first_row": np.int32, "step": np.int32, "launch": np.uint32,
    "limit": np.int32, "scaling": np.float32}.get(name, np.uintp)) for name in (
        "warps", "tasks", "edges", "task_check", "slot_checks", "slot_column", "slot_key", "run_llr", "run_gamma",
        "run_memory", "mail", "report", "mail_here", "first_order", "order", "run", "from", "from_number", "runs",
        "syndrome", "scratch", "posterior", "done", "hard", "reliability", "taken", "size",
        "here", "bell", "relay", "serial", "first_row", "step", "launch", "limit",
        "scaling")],
    align=True)
_TEAM_JOB = np.dtype([(name, {
    "serial": np.int64, "first_row": np.int32, "step": np.int32, "launch": np.uint32,
    "limit": np.int32, "scaling": np.float32}.get(name, np.uintp)) for name in (
        "step_flags", "tasks", "rows", "step_check", "column_checks", "column_key", "fixed_column", "run_weight",
        "run_terms", *_BP_JOB.names[_BP_JOB.names.index("mail"):], "teams")], align=True)  # type: ignore[union-attr]
_FOLLOW = np.dtype([(name, np.uintp) for name in ("done", "order", "order_here", "board", "lists", "T", "spare")]
                   + [("serial", np.int64), ("number", np.uint32), *((name, np.int32) for name in (
                       "lanes", "most", "owners", "group", "groups"))]
                   + [(name, np.uintp) for name in ("sizes", "open", "all_args", "all", "taken", "teams")], align=True)
SEARCH_ROOM = 98_304  # bytes of shared memory of a search, which has a processor for itself
FEW = 6  # pairs of words for the estimator that the host looks at first
GIVEN = -2  # as in single_estimate.hpp
REPORT = 8  # words of 64 bits for a run


def _with_own_arrays(code: str) -> str:
    """osd.cu, in which a block can work on the lane of another one: what it writes there is in arrays of its own."""
    own = """struct Own {  // of a block
    u64 image[M], spill[SPILL ? M : 1];
    u16 members[64 * M], active[M];
};
static_assert(sizeof(Own) <= OWN_BYTES, "single_ensemble.py keeps less room for the arrays of a block");
"""
    changes = (
        (r"struct Lane \{\n    Arrays\* arrays;", own + r"\g<0>\n    Own* own;", 1),
        (r"lane->(image|spill|active|members)\b", r"lane.own->\1", None),
        # for single_pivots.cu too, which has the panel in another place
        (r"template <int W>\n(.* void eliminate\(Me m, )EliminationSpace&",
         r"template <int W, typename Space>\n\1Space&", 1),
    )
    for pattern, new, wanted in changes:
        code, count = re.subn(pattern, new, code)
        if not count or wanted not in (None, count):
            raise RuntimeError(f"osd.cu has changed: {pattern}")
    end = code.index('extern "C" __global__ void __launch_bounds__(NT, TOGETHER) osd(')
    return code[:end]  # that kernel cannot have so much shared memory


def _ask_for(kernel: Any, room: int) -> None:
    """The most shared memory that a launch may ask for, if it is more than 48 KB."""
    ctypes.CDLL("libcuda.so.1").cuFuncSetAttribute(c_void_p(kernel.kernel.ptr), 8, room)


def _share(kernel: Any, threads: int, shared: int = 0) -> float:
    """Of a processor, which has 65,536 registers and 112 KB of shared memory, by a block. shared: bytes of a launch."""
    registers = -(-kernel.num_regs // 8) * 8 * threads
    return 1 / min(65_536 // registers, 114_688 // (kernel.shared_size_bytes + shared))


def _width(weight: np.ndarray, layout: Any, warps: int, unit: int) -> int:
    """Edges of every thread, a multiple of unit: that with which a run should take the least time. The same for all
    tasks, as a warp that works alone waits for the code of every other kind. The formula is a fit to measured times."""
    least = -(-int(weight.max()) // (32 * unit)) * unit

    def time(width: int) -> float:
        total = 0.0
        for k in range(layout.steps):
            load, tasks = np.zeros(warps), divide(weight[layout.layer == k], width, (width,))
            for edges, split, _ in tasks:
                load[load.argmin()] += edges + 1.25 * (split.bit_length() - 1)
            total += load.max() + 2.6 * len(tasks)
        return total

    return min(range(least, max(least, WIDEST) + 1, unit), key=time)


class _BP:
    """kernels/single_bp.cu for the runs of a GpuEnsembleBP, with the numbers and the layers of that one. A result does
    not depend on the threads of a block."""

    job = _BP_JOB

    def __init__(self, bp: Any, threads: int, together: int, mail: int) -> None:
        """together: blocks of a processor. mail: words that a round needs from the host."""
        plan, layout, halves = bp.plan, bp.layout, bp.halves
        a, whole, c = plan.reduced, plan.arrays, plan.config
        self.threads = threads
        width = _width(np.diff(a.check_offsets), layout, threads // 32, 1 + halves)
        programs = Programs.of(a, layout, threads // 32, width, width, bp.none)
        most = programs.kinds[-1]
        if halves:
            part, least = (16 if most <= 8 else 32), 0
        else:
            part, least = next((bits, k) for bits, k in ((16, 4), (32, 5), (64, 5))
                               if bits - k >= most and most < 1 << k)
        # Shared memory: the posteriors first, then what fits
        near, far, places = -(-layout.stored.itemsize * (layout.tier + bp.none - a.n) // 8) * 8, 0, {}
        for name, size, table in (
            ("MESSAGES", (4 if bp.compact else 8) * programs.sizes + part // 8 * 32 * programs.parts, False),
            ("TABLES", programs.edges.nbytes + programs.tasks.nbytes, True),
            ("SUMS", bp.sums.itemsize * (a.n + 1), False),
            ("FIELD", (2 if halves else 4) * (a.n + 1) if bp.with_memory else 0, False),
            ("CHECKS", programs.task_check.nbytes, True),
        ):
            size = -(-size // 16) * 16
            near = -(-near // 16) * 16
            inside = near + size <= bp.processor_bytes // together - bp.fixed_room
            places |= {f"NEAR_{name}": int(inside), f"AT_{name}": near if inside else far}
            if inside:
                near += size
            elif not table:  # those are in global memory anyway
                far += -(-size // 128) * 128
        places["AT_FAR_POSTERIORS"] = far
        self.state = max(128, far + bp.far_posteriors)
        defines = {
            "REAL": "float", "REAL_MAX": "3.402823466e38f", "LIMIT": "65500.f" if bp.compact else "REAL_MAX",
            "COMPACT": int(bp.compact), "HALVES": int(halves),
            "POSTERIOR": "__half" if layout.stored == np.float16 else "float",
            "HISTORY": "__half" if bp.sums == np.float16 else "float",
            "SUM_UNIT": "0.015625f" if bp.sums == np.float16 else "1.f",
            "M": a.m, "N": a.n, "NONE": bp.none, "DEGREE_WORDS": -(-layout.slot_checks.shape[1] // 2),
            "THREADS": threads, "TOGETHER": together, "TASKS": programs.tasks.shape[1],
            "WIDTH": most, "GROUP": layout.edges.shape[3], "INDEX": "u16" if layout.edges.dtype == np.uint16 else "int",
            "SIZES": programs.sizes, "KINDS(f)": " ".join(f"f({k}, {w})" for k, w in enumerate(programs.kinds)),
            "TIER": layout.tier, "ROOM": near, "MOST_SHARED": SHARED_BYTES - bp.fixed_room, "STATE": f"{self.state}ull",
            **places, "ALL": whole.n, "ALL_WORDS": whole.words, "FIXED": len(plan.unit_rows.fixed),
            "MEMORY": int(bp.with_memory), "CHAINS": c.chains,
            "EDGE_BYTES": programs.edges.nbytes, "MAIL": mail,
        }
        if not halves:
            defines |= {"PART": f"u{part}", "LEAST_BITS": least}
        code = "".join(f"#define {k} {v}\n" for k, v in defines.items()) + "".join(
            (KERNELS / f"{name}.cu").read_text() for name in ("bell", "bp_tasks", "rounds", "single_bp"))
        self.kernel = get_kernel(compiled(code, ("--fmad=false",)), "bp_single")
        self.shared = near if near > SHARED_BYTES - bp.fixed_room else 0  # what a launch has to ask for
        if self.shared:
            _ask_for(self.kernel, near)
        self.tables = (*(cp.asarray(np.ascontiguousarray(x)) for x in (
            programs.warps, programs.tasks.view(np.uint64), programs.edges, programs.task_check)), *bp._tables)


class _Team(Teams):
    """kernels/single_team.cu: the runs of a launch in one team of blocks, with the numbers and the layers of `teams`.
    The results do not depend on the lanes and the blocks."""

    job = _TEAM_JOB

    def __init__(self, plan: EnsemblePlan, teams: Teams, blocks: int, mail: int) -> None:
        """mail: words that a round needs from the host."""
        self._mail, self._runs = mail, len(plan.tables[0])
        super().__init__(plan, halves=teams.halves, lanes=TEAM_RUNS, threads=128, together=4, teams=1, blocks=blocks,
                         layer=teams.layer)
        self.shared = 0
        # and the words of its runs and struct Crew
        self.state += -(-(4 * plan.arrays.words * self.lanes) // 128) * 128 + 1024
        self.tables = self._tables

    def _compile(self, code: str) -> Any:
        part = code.index('extern "C" __global__')
        files = {name: (KERNELS / f"{name}.cu").read_text() for name in ("bell", "rounds", "single_team")}
        code = f"#define MAIL {self._mail}\n#define RUNS {self._runs}\n" + files["bell"] + code[:part] + files[
            "rounds"] + files["single_team"]
        return get_kernel(compiled(code, ("--fmad=false",)), "bp_single")


class _Group(ctypes.Structure):
    _fields_ = [("pair", c_int64)] + [(name, c_void_p) for name in (
        "bp_args", "osd_args", "follow_args", "run", "order", "from", "from_number",
        "report", "status", "count", "cost", "label", "length", "hash", "support", "bp_bell", "osd_bell")] + [
        (name, c_int64) for name in ("bp_leaves", "osd_leaves", "serial", "number", "launch", "lanes")] + [
        ("here", c_void_p), ("osd_due", c_int64),
        *((name, c_void_p) for name in (
            "first_order", "size", "hard", "letter", "mail", "syndrome", "whole"))]


class _Moves(ctypes.Structure):
    _fields_ = [("columns", c_int64), ("moves", c_int64), *((name, c_void_p) for name in (
        "move_offsets", "move_columns", "column_move_offsets", "column_moves", "cost", "label", "key"))]


class _Settings(ctypes.Structure):
    _fields_ = [
        *((name, c_void_p) for name in ("launch", "query", "bp", "osd")),
        *((name, c_int64) for name in (
            "bp_threads", "osd_threads", "groups", "lanes", "first_lanes", "step", "searchers", "bp_shared",
            "osd_shared")),
        *((name, c_double) for name in ("processors", "bp_share", "osd_share")),
        *((name, c_int64) for name in ("checks", "reduced", "max_runs", "max_iterations", "keep", "capacity",
                                       "support_bytes")),
        *((name, c_void_p) for name in ("kept_start", "kept", "vanish_start", "vanish")), ("vanishing", c_int64),
        ("syndrome", c_void_p), ("whole", c_void_p),
        *((f"at_{name}", c_int64) for name in ("bp_serial", "bp_launch", "follow_serial")),
        ("osd_bytes", c_int64), ("follow_bytes", c_int64),
        ("stream", c_void_p * STREAMS), *((name, c_void_p) for name in ("group", "ballots")),
        ("moves", _Moves), ("hard_words", c_int64), ("mail_words", c_int64),
        *((name, c_void_p) for name in ("count", "cost", "label", "length", "hash", "support",
                                        "estimator")),
        *((name, c_int64) for name in (
            "early", "ahead", "growth", "prepare", "serial", "next", "started", "others", "restarts", "launches",
            "schedule_ns", "error")),
    ]


class _Decision(ctypes.Structure):
    _fields_ = [("label", c_uint64), *((name, c_int64) for name in (
        "explored", "runs", "converged", "searches", "iterations", "words", "lanes", "word", "valley", "run", "row",
        "keys"))]


@dataclass
class SingleResult:
    """Of one shot, as in EnsembleResult."""

    label: int
    explored: bool
    runs_used: int
    converged_runs: int
    searches_used: int
    bp_iterations: int
    words: int
    lanes: int
    support: np.ndarray | None = None


class SingleEnsemble(Waiting):
    """decode() of one shot at a time. Not thread-safe.

    early, ahead, growth: runs start before it is known whether they are needed: at least `ahead`, and `growth` times as
        many as have been used; and the second group once `early` runs of the first have failed and none has converged.
    prepare: whether kernels wait on the GPU for the next runs or the next shot, for up to 10 ms. If a team of blocks
        does BP, only those of the last runs wait, and half of `ahead` start."""

    def __init__(self, plan: EnsemblePlan, bp: Any, osd: Any, estimator: Any, *, early: int = 4,
                 ahead: int = 8, growth: int = 3, prepare: bool = True) -> None:
        super().__init__()
        self.plan, self._osd, self._stage = plan, osd, estimator
        c, unit, whole = plan.config, plan.unit_rows, plan.arrays
        lanes = max(1, min(LANES, c.max_runs))
        in_team = bp.wide is not None and c.chains <= TEAM_RUNS * (GROUPS - 2)
        owners = min(TEAM_RUNS if in_team else FIRST, lanes)
        if c.chains > owners * (GROUPS - 2) and c.max_runs > c.chains:  # the last run of each chain stays in its memory
            raise ValueError("too many chains for single shots")
        processors = int(osd._processors)
        if processors < owners + 2:  # the searches could keep all of them, and wait for runs that find no place
            raise UnsupportedProblem("too few processors for single shots")
        if most_shared() < SEARCH_ROOM + 1024:  # besides, the kernel has a few variables of its own there
            raise UnsupportedProblem("too little shared memory for the searches of single shots")
        self._run = library().ensemble_one
        self._rules = _Ballots(plan, 1)
        self._alive: list[Any] = []
        # one after the other, so that no two share a queue of the GPU
        self._streams = [cp.cuda.Stream() for _ in range(STREAMS + 1)]
        reduced = plan.reduced.m + len(unit.fixed)
        mail = self._letter(lanes, reduced)[1]
        self._helpers = HELPERS
        if in_team:  # there should be room for two groups, and the blocks of a team go to different processors
            quarter = max(1, processors // 4)
            runs_of: Any = _Team(plan, bp.wide, quarter, mail)
            step, bp_share, self._helpers = runs_of.blocks, 1.0, max(1, min(HELPERS, quarter - owners - 1))
            ahead, prepare = max(1, ahead // 2), False  # a team is slower next to others, and next to kernels that start
            posteriors = whole.n, np.float16 if runs_of.halves else np.float32
        else:
            runs_of = _BP(bp, BP_THREADS, BP_BESIDE, mail)
            step, bp_share = min(c.chains, owners) or owners, _share(runs_of.kernel, runs_of.threads, runs_of.shared)
            posteriors = plan.reduced.n, bp.layout.stored
        osd_kernel = self._osd_kernel(osd)
        keep, cap, column = osd.size["KEEP"] + 1, osd.size["CAP"], osd._support
        runs = c.max_runs
        self._words = {
            "count": np.zeros(runs, np.int32), "cost": np.zeros((runs, keep), np.int64),
            "label": np.zeros((runs, keep), np.uint64), "length": np.zeros((runs, keep), np.int32),
            "hash": np.zeros((runs, keep), np.uint64), "support": np.zeros((runs, keep, cap), column)}
        syndrome, original = np.zeros(reduced, np.uint8), np.zeros(whole.m, np.uint8)
        sums = [np.zeros(1, np.int32)] * 4 if unit.changes_nothing else [
            np.ascontiguousarray(x, np.int32) for m in (unit.kept, unit.must_vanish) for x in (m.indptr, m.indices)]
        self._alive += [*sums, syndrome, original]
        rows = GROUPS * lanes
        shared = {"posterior": cp.empty((rows if c.chains else 1, posteriors[0]), posteriors[1]),
                  "done": cp.zeros(rows, np.uint32), "hard": self._pinned((rows, whole.words), np.uint64),
                  "reliability": cp.empty((rows, whole.n), np.float32)}
        self._alive.append(shared)
        none = np.zeros(0)
        self._syndrome = original
        # for the searches of failed runs with more room, which read no words of BP
        self._results = BPBatch(none, none, none, cp.empty((rows, whole.words), np.uint32), shared["reliability"])
        self._groups = (_Group * GROUPS)()
        driver = ctypes.CDLL("libcuda.so.1")
        fields = _ARGS.fields
        assert fields is not None and runs_of.job.fields is not None and _FOLLOW.fields is not None
        self._estimator = SingleEstimate(estimator, osd, self._streams[-1], rows=ROWS)
        self._contest: OneContest | None = None
        with suppress(UnsupportedProblem, MemoryError):  # the estimator can do without it
            self._contest = OneContest(estimator)
            for name, value in self._contest.settings().items():
                setattr(self._estimator._settings, name, value)
        tables = [name for name, _ in _Moves._fields_[2:]]
        self._settings = s = _Settings(
            launch=ctypes.cast(driver.cuLaunchKernel, c_void_p), query=ctypes.cast(driver.cuStreamQuery, c_void_p),
            bp=runs_of.kernel.kernel.ptr, osd=osd_kernel.kernel.ptr, bp_threads=runs_of.threads, osd_threads=THREADS,
            groups=GROUPS, lanes=lanes, first_lanes=owners, step=step, searchers=owners + 1 + self._helpers,
            bp_shared=runs_of.shared, osd_shared=SEARCH_ROOM,
            processors=osd._processors, bp_share=bp_share,
            osd_share=_share(osd_kernel, THREADS, SEARCH_ROOM), checks=whole.m, reduced=reduced, max_runs=runs,
            max_iterations=c.max_iterations, keep=keep, capacity=cap, support_bytes=column.itemsize,
            **{} if unit.changes_nothing else dict(zip(
                ("kept_start", "kept", "vanish_start", "vanish"), (x.ctypes.data for x in sums), strict=True)),
            vanishing=0 if unit.changes_nothing else unit.must_vanish.shape[1],
            syndrome=syndrome.ctypes.data, whole=original.ctypes.data,
            at_bp_serial=runs_of.job.fields["serial"][1], at_bp_launch=runs_of.job.fields["launch"][1],
            at_follow_serial=_FOLLOW.fields["serial"][1], osd_bytes=_ARGS.itemsize, follow_bytes=_FOLLOW.itemsize,
            stream=(c_void_p * STREAMS)(*(x.ptr for x in self._streams[:-1])),
            group=ctypes.addressof(self._groups), ballots=self._rules._ballots,
            moves=_Moves(whole.n, whole.num_moves, *(getattr(whole, name).ctypes.data for name in tables)),
            hard_words=whole.words, mail_words=mail,
            **{name: array.ctypes.data for name, array in self._words.items()},
            estimator=ctypes.addressof(self._estimator._settings), early=early, ahead=ahead, growth=growth,
            prepare=int(prepare))
        searches = self._searches(osd, lanes, in_team)
        for k in range(GROUPS):
            self._make_group(k, runs_of, bp._settings, osd, lanes, step, shared, searches, syndrome)
        self._decoding = library().ensemble_new(ctypes.addressof(s))
        estimator, checks = self._estimator._settings, [
            np.ascontiguousarray(x, np.int32) for x in (whole.column_offsets, whole.column_checks)]
        cost = np.ascontiguousarray(whole.cost, np.int64)
        self._alive += [*checks, cost]
        estimator.check_start, estimator.check = (x.ctypes.data for x in checks)
        estimator.cost, estimator.few, estimator.most_different = cost.ctypes.data, FEW, self._stage.size["DMAX"]
        estimator.decoding = self._decoding
        self._given = np.zeros(whole.m, np.uint8)
        self._pointers = self._decoding, self._given.ctypes.data, ctypes.addressof(decision := _Decision())
        self._decision = decision
        self._running = False

    # ---- memory and kernels ------------------------------------------------------------------------

    def _pinned(self, shape: Any, dtype: Any) -> np.ndarray:
        self._alive.append(_pinned(shape if isinstance(shape, tuple) else (shape,), dtype))
        self._alive[-1][...] = np.zeros((), dtype)
        return self._alive[-1]

    def _letter(self, lanes: int, reduced: int) -> tuple[dict[str, int], int]:
        """Where the parts of what BP reads as it starts are, in bytes, and the number of words of 32 bits."""
        parts = {name: 4 * lanes for name in ("first_order", "run", "from", "from_number")}
        parts["size"], parts["syndrome"] = 4, reduced
        if not self.plan.unit_rows.changes_nothing:
            parts["whole"] = self.plan.arrays.m
        places, words = {}, 0
        for name, size in parts.items():
            places[name] = 4 * words
            words += -(-size // 4)
        return places, words

    def _osd_kernel(self, osd: Any) -> Any:
        """For blocks that write their words to the host."""
        size = {**osd.size, "NT": THREADS, "AHEAD": THREADS, "BESIDE": BESIDE, "SHARED_ROOM": SEARCH_ROOM,
                "FOLLOWED": 1, **self._board_room(osd)}
        options = [*(f"-D{k}={v}" for k, v in size.items()),
                   "-DOUT=" + ("u16" if osd._support == np.uint16 else "int")]
        code = {name: (KERNELS / f"{name}.cu").read_text()
                for name in ("bell", "pairs", "osd", "single_pivots", "single_word", "rounds",
                             "single_osd")}
        code["osd"] = _with_own_arrays(code["osd"])
        kernel = get_kernel(compiled("".join(code.values()), options), "osd_single")
        _ask_for(kernel, SEARCH_ROOM)
        return kernel

    @staticmethod
    def _board_room(osd: Any) -> dict[str, int]:
        """T_WORDS: words of 32 bits of the matrix T for each check, up to 7 of them for an incomplete slice.
        MOST_LISTS: shortlists of the parts of a search. OWN_BYTES: arrays of a block, see _with_own_arrays()."""
        words, pairs = -(-osd.size["RANK"] // 32) + 7, osd.size["PAIRS"]
        lists = pairs // 64 + 3 + max(0, osd.size["SINGLES"] - pairs) // (2 * THREADS)
        return {"T_WORDS": words, "BOARD_BYTES": -(-(128 + 12 * words) // 128) * 128, "MOST_LISTS": lists,
                "OWN_BYTES": -(-146 * osd.size["M"] // 128) * 128 + 128}

    def _searches(self, osd: Any, lanes: int, in_team: bool) -> tuple[np.ndarray, np.ndarray]:
        """The arguments of the searches for each pair of streams, but for those that differ from group to group. The
        kernels of a pair work one after the other, so they can use the same memory."""
        search, follow = np.zeros(STREAMS // 2, _ARGS), np.zeros(STREAMS // 2, _FOLLOW)
        room = self._board_room(osd)
        near = {"shot": cp.zeros(lanes, np.int32), "row": cp.arange(lanes, dtype=np.int32),
                "extra": cp.zeros(lanes, np.uint8)}
        owners = self._settings.first_lanes
        follow["most"], follow["owners"] = lanes, owners
        for pair in range(STREAMS // 2):
            work = {name: (cp.zeros if name == "arrays" else cp.empty)(lanes * count, dtype)
                    for name, (count, dtype) in osd._lane_arrays().items()}
            boards = {"board": cp.zeros(lanes * room["BOARD_BYTES"], np.uint8),
                      "lists": cp.empty(lanes * room["MOST_LISTS"] * osd.size["KEEP"], np.uint64),
                      "T": cp.empty(lanes * osd.size["M"] * room["T_WORDS"], np.uint32),
                      "spare": cp.empty(self._settings.searchers * room["OWN_BYTES"], np.uint8)}
            for name, array in (*osd._tables.items(), *work.items(), *near.items()):
                search[name][pair] = array.data.ptr
            for name, array in boards.items():
                follow[name][pair] = array.data.ptr
            self._alive += [work, boards, near]
        sizes, busy, teams = (cp.zeros(n, t) for n, t in ((GROUPS, np.uint64), (GROUPS, np.uint32), (1, np.uint32)))
        follow["teams"] = teams.data.ptr if in_team else 0
        follow["groups"], follow["sizes"], follow["open"] = GROUPS, sizes.data.ptr, busy.data.ptr
        # the arguments of every group, for the others
        self._tables = [cp.zeros(GROUPS * dtype.itemsize, np.uint8) for dtype in (_ARGS, _FOLLOW)]
        follow["all_args"], follow["all"] = (x.data.ptr for x in self._tables)
        self._alive += [sizes, busy, teams]
        return search, follow

    def _make_group(self, k: int, bp: _BP | _Team, settings: Any, osd: Any, lanes: int, step: int,
                    shared: dict[str, Any], searches: tuple[np.ndarray, np.ndarray], syndrome: np.ndarray) -> None:
        keep, cap = osd.size["KEEP"] + 1, osd.size["CAP"]
        order, blocks, report = (self._pinned(size, dtype) for size, dtype in (
            (lanes + 1, np.int32), (step, np.uint32), ((lanes, REPORT), np.uint64)))
        # what BP reads as it starts, in one piece
        places, words = self._letter(lanes, syndrome.size)
        letter, mail = np.zeros(words, np.uint32), self._pinned(words, np.uint64)
        here = {"mail_here": cp.empty(words, np.uint32),
                "order": cp.zeros(lanes + 1, np.uint64),
                "scratch": cp.zeros(bp.state if isinstance(bp, _Team) else step * bp.state, np.uint8),
                "relay": cp.zeros(6, np.int64), "taken": cp.zeros(lanes, np.uint32)}
        args = np.zeros((), bp.job)
        assert bp.job.names is not None
        names = bp.job.names[: bp.job.names.index("mail")]
        for name, array in (*zip(names, bp.tables, strict=True), *here.items(), *shared.items()):
            args[name] = array.ctypes.data if name == "hard" else array.data.ptr
        for name, array in (("mail", mail), ("report", report), ("here", blocks)):
            args[name] = array.ctypes.data
        for name in ("first_order", "run", "from", "from_number", "syndrome"):
            args[name] = here["mail_here"].data.ptr + places[name]
        args["runs"] = here["mail_here"].data.ptr + places["size"]
        args["size"] = int(searches[1]["sizes"][0]) + 8 * k
        args["first_row"], args["step"] = k * lanes, step
        if isinstance(bp, _Team):
            args["teams"] = searches[1]["teams"][0]
        args["scaling"], args["limit"] = settings
        # the searches
        host = {
            "status": self._pinned(lanes, np.int32), "count": self._pinned(lanes, np.int32),
            "out_cost": self._pinned((lanes, keep), np.int64), "out_label": self._pinned((lanes, keep), np.uint64),
            "out_length": self._pinned((lanes, keep), np.int32), "out_hash": self._pinned((lanes, keep), np.uint64),
            "out_support": self._pinned((lanes, keep, cap), osd._support)}
        relay, taken, first = cp.zeros(1, np.int64), cp.zeros(lanes, np.uint32), k * lanes
        search, follow = (args_of.copy() for args_of in searches)
        search["relay"] = relay.data.ptr
        for name, array in host.items():
            search[name] = array.ctypes.data
        search["syndromes"] = here["mail_here"].data.ptr + places.get("whole", places["syndrome"])
        search["reliability"] = shared["reliability"][first:].data.ptr
        follow["done"], follow["order"] = shared["done"][first:].data.ptr, order.ctypes.data
        follow["order_here"], follow["taken"], follow["group"] = here["order"].data.ptr, taken.data.ptr, k
        bells = [self._pinned(ctypes.sizeof(_Bell) // 8, np.int64).ctypes.data for _ in range(2)]
        args["bell"], search["bell"] = bells
        for table, mine in zip(self._tables, (search, follow), strict=True):
            size = mine.itemsize
            table[k * size : (k + 1) * size] = cp.asarray(mine[k % (STREAMS // 2)].reshape(1).view(np.uint8))
        self._alive += [letter, here, relay, taken, args, search, follow, bp]
        address = {name: letter.ctypes.data + place for name, place in places.items()}
        self._groups[k] = _Group(
            pair=k % (STREAMS // 2), bp_args=args.ctypes.data, osd_args=search.ctypes.data,
            follow_args=follow.ctypes.data, order=order.ctypes.data, report=report.ctypes.data,
            hard=shared["hard"][first:].ctypes.data, letter=letter.ctypes.data, mail=mail.ctypes.data,
            status=host["status"].ctypes.data, count=host["count"].ctypes.data,
            **{name: host[f"out_{name}"].ctypes.data for name in ("cost", "label", "length", "hash", "support")},
            bp_bell=bells[0], osd_bell=bells[1], here=blocks.ctypes.data,
            **address)

    # ---- decoding ----------------------------------------------------------------------------------

    def decode(self, syndrome: np.ndarray, *, corrections: bool = False) -> SingleResult | None:
        """uint8 [m]. None if a run or the estimator had not enough room, or if the runs have not decided for 10 s.
        ValueError if no error has the syndrome. MemoryError if the GPU or the host has no memory left, also for a
        launch; then nothing runs on the GPU any more."""
        if syndrome.shape != (self.plan.problem.num_checks,):
            raise ValueError(f"a syndrome has {self.plan.problem.num_checks} checks, not {syndrome.shape}")
        self.turn(self)
        with self._busy:
            return self._decode(syndrome, corrections)

    def _decode(self, syndrome: np.ndarray, corrections: bool) -> SingleResult | None:
        if self.plan.touched is self.plan.problem:
            self._given[:] = syndrome
        elif not len(self._rules.nonzero(syndrome[None].astype(np.uint8, copy=False), self._given)):
            self._given[:] = 0
        if not self._running:
            self._estimator.claim()  # may find no memory, and then nothing has started
            if self._contest:
                self._contest.claim()
            self._running = True
        if not self._estimator.room():
            self._clear()
        at_once = self._contest is not None and not corrections
        self._estimator._settings.contest = self._contest.kernel.kernel.ptr if at_once else None
        outcome = self._run(*self._pointers)
        if outcome == EMPTY:
            return SingleResult(0, False, 0, 0, 0, 0, 0, 0, np.empty(0, np.int32) if corrections else None)
        d = self._decision
        while outcome == MORE_ROOM:
            try:
                found = self._search_again(d.run, d.row)
            except MemoryError:
                self.finish()
                raise
            if not found:
                self.finish()
                return None
            outcome = self._run(self._pointers[0], None, self._pointers[2])
        if outcome == NO_ERROR:
            raise ValueError("no error has this syndrome")
        if outcome in (GIVEN_BACK, LATE):
            if outcome == LATE:
                warnings.warn("no decision from the GPU for 10 s: the shot is decoded as a batch", RuntimeWarning,
                              stacklevel=2)
            self.finish()
            return None
        if outcome != DECIDED:
            if self._settings.error == OUT_OF_MEMORY:  # a launch may need some, and other programs may have it
                self.finish()
                cp.get_default_memory_pool().free_all_blocks()
                raise MemoryError("no memory of the GPU for a launch")
            raise RuntimeError(failure(self._settings.error))
        self._stage._keys += d.keys
        return SingleResult(d.label, bool(d.explored), d.runs, d.converged, d.searches, d.iterations, d.words, d.lanes,
                            self._support(d) if corrections else None)

    def _search_again(self, run: int, row: int) -> bool:
        """The search of a run in the memory of the stage, which has more room. False if a word is still too long."""
        stage, one = self._osd._second or self._osd, np.zeros(1, np.int32)
        with self._estimator.stream:
            found = stage.run(cp.asarray(self._syndrome)[None], one, self._results, one + row, np.zeros(1, bool))
        count, words = int(found.count[0]), self._words
        longest = int(found.length[0, :count].max(initial=0))
        if not count or longest > self._settings.capacity:
            return False
        for name in ("cost", "label", "length", "hash"):
            words[name][run, :count] = getattr(found, name)[0, :count]
        words["support"][run, :count, :longest] = found.support[0, :count, :longest]
        words["count"][run] = count
        return True

    def _clear(self) -> None:
        """The table of the estimator, which has many words of earlier shots."""
        with self._estimator.stream:
            for name in ("table", "first"):
                self._stage._store[name].data.memset_async(0xFF, self._stage._store[name].nbytes)
        self._stage._keys = 0

    def _support(self, d: _Decision) -> np.ndarray:
        """The sorted columns of the correction."""
        if not d.explored or d.valley == GIVEN:
            keep = self._settings.keep
            run, place = divmod(d.word, keep)
            return self._words["support"][run, place, : self._words["length"][run, place]].astype(np.int32)
        if d.valley >= 0:
            self._estimator.stream.synchronize()  # the kernel writes the columns after the sum, which decides
            out = self._stage._valley_out
            unique, count = np.unique(out["out_support"][d.valley, : out["out_length"][d.valley]], return_counts=True)
            return unique[count == 1].astype(np.int32)
        store = self._stage._store
        with self._estimator.stream:
            return store["support"][d.word][: int(store["length"][d.word])].get().astype(np.int32)

    @property
    def last(self) -> dict[str, int]:
        """Of the last shot: how often runs were started again after a wrong guess of their patience, runs with both
        guesses, launches for BP and OSD, and the time until the estimator started."""
        return {name: getattr(self._settings, name) for name in ("restarts", "others", "launches", "schedule_ns")}

    def dismiss(self) -> None:
        library().ensemble_dismiss(ctypes.addressof(self._settings))

    def finish(self) -> None:
        """Wait until nothing runs on the GPU, so that others can use the stages."""
        with self._busy:
            if not self._running:
                return
            self._running = False
            self.dismiss()
            for stream in self._streams:
                stream.synchronize()
            for group in self._groups:
                group.lanes = group.osd_due = group.bp_leaves = group.osd_leaves = 0

    def __del__(self) -> None:
        if hasattr(self, "_decoding"):
            library().ensemble_delete(self._decoding)
        if getattr(self, "_running", False):  # a job that nobody needs may still write to the memory
            with suppress(Exception):
                self.finish()
