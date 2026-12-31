"""The BP runs of the ensemble on a GPU: kernels/bp_tasks.cu.

The checks of a layer share no column and are updated together, see layers.py. So the result is that of the CPU code
(cpp/lane_bp.cpp) if its checks have the order `order`: bit for bit, but for numbers that are shorter in memory.
All runs visit the layers in the same order, as the runs on the CPU do with the checks.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import cupy as cp
import numpy as np

from .arrays import ProblemArrays
from .ensemble_stages import EnsemblePlan, RunBatch
from .ensemble_wide import Teams
from .kernels import CACHE_BYTES, KERNELS, SHARED_BYTES, get_kernel, most_shared
from .layers import Layout
from .osd import _pinned
from .stages import BPBatch, UnsupportedProblem

MOST_TOGETHER = 5  # lanes of a processor: more of them would have too few registers
PROCESSOR_BYTES = 97 * 1024  # shared memory of a processor for all of its blocks, at most

_sum_of_checks = cp.ElementwiseKernel(
    "raw uint8 syndrome, raw int32 start, raw int32 index, int64 count, int64 checks", "uint8 sum",
    """sum = 0;
    for (int k = start[i % count]; k < start[i % count + 1]; ++k) sum ^= syndrome[i / count * checks + index[k]];""",
    "sum_of_checks")


def task_time(edges: int, split: int) -> float:
    """Of a warp for its part of a layer, in units of an edge: with so many edges and threads per check."""
    return 3 + edges + 1.2 * int(split).bit_length()


def divide(weights: np.ndarray, widest: int, sizes: tuple[int, ...]) -> list[tuple[int, int, np.ndarray]]:
    """The checks of a layer as tasks of warps, those with the most edges first: edges per thread, threads per check,
    and the checks. The fastest way to cut the checks, sorted by weight, into tasks. sizes: allowed edges per thread."""
    order = np.argsort(-weights, kind="stable")
    count = len(order)
    best: list[Any] = [None] * count + [(0.0, 0, 0)]
    for i in reversed(range(count)):
        for split in (1, 2, 4, 8, 16, 32):
            edges = -(-int(weights[order[i]]) // split)
            if edges <= widest:
                edges = min(x for x in sizes if x >= edges)
                time = task_time(edges, split) + best[min(count, i + 32 // split)][0]
                if best[i] is None or time < best[i][0]:
                    best[i] = time, edges, split
    tasks, i = [], 0
    while i < count:
        _, edges, split = best[i]
        tasks.append((edges, split, order[i : i + 32 // split]))
        i += 32 // split
    return tasks


@dataclass
class Programs:
    """The tasks of the warps of a block: tables of kernels/bp_tasks.cu."""

    kinds: list[int]  # edges per thread of each kind of tasks
    warps: np.ndarray  # struct Warp
    tasks: np.ndarray  # struct Task [warps, most]
    edges: np.ndarray  # places [groups, 32, group]
    task_check: np.ndarray  # uint16 [warps, most, 32]
    sizes: int  # checks, with those that only fill up tasks
    parts: int  # tasks with checks

    @classmethod
    def of(cls, a: ProblemArrays, layout: Layout, warps: int, widest: int, step: int, none: int) -> Programs:
        """widest: the most edges of a thread. step: they are a multiple of it. none: the slot of no edge."""
        weight = np.diff(a.check_offsets)
        allowed = tuple(range(step, widest + 1, step)) if widest % step == 0 else (*range(step, widest, step), widest)
        programs: list[list[Any]] = [[] for _ in range(warps)]  # layer, edges, split, checks
        for k in range(layout.steps):
            checks = np.flatnonzero(layout.layer == k)
            load = np.zeros(warps)
            for edges, split, mine in sorted(divide(weight[checks], widest, allowed), key=lambda x: -task_time(*x[:2])):
                w = int(load.argmin())
                load[w] += task_time(edges, split)
                programs[w].append((k, edges, split, checks[mine]))
        kinds = sorted({x[1] for program in programs for x in program})
        slot_of = np.empty(a.n, np.int64)
        slot_of[layout.slot_column] = np.arange(a.n)
        place, group = layout.stored.itemsize if layout.tier > a.n else 1, layout.edges.shape[3]
        if none * place > np.iinfo(layout.edges.dtype).max:  # PLACE_BYTES of the kernel
            place = 1
        most = max(len(p) for p in programs) + 1
        warp_table = np.zeros((warps, 4), np.int32)
        tasks = np.zeros((warps, most), np.dtype([("kind", "u1"), ("log", "u1"), ("layers", "<u2"), ("next_log", "u1"),
                                                   ("next_groups", "u1"), ("next_size", "<u2")]))
        task_check = np.full((warps, most, 32), a.m, np.uint16)
        table, sizes, parts = [], 0, 0
        for w, program in enumerate(programs):
            if not program or program[0][0]:
                program.insert(0, (0, 0, 1, []))  # nothing to do in the first layers
            groups = [-(-x[1] // group) for x in program] + [0]
            logs = [x[2].bit_length() - 1 for x in program] + [0]
            first = sizes + np.cumsum([0] + [32 // x[2] if x[1] else 0 for x in program])
            head = logs[0] | groups[0] << 8 | int(first[0]) << 16
            warp_table[w] = len(program), sum(len(x) for x in table), parts, head
            following = [x[0] for x in program[1:]] + [layout.steps]
            for i, (layer, edges, split, checks) in enumerate(program):
                tasks[w, i] = (kinds.index(edges) if edges else 255, logs[i], following[i] - layer, logs[i + 1],
                               groups[i + 1], first[i + 1])
                if not edges:
                    continue
                places = np.full((32, groups[i] * group), none * place, layout.edges.dtype)
                for c, check in enumerate(checks):
                    task_check[w, i, c * split] = check
                    slots = slot_of[a.check_columns[a.check_offsets[check] : a.check_offsets[check + 1]]] * place
                    for q in range(split):
                        part = slots[q::split]
                        places[c * split + q, : len(part)] = part
                table.append(places.reshape(32, groups[i], group).transpose(1, 0, 2))
                sizes, parts = sizes + 32 // split, parts + 1
        table.append(np.full((-(-max(kinds) // group), 32, group), none * place, layout.edges.dtype))
        return cls(kinds, warp_table, tasks, np.concatenate(table), task_check, sizes, parts)


class Blocks:
    """The kernel for thread blocks of one size, with the tables that depend on it."""

    def __init__(self, bp: GpuEnsembleBP, threads: int, together: int, widest: int, near: int,
                 workers: int | None) -> None:
        """together: blocks of a processor. near: bytes for the posteriors in shared memory."""
        a, whole, layout, halves, compact = bp.plan.reduced, bp.plan.arrays, bp.layout, bp.halves, bp.compact
        c, fixed = bp.plan.config, bp.plan.unit_rows.fixed
        self.threads = threads
        programs = Programs.of(a, layout, threads // 32, widest, 1 + halves, bp.none)
        most = programs.kinds[-1]
        if halves:
            part, least = (16 if most <= 8 else 32), 0
        else:
            part, least = next((bits, k) for bits, k in ((16, 4), (32, 5), (64, 5))
                               if bits - k >= most and most < 1 << k)
        room, far, places = bp.processor_bytes // together - bp.fixed_room, 0, {}
        wanted = {
            "MESSAGES": (4 if compact else 8) * programs.sizes + part // 8 * 32 * programs.parts,
            "SUMS": bp.sums.itemsize * (a.n + 1),
            "FIELD": (2 if halves else 4) * (a.n + 1) if bp.with_memory else 0,
        }
        for name, size in wanted.items():
            size = -(-size // 8) * 8
            inside = near + size <= room
            places[f"NEAR_{name}"], places[f"AT_{name}"] = int(inside), near if inside else far
            if inside:
                near += size
            else:
                far += -(-size // 128) * 128
        places["AT_FAR_POSTERIORS"] = far
        self.state = max(128, far + bp.far_posteriors)
        processors = cp.cuda.Device().attributes["MultiProcessorCount"]
        resident = processors * max(1, min(2048 // threads, bp.processor_bytes // (near + bp.fixed_room)))
        self.workers = workers or min(resident, max(processors // 2, 1, CACHE_BYTES // self.state))
        defines = {
            "REAL": "float", "REAL_MAX": "3.402823466e38f", "LIMIT": "65500.f" if compact else "REAL_MAX",
            "COMPACT": int(compact), "HALVES": int(halves),
            "POSTERIOR": "__half" if layout.stored == np.float16 else "float",
            "HISTORY": "__half" if bp.sums == np.float16 else "float",
            "SUM_UNIT": "0.015625f" if bp.sums == np.float16 else "1.f",
            "M": a.m, "N": a.n, "NONE": bp.none, "DEGREE_WORDS": -(-layout.slot_checks.shape[1] // 2),
            "THREADS": threads, "TOGETHER": together, "TASKS": programs.tasks.shape[1],
            "WIDTH": most, "GROUP": layout.edges.shape[3], "INDEX": "u16" if layout.edges.dtype == np.uint16 else "int",
            "SIZES": programs.sizes, "KINDS(f)": " ".join(f"f({k}, {w})" for k, w in enumerate(programs.kinds)),
            "TIER": layout.tier, "ROOM": near, "MOST_SHARED": SHARED_BYTES - bp.fixed_room, "STATE": f"{self.state}ull",
            **places, "ALL": whole.n, "ALL_WORDS": whole.words, "FIXED": len(fixed), "MEMORY": int(bp.with_memory),
            "CHAINS": c.chains, "OWN_WEIGHTS": int(bp.own_weights),
        }
        if not halves:
            defines |= {"PART": f"u{part}", "LEAST_BITS": least}
        code = "".join(f"#define {k} {v}\n" for k, v in defines.items()) + (KERNELS / "bp_tasks.cu").read_text()
        self.kernel = get_kernel(cp.RawModule(code=code, options=("--fmad=false",)), "bp_tasks")
        self.shared = near if near > SHARED_BYTES - bp.fixed_room else 0  # what a launch has to ask for
        if self.shared:
            ctypes.CDLL("libcuda.so.1").cuFuncSetAttribute(ctypes.c_void_p(self.kernel.kernel.ptr), 8, near)
        self.tables = tuple(cp.asarray(np.ascontiguousarray(x)) for x in (
            programs.warps, programs.tasks.view(np.uint64), programs.edges, programs.task_check))


class GpuEnsembleBP:
    """EnsembleBP on the current CUDA device.

    launches: at most so many are on the GPU at once, as with several workers; see ensemble_wide.py.
    halves: all numbers of an update in float16, two at a time; by default if there is room for the posteriors in shared
        memory. The other options are for tests: with halves=False the numbers are float32 but for those in memory.
    posterior: dtype of the posteriors in memory, by default float16 if float32 does not fit into shared memory.
    compact: messages in float16, by default if at most 27 edges belong to a thread.
    sums: dtype of the sums of the posteriors in memory, by default float16 with halves.
    threads: of a lane. together: lanes that a processor has at once. By default as many lanes as have room for their
        posteriors in shared memory, up to MOST_TOGETHER, and as many threads as have enough registers then; and for few
        lanes, which would leave processors idle, blocks of more threads.
    widest: the most edges of a thread.
    workers: thread blocks. By default as many as help the throughput.
    """

    xp: ModuleType = cp

    def __init__(self, plan: EnsemblePlan, *, launches: int = 2, halves: bool | None = None, posterior: Any = None,
                 compact: bool | None = None, sums: Any = None, threads: int | None = None, together: int | None = None,
                 widest: int | None = None, workers: int | None = None, wide: dict[str, Any] | None = None) -> None:
        self.plan, a = plan, plan.reduced
        c, fixed, columns = plan.config, plan.unit_rows.fixed, plan.unit_rows.columns
        heaviest = int(np.diff(a.check_offsets).max())
        self.processor_bytes = min(PROCESSOR_BYTES, most_shared())
        layout = Layout.of(a, 4, None, None, np.float16, self.processor_bytes)
        fits, possible = layout.tier > a.n, heaviest <= 16 * 32
        halves = possible and posterior is None and compact is None if halves is None else halves
        if halves and not possible:
            raise UnsupportedProblem("a check of too many columns for float16")
        if not halves:
            layout = Layout.of(a, 4, None, None, posterior)
        elif not fits:
            layout.tier -= layout.tier % 2  # both numbers of a pair in the same memory
        self.layout, self.halves = layout, halves
        # Teams of blocks if the posteriors do not fit into shared memory, for the same results.
        self.wide = None
        if wide is not None or halves and not (fits or threads or together or plan.factors is not None):
            with suppress(UnsupportedProblem) if wide is None else nullcontext():
                self.wide = Teams(plan, **{"launches": launches, **(wide or {})})
                layout.layer, layout.steps = self.wide.layer, int(self.wide.layer.max()) + 1
        self.compact = halves or (layout.width <= 27 if compact is None else compact)
        self.sums = np.dtype(sums or (np.float16 if halves else np.float32))
        self.order = np.argsort(layout.layer, kind="stable")  # of the checks of the reduced problem
        weights, gammas = plan.tables
        self.with_memory, self.own_weights = gammas is not None, plan.factors is not None
        self.none = a.n + a.n % 2 if halves else a.n  # the slot of no edge, so that the pairs of columns are without it
        # Shared memory: the posteriors first, then what fits
        near = -(-layout.stored.itemsize * (layout.tier + self.none - a.n) // 8) * 8
        self.far_posteriors = 0 if layout.tier > a.n else (
            -(-layout.stored.itemsize * (self.none + 1 - layout.tier) // 128) * 128)
        self.fixed_room = 4 * (a.m // 32 + 1) + 4 * plan.arrays.words + 64
        widest = widest or next(w for w in ((16,) if halves else (12, 27, 31)) if 32 * w >= heaviest)
        default = threads is None and together is None
        together = together or max(1, min(MOST_TOGETHER, self.processor_bytes // (near + self.fixed_room)))
        threads = threads or (128 if together > 2 else 512 // together)
        self.many = Blocks(self, threads, together, widest, near, workers)
        self.few = Blocks(self, 2 * threads, 2, widest, near, workers) if default and together > 2 else self.many
        slots = layout.slot_column
        slot_checks = np.pad(layout.slot_checks, ((0, 0), (0, layout.slot_checks.shape[1] % 2)), constant_values=a.m)
        halved = self._in_pairs(weights[:, slots], gammas[:, slots]) if halves and self.with_memory else None
        self._tables = tuple(cp.asarray(np.ascontiguousarray(x)) for x in (
            slot_checks.view(np.uint32),
            np.concatenate([columns[slots], fixed]).astype(np.int32), a.key[slots], weights[:, slots],
            np.zeros(1, np.float32) if gammas is None or halves else gammas[:, slots],
            np.zeros(2, np.uint32) if halved is None else halved,
        ))
        self._columns = cp.asarray(columns[slots])
        self._settings = np.float32(c.scaling), np.int32(c.max_iterations)
        self._scratch = cp.empty(0, np.uint8)
        self._ticket, self._ticket_base = cp.zeros(1, np.uint32), 0
        self._lanes, self._sums = 0, None
        self._chain = self._hard = self._reliability = cp.empty(0, np.float32)

    @property
    def at_once(self) -> int:
        """The lanes of a large launch that are at work at a time; the others wait for their places."""
        return self.wide.teams * self.wide.lanes if self.wide else self.many.workers

    @staticmethod
    def _in_pairs(*tables: np.ndarray) -> np.ndarray:
        """[runs, columns / 2, tables]: the numbers of two columns in float16 as a word."""
        padded = [np.pad(x, ((0, 0), (0, x.shape[1] % 2))).astype(np.float16) for x in tables]
        return np.stack([np.ascontiguousarray(x).view(np.uint32) for x in padded], axis=2)

    def reduce(self, syndromes: cp.ndarray) -> cp.ndarray:
        """UnitRows.reduce on the GPU."""
        unit = self.plan.unit_rows
        if unit.changes_nothing:
            return syndromes
        if self._sums is None:
            self._sums = [[cp.asarray(x, np.int32) for x in (m.indptr, m.indices)]
                          for m in (unit.kept, unit.must_vanish)]
        parts = [_sum_of_checks(syndromes, start, index, len(start) - 1, syndromes.shape[1],
                                cp.empty((len(syndromes), len(start) - 1), np.uint8)) for start, index in self._sums]
        if parts[1].size and int(parts[1].max()):
            raise ValueError("no error has this syndrome")
        return parts[0]

    def by_slot(self, weights: cp.ndarray) -> cp.ndarray:
        """The weights of shots, float32 [S, n], as start() wants them."""
        return weights[:, self._columns]

    def reserve(self, shots: int, rows: int) -> None:
        whole = self.plan.arrays
        size = shots * self.plan.config.chains * (whole.n if self.wide else self.plan.reduced.n)
        dtype = np.float32 if self.wide and not self.wide.halves else self.layout.stored
        if self._chain.size < size:
            self._chain = cp.empty(0, dtype)  # the old one goes first
            self._chain = cp.empty(size, dtype)
        if len(self._hard) < rows:
            self._hard = self._reliability = cp.empty(0, np.float32)
            hard = cp.empty((rows, whole.words), np.uint32)
            self._reliability = cp.empty((rows, whole.n), np.float32)
            self._hard = hard  # last, as its length says that both are there

    def release(self) -> None:
        """Gives back what reserve() took."""
        self._chain = self._hard = self._reliability = cp.empty(0, np.float32)
        cp.get_default_memory_pool().free_all_blocks()

    def restart(self) -> None:
        """After a call that was broken off, when nothing is on the GPU any more: it may have ended between a launch and
        the lines that count its lanes here."""
        self._ticket.data.memset(0, self._ticket.nbytes)
        self._ticket_base = 0
        if self.wide:
            self.wide.restart()

    def results(self) -> BPBatch:
        none = np.zeros(0)
        return BPBatch(none, none, none, self._hard, self._reliability)

    def run(self, syndromes: Any, shot: np.ndarray, run: np.ndarray, patience: np.ndarray, row: np.ndarray,
            weights: Any = None) -> RunBatch:
        return self.begin(syndromes, shot, run, patience, row, weights)()

    def begin(self, syndromes: Any, shot: np.ndarray, run: np.ndarray, patience: np.ndarray, row: np.ndarray,
              weights: Any = None) -> Callable[[], RunBatch]:
        """Launches the lanes. Returns the function that waits for the results, which has to come before the next launch.
        weights: of the shots, by by_slot(), if they have their own."""
        self.start(syndromes, shot, run, patience, row, weights)
        stream, lanes, order = cp.cuda.get_current_stream(), len(shot), self._order

        def wait() -> RunBatch:
            stream.synchronize()
            if order is None:
                return RunBatch(*(x[:lanes].copy() for x in self._out))
            found = RunBatch(*(np.empty(lanes, x.dtype) for x in self._out))
            for x, there in zip(self._out, (found.iterations, found.residual, found.hash), strict=True):
                there[order] = x[:lanes]
            return found

        return wait

    def start(self, syndromes: cp.ndarray, shot: np.ndarray, run: np.ndarray, patience: np.ndarray, row: np.ndarray,
              weights: Any = None) -> None:
        lanes = len(shot)
        if (weights is not None) != self.own_weights:
            raise ValueError("weights come with the shots if and only if the plan has factors for them")
        self._order = None
        if self.wide:  # lanes of the same run share more accesses to its tables
            self._order = order = np.argsort(run, kind="stable")
            shot, run, patience, row = shot[order], run[order], patience[order], row[order]
        if lanes > self._lanes:  # host memory that the kernel reads and writes itself
            size, self._lanes = max(64, lanes), 0  # until all arrays are there
            self._in = [_pinned((size,), np.int32) for _ in range(4)]
            self._out = [_pinned((size,), t) for t in (np.int32, np.int32, np.uint64)]
            self._on_gpu = [cp.empty(size, np.int32) for _ in range(4)]
            self._pointers = [np.uint64(x.ctypes.data) for x in (*self._in, *self._out)]
            self._lanes = size
        for buffer, values in zip(self._in, (shot, run, patience, row), strict=True):
            buffer[:lanes] = values
        if self.wide:
            size = self.wide.scratch(lanes)
            if self._scratch.size < size:
                self._scratch = cp.empty(0, np.uint8)
                self._scratch = cp.empty(size, np.uint8)
            for there, here in zip(self._on_gpu, self._in, strict=True):
                there[:lanes].data.copy_from_host_async(here.ctypes.data, 4 * lanes)
            self.wide.launch(lanes, self._on_gpu, syndromes, self._scratch, self._chain, self._pointers[4:], self._hard,
                             self._reliability)
            return
        blocks = self.few if lanes <= 2 * self.few.workers else self.many
        workers = min(lanes, blocks.workers)
        if not workers:
            return
        given = self._pointers[:4]
        if lanes > 4 * workers:  # every new lane would wait for the host memory
            for there, here in zip(self._on_gpu, self._in, strict=True):
                there[:lanes].data.copy_from_host_async(here.ctypes.data, 4 * lanes)
            given = self._on_gpu
        if self._scratch.size < workers * blocks.state:
            self._scratch = cp.empty(0, np.uint8)
            self._scratch = cp.empty(workers * blocks.state, np.uint8)
        blocks.kernel((workers,), (blocks.threads,), (
            np.int32(lanes), np.int32(workers), np.uint32(self._ticket_base), self._ticket, *given,
            syndromes, *blocks.tables, *self._tables, *([] if weights is None else [weights]), *self._settings,
            self._scratch, self._chain, *self._pointers[4:], self._hard, self._reliability), shared_mem=blocks.shared)
        if lanes > workers:
            self._ticket_base = (self._ticket_base + lanes) % (1 << 32)
