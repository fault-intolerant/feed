"""The BP runs of the ensemble on problems too large for the shared memory of a processor: kernels/bp_team.cu.

Teams of thread blocks decode some lanes in step, with the posteriors of a column side by side. The results are
those of bp_tasks.cu with the same layers and numbers.
"""

from __future__ import annotations

from typing import Any

import cupy as cp
import numpy as np
from scipy.sparse import csr_array

from .arrays import ProblemArrays
from .ensemble_stages import EnsemblePlan
from .kernels import CACHE_BYTES, KERNELS, SHARED_BYTES, get_kernel
from .layers import check_layers, neighbours
from .stages import UnsupportedProblem

PROCESSORS = 114  # for which the layers are chosen, so that the results are the same on every GPU
KNOWN = 65504.0  # the weight of a column whose value is known, as in the kernel


class TeamProgram:
    """The tasks of the warps of a team: tables of kernels/bp_team.cu."""

    def __init__(self, a: ProblemArrays, layer: np.ndarray, columns: np.ndarray, blocks: int, places: int, near: int,
                 widest: int, step: int, line: int, sector: int) -> None:
        """columns: numbers of the columns of a in the kernel. places: of a block, near: of a warp. widest: the most
        edges of a place. step: they are a multiple of it. line, sector: columns in a line of the cache, and in
        the part of it that is loaded at once."""
        weight = np.diff(a.check_offsets)
        seats, warps = blocks * places, places // near
        flags: list[int] = []
        steps: list[list[tuple[int, int, int, list[int]]]] = []  # of a step: first place, width, split, checks
        for k in range(int(layer.max()) + 1):
            checks = np.flatnonzero(layer == k)
            checks = checks[np.argsort(-weight[checks], kind="stable")]
            for width in range(step, widest + 1, step):  # the narrowest that needs one step, else the widest
                parts = self._pack(checks, weight, width, places, near, seats)
                if parts is not None and len(parts) == 1:
                    break
            if parts is None:
                raise UnsupportedProblem("a check has more columns than a block has room for")
            for i, tasks in enumerate(parts):
                steps.append(tasks)
                flags.append(int(i == len(parts) - 1) | 2 * any(split > near for _, _, split, _ in tasks))
        self.widths = sorted({max(step, -(-int(weight[c[0]]) // split // step) * step)
                             for tasks in steps for _, _, split, c in tasks})
        self.steps, self.flags = len(steps), np.array(flags, np.uint8)
        width = self.widths[-1]
        table = np.full((len(steps), seats, width), -1, np.int64)
        self.step_check = np.full((len(steps), seats), a.m, np.uint16)
        self.tasks = np.zeros((len(steps), blocks * warps), np.uint16)
        self.used = 0
        for s, tasks in enumerate(steps):
            for first, _, split, checks in tasks:
                edges = max(step, -(-int(weight[checks[0]]) // split // step) * step)
                for w in range(first // near, first // near + max(1, split // near)):
                    self.tasks[s, w] = edges // 4 | (split.bit_length() - 1) << 4
                self.used += max(near, split)
                for i, c in enumerate(checks):
                    mine = columns[a.check_columns[a.check_offsets[c] : a.check_offsets[c + 1]]]
                    self.step_check[s, first + i * split] = c
                    self._place(table[s, first + i * split : first + (i + 1) * split, :edges], mine, near, line)
        self.table = table
        self._load_early(near, sector)

    def _load_early(self, near: int, sector: int) -> None:
        """Puts the edges first whose columns the layer before changes, for all places of a warp together, and tells in
        the tasks how many fours of edges have some. The other posteriors are loaded before the blocks have met."""
        changed, now = np.ones(int(self.table.max()) // sector + 1, bool), []
        for s, table in enumerate(self.table):
            for w in np.flatnonzero(self.tasks[s]):
                edges = 4 * int(self.tasks[s, w] & 15)
                mine = table[w * near : (w + 1) * near, :edges]
                late = (changed[mine // sector] & (mine >= 0)).any(axis=0) | (s == 0)  # nothing is early in the first
                mine[:] = mine[:, np.argsort(~late, kind="stable")]
                self.tasks[s, w] |= -(-int(late.sum()) // 4) << 8
            now.append(table[table >= 0] // sector)
            changed[:] = False
            if self.flags[s] & 1:  # else the next step belongs to the same layer
                changed[np.concatenate(now)] = True
                now = []

    @staticmethod
    def _place(table: np.ndarray, columns: np.ndarray, near: int, line: int) -> None:
        """Spreads the columns of a check over its places, table [places, width]. A warp loads those with the same
        second index together, which is one access for those in one line of the cache."""
        places, width = table.shape
        cells = min(places, near)
        rows = [table[w : w + cells, j] for j in range(width) for w in range(0, places, cells)]
        columns = np.sort(columns)
        free = [[] for _ in range(cells + 1)]  # rows by the number of their free cells
        free[cells] = rows[::-1]
        groups = np.split(columns, np.flatnonzero(np.diff(columns // line)) + 1)
        parts = [g[i : i + cells] for g in groups for i in range(0, len(g), cells)]
        parts.sort(key=len, reverse=True)
        while parts:
            part = parts.pop(0) if len(parts[0]) > 1 else parts.pop()
            room = next((k for k in range(len(part), cells + 1) if free[k]), None)
            if room is None:  # divide it
                k = max(k for k in range(cells + 1) if free[k])
                parts.append(part[k:])
                part, room = part[:k], k
            row = free[room].pop()
            row[cells - room : cells - room + len(part)] = part
            free[room - len(part)].append(row)

    @staticmethod
    def _pack(checks: np.ndarray, weight: np.ndarray, width: int, places: int, near: int, seats: int
              ) -> list[list[tuple[int, int, int, list[int]]]] | None:
        """Steps with the tasks for these checks, sorted by weight, with at most `width` edges per place."""
        steps: list[list[tuple[int, int, int, list[int]]]] = [[]]
        at, i = 0, 0
        while i < len(checks):
            split = 1
            while split * width < weight[checks[i]]:
                split *= 2
            if split > places:
                return None
            size = max(split, near)  # whole warps; splits only get smaller, so the parts of a check stay in a block
            if at + size > seats:
                steps.append([])
                at = 0
            count = max(1, near // split)
            steps[-1].append((at, width, split, checks[i : i + count].tolist()))
            at, i = at + size, i + count
        return steps


def apart(a: ProblemArrays, layer: np.ndarray) -> np.ndarray:
    """The layers in an order in which those that follow each other have few columns in common, the last and the first
    one too. Then more posteriors can be loaded early, and BP needs no more iterations, often fewer."""
    count = int(layer.max()) + 1
    column = np.repeat(np.arange(a.n), np.diff(a.column_offsets))
    table = csr_array((np.ones(len(column), np.int32), (layer[a.column_checks], column)), shape=(count, a.n))
    common = (table @ table.T).toarray()
    tour, left = [0], set(range(1, count))
    while left:
        tour.append(min(left, key=lambda k: (common[tour[-1], k], k)))
        left.remove(tour[-1])
    better = count > 3
    while better:  # by turning a part of the tour round
        better, t = False, np.array(tour)
        for i in range(1, count - 1):
            j = np.arange(i + 1, count)  # the part from i to j
            after = t[(j + 1) % count]
            gain = common[t[i - 1], t[i]] + common[t[j], after] - common[t[i - 1], t[j]] - common[t[i], after]
            k = int(gain.argmax())
            if gain[k] > 0:
                t[i : j[k] + 1] = t[i : j[k] + 1][::-1].copy()
                better = True
        tour = t.tolist()
    place = np.empty(count, layer.dtype)
    place[tour] = np.arange(count)
    return place[layer]


class Teams:
    """The kernel with its tables. halves: all numbers in float16, else in float32. lanes: of a team. threads: of a
    block. together: blocks of a processor. blocks: of a team. teams: at most so many at once. widest: the most edges of a
    place. layer: of each check. By default the layers are chosen for the shortest time.
    launches: at most so many are on the GPU at once, of this or of other objects with the same numbers. Blocks that wait
    hold their places on the processors, so the incomplete teams of all launches must leave one free."""

    def __init__(self, plan: EnsemblePlan, *, launches: int = 2, halves: bool = True, lanes: int = 16,
                 threads: int | None = None, together: int | None = None, blocks: int | None = None,
                 teams: int | None = None, widest: int = 16, layer: np.ndarray | None = None) -> None:
        a, whole, c = plan.reduced, plan.arrays, plan.config
        fixed, columns = plan.unit_rows.fixed, plan.unit_rows.columns
        pairs, one = lanes // 2, 2 if halves else 4
        heaviest = int(np.diff(a.check_offsets).max())  # a block has room for it
        threads = threads or next((x for x in (128, 256) if heaviest <= x // pairs * widest), 512)
        together = together or 512 // threads
        places, near = threads // pairs, 32 // pairs
        processors = int(cp.cuda.Device().attributes["MultiProcessorCount"])
        weight = np.diff(a.check_offsets)
        split = np.maximum(near, 2 ** np.ceil(np.log2(np.ceil(weight / widest))).astype(int))  # places of a check
        close = neighbours(a)
        size_of_team = self._bytes(plan, lanes, one, split.sum() * pairs, widest)

        def best_team(layer: np.ndarray, processors: int, launches: int) -> tuple[float, int]:
            """The most iterations of all lanes per time, up to a factor, and the blocks of a team for that. The formula
            is a rough fit to measured times: what is not in the steps takes as long as 10 of them, and a step takes
            longer with more blocks that wait for each other."""
            size, places_at_once = np.bincount(layer, split), processors * together
            blocks = np.arange(-(-int(split.max()) // places), (places_at_once - 1) // launches + 2)  # so many may wait
            steps = np.ceil(size[:, None] / (blocks * places)).sum(axis=0)
            teams = np.maximum(1, np.minimum(places_at_once // blocks, CACHE_BYTES // size_of_team))
            rate = teams / ((steps + 10) * (blocks + 50))
            k = int(rate.argmax())
            return float(rate[k]), int(blocks[k])

        if layer is None:  # more layers have fewer checks, so that there is room for more teams
            fewest = check_layers(close, a.m)
            sizes = sorted({round(np.bincount(fewest).max() * x) for x in (1, 0.9, 0.8, 0.7, 0.6, 0.5)})
            layers = [fewest, *(check_layers(close, max(1, x)) for x in sizes)]
            layer = apart(a, max(layers, key=lambda x: best_team(x, PROCESSORS, 2)[0]))
        self.layer, blocks = layer, blocks or best_team(layer, processors, launches)[1]
        program = TeamProgram(a, layer, columns, blocks, places, near, widest, 4,
                                             max(1, 128 // (lanes * one)), max(1, 32 // (lanes * one)))
        steps, seats, width, n = program.steps, blocks * places, program.widths[-1], whole.n
        words = -(-width // 16)
        batches = -(-n // (16 * near) // (blocks * threads // 32))  # of the columns, for a warp
        # An edge that only fills up a place has one of 32 more columns, which stay infinite.
        rows = np.where(program.table < 0, n + -n % 4 + np.arange(seats)[:, None] % 32, program.table) * one * lanes
        parts = [one * (n + 36) * lanes, one * n * lanes, one * n * lanes * (plan.tables[1] is not None),
                 8 * words * steps * seats * pairs, 4 * one * steps * seats * pairs, 4 * (a.m // 32 + 1) * lanes,
                 4 * batches * blocks * threads]
        self.state = sum(-(-size // 128) * 128 for size in parts)
        near_hard = 4 * batches * threads  # bytes
        shared = 4 * (steps // 16 + 1) * threads + steps * (1 + 2 * (threads // 32)) + 16 * lanes * (threads // 32)
        if shared > SHARED_BYTES:
            raise UnsupportedProblem("too many layers")
        self.halves, self.lanes, self.blocks, self.threads, self.together = halves, lanes, blocks, threads, together
        # what the lanes at work use in the cache; a lane has messages only where there are edges
        used = self._bytes(plan, lanes, one, program.used * pairs, width)
        self.used = used
        self.teams = teams or max(1, min(processors * together // blocks, CACHE_BYTES // used))
        degree = int(np.diff(a.column_offsets).max())
        column_checks = np.full((n, degree + degree % 2), a.m, np.uint16)
        lengths = np.diff(a.column_offsets)
        column = np.repeat(np.arange(a.n), lengths)
        column_checks[columns[column], np.arange(len(column)) - a.column_offsets[column]] = a.column_checks
        key = np.zeros(n, np.uint64)
        key[columns] = a.key
        weights, gammas = plan.tables
        number = np.float16 if halves else np.float32
        spread = lambda x, other: self._spread(x, columns, n, other).astype(number)  # noqa: E731
        defines = {
            "HALVES": int(halves), "M": a.m, "N": n, "FIXED": len(fixed), "DEGREE_WORDS": column_checks.shape[1] // 2,
            "STEPS": steps, "THREADS": threads, "LANES": lanes, "TEAM": blocks, "TOGETHER": together, "WIDTH": width,
            "WIDTHS(f)": " ".join(f"f({w})" for w in program.widths),
            "MEMORY": int(gammas is not None), "CHAINS": c.chains, "NEAR_HARD": int(shared + near_hard <= SHARED_BYTES),
            "STATE": f"{self.state}ull",
        }
        code = "".join(f"#define {k} {v}\n" for k, v in defines.items()) + (KERNELS / "bp_team.cu").read_text()
        self.kernel = self._compile(code)
        self._tables = tuple(cp.asarray(np.ascontiguousarray(x)) for x in (
            program.flags, program.tasks, rows.astype(np.uint32), program.step_check, column_checks.view(np.uint32),
            key, fixed.astype(np.int32) if len(fixed) else np.zeros(1, np.int32), spread(weights, KNOWN),
            np.zeros(2, number) if gammas is None else np.stack([spread(weights, KNOWN), spread(gammas, 0)], axis=2)))
        self._settings = np.float32(c.scaling), np.int32(c.max_iterations)
        self._counters, self._block_base, self._ticket_base, self._launch = cp.zeros(2, np.uint32), 0, 0, 0
        size = 256 + (4 * 4 + 8) * lanes  # struct Team
        self._teams = cp.zeros(self.teams * size, np.uint8)

    def _compile(self, code: str) -> Any:
        return get_kernel(cp.RawModule(code=code, options=("--fmad=false",)), "bp_team")

    @classmethod
    def _bytes(cls, plan: EnsemblePlan, lanes: int, one: int, records: int, width: int) -> int:
        """What the lanes of a team use in every iteration."""
        return int(lanes * one * plan.arrays.n * (2 + (plan.tables[1] is not None)) + records * 8 * -(-width // 16)
                   + plan.reduced.m * lanes * 2 * one)

    @staticmethod
    def _spread(table: np.ndarray, columns: np.ndarray, n: int, other: float) -> np.ndarray:
        found = np.full((len(table), n), other, np.float32)
        found[:, columns] = table
        return found

    def scratch(self, lanes: int) -> int:
        return min(self.teams, -(-lanes // self.lanes)) * self.state

    def restart(self) -> None:
        """See GpuEnsembleBP.restart()."""
        self._counters.data.memset(0, self._counters.nbytes)
        self._block_base = self._ticket_base = 0

    def launch(self, lanes: int, given: Any, syndromes: cp.ndarray, scratch: cp.ndarray, chain: cp.ndarray, out: Any,
               hard: cp.ndarray, reliability: cp.ndarray) -> None:
        """given: addresses or arrays of the shot, run, patience and row of the lanes. out: of their results."""
        teams = min(self.teams, -(-lanes // self.lanes))
        self._launch = self._launch % 0xFFFFFFFF + 1
        self.kernel((teams * self.blocks,), (self.threads,), (
            np.int32(lanes), np.uint32(self._launch), np.uint32(self._block_base), np.uint32(self._ticket_base),
            self._counters, self._teams, *given, syndromes, *self._tables, *self._settings, scratch, chain, *out, hard,
            reliability))
        self._block_base = (self._block_base + teams * self.blocks) % (1 << 32)
        self._ticket_base = (self._ticket_base + lanes + teams) % (1 << 32)  # every team asks once in vain
