"""Layers of checks for BP on a GPU: two checks of a layer share no column, so updating the checks of a layer in parallel
gives the result of serial BP which visits one check after the other."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .arrays import ProblemArrays
from .kernels import SHARED_BYTES
from .stages import UnsupportedProblem


def neighbours(arrays: ProblemArrays) -> list[set[int]]:
    """The checks that share a column with each check, itself included."""
    a = arrays
    near: list[set[int]] = [set() for _ in range(a.m)]
    for v in range(a.n):
        rows = a.column_checks[a.column_offsets[v] : a.column_offsets[v + 1]].tolist()
        for r in rows:
            near[r].update(rows)
    return near


def check_layers(near: list[set[int]], room: int, tries: int = 16) -> np.ndarray:
    """Layer of each check, int32 [m]: two checks of a layer share no column, and a layer has at most room
    checks. The fewest layers that some greedy orders give."""
    m = len(near)
    degree = np.array([len(x) for x in near])
    best: list[int] | None = None
    rng = np.random.default_rng(20261222)
    for t in range(tries):
        layer = [-1] * m
        order = np.arange(m) if t == 0 else np.argsort(-(degree + 20 * rng.random(m)))
        size: list[int] = []
        for r in order.tolist():
            used = {layer[x] for x in near[r]}
            k = 0
            while k < len(size) and (k in used or size[k] >= room):
                k += 1
            if k == len(size):
                size.append(0)
            size[k] += 1
            layer[r] = k
        if best is None or max(layer) < max(best):
            best = layer
    assert best is not None
    return np.array(best, np.int32)


@dataclass
class Layout:
    """How the checks and columns of a problem are spread over layers, threads and memory: the tables of the kernels."""

    threads: int  # per lane
    split: int  # threads per check
    layer: np.ndarray  # of each check
    steps: int  # layers
    width: int  # edges per thread
    stored: np.dtype  # of the posteriors in memory
    tier: int  # slots in shared memory
    slot_column: np.ndarray  # int32 [n], the columns as the steps first meet them, so that these loads are of neighbours
    slot_checks: np.ndarray  # uint16 [n, degree], m: none
    edges: np.ndarray  # slots [steps, groups, threads, group], n: no edge
    step_check: np.ndarray  # uint16 [steps, threads], m: none

    @classmethod
    def of(cls, a: ProblemArrays, real: int, threads: int | None = None, split: int | None = None,
           posterior: Any = None, shared: int = SHARED_BYTES) -> Layout:
        """real: bytes of a number. shared: bytes of shared memory for a block."""
        weight = np.diff(a.check_offsets)
        # A step takes longer with more edges per thread, but with more threads per check fewer checks fit into it.
        # The formula is a rough fit to measured times; more threads per lane leave room for fewer lanes.
        near, choices = neighbours(a), []
        for size, price in ((256, 1.0), (512, 1.4)) if threads is None else ((threads, 1.0),):
            for k in (1, 2, 4, 8, 16, 32) if split is None else (split,):
                width = -(-int(weight.max()) // k)
                if width <= 31 and k <= size:
                    layer = check_layers(near, size // k)
                    choices.append(((int(layer.max()) + 1) * (10 + width) * price, size, k, layer))
        if not choices or a.m >= (1 << 16) - 1:
            raise UnsupportedProblem("too many mechanisms per check, or too many checks")
        _, threads, split, layer = min(choices, key=lambda x: x[0])
        steps, width = int(layer.max()) + 1, -(-int(weight.max()) // split)
        edges = np.full((steps, width, threads), -1, np.int64)
        step_check = np.full((steps, threads), a.m, np.uint16)
        for s in range(steps):
            for i, c in enumerate(np.flatnonzero(layer == s)):
                columns = a.check_columns[a.check_offsets[c] : a.check_offsets[c + 1]]
                step_check[s, i * split : (i + 1) * split] = c
                for q in range(split):
                    part = columns[q::split]
                    edges[s, : len(part), i * split + q] = part
        met = edges.reshape(-1)
        met = met[met >= 0]
        _, at = np.unique(met, return_index=True)
        slot_column = np.concatenate([met[np.sort(at)], np.setdiff1d(np.arange(a.n), met)]).astype(np.int32)
        room = shared - 4 * (a.m // 32 + 1) - 4 * a.words - 64
        stored = np.dtype(posterior or (
            f"f{real}" if real * (a.n + 1) <= room or real == 8 else np.float16))
        tier = min(a.n + 1, room // stored.itemsize)
        if tier <= a.n:  # the columns with the most checks into shared memory
            weights = np.diff(a.column_offsets)[slot_column]
            by_weight = np.argsort(-weights, kind="stable")
            first = np.zeros(a.n, bool)
            first[by_weight[:tier]] = True
            slot_column = np.concatenate([slot_column[first], slot_column[~first]])
        slot_of = np.empty(a.n + 1, np.int64)
        slot_of[slot_column], slot_of[a.n] = np.arange(a.n), a.n  # -1: no edge
        edges = slot_of[edges]
        index, group = np.uint16 if a.n + a.n % 2 < 1 << 16 else np.int32, 4  # both numbers for no edge
        groups = -(-width // group)
        table = np.full((steps, groups * group, threads), a.n, index)
        table[:, :width] = edges
        table = table.reshape(steps, groups, group, threads).transpose(0, 1, 3, 2)
        degree = int(np.diff(a.column_offsets).max())
        slot_checks = np.full((a.n, degree), a.m, np.uint16)
        for slot, v in enumerate(slot_column):
            rows = a.column_checks[a.column_offsets[v] : a.column_offsets[v + 1]]
            slot_checks[slot, : len(rows)] = rows
        return cls(threads, split, layer, steps, width, stored, tier, slot_column, slot_checks, table, step_check)
