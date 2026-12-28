"""What the schedule of single shots (single_ensemble.py) needs for the estimator, see single_estimate.cpp."""

from __future__ import annotations

import ctypes
from ctypes import c_double, c_int64, c_uint64, c_void_p
from typing import Any

import cupy as cp
import numpy as np

from .estimator import FIRST_EXPANSIONS, HEAD, WIDE
from .osd import _pinned

OUT_OF_MEMORY = 2  # CUDA_ERROR_OUT_OF_MEMORY


def failure(error: int) -> str:
    """error: of the driver, see enum cudaError_enum."""
    return f"a launch or a kernel failed on the GPU: error {error} of CUDA" + (
        "" if error else ", so a kernel has ended without its results")


class _Bell(ctypes.Structure):
    _fields_ = [("go", c_int64), ("closing", c_int64), ("answer", c_int64), ("late", c_int64 * 5)]


_NUMBERS = ("keep", "capacity", "support_bytes", "cap", "words", "records", "classes", "seeds", "warps",
            "processors", "wide", "passes", "parents", "beside", "budget", "states", "phases", "first_expansions",
            "cutoff")
_PAIR_FIELDS = ("counters", "salt", "pairs", "parents", "parent_word", "parent_cost", "parent_hash", "parent_label",
                "parent_old", "shots", "number", "num_new", "heads", "chunks", "staged", "target", "staged_words",
                "staged_length")
_VALLEY_FIELDS = ("num_seeds", "seed_word", "seed_cost", "seed_hash", "task", "reset", "max_expansions", "max_states")


class _EstimatorSettings(ctypes.Structure):
    _fields_ = [
        *((name, c_void_p) for name in (
            "launch", "query", "stream", "combine", "explore", "pair_args", "valley_args", "staged")),
        ("on_gpu", c_uint64), ("head", c_int64), ("rows", c_int64), ("seeds_staged", c_void_p), ("seed_bytes", c_int64),
        *((name, c_void_p) for name in (
            "status", "out_cost", "out_hash", "out_label", "out_record", "out_counters", "out", "out_sum")),
        *((name, c_int64) for name in _NUMBERS), *((name, c_double) for name in ("gate", "lone", "gap")),
        *((f"at_{name}", c_int64) for name in (*_PAIR_FIELDS, *_VALLEY_FIELDS)),
        ("salt", c_uint64), ("number", c_int64), ("decoding", c_void_p),
        ("few", c_int64), ("most_different", c_int64),
        *((name, c_void_p) for name in ("check_start", "check", "cost", "contest", "contest_args", "contest_gone")),
        *((name, c_int64) for name in ("contest_classes", "contest_threads", "at_contest_classes")),
        *((f"contest_{name}", c_void_p) for name in (
            "first", "slot", "first_seed", "seed_word", "seed_cost", "seed_hash", "winner")),
        ("tried", c_int64), ("spent", c_double * 2), ("error", c_int64),
    ]


class SingleEstimate:
    """The host side of GpuEstimator for one shot (single_estimate.cpp)."""

    ROWS = 1024  # words of the OSD, at most

    def __init__(self, stage: Any, osd: Any, stream: Any, rows: int = ROWS) -> None:
        self._stage, self.stream = stage, stream
        c, size = stage.config, stage.size
        driver = ctypes.CDLL("libcuda.so.1")
        classes = min(size["CLASSES"], stage._processors)  # more of them than one launch of explore_few can hold
        seed_bytes = classes * (size["SEEDS"] * 20 + 16) + 256
        rows, row_bytes = min(rows, size["WORDS"]), size["CAP"] * stage._column.itemsize
        self._staged = _pinned((HEAD + rows * row_bytes,), np.uint8)
        self._seeds, self._turns = _pinned((seed_bytes,), np.uint8), cp.zeros(2, np.uint32)
        self._args = {kind: np.zeros_like(stage._args[kind]) for kind in ("pairs", "valleys")}
        support, found = stage._store["support"], stage._found
        found["out_counters"][4] = 0  # the number of the last launch, perhaps by an earlier object of this class
        pointer = lambda f: ctypes.cast(f, c_void_p)  # noqa: E731
        self._settings = _EstimatorSettings(
            launch=pointer(driver.cuLaunchKernel), query=pointer(driver.cuStreamQuery),
            stream=stream.ptr, combine=stage._combine.kernel.ptr,
            explore=stage._explore_few.kernel.ptr, pair_args=self._args["pairs"].ctypes.data,
            valley_args=self._args["valleys"].ctypes.data, staged=self._staged.ctypes.data,
            on_gpu=support.data.ptr - HEAD, head=HEAD, rows=rows, seeds_staged=self._seeds.ctypes.data,
            seed_bytes=seed_bytes,
            **{name: found[name].ctypes.data for name in (
                "status", "out_cost", "out_hash", "out_label", "out_record", "out_counters")},
            keep=osd.size["KEEP"] + 1, capacity=osd.size["CAP"], support_bytes=stage._column.itemsize, cap=size["CAP"],
            words=size["WORDS"], records=size["RECORDS"], classes=classes, seeds=size["SEEDS"], warps=size["WARPS"],
            processors=stage._processors, wide=WIDE, passes=c.recombination_passes, parents=c.recombination_parents,
            beside=stage._classes_beside,
            budget=stage._budget, states=stage._limit, phases=stage._phases, first_expansions=FIRST_EXPANSIONS,
            cutoff=stage.cutoff, gate=c.margin_gate, lone=c.lone_class_energy_limit, gap=c.adaptive_gap,
            salt=int(stage._rng.integers(1 << 63)), number=0,
            **{f"at_{name}": self._args[kind].dtype.fields[name][1]
               for kind, names in (("pairs", _PAIR_FIELDS), ("valleys", _VALLEY_FIELDS)) for name in names},
        )

    def claim(self) -> None:
        """The arrays of the stage as they are now, which it may have replaced."""
        self._stage._reserve(int(self._settings.classes))
        for kind, args in self._args.items():
            args[...] = self._stage._args[kind]
        self._args["pairs"]["turns"] = self._turns.data.ptr
        out = self._stage._valley_out
        self._settings.out, self._settings.out_sum = out["out"].ctypes.data, out["out_sum"].ctypes.data

    def room(self) -> bool:
        """In the table of words, which the stage clears."""
        return self._stage._keys <= self._stage.size["HASH"] // 4
