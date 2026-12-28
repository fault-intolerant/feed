"""The classes of a single shot in one launch (kernels/single_classes.cu): all phases of the budget without a return to
the host. Its search takes the states with a warp each, that of the stage (explore) with a whole block: which one is
sooner depends on the length of the words, so single_estimate.cpp tries both on the first shots."""

from __future__ import annotations

import ctypes
from typing import Any

import cupy as cp
import numpy as np

from .estimator import _HEADER, _HOST, FIRST_EXPANSIONS, SOURCE
from .kernels import compiled, get_kernel
from .osd import _pinned
from .stages import UnsupportedProblem

CLASSES = 64  # of a shot, at most
TEAM = 8  # warps of a block, at most


class OneContest:
    def __init__(self, stage: Any) -> None:
        many, size = stage._many, stage.size
        # struct Crew, as in estimator.py
        warp = (4 * size["WN"] + 36 * size["ROW"] + (stage._column.itemsize + 1) * (many["LONG"] + size["MW"])
                + 16 * many["KEPT"] + 760)
        team = min(TEAM, (49_152 - 8 * many["QUEUE"] - 4 * many["EARLIEST"] - 512) // warp)
        if team < 1:
            raise UnsupportedProblem("more shared memory than a block can have")
        defines = {**size, **many, "NT": 32 * team, "TEAM": team, "SEATS": 1}
        module = compiled(
            "".join(SOURCE.with_name(f"{name}.cu").read_text()
                         for name in ("pairs", "estimator", "single_classes")),
            (*(f"-D{k}={v}" for k, v in defines.items() if k not in _HOST),
             "-DCOLUMN=" + ("u16" if stage._column == np.uint16 else "int")))
        self.kernel, self.threads = get_kernel(module, "compare_one"), 32 * team
        self._stage, seeds = stage, size["SEEDS"]
        self._gpu = {
            "rooms": cp.zeros(CLASSES * stage._room_type.itemsize, np.uint8),  # nothing is visited
            "header": cp.empty(CLASSES * _HEADER.itemsize, np.uint8), "sum": cp.empty(CLASSES, np.float64),
            "score": cp.empty(CLASSES, np.float64), "room": cp.zeros(CLASSES, np.int32),
            "pending": cp.zeros(1, np.int32), "initial": cp.zeros(1, np.int32),
            "ready": cp.full(2 * CLASSES, 0xFFFFFFFF, np.uint32),
            "empty_rooms": cp.full(CLASSES, 0xFFFFFFFF, np.uint32),
            "counters": cp.zeros(5, np.uint32), "ring": cp.zeros(3, np.uint32), "gone": cp.zeros(1, np.uint32)}
        self.host = {
            "first": _pinned((2,), np.int32), "slot": _pinned((CLASSES,), np.int32),
            "first_seed": _pinned((CLASSES + 1,), np.int32), "seed_word": _pinned((CLASSES * seeds,), np.int32),
            "seed_cost": _pinned((CLASSES * seeds,), np.int64), "seed_hash": _pinned((CLASSES * seeds,), np.uint64),
            "winner": _pinned((1,), np.int32)}
        self.host["first"][:] = 0
        self.args = np.zeros_like(stage._args["contest"])
        self.gone = ctypes.c_void_p(self._gpu["gone"].data.ptr)
        for name, value in (("shots", 1), ("rooms", CLASSES), ("phases", stage._phases), ("budget", stage._budget),
                            ("first_expansions", FIRST_EXPANSIONS), ("states", stage._limit),
                            ("gap", stage.config.adaptive_gap)):
            self.args[name] = value

    def claim(self) -> None:
        """The arrays of the stage as they are now."""
        v = self.args["v"]
        v[...] = self._stage._args["valleys"]
        for name, array in self._gpu.items():
            if name != "gone":
                (v if name == "rooms" else self.args)[name] = array.data.ptr
        for name, array in self.host.items():
            (v if name in ("seed_word", "seed_cost", "seed_hash") else self.args)[name] = array.ctypes.data

    def settings(self) -> dict[str, int]:
        """Of struct EstimatorSettings."""
        fields = self.args.dtype.fields
        assert fields is not None
        return {"contest_args": self.args.ctypes.data, "contest_gone": ctypes.addressof(self.gone),
                "contest_classes": CLASSES, "contest_threads": self.threads, "at_contest_classes": fields["classes"][1],
                **{f"contest_{name}": array.ctypes.data for name, array in self.host.items()}}
