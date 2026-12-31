"""The host side in C++ (cpp/gpu), which is part of feed._core: ballots.hpp has the rules for batches, batch.cpp the
estimator for them, single_ensemble.cpp and single_estimate.cpp decode single shots."""

from __future__ import annotations

import ctypes
from ctypes import c_double, c_int64, c_void_p
from functools import lru_cache
from typing import Any

import numpy as np

from feed import _core


@lru_cache(maxsize=1)
def library() -> Any:
    """The functions of cpp/gpu with their types."""
    found = ctypes.CDLL(_core.__file__)
    found.ensemble_new.argtypes, found.ensemble_new.restype = [c_void_p], c_void_p
    found.ensemble_delete.argtypes, found.ensemble_delete.restype = [c_void_p], None
    found.ensemble_dismiss.argtypes, found.ensemble_dismiss.restype = [c_void_p], None
    found.ensemble_one.argtypes = [c_void_p] * 3
    i, p = c_int64, c_void_p
    for name, result, *arguments in (
        ("settle", i, i, p, p, p, p, c_double, c_double, p, p),
        ("pools_new", p, i, i, i, i), ("pools_delete", None, p),
        ("pools_start", i, p, i, p, p, p, p, p, p, p),
        ("pools_parents", None, p, i, i, p, p),
        ("pools_children", None, p, i, i, i, i, p, p, p, p, p, p),
        ("pools_classes", None, p, i, p, p, p),
        ("ballots_new", p, i, p), ("ballots_delete", None, p), ("ballots_rows", None, p, i),
        ("ballots_begin", None, p, i, p), ("ballots_nonzero", i, i, i, i, p, i, p, p, p),
        ("ballots_runs", i, p, i, p, i, i, i, p, p, p, p),
        ("ballots_searches", i, p, i, p, i, p, p, p, p, p, p, p, p, p),
        ("ballots_consume", i, p, i, p, p, p),
        ("ballots_counts", None, p, i, p, p),
        ("ballots_words", None, p, i, p, p, p, p, p, p, p),
        ("ballots_classes", i, p, i, p, p, p, p),
        ("ballots_places", i, p, i, p, i, p, p),
    ):
        function = getattr(found, name)
        function.restype, function.argtypes = result, arguments
    return found


def pointers(*arrays: np.ndarray) -> list[int]:
    """Of contiguous arrays, which must outlive the call."""
    for array in arrays:
        assert array.flags.c_contiguous
    return [array.ctypes.data for array in arrays]


def _view(address: int, count: int, dtype: Any) -> np.ndarray:
    """An array in memory of the library, valid until the next call that fills it."""
    dtype = np.dtype(dtype)
    if not count:
        return np.empty(0, dtype)
    return np.frombuffer((ctypes.c_char * (count * dtype.itemsize)).from_address(address), dtype)


class Pools:
    """The words of up to SHOTS shots in the estimator: struct Pools in batch.cpp."""

    def __init__(self, parents: int, classes: int, seeds: int, cutoff: int) -> None:
        self._library = library()
        self.seeds = seeds
        self._pools = self._library.pools_new(parents, classes, seeds, cutoff)

    def __del__(self) -> None:
        self._library.pools_delete(self._pools)

    def start(self, todo: np.ndarray, start: np.ndarray, cost: np.ndarray, label: np.ndarray, hash: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
        most = int((start[todo + 1] - start[todo]).sum())
        index, shot = np.empty(most, np.int64), np.empty(most, np.int32)
        count = self._library.pools_start(
            self._pools, len(todo), *pointers(todo, start, cost, label, hash, index, shot))
        return index[:count], shot[:count]

    def parents(self, room: int, failed: np.ndarray) -> tuple[int, dict[str, np.ndarray]]:
        """The number of pairs, and the arrays for the kernel."""
        out = np.zeros(9, np.int64)
        self._library.pools_parents(self._pools, len(failed), room, *pointers(failed, out))
        number, total, *at = out.tolist()
        shots = len(failed) + 1
        fields = (("pairs", shots, np.int64), ("parents", shots, np.int32), ("parent_word", number, np.int32),
                  ("parent_cost", number, np.int64), ("parent_hash", number, np.uint64),
                  ("parent_label", number, np.uint64), ("parent_old", number, np.uint8))
        return total, {name: _view(a, count, dtype) for a, (name, count, dtype) in zip(at, fields, strict=True)}

    def children(self, count: int, total: int, records: int, found: dict[str, np.ndarray], failed: np.ndarray) -> None:
        names = ("out_record", "out_shot", "out_cost", "out_label", "out_hash")
        self._library.pools_children(self._pools, len(failed), count, total, records,
                                     *pointers(*(found[name] for name in names), failed))

    def classes(self, failed: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, ...]:
        """Sets label; shot, label, slot of the classes to compare, and num_seeds, seed_word, seed_cost, seed_hash."""
        out = np.zeros(8, np.int64)
        self._library.pools_classes(self._pools, len(failed), *pointers(failed, label, out))
        number, *at = out.tolist()
        fields = ((1, np.int64), (1, np.uint64), (1, np.int64), (1, np.int32), (self.seeds, np.int32),
                  (self.seeds, np.int64), (self.seeds, np.uint64))
        views = [_view(a, number * width, dtype) for a, (width, dtype) in zip(at, fields, strict=True)]
        return (*views[:4], *(x.reshape(-1, self.seeds) for x in views[4:]))
