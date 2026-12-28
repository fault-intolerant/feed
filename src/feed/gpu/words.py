"""The words of the shots at work of the ensemble, on the GPU: in the arrays that GpuOSD left them in."""

from __future__ import annotations

from typing import Any

import cupy as cp
import numpy as np

from .kernels import get_kernel
from .osd import _addresses, load_words
from .stages import OSDBatch

ROOM = 1 << 28  # bytes before the words still in use are packed
_GATHER = """
extern "C" __global__ void gather(long long words, const unsigned long long* address, const int* length,
                                  const long long* start, COLUMN* out) {
    // a warp per word
    for (long long k = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; k < words; k += gridDim.x * (blockDim.x / 32)) {
        const COLUMN* const in = (const COLUMN*)address[k];
        for (int i = threadIdx.x % 32; i < length[k]; i += 32) out[start[k] + i] = in[i];
    }
}
"""


class GpuWords:
    """Address: that of the first column on the GPU."""

    def __init__(self, column: np.dtype) -> None:
        self._column, self._owners, self._limit = column, [], ROOM
        kind = {2: "unsigned short", 4: "int"}[column.itemsize]
        self._gather = get_kernel(cp.RawModule(code=_GATHER.replace("COLUMN", kind)), "gather")

    def add(self, found: OSDBatch) -> np.ndarray:
        address, owners = _addresses(found, self._column, flat=True)
        self._owners += owners
        return address

    def load(self, address: np.ndarray, length: np.ndarray) -> np.ndarray:
        return load_words(self._owners, address, length)

    def keep(self, ballots: Any, shots: np.ndarray) -> None:
        """Only the words of these shots are still needed."""
        if sum(owner.nbytes for owner in self._owners) <= self._limit:
            return
        address, length = ballots.places(shots)
        start = np.concatenate([[0], np.cumsum(length, dtype=np.int64)])
        packed = cp.empty(max(1, int(start[-1])), self._column)
        if len(address):
            self._gather((min(1024, len(address)),), (256,), (
                np.int64(len(address)), *map(cp.asarray, (address, length, start[:-1])), packed))
            cp.cuda.get_current_stream().synchronize()
        ballots.move(shots, packed.data.ptr + start[:-1].astype(np.uint64) * np.uint64(packed.itemsize))
        self._owners = [packed]
        self._limit = max(ROOM, 2 * packed.nbytes)
