"""The way from FEEDDecoder to the GPU: says what is missing, and gives the results the form of the CPU decoder."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any

import numpy as np
from scipy.sparse import csr_array

from .._typing import BitArray
from ..candidate_generators import EnsembleConfig
from ..config import FreeEnergyConfig
from ..problem import DecodingProblem
from .stages import UnsupportedProblem

_MOST_WORDS = 31  # of a search, see osd.py
# Held by the decoder at work, one at a time in a process. Blocks of a kernel may wait for others of their team
# (ensemble_wide.py): with the kernels of two decoders on the GPU, neither may have room for a whole team.
_AT_WORK = Lock()


class GpuEnsemble:
    """The ensemble on GPU 0, called as feed._core.Ensemble. Calls from several threads wait for each other."""

    def __init__(
        self, problem: DecodingProblem, config: EnsembleConfig, free_energy: FreeEnergyConfig
    ) -> None:
        if config.shortlist > _MOST_WORDS:
            raise ValueError(f"device='gpu' needs a shortlist of at most {_MOST_WORDS}")
        require_gpu()
        from .ensemble import make_ensemble

        self._problem, self._process = problem, os.getpid()
        with _clear_errors():
            self._decoder = make_ensemble(problem, config, free_energy=free_energy)

    def decode_batch(self, syndromes: np.ndarray, observables: bool = False) -> BitArray:
        """The corrections of uint8 rows, or the observables that they flip."""
        if os.getpid() != self._process:  # it would wait for threads that only the parent has
            raise RuntimeError(
                "a process made by fork cannot use the GPU decoder of its parent: use the start method "
                "'spawn' of multiprocessing, and create a decoder in each process"
            )
        problem, shots = self._problem, len(syndromes)
        width = problem.num_observables if observables else problem.num_mechanisms
        if not shots:
            return np.zeros((0, width), np.uint8)
        with_labels = observables and width <= 64  # then no correction has to leave the GPU
        with _AT_WORK, _clear_errors():
            found = self._decoder.decode(syndromes, corrections=not with_labels)
        if with_labels:
            bits = np.arange(width, dtype=np.uint64)
            return (found.label[:, None] >> bits & np.uint64(1)).astype(np.uint8)
        supports: Any = found.supports
        shot = np.repeat(np.arange(shots), [len(support) for support in supports])
        column = np.concatenate(supports)
        if observables:
            ones = np.ones(len(column), np.int32)
            words = csr_array((ones, (shot, column)), (shots, problem.num_mechanisms))
            flips = words @ problem.observables.T.astype(np.int32)
            return (flips.toarray() & 1).astype(np.uint8)
        out = np.zeros((shots, width), np.uint8)
        out[shot, column] = 1
        return out


def require_gpu() -> None:
    """Raises ImportError without CuPy, and RuntimeError without a GPU or what compiles its kernels."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("device='gpu' needs Linux and an NVIDIA GPU")
    try:
        import cupy
    except ImportError as error:
        raise ImportError(
            "device='gpu' needs CuPy: pip install \"cupy-cuda12x[ctk]\" installs it for CUDA 12, "
            "with the parts of CUDA that it uses"
        ) from error
    try:
        found = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError as error:
        raise RuntimeError(f"device='gpu' finds no NVIDIA GPU: {error}") from error
    if not found:
        raise RuntimeError("device='gpu' finds no NVIDIA GPU")
    if cupy.cuda.runtime.getDevice():  # the threads of the decoder would still be on GPU 0
        raise RuntimeError("device='gpu' needs GPU 0; choose the GPU with CUDA_VISIBLE_DEVICES")
    if int(cupy.cuda.Device().compute_capability) < 70:
        raise RuntimeError("device='gpu' needs a GPU with compute capability 7.0 (Volta) or later")
    program = '#include <cuda_fp16.h>\nextern "C" __global__ void nothing() {}'
    try:
        cupy.RawModule(code=program).get_function("nothing")
    except Exception as error:  # of many types, by what is missing and the version of CuPy
        raise RuntimeError(
            "device='gpu' cannot compile its kernels, as parts of CUDA are missing: "
            'pip install "cupy-cuda12x[ctk]" adds them for CUDA 12. If you have a CUDA toolkit, '
            "let CUDA_PATH and LD_LIBRARY_PATH lead to it"
        ) from error


@contextmanager
def _clear_errors() -> Iterator[None]:
    """Says what to do if the problem does not fit, into the kernels or into the memory."""
    try:
        yield
    except UnsupportedProblem as error:
        raise ValueError(f"device='gpu' cannot decode this problem, use 'cpu': {error}") from error
    except MemoryError as error:
        raise MemoryError(
            "device='gpu' has too little memory, on the GPU or page-locked on the host. Close other "
            "programs on the GPU, raise the limit of CuPy (CUPY_GPU_MEMORY_LIMIT) if there is one, "
            f"or use device='cpu': {error}"
        ) from error
