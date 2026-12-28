"""Where the kernels are, and what those of several stages have in common."""

from __future__ import annotations

import ctypes
import re
from contextlib import suppress
from pathlib import Path
from typing import Any

from .stages import UnsupportedProblem

KERNELS = Path(__file__).with_name("kernels")
SHARED_BYTES = 48 * 1024  # shared memory of a block
CACHE_BYTES = 54 << 20  # of the 72 MB of L2 cache of an RTX 4090


def most_shared() -> int:
    """Bytes of shared memory that a block can ask for at a launch: 99 KB on an RTX 4090, 64 KB on Turing."""
    import cupy

    return int(cupy.cuda.Device().attributes["MaxSharedMemoryPerBlockOptin"])


def compiled(code: str, options: tuple[str, ...] | list[str]) -> Any:
    """The module. UnsupportedProblem with the text of a static assertion that fails."""
    import cupy

    module = cupy.RawModule(code=code, options=tuple(options))
    try:
        module.compile()
    except cupy.cuda.compiler.CompileException as error:
        if "static assertion failed" in str(error):
            reason = re.search(r'static assertion failed[^"\n]*"([^"]*)"', str(error))
            raise UnsupportedProblem(reason[1] if reason else "too large for a kernel") from error
        raise
    return module


def get_kernel(module: Any, name: str) -> Any:
    """The function with the largest share of the memory of a processor for shared memory, as all kernels of this
    package. The driver would choose the shares by what the kernels need, and a kernel with a larger one than those
    that are running waits until all of them are over."""
    function = module.get_function(name)
    with suppress(OSError):
        ctypes.CDLL("libcuda.so.1").cuFuncSetCacheConfig(ctypes.c_void_p(function.kernel.ptr), 1)  # PREFER_SHARED
    return function
