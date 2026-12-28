"""Tests of device="gpu" and its stages. Those that need a GPU are skipped without one."""

from typing import Any

import pytest


def needs_gpu() -> Any:
    """CuPy. Skips the test, or the module that calls this, if the GPU cannot be used."""
    from feed.gpu.decoder import require_gpu

    try:
        require_gpu()
    except (ImportError, RuntimeError) as error:
        pytest.skip(str(error), allow_module_level=True)
    import cupy

    return cupy
