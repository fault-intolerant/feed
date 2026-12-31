"""Small C++ libraries for the tests, made with the compiler c++."""

import ctypes as ct
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SOURCES = Path(__file__).resolve().parents[2] / "cpp" / "atom_loss"


def library(code: str, *flags: str) -> ct.CDLL:
    """The functions of this code. It can include the files of cpp/atom_loss."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("needs the compiler c++")
    shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC", "-pthread"]
    with tempfile.TemporaryDirectory() as folder:
        source, out = Path(folder) / "library.cpp", Path(folder) / "library.so"
        source.write_text(code)
        command = [compiler, "-std=c++20", *flags, *shared, f"-I{SOURCES}", source, "-o", out]
        subprocess.run(command, check=True)
        return ct.CDLL(str(out))
