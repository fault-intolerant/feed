import os
import platform
import re
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup


def compile_flags() -> list[str]:
    # -ffp-contract=off: with fused operations the corrections would depend on the platform
    flags = ["-O3", "-ffp-contract=off"]
    is_arm = platform.machine().lower() in ("arm64", "aarch64")
    if os.environ.get("FEED_NATIVE") == "1":
        flags.append("-mcpu=native" if is_arm else "-march=native")
    elif not is_arm:
        flags.append("-march=x86-64-v2")  # POPCNT; every x86-64 processor since about 2009
    return flags


def description() -> str:
    """README.md for PyPI, where links to files of the repository need the whole address."""
    version = re.search(r'^version = "(.+)"$', Path("pyproject.toml").read_text(), re.MULTILINE)
    assert version
    files = f"https://github.com/fault-intolerant/feed/blob/v{version[1]}/"
    return re.sub(r"\]\((?!https?:|#)", f"]({files}", Path("README.md").read_text("utf-8"))


def sorted_paths(pattern: str) -> list[str]:
    return sorted(str(path) for path in Path().glob(pattern))


setup(
    long_description=description(),
    long_description_content_type="text/markdown",
    ext_modules=[
        Pybind11Extension(
            "feed._core",
            sources=sorted_paths("cpp/**/*.cpp"),
            depends=sorted_paths("cpp/**/*.hpp"),
            cxx_std=20,
            extra_compile_args=compile_flags(),
        ),
    ],
)
