from importlib.util import find_spec
from pathlib import Path
from typing import Literal

from ..core.structures import Trajectory
from .extxyz._parse_gpumd_py import parse_gpumd_dump as parse_python

HAS_CPP = find_spec("isse._cpp") is not None


def parse_gpumd_dump(
    filename: str | Path,
    *,
    backend: Literal["auto", "python", "cpp"] = "auto",
) -> Trajectory:
    """
    Parse a GPUMD dump file as a lazy trajectory.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the GPUMD dump file.
    backend : {"auto", "python", "cpp"}, default="auto"
        Parsing backend. If "auto", the C++ backend is used when
        available, otherwise the Python backend is selected.

    Returns
    -------
    Trajectory
        Lazy trajectory providing access to individual frames.

    Raises
    ------
    ValueError
        If the requested backend is invalid.
    ImportError
        If the C++ backend is requested but not available.
    """

    if backend not in ("auto", "python", "cpp"):
        raise ValueError(f"Invalid parsing backend: {backend!r}")

    if backend == "auto":
        backend = "cpp" if HAS_CPP else "python"

    if backend == "cpp":
        if not HAS_CPP:
            raise ImportError("ISSE C++ backend is not available")

        from .extxyz._parse_gpumd_cpp import parse_gpumd_dump as parse_cpp

        return parse_cpp(filename)

    return parse_python(filename)
