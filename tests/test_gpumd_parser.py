from isse.io import parse_gpumd_dump

from importlib.util import find_spec
from typing import Literal
from pathlib import Path
import numpy as np
import numpy.testing as npt
import pytest

HAS_CPP = find_spec("isse._cpp") is not None


@pytest.fixture
def filepath(tmp_path: Path) -> Path:
    example_file_content = """2
Lattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 Time=10
Si 0.0 0.0 0.0
Si 1.25 1.25 1.25
"""
    filepath = tmp_path / "example.xyz"
    filepath.write_text(example_file_content, encoding="utf-8")
    return filepath


@pytest.mark.parametrize(
    "backend",
    [
        "auto",
        pytest.param(
            "cpp",
            marks=pytest.mark.skipif(
                condition=not HAS_CPP, reason="No C++ backend installed"
            ),
        ),
        "python",
    ],
)
def test_parser(
    filepath: Path,
    backend: Literal["auto", "cpp", "python"],
) -> None:
    exp_n_frames = 1
    exp_n_atoms = 2
    exp_symbols = ["Si", "Si"]
    exp_cell = np.eye(3, dtype=np.float64) * 5
    exp_time = 10.0
    exp_positions = np.array([[0.0, 0.0, 0.0], [1.25, 1.25, 1.25]], dtype=np.float64)

    trajectory = parse_gpumd_dump(filepath, backend=backend)
    atoms = trajectory[0]

    assert len(trajectory) == exp_n_frames
    assert len(atoms) == exp_n_atoms
    assert atoms.symbols == exp_symbols
    assert float(atoms.info["timestep"]) == exp_time
    npt.assert_array_equal(atoms.cell, exp_cell)
    npt.assert_array_equal(atoms.positions, exp_positions)
