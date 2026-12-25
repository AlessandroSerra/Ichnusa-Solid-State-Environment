"""Tests for the public ALAMODE eigenvector reader."""

import numpy as np
import pytest

from isse.constants import BOHR_TO_ANGSTROM
from isse.io import read_alamode_evec

_LATTICE = "# Lattice vectors of the primitive cell\n1 0 0\n0 1 0\n0 0 1\n"
_HEADER = _LATTICE + "# Number of phonon modes: 3\n# Number of k points : 1\n"
_QPOINT = "## kpoint 1 : 0 0 0\n"
_MODES = (
    "### mode 1 : 0\n1 0\n0 0\n0 0\n"
    "### mode 2 : 0\n0 0\n1 0\n0 0\n"
    "### mode 3 : 0\n0 0\n0 0\n1 0\n"
)


def test_read_alamode_evec_valid_minimal_file(tmp_path):
    path = tmp_path / "modes.evec"
    path.write_text(_HEADER + _QPOINT + _MODES)

    cell, qpoints, eigenvalues, eigenvectors = read_alamode_evec(path)

    np.testing.assert_array_equal(cell, BOHR_TO_ANGSTROM * np.eye(3))
    np.testing.assert_array_equal(qpoints, np.zeros((1, 3)))
    np.testing.assert_array_equal(eigenvalues, np.zeros((1, 3)))
    np.testing.assert_array_equal(eigenvectors, np.eye(3, dtype=complex)[None, :, None, :])


@pytest.mark.parametrize(
    "nmodes, nq, message",
    [
        (0, 1, "Invalid number of phonon modes: 0"),
        (-3, 1, "Invalid number of phonon modes: -3"),
        (4, 1, "Invalid number of phonon modes: 4"),
        (3, 0, "Invalid number of q-points: 0"),
        (3, -1, "Invalid number of q-points: -1"),
    ],
)
def test_read_alamode_evec_validates_declared_counts(tmp_path, nmodes, nq, message):
    path = tmp_path / "invalid_counts.evec"
    path.write_text(
        _LATTICE + f"# Number of phonon modes: {nmodes}\n# Number of k points : {nq}\n" + _QPOINT
    )

    with pytest.raises(ValueError, match=message):
        read_alamode_evec(path)


@pytest.mark.parametrize("marker", ["# Lattice vectors", "## kpoint", "### mode"])
def test_read_alamode_evec_accepts_indented_headers(tmp_path, marker):
    source = _HEADER + _QPOINT + _MODES
    plain = tmp_path / "plain.evec"
    indented = tmp_path / "indented.evec"
    plain.write_text(source)
    indented.write_text("".join(
        (" \t" if line.startswith(marker) else "") + line
        for line in source.splitlines(keepends=True)
    ))

    for expected, actual in zip(read_alamode_evec(plain), read_alamode_evec(indented), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_read_alamode_evec_preserves_imaginary_component(tmp_path):
    path = tmp_path / "complex.evec"
    path.write_text(_HEADER + _QPOINT + _MODES.replace("\n1 0\n", "\n1 0.25\n", 1))

    _, _, _, eigenvectors = read_alamode_evec(path)

    assert eigenvectors[0, 0, 0, 0] == 1 + 0.25j


@pytest.mark.parametrize("component", ["", "1", "1 0 2", "bad 0", "nan 0", "1 inf", "1e400 0"])
def test_read_alamode_evec_rejects_malformed_components(tmp_path, component):
    path = tmp_path / "invalid_component.evec"
    path.write_text(_HEADER + _QPOINT + _MODES.replace("\n1 0\n", f"\n{component}\n", 1))

    with pytest.raises(ValueError, match=r"q-point 1, mode 1.*line 9.*two finite"):
        read_alamode_evec(path)


@pytest.mark.parametrize(
    "contents, message",
    [
        (_LATTICE.removesuffix("0 0 1\n"), "Incomplete ALAMODE lattice block"),
        (
            _HEADER + _QPOINT + _MODES.removesuffix("1 0\n"),
            "Incomplete ALAMODE eigenvector block.*q-point 1.*mode 3",
        ),
    ],
    ids=["lattice", "eigenvector"],
)
def test_read_alamode_evec_reports_truncated_blocks(tmp_path, contents, message):
    path = tmp_path / "truncated.evec"
    path.write_text(contents)

    with pytest.raises(ValueError, match=message):
        read_alamode_evec(path)
