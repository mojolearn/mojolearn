# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S OWN .npz FILES (lane w1000): a file of ours is SciPy's byte for byte, SciPy loads it, the files SciPy writes in its
five formats load here, and a cut file is refused. SciPy and NumPy are the outside judge; the arrays are small and written
out by hand. What the core computes is its verify tests' (identity.w1000.npz-*)."""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse")

DENSE = [[0.0, 1.5, 0.0, 0.0], [-2.0, 0.0, 0.0, 3.0]]  # 1.5 at (0, 1), -2 at (1, 0), 3 at (1, 3)
SHAPES = {"csr": ("data", "indices", "indptr"), "csc": ("data", "indices", "indptr"), "coo": ("data", "row", "col"),
          "dia": ("data", "offsets"), "bsr": ("data", "indices", "indptr")}


def _matrix(fmt, dtype):
    dense = np.array(DENSE, dtype=dtype)
    return sp.bsr_array(dense, blocksize=(1, 2)) if fmt == "bsr" else sp.coo_array(dense).asformat(fmt)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("fmt", sorted(SHAPES))
def test_stored_file_is_scipys(tmp_path, fmt, dtype):
    matrix = _matrix(fmt, dtype)
    ours, theirs = tmp_path / "ours.npz", tmp_path / "theirs.npz"
    ml.sparse.save_npz(str(ours), matrix, compressed=False)
    sp.save_npz(str(theirs), matrix, compressed=False)
    assert ours.read_bytes() == theirs.read_bytes()


@pytest.mark.parametrize("compressed", [True, False])
@pytest.mark.parametrize("fmt", sorted(SHAPES))
def test_scipy_loads_ours(tmp_path, fmt, compressed):
    path = tmp_path / "ours.npz"
    ml.sparse.save_npz(str(path), _matrix(fmt, "float64"), compressed=compressed)
    got = sp.load_npz(str(path))
    assert got.format == fmt and got.dtype == np.float64
    assert got.toarray().tolist() == DENSE


@pytest.mark.parametrize("compressed", [True, False])
@pytest.mark.parametrize("fmt", sorted(SHAPES))
def test_scipys_file_loads(tmp_path, fmt, compressed):
    matrix = _matrix(fmt, "float64")
    path = tmp_path / "theirs.npz"
    sp.save_npz(str(path), matrix, compressed=compressed)
    got = ml.sparse.load_npz(str(path))
    assert got.format == fmt and tuple(int(n) for n in got.shape) == (2, 4)
    for name in SHAPES[fmt]:
        assert np.asarray(getattr(got, name)).tolist() == getattr(matrix, name).tolist(), name


@pytest.mark.parametrize("fmt", sorted(SHAPES))
def test_a_loaded_matrix_is_saved_again(tmp_path, fmt):
    theirs, ours = tmp_path / "theirs.npz", tmp_path / "ours.npz"
    sp.save_npz(str(theirs), _matrix(fmt, "float64"), compressed=False)
    ml.sparse.save_npz(str(ours), ml.sparse.load_npz(str(theirs)), compressed=False)
    assert ours.read_bytes() == theirs.read_bytes()


def test_cut_file_is_refused(tmp_path):
    whole, cut = tmp_path / "whole.npz", tmp_path / "cut.npz"
    sp.save_npz(str(whole), _matrix("csr", "float64"))
    cut.write_bytes(whole.read_bytes()[:-30])
    with pytest.raises((ValueError, OSError)):
        ml.sparse.load_npz(str(cut))
