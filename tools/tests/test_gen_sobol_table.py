# SPDX-License-Identifier: Apache-2.0
"""Tests of tools/ops/gen_sobol_table.py (lane w788): the packaged Sobol' direction numbers. The committed table against the
installed SciPy's file (THE DECIDING CASE), the committed table against the module that names it, what the tool refuses, on
small tables written here, and the answers it fills into the tests.

    python3 -m pytest -q tools/tests/test_gen_sobol_table.py

The cases are independent (each its own temporary tree): pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("gen_sobol_table", ROOT / "tools" / "ops" / "gen_sobol_table.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

#: dimensions 2, 3, 4 as qmc.mojo states them: x + 1, x^2 + x + 1, x^3 + x + 1
KEPT = [(3, [1]), (7, [1, 3]), (11, [1, 3, 1])]


def _arrays(rows):
    """SciPy's two arrays for the given dimensions 2, 3, ..: dimension 1's row first."""
    poly = np.array([1] + [p for p, _ in rows], dtype=np.int64)
    vinit = np.zeros((len(rows) + 1, gen.DEGREE), dtype=np.int64)
    for j, (_, numbers) in enumerate(rows, 1):
        vinit[j, :len(numbers)] = numbers
    return poly, vinit


def _tree(tmp_path):
    for rel in (gen.KEPT, gen.DATA, gen.MODULE):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    return tmp_path


def test_the_committed_table_is_scipys(capsys):
    """THE DECIDING CASE: --check on the repository is rc 0."""
    assert gen.main(["--check"]) == 0, capsys.readouterr()


def test_the_module_names_the_committed_table():
    assert gen.stated(ROOT) == ""


def test_the_kept_rows_are_read_whole():
    rows = gen.kept_rows((ROOT / gen.KEPT).read_text())
    assert len(rows) == 36 and rows[:3] == KEPT
    assert rows[-1] == (2 ** 7 + 2 * 62 + 1, [1, 3, 3, 5, 3, 55, 33])


def test_a_row_is_its_polynomial_and_its_numbers():
    table = gen.rows_of(*_arrays(KEPT + [(13, [1, 1, 5])]), KEPT)
    assert table.shape == (4, 19) and table.dtype == np.dtype("<u4")
    assert table[2].tolist() == [11, 1, 3, 1] + [0] * 15
    assert table[3].tolist() == [13, 1, 1, 5] + [0] * 15
    assert table.tobytes()[:12] == bytes([3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("row, words", [
    ((13, [1, 2, 5]), "m_2 = 2 is not odd"),
    ((13, [1, 1, 9]), "m_3 = 9 is not odd and below 2\\^3"),
    ((12, [1, 1, 5]), "12 is not a polynomial"),
    ((11, [1, 1, 5]), "is there twice"),
    ((2 ** 19 + 1, [1] * 18), "degree 1 to 18"),
    ((13, [1, 1, 5, 1]), "m_4 = 1 is past the degree 3"),
    ((13, [1, 1]), "m_3 = 0 is not odd"),
    ((31, [1, 1, 1, 1]), "31 is not a primitive polynomial"),   # x^4 + x^3 + x^2 + x + 1: irreducible, x^5 = 1
    ((21, [1, 1, 1, 1]), "21 is not a primitive polynomial"),   # x^4 + x^2 + 1 = (x^2 + x + 1)^2
])
def test_a_wrong_row_is_refused(row, words):
    with pytest.raises(gen.Disagree, match=words):
        gen.rows_of(*_arrays(KEPT + [row]), KEPT)


@pytest.mark.parametrize("degree, count", [(1, 1), (2, 1), (3, 2), (4, 2), (6, 6), (8, 16)])
def test_the_primitive_polynomials_are_counted(degree, count):
    """phi(2^s - 1) / s of them: phi(1) / 1, phi(3) / 2 = 1, phi(7) / 3 = 2, phi(15) / 4 = 2, phi(63) / 6 = 6, phi(255) / 8 = 16."""
    every = range((1 << degree) + 1, 2 << degree, 2)
    assert len(every) - len(gen.not_primitive(every)) == count


@pytest.mark.parametrize("dimension, column, words", [
    (21201, 18, "dimension 21201: m_18"), (12000, 2, "dimension 12000: m_2"), (38, 9, "dimension 38: m_9 = 1 is past")])
def test_the_committed_table_is_proved_in_every_dimension(dimension, column, words):
    """The committed words hold; with the last bit of one number changed, wherever it is, they do not."""
    table = np.frombuffer((ROOT / gen.DATA).read_bytes(), dtype="<u4").reshape(-1, 19).copy()
    gen.prove(table)
    table[dimension - 2, column] ^= 1
    with pytest.raises(gen.Disagree, match=words):
        gen.prove(table)


def test_a_table_that_disagrees_with_the_compiled_rows_is_refused():
    with pytest.raises(gen.Disagree, match="dimension 4"):
        gen.rows_of(*_arrays(KEPT[:2] + [(11, [1, 1, 1])]), KEPT)


def test_check_names_a_changed_table_and_a_run_writes_it_back(tmp_path, capsys):
    """One direction number changed: --check is rc 1 and names the file, the module no longer names it, a run mends it."""
    root = _tree(tmp_path)
    data = bytearray((root / gen.DATA).read_bytes())
    data[4 * (19 * 36 + 3)] ^= 2  # dimension 38's m_3
    (root / gen.DATA).write_bytes(data)
    assert "SOBOL_FILE_SHA256" in gen.stated(root)
    assert gen.main(["--check", "--root", str(root)]) == 1
    assert "stale " + gen.DATA in capsys.readouterr().out
    assert gen.main(["--root", str(root)]) == 0
    assert (root / gen.DATA).read_bytes() == (ROOT / gen.DATA).read_bytes()


@pytest.mark.parametrize("name", ["models/sobol_directions.bin", "models/SOBOL-NOTICE.txt"])
def test_every_package_carries_the_table(name):
    """The two lists every package's files come from: the wheel's, which the native archive repackages for the R, Go, Rust,
    C++, Lean, Mojo and Julia packages, the MATLAB toolbox and the Homebrew keg, and the source tree's own."""
    assert '"%s"' % name in (ROOT / "tools" / "ops" / "capi_wheel.py").read_text()
    assert '"%s"' % name in (ROOT / "python_capi" / "pyproject.toml").read_text()
    assert (ROOT / "python_capi" / "mojolearn_capi" / name).is_file()


def test_scipys_points_are_the_documented_ones():
    """The first points of scipy.stats.qmc.Sobol(2, scramble=False), as SciPy's documentation prints them."""
    assert gen.points(2, 4) == [0, 0, 0.5, 0.5, 0.75, 0.25, 0.25, 0.75]
    assert gen.points(2, 2, 2, [2]) == [0.25, 0.75]


def test_an_answer_is_filled_in_its_place():
    asked = []

    def answer(d, n, first, dims):
        asked.append((d, n, first, dims))
        return [0.5, 0.25]
    text = '{"values": "FILL --points 40 2 --first 3 --dims 38,40", "atol": 0}'
    assert json.loads(gen.filled(text, answer)) == {"values": [0.5, 0.25], "atol": 0}
    assert asked == [(40, 2, 3, [38, 40])]


@pytest.mark.parametrize("rel", gen.FILLED)
def test_no_answer_is_left_to_fill(rel):
    text = (ROOT / rel).read_text()
    assert not gen.FILL_RE.search(text), "run tools/ops/gen_sobol_table.py --fill"
    json.loads(text)
