# SPDX-License-Identifier: Apache-2.0
"""Tests of tools/ops/gen_sobol_table.py (lane w788): the packaged Sobol' direction numbers. The committed table against Joe
and Kuo's own text (THE DECIDING CASE) and against the module that names it, the text's lines worked by hand, what the tool
refuses, on small tables written here.

SciPy, which carries the same numbers, is an oracle HERE and nowhere in the tool (`_scipys_points`): the committed table is
compared with its copy, and the verify tests' answers past dimension 37 with its own points. Those answers were made so; for
a new one, call `_scipys_points`.

    python3 -m pytest -q tools/tests/test_gen_sobol_table.py

It needs NumPy; the three comparisons with SciPy are skipped where it is not installed (the pixi `test` environment has it).
The cases are independent (each its own temporary tree): pytest-xdist splits them (`-n auto`) when it is installed.
"""
import hashlib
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
HEAD = "d       s       a       m_i     \n"
TEXT = HEAD + "2       1       0       1 \n3       2       1       1 3 \n4       3       1       1 3 1 \n"


def _table():
    return np.frombuffer((ROOT / gen.DATA).read_bytes(), dtype="<u4").reshape(-1, 19)


def _tree(tmp_path):
    for rel in (gen.SOURCE, gen.KEPT, gen.DATA, gen.MODULE):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    return tmp_path


def test_the_committed_table_is_joe_and_kuos(capsys):
    """THE DECIDING CASE: --check on the repository is rc 0."""
    assert gen.main(["--check"]) == 0, capsys.readouterr()


def test_the_module_names_the_committed_table():
    assert gen.stated(ROOT) == ""


def test_the_module_names_the_source():
    digest = hashlib.sha256((ROOT / gen.SOURCE).read_bytes()).hexdigest()
    assert "\n%s, sha256\n%s.\n" % (gen.SOURCE, digest) in (ROOT / gen.MODULE).read_text()


def test_the_text_is_read_by_hand():
    """Dimension 5 is x^3 + x^2 + 1: a = 2, its two inner coefficients 1 and 0, so the word is 8 + 4 + 1."""
    assert gen.read_table(TEXT + "5 3 2 1 1 1\r\n\n") == KEPT + [(13, [1, 1, 1])]


@pytest.mark.parametrize("text, words", [
    ("", "not the headings"),
    (TEXT[len(HEAD):], "not the headings"),
    (TEXT + "6 3 2 1 1 1\n", "begins 6 3 2 where dimension 5's is due"),
    (TEXT + "5 3\n", "begins 5 3 where dimension 5's is due"),
    (TEXT + "5 3 2 1 1\n", "has 2 initial numbers, not its degree's 3"),
    (TEXT + "5 3 2 1 1 1 1\n", "has 4 initial numbers, not its degree's 3"),
    (TEXT + "5 3 4 1 1 1\n", "a = 4 is not the inner coefficients"),
    (TEXT + "5 19 2 1 1 1\n", "a degree of 19"),
    (TEXT + "5 3 2 1 x 1\n", "a word that is no number"),
])
def test_a_text_that_is_not_right_is_refused(text, words):
    with pytest.raises(gen.Disagree, match=words):
        gen.read_table(text)


def test_the_kept_rows_are_read_whole():
    rows = gen.kept_rows((ROOT / gen.KEPT).read_text())
    assert len(rows) == 36 and rows[:3] == KEPT
    assert rows[-1] == (2 ** 7 + 2 * 62 + 1, [1, 3, 3, 5, 3, 55, 33])


def test_a_row_is_its_polynomial_and_its_numbers():
    table = gen.rows_of(KEPT + [(13, [1, 1, 5])], KEPT)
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
        gen.rows_of(KEPT + [row], KEPT)


@pytest.mark.parametrize("degree, count", [(1, 1), (2, 1), (3, 2), (4, 2), (6, 6), (8, 16)])
def test_the_primitive_polynomials_are_counted(degree, count):
    """phi(2^s - 1) / s of them: phi(1) / 1, phi(3) / 2 = 1, phi(7) / 3 = 2, phi(15) / 4 = 2, phi(63) / 6 = 6, phi(255) / 8 = 16."""
    every = range((1 << degree) + 1, 2 << degree, 2)
    assert len(every) - len(gen.not_primitive(every)) == count


@pytest.mark.parametrize("dimension, column, words", [
    (21201, 18, "dimension 21201: m_18"), (12000, 2, "dimension 12000: m_2"), (38, 9, "dimension 38: m_9 = 1 is past")])
def test_the_committed_table_is_proved_in_every_dimension(dimension, column, words):
    """The committed words hold; with the last bit of one number changed, wherever it is, they do not."""
    table = _table().copy()
    gen.prove(table)
    table[dimension - 2, column] ^= 1
    with pytest.raises(gen.Disagree, match=words):
        gen.prove(table)


def test_a_table_that_disagrees_with_the_compiled_rows_is_refused():
    with pytest.raises(gen.Disagree, match="dimension 4"):
        gen.rows_of(KEPT[:2] + [(11, [1, 1, 1])], KEPT)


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


def test_a_source_that_is_short_or_absent_writes_nothing(tmp_path, capsys):
    for rel in (gen.SOURCE, gen.KEPT):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / gen.KEPT, tmp_path / gen.KEPT)
    assert gen.main(["--root", str(tmp_path)]) == 2
    assert "is not there" in capsys.readouterr().err
    (tmp_path / gen.SOURCE).write_text(TEXT)
    assert gen.main(["--root", str(tmp_path)]) == 2
    assert "ends at dimension 4, not 21201" in capsys.readouterr().err
    assert not (tmp_path / gen.DATA).exists() and not (tmp_path / gen.MODULE).exists()


@pytest.mark.parametrize("name", ["models/sobol_directions.bin", "models/SOBOL-NOTICE.txt"])
def test_every_package_carries_the_table(name):
    """The two lists every package's files come from: package_parts.py's, the wheel's, which the native archive repackages for
    the R, Go, Rust, C++, Lean, Mojo and Julia packages, the MATLAB toolbox and the Homebrew keg, and the source tree's own."""
    assert '"%s"' % name in (ROOT / "tools" / "ops" / "package_parts.py").read_text()
    assert '"%s"' % name in (ROOT / "python_capi" / "pyproject.toml").read_text()
    assert (ROOT / "python_capi" / "mojolearn_capi" / name).is_file()


# ---------------------------------------------------------------- SciPy as the oracle

NO_ORACLE = "SciPy, the oracle this compares with, is not installed (the pixi `test` environment has it)"


def _scipys_points(d, n, first=0, dims=None):
    """SciPy's own points first .. first + n - 1 of Sobol(d, scramble=False), each cut to the 24 bits a float32 keeps, by
    rows (of dimensions `dims`, the first being 1)."""
    import warnings
    from scipy.stats import qmc
    engine = qmc.Sobol(d, scramble=False)
    if first:
        engine.fast_forward(first)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (a count that is no power of 2)
        sample = np.floor(engine.random(n) * 2.0 ** 24) / 2.0 ** 24
    if dims is not None:
        sample = sample[:, [j - 1 for j in dims]]
    return [float(x) for x in sample.ravel()]


def test_the_committed_table_is_scipys_copy():
    """scipy/stats/_sobol_direction_numbers.npz, a row a dimension with dimension 1's unread: `poly` the polynomial's word,
    `vinit` m_1 .. m_18. The table's own source is Joe and Kuo's file; SciPy's copy is only compared against."""
    scipy_stats = pytest.importorskip("scipy.stats", reason=NO_ORACLE)
    with np.load(Path(scipy_stats.__file__).resolve().parent / "_sobol_direction_numbers.npz", allow_pickle=False) as doc:
        poly, vinit = doc["poly"], doc["vinit"]
    table = _table()
    assert np.array_equal(table[:, 0], poly[1:]) and np.array_equal(table[:, 1:], vinit[1:])


def test_scipys_points_are_the_documented_ones():
    """The first points of scipy.stats.qmc.Sobol(2, scramble=False), as SciPy's documentation prints them: the oracle itself.
    The table's own source is Joe and Kuo's file; SciPy is only compared against."""
    pytest.importorskip("scipy.stats", reason=NO_ORACLE)
    assert _scipys_points(2, 4) == [0, 0, 0.5, 0.5, 0.75, 0.25, 0.25, 0.75]
    assert _scipys_points(2, 2, 2, [2]) == [0.25, 0.75]


def test_the_verify_tests_answers_are_scipys_points():
    """Point 174762 of 64 dimensions, and of the last ones of 21,201. The table's own source is Joe and Kuo's file; SciPy's
    points are only compared against."""
    pytest.importorskip("scipy.stats", reason=NO_ORACLE)
    lanes = json.loads((ROOT / "src/core/schema/verify_lanes.d/qmc_sobol_w788.json").read_text())["lanes"]
    lane, = [x for x in lanes if x["lane"] == "identity.judged.sobol-packaged"]
    assert lane["expect"]["values"] == _scipys_points(64, 1, 174762)
    cases = json.loads((ROOT / "src/capi/tests/member_cases_w788.json").read_text())["cases"]
    case, = [x for x in cases if x["name"] == "w788_sobol_last_dimensions"]
    expect, = case["calls"][1]["expect"]
    assert expect["values"] == _scipys_points(21201, 1, 174762, [at + 1 for at in expect["at"]])
