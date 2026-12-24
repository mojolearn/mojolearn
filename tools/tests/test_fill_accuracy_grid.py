# SPDX-License-Identifier: Apache-2.0
"""tools/oracle/fill_accuracy_grid.py (lane w832) over a three-row fixture, in-process: a 'FILL scipy' row takes SciPy's
number, a 'FILL mpmath' row its closed form in mpmath, and a row whose two workings differ is reported and left as it
was; the file's other text is not touched and a second run computes nothing."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "oracle"))

import fill_accuracy_grid as tool  # noqa: E402
from agrid_core import to_word  # noqa: E402
from agrid_laws import LAWS, Law  # noqa: E402

REL = "function_conformance_w831_laws.json"
FIXTURE = """{
  "source": "a fixture: 'FILL ..' in this text is not an answer",
  "grid": {"q": [0.5], "rtol": {"pdf": 1e-9, "cdf": 1e-9, "sf": 1e-9}},
  "distributions": [
    {"name": "expon", "at": {"loc": -3.7, "scale": 0.013}, "why": "SciPy's own", "grid": {"x": [-3.69], "only": ["pdf", "cdf"], "answers": "FILL scipy"}},
    {"name": "expon", "at": {}, "why": "a closed form",   "grid": {"x": [0.7, 800.0], "only": ["cdf", "sf"], "answers": "FILL mpmath"}},
    {"name": "w832_two_workings", "at": {}, "why": "differs", "grid": {"x": [0.5], "only": ["cdf"], "answers": "FILL mpmath"}}
  ]
}
"""


def run(tmp_path, capsys):
    code = tool.main(["--write", "--workers", "0", "--root", str(tmp_path), "--files", REL,
                      "--cache", str(tmp_path / "cache"), "--report", str(tmp_path / "report.tsv")])
    return code, capsys.readouterr().out


def test_three_rows(tmp_path, capsys):
    from mpmath import mp, mpf
    # a law whose lower tail depends on the working precision: its two workings cannot agree
    LAWS["w832_two_workings"] = Law(doc="fixture", direct=True, pdf=lambda x: mpf(1),
                                    cdf=lambda x: mpf(1) / 3 + mpf(10) ** -(mp.dps // 5), sf=lambda x: mpf(2) / 3)
    try:
        (tmp_path / REL).write_text(FIXTURE, encoding="utf-8")
        code, said = run(tmp_path, capsys)
        assert code == 0 and "units: 4 to compute" in said, said
        text = (tmp_path / REL).read_text(encoding="utf-8")
        doc = json.loads(text)
        scipy_row, closed, differs = (entry["grid"]["answers"] for entry in doc["distributions"])
        # the SciPy row: e^-z / scale at z = 0.01 / 0.013
        z = (-3.69 + 3.7) / 0.013
        assert abs(scipy_row["pdf"][0] - math.exp(-z) / 0.013) <= 1e-9 * scipy_row["pdf"][0], scipy_row
        assert abs(scipy_row["cdf"][0] + math.expm1(-z)) <= 1e-9, scipy_row
        # the closed form, to the last place, and the word below float64's range
        assert list(closed) == ["cdf", "sf"] and closed["cdf"][1] == 1.0 and closed["sf"][1] == 0.0, closed
        assert abs(closed["cdf"][0] + math.expm1(-0.7)) <= 3e-16 and abs(closed["sf"][0] - math.exp(-0.7)) <= 3e-16
        # the row whose workings differ stays as it was, and the report says why
        assert differs == "FILL mpmath", differs
        report = (tmp_path / "report.tsv").read_text(encoding="utf-8")
        assert "the two workings differ" in report and "LEFT UNFILLED" in report, report
        # nothing else of the text moved
        assert text.count("\n") == FIXTURE.count("\n") and '"why": "a closed form",   "grid"' in text, text
        assert "'FILL ..' in this text is not an answer" in text
        # a second run finds the unfilled row in its cache
        code, said = run(tmp_path, capsys)
        assert code == 0 and "0 to compute, 1 cached" in said, said
    finally:
        del LAWS["w832_two_workings"]


def test_spans_and_words():
    text = '{"a": [1, {"b": "FILL x"}],  "c": "t"}'
    where = tool.spans(text)
    start, end = where[("a", 1, "b")]
    assert text[start:end] == '"FILL x"' and text[slice(*where[("c",)])] == '"t"'
    from mpmath import mpf
    assert to_word(mpf(10) ** 400) == "inf" and to_word(-mpf(10) ** 400) == "-inf"
    assert to_word(mpf(10) ** -400) == 0.0 and to_word(mpf("0.1")) == 0.1
