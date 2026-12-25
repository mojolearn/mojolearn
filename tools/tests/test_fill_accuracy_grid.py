# SPDX-License-Identifier: Apache-2.0
"""tools/oracle/fill_accuracy_grid.py (lane w832) over a three-row fixture, in-process: a 'FILL scipy' row takes SciPy's
number, a 'FILL mpmath' row its closed form in mpmath, and a row whose two workings differ is reported and left as it
was; the file's other text is not touched and a second run computes nothing."""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "oracle"))

import fill_accuracy_grid as tool  # noqa: E402
from agrid_core import to_word  # noqa: E402
from agrid_laws import LAWS, Law  # noqa: E402

REL = "function_conformance_w831_laws.json"
FIXTURE = """{
  "source": "a fixture: 'FILL ..' in this text is not an answer",
  "grid": {"q": [0.5], "rtol": {"pdf": 1e-9, "cdf": 1e-9, "sf": 1e-9, "mean": 1e-12, "var": 1e-11, "entropy": 1e-12, "sk": 1e-10}},
  "distributions": [
    {"name": "expon", "at": {}, "why": "closed raw moments", "grid": {"x": [1.0], "only": ["mean", "var", "entropy", "sk"], "answers": "FILL mpmath"}},
    {"name": "gumbel_r", "at": {}, "why": "integrated moments", "grid": {"x": [0.0], "only": ["mean", "var"], "answers": "FILL mpmath"}},
    {"name": "expon", "at": {"loc": -3.7, "scale": 0.013}, "why": "SciPy's own", "grid": {"x": [-3.69], "only": ["pdf", "cdf"], "answers": "FILL scipy"}},
    {"name": "expon", "at": {}, "why": "a closed form",   "grid": {"x": [0.7, 800.0], "only": ["cdf", "sf"], "answers": "FILL mpmath"}},
    {"name": "w832_two_workings", "at": {}, "why": "differs", "grid": {"x": [0.5], "only": ["cdf"], "answers": "FILL mpmath"}}
  ]
}
"""


def run(tmp_path, capsys, *more):
    code = tool.main(["--write", "--workers", "0", "--root", str(tmp_path), "--files", REL,
                      "--cache", str(tmp_path / "cache"), "--report", str(tmp_path / "report.tsv"), *more])
    return code, capsys.readouterr().out


def hang_or_answer(spec, time_limit):
    """A unit's work for test_pool_kills (the workers import it by name): one unit never ends."""
    if spec["unit"] == "hang":
        time.sleep(3600)
    return {"key": tool.unit_key(spec), "row": spec["row"], "unit": spec["unit"], "problems": {}}


def test_pool_kills_a_unit_over_its_limit(monkeypatch):
    """The time limit holds: a unit that does not answer is killed with its process, kept as over the limit, and
    the units behind it are worked by the process that takes its place (lane w832b: three units had held their
    workers for one to two hours)."""
    monkeypatch.setattr(tool, "GRACE", 1)
    specs = [{"kind": "law", "name": "fixture", "row": "fixture", "file": REL, "unit": unit}
             for unit in ("hang", "after", "last")]
    kept = []
    began = time.time()
    tool.run_pool(specs, 1, 1, kept.append, work=hang_or_answer)
    assert time.time() - began < 60
    assert [item["unit"] for item in kept] == ["hang", "after", "last"], kept
    assert "over the time limit" in kept[0]["problems"]["*"] and "killed" in kept[0]["problems"]["*"], kept[0]
    assert kept[1]["problems"] == {} and kept[2]["problems"] == {}, kept


def test_three_rows(tmp_path, capsys):
    from mpmath import mp, mpf
    # a law whose lower tail depends on the working precision: its two workings cannot agree
    LAWS["w832_two_workings"] = Law(doc="fixture", direct=True, pdf=lambda x: mpf(1),
                                    cdf=lambda x: mpf(1) / 3 + mpf(10) ** -(mp.dps // 5), sf=lambda x: mpf(2) / 3)
    try:
        (tmp_path / REL).write_text(FIXTURE, encoding="utf-8")
        code, said = run(tmp_path, capsys)
        assert code == 0 and "units: 6 to compute" in said, said
        text = (tmp_path / REL).read_text(encoding="utf-8")
        doc = json.loads(text)
        moments, integrated, scipy_row, closed, differs = (entry["grid"]["answers"] for entry in doc["distributions"])
        # The moments are bounded by construction, not by the time limit. expon: its raw moments n! and its entropy 1
        # are closed; each of the five is held against one integral at 30 digits and nothing is integrated at 50 and
        # 80 digits. gumbel_r has no closed raw moments in the table: mean and variance at both precisions, 4
        # integrals. An integral is at most agrid_core.window's caps in probes (5 + 2 * 12 + 2 * (30 + 200) + 60 +
        # 6 * 40 and its seeds, six quantile cuts) and then mpmath's rule on at most 2 * (13 + 1) finite pieces;
        # the density is one exp. (The first version probed a fixed grid out to u = 2^43 and never returned.)
        assert moments["mean"] == 1.0 and moments["var"] == 1.0 and moments["sk"] == [2.0, 6.0], moments
        assert abs(moments["entropy"] - 1.0) <= 1e-15, moments
        assert abs(integrated["mean"] - 0.5772156649015329) <= 1e-15, integrated
        assert abs(integrated["var"] - math.pi ** 2 / 6) <= 1e-15, integrated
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
        # a second run computes again the one unit that carried a problem (its form may have been repaired since),
        # and nothing at all when it is told to keep what was reported
        code, said = run(tmp_path, capsys)
        assert code == 0 and "units: 1 to compute, 0 cached (1 cached with a problem are computed again)" in said, said
        code, said = run(tmp_path, capsys, "--keep-reported")
        assert code == 0 and "units: 0 to compute, 1 cached" in said, said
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
