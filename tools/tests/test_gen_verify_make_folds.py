# SPDX-License-Identifier: Apache-2.0
"""A verify test's make with a param_grid of its own and explicit folds, a make given to set_params and a NaN value (audit
w1073a's forms): the statements tools/ops/gen_verify_table.py writes, the packed row they become and the row read back.

    python3 -m pytest -q tools/tests/test_gen_verify_make_folds.py

Each case is one small lane; pytest-xdist splits them."""
import importlib.util
import math
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "gen_verify_table", Path(__file__).resolve().parents[1] / "ops" / "gen_verify_table.py")
T = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(T)

FORM = {"makes": [{"estimator": "Ridge", "construct": [], "refs": []},
                  {"estimator": "GridSearchCV", "construct": [],
                   "refs": [{"param": "estimator", "list": False, "makes": [0], "names": []}],
                   "grid": [{"dict": 0, "key": "alpha", "values": [{"kind": "float", "value": 1.0},
                                                                   {"kind": "float", "value": 10.0}]},
                            {"dict": 1, "key": "cv", "values": [{"kind": "int", "value": 2}]}],
                   "folds": [[[-2, -1], [0, 1]], [[0], [2, 3]]]}],
        "refs": [{"param": "steps", "list": True, "makes": [1], "names": ["best"]}],
        "estimator": "Pipeline", "construct": [], "fit_method": "fit", "grid": [], "fit_keywords": []}


def _read_back(lines):
    """The (field, value) pairs of the lane whose statements are `lines`, from its packed row."""
    packing = T.LanePacking()
    lane = {"name": "t", "kind": 0, "gpu_only": False, "fixture": 0, "fit_form": 0, "before_fit": False, "lines": lines}
    [(pool, [row])] = packing.groups([lane], "t")
    return packing.unpacked(row, pool)[2]


def test_a_makes_folds_are_records_of_rows():
    lines = T.verify_lane_lines(FORM, "t")
    at = lines.index("    var make_1_side_0 = VerifySide()")
    assert lines[at:at + 3] == ["    var make_1_side_0 = VerifySide()",
                                "    make_1_side_0.rows = _i64([Int64(-2), Int64(-1)])",
                                "    make_1.folds.append(make_1_side_0^)"]
    assert sum("VerifySide()" in line for line in lines) == 4  # two folds, two sides each


def test_the_packed_row_holds_the_folds_and_the_grid():
    makes = [value for field, value in _read_back(T.verify_lane_lines(FORM, "t")) if field == "makes"]
    assert [head for _struct, head, _ops in makes] == [["Ridge"], ["GridSearchCV"]]
    sides = [value for field, value in makes[1][2] if field == "folds"]
    # each fold's training rows, then its test rows; the numbers below 0 as given
    assert sides == [("VerifySide", [], [("rows", -2), ("rows", -1)]), ("VerifySide", [], [("rows", 0), ("rows", 1)]),
                     ("VerifySide", [], [("rows", 0)]), ("VerifySide", [], [("rows", 2), ("rows", 3)])]
    grid = [value for field, value in makes[1][2] if field == "grid"]
    assert grid == [("VerifyGrid", [0, "alpha"], [("values", ("float", 1.0)), ("values", ("float", 10.0))]),
                    ("VerifyGrid", [1, "cv"], [("values", ("int", 2))])]
    assert not any(field in ("folds", "grid") for field, _value in makes[0][2])


def test_the_decoder_reads_the_folds():
    text = T.LanePacking().decoder_text()
    assert "def _side(mut r: PackedReader, owner: String) raises -> VerifySide:" in text
    assert "    var v = VerifySide()\n" in text and "v.rows.append(Int64(r.next_int()))" in text
    assert "v.folds.append(_side(r, owner))" in text and "v.grid.append(_grid(r, owner))" in text


def test_set_params_of_a_make_is_a_reference():
    calls = [{"on": -1, "method": "set_params", "values": [{"key": "estimator", "ref": "make:1"}]},
             {"on": -1, "method": "get_params", "digest": True}]
    lines, digest, _named = T.calls_lines(calls, None, "t", 2)
    kept = [value for field, value in _read_back(lines + ["    lane.digest_call = %d" % digest]) if field == "calls"]
    assert ("refs", ("ref", "estimator", False, [1], [])) in kept[0][2]


def test_a_nan_of_a_make_is_a_float():
    form = {"makes": [{"estimator": "make_scorer", "construct": {"zero_division": {"float": "nan"}}}]}
    [make] = [value for field, value in _read_back(T.function_verify_lines(form, "t")) if field == "makes"]
    [value] = [value for field, value in make[2] if field == "values"]
    assert value[0] == "float" and math.isnan(value[1])
