# SPDX-License-Identifier: Apache-2.0
"""THE EXPECTED ANSWER of a verify lane (2026-12-14; docs/plans/VERIFY_THROUGH_THE_PUBLIC_FUNCTIONS.md "Expected
values in the same fit"): tools/ops/gen_verify_table.py writes a function lane's conformance case `expect` list as the
lane's expectation entries (`expectation_lines`, read by core/verify_run.mojo `_answer_check` by the C runner's rule),
the old analytic oracle as one leading entry (`oracle_lines`), packs them into the lane's row (read back by the Python
mirror of the decoder), lists each lane's answer in core/verify_expectations.tsv (`lane_expectations`,
`expectations_tsv_text`) and classifies where an expectation comes from (`expectation_origin`). Pure functions of their
inputs; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_expectations.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _table():
    spec = importlib.util.spec_from_file_location("gen_verify_table", OPS / "gen_verify_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _table()

#: capi/tests/function_conformance_metrics.json's first r2_score case (scikit-learn's docstring value)
R2_EXPECT = [{"name": "score", "values": [0.9486081370449679], "tolerance": 1e-6}]


def test_a_values_expectation_is_one_entry_of_every_list():
    lines = T.expectation_lines(R2_EXPECT, "metrics.r2_score")
    assert lines == ['    lane.expect_names.append(String("score"))',
                     "    lane.expect_forms.append(%d)" % T.EXPECT_VALUES,
                     "    lane.expect_counts.append(1)",
                     "    lane.expect_values.append(Float64(0.9486081370449679))",
                     "    lane.expect_tolerances.append(Float64(1e-06))",
                     '    lane.expect_texts.append(String(""))',
                     "    lane.expect_dtypes.append(-1)",
                     "    lane.expect_ranks.append(-1)"]


def test_text_contains_dtype_and_shape_follow_the_c_runner():
    # a text (or a contained text) is judged instead of values, as capi/tests/function_smoke.c `replay_case` does; a
    # dtype and a shape are judged beside them; a NaN value keeps its word
    lines = T.expectation_lines([
        {"name": "name", "text": "ridge", "values": [1.0], "dtype": "TEXT"},
        {"name": "report", "contains": "line"},
        {"name": "y", "values": [1.0, "nan"], "tolerance": 0, "dtype": "F32", "shape": [2, 1]},
        {"name": "t", "values": [5.0], "dtype": "DATETIME_NS"}], "f")
    forms = [int(x.rsplit("(", 1)[1].rstrip(")")) for x in lines if x.startswith("    lane.expect_forms.append(")]
    assert forms == [T.EXPECT_TEXT | T.EXPECT_DTYPE, T.EXPECT_CONTAINS, T.EXPECT_VALUES | T.EXPECT_DTYPE
                     | T.EXPECT_SHAPE, T.EXPECT_VALUES | T.EXPECT_DTYPE]
    counts = [x for x in lines if x.startswith("    lane.expect_counts.append(")]
    assert counts == ["    lane.expect_counts.append(0)", "    lane.expect_counts.append(0)",
                      "    lane.expect_counts.append(2)", "    lane.expect_counts.append(1)"]
    assert '    lane.expect_texts.append(String("ridge"))' in lines
    assert '    lane.expect_texts.append(String("line"))' in lines
    assert "    lane.expect_dtypes.append(%d)" % T.DTYPE_CODES["TEXT"] in lines
    assert "    lane.expect_dtypes.append(15)" in lines  # MOJOLEARN_DTYPE_DATETIME_NS
    assert "    lane.expect_ranks.append(2)" in lines
    assert lines.count("    lane.expect_extents.append(2)") == 1 and "    lane.expect_extents.append(1)" in lines
    assert any(x.startswith("    lane.expect_values.append(Float64(_bits64(UInt64(") for x in lines)  # the NaN


def test_a_malformed_expectation_refuses_the_table():
    with pytest.raises(T.TableError, match="no MOJOLEARN_DTYPE_ name"):
        T.expectation_lines([{"name": "x", "values": [1.0], "dtype": "Q99"}], "f")
    with pytest.raises(T.TableError, match="an expectation is"):
        T.expectation_lines([{"values": [1.0]}], "f")


def test_the_oracle_is_one_leading_entry():
    lines = T.oracle_lines([2.0, 0.5], 0.0)
    assert lines[:3] == ['    lane.expect_names.append(String(""))',
                         "    lane.expect_forms.append(%d)" % T.EXPECT_LEADING, "    lane.expect_counts.append(2)"]
    assert "    lane.expect_values.append(Float64(0.5))" in lines
    assert "    lane.expect_tolerances.append(Float64(0.0))" in lines


def _lane(lines, kind=1, src=None):
    return {"name": "metrics.r2_score", "kind": kind, "gpu_only": False, "fixture": 0, "fit_form": 0,
            "before_fit": False, "lines": lines, "src": src or {}}


def test_the_expectations_pack_and_read_back_in_order():
    packing = T.LanePacking()
    pool = packing.pr.Pool()
    lines = T.expectation_lines(R2_EXPECT + [{"name": "s", "text": "ok"}], "metrics.r2_score")
    row = packing.row(_lane(lines), pool)
    _struct, _head, ops = packing.unpacked(row, pool.packed())
    got = [(key, value) for key, value in ops if key.startswith("expect_")]
    assert got == [("expect_names", "score"), ("expect_forms", T.EXPECT_VALUES), ("expect_counts", 1),
                   ("expect_values", 0.9486081370449679), ("expect_tolerances", 1e-6), ("expect_texts", ""),
                   ("expect_dtypes", -1), ("expect_ranks", -1),
                   ("expect_names", "s"), ("expect_forms", T.EXPECT_TEXT), ("expect_counts", 0),
                   ("expect_tolerances", 0.0), ("expect_texts", "ok"), ("expect_dtypes", -1), ("expect_ranks", -1)]


def test_where_an_expectation_comes_from():
    assert T.expectation_origin("scikit-learn r2_score docstring data (sklearn/metrics/_regression.py)") == "independent"
    assert T.expectation_origin("the definition evaluated by hand on exact (dyadic) inputs") == "independent"
    assert T.expectation_origin("the value recorded from the CPU column's run") == "recorded"
    # recorded wins over an outside name in the same words: never relabelled independent
    assert T.expectation_origin("scikit-learn's call, its value recorded from our output") == "recorded"
    assert T.expectation_origin("core/metrics_reg_run.mojo:689") == "unstated"
    assert T.expectation_origin("") == "unstated"


def test_the_listing_names_every_lane_and_counts_the_digest_only_ones():
    values = _lane(T.expectation_lines(R2_EXPECT, "metrics.r2_score"),
                   src={"source": "scikit-learn r2_score docstring data"})
    refusal = dict(_lane(['    lane.expect_refusal = String("ValueError: no")']), name="identity.x-refused")
    oracle = dict(_lane(T.oracle_lines([0.5], 0.0), kind=0), name="distributed.analytic_sgd")
    none = dict(_lane([]), name="digest.only")
    assert T.lane_expectations(values) == (["values"], 1, "independent", "scikit-learn r2_score docstring data",
                                           {"independent": 1})
    assert T.lane_expectations(refusal)[:3] == (["refusal"], 1, "own-words")
    assert T.lane_expectations(oracle)[:3] == (["values"], 1, "independent")
    assert T.lane_expectations(none) == ([], 0, "-", "", {})
    text = T.expectations_tsv_text([values, refusal, oracle, none])
    assert ("# lanes 4: with an expectation 3 (function lanes 2, estimator lanes 1; values 2, structure 0, refusal 1), "
            "none 1.") in text
    assert "independent 2" in text and "own-words 1" in text
    assert "\ndigest.only\tfunction\tnone\t0\t0\t0\t0\t-\t-\t\n" in text


#: the shared fixture's form (capi/tests/conformance.cases F record "shared": 12 rows of 3 float32, two classes)
FIXTURE = {"rows": 2, "cols": 2, "x": [0.0, 1.0, 2.0, 3.0], "y": [0.5, 1.5], "y_codes": [0, 1], "classes": 2}
#: a classifier's manifest entry, its fit taking X and class codes
MANIFEST_E = {"name": "GaussianNB", "methods": [
    {"name": "fit", "op": "FIT", "inputs": [{"name": "X", "shape": "[n,d]", "optional": False},
                                            {"name": "y", "shape": "[n]", "optional": False, "class_codes": True}]},
    {"name": "predict_proba", "op": "PREDICT_PROBA", "inputs": [{"name": "X", "shape": "[n,d]"}]}]}


def _est_lane(**call):
    src = {"estimator": "GaussianNB", "fixture": "shared", "fit_method": "fit", "fit_form": "xy",
           "construct": [{"param": "var_smoothing", "kind": "float", "value": 1e-6}], "fit_keywords": [],
           "makes": [], "refs": [], "grid": [],
           "call": dict({"method": "predict_proba", "input": "x", "keywords": []}, **call)}
    return {"name": "GaussianNB", "kind": 0, "own": "GaussianNB", "gpu_only": False, "fixture": 0, "fit_form": 0,
            "before_fit": False, "lines": [], "src": src}


def _member_case(x=None, construct_value=1e-6, expect=None, y_classes=2):
    """A member case as tools/ops/conformance_cases.py normalizes it: the lane's construction, fit and call."""
    fit = {"op": "method", "on": "$self", "name": "fit", "values": [], "classes": y_classes, "expect": [],
           "refusal": [], "arrays": [
               {"key": "X", "to": "x", "dtype": "F32", "shape": [2, 2], "data": x or FIXTURE["x"], "ref": ""},
               {"key": "y", "to": "y", "dtype": "I32", "shape": [2], "data": FIXTURE["y_codes"], "ref": ""}]}
    call = {"op": "method", "on": "$self", "name": "predict_proba", "values": [], "classes": 0, "refusal": [],
            "arrays": [{"key": "X", "to": "x", "dtype": "F32", "shape": [2, 2], "data": x or FIXTURE["x"],
                        "ref": ""}],
            "expect": expect if expect is not None else [
                {"of": "", "column": "any", "tolerance": 0.0, "rtol": 0.0, "abs": False, "shape": [2, -1]},
                {"of": "", "column": "any", "tolerance": 1e-5, "rtol": 0.0, "abs": False, "rows_sum": 1},
                {"of": "", "column": "any", "tolerance": 0.0, "rtol": 0.0, "abs": False, "at": [0], "values": [0.5]}]}
    return {"lane": "csmoke_a", "name": "proba", "fixture": "smoke_fam2b.h: rows of predict_proba sum to one",
            "estimator": "GaussianNB", "column": "any", "files": [], "refusal": [], "calls": [fit, call],
            "construct": [{"param": "var_smoothing", "kind": "float", "value": construct_value, "cols": 0}]}


def test_a_member_case_that_is_the_lanes_call_gives_its_expectations():
    # the same construction, the fixture's X and codes with their count, the same method on the same X: the case's
    # expectations of that call are the lane's; one with a selection (at) stays the C runner's alone
    lines, joined, carried, left, why = T.member_join(_est_lane(), [_member_case()], {"shared": FIXTURE},
                                                      {"GaussianNB": MANIFEST_E})
    assert joined == ["csmoke_a.proba"] and carried == 2 and why == ""
    assert left == ["checks at"]
    forms = [int(x.rsplit("(", 1)[1].rstrip(")")) for x in lines if x.startswith("    lane.expect_forms.append(")]
    assert forms == [T.EXPECT_SHAPE, T.EXPECT_ROWS_SUM]
    assert "    lane.expect_extents.append(-1)" in lines and "    lane.expect_values.append(Float64(1.0))" in lines
    lane = dict(_est_lane(), lines=lines, expect_source="smoke_fam2b.h: rows of predict_proba sum to one")
    kinds, n, _origin, _source, tally = T.lane_expectations(lane)
    assert kinds == ["values", "structure"] and n == 2 and tally == {"structure": 1, "independent": 1}


def test_a_member_case_on_other_data_is_counted_never_joined():
    # only the data differs (the lane's own fixture): listed for an expectation re-derived for the fixture
    other = _member_case(x=[9.0, 1.0, 2.0, 3.0])
    lines, joined, _carried, _left, why = T.member_join(_est_lane(), [other], {"shared": FIXTURE},
                                                        {"GaussianNB": MANIFEST_E})
    assert lines == [] and joined == [] and "other data" in why and T.join_kind(why) == "data only"
    # another construction, another class count: no join, each for its reason
    assert "other settings" in T.member_join(_est_lane(), [_member_case(construct_value=1e-9)], {"shared": FIXTURE},
                                             {"GaussianNB": MANIFEST_E})[4]
    assert T.member_join(_est_lane(), [_member_case(y_classes=3)], {"shared": FIXTURE},
                         {"GaussianNB": MANIFEST_E})[1] == []
    # the codes given as labels (-1) are the same fit when they are every code 0 .. classes - 1
    assert T.member_join(_est_lane(), [_member_case(y_classes=-1)], {"shared": FIXTURE},
                         {"GaussianNB": MANIFEST_E})[1] == ["csmoke_a.proba"]
    # a lane whose digest is its fitted state has no call output to judge
    generic = dict(_est_lane(), src={"construct": [], "fit_keywords": []})
    assert T.join_kind(T.member_join(generic, [_member_case()], {"shared": FIXTURE},
                                     {"GaussianNB": MANIFEST_E})[4]) == "fitted-state digest"


def test_a_lane_that_fits_nothing_joins_the_case_whose_first_call_is_its_call():
    # fit_method "": the lane calls its unfitted state (a layer's forward); the case's first call is that call
    lane = _est_lane()
    lane["src"]["fit_method"] = ""
    case = _member_case()
    case["calls"] = case["calls"][1:]
    lines, joined, carried, _left, why = T.member_join(lane, [case], {"shared": FIXTURE},
                                                       {"GaussianNB": MANIFEST_E})
    assert joined == ["csmoke_a.proba"] and carried == 2 and why == ""


def test_member_expectations_by_the_member_runners_rule():
    entries, why = T.member_entries({"of": "y", "column": "any", "tolerance": 0.1, "rtol": 0.0, "abs": False,
                                     "values": [1.0], "dtype": "F32", "finite": True, "in_set": [0, 1]})
    assert why == "" and [e[1] for e in entries] == [T.EXPECT_VALUES | T.EXPECT_DTYPE, T.EXPECT_FINITE,
                                                     T.EXPECT_IN_SET]
    assert T.member_entries({"of": "y", "column": "cpu", "tolerance": 0.0, "rtol": 0.0, "abs": False,
                             "values": [1.0]})[1] == "column cpu"
    assert T.member_entries({"of": "y", "column": "any", "tolerance": 0.0, "rtol": 1e-6, "abs": False,
                             "values": [1.0]})[1] == "rtol / abs"
    assert T.member_entries({"of": "y", "column": "any", "tolerance": 0.0, "rtol": 0.0, "abs": False,
                             "dtype": "F16"})[1] == "dtype F16"  # (a word the C member runner does not know)
