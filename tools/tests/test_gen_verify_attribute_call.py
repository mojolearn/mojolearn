# SPDX-License-Identifier: Apache-2.0
"""Lane w1035: A FITTED ATTRIBUTE READ AMONG A TEST'S CALLS ({"method": "attribute:<name>"}): tools/ops/gen_member_schema.py
reads it, tools/ops/gen_verify_table.py writes it as any call (core/verify_run.mojo `_run_lane_call`),
tools/ops/check_verify_test_words.py knows its one field and tools/ops/verify_method_coverage.py judges the fit before it by
it. Small schemas written here; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_attribute_call.py
"""
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"
sys.path.insert(0, str(OPS))
import check_verify_test_words as CW  # noqa: E402
import gen_member_schema as gen  # noqa: E402
import gen_verify_table as T  # noqa: E402
import verify_method_coverage as MC  # noqa: E402

SCALER = {"name": "Scaler", "family": "SCALER", "params": [], "attributes": [
    {"name": "mean_", "dtype": "F32"}, {"name": "names_", "dtype": "text"}, {"name": "best_", "state": True},
    {"name": "tree_", "container": "named"}],
    "methods": [{"name": "fit", "op": "FIT", "output": {"form": "self"}},
                {"name": "transform", "op": "TRANSFORM", "output": {"form": "rows"}}]}
MAKER = {"name": "Scaler.from_file", "constructs": "Scaler", "params": [], "methods": []}
BY_CLASS = {"Scaler": SCALER, "Scaler.from_file": MAKER}
FIT, MEAN = {"method": "fit"}, {"method": "attribute:mean_", "digest": True}


def _problems(*calls, first=False):
    del gen._PROBLEMS[:]
    gen._verify_calls(SCALER, list(calls), 1, "t", first=first, make_classes=[SCALER], by_class=BY_CLASS)
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    return found


@pytest.mark.parametrize("calls", [
    (FIT, MEAN), (FIT, dict(MEAN, on=0)), (FIT, dict(MEAN, expect=[{"name": "mean_", "values": [1.0]}])),
    ({"make": "Scaler", "as": "$s"}, dict(MEAN, on="$s")), ({"make": "Scaler.from_file", "as": "$s"}, dict(MEAN, on="$s"))])
def test_an_attribute_of_numbers_is_read_where_the_class_is_known(calls):
    assert _problems(*calls) == []


@pytest.mark.parametrize("call", [
    dict(MEAN, method="attribute:scale_"), dict(MEAN, method="attribute:"), dict(MEAN, method="attribute:names_"),
    dict(MEAN, method="attribute:best_"), dict(MEAN, method="attribute:tree_"), dict(MEAN, on="$elsewhere"),
    dict(MEAN, values=[{"key": "a", "kind": "int", "integer": 1}]), dict(MEAN, arrays=[]), dict(MEAN, keywords={}),
    {"method": "attribute:mean_", "refusal": "no"}, dict(MEAN, tamper=True)])
def test_any_other_read_is_refused(call):
    assert any("reads an attribute of numbers" in p for p in _problems(FIT, call, MEAN)), call


def test_calls_before_the_fit_read_no_attribute():
    assert any("reads an attribute of numbers" in p for p in _problems({"method": "attribute:mean_"}, first=True))


def test_it_is_written_as_a_call_and_named_by_its_attribute():
    lines, digest, _named = T.calls_lines([FIT, MEAN], None, "t", 1)
    assert digest == 1 and '    var call_1 = VerifyCall(String("attribute:mean_"))' in lines
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [SCALER]}))

    def checks(name):
        test = {"estimator": "Scaler", "calls": [FIT, MEAN], "expect": [{"name": name, "values": [1.0]}]}
        return [check for check, _why in CW.test_problems(test, reader)]
    assert checks("mean_") == [] and checks("maen_") == ["output"]


def test_a_parameter_is_read_the_same_way_and_judges_get_params():
    """Lane w1076: {"method": "get_params:<name>"}."""
    cls = dict(SCALER, params=[{"name": "copy"}])
    read = {"method": "get_params:copy", "expect": [{"name": "copy", "values": [1.0], "atol": 0.0}]}

    def problems(call):
        del gen._PROBLEMS[:]
        gen._verify_calls(cls, [FIT, MEAN, call], 0, "t", make_classes=[], by_class={"Scaler": cls})
        found = list(gen._PROBLEMS)
        del gen._PROBLEMS[:]
        return found
    assert problems(read) == []
    for wrong in (dict(read, method="get_params:cpoy"), dict(read, method="get_params:"), dict(read, keywords={}),
                  dict(read, tamper=True)):
        assert any("reads a parameter" in p for p in problems(wrong)), wrong
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [cls]}))

    def checks(name):
        test = {"estimator": "Scaler", "note": "by hand", "calls": [FIT, MEAN, dict(read, expect=[{"name": name, "values": [1.0]}])]}
        return [check for check, _why in CW.test_problems(test, reader)]
    assert checks("copy") == [] and checks("cpoy") == ["output"]

    def status(call):
        src = {"estimator": "Scaler", "fit_method": "", "note": "by hand", "calls": [FIT, call]}
        lane = {"name": "t", "kind": 0, "src": src, "lines": T.own_call_lines(src["calls"], []), "estimator": "Scaler"}
        manifest = {"estimators": [cls], "functions": []}
        rows = MC.table_rows(manifest, [MC.lane_words(MC.Classes(manifest), lane)], {})
        return {row["name"]: row["status"] for row in rows}["*.get_params"]
    assert status(read) == "judged" and status({"method": "get_params:copy"}) != "judged"


def test_it_judges_the_fit_before_it_and_no_other_call():
    manifest = {"estimators": [SCALER], "functions": []}

    def status(*calls):
        src = {"estimator": "Scaler", "fit_method": "", "note": "by hand", "calls": list(calls)}
        lane = {"name": "t", "kind": 0, "src": src, "lines": T.own_call_lines(src["calls"], []), "estimator": "Scaler"}
        rows = MC.table_rows(manifest, [MC.lane_words(MC.Classes(manifest), lane)], {})
        return {row["name"]: row["status"] for row in rows if row["kind"] == "method"}
    stated = dict(MEAN, expect=[{"name": "mean_", "values": [1.0], "atol": 0.0}])
    assert status(FIT, stated) == {"Scaler.fit": "through", "Scaler.transform": "none"}
    assert status(FIT, MEAN)["Scaler.fit"] == "executed" and status(stated, FIT)["Scaler.fit"] == "executed"
    # a transform has an answer of its own, which its state's attribute does not state
    assert status(FIT, {"method": "transform"}, stated)["Scaler.transform"] == "executed"
