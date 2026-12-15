# SPDX-License-Identifier: Apache-2.0
"""REAL UPSTREAM TREE MODELS IMPORTED THROUGH THE C FUNCTIONS (2026-12-15; suite module, no `main`: the release check
tests/native/release_tree_import_check.mojo runs it). It replaces the tree-import evidence tool (tools/ops/
interop_evidence.py `tree`, on lane/interop-evidence-20261211 only) and asserts what it asserted, through the library's C
functions (ImportedTreeModel made by name, mojo_api) on the linked column's library:

  for each of XGBoost, LightGBM and CatBoost: the model file the real library wrote (tests/native/fixtures/
  tree_import_upstream/: xgboost.json, lightgbm.txt, catboost.json; provenance in its generate.py) is imported with
  model_file=; format_ is the library's name; predict(output_margin=True) on the six fixed inputs (the float32 values at
  and on either side of the split's threshold, -4, 4 and a missing value) answers six float32 margins, each within
  rtol 1e-5 and atol 1e-6 of the margin the originating library predicted after reloading its own file (cases.json
  raw_margin: an outside source, the tolerances the old tool used)

A required file that is absent fails the check (red, never skipped). Light: three one-split models, six rows each;
serial (three imports of a few kilobytes).
"""
from std.math import nan, isnan
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_free, pb_call_kw, pb_attr_texts, f64s
from native.release_common import read_text
from mojo_api.capi_extern import MEMBER_F32

comptime TREE_FIXTURES = "tests/native/fixtures/tree_import_upstream"
comptime TREE_CASES = "tests/native/fixtures/tree_import_upstream/cases.json"
comptime TREE_RTOL = 1e-5
comptime TREE_ATOL = 1e-6


def _json_numbers(text: String, case: String, key: String) raises -> List[Float64]:
    """The array `key` of the object `case` of cases.json (the generator's indent-2 form: one number or null a line),
    null read as NaN. Refused in words when the case or the key is not there."""
    var at = text.find("\"" + case + "\": {")
    require(at >= 0, String(TREE_CASES) + " has no case " + case)
    var start = text.find("\"" + key + "\": [", at)
    require(start >= 0, String(TREE_CASES) + " case " + case + " has no " + key)
    start = text.find("[", start) + 1
    var end = text.find("]", start)
    require(end > start, String(TREE_CASES) + " case " + case + ": " + key + " is not closed")
    var body = String(text[byte=start:end])
    var parts = body.split(",")
    var out = List[Float64]()
    for i in range(len(parts)):  # small-loop(six values)
        var word = String(String(parts[i]).strip())
        if word.byte_length() == 0:
            continue
        if word == "null":
            out.append(nan[DType.float64]())
        else:
            out.append(atof(word))
    return out^


def _json_text(text: String, case: String, key: String) raises -> String:
    """The string value `key` of the object `case` of cases.json."""
    var at = text.find("\"" + case + "\": {")
    require(at >= 0, String(TREE_CASES) + " has no case " + case)
    var start = text.find("\"" + key + "\": \"", at)
    require(start >= 0, String(TREE_CASES) + " case " + case + " has no " + key)
    start += key.byte_length() + 5
    var end = text.find("\"", start)
    return String(text[byte=start:end])


def check_upstream_model(case: String) raises:
    """One upstream library's model (module note)."""
    var text = read_text(String(TREE_CASES))
    var inputs = _json_numbers(text, case, String("inputs"))
    var expected = _json_numbers(text, case, String("raw_margin"))
    require(len(inputs) == 6 and len(expected) == 6, case + ": cases.json does not hold six inputs and six margins")
    var path = String(TREE_FIXTURES) + "/" + _json_text(text, case, String("model"))
    _ = read_text(path)  # absent: refused in words (red, never skipped)
    var x = List[Float32](capacity=6)
    for i in range(6):  # small-loop(six inputs, one feature)
        x.append(Float32(inputs[i]))  # each is a float32 value written exactly (the generator's float(np.float32))
    var kw = Kw()
    kw.put_text(String("model_file"), path)
    var m = pb_new(String("ImportedTreeModel"), kw)
    try:
        var fmt = pb_attr_texts(m, String("format_"))
        require(len(fmt) == 1 and fmt[0] == case, case + ": the model was identified as "
                + (fmt[0].copy() if len(fmt) > 0 else String("nothing")))
        var margin_kw = Kw()
        margin_kw.put_bool(String("output_margin"), True)
        var answer = pb_call_kw(m, String("predict"), x, 6, 1, margin_kw)
        require(len(answer) > 0, case + ": predict answered nothing")
        require(answer[0].dtype == MEMBER_F32, case + ": the margins are not float32 (dtype word "
                + String(answer[0].dtype) + ")")
        var got = f64s(answer[0])
        require(len(got) == 6, case + ": predict answered " + String(len(got)) + " margins, not 6")
        for i in range(6):  # small-loop(six margins)
            require(not isnan(got[i]), case + ": margin " + String(i) + " is NaN")
            var bound = TREE_ATOL + TREE_RTOL * abs(expected[i])
            require(abs(got[i] - expected[i]) <= bound, case + ": margin " + String(i) + " (input "
                    + String(inputs[i]) + ") is " + String(got[i]) + ", the upstream library predicted "
                    + String(expected[i]))
    finally:
        pb_free(m)


def _run(mut failures: Failures, name: String):
    failures.ran += 1
    try:
        check_upstream_model(name)
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["xgboost", "lightgbm", "catboost"]
    for k in range(len(names)):  # small-loop(three libraries)
        _run(failures, names[k])
    failures.raise_if_any(String("release tree import"))
