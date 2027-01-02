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
import struct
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


def test_a_property_is_one_expectation_of_its_own():
    # lane w701b (nn.init.sparse_): a range and each column's count of zeros, where the rule fixes no value
    assert T.expectation_lines([{"name": "r", "column_zeros": 2}, {"name": "r", "range": [-7, 7]}], "f") == (
        T.entry_lines("r", T.EXPECT_COLUMN_ZEROS, [2], 0, "", -1, None)
        + T.entry_lines("r", T.EXPECT_RANGE, [-7, 7], 0, "", -1, None))
    assert T.entry_origin(T.EXPECT_COLUMN_ZEROS, "independent") == "independent"
    # lane w801 (a sketch, whose signs are drawn): every element one of the stated values
    assert T.expectation_lines([{"name": "r", "in_set": [3.0, -3.0]}], "f") == T.entry_lines(
        "r", T.EXPECT_IN_SET, [3.0, -3.0], 0, "", -1, None)
    for bad in ({"name": "r", "range": [1]}, {"name": "r", "column_zeros": 2, "values": [0.0]},
                {"name": "r", "in_set": []}, {"name": "r", "in_set": [1.0], "range": [0, 1]}):
        with pytest.raises(T.TableError, match="a property is one expectation of its own"):
            T.expectation_lines([bad], "f")
    # lane w801 (a repeated eigenvalue): the matrix and its eigenvalues, the columns judged by A V = V diag(w), V^H V = I
    right = {"name": "v", "eigenvectors_of": [1, 0, 0, 1], "eigenvalues": [1, 1], "tolerance": 1e-6}
    assert T.expectation_lines([right], "f") == T.entry_lines(
        "v", T.EXPECT_EIGENVECTORS, [1, 1, 1, 0, 0, 1], 1e-6, "", -1, None)
    assert T.entry_origin(T.EXPECT_EIGENVECTORS, "independent") == "independent"
    for bad in (dict(right, eigenvalues=[1]), dict(right, eigenvalues=[]), dict(right, tolerance=0),
                dict(right, values=[1]), {k: v for k, v in right.items() if k != "tolerance"}):
        with pytest.raises(T.TableError, match="eigenvectors are one expectation of their own"):
            T.expectation_lines([bad], "f")


def test_a_closed_set_of_texts_is_one_entry_and_may_be_one_columns():
    # lane w863
    assert T.expectation_lines([{"name": "v", "text_in": ["null", '"sm_*']}], "f") == T.entry_lines(
        "v", T.EXPECT_TEXT_IN, [], 0, 'null|"sm_*', -1, None)
    assert T.expectation_lines([{"name": "v", "text_in": ["a"], "column": "gpu"}], "f") == T.entry_lines(
        "v", T.EXPECT_TEXT_IN | T.EXPECT_ON_GPU, [], 0, "a", -1, None)
    for bad in ({"name": "v", "text_in": []}, {"name": "v", "text_in": ["a|b"]},
                {"name": "v", "text_in": ["a"], "text": "a"}):
        with pytest.raises(T.TableError, match="a closed set of texts is one expectation of its own"):
            T.expectation_lines([bad], "f")


def test_a_function_without_outputs_is_a_lane_by_its_verify_form_beside_a_plain_case():
    # lane w863: linalg.require_identical has both; its plain case was chosen and no lane was written
    manifest = {"functions": [{"path": "m.guard", "outputs": [], "devices": ["cpu", "gpu"]}]}
    record = {"function": "m.guard", "cases": [{"source": "s", "values": [], "arrays": [], "refusal": None}]}
    lanes, _fixture, why = T.function_lanes({"functions": [record]}, manifest, {})
    assert lanes == [] and why == {"m.guard": "it has no outputs to digest"}
    lanes, _fixture, why = T.function_lanes({"functions": [dict(record, verify={"note": "accepted"})]}, manifest, {})
    assert [x["name"] for x in lanes] == ["m.guard"] and why == {}


def test_a_function_that_may_read_a_file_keeps_the_lane_its_verify_form_states():
    # audit w1260a: read_nmtran says process_state (it reads a path's file); its verify form gives the TEXT, which reads none
    path = "pharmacometrics.read_nmtran"
    manifest = {"functions": [{"path": path, "outputs": [{"name": "value"}], "devices": ["cpu", "gpu"]}]}
    record = {"function": path, "cases": [{"source": "s", "values": [], "arrays": [], "refusal": None}]}
    lanes, _fixture, why = T.function_lanes({"functions": [record]}, manifest, {})
    assert lanes == [] and "process state" in why[path]
    lanes, _fixture, why = T.function_lanes({"functions": [{"function": path, "verify": {"note": "a text"}}]}, manifest, {})
    assert [x["name"] for x in lanes] == [path] and why == {}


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


def test_a_named_oracle_judges_that_result_field_whole():
    # audit w692a (2026-12-23): an estimator lane's oracle that names a RESULT field of its digested call (a conformal
    # estimator's y_pred_intervals, the call's SECOND field after y_pred) is one values entry of that name (judged
    # whole by core/verify_run.mojo `_answer_check`), never the leading form; without a name it stays leading
    lines = T.oracle_lines([0.0, 2.0, 20.0, 22.0], 1e-4, "y_pred_intervals")
    assert lines[:3] == ['    lane.expect_names.append(String("y_pred_intervals"))',
                         "    lane.expect_forms.append(%d)" % T.EXPECT_VALUES, "    lane.expect_counts.append(4)"]
    assert "    lane.expect_values.append(Float64(22.0))" in lines
    assert "    lane.expect_tolerances.append(Float64(0.0001))" in lines
    assert lines[-2:] == ["    lane.expect_dtypes.append(-1)", "    lane.expect_ranks.append(-1)"]
    assert T.oracle_lines([2.0], 0.0, "")[1] == "    lane.expect_forms.append(%d)" % T.EXPECT_LEADING
    spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
    schema = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schema)
    assert schema.lane_expect_oracles([{"values": [1, 2], "atol": 0}, {"name": "indptr", "values": [0, 1], "atol": 0}]) == [
        {"values": [1.0, 2.0], "atol": 0.0}, {"values": [0.0, 1.0], "atol": 0.0, "name": "indptr"}]
    assert schema.lane_expect_oracles({"name": "", "values": [1], "atol": 0}) is None
    assert schema.lane_expect_oracles({"name": "@present", "values": [1], "atol": 0}) is None
    assert schema.lane_expect_oracles({"name": 3, "values": [1], "atol": 0}) is None
    # lane w695b: a named oracle of a TEXT field states its exact text in place of values (HFConfig.get's JSON text)
    assert schema.lane_expect_oracles({"name": "value", "text": "8"}) == [{"name": "value", "text": "8"}]
    assert schema.lane_expect_oracles({"text": "8"}) is None
    assert schema.lane_expect_oracles({"name": "value", "text": "8", "values": [56]}) is None
    assert schema.lane_expect_oracles({"name": "value", "text": 8}) is None
    lines = T.oracle_lines([], 0.0, "value", "8")
    assert lines[:3] == ['    lane.expect_names.append(String("value"))',
                         "    lane.expect_forms.append(%d)" % T.EXPECT_TEXT, "    lane.expect_counts.append(0)"]
    assert '    lane.expect_texts.append(String("8"))' in lines


def test_a_function_verify_test_carries_its_expect_list():
    # 2026-12-15: a function lane of core/schema/verify_lanes.d with "expect" (a case's expectation list) gets the
    # same statements a case-sourced lane carries, after its call's values and arrays; its expect_source is read for
    # the listing's origin
    entry = {"name": "identity.t", "function": "metrics.r2_score", "values": [], "arrays": [],
             "expect": [{"name": "I", "values": [0.5, "nan"], "tolerance": 1e-5, "dtype": "F32"}],
             "expect_source": "computed by hand from the documented formula"}
    manifest = {"functions": [{"path": "metrics.r2_score", "devices": ["cpu"]}]}
    lanes = T.verify_function_lanes({"verify_lanes": [entry]}, manifest, {})
    assert len(lanes) == 1
    assert lanes[0]["lines"][-len(T.expectation_lines(entry["expect"], "x")):] == T.expectation_lines(
        entry["expect"], "x")
    _kinds, n, origin, _source, _tally = T.lane_expectations(lanes[0])
    assert n == 1 and origin == "independent"
    plain = dict(entry)
    del plain["expect"], plain["expect_source"]
    assert not any(x.startswith("    lane.expect_") for x in T.verify_function_lanes(
        {"verify_lanes": [plain]}, manifest, {})[0]["lines"])


def test_a_function_lane_lends_a_strided_array_and_reads_back_what_the_call_wrote():
    # lane w682c (THE WRITE-BACK): an array's "strides" are one pair line per axis (core VerifyLane.strided_keys /
    # strided_steps, `word_pair_line`), in axis order after the array's own line; "written" one append per key
    # (VerifyLane.written_arrays); a lane without them writes neither
    entry = {"name": "identity.w", "function": "nn.init.constant_",
             "values": [{"key": "val", "kind": "float", "number": 2.5}],
             "arrays": [{"key": "tensor", "dtype": "F32", "shape": [2, 3], "data": [0.0] * 6, "strides": [1, -2]}],
             "written": ["tensor"]}
    manifest = {"functions": [{"path": "nn.init.constant_", "devices": ["cpu"]}]}
    lines = T.verify_function_lanes({"verify_lanes": [entry]}, manifest, {})[0]["lines"]
    array_at = lines.index(T.array_line("lane", "arrays", entry["arrays"][0], "x"))
    assert lines[array_at + 1:array_at + 3] == [
        T.word_pair_line("lane", "strided_keys", "strided_steps", "tensor", 1),
        T.word_pair_line("lane", "strided_keys", "strided_steps", "tensor", -2)]
    assert '    lane.written_arrays.append(String("tensor"))' in lines
    plain = {"name": "identity.p", "function": "nn.init.constant_", "values": [],
             "arrays": [{"key": "tensor", "dtype": "F32", "rows": 2, "cols": 0, "data": [0.0, 0.0]}]}
    plain_lines = T.verify_function_lanes({"verify_lanes": [plain]}, manifest, {})[0]["lines"]
    assert not any("strided_keys" in x or "written_arrays" in x for x in plain_lines)


def test_a_dlpack_array_marked_read_only_carries_the_mark_in_its_header_word():
    # lane w701: "dlpack": "read_only" is the DLPack array (dtype word -11) whose header word is the element code | 256
    # (core/verify_types.mojo VERIFY_DLPACK_READ_ONLY); true is the code alone; any other word is refused
    a = {"key": "tensor", "dtype": "F64", "rows": 1, "cols": 0, "data": [1.0]}
    one = struct.pack("<d", 1.0).hex()
    plain = T.array_line("lane", "arrays", dict(a, dlpack=True), "x")
    marked = T.array_line("lane", "arrays", dict(a, dlpack="read_only"), "x")
    assert ", -11, " in plain and struct.pack("<q", 1).hex() + one in plain
    assert ", -11, " in marked and struct.pack("<q", 257).hex() + one in marked
    with pytest.raises(T.TableError, match="read_only"):
        T.array_line("lane", "arrays", dict(a, dlpack="written"), "x")


def test_a_device_array_is_a_dense_float32_array_with_its_own_dtype_word():
    # lane w703a: "device": true is core/verify_types.mojo VERIFY_ARRAY_DEVICE (-12), its bytes the plain words, of one
    # axis or more (lane w703c: Adafactor's 2 x 2 parameter); another device word, another dtype or no element is refused
    a = {"key": "grads0", "dtype": "F32", "rows": 2, "cols": 0, "data": [1.0, 2.0]}
    for served in (dict(a, device=True), dict(a, device=True, rows=1, cols=2)):
        line = T.array_line("call_0", "arrays", served, "x")
        assert ", -12, " in line and struct.pack("<2f", 1.0, 2.0).hex() in line
    for wrong in (dict(a, device="cuda"), dict(a, device=True, dtype="F64"), dict(a, device=True, rows=0, data=[])):
        with pytest.raises(T.TableError, match="dense float32 array"):
            T.array_line("call_0", "arrays", wrong, "x")
    with pytest.raises(T.TableError, match="of a method call"):
        T.array_line("lane", "arrays", dict(a, device=True), "x")


def test_an_array_read_in_place_has_a_word_for_each_element_type():
    # lane w1452: "device": "in_place" is core/verify_types.mojo VERIFY_ARRAY_IN_PLACE (-17) or _I32 (-18), its bytes the
    # plain words; only a dense float32 or int32 X, y or sample_weight of a call
    a = {"key": "y", "dtype": "F32", "shape": [2], "data": [1.0, 2.0], "device": "in_place"}
    line = T.array_line("call_0", "arrays", a, "x")
    assert ", -17, " in line and struct.pack("<2f", 1.0, 2.0).hex() in line
    labels = dict(a, dtype="I32", data=[5, 9])
    line = T.array_line("call_0", "arrays", labels, "x")
    assert ", -18, " in line and struct.pack("<2i", 5, 9).hex() in line
    for wrong in (dict(a, dtype="F64"), dict(a, key="grads"), dict(a, shape=[0], data=[]), dict(a, shape=[1, 1, 2])):
        with pytest.raises(T.TableError, match="in_place"):
            T.array_line("call_0", "arrays", wrong, "x")
    with pytest.raises(T.TableError, match="in_place"):
        T.array_line("lane", "arrays", a, "x")


def _device_run(*words, **more):
    """A Program's run with one two-word array per device word of WORDS (None: a host array)."""
    arrays = [dict({"key": "arrays", "dtype": "F32", "shape": [1, 2], "data": [1.0, 2.0]}, **({"device": w} if w else {}))
              for w in words]
    return dict({"on": 0, "method": "run", "digest": True, "arrays": arrays}, **more)


@pytest.mark.parametrize("words, codes", [
    (("input",), [-13]), (("kernel", "output"), [-14, -16]), (("stream",), [-15]),
    (("input", "stream", "kernel", "output", "output"), [-13, -15, -14, -16, -16])])
def test_a_programs_run_on_device_arrays_states_how_each_is_written(words, codes):
    # lane w1043: core/verify_types.mojo VERIFY_ARRAY_PROGRAM_* by their words, the bytes the plain float32 words
    lines, digest, _named = T.calls_lines([_device_run(*words)], "shared", "t", 1)
    arrays = [x for x in lines if ".arrays.append(" in x]
    assert [int(x.split("), ", 1)[1].split(",", 1)[0]) for x in arrays] == codes and digest == 0
    assert all(struct.pack("<2f", 1.0, 2.0).hex() in x for x in arrays)


def test_a_run_on_host_arrays_and_a_lent_gradient_are_read_as_before():
    # neither is a Program's device run: nothing the new form checks is asked of them
    host = _device_run(None, inout=True, named_arrays=True, values=[{"key": "stream", "kind": "int", "integer": 1}])
    grads = dict(_device_run(True, None), method="step")
    for call, codes in ((host, [0]), (grads, [-12, 0])):
        lines, _digest, _named = T.calls_lines([call], "shared", "t", 1)
        assert [int(x.split("), ", 1)[1].split(",", 1)[0]) for x in lines if ".arrays.append(" in x] == codes
        assert not T.lends_program_device([call])


@pytest.mark.parametrize("call", [
    _device_run("cuda"), _device_run("input", None), _device_run("input", True), _device_run("output"),
    _device_run("output", "input"), _device_run("input", "output", "input"), _device_run("stream", "stream"),
    _device_run("input", inout=True), _device_run("input", named_arrays=True), _device_run("input", method="step"),
    # the runner gives the second stream's handle
    _device_run("stream", values=[{"key": "stream", "kind": "int", "integer": 0}]), _device_run("stream", keywords={"stream": 0})])
def test_a_wrong_form_of_a_programs_device_run_is_refused(call):
    with pytest.raises(T.TableError, match="device"):
        T.calls_lines([call], "shared", "t", 1)


def test_a_program_device_array_is_float32_words_of_a_call():
    a = {"key": "arrays", "dtype": "F32", "shape": [1, 2], "data": [1.0, 2.0], "device": "input"}
    for owner, wrong in (("call_0", dict(a, dtype="F64")), ("call_0", dict(a, shape=[1, 0], data=[])), ("lane", a)):
        with pytest.raises(T.TableError, match="dense float32 array"):
            T.array_line(owner, "arrays", wrong, "x")


def _device_lane(**more):
    verify = dict({"estimator": "StandardScaler", "fixture": "shared", "calls": [_device_run("input")]}, **more)
    return {"verify_lanes": [{"name": "t.device", "verify": verify}], "estimators": []}


def test_a_device_run_is_held_to_its_host_runs_reference(monkeypatch):
    # no CPU report can record it and Apple's never runs it: its reference is its twin's; without one it stays owed
    monkeypatch.setattr(T, "verify_lane_lines", lambda v, name: [])
    refs = {"estimator:t.host": "a" * 64, "estimator:t.device": "b" * 64}
    lanes, _why = T.estimator_lanes(_device_lane(same_as="t.host"), {"shared": 0}, {"xy": 0}, refs)
    assert (lanes[0]["expected"], lanes[0]["gpu_only"], lanes[0]["same_as"]) == ("a" * 64, False, "t.host")
    lanes, _why = T.estimator_lanes(_device_lane(same_as="t.host"), {"shared": 0}, {"xy": 0}, {})
    assert lanes[0]["expected"] == ""
    plain = _device_lane(same_as="t.host", calls=[_device_run(None)])  # (a host run keeps its own)
    lanes, _why = T.estimator_lanes(plain, {"shared": 0}, {"xy": 0}, refs)
    assert lanes[0]["expected"] == "b" * 64
    for wrong in (_device_lane(), _device_lane(same_as="t.host", gpu_only=True)):
        with pytest.raises(T.TableError, match="same_as"):
            T.estimator_lanes(wrong, {"shared": 0}, {"xy": 0}, refs)


def test_an_after_call_states_its_own_expect_list():
    # audit w684a (2026-12-23): a function lane whose answer is a STATE (check_cv's splitter) judges the after call run on
    # it: the after call's "expect" entries come first, each tagged VERIFY_CALL_AFTER - k in expect_calls, and the
    # lane's own entries after them stay the function call's (-1 past the list's end)
    split = {"method": "split", "arrays": [{"key": "X", "dtype": "F32", "rows": 2, "cols": 1, "data": [0, 1]}],
             "digest": True, "expect": [{"name": "test", "dtype": "I64", "values": [0, 1], "tolerance": 0},
                                        {"name": "test_ends", "values": [1, 2], "tolerance": 0}]}
    v = {"values": [{"key": "cv", "kind": "int", "integer": 2}], "state_fields": ["cv"],
         "after": [{"method": "get_n_splits"}, split]}
    lines = T.function_verify_lines(v, "identity.t")
    entries = T.expectation_lines(split["expect"], "x")
    assert lines[-len(entries) - 2:-2] == entries
    assert lines[-2:] == ["    lane.expect_calls.append(%d)" % (T.VERIFY_CALL_AFTER - 1)] * 2
    # no after call states one: the lines are as before (no entry, no expect_calls word)
    plain = dict(v, after=[{"method": "get_n_splits"}, dict((k, x) for k, x in split.items() if k != "expect")])
    assert not any(x.startswith("    lane.expect_") for x in T.function_verify_lines(plain, "identity.t"))
    with pytest.raises(T.TableError, match="nonempty list of expectations"):
        T.function_verify_lines(dict(v, after=[dict(split, expect=[])]), "identity.t")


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
    assert ("# lanes 4: with an expectation 3 (function lanes 2, estimator lanes 1; values 2, structure 0, property 0, "
            "refusal 1), none 1.") in text
    assert "independent 2" in text and "own-words 1" in text
    assert "\ndigest.only\tfunction\tnone\t0\t0\t0\t0\t-\t-\t-\t\n" in text


#: the shared fixture's form (capi/tests/conformance.d F record "shared": 12 rows of 3 float32, two classes)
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
    assert kinds == ["structure", "property"] and n == 2 and tally == {"structure": 1, "independent": 1}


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
    # audit w749a: an expectation of one column is carried, every entry of it marked with that column's bit
    for column, bit in (("cpu", T.EXPECT_ON_CPU), ("gpu", T.EXPECT_ON_GPU)):
        entries, why = T.member_entries({"of": "y", "column": column, "tolerance": 0.0, "rtol": 0.0, "abs": False,
                                         "values": [1.0], "finite": True})
        assert why == "" and [e[1] for e in entries] == [T.EXPECT_VALUES | bit, T.EXPECT_FINITE | bit]
    entries, why = T.member_entries({"of": "notices", "absent": True, "column": "cpu"})
    assert why == "" and [e[1] for e in entries] == [T.EXPECT_ABSENT | T.EXPECT_ON_CPU]
    assert T.member_entries({"of": "y", "column": "tpu", "values": [1.0]}) == ([], "column tpu")
    assert T.member_entries({"of": "y", "column": "any", "tolerance": 0.0, "rtol": 1e-6, "abs": False,
                             "values": [1.0]})[1] == "rtol / abs"
    assert T.member_entries({"of": "y", "column": "any", "tolerance": 0.0, "rtol": 0.0, "abs": False,
                             "dtype": "F16"})[1] == "dtype F16"  # (a word the C member runner does not know)


# ---- what the schema implies for each verify test's own call (`schema_expectations`, 2026-12-15)

#: a function whose `distances` output exists only with return_distance (the schema's `when` on the int it packs)
KN_SCHEMA = {"name": "kn", "params": [{"name": "return_distance", "type": "truthy", "default": True,
                                       "pack": {"int": 8}}],
             "outputs": [{"name": "distances", "kind": "array", "dtype": "F32", "shape": "[n,k]",
                          "when": {"int": 8, "equals": 1}},
                         {"name": "indices", "kind": "array", "dtype": "I64", "shape": "[n,k]"}]}
KN_MANIFEST = {"path": "m.kn", "params": [{"name": "return_distance", "doc": "Return the distances as well."}],
               "arrays": [{"name": "X", "shape": "[n,d]"}],
               "outputs": [{"name": "distances", "kind": "array", "dtype": "F32", "shape": "[n,k]", "rank": 2,
                            "conditional": True},
                           {"name": "indices", "kind": "array", "dtype": "I64", "shape": "[n,k]", "rank": 2,
                            "conditional": False}]}
#: a classifier's manifest entry: its fit takes the class codes, predict_proba declares its answer probabilities
CLF_MANIFEST = {"name": "Clf", "role": "classifier", "methods": [
    {"name": "fit", "op": "FIT", "inputs": [{"name": "X", "shape": "[n,d]"},
                                            {"name": "y", "shape": "[n]", "class_codes": True}],
     "output": {"form": "self"}},
    {"name": "predict_proba", "op": "PREDICT_PROBA", "answer_kind": "probabilities",
     "inputs": [{"name": "X", "shape": "[n,d]", "optional": False}],
     "output": {"form": "rows", "dtype": "F32", "shape": "[n,c]", "role": "values"}},
    {"name": "predict", "op": "PREDICT", "inputs": [{"name": "X", "shape": "[n,d]", "optional": False}],
     "output": {"form": "rows", "dtype": "I32", "shape": "[n]", "role": "class_codes"}}]}


def _forms(lines):
    return [int(x.rsplit("(", 1)[1].rstrip(")")) for x in lines if x.startswith("    lane.expect_forms.append(")]


def _schema_lines(expects):
    lines = []
    for x in expects:
        entries, why = T.member_entries(x)
        assert why == "", why
        for entry in entries:
            lines += T.entry_lines(*entry)
    return lines


def _kn_lane(flag):
    return {"name": "m.kn", "kind": 1, "function": "m.kn", "gpu_only": False, "fixture": 0, "fit_form": 0,
            "before_fit": False, "lines": [],
            "src": {"values": [{"key": "return_distance", "kind": "bool", "integer": flag}],
                    "arrays": [{"key": "X", "dtype": "F32", "rows": 3, "cols": 2, "data": [0, 1, 2, 3, 4, 5]}]}}


def test_a_when_output_is_absent_or_present_as_the_tests_own_setting_says():
    # return_distance False: distances absent, indices present with its dtype and the rows of X (k: any extent)
    expects, undecided, why = T._lane_schema_expects(_kn_lane(0), {"m.kn": KN_MANIFEST}, {}, {"m.kn": KN_SCHEMA}, {})
    assert why == "" and undecided == []
    assert {"of": "distances", "absent": True} in expects
    assert {"of": "indices", "dtype": "I64", "shape": [3, -1]} in expects
    lines = _schema_lines(expects)
    assert _forms(lines) == [T.EXPECT_ABSENT, T.EXPECT_DTYPE | T.EXPECT_SHAPE]
    assert "    lane.expect_extents.append(3)" in lines and "    lane.expect_extents.append(-1)" in lines
    # return_distance True: distances present, float32 and finite
    on, _undecided, _why = T._lane_schema_expects(_kn_lane(1), {"m.kn": KN_MANIFEST}, {}, {"m.kn": KN_SCHEMA}, {})
    assert {"of": "distances", "dtype": "F32", "shape": [3, -1], "finite": True} in on
    assert not any(x.get("absent") for x in on)
    # a value of no plain reading (a reference): the output is not decided, never assumed
    ref = _kn_lane(0)
    ref["src"]["values"] = [{"key": "return_distance", "ref": {"make": 0}}]
    got, undecided, _why = T._lane_schema_expects(ref, {"m.kn": KN_MANIFEST}, {}, {"m.kn": KN_SCHEMA}, {})
    assert undecided == ["given"] and all(x["of"] != "distances" for x in got)
    # a doc stating NaN: no output of the call is judged finite
    nan_doc = dict(KN_MANIFEST, params=[{"name": "return_distance", "doc": "NaN for a row with no neighbor."}])
    got, _u, _w = T._lane_schema_expects(_kn_lane(1), {"m.kn": nan_doc}, {}, {"m.kn": KN_SCHEMA}, {})
    assert not any(x.get("finite") for x in got)


def _clf_lane(method):
    return {"name": "Clf", "kind": 0, "own": "Clf", "gpu_only": False, "fixture": 0, "fit_form": 0,
            "before_fit": False, "lines": [],
            "src": {"estimator": "Clf", "fixture": "shared", "fit_method": "fit", "fit_form": "xy", "construct": [],
                    "fit_keywords": [], "makes": [], "refs": [], "grid": [],
                    "call": {"method": method, "input": "x", "keywords": []}}}


def test_predict_proba_rows_sum_to_one_and_class_codes_are_the_fitted_labels():
    # the method's declared answer_kind: each row sums to one (1e-5) and every element lies in [0, 1]; finite; the
    # classes axis is no input's, so no extents
    expects, _undecided, why = T._lane_schema_expects(_clf_lane("predict_proba"), {}, {"Clf": CLF_MANIFEST}, {},
                                                      {"shared": FIXTURE})
    assert why == ""
    lines = _schema_lines(expects)
    assert _forms(lines) == [T.EXPECT_DTYPE, T.EXPECT_FINITE, T.EXPECT_ROWS_SUM, T.EXPECT_RANGE]
    assert "    lane.expect_tolerances.append(Float64(1e-05))" in lines
    lane = dict(_clf_lane("predict_proba"), lines=lines, schema_entries=4)
    kinds, n, origin, source, tally = T.lane_expectations(lane)
    assert kinds == ["structure", "property"] and n == 4 and origin == "schema" and source == T.SCHEMA_SOURCE
    assert tally == {"structure": 2, "independent": 2}
    # a classifier's predict (role class_codes) answers among the codes it was fitted on, X's rows of them
    expects, _undecided, _why = T._lane_schema_expects(_clf_lane("predict"), {}, {"Clf": CLF_MANIFEST}, {},
                                                       {"shared": FIXTURE})
    assert {"of": "", "shape": [2]} in expects and {"of": "", "in_set": [0.0, 1.0]} in expects
    assert _forms(_schema_lines(expects)) == [T.EXPECT_SHAPE, T.EXPECT_IN_SET]


def test_a_fit_only_test_and_a_test_with_no_output_say_why():
    # a test whose digest is the fitted state (no call): no output in its run; its attributes are read by no call
    generic = dict(_clf_lane("predict"), src={"construct": [], "fit_keywords": []})
    expects, _undecided, why = T._lane_schema_expects(generic, {}, {"Clf": CLF_MANIFEST}, {}, {"shared": FIXTURE})
    assert expects == [] and why.startswith("fit only") and T.schema_kind(why) == "fit only"
    # a function that answers no output
    none = dict(_kn_lane(0), name="m.none", function="m.none")
    expects, _undecided, why = T._lane_schema_expects(none, {"m.none": dict(KN_MANIFEST, outputs=[])}, {}, {}, {})
    assert expects == [] and T.schema_kind(why) == "no outputs"
    # a refusal test: its answer is the refusal's words
    refused = dict(_kn_lane(0), lines=['    lane.expect_refusal = String("ValueError: no")'])
    assert T.schema_kind(T._lane_schema_expects(refused, {"m.kn": KN_MANIFEST}, {}, {}, {})[2]) == "refusal"
    # the listing: the schema column says why, and the header counts it
    lane = dict(generic, schema_why=why, schema_entries=0)
    text = T.expectations_tsv_text([lane])
    assert "none, by why: no outputs 1." in text


def test_an_absence_is_one_entry_and_never_a_check_of_a_present_output():
    entries, why = T.member_entries({"of": "distances", "column": "any", "tolerance": 0.0, "rtol": 0.0, "abs": False,
                                     "absent": True})
    assert why == "" and entries == [("distances", T.EXPECT_ABSENT, [], 0.0, "", -1, None)]
    assert T.member_entries({"of": "d", "absent": True, "dtype": "F32"})[0] == []


#: a regressor with fitted attributes: two plain ones, one a setting decides (when_word), one a list
REG_MANIFEST = {"name": "Reg", "role": "regressor", "methods": [
    {"name": "fit", "op": "FIT", "fit_output": None, "inputs": [{"name": "X", "shape": "[n,d]"},
                                                                {"name": "y", "shape": "[n]"}],
     "output": {"form": "self"}},
    {"name": "predict", "op": "PREDICT", "inputs": [{"name": "X", "shape": "[n,d]", "optional": False}],
     "output": {"form": "rows", "dtype": "F32", "shape": "[n]", "role": "values"}},
    {"name": "fit_transform", "op": "FIT", "fit_output": "transform",
     "inputs": [{"name": "X", "shape": "[n,d]", "optional": False}],
     "output": {"form": "rows", "dtype": "F32", "shape": "[n,k]", "role": "values"}}],
    "attributes": [{"name": "coef_", "shape": "[d]", "rank": 1, "dtype": "F32"},
                   {"name": "n_features_in_", "shape": "scalar", "rank": 0, "dtype": "I64"},
                   {"name": "dispersions_", "shape": "[d]", "rank": 1, "dtype": "F32", "when_word": True},
                   {"name": "coefs_", "shape": "[l]", "rank": 1, "dtype": "F32", "list": True}]}


def _reg_lane(**src):
    base = {"estimator": "Reg", "fixture": "shared", "fit_method": "fit", "fit_form": "xy", "construct": [],
            "fit_keywords": [], "makes": [], "refs": [], "grid": []}
    base.update(src)
    return {"name": "Reg", "kind": 0, "own": "Reg", "gpu_only": False, "fixture": 0, "fit_form": 0,
            "before_fit": False, "lines": [], "src": base}


def test_a_fit_only_test_judges_its_fitted_attributes_shapes():
    # the digest is the fitted state: each plainly declared attribute's shape, its extents from the fit's X (d = the
    # fixture's columns), read in the run as a descriptor (tagged -2); a setting-decided or list attribute is not
    expects, undecided, why = T._lane_schema_expects(_reg_lane(), {}, {"Reg": REG_MANIFEST}, {}, {"shared": FIXTURE})
    assert why == "" and sorted(undecided) == ["attribute form", "attribute form"]
    assert expects == [{"of": "coef_", "shape": [2], "_call": T.VERIFY_CALL_ATTRIBUTES},
                       {"of": "n_features_in_", "shape": [], "_call": T.VERIFY_CALL_ATTRIBUTES}]
    lane = _reg_lane()
    T.schema_expectations([lane], {"fixtures": {"shared": FIXTURE}}, {"estimators": [REG_MANIFEST]})
    assert lane["schema_entries"] == 2 and lane["schema_attributes"] == 2
    assert [x for x in lane["lines"] if x.startswith("    lane.expect_calls.")] == [
        "    lane.expect_calls.append(-2)", "    lane.expect_calls.append(-2)"]
    assert _forms(lane["lines"]) == [T.EXPECT_SHAPE, T.EXPECT_SHAPE]


def test_a_conditional_or_text_attribute_and_a_constructor_entry():
    # an attribute whose doc declares its presence conditional is not judged (RandomForest's feature_importances_ is
    # refused at the default settings); a TEXT attribute's extents are any (its run-time extent is its byte count); a
    # constructor entry ("Reg.from_file": no methods of its own) is judged by the class it constructs
    reg = dict(REG_MANIFEST, attributes=[
        {"name": "coef_", "shape": "[d]", "rank": 1, "dtype": "F32"},
        {"name": "feature_importances_", "shape": "[d]", "rank": 1, "dtype": "F32",
         "doc": "Impurity importances; present when `fit` was called with `feature_importances=True`."},
        {"name": "scale_", "shape": "[d]", "rank": 1, "dtype": "F32", "doc": "Per-feature scale; None when `with_std=False`."},
        {"name": "names_", "shape": "[d]", "rank": 1, "dtype": "text", "doc": "Each column's name."},
        {"name": "_left_child", "shape": "[d]", "rank": 1, "dtype": "I32", "doc": "Each node's left child (a leaf has none)."}])
    expects, undecided, why = T._lane_schema_expects(_reg_lane(), {}, {"Reg": reg}, {}, {"shared": FIXTURE})
    assert why == "" and sorted(undecided) == ["attribute conditional", "attribute conditional"]
    assert expects == [{"of": "coef_", "shape": [2], "_call": T.VERIFY_CALL_ATTRIBUTES},
                       {"of": "names_", "shape": [-1], "_call": T.VERIFY_CALL_ATTRIBUTES},
                       {"of": "_left_child", "shape": [2], "_call": T.VERIFY_CALL_ATTRIBUTES}]
    made = {"name": "Reg.from_file", "constructs": "Reg", "constructor": "from_file", "methods": [], "attributes": []}
    lane = _reg_lane(estimator="Reg.from_file", call={"method": "predict", "input": "x"})
    expects, _undecided, why = T._lane_schema_expects(lane, {}, {"Reg": reg, "Reg.from_file": made}, {},
                                                      {"shared": FIXTURE})
    assert why == "" and expects == [{"of": "", "dtype": "F32", "shape": [2], "finite": True}]


def test_each_call_of_a_multi_call_test_is_judged_by_its_index():
    # calls: fit (self: nothing to judge), predict on the fixture's X (rows bound), a function call (not judged here)
    lane = _reg_lane(calls=[{"method": "fit", "arrays": [{"key": "X", "from": "x"}, {"key": "y", "from": "y"}]},
                            {"method": "predict", "arrays": [{"key": "X", "from": "x"}], "digest": True},
                            {"function": "m.kn", "method": ""}])
    T._FIXTURES.clear()
    T._FIXTURES.update({"shared": FIXTURE})
    expects, _undecided, why = T._lane_schema_expects(lane, {}, {"Reg": REG_MANIFEST}, {}, {"shared": FIXTURE})
    assert why == ""
    assert expects == [{"of": "", "dtype": "F32", "shape": [2], "finite": True, "_call": 1}]
    # the lane's own entries (an oracle, judged on the digested call) keep -1, the schema's carry their call
    lane["lines"] = T.oracle_lines([0.5], 0.0)
    T.schema_expectations([lane], {"fixtures": {"shared": FIXTURE}}, {"estimators": [REG_MANIFEST]})
    assert [x for x in lane["lines"] if x.startswith("    lane.expect_calls.")] == [
        "    lane.expect_calls.append(-1)", "    lane.expect_calls.append(1)", "    lane.expect_calls.append(1)"]


def test_the_forms_a_flag_of_predict_selects_answer_several_targets_on_a_last_axis():
    # w723, run r23 (identity.gpr-two-targets): scikit-learn's _gpr.py predict after a fit on (n, targets): y_std is
    # (n, targets), y_cov (n, n, targets); a method no flag of predict selects keeps the shape the schema states
    def named(name, *outputs):
        return {"name": name, "op": "PREDICT", "inputs": [{"name": "X", "shape": "[n,d]", "optional": False}],
                "outputs": [{"name": o, "kind": "data", "dtype": "F32", "shape": shape, "rank": shape.count(",") + 1}
                            for o, shape in outputs]}
    predict = dict(REG_MANIFEST["methods"][1], squeeze_single_output=True, python_flags={
        "flags": [{"name": "return_std", "method": "predict_std"}, {"name": "return_cov", "method": "predict_cov"}]})
    reg = dict(REG_MANIFEST, methods=[REG_MANIFEST["methods"][0], predict, named("predict_std", ("std", "[n]")),
                                      named("predict_cov", ("cov", "[n,n]")), named("other", ("rows", "[n]"))])
    x = {"key": "X", "dtype": "F32", "shape": [3, 1], "data": [0.0, 1.0, 2.0]}

    def shapes(columns):
        y = {"key": "y", "dtype": "F32", "shape": [3, columns], "data": [0.0] * (3 * columns)}
        lane = _reg_lane(calls=[{"method": "fit", "arrays": [x, y]}]
                         + [{"method": m, "arrays": [x]} for m in ("predict_std", "predict_cov", "other")])
        expects, _undecided, _why = T._lane_schema_expects(lane, {}, {"Reg": reg}, {}, {"shared": FIXTURE})
        return {e["of"]: e["shape"] for e in expects if "shape" in e}
    assert shapes(2) == {"std": [3, 2], "cov": [3, 3, 2], "rows": [3]}
    assert shapes(1) == {"std": [3], "cov": [3, 3], "rows": [3]}


def test_a_fit_output_is_judged_as_a_call_output():
    # fit_transform's output from the lane's own arrays (n bound by X's rows); a dst the lane gives: its dtype and
    # shape are the caller's, only finite stays
    arrays = [{"key": "X", "dtype": "F32", "shape": [3, 2], "data": [0, 1, 2, 3, 4, 5]}]
    lane = _reg_lane(fit_method="fit_transform", fit_output={"arrays": arrays})
    expects, _undecided, why = T._lane_schema_expects(lane, {}, {"Reg": REG_MANIFEST}, {}, {"shared": FIXTURE})
    assert why == "" and expects == [{"of": "", "dtype": "F32", "finite": True}]
    dst = _reg_lane(fit_method="fit_transform", fit_output={"arrays": arrays, "dst": {"dtype": "F64", "shape": [3, 2]}})
    expects, _undecided, _why = T._lane_schema_expects(dst, {}, {"Reg": REG_MANIFEST}, {}, {"shared": FIXTURE})
    assert expects == [{"of": "", "finite": True}]
    # a fit with no fit output: its fitted attributes, no extent bound (its own arrays are no fixture)
    plain = _reg_lane(fit_output={"arrays": arrays})
    expects, _undecided, _why = T._lane_schema_expects(plain, {}, {"Reg": REG_MANIFEST}, {}, {"shared": FIXTURE})
    assert {"of": "coef_", "shape": [-1], "_call": T.VERIFY_CALL_ATTRIBUTES} in expects


def test_a_csr_answer_of_a_dense_x_is_judged_by_the_parts_the_test_states():
    # lane w875, run r44 (identity.params.one-hot-sparse-output and four more): a method whose settings decide between a
    # CSR and a dense answer (the manifest's "csr_answer"), given a dense X. A test that states the row starts is judged
    # by its parts and gets no "" entry; one that states none (the planted fault: the parts left out, or only a name a
    # dense answer's neighbours have too) keeps the "" entry, so a CSR answer to it reads WRONG
    methods = [dict(m, csr_answer=True) if m["name"] in ("predict", "fit_transform") else m
               for m in REG_MANIFEST["methods"]]
    reg = dict(REG_MANIFEST, methods=methods)
    x = {"key": "X", "dtype": "F32", "shape": [3, 1], "data": [0.0, 1.0, 2.0]}
    parts = [{"name": "indptr", "values": [0.0, 1.0, 2.0, 3.0], "atol": 0.0},
             {"name": "indices", "values": [0.0, 1.0, 0.0], "atol": 0.0}]
    dense = {"of": "", "dtype": "F32", "shape": [3], "finite": True}

    def of(manifest, **src):
        return T._lane_schema_expects(_reg_lane(**src), {}, {"Reg": manifest}, {}, {"shared": FIXTURE})
    calls = [{"method": "predict", "arrays": [x], "digest": True}]
    expects, undecided, _why = of(reg, calls=calls, expect=parts)
    assert expects == [] and undecided == ["sparse"]
    for stated in (None, parts[1:], [{"values": [1.0], "atol": 0.0}]):
        assert of(reg, calls=calls, expect=stated)[0] == [dict(dense, _call=0)]
    # a method with no such setting never loses its entry, whatever the test names
    assert of(REG_MANIFEST, calls=calls, expect=parts)[0] == [dict(dense, _call=0)]
    # the one-call and the fit-output forms by the same rule
    assert of(reg, call={"method": "predict", "input": "x"}, expect=parts)[0] == []
    fit = {"fit_method": "fit_transform", "fit_output": {"arrays": [x]}}
    assert of(reg, expect=parts, **fit)[0] == [] and of(reg, **fit)[0] != []


def test_a_class_whose_default_is_a_sparse_answer_is_judged_by_its_row_starts():
    # audit w1104a: a default-settings case (no construction given) of OneHotEncoder's transform, whose sparse_output is
    # True as scikit-learn's: the parts and no "" entry; with the default False, or settings given, the "" entry
    cases = T._tool("conformance_cases")
    method = next(dict(m, csr_answer=True) for m in REG_MANIFEST["methods"] if m["name"] == "predict")
    call = {"values": [], "arrays": [{"key": "X", "dtype": "F32", "shape": [3, 1], "data": [0.0, 1.0, 2.0]}]}
    for default, construct, sparse in ((True, None, True), (False, None, False), (True, {"sparse_output": False}, False)):
        reg = dict(REG_MANIFEST, params=[{"name": "sparse_output", "default": default}])
        expects, undecided, _numeric = cases.method_call_expects(reg, method, call, construct=construct)
        assert ({"of": "indptr", "answered": True} in expects) == sparse == ("sparse" in undecided)
        assert any(x["of"] == "" for x in expects) != sparse
