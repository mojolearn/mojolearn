# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_residency_tests.py: the text of a test from a call planted here, the arrays and values it takes and those it says no to,
and the arm table's block. The committed file of the domain `image` was written by hand before the generator ran once: the same calls,
planted here, have to give it byte for byte.

    python3 -m pytest -q tools/tests/test_gen_residency_tests.py

The cases are independent: pytest-xdist splits them (`-n auto`) when installed.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import gen_catalog as C  # noqa: E402
import gen_residency_tests as R  # noqa: E402


def array(key, dtype, shape, data):
    return {"key": key, "to": "block", "dtype": dtype, "shape": shape, "data": data, "ref": ""}


def call(path, settings, key, tensor, leaves=(0,), reader="scale"):
    made = R.Call(path)
    made.arguments.update(settings)
    made.lend(key, [tensor], False)
    made.leaves, made.reader = list(leaves), reader
    return made


def test_the_file_written_by_hand_is_the_generators():
    ramp = R.tensor_of(array("image", "F32", [4, 4], [float(k) for k in range(16)]), ["F32"])
    calls = [call("image.resample_to_spacing", {"current_spacing": [1.0, 1.0], "new_spacing": [1.0, 1.0]}, "data",
                  R.tensor_of(array("data", "F32", [2, 2], [1, 2, 3, 4]), ["F32"])),
             call("image.rescale", {"scale": 0.5}, "image", ramp),
             call("image.resize", {"output_shape": [2, 2]}, "image", R.tensor_of(array("image", "U8", [4, 4], [255] * 16), ["F32"]))]
    arm = R.arm_of("image")
    lanes = [R.forward_lane(c.path, [c], arm) for c in calls] + [R.backward_lane(c.path, [c], arm) for c in calls]
    assert R.file_text("image", lanes) == (ROOT / R.LANES / "residency_gen_image.json").read_text(encoding="utf-8")
    # (and its row of the arm table)
    assert R.arm_rows({"image": lanes})[0] in (ROOT / R.ARMS).read_text(encoding="utf-8").split("\n")


def test_what_the_catalog_reads_of_a_generated_test():
    tests = json.loads((ROOT / R.LANES / "residency_gen_image.json").read_text())["lanes"]
    counted = {(path, up, down) for x in tests for path, up, down in C.lane_transfers(x)}
    names = {"image.resample_to_spacing", "image.rescale", "image.resize"}
    assert counted == {(n, 0, 0) for n in names} and {p for x in tests for p in C.lane_backwards(x)} == names


def test_an_array_becomes_a_tensor_in_a_dtype_that_is_read_there():
    t = R.tensor_of(array("n", "I64", [2], [1, 2]), ["F32", "I32"])
    assert (t.dtype, t.data) == ("I32", [1, 2])
    assert R.tensor_of(array("n", "I64", [2], [1, 2]), ["F32"]).data == [1.0, 2.0]
    assert R.tensor_of(array("x", "F64", [3], [0.5, float("nan"), float("-inf")]), ["F32"]).data == [0.5, "nan", "-inf"]
    z = R.tensor_of(array("z", "C64", [1], [1.0, 2.0]), ["F32", "C64"])
    assert (z.dtype, z.shape, z.pairs) == ("F32", [1, 2], True)
    for a, reads, what in ((array("x", "F64", [1], [1.0]), [], "crosses"), (array("x", "F32", [1], [1.0]), ["F64"], "crosses"),
                           (array("t", "TEXT", [1], ["a"]), ["F32"], "form"), (array("x", "F32", [0], []), ["F32"], "form"),
                           (array("n", "I64", [1], [1 << 40]), ["I32"], "form"),
                           (dict(array("x", "F32", [1], [1.0]), strides=[2]), ["F32"], "form")):
        with pytest.raises(R.Untested) as said:
            R.tensor_of(a, reads)
        assert said.value.what == what, a


def test_a_value_is_json_or_no_test_is_written():
    v = {"integer": 2, "number": 0.5, "text": "same", "tuple": [1, 2.5], "texts": ["a"], "integers": [3]}
    assert [R.value_json("k", kind, v) for kind in ("int", "float", "bool", "str", "None", "numbers", "texts", "integers")] == [
        2, 0.5, True, "same", None, [1, 2.5], ["a"], [3]]
    for kind, more in (("tree", {}), ("float", {"number": float("inf")}), ("str", {"text": "{case_dir}/x"}), ("int", {"flags": 1024})):
        with pytest.raises(R.Untested):
            R.value_json("k", kind, dict(v, **more))
    assert R.construct_json({"param": "p", "kind": "bool", "value": 1}) is True
    with pytest.raises(R.Untested, match="another object|estimator"):
        R.construct_json({"param": "estimator", "kind": "estimator", "ref": "$a"})


def test_a_functions_case():
    f = {"path": "m.f", "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [],
         "arrays": [{"name": "x"}, {"name": "n"}, {"name": "xs", "list": True}], "signature": [{"name": n} for n in ("x", "n", "xs")],
         "outputs": [{"name": "y", "kind": "data", "dtype": "F64", "shape": "[...]"}]}
    row = {"arrays": [{"name": "x", "dtypes": ["F32"], "device_read": ["F32"]}, {"name": "n", "dtypes": ["I64"]},
                      {"name": "xs", "dtypes": ["F64"], "device_read": ["F32", "F64"]}]}
    case = {"op": "function", "name": "m.f", "values": [], "refusal": [], "arrays": [
        array("x", "F64", [1], [1.0]), array("n", "I64", [2], [3, 4]), array("xs", "F64", [1], [5.0]), array("xs", "F64", [1], [6.0])]}

    def lib(row, case):
        return SimpleNamespace(functions={"m.f": f}, schema={"m.f": row}, served=lambda path, names: {"x"}, records={
            "m.f": {"refusal": [], "files": [], "column": "any", "calls": [case]}})
    made = R.function_call(lib(row, case), "m.f")
    # (n, whole numbers that no kernel reads, is a number of the call; a list's items are one argument)
    assert made.arguments == {"x": {"@input": 0}, "n": {"@array": [3, 4], "@dtype": 3, "@shape": [2]}, "xs": {"@input": [1, 2]}}
    assert made.leaves == [0] and made.reader == "scale" and len(made.tensors) == 3
    for change, what in (({"arrays": [{"name": "x", "dtypes": ["F32"]}, *row["arrays"][1:]]}, "crosses"), ({"process_state": True}, "form")):
        with pytest.raises(R.Untested) as said:
            R.function_call(lib(dict(row, **change), case), "m.f")
        assert said.value.what == what
    with pytest.raises(R.Untested) as said:
        R.function_call(lib(row, dict(case, refusal=["no"])), "m.f")
    assert said.value.what == "no case"


def test_a_list_of_shards_is_a_list_of_lists():
    """(parallel_training.ordered_sum_gradients and sparse.bmat: the count of each shard's arrays is no argument a caller writes)"""
    f = {"path": "m.f", "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [], "signature": [{"name": "parts"}],
         "arrays": [{"name": "parts", "list": True, "python_shards": {"counts": "n"}}],
         "outputs": [{"name": "y", "kind": "data", "dtype": "F32", "shape": "[...]"}]}
    row = {"arrays": [{"name": "parts", "dtypes": ["F32"], "device_read": ["F32"]}]}

    def made(values):
        case = {"op": "function", "name": "m.f", "values": values, "refusal": [],
                "arrays": [array("parts", "F32", [1], [float(k)]) for k in range(3)]}
        return R.function_call(SimpleNamespace(functions={"m.f": f}, schema={"m.f": row}, served=lambda path, names: {"parts"}, records={
            "m.f": {"refusal": [], "files": [], "column": "any", "calls": [case]}}), "m.f")
    one, two = {"@input": 0}, {"@input": 1}
    assert made([]).arguments == {"parts": [[one], [two], [{"@input": 2}]]} and made([]).leaves == [0, 1, 2]
    counts = {"key": "n", "kind": "integers", "integers": [2, 1]}
    assert made([counts]).arguments == {"parts": [[one, two], [{"@input": 2}]]}
    with pytest.raises(R.Untested, match="its shards"):
        made([dict(counts, integers=[2, 2])])
    # the committed tests of the two functions are in that form
    for domain in ("parallel_training", "sparse"):
        text = (ROOT / R.LANES / ("residency_gen_%s.json" % domain)).read_text(encoding="utf-8")
        assert "block_counts" not in text and '\\"parts\\": {' not in text and ("[[{" in text)


def test_an_estimators_test_has_a_row_a_node():
    x = R.tensor_of(array("X", "F32", [2, 1], [0.0, 1.0]), ["F32"])
    y = R.tensor_of(array("y", "I32", [2], [0, 1]), ["F32", "I32"])
    fit = call("Model.fit", {}, "X", x, leaves=())
    fit.lend("y", [y], False)
    fitted = R.Fitted("Model", {"alpha": 0.5}, fit, call("Model.predict", {}, "X", x))
    test = R.fitted_lane("m.Model", fitted, "residency-m")
    assert [r["function"] for r in json.loads(test["expect"][0]["text"])] == ["Model", "Model.fit", "Model.predict", "Model.predict"]
    nodes = [c for c in test["calls"] if c["method"] == "function"]
    assert [json.loads(c["values"][1]["text"]) for c in nodes[:2]] == [
        {"@new": {"alpha": 0.5}}, {"@state": {"@input": 0}, "X": {"@input": 1}, "y": {"@input": 2}}]
    assert [len(c["values"]) - 2 for c in nodes] == [0, 3, 2, 2] and test["calls"][1]["method"] == "tensor"
    back = R.fitted_lane("m.Model", fitted, "residency-m", back=True)
    assert back["construct"] == {"record": True} and C.lane_backwards(back) == ["Model.predict"]
    assert len(json.loads(back["expect"][0]["contains"] + "]")) == 3


def test_a_law_is_one_test_and_every_other_function_its_own():
    calls = [R.Call("stats.norm.f%d" % k) for k in range(8)] + [R.Call("stats.kruskal"), R.Call("sparse.linalg.cg")]
    assert [(name, len(held)) for name, held in R.groups(calls)] == [
        ("sparse.linalg.cg", 1), ("stats.kruskal", 1), ("stats.norm-1", R.GROUP_MOST), ("stats.norm-2", 2)]


def test_a_test_of_whole_numbers_has_a_float_that_the_tamper_moves():
    ids = R.tensor_of(array("n", "I32", [2], [1, 2]), ["I32"])
    test = R.forward_lane("m.f", [call("m.f", {}, "n", ids, leaves=(), reader="cat")], "residency-m")
    assert [c["method"] for c in test["calls"]] == ["tensor", "ids", "function", "function", "cat", "function_report", "numpy"]
    assert [c.get("tamper") for c in test["calls"]] == [True] + [None] * 6 and test["calls"][-1]["values"][0]["ref"] == "$t"


def test_the_rows_stand_between_the_marks():
    rows = ["a\tp\tcapi\tgpu\tcore:x\twhy"]
    once = R.with_rows("# table\nz\n", rows)
    assert once == "# table\nz\n%s\n%s\n%s\n" % (R.MARKS[0], rows[0], R.MARKS[1])
    assert R.with_rows(once + "after\n", ["b"]) == "# table\nz\n%s\nb\n%s\nafter\n" % R.MARKS
    # the committed table has the marks once, and every row between them six columns
    text = (ROOT / R.ARMS).read_text(encoding="utf-8")
    assert [text.count(m) for m in R.MARKS] == [1, 1]
    held = text[text.index(R.MARKS[0]):text.index(R.MARKS[1])].split("\n")[1:-1]
    assert held and all(len(line.split("\t")) == 6 and all(line.split("\t")) for line in held)
    assert (ROOT / "src" / R.PATCH).is_file()


def test_the_listed_operations(tmp_path):
    path = tmp_path / "listed.tsv"
    path.write_text("# note\nm.f\tall\twhy\nm.g\tbackward\twhy not\n")
    assert R.read_listed(path) == {("m.f", "all"): "why", ("m.g", "backward"): "why not"} and R.read_listed(tmp_path / "none") == {}
    for line in ("m.f\twhy", "m.f\tforward\twhy", "m.f\tall\t "):
        path.write_text(line + "\n")
        with pytest.raises(SystemExit, match="a row is a path"):
            R.read_listed(path)
    assert all(form in R.FORMS for _, form in R.read_listed(ROOT / R.LISTED))
