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
import residency_calls as Q  # noqa: E402
import residency_recipes as P  # noqa: E402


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
    assert counted == {(n, 0, 0) for n in names | {C.WHOLE}} and {p for x in tests for p in C.lane_backwards(x)} == names


def test_an_array_becomes_a_tensor_in_a_dtype_that_is_read_there():
    t = R.tensor_of(array("n", "I64", [2], [1, 2]), ["F32", "I32"])
    assert (t.dtype, t.data) == ("I32", [1, 2])
    assert R.tensor_of(array("n", "I64", [2], [1, 2]), ["F32"]).data == [1.0, 2.0]
    assert R.tensor_of(array("x", "F64", [3], [0.5, float("nan"), float("-inf")]), ["F32"]).data == [0.5, "nan", "-inf"]
    z = R.tensor_of(array("z", "C64", [1], [1.0, 2.0]), ["F32", "C64"])
    assert (z.dtype, z.shape, z.pairs) == ("F32", [1, 2], True)
    wide = R.tensor_of(array("z", "C128", [1], [0.5, 2.0]), ["F32", "C64"])
    assert (wide.dtype, wide.shape, wide.data, wide.pairs) == ("F32", [1, 2], [0.5, 2.0], True)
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
    # (an infinity is a number that the library reads in a node's text, as Python's json writes it)
    assert json.dumps({"eps": R.value_json("k", "float", dict(v, number=float("inf")))}) == '{"eps": Infinity}'
    for kind, more in (("tree", {}), ("float", {"number": float("nan")}), ("str", {"text": "{case_dir}/x"}), ("int", {"flags": 1024})):
        with pytest.raises(R.Untested):
            R.value_json("k", kind, dict(v, **more))
    assert Q.written(array("b", "F64", [2], [0.0, "-inf"]))["@array"] == [0.0, float("-inf")]
    assert R.value_json("options", "dict", {"dict": {"xtol": 1, "most": "inf"}}) == {"xtol": 1, "most": float("inf")}
    with pytest.raises(R.Untested):  # (a setting of a construction is answered as it is written: no word for a number)
        R.construct_json({"param": "p", "kind": "numbers", "value": [1.0, "inf"]})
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
    for change, what in (({"arrays": [{"name": "x", "dtypes": ["F32"]}, *row["arrays"][1:]]}, "crosses"), ({"process_state": True}, "outside")):
        with pytest.raises(R.Untested) as said:
            R.function_call(lib(dict(row, **change), case), "m.f")
        assert said.value.what == what
    with pytest.raises(R.Untested) as said:
        R.function_call(lib(row, dict(case, refusal=["no"])), "m.f")
    assert said.value.what == "no case"


def lent_at(specs, arrays, doc="", home=False, lists=()):
    """The Call of m.f, whose schema's arrays are `specs`, at `arrays`."""
    made = R.Call("m.f")
    made.down = 0 if home else None
    R.lend_arrays(made, {"arrays": [dict({"name": s["name"]}, **({"list": True} if s["name"] in lists else {})) for s in specs], "doc": doc},
                  {"arrays": specs}, arrays, home)
    return made


def test_an_array_that_the_docs_give_to_the_host_is_numbers_of_the_call():
    x, table = {"name": "x", "dtypes": ["F32"], "device_read": ["F32"]}, {"name": "table", "dtypes": ["F64"]}
    given = [array("x", "F32", [1], [1.0]), array("table", "F64", [1, 2], [0.5, 2])]
    numbers = {"@array": [0.5, 2.0], "@dtype": 1, "@shape": [1, 2]}
    for spec, doc in ((dict(table, doc="A structure, read on the host."), ""), (table, "Adds. table is a small table that is read on the host."),
                      (table, "The arrays are read on the host, where they are laid out.")):
        made = lent_at([x, spec], given, doc)
        assert made.arguments == {"x": {"@input": 0}, "table": numbers} and made.stated == ["table"]
        # (the same lent all the same comes home, once a tensor)
        made = lent_at([x, spec], given, doc, home=True)
        assert made.arguments["table"] == {"@input": 1} and made.down == 1
    for doc in ("", "x is read on the host.", "The answer is made on the host; table is added."):
        with pytest.raises(R.Untested, match="table, given as F64, is read in host memory"):
            lent_at([x, table], given, doc)
    # an array named as the article is: "A table" does not name it, "A is" does
    assert not Q.read_on_host("A", "", "A table is read on the host.") and Q.read_on_host("A", "", "So A is read on the host.")
    assert Q.read_on_host("A", "", "A and B are read on the host.") and not Q.read_on_host("a", "", "It is a number read on the host.")
    # a list of them is a list of numbers
    laws = lent_at([dict(table, name="laws", doc="Read on the host.")], [array("laws", "F64", [1], [1]), array("laws", "F64", [1], [2])], lists=("laws",))
    assert [v["@array"] for v in laws.arguments["laws"]] == [[1.0], [2.0]]


def test_a_text_an_empty_array_and_random_numbers():
    y, z = {"name": "y", "dtypes": ["F32", "TEXT"], "device_read": ["F32"]}, {"name": "z", "dtypes": ["F64"], "device_read": ["F32", "F64"]}
    made = lent_at([y, z], [array("y", "TEXT", [2], ["a", "b"]), array("z", "F64", [0], [])])
    assert made.arguments == {"y": {"@text": ["a", "b"]}, "z": {"@array": [], "@dtype": 1, "@shape": [0]}} and not made.tensors
    drawn = {"rule": "lcg", "lo": -1.0, "hi": 1.0, "seed": 7}
    t = R.tensor_of(dict(array("x", "F32", [16, 2], []), fill=drawn), ["F32"])
    assert len(set(t.data)) == 32 and min(t.data) >= -1.0 and max(t.data) < 1.0


def test_a_sparse_matrix_is_lent_by_its_parts():
    s = {"layout": 1, "rows": 2, "cols": 2, "indptr": {"dtype": "I32", "data": [0, 1, 3]}, "indices": {"dtype": "I32", "data": [0, 0, 1]},
         "data": {"dtype": "F32", "data": [2.0, 1.0, 4.0]}}
    given = [dict(array("A", "", [], []), sparse=s)]
    both = lent_at([{"name": "A", "device_read": ["F32", "I32"]}], given)
    assert both.arguments == {"A": {"@sparse": "csr", "data": {"@input": 0}, "indices": {"@input": 1}, "indptr": {"@input": 2}, "shape": [2, 2]}}
    assert [t.dtype for t in both.tensors] == ["F32", "I32", "I32"] and not both.stated
    values = lent_at([{"name": "A", "device_read": ["F32", "F64"]}], given)
    assert values.arguments["A"]["indptr"] == {"@array": [0, 1, 3], "@dtype": 2, "@shape": [3]} and len(values.tensors) == 1
    assert values.stated == ["the index arrays of A"]
    with pytest.raises(R.Untested, match="a sparse matrix, is read in host memory"):
        lent_at([{"name": "A"}], given)


def test_an_array_that_is_written_where_it_lies():
    tensor = {"name": "tensor", "dtypes": ["F32"], "inplace": True, "device_write": True}
    assert lent_at([tensor], [array("tensor", "F32", [2], [1, 2])]).arguments == {"tensor": {"@input": 0, "@inplace": True}}
    f = {"path": "nn.init.ones_", "devices": ["cpu", "gpu"], "c_pending": None, "arrays": [{"name": "tensor", "inplace": True}], "outputs": [REAL]}
    R.Library.callable(SimpleNamespace(schema={"nn.init.ones_": {"arrays": [tensor]}}), f)
    with pytest.raises(R.Untested, match="no Session calls it"):
        R.Library.callable(SimpleNamespace(schema={"nn.init.ones_": {"arrays": [dict(tensor, device_write=False)]}}), f)


def test_a_functions_stated_copies_are_counted():
    def counted(doc, arrays=(), given=(), row=None, expect=(), **out):
        f = {"path": "m.f", "doc": doc, "arrays": [{"name": a["name"]} for a in arrays], "sizes_outputs": [], "outputs": [dict(REAL, **out)]}
        return R.counted_call(f, dict({"arrays": list(arrays)}, **(row or {})), {"n": 3}, {"arrays": list(given), "expect": list(expect)})
    table = {"name": "table", "dtypes": ["F64"], "doc": "Read on the host."}
    both = counted("Adds.", [table], [array("table", "F64", [2], [0.5, 2.0])])
    assert (both.down, both.up, both.reader) == (1, True, "scale")
    alone = counted("A small computation in float64 on the CPU whatever device is given.")
    assert (alone.down, alone.up, alone.arguments) == (0, True, {"n": 3})
    # an output that a setting chooses is read where the case answers it
    chosen = {"when": {"int": 1, "equals": 0}}
    assert counted("Made on the host.", expect=[{"of": "y", "finite": True}], **chosen).up
    # the dtype and the axes that the schema leaves to the entry are the case's own to say
    pairs = counted("Made on the host.", expect=[{"of": "y", "values": [0, 3, 3, 6], "dtype": "I64", "shape": [2, 2]}], dtype="entry", shape="[...]")
    assert (pairs.up, pairs.reader) == (True, "cat")
    assert Q.as_answered(dict(REAL, dtype="I64", shape="[...]"), [{"of": "y", "dtype": "I64", "shape": []}])["shape"] == "[]"
    for lost in (lambda: counted("Adds."), lambda: counted("Made on the host.", row={"device_answers": {"int": 9}}),
                 lambda: counted("Made on the host.", expect=[{"of": "y", "absent": True}]), lambda: counted("Made on the host.", **chosen),
                 lambda: counted("", [table], [array("table", "F64", [1], [0.1])])):  # (0.1 is no float32: the host would read another)
        with pytest.raises(R.Untested):
            lost()
    test = R.counted_lane("m.f", both)
    assert test["lane"] == "identity.residency.counted.m.f" and R.form_of(test["lane"]) == "counted" and test["skip_fields"] == ["report"]
    rows = {x["column"]: [(r["uploads"], r["downloads"]) for r in json.loads(x["text"])] for x in test["expect"]}
    assert rows == {"cpu": [(0, 0), (0, 0)], "gpu": [(0, 1), (1, 1)]}
    assert set(C.lane_transfers(test)) == {("m.f", 0, 1), ("m.f", 1, 1)}
    assert json.loads(R.file_text("m", [test]))["lanes"][0]["skip_fields"] == ["report"]


def test_an_argument_that_the_host_reads_is_counted_where_a_verify_test_gives_it(tmp_path):
    bounds = {"name": "bounds", "dtypes": ["F64"], "optional": True, "doc": "The sides. Read on the host."}
    rows = {"arrays": [{"name": "x", "dtypes": ["F32"], "device_read": ["F32"]}, bounds, dict(bounds, name="start"),
                       dict(bounds, name="sizes", dtypes=["I64"])]}
    f = {"path": "m.f", "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [], "doc": "", "outputs": [REAL],
         "arrays": [{"name": a["name"]} for a in rows["arrays"]], "signature": [{"name": a["name"]} for a in rows["arrays"]]}
    # (whole numbers are numbers of the call, as a caller writes them)
    assert Q.host_settings(f, rows) == ["bounds", "start"]

    def lane(name, *arrays):
        return {"lane": name, "calls": [{"function": "m.f", "digest": True, "arrays": [f32("x", [2], [1.0, 2.0]), *arrays]}]}
    side = {"key": "bounds", "dtype": "F64", "shape": [2], "data": [0.0, "inf"]}
    third = {"key": "start", "dtype": "F64", "shape": [1], "data": [0.1]}
    tests = [lane("identity.plain"), lane("identity.bounds", side), lane("identity.both", side, third)]
    (tmp_path / "m.json").write_text(json.dumps({"lanes": tests + [dict(lane("identity.no", side), expect_refusal="no")]}))
    read = P.settings_read(tmp_path / "m.json", {"m.f": ["bounds", "start"]})
    assert [(name, keys, test) for name, keys, _, test, _ in read] == [
        ("m.f", ["bounds"], "identity.bounds"), ("m.f", ["bounds", "start"], "identity.both")]
    given = {("m.f", "bounds"): [tests[1], tests[2]], ("m.f", "start"): [tests[2]]}
    lib = library(functions={"m.f": f}, schema={"m.f": rows}, served=lambda path, names: {"x"})
    chains, left = R.setting_chains(lib, "m.f", given, ())
    # the infinite side is a number of float32, 0.1 is none: that argument has no test, and the reason is said
    assert [(key, c.nodes[-1].home, c.nodes[-1].down, c.nodes[-1].up) for key, c in chains] == [("bounds", ["bounds"], 1, False)]
    assert left == [("start", "start holds a number that float32 has not")]
    assert R.setting_chains(lib, "m.f", given, {"bounds"})[0] == [] and R.setting_chains(lib, "m.f", {}, {"start"})[1] == [
        ("bounds", "no verify test gives it")]
    test = R.setting_lane("m.f", *chains[0])
    assert test["lane"] == "identity.residency.setting.m.f.bounds" and R.form_of(test["lane"]) == "setting"
    stated = {x["column"]: [(r["uploads"], r["downloads"]) for r in json.loads(x["text"])] for x in test["expect"]}
    assert stated == {"cpu": [(0, 0), (0, 0)], "gpu": [(0, 1), (0, 1)]} and test["skip_fields"] == ["report"]
    assert [a for _, a, _ in nodes_of(test)] == [{"x": {"@input": 0}, "bounds": {"@input": 1}}] * 2
    # the arm that leaves the counts out fails it; the domain's own arm, which brings home what is lent, does not name it
    named = {r.split("\t")[0]: r.split("\t")[4] for r in R.arm_rows({"m": [test]})}
    assert named == {"residency-counted": "core:identity.residency.setting.m.f.bounds"}
    # where the entry takes float32 itself (its "cast_from"), the nearest numbers stand for the caller's: the copies are what is counted
    cast = dict(rows, arrays=[dict(a, cast_from=["F32"]) if a["name"] == "start" else a for a in rows["arrays"]])
    wide = library(functions={"m.f": f}, schema={"m.f": cast}, served=lambda path, names: {"x"})
    chains, left = R.setting_chains(wide, "m.f", given, ())
    assert [(key, c.nodes[-1].down) for key, c in chains] == [("bounds", 1), ("start", 2)] and left == []
    assert not Q.float32_takes(array("start", "F64", [1], [1e300]), cast["arrays"][2])
    # an argument that no verify test gives is taken from the default-settings case, where that gives it
    case = {"op": "function", "name": "m.f", "on": "", "as": "", "values": [], "refusal": [], "arrays": [
        array("x", "F64", [1], [1.0]), array("bounds", "F64", [], [3.0])]}
    record = {"estimator": None, "construct": [], "refusal": [], "files": [], "column": "any", "calls": [case]}
    cased = library(functions={"m.f": f}, schema={"m.f": rows}, served=lambda path, names: {"x"}, records={"m.f": record})
    chains, left = R.setting_chains(cased, "m.f", {}, {"start"})
    assert [(key, c.source, c.nodes[-1].tensors[1].shape) for key, c in chains] == [("bounds", "its default-settings case", [])] and left == []
    # a function that is lent nothing else answers in host memory: one upload, when an operation reads the second answer
    alone = library(functions={"m.f": f}, schema={"m.f": dict(rows, arrays=rows["arrays"][1:])})
    chain = P.setting_chain(alone, P.of_lane({"lane": "identity.alone", "calls": [{"function": "m.f", "arrays": [side]}]}), "m.f", "bounds")
    assert (chain.nodes[-1].up, chain.nodes[-1].down) == (True, 1)


def test_an_answer_formed_on_the_host_goes_up_once():
    """(a model's fitted numbers: the rows are read where they lie, the answer is in host memory)"""
    def made(doc, **row):
        f = {"path": "m.f", "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [], "signature": [{"name": "x"}], "doc": doc,
             "arrays": [{"name": "x"}], "outputs": [REAL]}
        row = dict({"arrays": [{"name": "x", "dtypes": ["F32"], "device_read": ["F32"]}]}, **row)
        case = {"op": "function", "name": "m.f", "values": [], "refusal": [], "arrays": [array("x", "F32", [1], [1.0])]}
        return R.function_call(SimpleNamespace(functions={"m.f": f}, schema={"m.f": row}, served=lambda path, names: {"x"}, records={
            "m.f": {"refusal": [], "files": [], "column": "any", "calls": [case]}}), "m.f")
    there, home = made("Fits."), made("Fits. The answers are formed on the host.")
    assert (there.up, there.leaves, home.up, home.leaves, home.reader, home.down) == (False, [0], True, [], "scale", None)
    test = R.forward_lane("m.f", [there, home], "a")
    rows = {x["column"]: [(r["uploads"], r["downloads"]) for r in json.loads(x["text"])] for x in test["expect"]}
    assert rows == {"cpu": [(0, 0)] * 4, "gpu": [(0, 0), (0, 0), (0, 0), (1, 0)]} and test["skip_fields"] == ["report"]
    assert "No array crosses but the answer of m.f," in test["note"] and R.form_of(test["lane"]) == "all"
    plain = R.forward_lane("m.f", [there], "a")
    assert "column" not in plain["expect"][0] and "skip_fields" not in plain and "No array crosses." in plain["note"]
    # the same of a call that needs something made first
    chained = R.chain_lane("m.f", P.Chain([home], [], "a test"), "a")
    assert [(r["uploads"], r["downloads"]) for r in json.loads(chained["expect"][1]["text"])] == [(0, 0), (1, 0)]
    # a test that reads no answer says so
    silent = R.forward_lane("m.f", [call("m.f", {}, "x", there.tensors[0], reader=None)], "a")
    assert "answer read by one" not in silent["note"] and "also" not in json.dumps(silent)


def test_the_arms_name_tests_that_they_fail():
    """(a test whose function is given numbers alone has no array to bring home: the domain's arm would pass on it)"""
    made = R.Call("m.a")
    made.reader = "scale"
    x = R.tensor_of(array("x", "F32", [1], [0.0]), ["F32"])
    host = R.Call("m.c")
    host.down, host.up, host.reader = 0, True, "scale"
    lanes = [R.forward_lane("m.a", [made], "a"), R.forward_lane("m.b", [call("m.b", {}, "x", x)], "a"), R.counted_lane("m.c", host)]
    rows = {r.split("\t")[0]: r.split("\t")[4] for r in R.arm_rows({"m": lanes})}
    assert rows == {"residency-m": "core:identity.residency.m.b", "residency-answers": "core:identity.residency.m.a",
                    "residency-counted": "core:identity.residency.counted.m.c"}
    assert all((ROOT / "src" / patch).is_file() for _, patch in (R.ANSWER_ARM, R.COUNT_ARM))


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


# ---- the calls that need something made first

def method(name, op="PREDICT", arrays=(), form=None, outputs=(), dtype=None):
    return {"name": name, "op": op, "arrays": [dict({"name": n, "variadic": False, "held": False, "optional": False, "dtypes": ["F32"]}, **more)
                                               for n, more in arrays], "output_form": form, "outputs": list(outputs), "output_dtype": dtype,
            "output_positions": False, "output_shape": None, "inputs": []}


REAL = {"name": "y", "kind": "data", "dtype": "F32", "shape": "[n]"}
NET = {"name": "Sequential", "devices": ["cpu", "gpu"], "methods": [
    method("configure", "TRANSFORM", form="self"), method("load_state_dict", arrays=[("weights", {"variadic": True})]),
    method("forward", arrays=[("X", {})], outputs=[dict(REAL, name="output")]),
    method("evaluate", arrays=[("X", {}), ("y", {})], outputs=[{"name": "value", "kind": "scalar", "dtype": "F64"}])]}
OPTIMIZER = {"name": "SGD", "devices": ["cpu", "gpu"], "methods": [
    method("bind_params", arrays=[("params", {"variadic": True})]),
    method("step_functional", arrays=[("params_and_grads", {"variadic": True})], outputs=[dict(REAL, name="params", list=True)])]}
ROOT_OF = {"path": "optimize.root", "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [], "arrays": [{"name": "x0"}],
           "signature": [{"name": "fun"}, {"name": "x0"}], "outputs": [REAL]}


def library(**more):
    held = SimpleNamespace(functions={"optimize.root": ROOT_OF}, classes={"Sequential": NET, "SGD": OPTIMIZER}, members={}, recipes={}, forms={}, brings=set(),
                           schema={"optimize.root": {"arrays": [{"name": "x0", "dtypes": ["F64"], "device_read": ["F64", "F32"]}]}},
                           ruled={"Sequential.forward", "SGD.step_functional"}, served=lambda path, names: {"x0"})
    held.__dict__.update(more)
    held.callable = lambda f, product=False: R.Library.callable(held, f, product)
    return held


def f32(key, shape, data):
    return {"key": key, "dtype": "F32", "shape": shape, "data": data}


LAYER_TEST = {"lane": "identity.judged.nn-tanh", "estimator": "Sequential", "construct": {"input_shape": {"integers": [1]}}, "fit": False,
              "make": [{"estimator": "Linear", "construct": {"in_features": 1, "out_features": 1}}, {"estimator": "Tanh", "construct": {}}],
              "refs": {"layers": [0, 1]}, "calls": [
                  {"method": "load_state_dict", "named_arrays": True, "arrays": [f32("0.weight", [1, 1], [1.0])]},
                  {"method": "forward", "tamper": True, "digest": True, "arrays": [f32("X", [2, 1], [0.5, 1.0])]}]}
SOLVER_TEST = {"lane": "identity.fn-optimize-root", "estimator": "Session", "construct": {"record": False}, "fit": False, "calls": [
    {"method": "full", "values": [{"key": "shape", "kind": "numbers", "tuple": [1]}, {"key": "value", "kind": "float", "number": 0.0}], "as": "$x"},
    {"method": "tensor", "tamper": True, "arrays": [f32("x", [1], [4.0])], "as": "$c"},
    {"method": "tensor", "arrays": [f32("x", [1], [9.0])], "as": "$idle"},
    {"method": "sub", "values": [{"key": "input", "ref": "$x"}, {"key": "other", "ref": "$c"}], "as": "$f"},
    {"method": "capture", "values": [{"key": "inputs", "ref": "$x"}, {"key": "outputs", "ref": "$f"}], "as": "$p"},
    {"on": "$p", "method": "save", "values": [{"key": "path", "kind": "str", "text": "{verify_dir}/shift.prog"}]},
    {"make": "UserObjective", "values": [{"key": "program", "kind": "str", "text": "{verify_dir}/shift.prog"}], "as": "$uo"},
    {"function": "optimize.root", "digest": True, "values": [{"key": "fun", "ref": "$uo"}], "arrays": [
        {"key": "x0", "dtype": "F64", "shape": [1], "data": [1.0]}]}]}


def nodes_of(test):
    return [(c["values"][0]["text"], json.loads(c["values"][1]["text"]), [v["ref"] for v in c["values"][2:]]) for c in test["calls"]
            if c["method"] == "function"]


def test_a_declared_layer_is_run_and_trained_in_a_model():
    assert P.usable(LAYER_TEST) and P.names_in(LAYER_TEST) == {"Sequential", "Linear", "Tanh"}
    chain = R.chained(library(recipes={"Tanh": [LAYER_TEST]}), "Tanh", R.Untested("form", "no Session makes it"))
    new = {"@new": {"input_shape": [1], "layers": [{"@make": "Linear", "in_features": 1, "out_features": 1}, {"@make": "Tanh"}]}}
    test = R.chain_lane("nn.Tanh", chain, "residency-nn")
    # (the weights are left out; the model is made once and called twice, the second time on a scaled copy of the rows)
    given = [(path, arguments) for path, arguments, _ in nodes_of(test)]
    forward = {"@state": {"@input": 1}, "X": {"@input": 0}}
    assert given == [("Sequential", new), ("Sequential.forward", forward), ("Sequential.forward", forward)]
    assert json.loads(test["expect"][0]["text"]) == [{"function": f, "uploads": 0, "downloads": 0} for f, _ in given] and "make" not in test
    back = R.chain_lane("nn.Tanh", chain, "residency-nn", back=True)
    assert C.lane_backwards(back) == ["Sequential.forward"] and [c["method"] for c in back["calls"]][-3:] == ["function_report"] * 2 + ["grad"]
    training = R.training_lane("nn.Tanh", *R.trained({"name": "Tanh"}, chain), "residency-nn")
    assert [path for path, _, _ in nodes_of(training)] == ["Sequential", "Sequential.forward", "Sequential.configure"] + ["Sequential.train_step"] * 2
    configure, one, two = nodes_of(training)[2:]
    assert configure[1] == {"@state": {"@input": 0}, "loss": {"@make": "MSELoss"}, "optimizer": R.SGD}
    also = [c.get("also") for c in training["calls"] if c["method"] == "function"]
    # the second step takes the model that the first one answered after its loss
    assert list(also[3].values()) == ["field:outputs#1"] and two[2][0] in also[3] and one[2][0] in also[2] and one[2][2] == two[2][2]


def test_a_solver_has_its_program_made_on_another_session():
    chain = R.chained(library(recipes={"optimize.root": [SOLVER_TEST]}), "optimize.root", R.Untested("no case", ""))
    test = R.chain_lane("optimize.root", chain, "residency-optimize")
    assert test["make"] == [{"estimator": "Session", "construct": {"record": False}}]
    # (the tensor that the program does not need is left out, and every name is apart from the test's own)
    setup = [c for c in test["calls"] if "on" in c]
    assert [(c["on"], c["method"], c.get("as")) for c in setup] == [
        (0, "full", "$m_x"), (0, "tensor", "$m_c"), (0, "sub", "$m_f"), (0, "capture", "$m_p"), ("$m_p", "save", None)]
    path = setup[-1]["values"][0]["text"]
    assert path == "{verify_dir}/optimize-root-shift.prog" and not any("tamper" in a for c in setup for a in c.get("arrays", ()))
    assert [a for _, a, _ in nodes_of(test)] == [{"fun": {"@make": "UserObjective", "program": path}, "x0": {"@input": 0}}] * 2
    # the tamper moves the start, a tensor of the test's own session
    assert [c.get("on") for c in test["calls"] if c.get("tamper")] == [None]
    back = R.chain_lane("optimize.root", chain, "residency-optimize", back=True)
    assert back["construct"] == {"record": True} and "{verify_dir}/back-optimize-root-shift.prog" in json.dumps(back)
    # and the program that answers through a function of the library: x log(e) of what it answered
    through = R.chain_lane("optimize.root", chain, "residency-optimize", library=True)
    assert through["lane"] == "identity.residency.library.optimize.root" and R.form_of(through["lane"]) == "library"
    setup = [c for c in through["calls"] if "on" in c]
    assert [c["method"] for c in setup] == ["full", "tensor", "sub", "function", "capture", "save"]
    assert setup[3]["values"][2] == {"key": "inputs", "ref": "$m_f"} and setup[3]["also"] == {"$m_f_through": "field:outputs#0"}
    assert setup[4]["values"] == [{"key": "inputs", "ref": "$m_x"}, {"key": "outputs", "ref": "$m_f_through"}]
    # (the program's own call is on the other session: it has no row in the report)
    assert [r["function"] for r in json.loads(through["expect"][0]["text"])] == ["optimize.root"] * 2


def test_a_solver_given_a_program_and_numbers_alone():
    """(optimize.bisect: its root is made in host memory, and goes up when an operation reads it)"""
    def made(doc):
        f = dict(ROOT_OF, path="optimize.bisect", arrays=[], signature=[{"name": "f"}, {"name": "a"}], doc=doc, outputs=[dict(REAL, name="root", shape="[]")])
        calls = [c for c in SOLVER_TEST["calls"] if "function" not in c]
        test = dict(SOLVER_TEST, calls=calls + [{"function": "optimize.bisect", "digest": True, "values": [
            {"key": "f", "ref": "$uo"}, {"key": "a", "kind": "float", "number": 1.0}]}])
        return R.chained(library(functions={"optimize.bisect": f}, schema={"optimize.bisect": {"arrays": []}}, recipes={"optimize.bisect": [test]}),
                         "optimize.bisect", R.Untested("value", ""))
    chain = made("The search is made on the host.")
    test = R.chain_lane("optimize.bisect", chain, "residency-optimize")
    assert [(r["uploads"], r["downloads"]) for r in json.loads(test["expect"][1]["text"])] == [(0, 0), (1, 0)] and test["expect"][1]["column"] == "gpu"
    assert not R.lent(test) and test["skip_fields"] == ["report"]
    # the arm that leaves the copies out is the one it fails under: none that brings an array home, or answers at home
    rows = R.arm_rows({"optimize": [test]})
    assert [r.split("\t")[0] for r in rows] == [R.COUNT_ARM[0]] and "core:" + test["lane"] in rows[0]
    with pytest.raises(R.Untested, match="lent no array"):
        made("A search.")


def test_a_call_without_an_argument_that_the_function_requires_is_no_test():
    """(logistic_inference: its docs say that its answers are formed on the host, and its verify tests fit its estimator under "verify", which
    no recipe reads: it was written with no argument at all)"""
    f = {"path": "m.f", "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [], "doc": "The answers are formed on the host.",
         "arrays": [{"name": "X", "optional": False}, {"name": "w", "optional": True}], "signature": [{"name": n} for n in ("estimator", "X", "w")],
         "params": [{"name": "estimator", "required": True}, {"name": "alpha", "required": False},
                    {"name": "value", "required": True, "adapter_filled": "the tree"}], "outputs": [REAL]}
    row = {"arrays": [{"name": "X", "dtypes": ["F32"], "device_read": ["F32"]}, {"name": "w", "dtypes": ["F32"], "optional": True}]}
    assert Q.left_out(f, {}) == ["X", "estimator"] and Q.left_out(f, {"X.data": 1, "estimator": 2}) == []
    assert Q.left_out(dict(f, arrays_named=True), {}) == [] and Q.left_out(dict(f, arrays=[{"name": "X", "optional": False, "min_items": 0}]), {
        "estimator": 1}) == []
    fitted = {"lane": "identity.judged.f", "function": "m.f", "verify": {"makes": [{"estimator": "Ridge", "fit": True}], "values": [
        {"key": "estimator", "ref": "make:0"}], "arrays": [f32("X", [1, 1], [1.0])]}}
    held = library(functions={"m.f": f}, schema={"m.f": row}, recipes={"m.f": [fitted]}, served=lambda path, names: set())
    with pytest.raises(R.Untested, match="without X, estimator, which it requires"):
        R.chained(held, "m.f", R.Untested("form", ""))
    with pytest.raises(R.Untested, match="which it requires"):
        R.counted_call(f, row, {}, {"arrays": [], "expect": []})
    # and no committed test is such a half: every function node of the generated files names what its function requires
    plans = R.Library(ROOT).functions
    for path in sorted((ROOT / R.LANES).glob(R.PREFIX + "*.json")):
        for test in json.loads(path.read_text(encoding="utf-8"))["lanes"]:
            for name, arguments, _ in nodes_of(test):
                # (a list is a program's call by position, residency_recipes.py THROUGH)
                assert name not in plans or isinstance(arguments, list) or not Q.left_out(plans[name], arguments), (test["lane"], name)


def test_an_optimizer_is_bound_and_steps_and_a_new_one_steps_again():
    p, g = f32("params", [2], [2.0, -1.0]), f32("g", [2], [1.0, -3.0])
    case = {"refusal": [], "files": [], "column": "any", "estimator": None, "calls": [
        dict({"values": [], "arrays": [], "construct": [], "refusal": [], "on": "", "as": ""}, **c) for c in (
            {"op": "make", "name": "SGD", "as": "$s"}, {"op": "method", "name": "bind_params", "on": "$s", "arrays": [dict(p, to="block", ref="")]},
            {"op": "method", "name": "step_functional", "on": "$s", "arrays": [
                dict(x, key="params_and_grads", to="block", ref="") for x in (p, g)]})]}
    assert P.class_of_record(case) == "SGD"
    chain = R.chained(library(members={"SGD": [case]}), "SGD", R.Untested("no case", ""))
    test = R.chain_lane("optim.SGD", chain, "residency-optim")
    assert [(path, a) for path, a, _ in nodes_of(test)] == 2 * [
        ("SGD", {"@new": {}}), ("SGD.bind_params", {"@state": {"@input": 1}, "params": [{"@input": 0}]}),
        ("SGD.step_functional", {"@state": {"@input": 2}, "params_and_grads": [{"@input": 0}, {"@input": 1}]})]
    model, optimizer = R.trained({"name": "SGD"}, chain)
    assert optimizer == {"@make": "SGD"} and [n.path for n in model.nodes] == ["Sequential", "Sequential.forward"]


def test_an_array_of_a_verify_test_in_either_word_for_its_extents():
    a = {"key": "x", "dtype": "F32", "rows": 2, "cols": 2, "data": [1, 2, 3, 4]}
    assert P.lane_array(a) == array("x", "F32", [2, 2], [1, 2, 3, 4]) and P.lane_array(dict(a, rows=4, cols=0))["shape"] == [4]
    # (one number, in both words: how many zeros, an order)
    one = P.lane_array({"key": "n", "dtype": "F64", "shape": [], "rows": 1, "cols": 0, "data": [3.0]})
    assert one == array("n", "F64", [], [3.0]) and R.tensor_of(one, ["F32"]).shape == []
    assert P.lane_array({"key": "x", "data": [1.0, 2.0]})["shape"] == [2] and R.tensor_of(P.lane_array(a), ["F32"]).shape == [2, 2]


def test_what_is_no_recipe():
    assert not P.usable(dict(LAYER_TEST, fit=True)) and not P.usable(dict(LAYER_TEST, expect_refusal="no"))
    lost = dict(SOLVER_TEST, calls=[c for c in SOLVER_TEST["calls"] if c.get("method") != "save"])
    with pytest.raises(R.Untested, match="saves its program"):
        R.chained(library(recipes={"optimize.root": [lost]}), "optimize.root", R.Untested("value", ""))
    # an array that is read on the host is the finding that is said, whatever the plain case lacked
    host = library(recipes={"optimize.root": [SOLVER_TEST]}, schema={"optimize.root": {"arrays": [{"name": "x0", "dtypes": ["F64"]}]}})
    with pytest.raises(R.Untested) as said:
        R.chained(host, "optimize.root", R.Untested("no case", ""))
    assert said.value.what == "crosses"


def test_an_array_that_an_earlier_function_answered():
    """(the bits, the codes and the records that no tensor of a test holds)"""
    def made(reads=("BF16", "F64"), pack_doc="Packs.", taken=(("bits", "bits"), ("scale", "scale")), outputs=None, brings=()):
        outputs = outputs or [dict(REAL, name="bits", dtype="BF16"), dict(REAL, name="scale", dtype="F64")]
        rows = {"m.pack": {"arrays": [{"name": "x", "dtypes": ["F32"], "device_read": ["F32"]}]},
                "m.use": {"arrays": [{"name": n, "dtypes": [d], "device_read": list(reads)} for n, d in (("bits", "BF16"), ("scale", "F64"))]}}
        functions = {path: {"path": path, "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [], "doc": doc, "outputs": outs,
                            "arrays": [{"name": a["name"]} for a in rows[path]["arrays"]], "signature": [{"name": a["name"]} for a in rows[path]["arrays"]]}
                     for path, doc, outs in (("m.pack", pack_doc, outputs), ("m.use", "Uses.", [REAL]))}
        test = {"lane": "identity.use", "calls": [
            {"function": "m.pack", "arrays": [f32("x", [2], [1.0, 2.0])], "as": "$p"},
            {"function": "m.use", "digest": True, "arrays": [{"key": k, "ref": "$p", "field": field} for k, field in taken]}]}
        lib = library(functions=functions, schema=rows, recipes={"m.use": [test]}, served=lambda path, names: set(), brings=set(brings))
        return R.chained(lib, "m.use", R.Untested("form", ""))
    chain = made()
    assert [n.path for n in chain.nodes] == ["m.pack", "m.use"] and chain.nodes[-1].taken == ["bits", "scale"] and not chain.nodes[-1].leaves
    test = R.chain_lane("m.use", chain, "residency-m")
    pack, one, two = [c for c in test["calls"] if c["method"] == "function"]
    # the function before it runs once; each answer that is asked for has a name, and both calls read them
    assert list(pack["also"].values()) == ["field:outputs#0", "field:outputs#1"]
    assert [v["ref"] for v in one["values"][2:]] == [v["ref"] for v in two["values"][2:]] == list(pack["also"])
    assert json.loads(one["values"][1]["text"]) == {"bits": {"@input": 0}, "scale": {"@input": 1}}
    assert [(r["function"], r["uploads"], r["downloads"]) for r in json.loads(test["expect"][0]["text"])] == [
        ("m.pack", 0, 0), ("m.use", 0, 0), ("m.use", 0, 0)]
    # an answer whose width is not read there, or that its function forms in host memory, would come home or go up: the finding
    for lost in ({"reads": ("BF16",)}, {"pack_doc": "The answers are formed on the host."}):
        with pytest.raises(R.Untested) as said:
            made(**lost)
        assert said.value.what == "crosses"
    # one whose own call brings numbers home, as a person has listed or a hand-written test counts, begins no test of zero copies
    with pytest.raises(R.Untested, match="brings numbers home"):
        made(brings=["m.pack"])
    # after an output that a setting leaves out, the number of an answer is not known here
    with pytest.raises(R.Untested, match="in a form not read here"):
        made(outputs=[dict(REAL, name="bits", dtype="BF16", when={"int": 1, "equals": 0}), dict(REAL, name="scale", dtype="F64")])


def test_a_record_whose_settings_are_read_on_the_host():
    """(a policy made of numbers in host memory, then told rewards on the device: bandits.observe and bandits.suggest)"""
    record = {"name": "state", "dtypes": ["F64"], "device_read": ["F64", "F32"], "head_home": 1}
    state = dict(REAL, name="state", dtype="F64")

    def function(path, doc, outputs, arrays):
        return {"path": path, "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [], "doc": doc, "outputs": outputs,
                "arrays": [{"name": a["name"]} for a in arrays], "signature": [{"name": a["name"]} for a in arrays]}
    rewards = {"name": "rewards", "dtypes": ["F32"], "device_read": ["F32"]}
    rows = {"m.make": [], "m.observe": [record, rewards], "m.scores": [record]}
    functions = {"m.make": function("m.make", "The record is formed on the host.", [state], []),
                 "m.observe": function("m.observe", "", [state], rows["m.observe"]), "m.scores": function("m.scores", "", [REAL], [record])}

    def given(name):
        return {"key": "state", "ref": name, "field": "state"}
    make = {"function": "m.make", "as": "$s"}
    observe = {"function": "m.observe", "arrays": [given("$s"), f32("rewards", [1], [1.0])], "as": "$t"}

    def made(name, *calls):
        lib = library(functions=functions, schema={p: {"arrays": a} for p, a in rows.items()}, served=lambda path, names: {"state"},
                      recipes={name: [{"lane": "identity.turn", "calls": list(calls)}]})
        chain = R.chained(lib, name, R.Untested("no case", ""))
        test = R.chain_lane(name, chain, "residency-m")
        assert test["lane"] == "identity.residency.counted." + name and test["skip_fields"] == ["report"]
        return chain, [(r["function"], r["uploads"], r["downloads"]) for r in json.loads(test["expect"][1]["text"])], test
    # the record that was told lies on the device: its settings come home at each call, and the scores stay there
    chain, counts, test = made("m.scores", make, observe, {"function": "m.scores", "arrays": [given("$t")]})
    assert counts == [("m.make", 0, 0), ("m.observe", 0, 0), ("m.scores", 0, 1), ("m.scores", 0, 1)] and R.moves(chain)
    assert json.loads(test["expect"][0]["text"])[2]["downloads"] == 0
    # one that was told nothing is in host memory: read there, then given as a tensor, which goes up once
    chain, counts, _ = made("m.scores", make, {"function": "m.scores", "arrays": [given("$s")]})
    assert counts == [("m.make", 1, 0), ("m.scores", 0, 0), ("m.scores", 0, 1)] and chain.nodes[-1].hosted == {0: 1}
    assert made("m.observe", make, observe)[1] == [("m.make", 1, 0), ("m.observe", 0, 0), ("m.observe", 0, 1)]
    # one that is read whole where it lies (a fit's first state, infer.svi_init's): it goes up once as a tensor, and nothing comes home
    rows["m.scores"] = [{k: v for k, v in record.items() if k != "head_home"}]
    chain, counts, test = made("m.scores", make, {"function": "m.scores", "arrays": [given("$s")]})
    assert counts == [("m.make", 1, 0), ("m.scores", 0, 0), ("m.scores", 0, 0)] and "nothing of it comes home" in test["note"]
    # the same of a plain case that gives the record as numbers
    lent = lent_at([record], [array("state", "F64", [2], [1.0, 2.0])])
    assert lent.heads == 1 and R.moves(P.Chain([lent], [], ""))


def test_a_record_that_always_lies_in_host_memory_and_a_list_of_them():
    """(an operator made of a matrix on the device, then combined: sparse.linalg.operator_from_matrix and operator_sum)"""
    def made(taker="m.join", marked=True, doc="The records, read on the host.", plain=()):
        out = dict(REAL, name="record", dtype="U32", shape="[...]")
        rows = {"m.make": {"arrays": [{"name": "x", "dtypes": ["F32"], "device_read": ["F32"]}],
                           "outputs": [dict({"name": "record"}, **({"host_record": True} if marked else {}))]},
                "m.join": {"arrays": [{"name": "records", "list": True, "dtypes": ["U32"], "doc": doc}]},
                "m.size": {"arrays": [{"name": "records", "dtypes": ["U32"], "doc": doc}]}}
        functions = {path: {"path": path, "devices": ["cpu", "gpu"], "c_pending": None, "sizes_outputs": [], "doc": "", "outputs": [out],
                            "arrays": [{k: v for k, v in a.items() if k in ("name", "list")} for a in row["arrays"]],
                            "signature": [{"name": a["name"]} for a in row["arrays"]]} for path, row in rows.items()}
        given = [{"key": "records", "ref": name, "field": "record"} for name in ("$a", "$b")]
        test = {"lane": "identity.join", "calls": [
            {"function": "m.make", "arrays": [f32("x", [1], [1.0])], "as": "$a"}, {"function": "m.make", "arrays": [f32("x", [1], [2.0])], "as": "$b"},
            {"function": taker, "arrays": given[:2 if taker == "m.join" else 1] + list(plain)}]}
        return R.chained(library(functions=functions, schema=rows, recipes={taker: [test]}, served=lambda path, names: set()), taker,
                         R.Untested("value", ""))

    def counts(chain, taker):
        test = R.chain_lane(taker, chain, "residency-m")
        return [(r["function"], r["uploads"], r["downloads"]) for r in json.loads(test["expect"][-1]["text"])], test
    # the record is read where it lies, in host memory, though what it was made of lies on the device: nothing crosses
    rows, test = counts(made(), "m.join")
    assert rows == [("m.make", 0, 0)] * 2 + [("m.join", 0, 0)] * 2 and test["lane"] == "identity.residency.m.join"
    assert nodes_of(test)[-1][1] == {"records": [{"@input": 0}, {"@input": 1}]}
    assert R.chained_in([test]) == {"m.make": "identity.residency.m.join"}
    # one that the schema does not mark stays on the device, as every answer of an array there, and comes home
    assert counts(made("m.size", marked=False), "m.size")[0][1:] == [("m.size", 0, 1)] * 2
    assert counts(made("m.size"), "m.size")[0][1:] == [("m.size", 0, 0)] * 2
    with pytest.raises(R.Untested) as said:
        made(doc="The records.")
    assert said.value.what == "crosses"
    with pytest.raises(R.Untested, match="a list of what another call answered"):
        made(plain=[array("records", "U32", [1], [1])])


def test_whole_numbers_that_no_tensor_of_a_session_holds_are_numbers_of_the_call():
    given = [array("simplices", "I64", [1, 3], [0, 1, 2])]
    made = lent_at([{"name": "simplices", "dtypes": ["I64"], "device_read": ["I64"]}], given)
    assert made.arguments == {"simplices": {"@array": [0, 1, 2], "@dtype": 3, "@shape": [1, 3]}} and not made.tensors
    assert [t.dtype for t in lent_at([{"name": "simplices", "dtypes": ["I64"], "device_read": ["I64", "I32"]}], given).tensors] == ["I32"]


def test_a_sparse_matrix_of_a_verify_test():
    parts = {"rows": 2, "cols": 2, "data": [1.0, 2.0], "indices": [0, 1], "indptr": [0, 1, 2]}
    a = P.lane_array({"key": "A", "dtype": "F32", "csr": parts, "tamper": True})
    lent = lent_at([{"name": "A", "dtypes": ["F32"], "device_read": ["F32", "I32"]}], [a])
    assert lent.arguments["A"]["@sparse"] == "csr" and [t.dtype for t in lent.tensors] == ["F32", "I32", "I32"]
    # one that the docs give to the host is numbers of the call, every part
    home = lent_at([{"name": "A", "dtypes": ["F32"], "doc": "The matrix, read on the host."}], [P.lane_array({"key": "A", "csc": parts})])
    assert home.arguments["A"]["@sparse"] == "csc" and home.arguments["A"]["data"]["@array"] == [1.0, 2.0] and home.stated == ["A"]
    assert not home.tensors and home.arguments["A"]["shape"] == [2, 2]
    with pytest.raises(R.Untested) as said:
        lent_at([{"name": "A", "dtypes": ["F32"]}], [a])
    assert said.value.what == "crosses"


def test_complex_arrays_in_a_list_and_the_numbers_of_a_call_in_their_own_width():
    z = {"name": "zs", "dtypes": ["F32", "C64"], "device_read": ["F32", "C64"]}
    made = lent_at([z], [array("zs", "C64", [1], [1.0, 2.0]), array("zs", "F32", [1], [3.0])], lists=("zs",))
    assert made.arguments == {"zs": [{"@input": 0, "@complex": True}, {"@input": 1}]} and [t.shape for t in made.tensors] == [[1, 2], [1]]
    assert Q.written(array("w", "C128", [1], [0.5, -1.0])) == {"@array": [0.5, -1.0], "@dtype": 12, "@shape": [1]}
    assert Q.written(array("h", "F16", [2], [1.0, "inf"]))["@array"] == [0x3C00, 0x7C00]
    assert Q.written(array("b", "BF16", [1], [16256])) == {"@array": [16256], "@dtype": 7, "@shape": [1]}
    assert R.value_json("n", "integers", {"integers": [1, 2, 3, 4], "shape": [2, 2]}) == [[1, 2], [3, 4]]


def test_the_numbers_of_a_call_are_lent_where_the_schema_reads_them_there():
    made = R.Call("m.f")
    made.arguments.update({"sigma": 0.5, "n": 3, "w": [1.0, 2.0]})
    R.lend_values(made, {"params": [{"name": "sigma", "device_value": {}}, {"name": "n"}, {"name": "w", "device_value": {"count": {"int": 1}}}]})
    assert made.arguments == {"sigma": {"@value": 0}, "n": 3, "w": {"@value": 1}} and [t.shape for t in made.tensors] == [[], [2]]
    law = R.Call("stats.levy.mean")
    R.lend_defaults(law, {"arrays": [{"name": n, "optional": True, "device_read": ["F64", "F32"], "default_python": d}
                                     for n, d in (("loc", "0"), ("scale", "1"), ("points", "(0.0, 1.0)"))]})
    assert law.arguments == {"loc": {"@input": 0}, "scale": {"@input": 1}} and [t.data for t in law.tensors] == [[0.0], [1.0]]


def test_a_nested_value_is_written_out():
    def node(kind, count=0, **more):
        return dict({"kind": kind, "count": count, "integer": 0, "number": 0.0, "text": ""}, **more)
    assert R.construct_json({"param": "grid", "kind": "tree", "nodes": [
        node("dict", 1), node("str", text="C"), node("list", 2), node("float", number=0.5), node("int", integer=1)]}) == {"C": [0.5, 1]}
    assert R.value_json("w", "array", {"tuple": [1.0, 2.0, 3.0, 4.0], "cols": 2}) == [[1.0, 2.0], [3.0, 4.0]]


def test_the_arm_of_the_rules_calls():
    cdf = call("stats.norm.cdf", {}, "x", R.tensor_of(array("x", "F32", [1], [0.0]), ["F32"]))
    rows = R.arm_rows({"stats": [R.forward_lane("stats.norm-1", [cdf], "a"), R.backward_lane("stats.norm-1", [cdf], "a")]})
    assert [r.split("\t")[0] for r in rows] == ["residency-stats", "residency-rule-calls"]
    assert rows[1].split("\t")[4] == "core:identity.residency.backward.stats.norm-1" and (ROOT / "src" / R.RULE_ARM[1]).is_file()
    assert rows[1] in (ROOT / R.ARMS).read_text(encoding="utf-8").split("\n")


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
