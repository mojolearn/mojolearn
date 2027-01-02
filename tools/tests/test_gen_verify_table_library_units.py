# SPDX-License-Identifier: Apache-2.0
"""audit w60a-verify-units (2026-12-13): THE LIBRARY'S UNITS IN THE VERIFY INDEX (tools/ops/gen_verify_table.py
`library_units`, the index's "library" entry, read by core/core_verify.mojo `_unit_tables`): a verify `units`
selection may name any unit of tools/ops/capi_units.json; one with no verify table (a stack unit) selects no lane, a
name that is no unit is refused. Lane w591 (2026-12-21): the index is a data file beside the packaged models
(python_capi/mojolearn_capi/models/verify_index.rows, tools/ops/verify_data.py). Pure reads of the committed files;
no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_table_library_units.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
UNITS = OPS / "capi_units.json"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VD = _load("verify_data")


def test_library_units_are_the_map_in_its_order():
    table = _load("gen_verify_table")
    doc = json.loads(UNITS.read_text())
    assert table.library_units() == [u["unit"] for u in doc["units"]]


def test_the_committed_index_holds_the_library_units():
    table = _load("gen_verify_table")
    assert VD.index()["library"] == table.library_units()


def test_every_verify_table_is_a_library_unit_and_stack_units_have_none():
    doc = json.loads(UNITS.read_text())
    ix = VD.index()
    tables, library = ix["tables"], ix["library"]
    assert set(tables) <= set(library)
    stack = [u["unit"] for u in doc["units"]
             if not u.get("families") and not u.get("function_rows") and not u.get("opt_in")]
    assert stack, "the map holds no stack unit"
    for u in stack:
        assert u in library and u not in tables, u


# ---- lane w955 (2026-12-26): THE OPT-IN UNITS (tools/ops/opt_in_units.py) and the functions of a file's shared entry

def _placed(table, lanes, manifest=None):
    """{lane name: its unit} by `verify_units` over the checkout's map."""
    manifest = manifest or json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())
    names = table.verify_units(manifest, lanes)
    return {lane["name"]: names[lane["table"]] for lane in lanes}


def _mlp(name, construct, **more):
    return dict({"name": name, "kind": 0, "estimator": "MLPRegressor",
                 "src": {"estimator": "MLPRegressor", "construct": construct}}, **more)


def test_a_test_that_asks_for_an_opt_in_unit_lies_in_its_table_and_a_mention_does_not_move_one():
    table = _load("gen_verify_table")
    fp8 = [{"param": "operand_format", "kind": "str", "value": "fp8"}]
    lanes = [
        _mlp("plain", []),
        _mlp("asks", fp8),
        _mlp("float32", [{"param": "operand_format", "kind": "str", "value": "float32"}]),
        _mlp("mentions", [{"param": "alpha", "kind": "float", "value": 0.0}]),
        # a search over the value, and a function's lane that makes such a model: the opt-in unit's too
        {"name": "search", "kind": 0, "estimator": "GridSearchCV", "src": {"grid": [
            {"dict": 0, "key": "operand_format", "values": [{"param": "operand_format", "kind": "str", "value": "fp8"}]}]}},
        {"name": "fn", "kind": 1, "function": "linalg.to_fp8", "src": {"verify": {"makes": [
            {"estimator": "MLPRegressor", "construct": fp8}]}}},
        {"name": "no source", "kind": 0, "estimator": "MLPRegressor"}]
    lanes[3]["src"]["note"] = "the network of the operand_format='fp8' test, in float32"
    placed = _placed(table, lanes)
    assert {n for n, u in placed.items() if u == "operandsnn"} == {"asks", "search", "fn"}
    assert {placed[n] for n in ("plain", "float32", "mentions", "no source")} == {"nnmodels"}
    # a lane's number in its table counts that table's lanes only; its family stays its estimator's
    assert [lane["at"] for lane in lanes] == [0, 0, 1, 2, 1, 2, 3]
    assert lanes[1]["family"] == lanes[0]["family"] >= 0 and lanes[5]["family"] == -1


def test_a_language_model_given_packed_tensors_lies_in_the_table_of_the_unit_that_unpacks_them():
    """lane w969: unit lmunpack, by the call that gives a tensor as codes and scales; every other test of a language model
    stays its own unit's, so an edit of the formats does not record it again."""
    table = _load("gen_verify_table")

    def lm(name, *keys):
        return {"name": name, "kind": 0, "estimator": "LanguageModelTrainer", "src": {"estimator": "LanguageModelTrainer", "calls": [
            {"method": "load_parameters", "arrays": [{"key": k, "dtype": "U8", "data": [0]} for k in keys]}] if keys else []}}
    placed = _placed(table, [lm("fits"), lm("float32", "embed", "head"), lm("packed", "embed", "embed", "head")])
    assert placed == {"fits": "lmbyte", "float32": "lmbyte", "packed": "lmunpack"}


def test_a_wrong_opt_in_entry_refuses_the_table(tmp_path, monkeypatch):
    table = _load("gen_verify_table")
    doc = json.loads(UNITS.read_text())
    manifest = json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())
    entry = next(u for u in doc["units"] if u["unit"] == "operandsnn")["opt_in"]

    def refused(edit, match):
        wrong = json.loads(json.dumps(doc))
        edit(wrong)
        (tmp_path / "units.json").write_text(json.dumps(wrong))
        monkeypatch.setattr(table, "UNITS", tmp_path / "units.json")
        with pytest.raises(table.TableError, match=match):
            table.verify_units(manifest, [_mlp("both", [{"param": "operand_format", "value": "fp8"},
                                                        {"param": "solver", "value": "sgd"}])])

    def put(unit, value):
        def edit(m):
            next(u for u in m["units"] if u["unit"] == unit)["opt_in"] = value
        return edit
    refused(put("operandsnn", dict(entry, seam="sequence/gone.mojo")), "no key of front.overlay")
    # (lane w972: the entry's values are the rows of the formats' table that name its unit; the rows of no unit are
    # the default 'float32')
    refused(put("operandsnn", dict(entry, values_of=dict(entry["values_of"], unit="OPERAND_UNIT_NONE"))),
            "default of operand_format is the opted value")
    refused(put("operandsnn", dict(entry, param="nosuch")), "no estimator takes its opt_in parameter nosuch")
    refused(put("nnseq", {"seam": entry["seam"], "param": "solver", "values": ["sgd"]}),
            "a test asks for one opt-in unit")


def test_a_lane_that_asks_for_two_values_of_one_unit_lies_in_its_table():
    table = _load("gen_verify_table")
    placed = _placed(table, [{"name": "two formats", "kind": 0, "estimator": "MLPRegressor", "src": {"cases": [
        {"construct": [{"param": "operand_format", "kind": "str", "value": value}]} for value in ("int8", "fp4")]}}])
    assert placed == {"two formats": "operandsnn"}


def test_a_function_whose_entry_table_its_file_states_once_is_its_units_not_the_fallbacks():
    table = _load("gen_verify_table")
    # linalg_fp8.json states the entry under "shared", stats_rdist_fit.json is a row of a template
    paths = {"linalg.matmul_fp8": "operands", "linalg.to_mxfp8": "operands", "stats.rdist.fit": "statfit"}
    placed = _placed(table, [{"name": p, "kind": 1, "function": p, "src": {}} for p in paths])
    assert placed == paths
    assert table.schema_functions()["linalg.matmul_fp8"]["entry"]["table"] == "mojolearn.fp8.functions.v1"


def _session(name, *calls, **src):
    return {"name": name, "kind": 0, "estimator": "Session", "src": dict({"estimator": "Session", "calls": [
        {"method": "function", "values": [{"key": "function", "kind": "str", "text": c},
                                          {"key": "arguments", "kind": "str", "text": "{\"x\": {\"@input\": 0}}"}]}
        for c in calls]}, **src)}


def test_a_session_test_of_a_marked_units_functions_alone_lies_in_its_table():
    table = _load("gen_verify_table")
    # unit operands is marked "session_tests" in the map; the units of the other functions are not
    placed = _placed(table, [
        _session("fp8 alone", "linalg.to_mxfp8", "linalg.from_mxfp8"),
        _session("fp8 and another", "linalg.to_mxfp8", "linalg.matmul"),
        _session("unmarked", "stats.rdist.fit"),
        _session("none"),
        _session("a note", note="linalg.to_mxfp8 is not called here"),
        {"name": "fn", "kind": 1, "function": "linalg.matmul", "src": {"note": "linalg.to_mxfp8"}}])
    # (linalg.matmul: unit linalgfn routes the linalg table since lane w981 cut it out of decomposition, 2026-12-28)
    assert placed == {"fp8 alone": "operands", "fp8 and another": "nnsession", "unmarked": "nnsession",
                      "none": "nnsession", "a note": "nnsession", "fn": "linalgfn"}


def test_session_tests_is_true_on_a_unit_with_function_rows(tmp_path, monkeypatch):
    table = _load("gen_verify_table")
    manifest = json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())
    for unit, value in (("operands", "yes"), ("operandsnn", True)):
        doc = json.loads(UNITS.read_text())
        next(u for u in doc["units"] if u["unit"] == unit)["session_tests"] = value
        (tmp_path / "units.json").write_text(json.dumps(doc))
        monkeypatch.setattr(table, "UNITS", tmp_path / "units.json")
        with pytest.raises(table.TableError, match="unit %s: session_tests is true, on a unit with function rows" % unit):
            table.verify_units(manifest, [])


def test_every_function_of_the_manifest_lies_in_the_unit_that_routes_its_table():
    # tools/ops/capi_split.py `_function_units` reads the generated function table, this generator the schema files:
    # one answer, but for the front's own functions, which no unit routes (their tests lie in the fallback's table)
    table, split = _load("gen_verify_table"), _load("capi_split")
    units = split._function_units(split.load_map())
    placed = _placed(table, [{"name": p, "kind": 1, "function": p, "src": {}} for p in units])
    assert None not in units.values() and len(units) > 1000
    assert {p: (u, units[p]) for p, u in placed.items() if u != units[p]} == {}


def test_the_committed_tables_hold_the_fp8_tests_apart_from_the_float32_ones():
    # the committed data files (python3 tools/ops/gen_verify_table.py writes them)
    names = {lane["lane"] for lane in json.loads(
        (ROOT / "src/core/schema/verify_lanes.d/mlp_w951.json").read_text())["lanes"]}
    per = VD.unit_lanes()
    assert names <= set(per["operandsnn"])
    assert not [u for u, lanes in per.items() if u != "operandsnn" and names & set(lanes)]
    # they run again when their estimators' unit changes: the class reach names both (capi_split.py _reached_units)
    assert {"MLPRegressor", "MLPClassifier"} <= set(VD.table("operandsnn")["reach"])
    assert (ROOT / "src/core/verify_references/operandsnn.json").is_file()
    # the FP8 functions' tests, a session's calls of them included, are unit operands's: no other table names one, and
    # the session's own unit is in its reach
    named = {"linalg." + f for f in ("matmul_fp8", "to_fp8", "from_fp8", "to_mxfp8", "from_mxfp8", "to_mxfp4", "from_mxfp4")}
    assert {"identity.w946.mx-round-trip-chain", "identity.w946.mx-round-trip-transfers"} <= set(per["operands"])
    assert [u for u in per if named & set(VD.table(u)["reach"])] == ["operands"]
    assert "Session" in VD.table("operands")["reach"]


def test_a_map_of_more_than_ninety_nine_units_places_its_lanes_and_one_past_the_digits_is_refused(tmp_path, monkeypatch):
    # lane w1454: the wave's hundredth unit with a table stopped the generation (two digits a lane's table)
    table = _load("gen_verify_table")
    family = table.member_schema().family_of("KMEANS")
    manifest = {"estimators": [{"name": "KMeans", "family": "KMEANS", "params": []}]}

    def units(n):
        # families no estimator has on every unit but the last, which holds KMeans's
        names = ["u" + "".join(chr(97 + k // 26 ** p % 26) for p in (2, 1, 0)) for k in range(n)]
        doc = {"units": [{"unit": u, "families": [100000 + k if k < n - 1 else family]} for k, u in enumerate(names)]}
        (tmp_path / "units.json").write_text(json.dumps(doc))
        monkeypatch.setattr(table, "UNITS", tmp_path / "units.json")
        return names

    names = units(1001)
    lanes = [{"name": n, "kind": 0, "estimator": "KMeans", "src": {"estimator": "KMeans"}} for n in ("first", "second")]
    assert table.verify_units(manifest, lanes) == names
    assert [(lane["table"], lane["at"]) for lane in lanes] == [(1000, 0), (1000, 1)]
    assert [VD.place_word(lane["table"], lane["at"]) for lane in lanes] == ["100000000", "100000001"]
    units(10 ** VD.TABLE_DIGITS + 1)
    with pytest.raises(table.TableError, match="10001 verify tables: the index holds 4 digits of a lane's table"):
        table.verify_units(manifest, lanes)


def test_a_table_of_no_library_unit_is_refused():
    table = _load("gen_verify_table")
    with pytest.raises(table.TableError, match="of no unit of tools/ops/capi_units.json"):
        table.index_data(None, [], None, None, ["nosuchunit"], None, {}, 0, [])
