# SPDX-License-Identifier: Apache-2.0
"""tools/ops/opt_in_units.py (lane w955, 2026-12-26): the unit map's "opt_in" entry, and which parsed tests ask for an
opt-in unit's code. No build, no core; pure functions and reads of the committed map, manifest and test files.

    python3 -m pytest -q tools/tests/test_opt_in_units.py
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import opt_in_units as O  # noqa: E402

ENTRY = {"seam": "x/seam_o.mojo", "param": "fmt", "value": "small"}


def _map(*entries, overlay=("x/seam_o.mojo", "x/seam_p.mojo")):
    units = [{"unit": "a", "families": [1]}]
    units += [{"unit": "o%s" % "abc"[k], "families": [], "opt_in": e} for k, e in enumerate(entries)]
    return {"front": {"overlay": {s: "split/front/" + s for s in overlay}}, "units": units}


def test_the_entries_of_a_map_and_the_edges_they_cut():
    assert O.entries(_map()) == [] and O.edges(_map()) == set()
    m = _map(ENTRY, dict(ENTRY, seam="x/seam_p.mojo", value="tiny"))
    assert O.entries(m) == [("oa", "x/seam_o.mojo", "fmt", "small"), ("ob", "x/seam_p.mojo", "fmt", "tiny")]
    assert O.edges(m) == {("x/seam_o.mojo", "oa"), ("x/seam_p.mojo", "ob")}
    assert O.entries({"units": [{"unit": "a"}]}) == []   # a map with no front and no entry


@pytest.mark.parametrize("entry", [
    {"seam": "x/seam_o.mojo", "param": "fmt"}, dict(ENTRY, value=""), dict(ENTRY, value=1), dict(ENTRY, more="x"),
    ["x/seam_o.mojo", "fmt", "small"], {}])
def test_a_malformed_entry_is_refused_by_the_units_name(entry):
    with pytest.raises(O.OptInError, match="unit oa: opt_in is"):
        O.entries(_map(entry))


def test_an_unknown_seam_and_two_units_on_one_value_are_refused():
    with pytest.raises(O.OptInError, match="x/gone.mojo, which is no key of front.overlay"):
        O.entries(_map(dict(ENTRY, seam="x/gone.mojo")))
    with pytest.raises(O.OptInError, match="units oa and ob: both opt_in on fmt='small'"):
        O.entries(_map(ENTRY, dict(ENTRY, seam="x/seam_p.mojo")))


def test_a_unit_of_several_values_is_so_many_entries_of_the_one_unit():
    """lane w970: {"seam", "param", "values"}: one (unit, seam, param, value) a value, in the list's order; one edge."""
    several = {"seam": "x/seam_o.mojo", "param": "fmt", "values": ["small", "tiny"]}
    m = _map(several)
    assert O.entries(m) == [("oa", "x/seam_o.mojo", "fmt", "small"), ("oa", "x/seam_o.mojo", "fmt", "tiny")]
    assert O.edges(m) == {("x/seam_o.mojo", "oa")}
    # another unit may not take one of the values, in either form
    with pytest.raises(O.OptInError, match="units oa and ob: both opt_in on fmt='tiny'"):
        O.entries(_map(several, dict(ENTRY, seam="x/seam_p.mojo", value="tiny")))
    # a test that gives either value asks for the unit, once, and a test that gives both is still one unit's
    opt_in = O.entries(_map(several, dict(ENTRY, seam="x/seam_p.mojo", value="huge")))
    assert O.units_asked(opt_in, {"construct": {"fmt": "tiny"}}) == ["oa"]
    both = {"cases": [{"construct": {"fmt": "small"}}, {"construct": {"fmt": "tiny"}}]}
    assert O.units_asked(opt_in, both) == ["oa"]
    assert O.units_asked(opt_in, {"cases": [{"construct": {"fmt": "tiny"}}, {"construct": {"fmt": "huge"}}]}) == [
        "oa", "ob"]
    assert O.units_asked(opt_in, {"construct": {"fmt": "large"}}) == []
    fmt = {"name": "fmt", "default": "large", "choices": ["large", "small", "tiny"]}
    assert O.param_problems(m, [{"name": "M", "params": [fmt]}]) == []
    assert O.param_problems(m, [{"name": "M", "params": [dict(fmt, choices=["large", "small"])]}]) == [
        "unit oa: no estimator's fmt takes the value 'tiny'"]
    assert O.param_problems(m, [{"name": "M", "params": [{"name": "n"}]}]) == [
        "unit oa: no estimator takes its opt_in parameter fmt"]


@pytest.mark.parametrize("entry", [
    {"seam": "x/seam_o.mojo", "param": "fmt", "values": []}, {"seam": "x/seam_o.mojo", "param": "fmt", "values": "small"},
    {"seam": "x/seam_o.mojo", "param": "fmt", "values": ["small", "small"]},
    {"seam": "x/seam_o.mojo", "param": "fmt", "values": ["small", ""]},
    {"seam": "x/seam_o.mojo", "param": "fmt", "values": ["small", 2]},
    {"seam": "x/seam_o.mojo", "param": "fmt", "value": "small", "values": ["tiny"]}])
def test_a_malformed_set_of_values_is_refused_by_the_units_name(entry):
    with pytest.raises(O.OptInError, match="unit oa: opt_in is"):
        O.entries(_map(entry))


def test_of_repo_reads_the_checkouts_map_and_a_tree_without_one_has_none(tmp_path):
    assert O.of_repo(tmp_path) == []
    (tmp_path / "tools" / "ops").mkdir(parents=True)
    (tmp_path / "tools" / "ops" / "capi_units.json").write_text(json.dumps(_map(ENTRY)))
    assert O.of_repo(tmp_path) == [("oa", "x/seam_o.mojo", "fmt", "small")]


def _node(kind, text="", count=0):
    return {"kind": kind, "count": count, "integer": 0, "number": 0.0, "text": text}


@pytest.mark.parametrize("source", [
    {"construct": [{"param": "fmt", "kind": "str", "value": "small"}]},                 # a checked construct value
    {"construct": {"fmt": "small"}},                                                       # a schema file's form
    {"makes": [{"estimator": "M", "construct": [{"param": "fmt", "kind": "str", "value": "small", "cols": 0}]}]},
    {"calls": [{"method": "set_params", "values": [{"key": "fmt", "kind": "str", "text": "small"}]}]},
    {"calls": [{"make": "M", "keywords": {"fmt": "small"}}]},
    {"grid": [{"dict": 0, "key": "m__fmt", "values": [{"param": "m__fmt", "kind": "str", "value": "large"},
                                                      {"param": "m__fmt", "kind": "str", "value": "small"}]}]},
    {"construct": [{"param": "params", "kind": "dict", "value": {"pipe__m__fmt": "small"}}]},
    {"values": [{"key": "params", "kind": "tree", "value": [["fmt", "small"], ["n", 3]]}]},
    {"values": [{"key": "arguments", "kind": "str", "text": "{\"n\": 1, \"params\": {\"fmt\": \"small\"}}"}]},  # a JSON text
    {"cases": [{"estimator_cases": [{"construct": [{"param": "estimator", "value": {"make": "M", "construct": [
        {"param": "fmt", "value": "small"}]}}]}]}]},
    {"values": [{"key": "arguments", "kind": "str", "text": "\n {\"fmt\": \"small\"}"}]},   # the JSON after white space
    # the forms the case file writes a dict and a nested value in (conformance_cases.py _dict, _tree)
    {"values": [{"key": "params", "kind": "dict", "dict_keys": ["n", "m__fmt"], "dict_numbers": [1.0, "nan"],
                 "dict_texts": ["", "small"], "numeric_keys": False}]},
    {"construct": [{"param": "param_grid", "kind": "tree", "nodes": [
        _node("dict", count=2), _node("str", "n"), _node("int"),
        _node("str", "fmt"), _node("list", count=2), _node("str", "large"), _node("str", "small")]}]},
])
def test_a_test_that_gives_the_parameter_its_value_asks(source):
    assert O.asks(source, "fmt", "small")


@pytest.mark.parametrize("source", [
    None, {}, [], "fmt small",
    {"note": "as fmt='small', here with fmt='large'", "construct": [{"param": "fmt", "value": "large"}]},
    {"construct": [{"param": "size", "kind": "str", "value": "small"}]},                    # another parameter's value
    {"construct": [{"param": "size", "value": "small"}, {"param": "fmt", "value": "large"}]},
    {"construct": {"size": "small", "fmt": "large"}},
    {"construct": [{"param": "fmt", "value": "smaller"}, {"param": "xfmt", "value": "small"}]},   # whole words only
    {"params": ["fmt"], "expect_refusal": "fmt must be one of ['large', 'small']"},
    {"calls": [{"method": "fit", "refusal": [{"match": "contains", "text": "fmt must be 'large' or 'small'"}]}],
     "construct": [{"param": "fmt", "value": "medium"}]},                                  # refused at admission
    {"arrays": [{"key": "X", "data": [1, 2.5, None, True]}]},
    {"values": [{"key": "arguments", "kind": "str", "text": "{\"fmt\": \"large\", \"size\": \"small\"}"}]},
    {"values": [{"key": "text", "kind": "str", "text": "[fmt] small, no JSON"}]},
    {"values": [{"key": "params", "kind": "dict", "dict_keys": ["size", "fmt"], "dict_numbers": ["nan", "nan"],
                 "dict_texts": ["small", "large"], "numeric_keys": False}]},
    {"construct": [{"param": "param_grid", "kind": "tree", "nodes": [    # another entry's value, after the parameter's
        _node("dict", count=2), _node("str", "fmt"), _node("list", count=1), _node("str", "large"),
        _node("str", "size"), _node("str", "small")]}]},
])
def test_a_test_that_only_mentions_the_words_does_not_ask(source):
    assert not O.asks(source, "fmt", "small")


def test_the_opted_value_is_one_the_parameter_takes_and_never_its_default():
    m = _map(ENTRY)
    fmt = {"name": "fmt", "default": "large", "choices": ["large", "small"]}
    assert O.param_problems(m, [{"name": "M", "params": [fmt]}]) == []
    assert O.param_problems(m, [{"name": "M", "params": [{"name": "fmt", "default": "large"}]}]) == []
    assert O.param_problems(m, [{"name": "M", "params": [dict(fmt, default="small")]}]) == [
        "unit oa: M's default of fmt is the opted value 'small'"]
    other = {"name": "S", "params": [dict(fmt, choices=["large", "Small"])]}
    assert O.param_problems(m, [other]) == ["unit oa: no estimator's fmt takes the value 'small'"]
    assert O.param_problems(m, [other, {"name": "M", "params": [fmt]}]) == []   # another estimator's same-named one
    assert O.param_problems(m, [{"name": "M", "params": [{"name": "n"}]}, {"name": "S"}]) == [
        "unit oa: no estimator takes its opt_in parameter fmt"]
    assert O.param_problems(_map(), []) == []


TABLE = '''
def operand_format(word: Int) -> OperandFormat:
    if word == 0:
        return OperandFormat("plain", 0, UNIT_NONE, KIND_A, KIND_A)
    if word == 1:
        return OperandFormat("small", 1, UNIT_REDUCED, KIND_B, KIND_C)
    if word == 2:
        return OperandFormat("tiny", 2, UNIT_REDUCED, KIND_D, KIND_D)
    if word == 3:
        return OperandFormat("wide", 3, UNIT_DOUBLES, KIND_E, KIND_E)
    return OperandFormat("", -1, UNIT_NONE, KIND_A, KIND_A)
'''


def test_a_unit_whose_values_are_the_rows_of_a_table(tmp_path):
    """lane w972: {"seam", "param", "values_of": {"table", "unit"}}: the spellings of the table's rows that name the
    unit, in the file's order; two units may read one table, each its own rows."""
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "formats.mojo").write_text(TABLE)
    assert O.table_values(tmp_path / "x" / "formats.mojo", "UNIT_REDUCED") == ["small", "tiny"]
    assert O.table_values(tmp_path / "x" / "formats.mojo", "UNIT_DOUBLES") == ["wide"]
    rows = {"seam": "x/seam_o.mojo", "param": "fmt", "values_of": {"table": "x/formats.mojo", "unit": "UNIT_REDUCED"}}
    wide = {"seam": "x/seam_o.mojo", "param": "fmt", "values_of": {"table": "x/formats.mojo", "unit": "UNIT_DOUBLES"}}
    m = _map(rows, wide)
    assert O.entries(m, tmp_path) == [("oa", "x/seam_o.mojo", "fmt", "small"), ("oa", "x/seam_o.mojo", "fmt", "tiny"),
                                      ("ob", "x/seam_o.mojo", "fmt", "wide")]
    # a unit the table does not name, a table that is not there and a malformed entry are refused by the unit's name
    with pytest.raises(O.OptInError, match="unit oa: the table .* has no row of the unit UNIT_GONE"):
        O.entries(_map(dict(rows, values_of={"table": "x/formats.mojo", "unit": "UNIT_GONE"})), tmp_path)
    with pytest.raises(O.OptInError, match="unit oa: the table .* does not read"):
        O.entries(_map(dict(rows, values_of={"table": "x/gone.mojo", "unit": "UNIT_REDUCED"})), tmp_path)
    with pytest.raises(O.OptInError, match="unit oa: opt_in is"):
        O.entries(_map(dict(rows, values_of={"table": "x/formats.mojo"})), tmp_path)
    with pytest.raises(O.OptInError, match="unit oa: opt_in is"):
        O.entries(_map(dict(rows, values=["small"])), tmp_path)   # two forms at once
    # two units on one row's value, across the forms
    with pytest.raises(O.OptInError, match="units oa and ob: both opt_in on fmt='tiny'"):
        O.entries(_map(rows, dict(ENTRY, seam="x/seam_p.mojo", value="tiny")), tmp_path)
    # a spelling given to two rows
    (tmp_path / "x" / "twice.mojo").write_text(TABLE.replace('"tiny"', '"small"'))
    with pytest.raises(O.OptInError, match="gives one spelling to two rows"):
        O.table_values(tmp_path / "x" / "twice.mojo", "UNIT_REDUCED")


def _table(tmp_path, text):
    path = tmp_path / "formats.mojo"
    path.write_text(text)
    return path


def test_a_tables_rows_are_read_through_comments_docstrings_and_line_breaks(tmp_path):
    written = TABLE.replace(
        'return OperandFormat("tiny", 2, UNIT_REDUCED, KIND_D, KIND_D)',
        '# return OperandFormat("old", 2, UNIT_REDUCED, KIND_D, KIND_D)\n'
        '        return OperandFormat(\n            "tiny",  # the spelling, "quoted" (and a bracket\n'
        '            2, UNIT_REDUCED,\n            KIND_D, KIND_D)')
    assert written != TABLE
    written = ('"""A row is OperandFormat("<spelling>", <word>, ...), one a format; it\'s read by a tool."""\n'
               'struct OperandFormat(Copyable):\n    var spelling: StaticString  # "#" starts no comment here\n') + written
    path = _table(tmp_path, written)
    assert O.table_values(path, "UNIT_REDUCED") == ["small", "tiny"]
    assert O.table_values(path, "UNIT_DOUBLES") == ["wide"]


@pytest.mark.parametrize("old, new, said", [
    ('"tiny"', "TINY_NAME", "a row that does not read"),               # a spelling that is no literal
    ('"tiny", 2,', '"tiny", TINY_WORD,', "a row that does not read"),  # a word that is no literal
    ('2, UNIT_REDUCED', '2, unit_of(2)', "a row that does not read"),  # a unit that is no name
    ('"tiny", 2,', '"tiny", 4,', "words are 0, 1, 2"),                  # a gap
    ('"tiny", 2,', '"", 2,', "words are 0, 1, 2"),                      # a row with no spelling
])
def test_a_row_the_reader_cannot_read_is_refused_and_never_passed_over(tmp_path, old, new, said):
    written = TABLE.replace(old, new)
    assert written != TABLE
    with pytest.raises(O.OptInError, match=said):
        O.table_values(_table(tmp_path, written), "UNIT_REDUCED")


CALL ={"seam": "x/seam_p.mojo", "method": "load", "arrays": "pairs"}


def test_an_entry_of_a_call_is_read_beside_one_of_a_parameter():
    m = _map(ENTRY, CALL)
    assert O.entries(m) == [("oa", "x/seam_o.mojo", "fmt", "small"), ("ob", "x/seam_p.mojo", "load()", "pairs")]
    assert O.edges(m) == {("x/seam_o.mojo", "oa"), ("x/seam_p.mojo", "ob")}
    for wrong in (dict(CALL, arrays="one"), dict(CALL, method=""), {"seam": "x/seam_p.mojo", "method": "load"},
                  dict(CALL, value="small")):
        with pytest.raises(O.OptInError, match="unit oa: opt_in is"):
            O.entries(_map(wrong))
    with pytest.raises(O.OptInError, match=r"units oa and ob: both opt_in on load\(\)='pairs'"):
        O.entries(_map(CALL, dict(CALL, seam="x/seam_o.mojo")))
    assert O.param_problems(_map(CALL), [{"name": "M", "methods": [{"name": "load"}]}]) == []
    assert O.param_problems(_map(CALL), [{"name": "M", "methods": [{"name": "fit"}]}, {"name": "S"}]) == [
        "unit oa: no estimator has its opt_in method load"]


def _load(*keys, method="load"):
    return {"method": method, "named_arrays": True, "arrays": [{"key": k, "dtype": "U8", "data": [0]} for k in keys]}


def test_a_call_given_one_tensor_as_codes_and_scales_asks_and_no_other_does():
    ask = {"calls": [{"method": "fit"}, _load("embed", "head", "head")]}
    assert O.asks(ask, "load()", "pairs")
    assert O.asks({"cases": [{"steps": [ask]}]}, "load()", "pairs")
    assert O.asks({"values": [{"key": "arguments", "kind": "str", "text": json.dumps(ask)}]}, "load()", "pairs")
    for source in (None, {}, "load head head", {"calls": [_load("embed", "head")]},                # each tensor once
                   {"calls": [_load("embed"), _load("embed")]},                                     # two loads of one tensor
                   {"calls": [_load("X", "X", method="score")]},                                     # another method's arrays
                   {"note": "load of head as (codes, scales)", "calls": [{"method": "load", "arrays": []}]},
                   {"calls": [{"method": "load", "arrays": [{"ref": "$0.*"}, {"ref": "$1.*"}]}]}):    # arrays without a name
        assert not O.asks(source, "load()", "pairs"), source


def test_the_real_entry_and_the_real_tests_of_packed_tensors():
    m = json.loads((ROOT / "tools/ops/capi_units.json").read_text())
    entry = ("lmunpack", "training/seam_mx_unpack.mojo", "load_parameters()", "pairs")
    assert entry in O.entries(m)
    lanes = json.loads((ROOT / "src/core/schema/verify_lanes.d/byte_lm_packed_w965.json").read_text())["lanes"]
    # the third, the same model given as its float32 values, unpacks nothing
    assert {x["lane"]: O.asks(x, *entry[2:]) for x in lanes} == {
        "identity.w965.byte-lm-fp8-logits": True, "identity.w965.byte-lm-fp4-logits": True,
        "identity.w965.byte-lm-flat-parameters": False, "identity.w965.byte-lm-e5m2-parameters": True}
    # the manifest's language model has the method, and the schema's own test of the trainer gives no pair
    manifest = json.loads((ROOT / "src/capi/mojolearn_api.json").read_text())
    assert O.param_problems(m, manifest["estimators"]) == []
    assert not O.asks(json.loads((ROOT / "src/core/schema/lm_byte.json").read_text()), *entry[2:])


def test_the_real_entry_and_the_real_tests_of_operand_format():
    m = json.loads((ROOT / "tools/ops/capi_units.json").read_text())
    # lane w970: the one unit serves every reduced operand format, each a value of the entry; lane w972: the values are
    # the rows of the formats' one table (src/core/operand_formats.mojo), and 'float64' is the binary64 unit's
    assert [e for e in O.entries(m) if e[0] == "operandsnn"] == [
        ("operandsnn", "sequence/seam_operand_model.mojo", "operand_format", value)
        for value in ("fp8", "bfloat16", "float16", "fp4", "int8", "int15", "int4", "mxfp8", "mxfp4")]
    assert [e for e in O.entries(m) if e[0] == "doublesnn"] == [
        ("doublesnn", "sequence/seam_operand_model.mojo", "operand_format", "float64")]
    assert O.table_values(ROOT / "src/core/operand_formats.mojo", "OPERAND_UNIT_NONE") == ["float32"]
    wide = json.loads((ROOT / "src/core/schema/verify_lanes.d/mlp_w972.json").read_text())["lanes"]
    assert wide and all(O.units_asked(O.entries(m), lane) == ["doublesnn"] for lane in wide)
    formats = json.loads((ROOT / "src/core/schema/verify_lanes.d/mlp_w970.json").read_text())["lanes"]
    assert formats and all(len(O.units_asked(O.entries(m), lane)) == 1 for lane in formats)
    manifest = json.loads((ROOT / "src/capi/mojolearn_api.json").read_text())
    assert O.param_problems(m, manifest["estimators"]) == []
    lanes = json.loads((ROOT / "src/core/schema/verify_lanes.d/mlp_w951.json").read_text())["lanes"]
    assert lanes and all(O.asks(lane, "operand_format", "fp8") for lane in lanes)
    cases = json.loads((ROOT / "src/capi/tests/member_cases_w951.json").read_text())["cases"]
    asking = {c["name"] for c in cases if O.asks(c, "operand_format", "fp8")}
    # the float32 default case and the refusals of other words name the parameter and mention 'fp8': they do not ask
    assert asking == {"mlp_fp8_rounding_by_hand", "mlp_fp8_classifier_zero_inputs"}
