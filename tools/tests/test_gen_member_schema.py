# SPDX-License-Identifier: Apache-2.0
"""Table-driven self-tests of the schema generator and the adapter templates (lane SCHEMA-GEN; spec
docs/plans/SCHEMA_READER_SPEC.md). One tiny estimator or parameter per capability, checked against the problems
rule zero reports or the text the generator emits. No build, no binding, no core: pure functions of their inputs,
plus one test that loads the repository's own core/schema/*.json (the deciding one: every file obeys rule zero).

    python3 -m pytest -q tools/tests/test_gen_member_schema.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))

_spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


class NamedTexts(gen.Texts):
    """The text pool, but each emitted reference written as the text's logical name (`const_name`) instead of its
    pool entry `_T<n>`, so an assertion reads WHICH text a field holds (lane schema-compact). The pool itself, its
    slots and its proof are `gen.Texts`' (test_text_pool_* below test the real references)."""

    def add(self, name, text):
        super().add(name, text)
        return "String(%s)" % name

    def kind(self, name, text, param, owner):
        super().kind(name, text, param, owner)
        return name

# (adapters4: offer.py's shim is deleted; its rules are plan.py's, read here under the old module name)
from adapter_templates import mojo_template, r_template  # noqa: E402
from adapter_templates import plan as offer  # noqa: E402

NONE5 = ["", "", "", "", ""]


def param(name="a", **kw):
    p = {"name": name, "type": "number", "default": 0.0, "stage": "fit", "value": "float", "doc": "A.",
         "kind_texts": list(NONE5)}
    p.update(kw)
    return p


def est(params, **kw):
    e = {"name": "T", "kind": 0, "role": "transformer", "words": 8, "doc": "T.",
         "signature": [p["name"] for p in params], "params": params, "methods": [], "attributes": [], "_conds": []}
    e.update(kw)
    return e


def problems(e):
    del gen._PROBLEMS[:]
    for j, p in enumerate(e["params"]):
        gen.check_param(e, p, j, "T " + p["name"], {"method": None, "params": e["params"], "pending": False})
    return list(gen._PROBLEMS)


def emitted(e, j=0, hooks=()):
    lines = []
    gen.mojo_param(lines, e["params"][j], "p%d" % j, e, j, NamedTexts(), "e.params", list(hooks))
    return "\n".join(lines)


# ---- lane w732: "same_params_add" (NuSVC's nu beside SVC's params) and the phrases of a TEXT attribute

def copied(**kw):
    """The params' (name, default) of a class B over class A's params (a, b), and the problems recorded."""
    b = {"name": "B", "same_params_as": "A"}
    b.update(kw)
    doc = {"estimators": [{"name": "A", "params": [param("a"), param("b")]}, b]}
    del gen._PROBLEMS[:]
    gen.expand_copies(doc, Path("t.json"))
    assert [p["name"] for p in doc["estimators"][0]["params"]] == ["a", "b"]  # A keeps its own list
    return [(p["name"], p["default"]) for p in b.get("params", [])], list(gen._PROBLEMS)


def test_same_params_add_follows_the_copied_params():
    assert copied(same_params_omit=["a"], same_params_add=[param("nu", default=0.5)]) == (
        [("b", 0.0), ("nu", 0.5)], [])
    # a name that was omitted may be given again in the class's own form (NuSVC's class_weight)
    assert copied(same_params_omit=["b"], same_params_add=[param("b", default=2.0)]) == ([("a", 0.0), ("b", 2.0)], [])


@pytest.mark.parametrize("added", [[], {"name": "nu"}, [param("a")], [{"type": "number"}], ["nu"]])
def test_same_params_add_refuses_a_copied_or_malformed_param(added):
    params, found = copied(same_params_add=added)
    assert params == [("a", 0.0), ("b", 0.0)]
    assert len(found) == 1 and "same_params_add lists param objects" in found[0]


def test_same_params_add_needs_copied_params():
    doc = {"estimators": [{"name": "B", "params": [param("a")], "same_params_add": [param("nu")]}]}
    del gen._PROBLEMS[:]
    gen.expand_copies(doc, Path("t.json"))
    assert len(gen._PROBLEMS) == 1 and "same_params_add" in gen._PROBLEMS[0]


TEXT_CLASS = {"T": est([], attributes=[{"name": "model_", "dtype": "text"}, {"name": "n_iter_", "dtype": "I64"}])}


def stated(*entries, **kw):
    del gen._PROBLEMS[:]
    return gen._expect_attributes(dict({"estimator": "T", "expect_attributes": list(entries)}, **kw), "lane t",
                                  TEXT_CLASS), list(gen._PROBLEMS)


def test_expect_attributes_takes_the_phrases_of_a_text_attribute():
    got, found = stated({"of": "n_iter_", "values": [2]}, {"of": "model_", "contains": ["trees 2", "/bf800000"]})
    assert found == []
    assert got == [{"of": "n_iter_", "values": [2.0], "tolerance": 0.0},
                   {"of": "model_", "contains": ["trees 2", "/bf800000"]}]


def test_expect_attributes_takes_a_declared_attribute_the_fit_does_not_have():
    # lane w876: Lars(fit_path=False) has no coef_path_
    assert stated({"of": "n_iter_", "absent": True}) == ([{"of": "n_iter_", "absent": True}], [])
    got, found = stated({"of": "gone_", "absent": True})
    assert got is None and len(found) == 1 and "absent: true" in found[0]


@pytest.mark.parametrize("entry", [
    {"of": "n_iter_", "contains": ["2"]}, {"of": "absent_", "contains": ["2"]}, {"of": "model_", "contains": []},
    {"of": "model_", "contains": "trees 2"}, {"of": "model_", "contains": [""]}, {"of": "model_", "contains": [2]},
    {"of": "model_", "contains": ["trees 2"], "values": [2]}])
def test_expect_attributes_refuses_other_phrase_entries(entry):
    got, found = stated(entry)
    assert got is None and len(found) == 1 and "contains: [phrases]" in found[0]


# ---- rule zero (spec 0.2 - 0.9): every key at every level is allowed, every type and test is known

RULE_ZERO = [
    ("unknown param key", param(bogus=1), "unknown key 'bogus'"),
    ("retired type", param(type="number_none_by"), "unknown type 'number_none_by'"),
    ("unknown stage", param(stage="predict"), "stage 'predict'"),
    ("note is text", param(note={"x": 1}), "note is text"),
    ("falsy_as values", param(falsy_as="zero"), "falsy_as 'zero'"),
    ("low_bits range", param(pack={"word": 1}, low_bits=0), "low_bits is 1 .. 64"),
    ("none_flag_bit needs its word", param(pack={"word": 1}, none_flag_bit=3), "go with none_flag_word"),
    ("unknown pack kind", param(pack={"word_mask32": 1}), "unknown pack kind 'word_mask32'"),
    ("forms only on a union", param(forms=[{"accept": "int"}]), "forms belong to type union"),
    ("union needs forms", param(type="union"), "a union param has \"forms\""),
    ("unknown accept", param(type="union", forms=[{"accept": "tuple"}]), "accept 'tuple'"),
    ("spellings go with spelling", param(type="union", forms=[{"accept": "int", "spellings": {"x": 1}}]),
     "spellings go with accept spelling"),
    ("unknown cond test", param(read_when={"param": "a", "spellings": ["x"]}), "unknown cond test 'spellings'"),
    ("flattened cond", param(read_when={"param": "a", "in": ["x"], "and": {"param": "a", "in": ["y"]}}),
     "a cond is {\"param\": P, <one test>}"),
    ("when is a list", param(when={"if": {"param": "a", "none": True}}), "when is a list"),
    ("refuse_when keys", param(refuse_when=[{"if": {"param": "a", "none": True}, "text": "t", "bogus": 1}]),
     "unknown key 'bogus'"),
    ("array packs matrix words", param(type="array", value="array|None", default=None, pack={"word": 2}),
     "an array param packs matrix_words or aux"),
    ("required has no default", param(required=True, default=1.0), "required is true with \"default\": null"),
    ("default_number values", param(default=None, default_number="huge"), "default_number is"),
    # lane core-audit3: core12's command_default (the coordinator command's port) on a required param, a number or text
    ("command_default needs required", param(default=None, command_default=7777), "command_default is"),
    ("command_default is no bool", param(default=None, required=True, command_default=True), "command_default is"),
]


@pytest.mark.parametrize("what,p,want", RULE_ZERO, ids=[c[0] for c in RULE_ZERO])
def test_rule_zero_refuses(what, p, want):
    found = problems(est([p]))
    assert any(want in x for x in found), found


ACCEPTED = [
    ("plain number", param()),
    ("pack modifiers", param(pack={"word": 3}, default=None, none_flag_word=2, none_flag_value=1.0,
                             kind_texts=["", "", "", "s", ""])),
    ("union default taken by a form (C15)",
     param(type="union", default="auto", value="int|str", pack={"word": 1}, text_read="int",
           kind_texts=["", "", "", gen.TEXT_READ_TEXTS["int"], "no None"],
           forms=[{"accept": "spelling", "spellings": {"auto": -1}}, {"accept": "number"}])),
    ("mode param without kind texts (C28)", param(name="numeric_mode", type="mode", default=None, value="str|None",
                                                  kind_texts=None)),
    ("when entry with words (C10)",
     param(when=[{"if": {"param": "@self", "equals": 1.0}, "words": {"1": 1, "2": 1.0}}], pack={"word": 2})),
    ("refuse_when with a param placeholder (C4)",
     param(refuse_when=[{"if": {"param": "@self", "gt": 0}, "text": "a={param_str:a}"}])),
    ("falsy_as none", param(falsy_as="none", none=-1, default=None, kind_texts=["", "", "", "s", ""])),
    ("array with matrix words (C5)", param(type="array", value="array|None", default=None,
                                           pack={"matrix_words": 8})),
    ("required array (C7)", param(type="array", value="array", default=None, required=True,
                                  pack={"matrix_words": 8})),
]


@pytest.mark.parametrize("what,p", ACCEPTED, ids=[c[0] for c in ACCEPTED])
def test_rule_zero_accepts(what, p):
    if p.get("kind_texts") is None:
        del p["kind_texts"]
    assert problems(est([p])) == []


def test_default_kind_refused_without_a_form():
    p = param(default="x", kind_texts=["", "", "", "refused {repr}", ""])
    assert any("the default's own kind is refused" in x for x in problems(est([p])))


def test_text_read_required_for_int_failure_text():
    p = param(kind_texts=["", "", "", gen.TEXT_READ_TEXTS["int"], ""])
    assert any("\"text_read\": \"int\" is required" in x for x in problems(est([p])))


def test_mode_text_is_c28s():
    p = param(name="numeric_mode", type="mode", default=None, value="str|None", enum_text="other words")
    del p["kind_texts"]
    assert any("C28" in x for x in problems(est([p])))


def test_unknown_placeholder():
    p = param(refuse_when=[{"if": {"param": "@self", "gt": 0}, "text": "{nope}"}])
    assert any("placeholder {nope}" in x for x in problems(est([p])))


def test_param_placeholder_names_a_param():
    p = param(refuse_when=[{"if": {"param": "@self", "gt": 0}, "text": "{param_str:zz}"}])
    assert any("zz is not a parameter" in x for x in problems(est([p])))


# ---- conds (C10): bottom-up, stage order, below_rows

def test_cond_compiles_children_first():
    e = est([param("a"), param("b")])
    del gen._PROBLEMS[:]
    root = gen.compile_cond({"all": [{"param": "a", "in": ["x"]}, {"param": "b", "none": True}]}, e, 0, "fit", "w")
    assert gen._PROBLEMS == []
    assert root == 2
    assert [c["op"] for c in e["_conds"]] == ["SCHEMA_COND_IN", "SCHEMA_COND_NONE", "SCHEMA_COND_ALL"]
    assert e["_conds"][2]["children"] == [0, 1]
    assert e["_conds"][1]["param"] == 1


def test_cond_self_is_the_owner():
    e = est([param("a"), param("b")])
    del gen._PROBLEMS[:]
    k = gen.compile_cond({"param": "@self", "ge_param": "a"}, e, 1, "fit", "w")
    assert gen._PROBLEMS == []
    assert e["_conds"][k]["param"] == 1 and e["_conds"][k]["other"] == 0
    assert e["_conds"][k]["op"] == "SCHEMA_COND_GE_PARAM"


def test_cond_reads_no_later_stage():
    e = est([param("a"), param("b", stage="fit_xy")])
    del gen._PROBLEMS[:]
    gen.compile_cond({"param": "b", "truthy": True}, e, 0, "fit", "w")
    assert any("Python cannot have read it yet" in x for x in gen._PROBLEMS)


def test_below_rows_from_fit_x_only():
    e = est([param("a")])
    del gen._PROBLEMS[:]
    gen.compile_cond({"param": "@self", "below_rows": True}, e, 0, "fit", "w")
    assert any("fit_x or later" in x for x in gen._PROBLEMS)
    del gen._PROBLEMS[:]
    e["_conds"] = []
    gen.compile_cond({"param": "@self", "below_rows": True}, e, 0, "fit_x", "w")
    assert gen._PROBLEMS == []


def test_cond_table_text():
    e = est([param("a")])
    gen.compile_cond({"param": "a", "in": ["x"]}, e, 0, "fit", "w")
    gen.compile_cond({"param": "a", "lt": "inf"}, e, 0, "fit", "w")
    lines = []
    gen.emit_cond_table(lines, e)
    assert lines == ["    var c0 = SchemaCond(SCHEMA_COND_IN, 0)", '    c0.texts.append("x")', "    e.conds.append(c0^)",
                     "    var c1 = SchemaCond(SCHEMA_COND_LT, 0)", "    c1.numbers.append(inf[DType.float64]())",
                     "    e.conds.append(c1^)"]


# ---- table emission (2.2): one field per JSON key

EMISSION = [
    ("pack modifier low_bits (0.8)", param(pack={"word": 5}, low_bits=32),
     ["    p0.pack = SCHEMA_PACK_WORD", "    p0.index = 5", "    p0.low_bits = 32"]),
    ("none nan (C7)", param(none="nan"), ["    p0.none_number = nan[DType.float64]()"]),
    ("default_number inf (C7)", param(default=None, default_number="inf"),
     ["    p0.default_value = SchemaValue(SCHEMA_VALUE_FLOAT, inf[DType.float64](), String(\"\"))"]),
    ("falsy_as default (C13)", param(falsy_as="default"), ["    p0.falsy_as = 1"]),
    ("union forms (C15)", param(type="union", default="auto", pack={"word": 1},
                                forms=[{"accept": "spelling", "spellings": {"auto": -1}, "words": {"5": 1}},
                                       {"accept": "int", "words": {"2": "value"}}]),
     ["    var p0_f0 = SchemaForm(SCHEMA_ACCEPT_SPELLING)", '    p0_f0.spellings.append("auto")',
      "    p0_f0.codes.append(-1.0)", "    p0_f0.word_index.append(5)", "    p0_f0.word_what.append(4)",
      "    p0_f0.word_const.append(1.0)", "    var p0_f1 = SchemaForm(SCHEMA_ACCEPT_INT)",
      "    p0_f1.word_what.append(0)", "    p0.forms.append(p0_f1^)"]),
    ("when gate words (C10)", param(when=[{"if": {"param": "@self", "equals": 1.0}, "words": {"1": 1}}]),
     ["    var p0_g0 = SchemaGate(0)", "    p0_g0.words_index.append(1)", "    p0_g0.words_value.append(1.0)",
      "    p0.gates.append(p0_g0^)"]),
    ("refuse_when (C10)", param(refuse_when=[{"if": {"param": "@self", "gt": 0}, "text": "no"}]),
     ["    p0.refuse_conds.append(0)", "    p0.refuse_cond_texts.append(String(SCHEMA_TEXT_T_A_REFUSE0))"]),
    ("text_read (C2)", param(text_read="float", kind_texts=["", "", "", gen.TEXT_READ_TEXTS["float"], ""]),
     ["    p0.text_read = 2"]),
    # (lane schema-compact: the stages come with the constructor)
    ("stage call (C22)", param(stage="call"),
     ['    var p0 = SchemaParam("a", SCHEMA_NUMBER, SCHEMA_STAGE_CALL, SCHEMA_STAGE_CALL)']),
    ("mode folds strip_lower (C28)", param(name="numeric_mode", type="mode", default=None, value="str|None"),
     ["    p0.fold = 2"]),
]


@pytest.mark.parametrize("what,p,want", EMISSION, ids=[c[0] for c in EMISSION])
def test_param_emission(what, p, want):
    text = emitted(est([p]))
    for line in want:
        assert line in text.split("\n"), (line, text)


# ---- lane AUDIT-GEN: the fields after spec 2.2 (2.5 "Fields after 2.2", C38-C44), expected from the spec's words

AFTER_22 = [
    # C39: one entry in each of also_word / also_cond / also_int per pack_also entry; no cond -> -1
    ("pack_also (C39)", param(pack={"word": 15}, pack_also=[{"word": 5, "int": True}, {"word": 6}]),
     ["    p0.also_word.append(5)", "    p0.also_cond.append(-1)", "    p0.also_int.append(True)",
      "    p0.also_word.append(6)", "    p0.also_int.append(False)"]),
    # C40: refuse_first, one per refuse_conds entry (missing: False)
    ("refuse_when before_kind (C40)",
     param(refuse_when=[{"if": {"param": "@self", "gt": 0}, "text": "a", "before_kind": True},
                        {"if": {"param": "@self", "lt": 0}, "text": "b"}]),
     ["    p0.refuse_first.append(True)", "    p0.refuse_first.append(False)"]),
    # C44: requires_range's own fields, open bounds, and NO refuse_when entry
    ("requires_range (C44)",
     param("u", type="truthy", default=False, value="bool",
           requires_range={"param": "q", "open_min": 0.0, "open_max": 100.0, "increasing": True, "text": "r"}),
     ["    p0.req_param = 1", "    p0.req_low = 0.0", "    p0.req_high = 100.0", "    p0.req_increasing = True",
      "    p0.req_text = String(SCHEMA_TEXT_T_U_REQRANGE)"]),
]


@pytest.mark.parametrize("what,p,want", AFTER_22, ids=[c[0] for c in AFTER_22])
def test_fields_after_22(what, p, want):
    params = [p, param("q", type="numbers", value="tuple", default=[25.0, 75.0], length=2, length_text="two",
                       pack={"words": 3})]
    text = emitted(est(params))
    for line in want:
        assert line in text.split("\n"), (line, text)


def test_requires_range_has_no_refuse_when():
    p = param("u", type="truthy", default=False, value="bool",
              requires_range={"param": "q", "open_min": 0.0, "open_max": 100.0, "text": "r"})
    q = param("q", type="numbers", value="tuple", default=[25.0, 75.0], length=2, length_text="two", pack={"words": 3})
    assert "refuse_conds" not in emitted(est([p, q]))


def test_pack_also_keys_and_method_conds_refused():
    found = problems(est([param(pack_also=[{"word": 1, "bogus": True}])]))
    assert any("unknown key 'bogus'" in x for x in found), found
    e = est([param()])
    del gen._PROBLEMS[:]
    gen.check_param(e, param("k", read_when={"param": "a", "none": True}), 0, "T fit k",
                    {"method": "fit", "params": [param("k")], "pending": False})
    assert any("read_when is a constructor param's" in x for x in gen._PROBLEMS)


def test_value_stage_before_stage_is_legal():
    # spec 1.99 "kind_stage s (with stage t) -> stage s, value_stage t" (UMAP init: kind at fit_data, spelling at
    # construct)
    p = param(type="enum", default="a", value="str|array", spellings={"a": 0}, enum_text="no {repr}",
              stage="fit_data", value_stage="construct", pack={"word": 1})
    assert problems(est([p])) == []


def test_generic_reading_accepts_the_kinds_its_value_names():
    # a refuse_unless_default / enum param whose value names array / dict: the kind is taken, its reading decides
    # (never a TypeError saying the documented kind is not taken)
    texts = gen.kind_texts(param(type="refuse_unless_default", value="array|None", default=None))
    assert texts[6] == ""
    texts = gen.kind_texts(param(type="enum", value="str|dict|None", default=None, spellings={"balanced": 0}))
    assert texts[7] == "" and texts[6] != ""


def test_placeholders_int_and_repeated_n():
    # C38: {int} in every text; {repr_repeated_n} only where X's rows are known (fit_x or later)
    assert problems(est([param(min={"value": 1, "inclusive": True, "text": "got {int}"})])) == []
    bad = param(kind_texts=["", "", "", "x {repr_repeated_n}", ""])
    assert any("repr_repeated_n" in x for x in problems(est([bad])))
    good = param(stage="fit_data", kind_texts=["", "", "", "x {repr_repeated_n}", ""])
    assert problems(est([good])) == []


def test_attribute_list_from():
    a = {"name": "error_", "block": "SCALARS", "list_from": 4, "shape": "[k]", "dtype": "F64", "doc": "E."}
    words = gen.attribute_words(a, dict(ABI, BLOCK_SCALARS=70))
    assert words[0] == 14 and words[5]["arg0"] == 4  # SCHEMA_ATTR_LIST_FROM 14 (spec 2.5 "Also")


def full_est(params, **kw):
    """An estimator as `load` leaves it (for `estimator_lines`)."""
    e = est(params, _family=34, _family_name="SCALER", _devices=["cpu"], _modes=["identical"], _routed=True,
            _file="t.json", _methods=[], _attributes=[])
    e.update(kw)
    return e


def test_estimator_fields_after_22():
    # C41 y_by_param (the param index, the "labels" spellings), C42 classes_option, C43 unlabeled
    s = param("score_func", type="enum", default="f_classif", value="str", spellings={"f_classif": 0, "f_regression": 1},
              enum_text="no {repr}", pack={"word": 1})
    e = full_est([param(), s], y_by_param={"score_func": {"f_classif": "labels", "f_regression": "F32"}},
                 classes_option=0, unlabeled=True)
    lines = gen.estimator_lines(0, e, NamedTexts(), [], [])
    assert "    e.y_by_param = 1" in lines
    assert '    e.y_labels_spellings.append("f_classif")' in lines
    assert '    e.y_labels_spellings.append("f_regression")' not in lines
    assert "    e.classes_option = 0" in lines and "    e.unlabeled = True" in lines


def test_an_alias_row_is_refused():
    # lane w520-d1 (plan NO_DUPLICATES T5 / T6; AGENTS.md "No duplicates"): one public name per class; an "alias_of" row
    # (a second public name for a class) is refused and dropped, the class itself kept
    dev = param("device", type="device", default=None, value="str|None", stage="construct")
    parent = full_est([param(), dev], name="P")
    del gen._PROBLEMS[:]
    out = gen.resolve_aliases([parent, {"name": "Q", "alias_of": "P", "doc": "Q.", "_file": "t.json"}])
    assert [e["name"] for e in out] == ["P"]
    assert any("alias_of: a second public name" in x for x in gen._PROBLEMS)
    del gen._PROBLEMS[:]


def aliased(**kw):
    trees = param("trees", type="number", default=10, value="int", aliases=["n_trees", "rounds"])
    return full_est([param("rate"), trees], **kw)


def alias_problems(e):
    del gen._PROBLEMS[:]
    gen.check_aliases(e, "t")
    found = list(gen._PROBLEMS)
    del gen._PROBLEMS[:]
    return found


def test_a_parameters_aliases_are_written_for_the_core():
    # lane w1057: the names go on the estimator beside the index of their parameter, for core/member_param_aliases.mojo
    e = aliased(refused_names={"bins": "ValueError: bins is not accepted: use trees"})
    assert alias_problems(e) == []
    lines = gen.estimator_lines(0, e, NamedTexts(), [], [])
    names = [x for x in lines if ".alias_" in x or ".refused_" in x]
    assert names[:4] == ['    e.alias_names.append(String("n_trees"))', "    e.alias_params.append(1)",
                         '    e.alias_names.append(String("rounds"))', "    e.alias_params.append(1)"]
    assert names[4] == '    e.refused_names.append(String("bins"))' and len(names) == 6
    assert gen.manifest_param(e["params"][1], False)["aliases"] == ["n_trees", "rounds"]
    assert "aliases" not in gen.manifest_param(e["params"][0], False)
    gen.alias_docs(e)
    assert e["params"][1]["doc"].endswith("Also taken as `n_trees`, `rounds`.")


@pytest.mark.parametrize("change, want", [
    ({"aliases": ["rate"]}, "'rate' is already a parameter"),
    ({"aliases": ["a", "a"]}, "'a' is already a parameter, a refused name or another alias"),
    ({"aliases": []}, "aliases is a nonempty list"),
    ({"aliases": ["two words"]}, "aliases is a nonempty list"),
])
def test_a_wrong_alias_is_refused(change, want):
    e = aliased()
    e["params"][1].update(change)
    found = alias_problems(e)
    assert len(found) == 1 and want in found[0]


@pytest.mark.parametrize("refused", [{"bins": "use trees"}, {"bins": "ValueError: use trees"}, ["bins"]])
def test_a_refused_names_words_hold_the_name_and_its_error(refused):
    assert len(alias_problems(aliased(refused_names=refused))) == 1


def test_a_refused_name_is_no_parameter_and_no_alias():
    assert any("a parameter of the class" in x for x in alias_problems(
        aliased(refused_names={"rate": "ValueError: rate is not accepted"})))
    assert any("a refused name" in x for x in alias_problems(
        aliased(refused_names={"rounds": "ValueError: rounds is not accepted"})))


def test_a_meta_estimator_has_no_alias():
    assert any("family ENSEMBLE" in x for x in alias_problems(aliased(_family_name="ENSEMBLE")))


def test_a_method_keyword_has_no_alias():
    e = aliased(methods=[{"name": "predict", "params": [param("a", aliases=["b"])]}])
    assert any("belong to a constructor's parameter" in x for x in alias_problems(e))


def test_a_construct_given_by_an_alias_replaces_the_default():
    # one parameter is never sent under two names: the core refuses it
    e = aliased()
    assert gen.construct_over(e, {"trees": 8, "rate": 0.5}, {"rounds": 3}) == {"rate": 0.5, "rounds": 3}
    assert gen.construct_over(e, {"trees": 8}, {"rate": 1.0}) == {"trees": 8, "rate": 1.0}
    assert gen.own_names(e, ["rounds", "rate"]) == {"trees", "rate"}
    del gen._PROBLEMS[:]
    values = gen._verify_values("T", {"rounds": 3}, "t", e["params"])
    assert values == [{"param": "rounds", "kind": "int", "value": 3}] and gen._PROBLEMS == []


def test_json_duplicate_key_and_syntax_named(tmp_path):
    dup = tmp_path / "dup.json"
    dup.write_text('{"family": "SCALER", "family": "KMEANS"}')
    bad = tmp_path / "bad.json"
    bad.write_text('{"family": "SCALER",}')
    del gen._PROBLEMS[:]
    gen.parse_json(dup)
    assert any("dup.json" in x and "appears twice" in x for x in gen._PROBLEMS)
    del gen._PROBLEMS[:]
    assert gen.parse_json(bad) is None
    assert any("bad.json" in x and "not valid JSON" in x for x in gen._PROBLEMS)


def test_r_constructor_names_avoid_base_r():
    assert r_template.r_name("ARIMA") == "arima_model"
    assert r_template.r_name("KMeans") == "k_means"


def test_hook_index_is_one_based():
    p = param(type="hook", hook="core/x_schema.mojo f_hook")
    assert "    p0.hook = 2" in emitted(est([p]), hooks=["core/a.mojo a_hook", "core/x_schema.mojo f_hook"]).split("\n")


# ---- methods and attributes (0.9, C23, C24, C26)

ABI = {"OP_FIT": 3, "OP_PREDICT": 4, "OP_TRANSFORM": 9, "F32": 0, "F64": 1, "I32": 2, "I64": 3,
       "BLOCK_FAMILY": 100}


def test_method_words_inputs_and_output():
    m = {"name": "predict", "op": "PREDICT", "inputs": ["X:F32[n,d]", "y:labels[n]"], "output": "F32[n]"}
    bits = gen.INPUT_BITS
    # a y declared [n] is a vector: the core raises the column-vector notice for a one-column matrix (y_vector)
    want_mask = bits["X"] | bits["y"] | bits["codes"] | bits["labels"] | bits["y_vector"]
    assert gen.method_words(m, ABI) == (4, 0, want_mask, gen.OUTPUT_FORMS["rows"], 0, gen.ROLES["values"])


def test_method_words_scalar_input_and_no_x():
    m = {"name": "forecast", "op": "PREDICT", "inputs": ["steps:int"], "output": "F32[n,o]"}
    mask = gen.method_words(m, ABI)[2]
    assert mask & gen.INPUT_BITS["scalars"] and mask & gen.INPUT_BITS["no_x"]


def test_method_words_refuse_unknown_input():
    with pytest.raises(gen.SchemaError):
        gen.method_words({"op": "PREDICT", "inputs": ["Z:F32[n]"], "output": "F32[n]"}, ABI)


def test_query_must_be_a_code():
    e = est([param()])
    del gen._PROBLEMS[:]
    gen.check_method(e, {"name": "kneighbors", "op": "PREDICT", "inputs": ["X:F32[n,d]"], "output": "F32[n,k]",
                         "query": -1}, "T")
    assert any("query is the member's query code" in x for x in gen._PROBLEMS)


def test_attribute_named_twice():
    a = {"name": "x_", "block": "FAMILY", "shape": "[d]", "dtype": "F32", "doc": "X."}
    e = est([param()], attributes=[a, dict(a)])
    e["_file"] = "t.json"  # check_estimator names the file in every refusal
    del gen._PROBLEMS[:]
    gen.check_estimator(e, {"devices": ["cpu"]})
    assert any("attribute names appear twice: ['x_']" in x for x in gen._PROBLEMS)


@pytest.mark.parametrize("change, accepted", [
    ({}, True),
    ({"item_keys": ["split{}_a", "split{}_b"]}, False),
    ({"container": "mapping"}, False),
    ({"list": {"count": 3}}, False),
])
def test_named_container_numbers_the_items_the_other_keys_leave(change, accepted):
    a = {"name": "cv_results_", "block": "FAMILY+16", "list": {"count_at": 6}, "container": "named",
         "item_keys": ["alphas", "mean", "std", "split{}_test_score"], "shape": "[m]", "dtype": "F64", "doc": "C."}
    a.update(change)
    del gen._PROBLEMS[:]
    gen.check_attribute(est([param()]), a, "T")
    assert any("one item key may hold {}" in x for x in gen._PROBLEMS) is not accepted


def test_attribute_block_plus_k():
    a = {"name": "x_", "block": "FAMILY+2", "shape": "[d]", "dtype": "F32", "doc": "X."}
    words = gen.attribute_words(a, ABI)
    assert words[1] == 102 and words[3] == 1


# ---- manifest and conformance (C7, C29)

def test_manifest_param_required_default_number_choices():
    req = gen.manifest_param(param(type="array", value="array", default=None, required=True), False)
    assert req["required"] is True and req["default"] is None
    inf = gen.manifest_param(param(default=None, default_number="inf"), True)
    assert inf["default_number"] == "inf" and inf["keyword_only"] is True
    union = gen.manifest_param(param(type="union", forms=[{"accept": "spelling", "spellings": {"auto": 0}},
                                                          {"accept": "int"}]), False)
    assert union["choices"] == ["auto"]


def test_union_kinds():
    p = param(type="union", forms=[{"accept": "spelling", "spellings": {"a": 0}}, {"accept": "number"},
                                   {"accept": "none"}])
    assert gen.union_kinds(p) == {0, 1, 3, 4}
    assert gen.union_kinds(param()) == set()


def test_refusal_case_skips_kinds_a_form_takes():
    p = param(type="union", kind_texts=["", "", "", "no str", "None is refused"],
              forms=[{"accept": "spelling", "spellings": {"a": 0}}, {"accept": "number"}])
    case = gen.refusal_case(est([p]))
    assert case["kind"] == "None" and case["text"] == "ValueError: None is refused"


def test_fixtures():
    # C29 (lane cfix-shared): one fixture per FIXTURES code, each X rows x cols, y and codes one per row
    fx = gen.fixtures()
    assert set(fx) == set(gen.FIXTURES) == {"shared", "counts", "positive_y", "one_feature", "square", "series",
                                             "class_y", "two_features", "records", "series_times", "symbols",
                                             "batches", "intervals", "fields",  # lane verify-cover
                                             # (wire-core3 item 3: the text fixture and the two sequence fixtures)
                                             "text", "sequence_d8", "sequence_d32"}
    assert sorted(set(fx["symbols"]["x"])) == [0.0, 1.0, 2.0] and fx["symbols"]["cols"] == 1  # seqss S3
    # W2-GEN: geo S-D (two coordinate columns), nlme S1 (ID, TIME records of 5 subjects), prophet X4 (series + times)
    assert fx["two_features"]["cols"] == 2 and fx["two_features"]["x"][:2] == fx["shared"]["x"][:2]
    assert fx["records"]["rows"] == 25 and fx["records"]["cols"] == 2 and fx["records"]["x"][:4] == [1.0, 0.0, 1.0, 1.0]
    assert fx["series_times"]["y"] == fx["series"]["y"] and fx["series_times"]["x"][1] == 1.0
    # class_y (lane AUDIT-CFIX): a float y read as labels has repeated classes (two classes of six rows), so
    # f_classif's within-class variance and degrees of freedom are not 0
    cy = fx["class_y"]["y"]
    assert sorted(set(cy)) == [0.0, 1.0] and cy.count(0.0) == cy.count(1.0) == 6
    assert sorted(gen.FIXTURES.values()) == list(range(len(gen.FIXTURES)))
    for name, f in fx.items():
        assert len(f["x"]) == f["rows"] * f["cols"], name
        if name == "text":
            # (genfix round 6: the text fixture is ONE row of UTF-8 bytes and y the lengths of its documents, one per
            # document (wire-core3 contract B7: the core hands y as 2 x 1), so y is per document, not per row)
            assert len(f["y"]) == len(f["y_codes"]) and sum(f["y"]) == f["cols"], name
            continue
        assert len(f["y"]) == len(f["y_codes"]) == f["rows"], name
    assert all(v >= 0 for v in fx["counts"]["x"])
    assert all(v > 0 for v in fx["positive_y"]["y"])                      # GammaRegressor's loss
    assert fx["one_feature"]["cols"] == 1                                  # IsotonicRegression
    sq = fx["square"]["x"]                                                 # Cholesky: symmetric positive definite
    assert fx["square"]["rows"] == fx["square"]["cols"] == 3
    assert all(sq[i * 3 + j] == sq[j * 3 + i] for i in range(3) for j in range(3))
    minor2 = sq[0] * sq[4] - sq[1] * sq[3]
    det = (sq[0] * (sq[4] * sq[8] - sq[5] * sq[7]) - sq[1] * (sq[3] * sq[8] - sq[5] * sq[6])
           + sq[2] * (sq[3] * sq[7] - sq[4] * sq[6]))
    assert sq[0] > 0 and minor2 > 0 and det > 0
    # PAGA (fixture "square") reads its float y as each node's group, numbered from 0, at most one group per node
    assert fx["square"]["y"] == [float(c) for c in fx["square"]["y_codes"]]
    assert max(fx["square"]["y"]) < fx["square"]["rows"]
    s = fx["series"]["y"]                                                  # forecasters: positive, not a line
    steps = {round(b - a, 6) for a, b in zip(s, s[1:])}
    assert all(v > 0 for v in s) and len(steps) > 1 and min(s) != max(s)
    assert all(v * 4 == int(v * 4) for v in s)                             # exact in float32


def test_forecaster_fixture_is_series():
    # C29: a forecaster's fixture is "series", and "series" is a forecaster's only
    fit = {"name": "fit", "op": "FIT", "inputs": ["y:F32[s,o]"], "output": "self"}
    for role, fixture, bad in (("forecaster", None, True), ("forecaster", "series", False),
                               ("regressor", "series", True), ("regressor", None, False)):
        e = est([param()], role=role, methods=[fit] if role == "forecaster" else [], _file="t.json")
        if fixture:
            e["fixture"] = fixture
        del gen._PROBLEMS[:]
        gen.check_estimator(e, {"devices": ["cpu"]})
        assert any("fixture \"series\"" in x for x in gen._PROBLEMS) == bad, (role, fixture, gen._PROBLEMS)


def test_closed_text_has_its_class_word():
    # lane core-audit3: closed_text (core12: a C-table text answered by mojolearn_estimator_closed_text) is checked
    for text, bad in (("RuntimeError: this T has been closed", False), ("this T has been closed", True), (3, True)):
        e = est([param()], _file="t.json", closed_text=text)
        del gen._PROBLEMS[:]
        gen.check_estimator(e, {"devices": ["cpu"]})
        assert any("closed_text" in x for x in gen._PROBLEMS) == bad, (text, gen._PROBLEMS)


def test_estimator_unknown_key_still_refused():
    e = est([param()], _file="t.json", conformance_params={"a": 1.0})
    del gen._PROBLEMS[:]
    gen.check_estimator(e, {"devices": ["cpu"]})
    assert any("unknown key 'conformance_params'" in x for x in gen._PROBLEMS), gen._PROBLEMS


CONSTRUCT = [
    ("int", param("n", value="int", default=2), 5, None),
    ("int for a float", param("f"), 3, None),
    ("float", param("f"), 3.0, None),
    ("str", param("s", type="enum", value="str", default="a", spellings={"a": 0, "l2": 1}), "l2", None),
    ("tuple", param("shape", type="numbers", value="tuple", default=None), [1, 1, 3], None),
    ("array matrix", param("d", type="array", value="array", default=None, required=True,
                           pack={"matrix_words": 8}), [[1.0, 0.0], [0.0, 1.0]], None),
    ("bool for an int", param("n", value="int", default=2), True, "is not one of its value types"),
    ("str for a float", param("f"), "x", "is not one of its value types"),
    ("ragged array", param("d", type="array", value="array", default=None, pack={"matrix_words": 8}),
     [[1.0], [1.0, 2.0]], "is not one of its value types"),
    ("device", param("device", type="device", value="str|None", default=None, stage="construct"), "cpu",
     "column cases give it"),
]


@pytest.mark.parametrize("what,p,value,want", CONSTRUCT, ids=[c[0] for c in CONSTRUCT])
def test_conformance_construct(what, p, value, want):
    # C29 (lane cfix-shared): conformance_construct {param: value}, each value one its parameter's types take
    e = est([p], conformance_construct={p["name"]: value})
    del gen._PROBLEMS[:]
    gen.check_conformance_construct(e, "T")
    if want is None:
        assert gen._PROBLEMS == []
    else:
        assert any(want in x for x in gen._PROBLEMS), gen._PROBLEMS


def test_conformance_construct_names_a_param_and_is_bounded():
    e = est([param()], conformance_construct={"zz": 1.0})
    del gen._PROBLEMS[:]
    gen.check_conformance_construct(e, "T")
    assert any("'zz', not a parameter" in x for x in gen._PROBLEMS)
    many = [param("p%d" % i) for i in range(gen.CONSTRUCT_MAX + 1)]
    e = est(many, conformance_construct={q["name"]: 1.0 for q in many})
    del gen._PROBLEMS[:]
    gen.check_conformance_construct(e, "T")
    assert any("at most %d" % gen.CONSTRUCT_MAX in x for x in gen._PROBLEMS)


def test_construct_values_and_c_lines():
    shape = param("input_shape", type="numbers", value="tuple", default=None)
    d = param("dictionary", type="array", value="array", default=None, required=True, pack={"matrix_words": 8})
    k = param("k", value="int", default=10)
    e = est([shape, d, k], conformance_construct={"input_shape": [1, 1, 3], "dictionary": [[1.0, 0.0, 0.0],
                                                                                          [0.0, 0.6, 0.8]], "k": 2})
    values = gen.construct_values(e)
    assert [(c["param"], c["kind"]) for c in values] == [("input_shape", "numbers"), ("dictionary", "array"),
                                                         ("k", "int")]
    assert values[1]["cols"] == 3
    # (lane thin2-core: the C arrays of these values are built by the C smoke from the case file,
    # capi/tests/conformance_reader.h cr_construct_values; the generator's construct_c_lines is gone)
    assert values[1]["value"] == [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]] and values[2]["value"] == 2
    # (w470: an alias fixes no parameter, so an alias's construct values are its parent's, none left out)
    e["_alias"] = {"of": "P", "public": True}
    assert [c["param"] for c in gen.construct_values(e)] == ["input_shape", "dictionary", "k"]


def test_refusal_case_takes_a_later_fit_stage():
    # lanes cfix-d, cfix-e: an estimator whose every refusing parameter is checked at fit_x / fit_xy / fit_data has a
    # case at that stage; a construct / fit one is still taken first, in either order of the params
    late = param("late", stage="fit_xy", kind_texts=["", "", "", "late {repr}", ""])
    early = param("early", stage="fit", kind_texts=["", "", "", "early {repr}", ""])
    assert gen.refusal_case(est([late]))["stage"] == "fit_xy"
    case = gen.refusal_case(est([late, early]))
    assert case["param"] == "early" and case["text"] == "ValueError: early 'bogus'"
    with pytest.raises(gen.SchemaError):
        gen.refusal_case(est([param("c", stage="call", kind_texts=["", "", "", "c {repr}", ""])]))
    # a conformance_construct param is not the case's (its construct value is)
    assert gen.refusal_case(est([early, late], conformance_construct={"early": 1.0}))["param"] == "late"


def test_labels_case_needs_a_predict():
    # lane cfix-f GENERATOR NEEDS 1: HighlyVariableGenes' fit takes batch labels but it has no predict
    fit = {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]", "y:labels[n]?"], "output": "self"}
    predict = {"name": "predict", "op": "PREDICT", "inputs": ["X:F32[n,d]"], "output": "I32[n]"}
    assert gen.admit_cases(est([param()], methods=[fit]))["labels"] is False
    assert gen.admit_cases(est([param()], methods=[fit, predict]))["labels"] is True
    pending = dict(predict, c_pending="NotImplementedError: later")
    assert gen.admit_cases(est([param()], methods=[fit, pending]))["labels"] is False


def test_conformance_entry_skip_kinds():
    # C29 (lane cfix-shared): "skip" is a kind word; no_refusal is served (every case but the refusal)
    fit = {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]"], "output": "self"}
    refusing = param(kind_texts=["", "", "", "no {repr}", ""])
    served = full_est([refusing], methods=[fit])
    entry = gen.conformance_entry(served)
    assert "skip" not in entry and entry["refusal"]["text"] == "ValueError: no 'bogus'" and entry["construct"] == []
    none = gen.conformance_entry(full_est([param()], methods=[fit]))
    assert none["skip"] == "no_refusal" and "refusal" not in none
    # "digest" is True only when the schema describes digest_'s members (7e86f1725b, CAPI-STATE item 2: else the C
    # digest is refused in words); this estimator describes none (the line was written at 90360e78eb, when the case
    # was always True)
    assert none["construct_defaults"] and none["digest"] is True and "unknown_keyword" in none  # lane M-DIGEST: the core digest is served for every estimator
    assert gen.conformance_entry(full_est([refusing], methods=[fit], c_pending="later"))["skip"] == "c_pending"
    assert gen.conformance_entry(full_est([refusing], methods=[fit], _routed=False))["skip"] == "unrouted"
    # "spec": lane R2 (a spec-role class is construct-only); "nested" / "own_smoke": lanes E1a / W1C-GEN
    assert set(gen.SKIP_KINDS) == {"c_pending", "unrouted", "no_refusal", "spec", "nested", "own_smoke"}


def test_c_case_loader_words_are_the_generators():
    # lane thin2-core: the generated conformance.h is gone; the C smoke reads the case file with the hand-written
    # capi/tests/conformance_load.h, whose compile-time words must stay the generator's (a drift would replay the cases
    # under other codes): the skip kinds, the fit forms, the stage and kind words, the shared fixture's extents, the
    # longest fixture and the construct maximum
    assert not (ROOT / "src" / "capi" / "tests" / "conformance.h").exists()
    assert not hasattr(gen, "conformance_c_text") and not hasattr(gen, "construct_c_lines")
    text = (ROOT / "src" / "capi" / "tests" / "conformance_load.h").read_text()
    words = dict(re.findall(r"#define (MOJOLEARN_CONFORMANCE_[A-Z_]+) (\d+)", text))
    for word, code in gen.SKIP_KINDS.items():
        assert words["MOJOLEARN_CONFORMANCE_SKIP_" + word.upper()] == str(code)
    for word, code in gen.FIT_FORMS.items():
        assert words["MOJOLEARN_CONFORMANCE_FIT_" + word.upper()] == str(code)
    fx = gen.fixtures()
    assert words["MOJOLEARN_CONFORMANCE_ROWS"] == str(fx["shared"]["rows"])
    assert words["MOJOLEARN_CONFORMANCE_COLS"] == str(fx["shared"]["cols"])
    assert words["MOJOLEARN_CONFORMANCE_CLASSES"] == str(fx["shared"]["classes"])
    assert int(words["MOJOLEARN_CONFORMANCE_MAX_ROWS"]) >= max(f["rows"] for f in fx.values())
    assert words["MOJOLEARN_CONFORMANCE_CONSTRUCT_MAX"] == str(gen.CONSTRUCT_MAX)
    # the word tables the loader maps the records' words with, in the generator's order
    stages = [w for w, _ in sorted(gen.STAGE_CODES.items(), key=lambda kv: kv[1])]
    assert "stages[] = {%s}" % ", ".join('"%s"' % w for w in stages) in text
    assert "kinds[] = {%s}" % ", ".join('"%s"' % w for w in gen.KIND_NAMES) in text
    assert list(fx) == [w for w, _ in sorted(gen.FIXTURES.items(), key=lambda kv: kv[1])]  # F record order = code


# ---- the templates (spec 3.2 step 5)

def manifest_method(name, inputs, output="F32[n]", **kw):
    m = {"name": name, "op": "PREDICT", "inputs": [gen.manifest_input(s) for s in inputs]}
    m["output"] = {"form": "rows", "dtype": "F32", "shape": "[n]", "role": "values"}
    m.update(kw)
    return m


OFFER = [
    ("offered", manifest_method("predict", ["X:F32[n,d]"]), None),
    ("c_pending", manifest_method("predict", ["X:F32[n,d]"], c_pending="NotImplementedError: later"), "C path"),
    ("scalar argument", manifest_method("forecast", ["steps:int"]), "scalar argument"),
    # W2-GEN (decision (m)): an X-less call and exog / lengths / classes as array keywords are offered now
    ("y only", manifest_method("fit", ["y:F32[n]"]), None),
    ("exog", manifest_method("predict", ["X:F32[n,d]", "exog:F32[n,e]?"]), None),
    # adapters4 (difference 6): a rank-3 X is passed (MOJOLEARN_X_STEPS); a rank-4 one is not
    ("rank-3 X", manifest_method("predict", ["X:F32[n,t,f]"]), None),
    ("rank-4 X", manifest_method("predict", ["X:F32[n,t,f,g]"]), "shape [n,t,f,g]"),
]


@pytest.mark.parametrize("what,m,want", OFFER, ids=[c[0] for c in OFFER])
def test_offer_method(what, m, want):
    reason = offer.method_reason(m)
    assert (reason is None) if want is None else (want in reason)


def test_offer_estimator_unrouted_and_pending():
    fit = manifest_method("fit", ["X:F32[n,d]"])
    assert offer.estimator_reason({"name": "A", "routed": True, "methods": [fit]}) is None
    assert "no core route" in offer.estimator_reason({"name": "A", "routed": False, "methods": [fit]})
    assert "C path" in offer.estimator_reason({"name": "A", "routed": True, "c_pending": "x", "methods": [fit]})


def test_r_formals():
    assert r_template.formal({"name": "dictionary", "required": True, "default": None}) == "dictionary"
    assert r_template.formal({"name": "max_disp", "default": None, "default_number": "inf"}) == "max_disp = Inf"
    assert r_template.formal({"name": "k", "default": 10}) == "k = 10"
    assert r_template.r_method("sample") == "sample_model" and r_template.r_method("kneighbors") == "kneighbors"


# (Deleted, lane adapters-thin Layer 3: test_r_construct_values and test_r_conformance_no_refusal_and_skip_kinds: the R
# template's case emitters are gone; R's runner reads capi/tests/conformance.d)


def test_stated_value_reads_each_kind():
    # lane FIX-TEMPLATES: a function schema states a refusal's value as TEXT (runtime.json set_numeric_profile: kind
    # int, value "3"); every template reads it as its kind, or gets a reason (never a raise)
    assert offer.stated_value("int", "3") == (3, None)
    assert offer.stated_value("int", 7) == (7, None)
    assert offer.stated_value("None", "") == (None, None)
    assert offer.stated_value("bool", "False") == (False, None) and offer.stated_value("bool", True) == (True, None)
    assert offer.stated_value("float", "inf")[0] == float("inf") and offer.stated_value("float", 0.5) == (0.5, None)
    assert offer.stated_value("str", "one") == ("one", None)
    for kind, value in (("int", "many"), ("int", True), ("bool", "maybe"), ("str", 3), ("integers", [1.5]),
                        ("numbers", "x"), ("texts", [1]), ("complex", 1)):
        got, why = offer.stated_value(kind, value)
        assert got is None and why, (kind, value)
    assert offer.stated_case_value("name", "int", "3") == ({"key": "name", "kind": "int", "integer": 3}, None)
    assert offer.stated_case_value("D", "None", "") == ({"key": "D", "kind": "None"}, None)
    # (lane adapters-thin, Layer 3: mojo_template's case emitters, `mojo_value` among them, are deleted: the Mojo runner
    # reads capi/tests/conformance.d)


def test_mojo_construct_left():
    e = {"name": "A", "params": [{"name": "x", "value": "None"}, {"name": "n", "value": "int"}]}
    conf = {"estimators": [{"name": "A", "construct": [{"param": "x", "kind": "None", "value": None}]},
                           {"name": "B", "construct": [{"param": "x", "kind": "int", "value": 1}]}]}
    left = mojo_template.construct_left([e], conf)
    assert left == [("A", None, "its conformance construct values x have no Mojo argument here")]
    conf["estimators"][0]["construct"] = [{"param": "n", "kind": "int", "value": 1}]
    assert mojo_template.construct_left([e], conf) == []


MOJO_TYPES = [
    ("int", ("Int", "named_int")),
    ("str|array", ("String", "named_text")),
    ("array|None", (mojo_template.ARRAY, "named_array")),
    ("dict|None", (mojo_template.DICT, "named_dict")),
    ("list|None", (mojo_template.LIST, "named_numbers")),
    ("array|dict|None", (None, None)),
    ("bool|None", (mojo_template.MULTI, None)),
    ("None", (None, None)),
]


@pytest.mark.parametrize("value,want", MOJO_TYPES, ids=[c[0] for c in MOJO_TYPES])
def test_mojo_param_types(value, want):
    # (2026-12-17: a list states its items; "number" here, ignored for every other value)
    assert mojo_template.param_type({"name": "p", "value": value, "items": "number"}) == want


#: (2026-12-17) a list param's Mojo type by its schema items
MOJO_LIST_TYPES = [
    ("number", (mojo_template.LIST, "named_numbers")),
    ("text", ("List[String]", "named_texts")),
    ("integer_lists", ("List[List[Int64]]", "named_integer_lists")),
    ("any", (mojo_template.MULTI, None)),
]


@pytest.mark.parametrize("items,want", MOJO_LIST_TYPES, ids=[c[0] for c in MOJO_LIST_TYPES])
def test_mojo_list_types_by_items(items, want):
    assert mojo_template.param_type({"name": "p", "value": "list", "items": items}) == want
    assert mojo_template.param_type({"name": "p", "value": "list|None", "items": items}) == want


def test_list_items_are_required_on_every_list_param():
    """(2026-12-17) check_list_items: a list param states its items (one of LIST_ITEMS); a list of tensor ids, bytes
    or tuples states them by its own key and takes none; "items" anywhere else is refused."""
    def problems(p, t="ignored"):
        gen._PROBLEMS.clear()
        gen.check_list_items(p, t, "w")
        found = list(gen._PROBLEMS)
        gen._PROBLEMS.clear()
        return found
    assert problems({"value": "list", "items": "text"}) == []
    assert problems({"value": "list|None", "items": "number"}) == []
    assert problems({"value": "list", "items": "integer_lists"}) == []
    assert any("states its items" in x for x in problems({"value": "list"}))            # PLANTED FAULT: none given
    assert any("states its items" in x for x in problems({"value": "list", "items": "texts"}))  # not a word
    assert problems({"value": "list", "list": True}, "tensor") == []
    assert problems({"value": "list", "bytes": True}) == []
    assert problems({"value": "list", "tuple_items": ["int", "str"]}) == []
    assert any("items belongs" in x for x in problems({"value": "int|list", "items": "number"}))
    assert any("items belongs" in x for x in problems({"value": "list", "bytes": True, "items": "text"}))
    # the manifest carries them, and a list of tuples' item types
    entry = gen.manifest_param(dict(param(), value="list", items="text", tuple_items=["int", "str"]), True)
    assert entry["items"] == "text" and entry["tuple_items"] == ["int", "str"]


def test_mojo_literal_fits():
    assert mojo_template.literal_fits({"default": 3}, "Int")
    assert not mojo_template.literal_fits({"default": "auto"}, "Optional[Int]")
    assert mojo_template.literal_fits({"default": None}, "Optional[Float64]")
    assert not mojo_template.literal_fits({"default": None, "required": True}, "Optional[Float64]")


# ---- the digest (lane M-DIGEST: the core's ONE rule; spec C45's per-schema "digest" grammar DELETED by W1C-GEN)


def test_digest_key_is_gone():
    # W1C-GEN (M-DIGEST's owed deletion): "digest" is no estimator key any more (rule zero refuses it), the table
    # writes no digest line and imports no SchemaDigest* type
    assert "digest" not in gen.ESTIMATOR_KEYS
    assert not hasattr(gen, "check_digest") and not hasattr(gen, "digest_lines")
    text = "\n".join(gen.estimator_lines(0, full_est([param()]), NamedTexts(), [], []))
    assert "digest" not in text and "SchemaDigest" not in gen.HEAD
    assert not any(name.startswith("SCHEMA_DIGEST_") for name in gen.core_words())


def test_conformance_digest_case():
    # lane M-DIGEST (2026-12-06; supersedes spec C45): the core defines ONE digest for every served estimator, so a
    # case's "digest" is always True
    assert gen.column_cases(full_est([param()]))["digest"] is True


# ---- pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md; lane R2 GEN-3)

def test_pass3_family_numbers_beside_core():
    # 7.0 FAMILY NUMBERS: 44 SURVIVAL .. 61 FFT, usable before core/member_families.mojo has them; a SPARE number of
    # core's is the free slot; a pass-3 name core already has must carry the spec's number
    core = {"ENSEMBLE": 39, "SPARE2": 44, "SPARE3": 45, "COUNT": 46}
    out = gen.pass3_families(core)
    assert out["SURVIVAL"] == 44 and out["SURVX"] == 45 and out["FFT"] == 61 and out["ENSEMBLE"] == 39
    # (W2, wiring-contracts.md W2-CAPI: 62-72 reserved for NN0; BIOMED 73, SIGNAL_SPATIAL 74, COVARIANCE 75 added)
    # (genfix round 5: not a count (34 families now, nn waves included): every pass-3 family carries the number
    # core/member_families.mojo gives it, when core declares it, and numbers are unique)
    core_text = gen.FAMILIES.read_text()
    declared = {m.group(1): int(m.group(2))
                for m in re.finditer(r"^comptime MEMBER_FAMILY_(\w+) = (\d+)", core_text, re.M)}
    for name, number in gen.PASS3_FAMILIES.items():
        assert declared.get(name, number) == number, (name, declared.get(name), number)
    assert len(set(gen.PASS3_FAMILIES.values())) == len(gen.PASS3_FAMILIES)
    assert {44, 45, 61} <= set(gen.PASS3_FAMILIES.values())
    with pytest.raises(gen.SchemaError):
        gen.pass3_families(dict(core, SURVIVAL=46))
    with pytest.raises(gen.SchemaError):
        gen.pass3_families(dict(core, SPARE2=40, OTHER=44))
    assert gen.pass3_families(dict(core, SURVIVAL=44))["SURVIVAL"] == 44


def test_two_files_of_one_family(tmp_path, monkeypatch):
    # 7.1 R2: several schema files per family (ensemble_vote.json, ensemble_boost.json, ...): each file names the
    # family; nothing ties a family to one file
    monkeypatch.setattr(gen, "FAMILIES", tmp_path / "families.mojo")
    (tmp_path / "families.mojo").write_text("comptime MEMBER_FAMILY_ENSEMBLE = 39\n")
    del gen._PROBLEMS[:]
    fams = gen.family_numbers()
    for name in ("ensemble_vote.json", "ensemble_boost.json"):
        assert gen.check_file({"family": "ENSEMBLE", "devices": ["cpu"], "modes": ["identical"], "estimators": []},
                              tmp_path / name, fams) == "ENSEMBLE"
    assert gen.check_file({"family": "SURVIVAL", "devices": ["cpu"], "modes": ["identical"], "estimators": []},
                          tmp_path / "survival.json", fams) == "SURVIVAL"
    assert gen._PROBLEMS == []


REFUSE5 = ["TypeError: no {type}", "TypeError: no {type}", "TypeError: no {type}", "TypeError: no {repr}", ""]


def est_param(**kw):
    """A nested-estimator param (C46) as a META schema writes it."""
    p = param("estimator", type="estimator", value="estimator|None", default=None, stage="construct",
              kind_texts=list(REFUSE5), roles=["classifier"], role_text="ValueError: {nested} is not a classifier",
              needs=["predict_proba"], need_texts={"predict_proba": "AttributeError: {nested} has no predict_proba"})
    p.update(kw)
    return p


def test_core_words_of_pass3():
    words = gen.core_words()
    assert words["SCHEMA_VALUE_ESTIMATOR"] == 8 and words["SCHEMA_VALUE_ESTIMATOR_LIST"] == 9
    assert words["SCHEMA_VALUE_KINDS"] == 10
    assert [words["SCHEMA_" + n] for n in ("ESTIMATOR", "ESTIMATOR_LIST", "PARAM_GRID", "SCORER", "CV", "PROGRAM")] \
        == list(range(16, 22))
    assert words["SCHEMA_ESTIMATOR_SPEC"] == 6 and words["SCHEMA_ESTIMATOR_SPLITTER"] == 7
    # lane R1 D2, D9, D12
    assert words["SCHEMA_HANDLE_DROP"] == -1 and words["SCHEMA_HANDLE_PASSTHROUGH"] == -2
    assert words["SCHEMA_OUTPUT_RESULT"] == 3 and words["SCHEMA_DTYPE_TEXT"] == 5
    assert words["SCHEMA_ATTR_LIST"] == 15 and words["SCHEMA_ATTR_TEXT_CODES"] == 16


PASS3_RULE_ZERO = [
    # (W2-GEN: a cv reading and a hook take roles too (F2a S8), so the message names four types)
    ("roles on a number", param(roles=["classifier"]),
     "roles belongs to type cv / estimator / estimator_list / hook"),
    ("distributions on an estimator", est_param(distributions=True), "distributions belongs to type param_grid"),
    ("roles are role words", est_param(roles=["LogisticRegression"]), "roles is a nonempty list of role words"),
    ("role_text needs roles", est_param(roles=None), "role_text goes with roles"),
    ("need texts per need", est_param(need_texts={"decision_function": "x"}), "one text for each of needs"),
    ("needs names", est_param(needs=["Predict Proba"], need_texts={"Predict Proba": "x"}), "capability names"),
    ("needs are R1's", est_param(needs=["predict_log_proba"], need_texts={"predict_log_proba": "x"}),
     "capability names"),
    ("fitted values", est_param(fitted="copy"), "fitted 'copy'"),
    ("prefit_when with prefit", est_param(fitted="prefit", prefit_when={"param": "cv", "in": ["prefit"]}),
     "prefit_when goes with fitted \"clone\""),
    ("value names estimator", est_param(value="None"), "value types include estimator"),
    ("default_estimator keys", est_param(default_estimator={"name": "L", "kw": {}}), "unknown key 'kw'"),
    ("default_estimator default", est_param(default_estimator={"name": "L"}, default="x",
                                            kind_texts=["a", "a", "a", "", ""]), "\"default\": null"),
    ("allow words", param("estimators", type="estimator_list", value="estimator_list", default=None,
                          kind_texts=list(REFUSE5), allow=["drop", "skip"]), "allow lists drop / passthrough"),
    ("nested placeholder only in role texts", param(kind_texts=["{nested}", "", "", "", ""]), "placeholder {nested}"),
]


@pytest.mark.parametrize("what,p,want", PASS3_RULE_ZERO, ids=[c[0] for c in PASS3_RULE_ZERO])
def test_pass3_reading_rule_zero(what, p, want):
    if "roles" in p and p["roles"] is None:
        del p["roles"]
    found = problems(est([p, param("cv", type="enum", value="str", default="x", spellings={"x": 0}, enum_text="e",
                                   stage="construct")]))
    assert any(want in x for x in found), found


def test_pass3_readings_accepted():
    lst = param("estimators", type="estimator_list", value="estimator_list", default=None, stage="construct",
                kind_texts=list(REFUSE5), named=True, allow=["drop", "passthrough"], roles=["regressor"],
                role_text="ValueError: {nested} is not a regressor")
    grid = param("param_grid", type="param_grid", value="dict|list", default=None, required=True, stage="construct")
    del grid["kind_texts"]
    scorer = param("scoring", type="scorer", value="str|list|dict|estimator|None", default=None, multi=True,
                   stage="construct", kind_texts=["TypeError: no {type}"] * 3 + ["", ""])
    cv = param("cv", type="cv", value="int|estimator|None", default=None, stage="construct",
               kind_texts=["", "TypeError: no {type}", "TypeError: no {type}", "TypeError: no {repr}", ""])
    prog = param("model", type="program", value="str", default=None, stage="construct", required=True,
                 kind_texts=["TypeError: no {type}"] * 3 + ["", "TypeError: no None"])
    e = est([est_param(default_estimator={"name": "LogisticRegression", "params": {"C": 1.0}},
                       prefit_when={"param": "cv", "in": ["prefit"]}),
             lst, grid, scorer, cv, prog])
    e["signature"] = [p["name"] for p in e["params"]]
    assert problems(e) == []
    # role_text / need_texts are optional (lane R1 D3: the reader's own words)
    bare = est([est_param(role_text=None, need_texts=None)])
    for key in ("role_text", "need_texts"):
        del bare["params"][0][key]
    assert problems(bare) == []
    spl = est([param("cv", type="cv", value="int|estimator|None", default=None, stage="construct",
                     kind_texts=list(REFUSE5))])
    assert problems(spl) == []


def test_pass3_kind_texts_of_the_handle_kinds():
    # lane R1 D2: a handle given to a reading that takes none is refused in the reader's words; the table gives kinds
    # 8 / 9 no text unless the JSON does (the 160 estimators' kind texts unchanged)
    plain = gen.kind_texts(param())
    assert len(plain) == 10 and plain[8] == "" and plain[9] == ""
    given = gen.kind_texts(param(kind_texts=list(NONE5) + ["", "", "", "TypeError: no {repr}"]))
    assert given[8] == "TypeError: no {repr}" and given[9] == ""
    # C48 (lane R1 D6): a param_grid given by name is refused by the reader: no kind text
    assert gen.kind_texts({"name": "param_grid", "type": "param_grid", "value": "dict"}) == [""] * 10
    lines = emitted(est([param()])).split("\n")
    # (lane schema-compact: one schema_kind_texts row per param, its last two slots kinds 8 / 9)
    rows = [x for x in lines if x.startswith("    schema_kind_texts(p0, e.name, ")]
    assert len(rows) == 1 and rows[0].endswith(', "", "")'), lines
    assert not any(".kind_texts[" in x for x in lines)


def test_pass3_reading_emission():
    e = est([est_param(default_estimator={"name": "LogisticRegression", "params": {"C": 0.5, "penalty": "l2"}},
                       prefit_when={"param": "cv", "in": ["prefit"]}),
             param("cv", type="enum", value="str", default="x", spellings={"x": 0}, enum_text="e",
                   stage="construct")])
    lines = emitted(e).split("\n")
    # lane R1 D3's field names
    assert "    p0.est_roles.append(SCHEMA_ESTIMATOR_CLASSIFIER)" in lines
    assert "    p0.est_role_text = String(SCHEMA_TEXT_T_ESTIMATOR_ROLE)" in lines
    assert '    p0.est_needs.append("predict_proba")' in lines
    assert "    p0.est_need_texts.append(String(SCHEMA_TEXT_T_ESTIMATOR_NEED_PREDICT_PROBA))" in lines
    assert '    p0.est_default_name = "LogisticRegression"' in lines
    assert '    p0.est_default_keys.append("C")' in lines
    assert '    p0.est_default_values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.5, String("")))' in lines
    assert '    p0.est_default_values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("l2")))' in lines
    assert "    p0.est_prefit_when = 0" in lines and e["_conds"][0]["param"] == 1
    # (lane schema-compact: kinds 8 / 9 are the row's last two slots)
    assert all(x.endswith(', "", "")') for x in lines if x.startswith("    schema_kind_texts(p0, "))
    assert not any(".kind_texts[" in x for x in lines)
    quiet = est([est_param(need_texts={"predict_proba": ""})])
    assert '    p0.est_need_texts.append(String(""))' in emitted(quiet).split("\n")
    lst = param("estimators", type="estimator_list", value="estimator_list", default=None, stage="construct",
                kind_texts=list(REFUSE5), named=True, allow=["passthrough"], roles=["splitter"])
    lines = emitted(est([lst])).split("\n")
    assert "    p0.est_named = True" in lines and "    p0.est_allow_passthrough = True" in lines
    assert "    p0.est_allow_drop = True" not in lines
    assert "    p0.est_roles.append(SCHEMA_ESTIMATOR_SPLITTER)" in lines
    prefit = est([est_param(fitted="prefit")])
    assert "    p0.est_prefit = True" in emitted(prefit).split("\n")
    multi = param("scoring", type="scorer", value="str|estimator", default=None, multi=True, kind_texts=list(REFUSE5))
    assert "    p0.scorer_multi = True" in emitted(est([multi])).split("\n")


def test_pass3_manifest_reading():
    m = gen.manifest_param(est_param(fitted="prefit", default_estimator={"name": "L"}), False)
    assert m["reading"] == "estimator" and m["roles"] == ["classifier"] and m["needs"] == ["predict_proba"]
    assert m["fitted"] == "prefit" and m["default_estimator"] == {"name": "L", "params": {}}
    assert "role_text" not in m and "need_texts" not in m
    assert "reading" not in gen.manifest_param(param(), False)


def test_pass3_estimator_refs():
    target = est([param("C")], name="LogisticRegression")
    meta = est([est_param(default_estimator={"name": "LogisticRegression", "params": {"C": 1.0, "D": 2}})],
               name="M", _file="m.json")
    del gen._PROBLEMS[:]
    gen.check_estimator_refs([target, meta])
    assert len(gen._PROBLEMS) == 1 and "names 'D', not a parameter of LogisticRegression" in gen._PROBLEMS[0]
    del gen._PROBLEMS[:]
    gen.check_estimator_refs([dict(meta, params=[est_param(default_estimator={"name": "Gone"})])])
    assert any("default_estimator names 'Gone'" in x for x in gen._PROBLEMS)


def test_pass3_spec_role_skip_and_offer():
    spec = full_est([param()], role="spec", methods=[])
    assert gen.skip_reason(spec) == "spec"
    entry = gen.conformance_entry(spec)
    assert entry == {"name": "T", "fixture": "shared", "skip": "spec", "construct": []}  # splitters / specs construct with their schema values (lane SFIX-CORE)
    assert gen.SKIP_KINDS["spec"] == 4  # (the C smoke's code: capi/tests/conformance_load.h, checked word by word above)
    assert offer.estimator_reason({"name": "RBF", "routed": True, "role": "spec", "methods": []}) is None
    assert gen.skip_reason(full_est([param()], role="splitter", methods=[])) == "spec"


def method_problems(e, m):
    del gen._PROBLEMS[:]
    gen.check_method(e, m, "T")
    return without_doc_gaps(gen._PROBLEMS)


def without_doc_gaps(found):
    """The problems but the missing help texts: a fixture method states one rule and no prose (the rule itself:
    `test_a_method_its_parameters_and_outputs_need_help`)."""
    return [x for x in found if not re.search(r"has no doc(: write|\b.* has no text in )", x)]


def test_a_method_says_whether_it_changes_its_estimator():
    # lane w937a (SchemaMethod.changes_state): derived for a fit and an answer that is the estimator; stated for the rest,
    # on the method or by its name at the top of its file; a method of a changing name that says nothing is refused
    e = est([])
    named = est([], _changes_state={"load_state_dict": True, "step": False})
    fit = {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]"], "output": "self"}
    listed = {"name": "eval", "op": "PREDICT", "inputs": [], "outputs": [{"name": "self", "kind": "self"}]}
    keys = {"name": "load_state_dict", "op": "PREDICT", "inputs": [], "outputs": [{"name": "keys", "kind": "data"}]}
    step = dict(keys, name="step")
    assert gen.method_changes_state(e, fit) and gen.method_changes_state(e, listed)
    assert not gen.method_changes_state(e, keys) and gen.method_changes_state(named, keys)
    assert not gen.method_changes_state(named, step) and gen.method_changes_state(named, dict(step, changes_state=True))
    for owner, m, bad in ((e, fit, ""), (named, keys, ""), (named, step, ""), (e, dict(keys, changes_state=True), ""),
                          (e, dict(keys, name="weigh"), ""), (e, keys, "says whether it changes it"),
                          (e, dict(fit, changes_state=True), "is derived"),
                          (e, dict(keys, changes_state=1), "is true or false")):
        del gen._PROBLEMS[:]
        gen.check_changes_state(owner, m, "T")
        assert (bad in " | ".join(gen._PROBLEMS)) if bad else gen._PROBLEMS == [], (m, gen._PROBLEMS)
    del gen._PROBLEMS[:]
    doc = {"changes_state": {"load_state_dict": True}, "estimators": [{"methods": [keys]}]}
    assert gen.check_file_changes_state(doc, "t.json") == {"load_state_dict": True} and gen._PROBLEMS == []
    gen.check_file_changes_state(dict(doc, changes_state={"fit": True}), "t.json")
    assert any("no method of the file reads" in x for x in gen._PROBLEMS), gen._PROBLEMS
    # lane w1438: under one setting alone; the compiled word stays false (a Session would take every such state over)
    draws = {"name": "transform", "op": "TRANSFORM", "inputs": ["X:F32[n,d]"], "output": "F32[n,k]",
             "changes_state_when": {"param": "posterior", "not_in": [False]}}
    owner = dict(e, params=[{"name": "posterior"}])
    assert not gen.method_changes_state(owner, draws)
    for m, bad in ((draws, ""), (dict(draws, changes_state_when={"param": "gone", "not_in": [False]}), "a parameter of the class"),
                   (dict(draws, changes_state_when={"param": "posterior", "in": [True]}), "a parameter of the class"),
                   (dict(draws, changes_state_when=True), "a parameter of the class"),
                   (dict(draws, changes_state=True), "always changes its estimator")):
        del gen._PROBLEMS[:]
        gen.check_changes_state(owner, m, "T")
        assert (bad in " | ".join(gen._PROBLEMS)) if bad else gen._PROBLEMS == [], (m, gen._PROBLEMS)


def test_a_method_its_parameters_and_outputs_need_help():
    del gen._PROBLEMS[:]
    gen.check_method(est([]), {"name": "weigh", "op": "PREDICT", "inputs": ["X:F32[n,d]"],
                               "outputs": [{"name": "w", "dtype": "F32", "shape": "[n]"}]}, "T")
    said = " | ".join(gen._PROBLEMS)
    assert "has no doc and 'weigh' has no text" in said and "output 'w' has no doc" in said, said


KNEIGHBORS = {"name": "kneighbors", "op": "PREDICT", "query": 3, "inputs": ["X:F32[n,d]"],
              "params": [param("n_neighbors", value="int|None", default=None, pack={"option": 0},
                               kind_texts=["", "", "", "no", ""])],
              "outputs": [{"name": "distances", "dtype": "F32", "shape": "[n,k]"},
                          {"name": "indices", "dtype": "I64", "shape": "[n,k]"}]}
RADIUS = {"name": "radius_neighbors", "op": "PREDICT", "query": 5, "inputs": ["X:F32[n,d]"],
          "outputs": [{"name": "distances", "kind": "data", "dtype": "F64", "block": "SCALARS+1"},
                      {"name": "indices", "kind": "data", "dtype": "I64", "shape": "[m]", "block": "SCALARS+2"}]}


def test_pass3_several_outputs():
    e = est([param()], role="regressor")
    assert method_problems(e, KNEIGHBORS) == [] and method_problems(e, RADIUS) == []
    assert any("\"outputs\" replaces \"output\"" in x for x in method_problems(e, dict(KNEIGHBORS, output="F32[n]")))
    bad = dict(KNEIGHBORS, outputs=[{"name": "d", "dtype": "F32", "shape": "[n,k]"},
                                    {"name": "s", "kind": "scalar", "dtype": "F64", "shape": "[n]"},
                                    {"name": "d", "dtype": "U8", "shape": "[n]", "block": "SCALARS"}])
    found = method_problems(e, bad)
    # (genfix round 5: the name rule's words now say a RESULT field may hold dots and capitals: "name is an identifier
    # (...), once per method")
    for want in ("a scalar output has no shape", "name is an identifier", "dtype 'U8'",
                 "names its export \"block\"", "at most two dst outputs"):
        assert any(want in x for x in found), (want, found)
    mixed = dict(KNEIGHBORS, outputs=[KNEIGHBORS["outputs"][0], RADIUS["outputs"][0]])
    assert any("all \"data\"" in x for x in method_problems(e, mixed))
    no_block = dict(RADIUS, outputs=[{"name": "r", "kind": "data", "dtype": "F64"}])
    assert any("names its export \"block\"" in x for x in method_problems(e, no_block))
    with_y = dict(KNEIGHBORS, inputs=["X:F32[n,d]", "y:F32[n]"])
    assert any("a method reading y has one dst output" in x for x in method_problems(e, with_y))
    words = gen.method_words(KNEIGHBORS, dict(ABI, OP_PREDICT=4))
    assert words[3] == gen.OUTPUT_FORMS["rows"] and words[4] == ABI["F32"]
    assert gen.method_words(RADIUS, ABI)[3] == 3  # SCHEMA_OUTPUT_RESULT (lane R1 D9)
    # lane R1 D8 / D9: (name, MEMBER dtype, rank, export block or -1)
    assert gen.output_words(KNEIGHBORS, ABI) == [("distances", 0, 2, -1), ("indices", 3, 2, -1)]
    abi = dict(ABI, BLOCK_SCALARS=70)
    assert gen.output_words(RADIUS, abi) == [("distances", 1, 1, 71), ("indices", 3, 1, 72)]
    assert gen.output_words({"outputs": [{"name": "v", "kind": "scalar", "dtype": "F64"}]}, ABI) == [("v", 1, 0, -1)]
    # lane RECONCILE: the second dst output is written in a MEMBER dtype (core/member_host_door.mojo `_second_open`
    # refuses -1), and a member output has at most two axes (a MemberMatrix)
    labels2 = dict(KNEIGHBORS, outputs=[KNEIGHBORS["outputs"][0], dict(KNEIGHBORS["outputs"][1], dtype="labels")])
    assert any("the second output is written in a dtype" in x for x in method_problems(e, labels2))
    # (genfix round 6: output 0 may be rank 3 since lane wire-gen A3.2 ([n,t,f] written as n x (t * f)); a SECOND
    # output of three axes is still refused)
    cube = dict(KNEIGHBORS, outputs=[KNEIGHBORS["outputs"][0], dict(KNEIGHBORS["outputs"][1], shape="[n,k,j]")])
    assert any("at most two axes" in x for x in method_problems(e, cube))


def test_notice_constants_from_the_core():
    # lane RECONCILE: the C notice channel's constants are read from core/member_notices.mojo and
    # core/member_notice_category.mojo (the repository's own files), never written by hand
    lines = gen.notice_lines()
    for want in ("#define MOJOLEARN_NOTICE_WORDS 3", "#define MOJOLEARN_NOTICE_UMAP_NEIGHBORS 20",
                 "#define MOJOLEARN_NOTICE_FOREST 1", "#define MOJOLEARN_NOTICE_CATEGORY_USER 1",
                 "#define MOJOLEARN_NOTICE_CATEGORY_RUNTIME 2", "#define MOJOLEARN_NOTICE_CATEGORY_UNDEFINED_METRIC 3"):
        assert want in lines, want
    assert not any("MOJOLEARN_NOTICE_CATEGORY_" in x and "CATEGORY_CATEGORY" in x for x in lines)


def test_error_identifiers_from_the_core(tmp_path):
    # lane w1212: the identifiers, their class words and their marks are read from core/error_identifiers.mojo; every mark
    # is still said by the file its row names (the repository's own files)
    rows = gen.error_identifier_rows()
    assert rows["INVALID_ARGUMENT"]["number"] == 1 and rows["INTERNAL"]["number"] == 9
    assert "TypeError" in rows["INVALID_ARGUMENT"]["kinds"] and rows["NOT_FITTED"]["kinds"] == ["NotFittedError"]
    assert "supported" in rows["UNSUPPORTED_GRADIENT"]["fields"] and rows["INTERNAL"]["kinds"] == []
    assert sorted(r["number"] for r in rows.values()) == list(range(1, len(rows) + 1))
    assert any(x.startswith('#define MOJOLEARN_ERROR_NOT_FITTED "NOT_FITTED" ') for x in gen.error_lines())
    # a helper reworded without its row, and a mark of no identifier
    text = gen.ERROR_IDENTIFIERS.read_text()
    for old, new in (("|has no derivative rule ", "|has no rule at all "),
                     ('"NOT_CONVERGED|-|-|decomposition', '"NOT_SETTLED|-|-|decomposition')):
        assert old in text
        bad = tmp_path / "error_identifiers.mojo"
        bad.write_text(text.replace(old, new))
        with pytest.raises(gen.SchemaError):
            gen.error_identifier_rows(bad)


def test_pass3_outputs_emission_and_manifest():
    e = full_est([param()], methods=[KNEIGHBORS])
    e["_methods"] = [gen.method_words(KNEIGHBORS, ABI)]
    e["_outputs"] = {"kneighbors": gen.output_words(KNEIGHBORS, ABI)}
    lines = gen.estimator_lines(0, e, NamedTexts(), [], [])
    for want in ('    m0.out_names.append("distances")', '    m0.out_names.append("indices")',
                 "    m0.out_dtypes.append(3)", "    m0.out_ranks.append(2)", "    m0.out_blocks.append(-1)"):
        assert want in lines, want
    m = gen.manifest_method(KNEIGHBORS)
    assert m["output"] == {"form": "rows", "dtype": "F32", "shape": "[n,k]", "role": "values"}
    assert [o["name"] for o in m["outputs"]] == ["distances", "indices"]
    assert gen.manifest_method(RADIUS)["output"]["form"] == "result"
    # (W2-GEN, decision (m): several outputs are offered through the RESULT form, offer.call_form)
    assert offer.method_reason(m) is None and offer.call_form(m) == "result"
    one = gen.manifest_method(dict(KNEIGHBORS, outputs=KNEIGHBORS["outputs"][:1]))
    assert offer.method_reason(one) is None
    text = gen.c_text([e], 7)
    assert "-> (distances F32[n,k], indices I64[n,k])" in text


def test_pass3_available_when():
    lof = est([param("novelty", type="truthy", value="bool", default=False)], role="outlier_detector")
    m = {"name": "predict", "op": "PREDICT", "inputs": ["X:F32[n,d]"], "output": "I32[n]",
         "available_when": {"param": "novelty", "truthy": True},
         "available_text": "AttributeError: This 'LocalOutlierFactor' has no attribute 'predict'"}
    assert method_problems(lof, m) == []
    no_text = {k: v for k, v in m.items() if k != "available_text"}
    assert method_problems(lof, no_text) == []  # lane R1 D7: "" -> the reader's AttributeError words
    no_cond = {k: v for k, v in m.items() if k != "available_when"}
    assert any("available_text goes with available_when" in x for x in method_problems(lof, no_cond))
    selfish = dict(m, available_when={"param": "@self", "truthy": True})
    assert any("\"@self\" outside a parameter" in x for x in method_problems(lof, selfish))
    data = dict(m, available_when={"all": [{"param": "novelty", "truthy": True}, {"input": "y"}]})
    assert any("available_when reads the parameters only" in x for x in method_problems(lof, data))
    e = full_est(lof["params"], role="outlier_detector", methods=[m])
    e["_methods"] = [gen.method_words(m, ABI)]
    lines = gen.estimator_lines(0, e, NamedTexts(), [], [])
    assert "    m0.available_when = 0" in lines
    assert "    m0.available_text = String(SCHEMA_TEXT_T_METHOD_PREDICT_UNAVAILABLE)" in lines
    assert "    var c0 = SchemaCond(SCHEMA_COND_TRUTHY, 0)" in lines
    assert gen.manifest_method(m)["conditional"] is True
    e = full_est(lof["params"], role="outlier_detector", methods=[no_text])
    e["_methods"] = [gen.method_words(no_text, ABI)]
    assert not any("available_text" in x for x in gen.estimator_lines(0, e, NamedTexts(), [], []))


def test_pass3_x_less_calls():
    gpr = est([param()], role="regressor")
    sample = {"name": "sample_y", "op": "PREDICT", "query": 2, "inputs": [], "output": "F32[n,s]",
              "params": [param("n_samples", value="int", default=1, pack={"option": 0})]}
    assert method_problems(gpr, sample) == []
    assert gen.method_words(sample, ABI)[2] & gen.INPUT_BITS["no_x"]
    y_only = {"name": "lml", "op": "SCORE", "inputs": ["y:F32[n]"], "output": "F64"}
    assert method_problems(gpr, y_only) == []
    fit = {"name": "fit", "op": "FIT", "inputs": ["y:F32[n]"], "output": "self"}
    assert any("a fit without X" in x for x in method_problems(gpr, fit))
    assert any("unknown key 'sparse_x'" in x for x in method_problems(gpr, dict(sample, sparse_x=True)))


def test_pass3_call_words_and_method_keywords_disjoint():
    # spec 9.1 D10: a method's keyword option words are summed with the state's call_option words
    tile = param("tile", stage="call", pack={"call_option": 1})
    m = {"name": "kneighbors", "op": "PREDICT", "inputs": ["X:F32[n,d]"], "output": "F32[n,k]",
         "params": [param("k", value="int|None", default=None, pack={"option": 1}, kind_texts=["", "", "", "no", ""])]}
    e = est([tile], methods=[m], _file="t.json")
    del gen._PROBLEMS[:]
    gen.check_estimator(e, {"devices": ["cpu"]})
    assert any("both a constructor call_option and a kneighbors keyword's" in x for x in gen._PROBLEMS)
    m["params"][0]["pack"] = {"option": 0}
    del gen._PROBLEMS[:]
    gen.check_estimator(e, {"devices": ["cpu"]})
    assert without_doc_gaps(gen._PROBLEMS) == []


def test_pass3_aux_lent():
    # lane R1 D11: an estimator whose member reads the C path's aux lending says so
    seeds = param("seeds", type="array", value="array|None", default=None, pack={"aux": 0})
    e = est([seeds], aux_lent=True, _file="t.json")
    del gen._PROBLEMS[:]
    gen.check_estimator(e, {"devices": ["cpu"]})
    assert gen._PROBLEMS == []
    for bad, want in ((est([param()], aux_lent=True, _file="t.json"), "an array param packed"),
                      (est([seeds], _file="t.json"), "needs \"aux_lent\": true"),
                      (est([seeds], aux_lent=1, _file="t.json"), "aux_lent takes true")):
        del gen._PROBLEMS[:]
        gen.check_estimator(bad, {"devices": ["cpu"]})
        assert any(want in x for x in gen._PROBLEMS), gen._PROBLEMS
    assert "    e.aux_lent = True" in gen.estimator_lines(0, full_est([seeds], aux_lent=True), NamedTexts(), [], [])


def test_a_fit_takes_labels_never_class_codes():
    # (a fit declared on bare class codes could only refuse the labels a caller gives; a score or an inverse_transform
    # may read codes)
    words = "a fit's class codes are"
    for op, name in (("FIT", "fit"), ("PARTIAL_FIT", "partial_fit")):
        for codes in ("y:I32codes[n]", "y:I32codes[n]?"):
            bad = {"name": name, "op": op, "inputs": ["X:F32[n,d]", codes], "output": "self"}
            assert any(words in x for x in method_problems(est([param()]), bad)), (op, codes)
        good = {"name": name, "op": op, "inputs": ["X:F32[n,d]", "y:labels[n]"], "output": "self"}
        assert not any(words in x for x in method_problems(est([param()]), good)), op
    score = {"name": "score", "op": "SCORE", "inputs": ["X:F32[n,d]", "y:I32codes[n]"], "output": "F64"}
    assert not any(words in x for x in method_problems(est([param()]), score))


def test_pass3_list_and_text_attributes():
    abi = dict(ABI, BLOCK_COEF=60, BLOCK_SCALARS=70, U8=4)
    coefs = {"name": "coefs_", "block": "COEF", "list": {"count_at": 2, "step": 2, "dtypes": ["F32", "F64"]},
             "shape": "[a,b]", "dtype": "F32", "doc": "C."}
    words = gen.attribute_words(coefs, abi)
    assert words[:2] == (15, 60)
    assert (words[5]["list_count"], words[5]["list_count_at"], words[5]["list_step"]) == (0, 2, 2)
    assert words[5]["list_dtypes"] == [0, 1]
    graph = dict(coefs, name="graph_", list={"count": 3}, shape="[m]")
    words = gen.attribute_words(graph, abi)
    assert words[0] == 15 and (words[5]["list_count"], words[5]["list_step"], words[5]["list_dtypes"]) == (3, 1, [])
    for bad in ({"count": 0}, {"count": 2, "count_at": 1}, {"step": 2}, {"size": 2}, {"count": 2, "step": 0},
                {"count": 2, "dtypes": ["X"]}):
        with pytest.raises(gen.SchemaError):
            gen.attribute_words(dict(coefs, list=bad), abi)
    model = {"name": "model_", "block": "SCALARS+4", "dtype": "text", "shape": "[s]", "doc": "M.",
             "text_codes": ["STM", "OTM"]}
    words = gen.attribute_words(model, abi)
    assert words[:2] == (16, 74) and words[4] == 5 and words[5]["names"] == ["STM", "OTM"]
    for bad in (dict(model, row=0), dict(model, text_codes="STM"), dict(model, shape="[a,b]"),
                {k: v for k, v in model.items() if k != "text_codes"}):
        with pytest.raises(gen.SchemaError):
            gen.attribute_words(bad, abi)
    with pytest.raises(gen.SchemaError):
        gen.attribute_words(dict(coefs, text_codes=["a"]), abi)
    e = full_est([param()], attributes=[model, coefs])
    e["_attributes"] = [gen.attribute_words(model, abi), gen.attribute_words(coefs, abi)]
    lines = gen.estimator_lines(0, e, NamedTexts(), [], [])
    for want in ('    a0.texts.append("STM")', "    a1.list_count = 0", "    a1.list_count_at = 2",
                 "    a1.list_step = 2", "    a1.list_dtypes.append(1)"):
        assert want in lines, want
    assert not any(x.startswith("    a0.list_") for x in lines)
    del gen._PROBLEMS[:]
    gen.check_attribute(e, dict(coefs, row=1), "T")
    assert any("not ['row', 'list']" in x for x in gen._PROBLEMS)


def test_genfix3_meta_result_attribute():
    # lane GENFIX3 (AUDIT-W2-GEN FOR GENFIX (a)): a meta-estimator's RESULT attribute: no c_pending (adapters offer it
    # through mojolearn_estimator_result), the core's attribute reader refuses it naming that call
    a = {"name": "cv_results_", "result": True, "shape": "scalar", "dtype": "F64", "doc": "C."}
    words = gen.attribute_words(a, ABI)
    assert words[0] == gen.ATTR_SOURCES["pending"]
    assert words[5]["text"] == ("NotImplementedError: mojolearn core C API: cv_results_ is a RESULT: read it with "
                                "mojolearn_estimator_result(state, 'cv_results_')")
    e = full_est([param()], attributes=[a])
    e["_family_name"] = "ENSEMBLE"
    del gen._PROBLEMS[:]
    gen.check_attribute(e, a, "T")
    assert gen._PROBLEMS == []
    for bad, want in ((dict(a, c_pending="NotImplementedError: x"), "exactly one source"),
                      (dict(a, result="yes"), "result takes true")):
        del gen._PROBLEMS[:]
        gen.check_attribute(e, bad, "T")
        assert any(want in x for x in gen._PROBLEMS), gen._PROBLEMS
    e["_family_name"] = "LINEAR"
    del gen._PROBLEMS[:]
    gen.check_attribute(e, a, "T")
    assert any("result takes true, on a meta-estimator's attribute" in x for x in gen._PROBLEMS)
    # a causal learner's fitted models are answered so too, by these names and in that family alone
    held = dict(a, name="models_", shape="[m]", dtype="I64")
    for family, attribute, passes in (("CAUSAL", held, True), ("CAUSAL", a, False), ("LINEAR", held, False)):
        e["_family_name"] = family
        del gen._PROBLEMS[:]
        gen.check_attribute(e, attribute, "T")
        assert (gen._PROBLEMS == []) == passes, gen._PROBLEMS


FN_MANIFEST = {
    "functions": [
        {"name": "beta", "module": "metrics", "path": "metrics.beta", "doc": "B.", "c_pending": None,
         "signature": [{"name": "y_true", "array": True, "keyword_only": False},
                       {"name": "w", "array": True, "keyword_only": False},
                       {"name": "p", "array": False, "keyword_only": True}],
         "params": [{"name": "p", "value": "float", "default": 2.0, "keyword_only": True, "stage": "construct",
                     "doc": "P."}],
         "arrays": [{"name": "y_true", "role": "y_true", "dtypes": ["F64"], "cast": None, "shape": "[n]", "rank": 1,
                     "optional": False},
                    {"name": "w", "role": "weights", "dtypes": ["F64"], "cast": None, "shape": "[n]", "rank": 1,
                     "optional": True}],
         "outputs": [{"name": "score", "kind": "scalar", "dtype": "F64", "shape": None, "rank": 0}]},
        {"name": "fftfreq", "module": "fft", "path": "fft.fftfreq", "doc": "F.", "c_pending": None,
         "signature": [], "params": [], "arrays": [], "outputs": []},
        {"name": "digest", "module": "", "path": "digest", "doc": "D.", "c_pending": None,
         "signature": [], "params": [], "arrays": [], "outputs": []},
        {"name": "later", "module": "metrics", "path": "metrics.later", "doc": "L.",
         "c_pending": "NotImplementedError: owed", "signature": [], "params": [], "arrays": [], "outputs": []}],
    "constants": [{"module": "astro", "name": "GM_EARTH", "value": 3.986004418e14, "doc": "G."},
                  {"module": "resample", "name": "METHODS", "value": {"percentile": 0, "two-sided": 1}, "doc": "M."},
                  {"module": "linalg_fast", "name": "EPILOGUES", "value": [[None, 0], ["bias", 1]], "doc": "E.",
                   "form": "pairs"},
                  {"module": "lowbit", "name": "FORMATS", "value": ["float32", "int8"], "doc": "F."},
                  {"module": "models.config", "name": "POSITION_CEILING", "value": 8192, "doc": "P."}]}


def test_pass3_r_functions_and_constants():
    assert r_template.module_env("models.config") == "models_config" and r_template.module_env("fft") == "fft_fns"
    assert r_template.r_value(None) == "NULL" and r_template.r_value(8192) == "8192L"
    assert r_template.r_value(["a", "b"]) == 'c("a", "b")' and r_template.r_value([[None, 0]]) == "list(list(NULL, 0L))"
    assert r_template.r_value({"two-sided": 0}) == 'list("two-sided" = 0L)'
    f = FN_MANIFEST["functions"][0]
    assert r_template.function_formals(f) == "y_true, w = NULL, ..., p = 2.0"
    text = "\n".join(r_template.functions_r(FN_MANIFEST))
    for want in ('metrics <- new.env(parent = emptyenv())', 'fft_fns <- new.env(parent = emptyenv())',
                 'metrics$beta <- function(y_true, w = NULL, ..., p = 2.0) .ml_function_call("metrics.beta", '
                 # (lane adapters-cost, 2026-12-08: R sends only the values the caller gave; the core owns defaults)
                 'list(y_true = y_true, w = w), list(p = p)[c(!missing(p))], list(...))',
                 'digest <- function(...) .ml_function_call("digest", list(), list(), list(...))',
                 'astro$GM_EARTH <- 398600441800000.0  # G.', 'linalg_fast$EPILOGUES <- list(list(NULL, 0L), '
                 'list("bias", 1L))', 'models_config$POSITION_CEILING <- 8192L  # P.',
                 'lockEnvironment(metrics, bindings = TRUE)',
                 '"metrics.beta" = list(arrays = c("y_true", "w"), outputs = c(score = '
                 '"scalar"))'):
        assert want in text, want
    assert "metrics$later" not in text and '"metrics.later"' not in text
    exports = r_template.function_exports(FN_MANIFEST)
    assert exports == ["metrics", "fft_fns", "astro", "resample", "linalg_fast", "lowbit", "models_config", "digest"]
    pages = r_template.function_pages(FN_MANIFEST)
    assert "\\docType{data}" in pages["metrics"] and "beta(y_true, w = NULL, ..., p = 2.0)" in pages["metrics"]
    assert "\\usage{\ndigest(...)\n}" in pages["digest"]
    assert r_template.functions_r({"functions": [], "constants": []}) == []
    e = {"params": [{"name": "estimator", "reading": "estimator"}, {"name": "C"}]}
    assert r_template.readings_data(e) == ',\n    readings = c(estimator = "estimator")'
    assert r_template.readings_data({"params": [{"name": "C"}]}) == ""


def test_pass3_mojo_functions_and_constants():
    # (wave 32, 383d3383ab) a nested estimator, alone or in a union with other forms, is offered as one `Value`
    # (Value.estimator / estimators / tree, or the union's scalar forms); was not offered, or offered as its one scalar
    assert mojo_template.param_type({"name": "e", "value": "estimator|None"}) == (mojo_template.MULTI, None)
    assert mojo_template.param_type({"name": "s", "value": "str|list|dict|estimator|None"}) == (
        mojo_template.MULTI, None)
    assert mojo_template.MULTI == "Value"
    # a union of array / dict / list forms only is still not offered (the default holds)
    assert mojo_template.param_type({"name": "u", "value": "dict|list|None"}) == (None, None)
    text = mojo_template.functions_text(FN_MANIFEST)
    for want in ('comptime FN_METRICS_BETA = "metrics.beta"', 'comptime FN_DIGEST = "digest"',
                 "comptime ASTRO_GM_EARTH: Float64 = 398600441800000.0",
                 "comptime MODELS_CONFIG_POSITION_CEILING: Int = 8192",
                 # lane w620c: a table constant is a function of its name (Mojo's nearest native form of its value)
                 "def RESAMPLE_METHODS() -> TreeValue:", '    t.dict(2)', '    t.text_value("percentile")',
                 "    t.integer(0)", "def LINALG_FAST_EPILOGUES() -> TreeValue:", "    t.none()",
                 "from mojo_api.member import TreeValue",
                 "'metrics.later': not served by the C library yet: NotImplementedError: owed"):
        assert want in text, want
    assert "FN_METRICS_LATER" not in text and "has no comptime form" not in text


def test_pass3_constant_rule_zero():
    del gen._PROBLEMS[:]
    good = {"module": "astro", "name": "GM_EARTH", "doc": "G.", "value": 1.0}
    assert gen.check_constant(good, "c") and gen._PROBLEMS == []
    for bad, want in ((dict(good, unit="m"), "unknown key 'unit'"), (dict(good, form="map"), "form 'map'"),
                      (dict(good, form="pairs", value=[[1]]), "list of [key, value]"),
                      # lane legacy-py: the provenance "python" key is retired
                      (dict(good, python="bindings/mojolearn/astro.py"), "unknown key 'python'"),
                      (dict(good, module="Astro"), "module is the public module path")):
        del gen._PROBLEMS[:]
        gen.check_constant(bad, "c")
        assert any(want in x for x in gen._PROBLEMS), (want, gen._PROBLEMS)


def test_pass3_constant_manifest_form():
    # (lane old-python-core r3 G: the value comparison with the old package's module is gone with it; the schema's
    # value is what the manifest carries)
    c = {"module": "x", "name": "C", "doc": "d.", "value": [[None, 0], ["x", 1]],
         "form": "pairs"}
    assert gen.manifest_constants([c]) == [{"module": "x", "name": "C", "value": [[None, 0], ["x", 1]],
                                            "doc": "d.", "form": "pairs"}]


def test_pass3_constant_rows(tmp_path, monkeypatch):
    # lane P3-W1-AUDIT: a dict constant built from rows another schema file holds ("rows": one source)
    (tmp_path / "src" / "core" / "schema" / "imports").mkdir(parents=True)
    (tmp_path / "src" / "core" / "schema" / "imports" / "t.json").write_text(
        '{"families": [{"model_type": "a", "tokenizer": "bpe", "note": "n1", "refused": true},'
        ' {"model_type": "b", "tokenizer": "sp", "note": "n2"}]}')
    monkeypatch.setattr(gen, "REPO", tmp_path)
    monkeypatch.setattr(gen, "SRC", tmp_path / "src", raising=False)  # the Mojo import root (2026-12-09)
    monkeypatch.setattr(gen, "SCHEMA_DIR", tmp_path / "src" / "core" / "schema")
    rows = {"file": "imports/t.json", "list": "families", "key": "model_type", "fields": ["tokenizer", "note"]}
    c = {"module": "m", "name": "F", "doc": "d.", "omitted": "the plan",
         "rows": rows}
    del gen._PROBLEMS[:]
    assert gen.check_constant(c, "c") and gen._PROBLEMS == []
    value = gen.constant_rows_value(rows, "c")
    assert value == {"a": ["bpe", "n1"], "b": ["sp", "n2"]} and gen._PROBLEMS == []
    for bad, want in ((dict(c, value={}), "two sources"), (dict(c, form="pairs"), "no form"),
                      (dict(c, rows=dict(rows, extra=1)), "unknown key 'extra'")):
        del gen._PROBLEMS[:]
        if gen.check_constant(bad, "c") and "rows" in bad:
            gen.constant_rows_value(bad["rows"], "c")
        assert any(want in x for x in gen._PROBLEMS), (want, gen._PROBLEMS)
    for bad_rows, want in ((dict(rows, file="../x.json"), "not a .json file"), (dict(rows, list="nope"), "no non-empty"),
                           (dict(rows, fields=["tokenizer", "missing"]), "lacks model_type"),
                           (dict(rows, fields=[]), "fields a non-empty list")):
        del gen._PROBLEMS[:]
        assert gen.constant_rows_value(bad_rows, "c") is None
        assert any(want in x for x in gen._PROBLEMS), (want, gen._PROBLEMS)


def test_generator_keys_are_skipped_and_authored_ones_refused(tmp_path):
    # lane P3-W1-AUDIT: a key starting with "_" is the generator's own (a dict checked twice carries `_conds`); a
    # schema FILE never holds one (parse_json refuses it: the one place a file is read)
    del gen._PROBLEMS[:]
    assert gen._keys({"name": "x", "_conds": [], "_request": 1}, {"name"}, "w") and gen._PROBLEMS == []
    gen._keys({"name": "x", "conds": []}, {"name"}, "w")
    assert any("unknown key 'conds'" in x for x in gen._PROBLEMS)
    del gen._PROBLEMS[:]
    (tmp_path / "s.json").write_text('{"estimators": [{"name": "T", "_conds": []}]}')
    gen.parse_json(tmp_path / "s.json")
    assert any("'_conds' starts with '_'" in x for x in gen._PROBLEMS), gen._PROBLEMS


def test_a_calls_dict_value_may_hold_underscored_keys(tmp_path):
    # lane w1031: torch's own `_step_count` in the state a verify test loads is data: let by inside a call's dict value,
    # and nowhere else
    def problems(doc):
        del gen._PROBLEMS[:]
        path = tmp_path / "t.json"
        path.write_text(json.dumps(doc))
        assert gen.parse_json(path) == doc
        found = list(gen._PROBLEMS)
        del gen._PROBLEMS[:]
        return found
    state = {"last_epoch": 1, "_step_count": 7, "_last_lr.0": 0.5}
    value = {"key": "state_dict", "kind": "dict", "dict": state}

    def call(**more):
        return {"lanes": [{"lane": "t", "calls": [dict({"method": "load_state_dict"}, **more)]}]}
    assert problems(call(values=[{"key": "n", "kind": "int", "integer": 1}, value])) == []
    assert problems({"lanes": [{"lane": "f", "function": "m.f", "values": [value]}]}) == []
    refused = "'_step_count' starts with '_'"
    for doc in (call(values=[dict(value, _step_count=7)]),               # beside the dict, a field of the value
                call(values=[value], _step_count=7),                    # a field of the call
                call(values=[dict(value, kind="tree")]),                # a value of another kind
                call(values=[dict(value, dict={"inner": state})]),      # an object inside the dict: no form of a value
                call(keywords=state),                                    # keywords name parameters
                {"lanes": [{"lane": "t", "values": [value]}]},           # values of nothing that is called
                {"lanes": [{"lane": "t", "construct": state}]}):
        found = problems(doc)
        assert len(found) == 1 and refused in found[0], (doc, found)
    # the rest of the file is still read: one key let by does not let by another
    assert len(problems(dict(call(values=[value]), _conds=[]))) == 1


def test_pass3_repository_constants():
    # the public constants of C_LIBRARY_PASS3_SPEC.md 1.6 (CONST 49), less linalg_fast.EPILOGUES, deleted 2026-12-16
    # with the fused-epilogue functions it named, and with scikit-learn's two tables of pairwise metric names (lane w743)
    del gen._PROBLEMS[:]
    # and, beside them, scipy.constants' names, a module of their own that tools/ops/gen_constants.py writes from NIST's
    # table (lane w1243): one constant is there by hand-checked value, the count is that tool's
    every = gen.load_constants()
    named = {c["name"]: c for c in every if c["module"] == "constants"}
    constants = [c for c in every if c["module"] != "constants"]
    assert gen._PROBLEMS == [] and len(constants) == 53
    assert named["c"]["value"] == 299792458.0 and {"g", "G"} <= set(named)  # (the speed of light, exact by definition)
    assert {"PAIRWISE_DISTANCE_FUNCTIONS", "PAIRWISE_KERNEL_FUNCTIONS"} == {
        c["name"] for c in constants if c["module"] == "metrics.pairwise"}
    # models.FAMILIES is made from core/schema/imports/hf_architectures.json (one source), in its row order
    families = next(c for c in constants if c["name"] == "FAMILIES")
    assert "rows" in families and list(families["value"])[:2] == ["llama", "smollm"]


# ---- pass 3 wave 1 (lane W1C-GEN: the wave's grammar; ~/mojolearn-evidence/briefs-20261206/wiring-contracts.md)

W1_ABI = dict(ABI, BLOCK_SCALARS=70, BLOCK_COEF=60, U8=4, OP_PARTIAL_FIT=8)


def test_w1_method_keyword_packs():
    # lanes N-SPLIT R2-1, M-GP R2-1 / R2-2, M-XDEC G1: split32 / count_tail / matrix_words on a method keyword, their
    # option words counted by method_options; a constructor-only pack stays refused
    m = {"name": "sample", "op": "PREDICT", "query": 2, "inputs": [], "output": "F32[n]", "params": [
        param("seed", pack={"split32": 0}), param("ks", type="int_list", value="list|None", default=None,
                                                  length=-1, pack={"count_tail": 2}, items="number"),
        param("W", type="array", value="array|None", default=None, pack={"matrix_words": 3})]}
    found = method_problems(est([]), m)
    assert not any("method keyword packs" in x for x in found), found
    assert gen.method_options(m) == 6
    bad = dict(m, params=[param("w", pack={"word": 1})])
    assert any("method keyword packs" in x for x in method_problems(est([]), bad))
    overlap = dict(m, params=[param("a", pack={"option": 1}), param("W", type="array", value="array|None",
                                                                     default=None, pack={"matrix_words": 0})])
    assert any("packed twice" in x for x in method_problems(est([]), overlap))
    # a none_flag_word counts toward the option words (M-GP R2-2)
    assert gen.method_options({"params": [param("t", pack={"option": 0}, none_flag_word=1)]}) == 2


def test_w1_count_tail_on_a_spec_estimator_param():
    # lane M-GP R2-3: a kernel spec's words after its count
    p = param("kernel", type="estimator", value="estimator|None", default=None, roles=["spec"],
              pack={"count_tail": 4})
    assert not any("count_tail packs" in x for x in problems(est([p])))
    assert any("count_tail packs" in x for x in problems(est([param(pack={"count_tail": 4})])))


def test_w1_attribute_sources():
    words = gen.attribute_words({"name": "Cs_", "new_words": {"from": 7, "count_at": 6}, "shape": "[m]",
                                 "dtype": "F64", "doc": "C."}, W1_ABI)
    assert words[0] == 17 and words[5]["arg0"] == 7 and words[5]["arg1"] == 6
    words = gen.attribute_words({"name": "C_", "block": "SCALARS", "at": 0, "repeat_rows_of": "COEF", "shape": "[t]",
                                 "dtype": "F64", "doc": "C."}, W1_ABI)
    assert words[:2] == (18, 70) and words[5]["arg1"] == 60
    words = gen.attribute_words({"name": "numeric_mode_", "mode_text": True, "shape": "scalar", "dtype": "text",
                                 "doc": "M."}, W1_ABI)
    assert words[0] == 19 and words[4] == 5
    words = gen.attribute_words({"name": "input_copied_", "fit_copied": True, "shape": "scalar", "dtype": "U8",
                                 "doc": "I."}, W1_ABI)
    assert words[0] == 20 and words[4] == 4
    words = gen.attribute_words({"name": "kernel_", "block": "SCALARS", "state": True, "shape": "scalar",
                                 "dtype": "I64", "doc": "K."}, W1_ABI)
    assert words[:2] == (21, 70)
    words = gen.attribute_words({"name": "c_", "block": "SCALARS", "shape": "[k,d,d]", "dtype": "F32", "doc": "C.",
                                 "shape_by_word": {"at": 6, "shapes": ["[k,d,d]", "[d,d]", "[k,d]", "[k]"]}}, W1_ABI)
    assert words[3] == 3 and words[5]["rank_at"] == 6 and words[5]["rank_by"] == [3, 2, 2, 1]
    for bad in ({"name": "m", "mode_text": True, "shape": "scalar", "dtype": "F64", "doc": "M."},
                {"name": "s", "block": "SCALARS", "shape": "[k]", "dtype": "F32", "doc": "S.",
                 "shape_by_word": {"at": 6, "shapes": ["[d]"]}}):
        with pytest.raises(gen.SchemaError):
            gen.attribute_words(bad, W1_ABI)
    e = full_est([param()], attributes=[{"name": "c_", "block": "SCALARS", "shape": "[k,d,d]", "dtype": "F32",
                                          "doc": "C.", "shape_by_word": {"at": 6, "shapes": ["[k,d,d]", "[k]"]}}])
    e["_attributes"] = [gen.attribute_words(a, W1_ABI) for a in e["attributes"]]
    text = "\n".join(gen.estimator_lines(0, e, NamedTexts(), [], []))
    assert "a0.rank_at = 6" in text and "a0.rank_by.append(3)" in text and "a0.rank_by.append(1)" in text


def test_w1_param_keys():
    arr = param("inducing_points", type="array", value="array|None", default=None, pack={"aux": 0},
                ndim_text="must be 2-D, got ({array_cols},)")
    assert not problems(est([arr], aux_lent=True))
    assert "p0.ndim_text = String(SCHEMA_TEXT_T_INDUCING_POINTS_NDIM)" in emitted(est([arr], aux_lent=True))
    assert any("ndim_text refuses" in x for x in problems(est([param(ndim_text="x")])))
    only = param("learning_method", fit_only=True)
    assert not problems(est([only])) and "p0.fit_only = True" in emitted(est([only]))
    calls = param("n_neighbors", stage="call", call_methods=["predict", "nope"])
    e = est([calls], methods=[{"name": "predict", "op": "PREDICT", "inputs": ["X:F32[n,d]"], "output": "F32[n]"}])
    assert any("call_methods" in x for x in problems(e))


def test_w1_const_name_keeps_a_case_twin_apart():
    # functions/tsa.json kpss_test's d and D (lane W1C-GEN: SCHEMA_TEXT_..._D_KIND6 was given two texts)
    e = est([param("d"), param("D")])
    assert gen.const_name(e, e["params"][0], "KIND6") != gen.const_name(e, e["params"][1], "KIND6")
    assert gen.const_name(e, e["params"][0], "KIND6") == "SCHEMA_TEXT_T_D_KIND6"  # the lower-case name unchanged


NAMES_METHOD = {"name": "get_feature_names_out", "op": "NAMES", "inputs": [],
                "names": {"attribute": "components_", "axis": 0},
                "params": [param("input_features", type="ignored", stage="call", value="list|None", default=None,
                                 items="text")]}


def test_w1_names_method():
    comp = {"name": "components_", "block": "FAMILY", "shape": "[c,d]", "dtype": "F32", "doc": "C."}
    e = est([], attributes=[comp])
    assert method_problems(e, NAMES_METHOD) == []
    assert any("names is" in x for x in method_problems(e, dict(NAMES_METHOD, names={"attribute": "nope_"})))
    assert any("no output" in x for x in method_problems(e, dict(NAMES_METHOD, output="F32[n]")))
    assert gen.method_words(NAMES_METHOD, ABI) == (gen.OP_NAMES, 0, gen.INPUT_BITS["no_x"],
                                                     gen.OUTPUT_FORMS["result"], 5, 0)
    full = full_est([], attributes=[comp], methods=[dict(NAMES_METHOD, names={"attribute": "components_", "axis": 1})])
    full["_methods"] = [gen.method_words(m, ABI) for m in full["methods"]]
    text = "\n".join(gen.estimator_lines(0, full, NamedTexts(), [], []))
    assert "m0.names_attribute = 0" in text and "m0.names_axis = 1" in text and "out_names" not in text
    entry = gen.manifest_method(NAMES_METHOD)
    assert entry["output"]["dtype"] == "text" and entry["outputs"][0]["name"] == "names"
    assert gen.core_words()["SCHEMA_OP_NAMES"] == 64


def test_w1_second_in_weights():
    m = {"name": "transform", "op": "TRANSFORM", "inputs": ["X:F32[n,d]", "y:F32[n,t]?"],
         "outputs": [{"name": "x_scores", "dtype": "F32", "shape": "[n,c]"},
                     {"name": "y_scores", "dtype": "F32", "shape": "[n,c]"}]}
    assert any("a method reading y has one dst" in x for x in method_problems(est([]), m))
    assert not method_problems(est([]), dict(m, second_in_weights=True))


def test_w1_optional_x_is_an_x_less_call():
    # lane M-NBR SN 2: radius_neighbors(X=None)
    m = {"name": "radius_neighbors", "op": "PREDICT", "inputs": ["X:F32[n,d]?"], "output": "F32[n]"}
    mask = gen.method_words(m, ABI)[2]
    assert mask & gen.INPUT_BITS["X"] and mask & gen.INPUT_BITS["no_x"]
    assert gen.INPUT_RE.match("X:F32[n,1]")  # MultiLabelBinarizer's label counts
    # audit-p3-m-xcl X3: a raw batch y (Harmony), no codes / labels bits, the manifest's "raw"
    raw = {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]", "y:batch[n,c]"], "output": "self"}
    mask = gen.method_words(raw, ABI)[2]
    assert mask & gen.INPUT_BITS["y_raw"] and not mask & gen.INPUT_BITS["codes"]
    assert gen.manifest_input("y:batch[n,c]")["raw"] is True


def test_w1_missing_y_per_fit_method():
    # audit-p3-m-xcl X5: every FIT-op method taking y, its own name in Python's words
    fit = {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]", "y:F32[n]"], "output": "self"}
    ft = {"name": "fit_transform", "op": "FIT", "fit_output": "TRANSFORM", "inputs": ["X:F32[n,d]", "y:F32[n]"],
          "output": "F32[n,d]"}
    e = full_est([param()], methods=[fit, ft],
                 fit_missing_y="TypeError: Harmony.fit() missing 1 required positional argument: 'batch'")
    e["_methods"] = [gen.method_words(m, ABI) for m in e["methods"]]
    texts = NamedTexts()
    text = "\n".join(gen.estimator_lines(0, e, texts, [], []))
    assert "m0.missing_y = String(SCHEMA_TEXT_T_FIT_MISSING_Y)" in text
    assert "m1.missing_y = String(SCHEMA_TEXT_T_FIT_TRANSFORM_MISSING_Y)" in text
    assert texts.items["SCHEMA_TEXT_T_FIT_TRANSFORM_MISSING_Y"].startswith("TypeError: Harmony.fit_transform()")


def test_w1_skips_and_fit_forms():
    fit = {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]"], "output": "self"}
    nested = param("estimator", type="estimator", value="estimator", default=None, required=True)
    assert gen.skip_reason(full_est([nested], methods=[fit])) == "nested"
    kernel = param("kernel", type="estimator", value="estimator|None", default=None, roles=["spec"])
    assert gen.skip_reason(full_est([kernel], methods=[fit])) is None  # GPR keeps its generic case
    assert gen.skip_reason(full_est([param()], methods=[])) == "own_smoke"
    assert gen.skip_reason(full_est([param(required=True, default=None)], methods=[fit])) == "own_smoke"
    y_only = {"name": "fit", "op": "FIT", "inputs": ["y:labels[n]"], "output": "self"}
    assert gen.fit_cases(full_est([], methods=[y_only]))["fit_form"] == "y_only"
    counts = {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,1]", "y:labels[m]"], "output": "self"}
    assert gen.fit_cases(full_est([], methods=[counts]))["fit_form"] == "label_counts"
    plain = gen.fit_cases(full_est([], methods=[{"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]", "y:F32[n]"],
                                                  "output": "self"}], _devices=["gpu"]))
    assert plain == {"fit_form": "xy", "gpu_only": True}


def test_the_version_file_says_a_release_or_a_development_build(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "VERSION_FILE", tmp_path / "VERSION.txt")
    for text in ("0.9.2", "0.9.2rc1", "0.9.2.dev0"):
        (tmp_path / "VERSION.txt").write_text(text + "\n")
        assert gen.package_version() == text
    for text in ("0.9.2.dev", "0.9", "0.9.2-dev", ""):
        (tmp_path / "VERSION.txt").write_text(text + "\n")
        with pytest.raises(gen.SchemaError):
            gen.package_version()


def test_the_catalogs_own_keys_are_checked_and_in_no_hash():
    del gen._PROBLEMS[:]
    gen.check_catalog_words({"keywords": ["ode", "initial-value"], "since": "0.9.1"}, "a")
    gen.check_catalog_words({}, "a")
    assert gen._PROBLEMS == []
    for entry in ({"keywords": []}, {"keywords": "ode"}, {"keywords": ["Two words"]}, {"since": "0.9"}, {"since": None}):
        gen.check_catalog_words(entry, "b")
        assert len(gen._PROBLEMS) == 1, entry
        del gen._PROBLEMS[:]
    plain = gen.manifest_estimators([full_est([param()])])
    assert gen.manifest_estimators([full_est([param()], keywords=["ode"], since="0.9.1")]) == plain


def test_w1_manifest_protocol_and_version():
    m = {"name": "__len__", "op": "SCORE", "inputs": [], "output": "I64"}
    assert gen.manifest_method(m)["protocol"] == "len"
    assert gen._VERSION_RE.match(gen.package_version())
    assert gen.manifest_estimators([])["value_kinds"]["integers"] == 11
    assert gen.manifest_estimators([])["inputs"]["sparse"] == 4096


# ---- W2-GEN (the second wiring pass: the second batch's estimator grammar, wiring-contracts.md "## W2-GEN" B)


def test_w2_param_keys():
    # audit-p3-n-geo S-A also_stage, audit-p3-n-mixbayes R2-A cols_word, audit-p3-n-prophet X3 datetime_word,
    # audit-p3-n-rand R2-5 scalar_as_list "int", decision (m) positions
    e = est([param("psill", stage="unfitted_call"), param("model", also_stage="unfitted_call")])
    assert problems(e) == []
    assert "p1.also_stage = SCHEMA_STAGE_UNFITTED_CALL" in emitted(e, 1)
    assert ('SchemaParam("psill", SCHEMA_NUMBER, SCHEMA_STAGE_UNFITTED_CALL, SCHEMA_STAGE_UNFITTED_CALL)'
            in emitted(e, 0))  # (lane schema-compact: the stages with the constructor)
    lst = param("groups", type="number_list", value="list|None", default=None, pack={"count_tail": 2}, cols_word=3,
                datetime_word=4, items="number")
    e = est([lst])
    assert problems(e) == []
    text = emitted(e)
    assert "p0.cols_word = 3" in text and "p0.datetime_word = 4" in text
    for p, want in ((param(cols_word=3), "cols_word goes with a count_tail"),
                    (param(datetime_word=1), "datetime_word goes with a number_list"),
                    (param(also_stage="fit"), "also_stage 'fit' is another stage"),
                    (param(positions="yes"), "positions takes true"),
                    (param(scalar_as_list="str"), "scalar_as_list is all / float / int")):
        assert any(want in x for x in problems(est([p]))), (want, problems(est([p])))
    assert "p0.scalar_as_list = 3" in emitted(est([param(scalar_as_list="int")]))
    assert gen.STAGE_CODES["unfitted_call"] == 6 and gen.core_words()["SCHEMA_STAGE_UNFITTED_CALL"] == 6
    assert gen.core_words()["SCHEMA_ATTR_NONE"] == 22 and gen.core_words()["SCHEMA_SIZE_SQUARE"] == 2


def test_w560_rank_and_dtype_words():
    # lane w560-array-params: a count_tail array's rank word (its extents after its elements) and element type word,
    # and the default rank rule's own words (SchemaParam.rank_word / dtype_word / rank_text)
    lst = param("lam", type="number_list", value="list|None", default=None, pack={"count_tail": 2}, cols_word=3,
                rank_word=4, dtype_word=5, items="number")
    e = est([lst])
    assert problems(e) == []
    text = emitted(e)
    assert "p0.rank_word = 4" in text and "p0.dtype_word = 5" in text
    told = param("lam", type="number_list", value="list|None", default=None, pack={"count_tail": 2}, items="number",
                 rank_text="ValueError: lam must be 1-dimensional, got {ndim} dimensions")
    assert problems(est([told])) == []
    assert "p0.rank_text = " in emitted(est([told]))
    for p, want in ((param(rank_word=3), "rank_word goes with a count_tail"),
                    (param(dtype_word=3), "dtype_word goes with a count_tail"),
                    (param(rank_word=-1), "rank_word takes a nonnegative integer"),
                    (param(rank_text="ValueError: no"), "rank_text refuses an array of rank 3 or more"),
                    # audit w560a: the default 1-D rule's exception goes on a vector count_tail row only
                    (param(flat_matrix=True), "flat_matrix takes true, on a count_tail row"),
                    (dict(lst, flat_matrix=True), "flat_matrix takes true, on a count_tail row")):
        assert any(want in x for x in problems(est([p]))), (want, problems(est([p])))
    flat = param("holidays", type="number_list", value="array|list|None", default=None, pack={"count_tail": 1},
                 flat_matrix=True)   # as forecast_x.json's row: an array-or-list param states no items
    assert problems(est([flat])) == []
    assert "p0.flat_matrix = True" in emitted(est([flat]))


def test_w2_method_keyword_hooks_and_texts():
    # audit-p3-n-rand R2-4: a hook on a method keyword; audit-p3-n-mixbayes R2-B: a hook with roles is a reading;
    # audit-p3-n-seqss SN3 {method}; audit-p3-n-sigspec G1 pen
    e = est([param()], role="regressor")
    hooked = param("random_state", type="hook", value="int|None", default=None, hook="core/x.mojo h",
                   pack={"option": 0})
    m = {"name": "rvs", "op": "PREDICT", "query": 1, "inputs": [], "output": "F32[n,d]", "params": [hooked]}
    assert not any("hook" in x and "constructor" in x for x in method_problems(e, m))
    roled = param("family", type="hook", value="str|estimator", default="gaussian", hook="core/x.mojo h",
                  roles=["spec"])
    assert gen.manifest_reading(roled) == {"reading": "hook", "roles": ["spec"]}
    assert gen.manifest_reading(param("h", type="hook", hook="core/x.mojo h")) == {}
    assert "method" in gen.EVERY_TEXT and "pen" in gen.TEXT_READ_DOOR_PARAMS


def test_w2_attributes():
    # N-1 none, SN-TEXT text_block, X5 list cycle, SN-STATE state_family, R2-G dtype_from_block, SN6 compose
    none = {"name": "theta_", "none": True, "shape": "scalar", "dtype": "F64", "doc": "None."}
    assert gen.attribute_words(none, ABI)[:5] == (22, 0, 0, 0, 1)
    text = {"name": "label_", "block": "FAMILY+8", "text_block": True, "shape": "scalar", "dtype": "text", "doc": "L."}
    assert gen.attribute_words(text, ABI)[:5] == (0, 108, 0, 0, 5)
    cycle = {"name": "seasonalities", "block": "FAMILY", "shape": "[k]", "dtype": "F64", "doc": "S.",
             "list": {"count_at": 1, "dtypes": ["text", "F64"], "cycle": True}}
    extra = gen.attribute_words(cycle, ABI)[5]
    assert extra["list_dtypes"] == [5, 1] and extra["list_cycle"] is True
    state = {"name": "fitters_", "state": True, "block": "FAMILY+40", "list": {"count_at": 2, "step": 19},
             "state_family": "SURVIVAL", "state_fitted": 18, "shape": "[m]", "dtype": "I64", "doc": "F."}
    words = gen.attribute_words(state, ABI)
    assert words[0] == 21 and words[5]["state_family"] == "SURVIVAL" and words[5]["state_fitted"] == 18
    groups = {"name": "groups_", "block": "FAMILY+2", "dtype_from_block": True, "shape": "[g]", "dtype": "F64",
              "doc": "G."}
    e = full_est([param("tol"), param("n_iter")], attributes=[none, text, cycle, state, groups, {
        "name": "monitor_", "c_pending": "NotImplementedError: read monitor_history_", "shape": "scalar", "dtype": "F64",
        "doc": "M.", "compose": {"class": "ConvergenceMonitor", "fields": {"history": "theta_"},
                                 "params": {"tol": "tol"}}}])
    e.pop("_attributes")
    del gen._PROBLEMS[:]
    for a in e["attributes"]:
        gen.check_attribute(e, a, "T")
    assert gen._PROBLEMS == [], gen._PROBLEMS
    e["_attributes"] = [gen.attribute_words(a, ABI) for a in e["attributes"]]
    lines = "\n".join(gen.estimator_lines(0, e, NamedTexts(), [], []))
    for want in ("var a0 = SchemaAttribute(\"theta_\", 22, 0, 0, 0, 1)", "a2.list_cycle = True",
                 "a3.state_family = 44", "a3.state_fitted = 18", "a4.dtype_from_block = True"):
        assert want in lines, want
    bad = dict(state, state_family="NOPE")
    del gen._PROBLEMS[:]
    gen.check_attribute(e, bad, "T")
    assert any("MEMBER_FAMILY_NOPE" in x for x in gen._PROBLEMS)
    entry = gen.manifest_estimators([e])["estimators"][0]
    names = {a["name"]: a for a in entry["attributes"]}
    assert names["theta_"]["none"] is True and names["groups_"]["dtype_from_block"] is True
    assert names["monitor_"]["compose"]["class"] == "ConvergenceMonitor"
    assert entry["model_file"] in (True, False) and isinstance(entry["modules"], list)


def test_w2_methods_ranks_sizes_and_names():
    # geo S-B / mixbayes R2-I (out_ranks -2), new-finance 2 (size_square), mixbayes R2-F / R2-J, STL's result object
    e = est([param()], role="regressor", attributes=[{"name": "seasonal", "block": "FAMILY", "shape": "[n]",
                                                     "dtype": "F64", "doc": "S."}])
    conf = {"name": "summary", "op": "PREDICT", "query": 4, "inputs": [], "params": [param("alpha", pack={"option": 0})],
            "outputs": [{"name": "mean", "kind": "data", "dtype": "F64", "shape": "member", "block": "FAMILY"},
                        {"name": "sd", "kind": "data", "dtype": "F64", "rank": "call", "block": "FAMILY+1",
                         "positions": True}],
            "python_name": "summary_", "python_positional": ["alpha"], "nested_result": "__"}
    assert method_problems(e, conf) == []
    assert [w[2] for w in gen.output_words(conf, ABI)] == [-2, -2]
    entry = gen.manifest_method(conf)
    assert entry["python_name"] == "summary_" and entry["positional"][-1] == "alpha"
    assert entry["params"][0]["keyword_only"] is False and entry["outputs"][1] == dict(
        entry["outputs"][1], rank="call", positions=True)
    fit = {"name": "fit", "op": "FIT", "inputs": [], "output": "self",
           "result_object": {"class": "DecomposeResult", "attributes": ["seasonal"]}}
    assert gen.manifest_method(fit)["result_object"]["attributes"] == ["seasonal"]
    assert any("result_object is" in x for x in method_problems(e, dict(fit, result_object={"class": "D",
                                                                                           "attributes": ["x"]})))
    prec = {"name": "get_precision", "op": "PREDICT", "query": 2, "inputs": [], "output": "F64[d,d]",
            "size_square": True}
    assert gen.query_size_rule(e, prec) == (gen.SIZE_SQUARE, -1)
    leaves = {"name": "apply", "op": "PREDICT", "query": 76, "inputs": ["X:F32[n,d]"], "output": "I32[n,t]",
              "positions": True}
    assert method_problems(e, leaves) == [] and gen.manifest_method(leaves)["output"]["positions"] is True
    assert any("positions takes true" in x for x in method_problems(e, dict(leaves, output="F32[n,t]")))
    # audit-p3-n-autoarima B (ii): a method with a tail counts its union forms' words
    search = {"name": "search", "op": "PARTIAL_FIT", "inputs": [], "output": "self", "params": [
        param("d", type="union", value="int|None", default=None, forms=[{"accept": "int", "words": {"24": "value"}}]),
        param("p", type="number_list", value="list", default=None, pack={"count_tail": 0}, items="number")]}
    assert gen.method_options(search) == 25


def test_w2_inputs_and_c64():
    # prophet X4 "X:given", sigspec G2 "X:C64" and a C64 output (THE ONE dtype table code 11)
    m = {"name": "fit", "op": "FIT", "inputs": ["X:given[n,d]", "y:F32[n]"], "output": "self"}
    mask = gen.method_words(m, ABI)[2]
    assert mask & gen.INPUT_BITS["X"] and not mask & gen.INPUT_BITS["no_x"]
    assert gen.manifest_input("X:given[n,d]")["dtype"] == "given" and gen.manifest_input("X:C64[n,c]")["dtype"] == "C64"
    with pytest.raises(gen.SchemaError):
        gen.method_words({"name": "fit", "op": "FIT", "inputs": ["y:given[n]"], "output": "self"}, ABI)
    sht = {"name": "transform", "op": "TRANSFORM", "inputs": ["X:F32[n,d]"], "output": "C64[n,c]"}
    assert gen.method_words(sht, ABI)[4] == 11 and gen.dtype_code(ABI, "F32") == 0


def test_w2_model_formats_and_core_first(tmp_path, monkeypatch):
    archive = tmp_path / "archive_member_entry.mojo"
    archive.write_text('def _save_members(plan, record, state) raises -> List[Int]:\n'
                       '    var name = record.name.copy()\n'
                       '    if name == "KMeans":\n'
                       '        return archive_save_kmeans(plan, record, state)\n'
                       '    if name == "LinearRegression" or name == "Ridge":\n'
                       '        return archive_save_linear(plan, record, state)\n'
                       '    if name == "GaussianProcessRegressor":\n'
                       '        raise Error(archive_pending(String("mojolearn-gp-1")))\n'
                       '\n\ndef _load_of(members, tag, saved) raises -> Int:\n'
                       '    if tag == "mojolearn-kmeans-1":\n'
                       '        if saved != "KMeans":\n'
                       '            raise _not_held(saved, tag)\n'
                       '    if tag == "mojolearn-linear-2":\n'
                       '        if saved != "LinearRegression" and saved != "Ridge":\n'
                       '            raise _not_held(saved, tag)\n')
    monkeypatch.setattr(gen, "ARCHIVE_ENTRY", archive)
    # the save / load bodies of the family units (<family>/archive_unit_<unit>.mojo under SRC = REPO/src, lane split-seams-b)
    # and the meta archive are read too: the fixture's own tree, never the repository's (lane leftovers-tools,
    # 2026-12-09: the test read the real units' classes once the bodies moved there)
    monkeypatch.setattr(gen, "REPO", tmp_path)
    monkeypatch.setattr(gen, "SRC", tmp_path / "src", raising=False)  # the Mojo import root (2026-12-09)
    formats = gen.model_formats()
    assert formats["KMeans"] == (True, "mojolearn-kmeans-1") and formats["Ridge"] == (True, "mojolearn-linear-2")
    assert "GaussianProcessRegressor" not in formats
    assert "PCA" not in formats
    # a family unit's save and load bodies serve their classes with their tags, like the entry's own
    (tmp_path / "src" / "decomposition").mkdir(parents=True)
    (tmp_path / "src" / "decomposition" / "archive_unit_linalg.mojo").write_text(
        'def archive_save_unit_linalg(plan, record, state, name: String) raises -> List[Int]:\n'
        '    if name == "PCA":\n'
        '        return archive_save_pca(plan, record, state)\n'
        '\n\ndef archive_load_unit_linalg(members, tag, saved) raises -> Int:\n'
        '    if tag == "mojolearn-pca-1":\n'
        '        if saved != "PCA":\n'
        '            raise _not_held(saved, tag)\n')
    formats = gen.model_formats()
    assert formats["PCA"] == (True, "mojolearn-pca-1")
    assert formats["KMeans"] == (True, "mojolearn-kmeans-1") and "GaussianProcessRegressor" not in formats


def test_every_fitted_estimator_has_a_model_file():
    # lane w723 (run r23: RidgeCV, RidgeClassifier, LogisticRegressionCV and RadiusNeighborsRegressor had no save): a
    # class with a fit and no format of its own is saved by the walk, by rule; a layer, a specification, a splitter and
    # a class that saves its own way are not
    def e(name, ops, role="regressor", family="XLINEAR", **kw):
        return dict({"name": name, "role": role, "_family_name": family, "methods": [{"op": op} for op in ops]}, **kw)
    formats = {"KMeans": (True, "mojolearn-kmeans-1"), "SCVI": (False, None)}
    modules = {"LSTMRegressor", "Mamba1Block"}

    def of(x):
        return gen.model_file_of(x, formats, modules)
    assert of(e("KMeans", ["FIT"])) == (True, "mojolearn-kmeans-1")
    assert of(e("RidgeCV", ["FIT", "PREDICT"])) == (True, "mojolearn-meta-1")
    assert of(e("CountVectorizer", ["TRANSFORM"], family="TEXT_FEATURES")) == (True, "mojolearn-meta-1")
    assert of(e("Pipeline", [], family="ENSEMBLE")) == (True, "mojolearn-meta-1")
    assert of(e("LSTMRegressor", ["FIT"])) == (True, "mojolearn-module-1")
    assert of(e("Sequential", ["FIT"], model_file="MLCKPT01")) == (True, "MLCKPT01")
    for none in (e("Mamba1Block", ["PREDICT"]), e("SCVI", ["FIT"]), e("KFold", ["PREDICT"], role="splitter"),
                 e("ParticleFilter", ["FIT"], role="spec"), e("RidgeCV.from_x", ["FIT"], constructs="RidgeCV")):
        assert of(none) == (False, None), none["name"]


def test_every_fitted_estimator_of_the_repository_has_a_model_file():
    estimators, _digest = gen.load()
    formats, modules = gen.model_formats(), gen.module_file_names()
    assert {"LSTMRegressor", "LabelEncoder", "TheilSenRegressor"} <= modules
    assert "RANSACRegressor" not in modules  # (it may hold an estimator: the walk's file)
    without = [e["name"] for e in estimators if e["role"] not in ("spec", "splitter") and not e.get("constructs")
               and any(m.get("op") == "FIT" for m in e["methods"])
               and not gen.model_file_of(e, formats, modules)[0]]
    assert without == ["SCVI"]  # (its save(dir_path) is its own)


def test_public_layout_and_admit_docs(tmp_path, monkeypatch):
    # lane old-python-core r3 G: the layout and the admit keywords' docs the generator took from the old package are
    # core/schema/layout/*.json; an estimator's own "modules" wins; no file: {} (top level only, no doc)
    layout_dir = tmp_path / "layout"
    layout_dir.mkdir()
    monkeypatch.setattr(gen, "PUBLIC_MODULES_FILE", layout_dir / "public_modules.json")
    monkeypatch.setattr(gen, "ADMIT_DOCS_FILE", layout_dir / "admit_param_docs.json")
    monkeypatch.setattr(gen, "REPO", tmp_path)
    monkeypatch.setattr(gen, "SRC", tmp_path, raising=False)  # the layout files' messages are relative to the source root
    monkeypatch.setattr(gen, "_LAYOUT_TABLES", {})
    assert gen.public_layout() == {} and gen.admit_param_doc({"name": "S"}, {"name": "run"}, "k") == ""
    (layout_dir / "public_modules.json").write_text(json.dumps({"source": "s", "modules": {"KMeans": ["cluster"]}}))
    (layout_dir / "admit_param_docs.json").write_text(json.dumps({"source": "s", "docs": {"S.go": {"k": "K."}}}))
    monkeypatch.setattr(gen, "_LAYOUT_TABLES", {})
    assert gen.estimator_modules({"name": "KMeans"}, gen.public_layout()) == ["cluster"]
    assert gen.estimator_modules({"name": "KMeans", "modules": ["x"]}, gen.public_layout()) == ["x"]
    assert gen.estimator_modules({"name": "Other"}, gen.public_layout()) == []
    assert gen.admit_param_doc({"name": "S"}, {"name": "run", "python_name": "go"}, "k") == "K."
    assert gen.admit_param_doc({"name": "S"}, {"name": "go"}, "j") == ""
    (layout_dir / "public_modules.json").write_text(json.dumps({"source": "s", "modules": {"KMeans": []}}))
    monkeypatch.setattr(gen, "_LAYOUT_TABLES", {})
    with pytest.raises(gen.SchemaError):
        gen.public_layout()
    # lane deleted-api-audit: a submodule's function and a constant are keyed by their dotted path ("models.plan_for",
    # "models.FAMILIES"), a top-level function by its name; the function's own module is never repeated
    (layout_dir / "public_modules.json").write_text(json.dumps({"source": "s", "modules": {
        "models.plan_for": ["models.config", "models"], "models.FAMILIES": ["models.config"],
        "matmul": ["linalg"]}}))
    monkeypatch.setattr(gen, "_LAYOUT_TABLES", {})
    fns = [{"_manifest": {"name": "plan_for", "module": "models", "path": "models.plan_for"}},
           {"_manifest": {"name": "matmul", "module": "", "path": "matmul"}},
           {"_manifest": {"name": "matmul", "module": "linalg", "path": "linalg.matmul"}}]
    out = gen.functions_manifest(fns)
    assert out[0]["also_modules"] == ["models.config"] and "also_modules" not in out[1] and "also_modules" not in out[2]
    consts = gen.manifest_constants([{"module": "models", "name": "FAMILIES", "value": 1, "doc": "d"},
                                     {"module": "models", "name": "PATTERNS", "value": 2, "doc": "d"}])
    assert consts[0]["also_modules"] == ["models.config"] and "also_modules" not in consts[1]


def test_w2_offer_call_forms():
    rows = manifest_method("predict", ["X:F32[n,d]"])
    assert offer.call_form(rows) == "rows"
    assert offer.call_form(dict(rows, op="NAMES")) == "names"
    assert offer.call_form(manifest_method("sample", [])) == "result"
    assert offer.call_form(dict(rows, outputs=[{"name": "d", "kind": "array"}, {"name": "i", "kind": "array"}])) == \
        "result"
    fit = manifest_method("fit", ["y:F32[n]"])
    fit["output"] = {"form": "self", "dtype": None, "shape": None, "role": "values"}
    assert offer.call_form(fit) == "self" and offer.method_reason(fit) is None
    assert offer.public_name({"name": "fit", "python_name": "run"}) == "run"
    assert offer.positional_keywords({"python_positional": ["rng_key"]}) == ["rng_key"]
    assert offer.stated_value("texts", ["a"]) == (["a"], None) and offer.stated_value("integers", [3]) == ([3], None)


# ---- lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md B): the wave-1 grammar

def method_problems(e, m):
    del gen._PROBLEMS[:]
    e = dict(e, methods=list(e.get("methods", [])) + [m])
    gen.check_method(e, m, "T")
    return without_doc_gaps(gen._PROBLEMS)


def tensor_param(**kw):
    p = {"name": "h", "type": "tensor", "what": "handle", "required": True, "default": None, "stage": "call",
         "value": "int"}
    p.update(kw)
    return p


def test_wave1_tensor_param_kind_texts_from_what():
    p = tensor_param()
    texts = gen.kind_texts(p)
    assert texts[0] == "" and texts[1] == "TypeError: handle must be an integer" and texts[2] == texts[1]
    assert len(texts) == gen.VALUE_KIND_COUNT
    listed = gen.kind_texts(tensor_param(list=True, scalar_as_list="all", value="list", none=True))
    assert listed[0] == "" and listed[4] == "" and listed[5] == "" and "has no len()" in listed[1]
    m = {"name": "free", "op": "PREDICT", "query": 32, "admit": "autograd/session_member.mojo session_member_v2",
         "params": [p], "outputs": []}
    found = method_problems(est([]), m)
    assert not [x for x in found if "tensor" in x or "kind_texts" in x], found


def test_wave1_tensor_param_packs_nothing():
    m = {"name": "free", "op": "PREDICT", "query": 32, "params": [tensor_param(pack={"option": 0})],
         "inputs": [], "outputs": [{"name": "o", "kind": "data", "dtype": "F32", "block": "FAMILY"}]}
    assert any("a tensor param packs nothing" in x for x in method_problems(est([]), m))


def test_wave1_path_keyword_only_bytes_json_text():
    assert problems(est([param(type="ignored", value="str", default="x", path="read")])) == []
    assert any("path is read / write / dir" in x
               for x in problems(est([param(type="ignored", value="str", default="x", path="open")])))
    assert any("keyword_only takes true, on a method keyword" in x
               for x in problems(est([param(keyword_only=True)])))
    assert problems(est([param(type="ignored", value="list|None", default=None, bytes=True)])) == []
    assert any("json_text takes true, on an ignored param" in x for x in problems(est([param(json_text=True)])))


def test_wave1_state_words_is_no_pack_code():
    p = {"name": "state", "type": "estimator", "fitted": "borrow", "roles": ["spec"], "default": None,
         "pack": {"state_words": 0}, "kind_texts": ["t", "t", "t", "t", "", "t", "t", "t"], "stage": "call",
         "value": "estimator|None", "doc": "S."}
    text = emitted(est([p]))
    assert "p0.state_word = 0" in text and "p0.pack" not in text and "p0.est_fitted = 2" in text


def test_wave1_sparse_rules():
    for rule in gen.SPARSE_RULES:
        spec = {"rule": rule}
        if rule in ("kernel_or_densify", "kernel_or_refuse"):
            spec["when"] = "decomp_fit"
        del gen._PROBLEMS[:]
        gen.check_sparse_rule(spec, "T")
        assert gen._PROBLEMS == [], (rule, gen._PROBLEMS)
    del gen._PROBLEMS[:]
    gen.check_sparse_rule({"rule": "kernel", "when": "nb"}, "T")
    gen.check_sparse_rule({"rule": "dense"}, "T")
    gen.check_sparse_rule({"rule": "densify", "output": "sparse"}, "T")
    assert len(gen._PROBLEMS) == 3, gen._PROBLEMS
    e = est([], sparse={"rule": "densify"})
    m = {"name": "transform", "op": "TRANSFORM", "inputs": ["X:F32[n,d]"], "output": "F32[n,d]"}
    assert gen.sparse_rule_of(e, m) == {"rule": "densify"}
    assert gen.sparse_rule_of(e, dict(m, inputs=[])) is None


def test_wave1_names_kinds_one_rule():
    assert gen.NAMES_KINDS["voting"] == 9 and gen.NAMES_KINDS["trees_embedding"] == 11
    assert gen.NAMES_KINDS["masked"] == 2 and gen.NAMES_KINDS["spline"] == 5
    a = {"name": "n_features_in_", "shape": "scalar", "dtype": "I64", "doc": "D.", "block": "SCALARS", "at": 0}
    m = {"name": "get_feature_names_out", "op": "NAMES", "inputs": [], "names": {"attribute": "n_features_in_",
                                                                               "kind": "rule_of_old"},
         "params": [{"name": "input_features", "type": "ignored", "default": None, "kind_texts": list(NONE5),
                     "stage": "call", "value": "list|None", "items": "text", "doc": "F."}]}
    assert any("names kind 'rule_of_old'" in x for x in method_problems(est([], attributes=[a]), m))


def test_wave1_admit_outputs_and_arrays():
    e = est([], admit="autograd/session_member.mojo session_member_v2")
    m = {"name": "run", "op": "PREDICT", "query": 11, "admit": "autograd/session_member.mojo session_member_v2",
         "arrays": [{"name": "arrays", "variadic": True, "dtypes": ["F32", "I64"], "rank": [0, 8]}],
         "params": [], "outputs": [{"name": "y", "kind": "tensor"}, {"name": "v", "kind": "scalar"},
                                   {"name": "f", "kind": "data", "dtype": "TEXT", "text": "json"}]}
    assert method_problems(e, m) == []
    bad = dict(m, arrays=[{"name": "a", "variadic": True}, {"name": "b"}],
               outputs=[{"name": "y", "kind": "array", "dtype": "F32"}])
    found = method_problems(e, bad)
    assert any("variadic array list is the method's last" in x for x in found), found
    assert any("kind 'array'" in x for x in found), found
    words = gen.output_words(m, None)
    assert words[0] == ("y", 3, 0, -1) and words[2][2] == -3


def test_genfix4_held_by_names_an_estimator_param():
    # lane GENFIX4 (mixed-precision2 WIRING 2: GradScaler.step): the first inout variadic array may be the held arrays
    # of the object an estimator param of the method names; it is not Python's *args (a second variadic list follows)
    e = est([], admit="training/optim_member.mojo optim_member_v2")
    opt = {"name": "optimizer", "type": "estimator", "family": "NN_OPTIM", "fitted": "borrow", "required": True,
           "default": None, "kind_texts": ["t", "t", "t", "t", "t"], "stage": "call", "value": "estimator"}
    held = {"name": "params", "role": "inout", "held_by": "optimizer", "dtypes": ["F32"], "rank": [0, 8],
            "variadic": True}
    grads = {"name": "grads", "role": "inout", "dtypes": ["F32"], "rank": [0, 8], "variadic": True,
             "same_count_as": "params"}
    m = {"name": "step", "op": "PREDICT", "query": 42, "admit": "training/optim_member.mojo optim_member_v2",
         "arrays": [held, grads], "params": [opt], "outputs": [{"name": "none", "kind": "none"}]}
    assert not any("held_by" in x or "variadic array list" in x for x in method_problems(e, m))
    assert gen.manifest_array(held)["held_by"] == "optimizer"
    found = method_problems(e, dict(m, arrays=[dict(held, held_by="nope"), grads]))
    assert any("held_by names an \"estimator\" param" in x for x in found), found


def test_wave1_result_class_one_form():
    del gen._PROBLEMS[:]
    gen.check_result_class({"name": "GEEResults"}, "T", True)
    gen.check_result_class({"name": "QPResult", "fields": ["x"], "parts": [{"attribute": "info", "class": "QPInfo"}]},
                           "T", False)
    assert gen._PROBLEMS == []
    gen.check_result_class("GEEResults", "T", True)
    gen.check_result_class({"name": "R", "fields": ["x"]}, "T", True)
    assert len(gen._PROBLEMS) == 2, gen._PROBLEMS


def test_wave1_positional_names_inputs_and_unused():
    m = {"name": "predict", "op": "PREDICT", "inputs": ["X:F32[n,d]?"], "output": "F32[n]",
         "python_positional": ["start", "X"], "python_unused": ["Z"],
         "params": [{"name": "start", "type": "ignored", "default": None, "kind_texts": list(NONE5),
                     "stage": "call", "value": "int|None", "doc": "S."}]}
    out = gen.manifest_method(m)
    assert out["positional"] == ["start", "X"] and out["unused"] == ["Z"]
    fit = {"name": "fit", "op": "FIT", "inputs": ["X:F32[n,d]"], "output": "self", "python_no_y": True}
    assert gen.manifest_method(fit)["positional"] == ["X"]


# ---- lane schema-compact: THE TEXT POOL (one entry per distinct text; kind texts with the param / owner slots)

def test_text_pool_shares_one_template_across_estimators():
    t = gen.Texts()
    a = t.kind("SCHEMA_TEXT_FOO_X_KIND5", "TypeError: mojolearn Foo: x takes int, not a tuple; got {repr}", "x", "Foo")
    b = t.kind("SCHEMA_TEXT_BAR_Y_KIND5", "TypeError: mojolearn Bar: y takes int, not a tuple; got {repr}", "y", "Bar")
    assert a == b == "_T0"
    assert t.entries() == ["TypeError: mojolearn {@E}: {@P} takes int, not a tuple; got {repr}"]
    assert t.add("SCHEMA_TEXT_FOO_X_ENUM", "no {repr}") == "String(_T1)"
    assert t.add("SCHEMA_TEXT_BAR_Y_ENUM", "no {repr}") == "String(_T1)" == t.expr("SCHEMA_TEXT_BAR_Y_ENUM")
    t.prove()
    assert t.lines() == ['comptime _T0: StaticString = "TypeError: mojolearn {@E}: {@P} takes int, not a tuple; got '
                         '{repr}"', 'comptime _T1: StaticString = "no {repr}"']


def test_text_pool_slots_whole_words_only():
    # a placeholder ({estimator}) and a longer word holding the name (n_lists, an) are never a slot; the fill is
    # exact whatever is slotted (core/member_schema_types.mojo `_schema_kind_text` replaces the owner, then the param)
    text = "TypeError: {estimator}: n must be an int, not n_lists; n=3"
    want = "TypeError: {estimator}: {@P} must be an int, not n_lists; {@P}=3"
    assert gen.slot_template(text, "n", "estimator") == want
    assert gen.slot_fill(gen.slot_template(text, "n", "estimator"), "n", "estimator") == text
    same = "TypeError: refine: refine must be an int"  # owner and param one word: the param slot takes it
    assert gen.slot_fill(gen.slot_template(same, "refine", "refine"), "refine", "refine") == same
    assert gen.slot_fill("no slot", "a", "B") == "no slot"


def test_text_pool_proof_and_refusals():
    t = gen.Texts()
    t.kind("SCHEMA_TEXT_T_A_KIND1", "TypeError: a takes float", "a", "T")
    t.pool = {"TypeError: {@P} takes int": 0}  # a pool that no longer gives the text back
    with pytest.raises(gen.SchemaError):
        t.prove()
    with pytest.raises(gen.SchemaError):
        gen.Texts().add("SCHEMA_TEXT_T_A_REFUSE", "a {@P} in a text")  # the slot mark can not be told from it
    with pytest.raises(gen.SchemaError):
        gen.Texts().kind("SCHEMA_TEXT_T_A_KIND1", "x", "a{@P}", "T")
    two = gen.Texts()
    two.add("SCHEMA_TEXT_T_A_ENUM", "one")
    with pytest.raises(gen.SchemaError):
        two.add("SCHEMA_TEXT_T_A_ENUM", "two")


def test_text_pool_real_references_in_a_param():
    texts = gen.Texts()
    lines = []
    e = est([param("alpha", kind_texts=["", "", "TypeError: alpha takes float", "", ""])])
    gen.mojo_param(lines, e["params"][0], "p0", e, 0, texts, "e.params", [])
    row = [x for x in lines if x.startswith("    schema_kind_texts(p0, e.name, ")]
    assert len(row) == 1 and row[0].count(", ") == 11 and "_T0" in row[0], lines
    assert "TypeError: {@P} takes float" in texts.entries()
    assert lines[0] == '    var p0 = SchemaParam("alpha", SCHEMA_NUMBER, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT)'
    assert not any(x.startswith("    p0.stage") or x.startswith("    p0.value_stage") for x in lines)
    texts.prove()


def test_text_pool_proves_the_repository_table():
    # the deciding one for the pool: the whole table, every old constant's text given back by its pool entry
    estimators, digest = gen.load()
    # lane w55-schema-tables: the statement form is the generator's intermediate text now (`statements_text`); the
    # files hold its packed rows, proved against these statements in tools/tests/test_gen_member_schema_packed.py
    text = gen.statements_text(estimators, digest)
    assert "SCHEMA_TEXT_" not in text and "    schema_kind_texts(p0, e.name, " in text
    # a param's own kind texts are rows now (a gate's or form's check keeps its `.check.kind_texts[k]` lines)
    assert not any(re.match(r"    [a-z0-9_]+\.kind_texts\[", x) for x in text.split("\n"))
    # (audit schema-compact) durable, needs no old file: the EMITTED text, read by a parser that shares nothing with
    # `Texts`, expands every row (each in a builder with its `var e = SchemaEstimator(...)`, every pool entry
    # declared) and leaves no slot mark in any text a user can see
    assert not any("{@" in x for x in _canon_table(text))


# ---- (audit schema-compact) THE INDEPENDENT PROOF: the emitted pool form, expanded the way the core reads it, against
# the committed OLD-FORM table (named SCHEMA_TEXT_* constants), both read from their Mojo text by the parser below.

_CONST_LINE = re.compile(r'^comptime (\w+): StaticString = ("(?:[^"\\]|\\.)*")[ \t]*$', re.M)
_LIT = r'("(?:[^"\\]|\\.)*")'
_PARAM_LINE = re.compile(r"    var (\w+) = SchemaParam\(%s, (\w+)(?:, (\w+), (\w+))?\)$" % _LIT)
_OWNER_LINE = re.compile(r"    var e = SchemaEstimator\(%s, " % _LIT)
_ROW_LINE = re.compile(r"    schema_kind_texts\((\w+), e\.name, (.*)\)$")
_OLD_KIND_LINE = re.compile(r"    (\w+)\.kind_texts\[(\d+)\] = String\((\w+)\)$")
_STAGE_LINE = re.compile(r"    (\w+)\.(stage|value_stage) = (\w+)$")
_STRING_REF = re.compile(r"\bString\((\w+)\)")


def _canon_table(text):
    """A schema table's Mojo text in one canonical form, whichever form wrote it: every text constant (named or
    pooled) written in place as its literal, a param's stages in its constructor, its kind texts one line per kind
    with the slots filled from the param's and its builder's `SchemaEstimator` names the way
    core/member_schema_types.mojo `_schema_kind_text` fills them (owner, then param; every occurrence); comments,
    blank lines and the declarations dropped. Written independently of the generator's `Texts`."""
    consts = {m.group(1): m.group(2) for m in _CONST_LINE.finditer(text)}
    out, ctor, names, owner = [], {}, {}, None
    for line in _CONST_LINE.sub("", text).split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        line = line.replace(", schema_kind_texts,", ",")  # the pool form's one extra import
        if line.startswith("def "):
            owner = None  # a row's owner is its own builder's estimator, never the previous builder's
        m = _OWNER_LINE.match(line)
        if m:
            owner = m.group(1)[1:-1]
        m = _PARAM_LINE.match(line)
        if m:
            v = m.group(1)
            names[v] = m.group(2)[1:-1]
            ctor[v] = [len(out), m.group(2), m.group(3), m.group(4), m.group(5)]
            # the pool form writes the stages here; the old form's two stage lines below fill them in
            out.append("    var %s = SchemaParam(%s, %s, %s, %s)" % tuple([v] + ctor[v][1:]))
            continue
        m = _STAGE_LINE.match(line)
        if m and m.group(1) in ctor and ctor[m.group(1)][3 if m.group(2) == "stage" else 4] is None:
            ctor[m.group(1)][3 if m.group(2) == "stage" else 4] = m.group(3)  # the old form's two stage lines
            out[ctor[m.group(1)][0]] = "    var %s = SchemaParam(%s, %s, %s, %s)" % tuple([m.group(1)]
                                                                                         + ctor[m.group(1)][1:])
            continue
        m = _OLD_KIND_LINE.match(line)
        if m and m.group(3) in consts:
            out.append("    %s.kind_texts[%s] = %s" % (m.group(1), m.group(2), consts[m.group(3)]))
            continue
        m = _ROW_LINE.match(line)
        if m:
            v, args = m.group(1), [a.strip() for a in m.group(2).split(",")]
            assert len(args) == 10 and owner is not None and v in names, line
            for k, a in enumerate(args):
                if a == '""':
                    continue
                lit = consts[a]
                if "{@P}" in lit or "{@E}" in lit:
                    lit = lit.replace("{@E}", owner).replace("{@P}", names[v])
                out.append("    %s.kind_texts[%d] = %s" % (v, k, lit))
            continue
        out.append(_STRING_REF.sub(lambda r: "String(%s)" % consts.get(r.group(1), r.group(1)), line))
        if line.startswith("    var ") and " = SchemaParam(" in line:
            raise AssertionError("a SchemaParam line the parser does not read: %r" % line)
    # every text reference resolved: no declared constant's name is left outside a literal
    leftover = [x for x in out if any(w in consts for w in re.findall(r"\b\w+\b", re.sub(_LIT, '""', x)))]
    assert not leftover, leftover[:3]
    return out


def _committed(path):
    """The committed (HEAD) text of a repository file."""
    import subprocess
    done = subprocess.run(["git", "show", "HEAD:%s" % path], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-400:]
    return done.stdout


def _assert_same_canon(old_text, new_text, what):
    old, new = _canon_table(old_text), _canon_table(new_text)
    for i, (a, b) in enumerate(zip(old, new)):
        assert a == b, "%s: canonical line %d differs:\n old %s\n new %s" % (what, i, a[:300], b[:300])
    assert len(old) == len(new), "%s: %d canonical lines before, %d after" % (what, len(old), len(new))


def test_text_pool_gives_the_committed_old_tables():
    # ONE-SHOT (audit schema-compact): runs while HEAD still holds the old-form tables (the orchestrator regenerates,
    # then runs this before committing the regenerated tables); every text a user can see, every other table line,
    # equal to the committed old table's, read from the committed FILE, not recomputed by the generator. Once the
    # pool form is committed there is no old file to read: the durable checks are the expansion check above and the
    # conformance cases (capi/tests/conformance.d pin refusal texts byte for byte on the C smoke).
    old_member = _committed("src/core/member_schema_table.mojo")
    old_function = _committed("src/core/function_schema_table.mojo")
    if "\ncomptime SCHEMA_TEXT_" not in old_member and "\ncomptime SCHEMA_TEXT_" not in old_function:
        pytest.skip("one-shot: the committed tables are already the pool form (the proof ran before that commit)")
    estimators, functions, _constants, digest = gen.load_all()
    if "\ncomptime SCHEMA_TEXT_" in old_member:
        _assert_same_canon(old_member, gen.statements_text(estimators, digest), "member_schema_table.mojo")
    if "\ncomptime SCHEMA_TEXT_" in old_function:
        _fspec = importlib.util.spec_from_file_location("gen_function_schema_proof", OPS / "gen_function_schema.py")
        fn = importlib.util.module_from_spec(_fspec)
        _fspec.loader.exec_module(fn)
        new_function = fn.outputs_of(gen, functions, gen.abi_numbers(), digest)[fn.MOJO_OUT]
        _assert_same_canon(old_function, new_function, "function_schema_table.mojo")


# ---- the repository's own schema (the deciding test: every file obeys rule zero and the generator's checks)

def test_repository_schema_loads():
    estimators, digest = gen.load()
    assert estimators and isinstance(digest, int)
    assert not gen.made_by_problems(estimators)


def test_the_committed_manifest_carries_the_repository_model_formats():
    """(audit of lane leftovers-tools, 2026-12-09) test_w2_model_formats_and_core_first reads its own fixture tree;
    this one reads the repository's: every class's model_file and model_format in the committed
    capi/mojolearn_api.json are what the save / load bodies and the walk's rule serve (`gen.model_file_of`). A body
    moved or a tag changed without regenerating the manifest fails here, as gen_member_schema.py --check does."""
    formats, modules = gen.model_formats(), gen.module_file_names()
    assert formats and modules, "no save body found in the repository"
    manifest = json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())
    entries = {e["name"]: e for e in manifest["estimators"]}
    # an internal class (the public / internal split) has its entry in the internal file, with the same two fields
    internal = json.loads((ROOT / "src" / "capi" / "tests" / "internal_estimators.json").read_text())
    entries.update({e["name"]: e for e in internal["estimators"]})
    estimators, _ = gen.load()
    for e in estimators:
        entry = entries[e["name"]]
        assert (entry["model_file"], entry["model_format"]) == gen.model_file_of(e, formats, modules), e["name"]


def test_pairs_form_is_checked_and_written():
    # lane thin2-core (THE PAIRS FORM): "pairs" names [first, second] of outputs [first, first_ends, second,
    # second_ends] (int64), and every "iterated" window method states it (GEN's `mK.fold_pairs = True`:
    # method_pass3_lines)
    outs = [{"name": n, "kind": "data", "dtype": "I64", "block": "FAMILY+%d" % i, "doc": n}
            for i, n in enumerate(("train", "train_ends", "test", "test_ends"))]
    window = {"name": "split_window", "op": "TRANSFORM", "query": 1, "inputs": ["X:F32[n,d]"], "outputs": outs,
              "pairs": ["train", "test"]}
    e = est([param()])
    assert not any("pairs is" in x for x in method_problems(e, window))
    assert any("pairs is" in x for x in method_problems(e, dict(window, pairs=["train", "rows"])))
    split = {"name": "split", "op": "TRANSFORM", "inputs": ["X:F32[n,d]"], "outputs": outs,
             "iterated": {"window": "split_window", "total": "split_window", "chunk": 8}}
    unpaired = dict(window)
    del unpaired["pairs"]
    e2 = est([param()], methods=[unpaired])
    assert any("states \"pairs\"" in x for x in method_problems(e2, split))


def test_a_method_output_s_manifest_marks_nonfinite_and_may_be_none_from_the_schema():
    # (the fifth replay: an output's own doc stating inf or NaN, an IVF search's padded distances; an output answered
    # as None, a schedule's total_steps (none_negative) or device (given by param))
    padded = gen.manifest_output({"name": "distances", "dtype": "F32", "shape": "[n,k]",
                                  "doc": "a query short of rows is padded with inf."})
    assert padded["nonfinite"] is True and "may_be_none" not in padded
    steps = gen.manifest_output({"name": "total_steps", "kind": "data", "dtype": "I64", "rank": 0,
                                 "none_negative": True, "doc": "total_steps, or None."})
    device = gen.manifest_output({"name": "device", "kind": "data", "dtype": "TEXT", "given": {"param": "device"}})
    kind = gen.manifest_output({"name": "kind", "kind": "data", "dtype": "TEXT", "given": {"text": "constant"}})
    assert steps["may_be_none"] is True and device["may_be_none"] is True and "may_be_none" not in kind
    plain = gen.manifest_output({"name": "y", "dtype": "F32", "doc": "The answer."})
    assert "nonfinite" not in plain and "may_be_none" not in plain


# ---- audit w513a: an estimator the schema marks "internal" (the core makes it; no public name)

def test_internal_estimators_are_the_complement_of_the_public_ones():
    a, b, c = {"name": "A"}, {"name": "_B", "internal": "made by the core"}, {"name": "C"}
    assert gen.public_estimators([a, b, c]) == [a, c]
    assert gen.internal_estimators([a, b, c]) == [b]
    with pytest.raises(gen.SchemaError, match="internal is the one sentence"):
        gen.public_estimators([{"name": "_D", "internal": ""}])
    with pytest.raises(gen.SchemaError, match="internal is the one sentence"):
        gen.internal_estimators([{"name": "_D", "internal": True}])


def test_a_class_word_moves_with_its_own_class_alone():
    # lane w1113: what a saved state is held to (core/saved_class_words.mojo). Every class has a word of its own, written
    # in its row; an edit of one class moves that word and no other, so a state of any other class still loads
    estimators, _digest = gen.load()
    before = {e["name"]: e["_schema_word"] for e in estimators}
    assert len(before) == len(set(before.values())) == len(estimators) and all(0 < w < 1 << 60 for w in before.values())
    assert "_IterableCV" in before  # (an internal class has one too: a search saved with explicit folds holds it)
    by_name = {e["name"]: e for e in estimators}
    ridge = by_name["Ridge"]

    def moved():
        gen.give_class_words(estimators)
        return [e["name"] for e in estimators if e["_schema_word"] != before[e["name"]]]
    assert moved() == []
    alpha = next(p for p in ridge["params"] if p["name"] == "alpha")
    coef = next(a for a in ridge["attributes"] if a["name"] == "coef_")
    # audit w1113a: what a saved state does not depend on. A sentence of the documentation refused every state of the class
    # its users had saved
    ridge["doc"] += " One more sentence."
    alpha["doc"] = str(alpha.get("doc")) + " One more sentence."
    coef["doc"] = coef["note"] = "Another sentence."
    alpha["kind_texts"] = [t and t + " (said otherwise)" for t in alpha["kind_texts"]]
    ridge["methods"][0]["doc"] = "Another sentence."
    ridge["conformance_verify"] = {"note": "another test"}
    ridge["params"].reverse()
    assert moved() == []
    ridge["params"].reverse()
    # and what it does: a default, the kinds a value may have, a parameter, a stored attribute's form. No other class's word
    # moves (one family's edit writes no other family's rows): a class whose None stands for Ridge names Ridge in what it
    # saves (core/member_meta_archive.mojo `_hold_named`), one step, so a class that is stood for stands for none itself
    stood_for = {p["default_estimator"]["name"] for e in estimators for p in e["params"] if p.get("default_estimator")}
    assert "Ridge" in stood_for and not any(p.get("default_estimator") for name in stood_for for p in by_name[name]["params"])

    def with_edit(owner, key, value):
        had = dict(owner)
        owner[key] = value
        names = sorted(moved())
        owner.clear()
        owner.update(had)
        return names
    for owner, key, value in ((alpha, "default", 2.0), (alpha, "type", "ignored"),
                              (alpha, "kind_texts", ["TypeError: no"] * 5), (coef, "dtype", "F64" if coef.get("dtype") != "F64" else "F32"),
                              (ridge, "words", ridge["words"] + 1), (ridge, "params", ridge["params"][1:]),
                              (ridge, "attributes", ridge["attributes"][1:])):
        assert with_edit(owner, key, value) == ["Ridge"], key
    assert moved() == []
    alpha["default"] = 2.0
    assert moved() == ["Ridge"]
    finishes, hooks = gen.finish_refs(estimators), gen.hook_refs(estimators)
    at = estimators.index(ridge)
    lines = gen.estimator_lines(at, ridge, gen.Texts(), hooks, finishes)
    assert lines.count("    e.schema_word = %d" % ridge["_schema_word"]) == 1


def test_the_repository_internal_estimator_is_counted_by_no_public_set():
    # the manifest, the C estimators header (MOJOLEARN_ESTIMATOR_COUNT) and the C enumeration (mojolearn_estimator_count
    # / _name: SCHEMA_PUBLIC_ESTIMATOR_COUNT, schema_public_index) describe ONE set, the public classes; the table keeps
    # the internal ones (the core makes `_IterableCV` from explicit folds) and capi/tests/internal_estimators.json gives
    # the verify table their manifest entries
    estimators, digest = gen.load()
    public = gen.public_estimators(estimators)
    internal = gen.internal_estimators(estimators)
    core_made = ["_IterableCV", "_RawMinCovDet"]  # (the second: covariance.fast_mcd's own fit)
    assert [e["name"] for e in internal] == core_made
    assert len(public) + len(internal) == len(estimators)
    names = [e["name"] for e in gen.manifest_estimators(estimators)["estimators"]]
    assert not set(core_made) & set(names) and len(names) == len(public)
    assert [e["name"] for e in gen.manifest_estimators(estimators, internal=True)["estimators"]] == core_made
    header = gen.c_text(estimators, digest)
    assert "#define MOJOLEARN_ESTIMATOR_COUNT %d\n" % len(public) in header
    assert not any(name in header for name in core_made)
    table = gen.mojo_text(estimators)
    assert "comptime SCHEMA_ESTIMATOR_COUNT = %d\n" % len(estimators) in table
    assert "comptime SCHEMA_PUBLIC_ESTIMATOR_COUNT = %d\n" % len(public) in table
    at = [i for i, e in enumerate(estimators) if e.get("internal") is None]
    digits = "".join("%04d" % i for i in at)
    assert digits in "".join(re.findall(r'"([0-9]*)"', table.split("comptime _PUBLIC_INDEX", 1)[1].split("\n\n", 1)[0]))
    doc = json.loads(gen.internal_text(estimators, digest))
    assert doc["schema_hash"] == digest and [e["name"] for e in doc["estimators"]] == core_made
