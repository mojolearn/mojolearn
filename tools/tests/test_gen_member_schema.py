# SPDX-License-Identifier: Apache-2.0
"""Table-driven self-tests of the schema generator and the adapter templates (lane SCHEMA-GEN; spec
docs/plans/SCHEMA_READER_SPEC.md). One tiny estimator or parameter per capability, checked against the problems
rule zero reports or the text the generator emits. No build, no binding, no core: pure functions of their inputs,
plus one test that loads the repository's own core/schema/*.json (the deciding one: every file obeys rule zero).

    python3 -m pytest -q tools/tests/test_gen_member_schema.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))

_spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

from adapter_templates import mojo_template, offer, r_template  # noqa: E402

NONE5 = ["", "", "", "", ""]


def param(name="a", **kw):
    p = {"name": name, "type": "number", "default": 0.0, "stage": "fit", "value": "float", "doc": "A.",
         "kind_texts": list(NONE5)}
    p.update(kw)
    return p


def est(params, **kw):
    e = {"name": "T", "kind": 0, "role": "transformer", "words": 8, "doc": "T.", "python": "x.py",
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
    gen.mojo_param(lines, e["params"][j], "p%d" % j, e, j, gen.Texts(), "e.params", list(hooks))
    return "\n".join(lines)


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
    ("stage call (C22)", param(stage="call"), ["    p0.stage = SCHEMA_STAGE_CALL", "    p0.value_stage = SCHEMA_STAGE_CALL"]),
    ("mode folds strip_lower (C28)", param(name="numeric_mode", type="mode", default=None, value="str|None"),
     ["    p0.fold = 2"]),
]


@pytest.mark.parametrize("what,p,want", EMISSION, ids=[c[0] for c in EMISSION])
def test_param_emission(what, p, want):
    text = emitted(est([p]))
    for line in want:
        assert line in text.split("\n"), (line, text)


def test_hook_index_is_one_based():
    p = param(type="hook", hook="core/x_schema.mojo f_hook")
    assert "    p0.hook = 2" in emitted(est([p]), hooks=["core/a.mojo a_hook", "core/x_schema.mojo f_hook"]).split("\n")


# ---- methods and attributes (0.9, C23, C24, C26)

ABI = {"OP_FIT": 3, "OP_PREDICT": 4, "OP_TRANSFORM": 9, "F32": 0, "F64": 1, "I32": 2, "I64": 3,
       "BLOCK_FAMILY": 100}


def test_method_words_inputs_and_output():
    m = {"name": "predict", "op": "PREDICT", "inputs": ["X:F32[n,d]", "y:labels[n]"], "output": "F32[n]"}
    bits = gen.INPUT_BITS
    want_mask = bits["X"] | bits["y"] | bits["codes"] | bits["labels"]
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
    del gen._PROBLEMS[:]
    gen.check_estimator(e, {"devices": ["cpu"]})
    assert any("attribute names appear twice: ['x_']" in x for x in gen._PROBLEMS)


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
    assert case["kind"] == "None" and case["text"] == "None is refused"


def test_fixtures_are_two():
    fx = gen.fixtures()
    assert set(fx) == {"shared", "counts"}
    assert len(fx["counts"]["x"]) == fx["counts"]["rows"] * fx["counts"]["cols"]
    assert all(v >= 0 for v in fx["counts"]["x"])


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
    ("y only", manifest_method("fit", ["y:F32[n]"]), "takes no X"),
    ("exog", manifest_method("predict", ["X:F32[n,d]", "exog:F32[n,e]?"]), "takes exog"),
    ("rank-3 X", manifest_method("predict", ["X:F32[n,t,f]"]), "shape [n,t,f]"),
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
    assert mojo_template.param_type({"name": "p", "value": value}) == want


def test_mojo_literal_fits():
    assert mojo_template.literal_fits({"default": 3}, "Int")
    assert not mojo_template.literal_fits({"default": "auto"}, "Optional[Int]")
    assert mojo_template.literal_fits({"default": None}, "Optional[Float64]")
    assert not mojo_template.literal_fits({"default": None, "required": True}, "Optional[Float64]")


# ---- the repository's own schema (the deciding test: every file obeys rule zero and the generator's checks)

def test_repository_schema_loads():
    estimators, digest = gen.load()
    assert estimators and isinstance(digest, int)
    assert not signature_problems_of(estimators)


def signature_problems_of(estimators):
    return gen.signature_problems(estimators)
