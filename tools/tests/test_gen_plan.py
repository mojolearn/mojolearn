# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the call plans (tools/ops/adapter_templates/plan.py, lane plans): three synthetic schema entries (an
estimator with a fit, a rows method, an admit method over held arrays and an attribute of a presented form; a function
with a C-only part and an out= destination; a named constructor) and the plans `build_plans` gives for them, plus the
offer rules read from a plan agreeing with offer.py's reading of the raw entry. No language text, no core.

    python3 -m pytest -q tools/tests/test_gen_plan.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import plan  # noqa: E402

# (adapters4: offer.py's shim is deleted; offer's reading is plan.method_reason / plan.estimator_reason)
offer = plan


def fit():
    return {"name": "fit", "op": "FIT", "params": [], "inputs": [{"name": "X", "shape": "[n,d]"},
                                                                  {"name": "y", "shape": "[n]"}],
            "positional": ["X", "y"], "output": {"form": "self"}, "outputs": []}


def estimator():
    """An estimator: fit; predict (rows); step (admit: a held array list, a variadic grads list Python takes as one
    positional, a keyword-only value, a state output); an attribute answered by the class's constant."""
    predict = {"name": "predict", "op": "PREDICT", "params": [{"name": "k", "value": "int", "default": 3}],
               "inputs": [{"name": "X", "shape": "[n,d]"}, {"name": "exog", "shape": "[n,e]"}],
               "positional": ["X"], "python_positional": ["k"], "output": {"form": "rows"},
               "outputs": [{"name": "predict", "kind": "rows"}], "input_names": {"X": ["data"]}}
    step = {"name": "step", "op": "CALL", "call": "admit",
            "params": [{"name": "lr", "value": "float", "keyword_only": True},
                       {"name": "momentum", "value": "float"}],
            "inputs": [], "arrays": [{"name": "params", "held": True, "variadic": True},
                                     {"name": "grads", "dtypes": ["F64"], "variadic": True}],
            "python_positional": ["grads"], "output": {"form": "result"},
            "outputs": [{"name": "state", "kind": "state"}, {"name": "raw", "kind": "tensors", "dtype": "U8"}]}
    bind = {"name": "bind_params", "op": "CALL", "call": "admit", "python_hidden": True, "params": [], "inputs": [],
            "arrays": [{"name": "params", "variadic": True}], "output": {"form": "self"},
            "outputs": [{"name": "self", "kind": "self"}]}
    return {"name": "Opt", "doc": "An optimizer.", "role": "regressor", "family": "NN", "routed": True,
            "devices": ["cpu"], "modes": ["identical"],
            "params": [{"name": "params", "value": "list", "reading": "held_arrays", "delivered_by": "bind_params"},
                       {"name": "alpha", "value": "float", "default_number": "inf", "doc": "A number."}],
            "methods": [fit(), predict, step, bind],
            "attributes": [{"name": "kind_", "class_value": "sgd"}, {"name": "coef_", "shape": "[d]"}]}


def function():
    return {"path": "metrics.score", "module": "metrics", "name": "score", "doc": "A score.",
            "signature": [{"name": "y", "array": True}, {"name": "w", "array": True},
                          {"name": "out", "keyword_only": True}],
            "arrays": [{"name": "y", "dtypes": ["F64"], "rank": [1, 2]}, {"name": "w", "dtypes": ["F64"], "rank": 1,
                                                                          "optional": True},
                       {"name": "lengths", "dtypes": ["I64"], "part_of": "y"}],
            "params": [{"name": "out", "value": "array|None", "dst_of": "score"}],
            "outputs": [{"name": "score", "kind": "scalar"}]}


def ctor():
    return {"name": "Opt.from_state", "constructs": "Opt", "doc": "Made from a state.", "params": [],
            "methods": [], "attributes": []}


def manifest():
    return {"schema_hash": 7, "abi_version": 14, "estimators": [estimator(), ctor()], "functions": [function()],
            "constants": [{"module": "astro", "name": "G", "value": 6.67e-11}]}


def test_estimator_construction_and_methods():
    plans = plan.build_plans(manifest())
    e = plans["estimators"][0]
    assert [p["name"] for p in e["params"]] == ["params", "alpha"]
    assert e["params"][1]["has_default_number"] and e["params"][1]["default_number"] == "inf"
    assert e["held"] == [{"param": "params", "method": "bind_params", "param_index": 0, "array": "params",
                          "lift": None}]
    assert e["dict_delivered"] == [] and e["constructs"] is None and e["model_file"] is None
    assert e["reason"] is None and plan.estimator_left_reason(e) is None
    names = [m["name"] for m in e["methods"]]
    assert names == ["fit", "predict", "step", "bind_params"]
    f, p, s, b = e["methods"]
    assert f["call_form"] == "self" and p["call_form"] == "rows" and s["call_form"] == "admit"
    # the positional order: the inputs, then Python's positional keywords; an alias per input name
    assert p["positional_all"] == ["X", "k"] and p["input_aliases"] == [("data", "X")]
    assert p["keyword_inputs"] == ["exog"]
    # the admit order: arrays not held (a variadic one only when Python takes it as one positional), then the values
    # that are not keyword-only
    assert s["admit_order"] == ["grads", "momentum"] and s["held_names"] == ["params"]
    assert [a["block_dtypes"] for a in s["arrays"]] == [["F32"], ["F64"]]
    assert [o["kind"] for o in s["outputs"]] == ["state", "tensors"]
    assert b["hidden"] and not p["hidden"]
    assert [a["answer"] for a in e["attributes"]] == ["class_value", None]


def test_function_and_constant_plans():
    plans = plan.build_plans(manifest())
    f = plans["functions"][0]
    assert [a["name"] for a in f["public_arrays"]] == ["y", "w"] and f["public_params"] == []
    assert [a["rank_code"] for a in f["arrays"]] == [plan.RANK_1_OR_2, 1, plan.RANK_ANY]
    assert f["positional"] == ["y", "w"] and f["signature_positional"] == ["y", "w"]
    assert f["tree_filled"] is None and f["sizes_outputs"] == []
    c = plans["constants"][0]
    assert c["full"] == "astro.G" and c["value"] == 6.67e-11
    assert plans["words"]["estimator_list_words"] == plan.DEFAULT_LIST_WORDS
    assert plans["verify"] is None


def test_named_constructor_plan():
    plans = plan.build_plans(manifest())
    c = plans["estimators"][1]
    assert c["constructs"] == ("Opt", "from_state")
    # offered without a fit by the offer rules; a language without the fitless rule leaves it as "no fit method"
    assert plan.estimator_left_reason(c) is None
    assert plan.estimator_left_reason(c, dict(plan.OFFER_RULES, fitless=False)) == "no fit method"


def test_offer_rules_from_plans_agree_with_offer():
    raw = estimator()
    raw["methods"].append({"name": "forecast", "op": "PREDICT", "params": [], "positional": [],
                           "inputs": [{"name": "steps", "scalar": True}], "output": {"form": "result"},
                           "outputs": []})
    raw["methods"].append({"name": "check", "op": "CALL", "params": [], "inputs": [{"name": "X", "shape": "[n,d]"}],
                           "output": {"form": "rows"}, "outputs": [{"name": "check", "kind": "rows"}]})
    raw["methods"].append({"name": "cube", "op": "PREDICT", "params": [], "inputs": [{"name": "X",
                                                                                      "shape": "[n,t,d]"}],
                           "output": {"form": "rows"}, "outputs": [{"name": "cube", "kind": "rows"}]})
    e = plan.estimator_plan(raw)
    for m, mp in zip(raw["methods"], e["methods"]):
        assert plan.method_left_reason(mp) == offer.method_reason(m), m["name"]
    assert plan.estimator_left_reason(e) == offer.estimator_reason(raw)
    pending = dict(raw, c_pending="owed")
    assert plan.estimator_left_reason(plan.estimator_plan(pending)) == offer.estimator_reason(pending)


def test_plans_never_raise_on_entries_of_few_keys():
    plans = plan.build_plans({"estimators": [{"name": "_bad", "role": "spec"}, {}], "functions": [{}],
                              "constants": [{}]})
    assert plans["estimators"][0]["methods"] == [] and plans["estimators"][1]["name"] == ""
    assert plans["functions"][0]["positional"] == []


def test_routes_heads_and_call_arguments():
    e = plan.build_plans(manifest())["estimators"][0]
    f, p, s, _ = e["methods"]
    # (an admit method's call form is "admit": its route is the core's answer, read through the rich form)
    assert f["route"] == "core" and p["route"] == "core" and s["route"] == "core"
    assert f["head"] == ["X", "y"] and f["head_refusal"] is None
    assert p["head"] == ["X"] and p["output_columns"] == "none" and plan.output_columns("[n,d]") == "d"
    args = plan.call_args(f)
    assert args["x"] and args["y"] and args["send_y"] and args["fit"] and not args["weight"]
    assert plan.call_args(p)["send_y"] is False
    assert plan.positional_refusal_text(("none",), "Julia").startswith("the manifest gives no positional order")
    assert e["json_answers"] == [] and e["structured_params"] == [("params", "list")]


def test_function_signature_forms():
    fp = plan.build_plans(manifest())["functions"][0]
    assert fp["signature_forms"] == [("y", "array"), ("w", "array_keyword"), ("out", "dst")]
    assert fp["dst_pairs"] == [("out", "score")] and fp["signature_params"] == ["out"]


def test_output_dtype_from_block():
    # adapters4 (genfix4 G4-4): an output in the model's own dtype (a typed language returns its dynamic array)
    mp = plan.method_plan({"name": "predict", "op": "PREDICT", "inputs": [{"name": "X", "shape": "[n,d]"}],
                           "output": {"form": "rows", "dtype": "F32", "shape": "[n,o]", "dtype_from_block": True}})
    assert mp["output_dtype_from_block"] is True
    assert plan.method_plan({"name": "p", "output": {"form": "rows"}})["output_dtype_from_block"] is False


def test_held_by_is_no_argument():
    # adapters4 (genfix4 G4-2): GradScaler.step's params are the optimizer's held arrays, no argument of the caller's
    mp = plan.method_plan({"name": "step", "op": "PREDICT", "call": "admit", "python_positional": ["optimizer", "grads"],
                           "params": [{"name": "optimizer", "value": "estimator", "required": True}],
                           "arrays": [{"name": "params", "variadic": True, "held_by": "optimizer"},
                                      {"name": "grads", "variadic": True}], "outputs": []})
    assert mp["held_by"] == [("params", "optimizer")]
    assert [a["held_by"] for a in mp["arrays"]] == ["optimizer", None]
    assert mp["admit_order"] == ["grads", "optimizer"]


def test_per_item_output_is_an_item_list():
    # a per-item output is a list (lane w630a: the fields-by-key form of genfix4 G4-1 is deleted with read_h5ad's
    # `elements`, task L7; no plan carries "fields_by_key" or "by_key_outputs")
    fp = plan.function_plan({"path": "model_selection.train_test_split", "outputs": [
        {"name": "counts", "kind": "data", "dtype": "I64"},
        {"name": "train", "kind": "data", "dtype": "as_item", "per_item": "arrays"}]})
    assert fp["item_list_outputs"] == ["train"] and "by_key_outputs" not in fp
    assert [o["item_list"] for o in fp["outputs"]] == [False, True]
    assert all("fields_by_key" not in o for o in fp["outputs"])


# ---- lane leftovers-b: every key only the Python template reads is marked language-specific with its reason

#: the manifest keys added by lanes parity-wiring, wiring-core, wiring-rows and leftovers-b
LATE_KEYS = ("python_answer", "fit_keywords_of", "x_vector_row", "x_vector_column",
             "x_any_rank", "y_structured", "split_by_attribute", "x_lead_rows", "callable_by_name", "type_as_name",
             "tree_value", "named_value", "bools_mask", "item_text", "python_var_kwargs", "container", "item_types",
             "keys_from", "csr_shape", "item_keys", "split_fields", "item_shapes_from", "python_kwargs_to",
             "returns_param", "python_result", "python_zip", "python_gather", "undefined_returns",
             # (python_kwargs_ignored went in w5-python: an unknown keyword is refused; only comments name it)
             "python_dict_data", "python_bunch", "python_class", "split_by", "split_minus", "split_ends",
             "state_family", "python_in", "python_fields", "none_when_result", "result_word", "given_param",
             # ("flatten" went in a80cb52673: no array states it, auc's core takes the rank or refuses it for every
             # language; the word was still found inside "python_dict_flatten", a live key, now listed itself)
             "python_nested", "python_dict_flatten", "as_bytes", "as_bytes_text", "none_item_text", "from_result",
             # lane forms-c: the keys added on 2026-12-08 after forms-a / forms-b round 2
             "python_shards", "python_namedtuple", "sklearn_tags", "sklearn_tags_when",
             # lane owed-py (marked by its audit): the old package's return forms and the entry-omitted outputs
             "python_kept", "python_unpack", "core_unknown", "python_hidden", "entry_omits",
             # lane w1437: splu's object that owns its RESULT, given back as splu_solve's factor
             "python_holds", "python_held",
             # lane w813: SciPy's value objects as the C params
             "python_given", "python_object_field",
             # host_model's one loaded model as Python's object
             "python_one",
             # lane w818: the inplace_* functions' answer written back, and a data frame for the column names
             "python_in_place", "python_frame",
             # lane w844: to_tree's rd=True, the lists lgmres and gcrotmk change in place, and a hull's add_points
             "python_second", "python_carry", "python_grows",
             # lane w656 (T9): a distribution module's frozen form, rendered by every language (plan.frozen_modules)
             "frozen",
             # lane w779: the objects that hold a fit, rendered by every language (plan.objects)
             "objects")
LANGUAGES = ("julia", "r", "go", "rust", "cpp", "matlab", "lean", "mojo")


def test_python_only_keys_are_marked():
    folder = ROOT / "tools" / "ops" / "adapter_templates"
    texts = {lang: (folder / ("%s_template.py" % lang)).read_text(encoding="utf-8") for lang in LANGUAGES}
    python = (folder / "python_template.py").read_text(encoding="utf-8")
    for key in LATE_KEYS:
        missing = [lang for lang in LANGUAGES if key not in texts[lang]]
        if missing and key in python:
            assert plan.python_only_reason(key), "%s is read by Python, not by %s, and not marked" % (key, missing)
    for key, reason in plan.PYTHON_ONLY_KEYS.items():
        assert reason and key in python, key


def test_list_form_is_the_core_s():
    """lane adapters-thin (THE CORE FORMS): the per-output cut is the core's (MOJOLEARN_CALL_FORM_LIST); no template
    reads the counts attribute, the plan carries its name for the docstring and the typed companion only, and the cut's
    words are gone from plan.py (the core refuses)."""
    folder = ROOT / "tools" / "ops" / "adapter_templates"
    for lang in LANGUAGES + ("python",):
        text = (folder / ("%s_template.py" % lang)).read_text(encoding="utf-8")
        assert "plan.split_by_attribute(" not in text and "SPLIT_REFUSAL_TEXT" not in text, lang
    assert plan.list_form({"split_by_attribute": "n_classes_per_output_"}) == "n_classes_per_output_"
    assert plan.list_form({}) is None
    assert not hasattr(plan, "split_refusal") and not hasattr(plan, "SPLIT_COVER_TEXT")
    assert plan.CALL_FORM_LIST == 2 and "split_by_attribute" in plan.CORE_READ_KEYS
    # (the other core forms of the same lane: a container attribute is nested by the core, a state one keyed by
    # another attribute stays a map; a split / list function output is nested and its sizes output is not offered;
    # digest's one argument travels as a TREE; no plan names the lent params any more)
    assert plan.core_nested({"container": "tuple", "item_types": ["int"]})
    assert not plan.core_nested({"container": "dict", "state": True, "keys_from": "causes_"})
    assert plan.keyed_states({"container": "dict", "state": True, "keys_from": "causes_"}) == "causes_"
    key_words = {"int": "i", "str": "s", "float": "f"}
    assert plan.keyed_key({"item_types": ["int"]}, key_words) == "i" and plan.keyed_key({}, key_words) == "f"
    # (lane thin4-core D1 e: the core writes records / named / ragged / rows_tuple nested for every language; lane
    # core-asks item 3: labels_dict too, keyed by THE KEY SEGMENTS: no presentation is Python's own any more)
    assert not hasattr(plan, "python_container")
    for core_form in ("named", "ragged", "rows_tuple", "tuple"):  # ("records" went with its last user, lane w540-p4)
        assert plan.core_nested({"container": core_form, "item_keys": ["a"]}), core_form
    out = plan.output_plan({"name": "train", "kind": "data", "split_by": "train_ends"})
    assert out["nested"] and out["split_by"] == "train_ends"
    # (lane thin5-core D3: a METHOD output's tuple / list is the core's nested answer, never an adapter's wrap; a
    # function output's container stays the adapter's this wave: open decision 5)
    m = plan.method_plan({"name": "shape", "outputs": [{"name": "shape", "kind": "data", "container": "tuple",
                                                        "item_types": ["int"]}]})
    assert m["outputs"][0]["container_form"] is None and m["outputs"][0]["nested"]
    # (lane thin6-core, item 1: and a FUNCTION output's container is the core's too: the manifest marks it
    # "core_nested", the adapter reads it nested and wraps nothing)
    band = plan.output_plan({"name": "band", "kind": "array", "container": "tuple", "item_types": ["float"],
                             "core_nested": True})
    assert band["container_form"] is None and band["nested"] and plan.output_container(band) is None
    f = {"name": "digest", "params": [{"name": "structure", "tree_structure": True, "adapter_filled": "value"}],
         "arrays": [{"name": "items", "list": True, "adapter_filled": "value"}],
         "outputs": [{"name": "train", "kind": "data", "split_by": "train_ends"}]}
    assert plan.tree_filled(f) == ("value", "structure", "items")
    assert plan.function_plan(f)["sizes_outputs"] == ["train_ends"]
    assert not hasattr(plan, "lent_params") and not hasattr(plan, "filled_from") and plan.VALUE_LENT == 256
    assert plan.UNTYPED_LANGUAGES == ("r", "matlab") and plan.VALUE_UNTYPED == 1024


def test_table_form():
    """lane forms-c: THE TABLE X is one form for every language: a method of X rows takes the table (`x_table`), an
    admit method or an X of a stated element type does not; the GBDT family reads its text columns (`text_x`); every
    language names its natural table."""
    plans = plan.build_plans(manifest())
    e = plans["estimators"][0]
    f, p, s, _ = e["methods"]
    assert f["x_table"] and p["x_table"] and not s["x_table"]
    assert not e["text_x"]
    gbdt = dict(estimator(), name="GradientBoosting", family="GBDT")
    assert plan.estimator_plan(gbdt)["text_x"]
    given = dict(fit(), x_dtype="U8")
    assert not plan.method_plan(given)["x_table"]
    assert set(plan.TABLE_FORM["natural"]) == set(LANGUAGES) | {"python"}
    for lang in LANGUAGES:
        assert plan.TABLE_FORM["natural"][lang]


def test_label_sets_are_one_array_list_named_y():
    # lane core9: MultiLabelBinarizer's y as an array list of label sets (core8's member_call_label_sets), no X
    mp = plan.method_plan(dict(fit(), python_ragged={"y": {"counts": "X", "values": "y"}}))
    assert mp["label_sets"] and mp["rich"] and mp["inputs"] == [] and mp["positional"] == ["y"]
    assert [(a["name"], a["variadic"], tuple(a["dtypes"])) for a in mp["arrays"]] == [
        ("y", True, plan.LABEL_SETS_DTYPES)]
    assert not plan.method_plan(fit())["label_sets"]


def test_label_sets_keep_the_manifests_inputs_word():
    # lane r8-cpp-rust: the core's method word is the manifest's `inputs_word` (gen_member_schema.py), which the plan
    # passes through as stated; the plan's `core_inputs` (the inputs a template rebuilt the word from) is deleted
    raw = dict(fit(), python_ragged={"y": {"counts": "X", "values": "y"}}, inputs_word=23)
    mp = plan.method_plan(raw)
    assert mp["inputs"] == [] and mp["inputs_word"] == 23
    assert "core_inputs" not in mp


def test_a_manifest_without_the_cores_facts_is_refused_in_words_by_every_render():
    # agent task w281: the templates read the core's facts from the manifest (vendor words, operation codes, the
    # operations that change no state, the 32-bit integer names, the verify test's argument and lane word); a manifest
    # without one is a broken manifest, refused in words naming the fact by every language's render (never a
    # KeyError deep in a template, never a default of the template's own)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import manifest_facts
    import importlib
    renders = [importlib.import_module("adapter_templates.%s_template" % lang).render
               for lang in ("cpp", "go", "julia", "lean", "matlab", "mojo", "python", "r", "rust")]

    def small(**kw):
        m = {"abi_version": 11, "schema_hash": 7, "package_version": "0.9.2", "estimators": [], "functions": [],
             "constants": []}
        m.update(kw)
        return manifest_facts.with_facts(m)

    def refused(m, words):
        for render in renders:
            try:
                render(m, {"schema_hash": 7, "estimators": []})
            except KeyError as e:
                raise AssertionError("%s: a KeyError, not the refusal: %r" % (render.__module__, e))
            except ValueError as e:
                assert all(w in str(e) for w in words), (render.__module__, str(e))
            else:
                raise AssertionError("%s rendered a manifest without %s" % (render.__module__, words))

    plan.manifest_facts_check(small())   # every fact present: not refused
    for fact in plan.MANIFEST_FACTS:
        m = small()
        del m[fact]
        refused(m, ["lacks the core's facts", fact])
    # the verify facts are required with a verify table
    plan.manifest_facts_check(dict(small(), verify_report=None))
    for fact in plan.VERIFY_FACTS:
        m = small(verify_report=[["lane", "text"]])
        del m[fact]
        refused(m, ["lacks the core's facts", fact])
    # a fact of the wrong form, and a no-state operation op_codes does not name
    refused(small(vendor_codes=[0, 1]), ["vendor_codes", "not a dict"])
    refused(small(ops_keep_state=["predict", "no_such_op"]), ["ops_keep_state", "no_such_op"])


def test_the_c_words_header_holds_the_words_and_the_c_files_core_entries():
    # agent task w372: the MATLAB gateway's and the Lean C file's word tables (device, mode, warning class) and their
    # core entry lists are generated (plan.c_words_header, r_glue.adapter_entries), never tables of the files' own
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import manifest_facts
    from adapter_templates import r_glue
    stated = manifest_facts.facts()
    text = plan.c_words_header(stated, "/* GENERATED by test; do not edit. */", "T_H", entries=["core_abi_version",
                                                                                                  "result_free"])
    assert 'static const char *ml_device_name(int64_t code) {' in text
    assert 'case %d: return "gpu";' % stated["device_codes"]["gpu"] in text
    assert 'case %d: return "identical";' % stated["mode_codes"]["identical"] in text
    assert '"default"' not in text  # (the request words are not answers)
    assert 'case %d: return "UserWarning";' % stated["notice_categories"]["UserWarning"] in text
    assert 'default: return "Warning";' in text and 'default: return "unknown";' in text
    assert "#define ML_ENTRIES(X) \\\n    X(core_abi_version) \\\n    X(result_free)\n" in text
    assert "ML_ENTRIES" not in plan.c_words_header(stated, "/* g */", "T_H")
    # the entries are the core functions a file calls through `ml_<name>(`, in the header's order: never one named in
    # a comment or a text, never a helper the file defines itself under a core function's name
    data = {"items": [{"function": "mojolearn_b", "args": []}, {"function": "mojolearn_a", "args": []},
                      {"function": "mojolearn_c", "args": []}, {"function": "mojolearn_d", "args": []},
                      {"text": ["#define X 1"]}]}
    source = ("static int ml_c(int x) { return x; }\n"
              "/* ml_d(1) */ void f(void) { ml_a(1); ml_b(2); ml_c(3); g(\"ml_d(4)\"); }\n")
    assert r_glue.adapter_entries(data, source) == ["b", "a"]
    # a use the reading cannot see whole is refused by name: a pasting macro other than the ones expanded over
    # ML_ENTRIES (the file's declare and resolve), and a core function's pointer taken without a call
    entries_ok = ("#define D(n) static int ml_##n;\nML_ENTRIES(D)\n" + source)
    assert r_glue.adapter_entries(data, entries_ok) == ["b", "a"]
    for bad, words in (("#define CALL(n, x) ml_##n(x)\n" + source, ["CALL", "##"]),
                       ("static void *T[] = {ml_d};\n" + source, ["ml_d", "without calling"])):
        with pytest.raises(ValueError) as refused_entries:
            r_glue.adapter_entries(data, bad)
        assert all(w in str(refused_entries.value) for w in words), str(refused_entries.value)
    # the two C files as they are: the core functions each calls, which it resolves at load
    real = r_glue.core_header_model(ROOT)
    for rel in ("matlab/mojolearn/private/mojolearn_mex.c", "lean/c/mojolearn_lean.c"):
        found = r_glue.adapter_entries(real, (ROOT / rel).read_text())
        assert {"core_abi_version", "core_schema_hash", "member_call_named", "result_free"} <= set(found), rel
        assert "member_call" not in found, rel  # (the files' own helper ml_member_call)


def test_frozen_modules_reads_the_frozen_key():
    """lane w656 (T9): plan.frozen_modules gives each module whose functions carry the manifest's "frozen" its held
    names and functions in order; a module whose functions hold different names, or a function whose signature does not
    have the held names in their order, is refused. Lane w705b: plan.frozen_own gives a function's own arguments, the
    arrays before the held names and the optional ones after them."""
    def fn(module, name, first, holds, frozen=True):
        sig = [{"name": n, "keyword_only": n == "device", "array": n != "device"} for n in [first] + holds]
        return {"path": module + "." + name, "module": module, "name": name, "signature": sig,
                "frozen": {"holds": list(holds), "doc": "A frozen form."} if frozen else None}
    holds = ["loc", "scale", "device"]
    got = plan.frozen_modules([fn("stats.norm", "cdf", "x", holds), fn("stats.norm", "ppf", "q", holds),
                               fn("stats", "rankdata", "a", ["method"], frozen=False)])
    assert list(got) == ["stats.norm"]
    assert got["stats.norm"][0] == holds and [f["name"] for f in got["stats.norm"][1]] == ["cdf", "ppf"]
    rvs = fn("stats.norm", "rvs", "x", holds)
    rvs["signature"] = [{"name": n, "keyword_only": n == "device", "array": n in ("loc", "scale")}
                        for n in ("loc", "scale", "size", "random_state", "device")]
    assert list(plan.frozen_modules([fn("stats.norm", "cdf", "x", holds), rvs])) == ["stats.norm"]

    def own(f):
        return tuple([s["name"] for s in part] for part in plan.frozen_own(f))
    assert own(rvs) == ([], ["size", "random_state"]) and own(got["stats.norm"][1][1]) == (["q"], [])
    with pytest.raises(ValueError):
        plan.frozen_modules([fn("stats.t", "cdf", "x", ["df", "loc"]), fn("stats.t", "sf", "x", ["loc", "df"])])
    bad = fn("stats.t", "cdf", "x", ["df", "loc"])
    bad["frozen"] = {"holds": ["loc", "df"], "doc": "A frozen form."}
    with pytest.raises(ValueError):
        plan.frozen_modules([bad])


def test_frozen_laws_says_what_make_distribution_reads_of_a_frozen_form():
    """lane w805: the record every language writes make_distribution(a frozen distribution) from: the name, and what the form
    holds under that function's arguments; not a distribution of vectors, nor one with more shapes than it takes."""
    def fn(module, name, names, holds=None, **more):
        return dict({"path": module + "." + name, "module": module, "name": name, "arrays": [], "params": [], "outputs": [],
                     "signature": [{"name": n, "keyword_only": False, "array": n not in ("dist", "device", "form")} for n in names],
                     "frozen": {"holds": list(holds), "doc": "A frozen form."} if holds else None}, **more)
    own = {"name": "mean", "function": "stats.mean", "own": [], "held": ["law"], "answers": None, "sets": [], "keeps": []}
    # (a row as gen_function_schema.py `attach_objects` writes it: "fit_takes" always there, here of no arguments)
    base = {"module": "stats", "makes": "Law", "doc": "A law.", "signature": [], "fit_takes": [], "holds": [], "defaults": []}
    rows = [dict(base, name="Law", order=0, fit=None, keeps=[], methods=[own], statics=[], arrays=["law"], values=[]),
            dict(base, name="make", order=1, fit="stats.make", keeps=[{"name": "law", "value": False}],
                 takes_frozen={"text": "dist", "shapes": ["shape1", "shape2"], "needs": "ppf"})]
    functions = [fn("stats", "mean", ["law"], objects=rows),
                 fn("stats", "make", ["dist", "shape1", "shape2", "loc", "scale", "device"])]
    for module, holds, name in (("stats.gamma", ["a", "loc", "scale", "device"], "ppf"),
                                ("stats.poisson", ["mu", "loc", "device"], "ppf"),
                                ("stats.multivariate_normal", ["mean", "cov", "device"], "pdf"),
                                ("stats.stable", ["a", "b", "loc", "form", "device"], "ppf"),
                                ("stats.wide", ["a", "b", "c", "loc", "device"], "ppf")):
        functions.append(fn(module, name, ["q"] + holds, holds))
    laws = plan.frozen_laws(functions)
    assert {m: (law["object"]["name"], law["text"], law["name"], law["names"]) for m, law in laws.items()} == {
        "stats.gamma": ("make", "dist", "gamma", [("a", "shape1"), ("loc", "loc"), ("scale", "scale"), ("device", "device")]),
        "stats.poisson": ("make", "dist", "poisson", [("mu", "shape1"), ("loc", "loc"), ("device", "device")]),
        # (levy_stable's parameterization: a held value is no shape, and a language that writes the arguments out leaves it)
        "stats.stable": ("make", "dist", "stable", [("a", "shape1"), ("b", "shape2"), ("loc", "loc"), ("form", "form"),
                                                    ("device", "device")])}
    assert plan.law_names(laws["stats.stable"]) == [("a", "shape1"), ("b", "shape2"), ("loc", "loc"), ("device", "device")]
    assert plan.frozen_laws(functions[:1] + functions[2:]) == {}  # (a language that does not offer the function)
