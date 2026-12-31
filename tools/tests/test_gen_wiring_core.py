# SPDX-License-Identifier: Apache-2.0
"""Lane wiring-core (2026-12-08): the forms this lane taught the generators, checked in what the Python, Julia and R
templates write (no library needed). One test per closed parity row, named by its row."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter_templates import python_template as pt  # noqa: E402
from adapter_templates import r_template as rt  # noqa: E402
from adapter_templates import plan  # noqa: E402
from test_gen_template_python import (  # noqa: E402
    attribute, estimator, function, manifest, method, param, inp,
)


def functions_text(*fs):
    text = pt.functions_py(manifest(estimator(), functions=list(fs)))
    compile(text, "_generated_functions.py", "exec")
    return text


def estimators_text(*es):
    for e in es:  # every method states its help text (the template refuses one with none)
        for m in e.get("methods") or ():
            if m.get("public", m["name"]) not in pt.METHOD_DOCS:
                m.setdefault("doc", "A method of the fixture.")
    text = pt.estimators_py(manifest(*es))
    compile(text, "_generated_estimators.py", "exec")
    return text


# ---- function output forms


def test_g09_w4_cross_validate_folds_indices_and_estimators():
    outs = [{"name": "estimator", "kind": "data", "state_family": "estimator_family"},
            {"name": "estimator_family", "kind": "data"},
            {"name": "indices_train", "kind": "data", "split_by": "indices_train_ends", "split_ends": True,
             "python_in": ["indices", "train"]},
            {"name": "indices_train_ends", "kind": "data"}]
    text = functions_text(function(outputs=outs, python_result="dict"))
    assert "'state_family': 'estimator_family'" in text
    assert "'split_ends': True" in text and "'python_in': ['indices', 'train']" in text
    assert "python_result='dict'" in text


def test_g18_w3_g19_w2_python_zip():
    text = functions_text(function(outputs=[{"name": "a", "kind": "data"}, {"name": "b", "kind": "data"}],
                                   python_zip=["a", "b"]))
    assert "fn_forms={'python_zip': ['a', 'b']}" in text


def test_python_gather_reaches_the_runtime():
    text = functions_text(function(outputs=[{"name": n, "kind": "data"} for n in ("x", "grad", "nit")],
                                   python_gather={"form": "dict", "outputs": ["grad", "nit"]}))
    assert "fn_forms={'python_gather': {'form': 'dict', 'outputs': ['grad', 'nit']}}" in text
    # (find_peaks: every call answers the item, an empty one without a condition)
    text = functions_text(function(outputs=[{"name": n, "kind": "data"} for n in ("x", "grad", "nit")],
                                   python_gather={"form": "dict", "outputs": ["grad", "nit"], "always": True}))
    assert "'always': True" in text
    # (POT's log of emd2_1d: a dict of one output)
    text = functions_text(function(outputs=[{"name": n, "kind": "data"} for n in ("cost", "G")],
                                   python_gather={"form": "dict", "outputs": ["G"]}))
    assert "fn_forms={'python_gather': {'form': 'dict', 'outputs': ['G']}}" in text


def test_g18_w1_none_when_result_and_g18_w5_fields():
    text = functions_text(function(outputs=[
        {"name": "rate", "kind": "scalar", "none_when_result": 0, "result_word": "has"},
        {"name": "has", "kind": "scalar"},
        {"name": "tests", "kind": "array", "python_fields": ["n", "mean"], "core_nested": True}]))
    # lane py-thin (core10 M12): the core answers the output absent when its result word says so; Python keeps only the
    # word to leave out of its answer
    assert "'none_when_result'" not in text and "'result_word': 'has'" in text
    # (lane thin6-core, item 1: the mapping by name is the core's; the output is read nested, no Python form)
    assert "'python_fields'" not in text and "nested_outputs=('tests',)" in text


def test_g14_w3_scalar_bool_is_a_form_not_a_text():
    f = function(outputs=[{"name": "available", "kind": "scalar", "text": "bool"}])
    text = functions_text(f)
    # (lane thin6-core, item 1: the core answers the flag as MOJOLEARN_DTYPE_BOOL; Python reads the dtype, no form)
    assert "texts=" not in text and "'text': 'bool'" not in text
    assert plan.function_plan(f)["bool_outputs"] == ["available"]
    assert plan.function_plan(f)["text_outputs"] == []


def test_g03_w7_json_tuple_reads_as_json_elsewhere():
    f = function(outputs=[{"name": "value", "kind": "data", "dtype": "U8", "text": "json_tuple"}])
    assert "json_outputs=('value',)" in functions_text(f)
    assert plan.function_plan(f)["text_outputs"] == [("value", "json")]


def test_g18_w4_handle_of_given_param():
    f = function(outputs=[{"name": "cv", "kind": "scalar", "handle_family": 57, "given_param": "cv"}],
                 params=[param("cv", 5, value="int|estimator|None")])
    assert "'handle_family': 57" in functions_text(f)
    assert "handles = list(\"cv\" = list(family = 57))" in rt.function_forms_r(plan.function_plan(f))


def test_g01_w4_undefined_returns_and_g10_w6_item_text():
    f = function(params=[param("replace_undefined_by", float("nan"), value="float"),
                         param("window", None, value="tuple|None", item_text="TypeError: bounds")],
                 outputs=[{"name": "score", "kind": "data"}], undefined_returns="replace_undefined_by")
    text = functions_text(f)
    # audit runtime-decisions: the argument stands in for the core's absent answer (was `_undefined_as`, a NaN test)
    assert "return replace_undefined_by if _r is None else _r" in text
    assert "_undefined_as(" not in text
    # lane py-thin (core10 M5): the core reads a non-number as its NaN and refuses an item in the param's item words
    # (SchemaParam.undefined_any / item_text): the wrapper sends both values as given
    assert "_number_or(" not in text and "_numbers_items(" not in text


def test_g05_w2_dict_data_and_g08_w3_bunch_and_g02_w11():
    f = function(arrays=[{"name": "data", "optional": False}], params=[param("var_names", None)],
                 outputs=[{"name": "r", "kind": "array"}],
                 python_dict_data={"array": "data", "names": "var_names"})
    text = functions_text(f)
    # lane thin5-core (D3): the core loops the dict's keys and folds / unfolds the parameter axes; the wrapper only marks
    # the array "per_key" so a dict goes as its named items
    assert "_per_key(" not in text and "_chains(" not in text and "_unchain(" not in text
    assert "'data': 'per_key'" in text
    g = function(name="ks", outputs=[{"name": "statistic", "kind": "data"}, {"name": "pvalue", "kind": "data"}],
                 python_bunch={"name": "KstestResult", "tuple": ["statistic", "pvalue"]})
    text = functions_text(g)
    # (w5-python: G02 W11's `**_ignored` is deleted: an unknown keyword is refused, never swallowed)
    assert "'python_bunch': {'name': 'KstestResult'" in text and "**_ignored" not in text


def test_g08_w1_from_result():
    f = function(arrays=[{"name": "binning", "optional": False, "from_result": "_binning"}],
                 outputs=[{"name": "x", "kind": "array"}])
    assert "'from_result': {'binning': '_binning'}" in functions_text(f)


# ---- method forms


def test_g01_w1_rfe_forwards_fit_keywords():
    fit = method(params=[param("feature_importances", False, value="bool", keyword_only=True)],
                 fit_keywords_of="estimator")
    text = estimators_text(estimator(methods=[fit]))
    assert "**fit_params" in text and "_kw_given(" in text


def test_g02_w3_exog_goes_as_given():
    # lane runtime-decisions: the core lays exog out from any rank (member_call_exog); the adapter sends it as given
    fit = method(inputs=("y", inp("exog", optional=True)))
    text = estimators_text(estimator(methods=[fit]))
    assert "('exog', exog)" in text and "_exog_rows(" not in text and "_series_of(" not in text


def test_g10_w3_g11_w1_g16_w4_g08_w7_x_forms():
    ms = [method("pdf", op="PREDICT", form="rows", shape="[n]", x_vector_row=True),
          method("solve", op="PREDICT", form="rows", shape="[n,1]", x_vector_column=True),
          method("variogram", op="PREDICT", form="rows", shape="[n,d]", x_any_rank=True),
          method("forward", op="TRANSFORM", form="rows", shape="[n,d]", x_lead_rows=True)]
    text = estimators_text(estimator(methods=[method()] + ms))
    # lane thin4-core (D1 a): the x forms are the core's: X goes as given, the slot is marked to size through
    # mojolearn_member_output_form_x, and no layout or reshape helper is called
    for gone in ("_row_of(", "_scalar_if(", "_column_of(", "_in_rank(", "_flat_column(", "_lead_rows(", "_in_shape("):
        assert gone not in text, gone
    # (py-thin, fixed at the merge: every call given X sizes through the core; no per-method `xform` mark is emitted)
    assert "xform=" not in text


def test_g17_w4_staged_rank3_and_g16_w5_split():
    ms = [method("staged_predict", op="PREDICT", form="rows", shape="[n,t*o]", staged_by={"count": 1}),
          method("predict_proba", op="PREDICT_PROBA", form="rows", shape="[n,k]",
                 split_by_attribute="n_classes_per_output_")]
    text = estimators_text(estimator(methods=[method()] + ms))
    # lane adapters-thin (row 1): the cut is the core's (MOJOLEARN_CALL_FORM_LIST, read by `_apply`): no cut is generated,
    # and the docstring states the list form in the words every language shares
    # lane runtime-decisions: the staged answer's rank 3 is the core's (schema "staged_by"), no Python reshape
    assert "_rank3(" not in text and "self._split_outputs(" not in text
    assert "`n_classes_per_output_[j]`" in text


def test_g14_w9_structured_y_and_g11_w6_attribute_answer():
    fit = method(inputs=("X", "y"), y_structured=True)
    sync = method("sync_state", op="TRANSFORM", inputs=(), form="self",
                  python_answer={"form": "attribute", "values": "state"})
    text = estimators_text(estimator(methods=[fit, sync], params=[param("state", None)]))
    assert "_structured_y(y)" in text and "return self.state" in text


def test_an_answer_with_the_fits_attributes_is_a_tuple_while_its_setting_is_on():
    # umap-learn's UMAP.fit_transform with output_dens=True: (embedding, rad_orig_, rad_emb_)
    fit = method(python_answer={"form": "with_attributes", "attributes": ["one_", "two_"], "when_setting": "asked"})
    text = estimators_text(estimator(methods=[fit], params=[param("asked", False)]))
    assert "return (_answer, self.one_, self.two_) if self.asked else _answer" in text


def test_g18_w6_var_kwargs():
    m = method("data_schedule", op="PREDICT", inputs=(), form="result",
               params=[param("extra", None, value="dict|None", keyword_only=True, python_var_kwargs=True)])
    text = estimators_text(estimator(methods=[method(), m]))
    assert "**extra" in text


# ---- attribute forms


def test_attribute_containers_and_spelling_and_split_fields():
    attrs = [attribute("last_state", container="named", item_keys=["start", "end"]),
             attribute("effective_metric_", spelling_of="metric"),
             attribute("classes_", result=True, split_fields=["classes_", "class_counts"])]
    text = estimators_text(estimator(attributes=attrs, params=[param("metric", "minkowski")]))
    # lane thin4-core (D1 e): a named container is the core's nested RESULT: no Python wrapper (audit w540-p4a: was the
    # retired "records" form of last_shards_)
    assert "item_keys=('start', 'end')" not in text
    # lane leftovers-b: the core answers spelling_of (SchemaAttribute.spelling_of); the adapter wraps nothing
    # lane thin4-core (D1 d): the core cuts split_fields (SchemaAttribute.split_values / split_lengths)
    assert "_SpellingOf(" not in text and "_SplitFields(" not in text


def test_g12_w1_closed_text_and_g03_w9_tuple_constants():
    # core12: the words after close are the core's (mojolearn_estimator_closed_text): the class carries none
    text = estimators_text(estimator(closed_text="RuntimeError: closed"))
    assert "_CLOSED_TEXT" not in text
    assert pt._deep_tuple([[1, 2], [3]]) == ((1, 2), (3,))


def test_g08_w2_result_class_methods_in_the_spec():
    f = function(outputs=[{"name": "_cov_params", "kind": "data"}],
                 result_class={"name": "LogitInferenceResults", "methods": {"cov_params": "_cov_params"}})
    assert pt.result_class_spec(f)[3] == (("cov_params", "_cov_params"),)


def test_index_base_flag_is_in_the_header():
    header = (ROOT / "src" / "capi" / "mojolearn_core.h").read_text()
    assert "#define MOJOLEARN_VALUE_BASE1 512" in header
    assert "int64_t mojolearn_estimator_index_base(int64_t state, int64_t base);" in header


def test_every_language_reads_the_core_s_containers():
    """lane thin4-core (D1 e): the core writes the records / named / ragged / rows_tuple containers nested
    (core/member_container_result.mojo), so the plan gives EVERY language (Julia and R included) the core's container
    for them, read by its one nested RESULT reader. Lane core-asks (item 3): labels_dict, a map over another read's label
    VALUES, is the core's too (SCHEMA_CONTAINER_LABELS_DICT, its keys written as THE KEY SEGMENTS) and is answered
    through mojolearn_estimator_attribute_form's PRESENT_RESULT; no presentation is Python's own any more."""
    assert not hasattr(plan, "PYTHON_CONTAINERS") and not hasattr(plan, "python_container")
    for form in ("tuple", "list", "named", "ragged", "rows_tuple", "labels_dict"):  # ("records" retired: audit w540-p4a)
        assert form in plan.CORE_CONTAINERS and plan.core_nested({"container": form}), form
