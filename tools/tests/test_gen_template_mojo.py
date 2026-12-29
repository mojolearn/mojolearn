# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the Mojo template's ABI 11 forms (lane W2-GEN, sub-lane T-GM): a tiny manifest per feature, rendered
by tools/ops/adapter_templates/mojo_template.py, the generated text checked for the form (or for its LEFT line where
mojo_api/member.mojo has no call for it). No build, no Mojo, no core: pure functions of their inputs.

    python3 -m pytest -q tools/tests/test_gen_template_mojo.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import mojo_template  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402

OUT = mojo_template.OUT


def x_input(**kw):
    i = {"name": "X", "dtype": "F32", "shape": "[n,d]", "optional": False, "class_codes": False, "labels": False}
    i.update(kw)
    return i


def method(name="fit", op="FIT", form="self", inputs=None, **kw):
    m = {"name": name, "op": op, "fit_output": None, "inputs": [x_input()] if inputs is None else inputs,
         "output": {"form": form, "dtype": None if form == "self" else "F32", "shape": "[n,k]", "role": "values"},
         "positional": ["X"], "query": None, "params": []}
    m.update(kw)
    return m


def estimator(name="T", methods=None, attributes=None, **kw):
    e = {"name": name, "family": "X", "kind": 0, "role": "transformer", "doc": "A test estimator.",
         "devices": ["cpu"], "modes": ["identical"], "routed": True, "c_pending": None, "params": [],
         "methods": [method()] if methods is None else methods, "attributes": attributes or []}
    e.update(kw)
    return e


def manifest(estimators=(), functions=(), **kw):
    m = {"abi_version": 11, "schema_hash": 7, "estimators": list(estimators), "functions": list(functions),
         "constants": []}
    m.update(kw)
    return manifest_facts.with_facts(m)  # the core's facts every render requires (plan.MANIFEST_FACTS)


def render(man, function_conformance=None):
    return mojo_template.render(man, {"estimators": []}, function_conformance)


def test_table_overloads_read_x_table_and_text_x():
    # lane forms-c (plan `x_table`, `text_x`, TABLE_FORM "mojo"): a family that reads text columns (GBDT) gets a Table
    # overload of each form of every method whose X may be a table; any other estimator keeps its list forms only
    y = {"name": "y", "dtype": "F32", "shape": "[n]", "optional": False, "class_codes": False, "labels": False}
    fit = method(inputs=[x_input(), y], positional=["X", "y"])
    pred = method("predict", "PREDICT", "rows")
    gb = estimator("GB", family="GBDT", role="regressor", methods=[fit, pred])
    other = estimator("Lin", role="regressor", methods=[method(inputs=[x_input(), y], positional=["X", "y"]),
                                                        method("predict", "PREDICT", "rows")])
    text = render(manifest([gb, other]))[OUT]
    assert "from mojo_api.member import (" in text and "    Table," in text
    assert "    def fit(mut self, mut x: Table, y: List[Float32]) raises:" in text
    assert "        var rows = x.rows()" in text
    assert 'self.member.fit(x.matrix(), f32_matrix(y, rows, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN)' in text
    assert "    def predict(mut self, mut x: Table) raises -> List[Float32]:" in text
    assert "        return apply_float32(self.member, MEMBER_OP_PREDICT, x)" in text
    lin = text[text.index("struct Lin("):]
    assert "mut x: Table" not in lin
    # the plan's word decides: a method without X takes no table
    assert mojo_template.plan.method_plan(method("sample", "PREDICT", "rows", inputs=[]))["x_table"] is False
    block = ["    def predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:", "        \"\"\"d\"\"\"",
             "        return apply_int32(self.member, MEMBER_OP_PREDICT, x, rows, cols)"]
    assert mojo_template.table_variant(block) == [
        "    def predict(mut self, mut x: Table) raises -> List[Int32]:", "        \"\"\"d\"\"\"",
        "        return apply_int32(self.member, MEMBER_OP_PREDICT, x)"]


def test_names_returns_the_string_list_with_its_text_keyword():
    names = method("get_feature_names_out", "NAMES", "result", inputs=[], positional=[],
                   params=[{"name": "input_features", "value": "list|None", "default": None, "keyword_only": False,
                            "stage": "call", "doc": "Names.", "items": "text"}])
    text = render(manifest([estimator(methods=[method(), names])]))[OUT]
    assert ("def get_feature_names_out(mut self, *, input_features: Optional[List[String]] = None) raises -> "
            "List[String]:") in text
    assert "values.append(named_texts(input_features.value()))" in text
    assert '.texts(String("names"))' in text


RESULT_OBJECT = {"class": "DecomposeResult", "attributes": ["observed", "trend"]}


def result_attrs(dtype="F64"):
    return [{"name": n, "dtype": dtype, "rank": 1, "shape": "[n]", "doc": n + "."} for n in ("observed", "trend")]


def test_result_fit_returns_its_struct_from_the_fits_own_result():
    # lane mojo-fit-result (core-forms B2; Andrew, 2026-12-11): a fit whose schema states a result object returns it,
    # typed, built from the fit's own RESULT in the one call the fit makes; the fitted-state accessors stay; the
    # after-fit reader (one attribute read per field) is gone
    fit = method(result_object=RESULT_OBJECT)
    text = render(manifest([estimator(methods=[fit], attributes=result_attrs())]))[OUT]
    assert "struct DecomposeResult(Movable):" in text
    assert "    def __init__(out self, var observed: List[Float64], var trend: List[Float64]):" in text
    assert "    def fit(mut self, x: List[Float32], rows: Int, cols: Int) raises -> DecomposeResult:" in text
    assert ('        var answer = self.member.fit_result(f32_matrix(x, rows, cols, "X"), MemberMatrix(), MemberMatrix(), '
            '0, List[String](), List[SchemaValue]())') in text
    assert '        return DecomposeResult(answer.f64(String("observed")), answer.f64(String("trend")))' in text
    assert "def decompose_result(" not in text and "attribute_as_f64(String(\"observed\"))" not in text
    assert "    def observed(self) raises -> List[Float64]:" in text and "    def trend(self) raises" in text
    assert "self.member.fit(" not in text.split("struct T(")[1]


def test_xless_result_fit_takes_its_keywords_and_returns_the_struct():
    # STL.fit: no X (the series is the constructor's), Python's positional keywords; was LEFT "a method without X"
    params = [{"name": n, "value": "int|None", "default": None, "keyword_only": False, "stage": "fit", "doc": n + "."}
              for n in ("inner_iter", "outer_iter")]
    fit = method(inputs=[], positional=[], params=params, python_positional=["inner_iter", "outer_iter"],
                 result_object=RESULT_OBJECT)
    text = render(manifest([estimator("STL", methods=[fit], attributes=result_attrs("F32"))]))[OUT]
    assert ("    def fit(mut self, inner_iter: Optional[Int] = None, outer_iter: Optional[Int] = None) raises -> "
            "DecomposeResult:") in text
    assert '            fit_keys.append(String("inner_iter"))' in text
    assert "            fit_values.append(named_int(outer_iter.value()))" in text
    assert ("        var answer = self.member.fit_result(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0, fit_keys, "
            "fit_values)") in text
    assert '        return DecomposeResult(answer.f64(String("observed")), answer.f64(String("trend")))' in text
    assert "a method without X" not in text
    assert "    def observed(self) raises -> List[Float32]:" in text


def test_result_fit_of_class_codes_sends_the_count_and_text_labels_packed():
    y = {"name": "y", "dtype": "I32", "shape": "[n]", "optional": False, "class_codes": True, "labels": True}
    fit = method(inputs=[x_input(), y], positional=["X", "y"], result_object=RESULT_OBJECT)
    text = render(manifest([estimator(role="classifier", methods=[fit], attributes=result_attrs())]))[OUT]
    assert ("    def fit(mut self, x: List[Float32], y: List[Int32], rows: Int, cols: Int, classes: Int) raises -> "
            "DecomposeResult:") in text
    assert ('        if classes > 0:\n            fit_keys.append(String("__classes__"))\n'
            '            fit_values.append(named_int(classes))') in text
    assert "    def fit(mut self, x: List[Float32], y: List[String], rows: Int, cols: Int) raises -> DecomposeResult:" in text
    assert "        var packed = text_labels(y)" in text
    assert ('        var answer = self.member.fit_result(f32_matrix(x, rows, cols, "X"), text_matrix(packed, len(y)), '
            'MemberMatrix(), 0, List[String](), List[SchemaValue]())') in text
    assert "    text_labels, text_matrix," in text


def test_result_fit_with_an_unreadable_field_is_left():
    # a field Mojo cannot read: the plain fit (returning nothing) with the object LEFT; X-less too (audit
    # mojo-fit-result: the plain X-less fit is written, as for an X-less fit with no result object)
    attrs = result_attrs()
    attrs[1] = dict(attrs[1], dtype="C64")
    text = render(manifest([estimator(methods=[method(result_object=RESULT_OBJECT)], attributes=attrs)]))[OUT]
    assert "T.fit: its result object DecomposeResult:" in text
    assert "    def fit(mut self, x: List[Float32], rows: Int, cols: Int) raises:" in text
    xless = method(inputs=[], positional=[], result_object=RESULT_OBJECT)
    text = render(manifest([estimator(methods=[xless], attributes=attrs)]))[OUT]
    assert "T.fit: its result object DecomposeResult:" in text
    assert "    def fit(mut self) raises:" in text
    assert "        self.member.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0)" in text
    assert "struct DecomposeResult(" not in text


def test_y_only_fit_series_and_survival_forms():
    # audit mojo-fit-result (coordinator, 2026-12-11): a fit whose one array is y (ARIMA, Theta, GARCH, KaplanMeier,
    # ...) takes y first; a series matrix [s,o] with its rows and cols, a one-column y by its length; exog a keyword;
    # the one Member fit with no X. It was LEFT "a method without X"
    y = {"name": "y", "dtype": "F32", "shape": "[s,o]", "optional": False, "class_codes": False, "labels": False}
    exog = {"name": "exog", "dtype": "F32", "shape": "[s,o,e]", "optional": True, "class_codes": False,
            "labels": False}
    fit = method(inputs=[y, exog], positional=["y", "exog"])
    text = render(manifest([estimator("A", role="forecaster", methods=[fit])]))[OUT]
    # exog in the schema's dtype (F32 here), as forecast / predict take it, lent for the call (1e4339eeac)
    assert ("    def fit(mut self, y: List[Float32], rows: Int, cols: Int, *, exog: Optional[List[Float32]] = None, "
            "exog_cols: Int = 0) raises:") in text
    assert "lent_view_f32(Int(exog.value().unsafe_ptr()), len(exog.value()), exog_cols)" in text
    assert ('        self.member.fit(MemberMatrix(), f32_matrix(y, rows, cols, "y"), MemberMatrix(), '
            'MEMBER_CLASSES_GIVEN, fit_keys, fit_values)') in text
    assert "A.fit: a method without X" not in text
    durations = dict(y, shape="[n,1]")
    km = method(inputs=[durations], positional=["y"])
    text = render(manifest([estimator("K", methods=[km])]))[OUT]
    assert "    def fit(mut self, y: List[Float32]) raises:" in text
    assert ('        self.member.fit(MemberMatrix(), f32_matrix(y, len(y), 1, "y"), MemberMatrix(), '
            'MEMBER_CLASSES_GIVEN)') in text


def test_y_only_fit_of_labels_in_each_form():
    # LabelEncoder.fit(y): class codes with their count, numeric labels, TEXT labels; the same one fit call each
    y = {"name": "y", "dtype": "I32", "shape": "[n]", "optional": False, "class_codes": True, "labels": True}
    fit = method(inputs=[y], positional=["y"])
    text = render(manifest([estimator("LE", methods=[fit])]))[OUT]
    assert "    def fit(mut self, y: List[Int32], classes: Int) raises:" in text
    assert '        self.member.fit(MemberMatrix(), i32_matrix(y, len(y), "y"), MemberMatrix(), classes)' in text
    assert "    def fit(mut self, y: List[Float64]) raises:" in text
    assert ('        self.member.fit(MemberMatrix(), labels_matrix(y, len(y), "y"), MemberMatrix(), '
            'MEMBER_CLASSES_GIVEN)') in text
    assert "    def fit(mut self, y: List[String]) raises:" in text
    assert ("        self.member.fit_text(MemberMatrix(), y, MemberMatrix(), List[String](), List[SchemaValue]())"
            in text)
    assert "LE.fit: a method without X" not in text


def test_text_labels_of_a_fit_and_a_score_take_the_outputs_of_a_row():
    # lane w728: the labels of several outputs, `outputs` a row; numeric labels keep their form
    y = {"name": "y", "dtype": "I32", "shape": "[n]", "optional": False, "class_codes": True, "labels": True}
    fit = method(inputs=[x_input(), y], positional=["X", "y"])
    score = method("score", "SCORE", "scalar", inputs=[x_input(), y], positional=["X", "y"])
    text = render(manifest([estimator("C", role="classifier", methods=[fit, score])]))[OUT]
    assert ("    def fit(mut self, x: List[Float32], y: List[String], rows: Int, cols: Int, outputs: Int = 1) raises:"
            in text)
    assert ('        self.member.fit_text(f32_matrix(x, rows, cols, "X"), y, MemberMatrix(), List[String](), '
            'List[SchemaValue](), outputs)') in text
    assert ("    def score(mut self, x: List[Float32], y: List[String], rows: Int, cols: Int, outputs: Int = 1) raises "
            "-> Float64:") in text
    assert ('        return self.member.score_text(MEMBER_OP_SCORE, f32_matrix(x, rows, cols, "X"), y, MemberMatrix(), '
            'outputs)') in text
    assert "    def fit(mut self, x: List[Float32], y: List[Float64], rows: Int, cols: Int) raises:" in text


def test_xless_fit_without_a_result_object_is_written():
    # audit mojo-fit-result: every X-less fit (VAR, ExponentialSmoothing, MixedLM, MCMC.run, ...) is the one Member fit
    # with no data and its keywords; it was LEFT "a method without X" (the lane wrote the X-less form for STL only)
    params = [{"name": "maxlags", "value": "int|None", "default": None, "keyword_only": False, "stage": "fit",
               "doc": "maxlags."}]
    fit = method(inputs=[], positional=[], params=params, python_positional=["maxlags"])
    text = render(manifest([estimator("V", methods=[fit])]))[OUT]
    assert "    def fit(mut self, maxlags: Optional[Int] = None) raises:" in text
    assert '            fit_keys.append(String("maxlags"))' in text
    assert "        self.member.fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0, fit_keys, fit_values)" in text
    assert "V.fit: a method without X" not in text
    assert "self.member.fit_result(" not in text.split("struct V(")[1]


def test_composed_object_reads_one_present():
    # lane adopt-rust-mojo (B1): a composed object's fitted fields come from ONE Member.present, each by its Python
    # name; a parameter field is still its typed get_param
    attrs = [{"name": "history_", "dtype": "F64", "rank": 1, "shape": "[n]", "doc": "H."},
             {"name": "monitor_", "doc": "M.", "compose": {"class": "Monitor", "fields": {"history": "history_"},
                                                          "params": {"tol": "tol"}}}]
    text = render(manifest([estimator(attributes=attrs)]))[OUT]
    assert '        var answer = self.member.present(String("monitor_"))' in text
    assert 'return Monitor(answer.f64(String("history")), self.member.get_param(String("tol")))' in text
    assert 'attribute_as_f64(String("history_"))' not in text


def test_load_and_save_only_where_the_model_file_serves_the_class():
    # lane mojo-compact: load / save are MojolearnModelFile's defaults, clone MojolearnModel's: a model-file class adopts
    # the first and answers class_name, any other the second (its LEFT line says why it has no load / save)
    on = render(manifest([estimator(model_file=True)]))[OUT]
    assert "struct T(MojolearnModelFile, Movable):" in on
    assert '    @staticmethod\n    def class_name() -> String:\n        return String("T")' in on
    # (thin6-g3, fixed at the merge: the class is checked by the core through Member.load_as)
    assert "        return Self(wrapped=Member.load_as(bytes, Self.class_name()))" in on
    assert "        return Self(wrapped=self.core_words().clone())" in on
    off = render(manifest([estimator(model_file=False)]))[OUT]
    assert "struct T(MojolearnModel, Movable):" in off and "def class_name()" not in off.split("struct T(")[1]
    assert "T: save / load: the model file does not serve this class" in off
    assert off.split("struct T(")[1].count("def clone(") == 0


def test_construct_input_data_fits_in_the_constructor():
    text = render(manifest([estimator(construct_input="data")]))[OUT]
    assert "    def __init__(out self, data: List[Float32], data_rows: Int, data_cols: Int) raises:" in text
    assert 'self.member.fit(f32_matrix(data, data_rows, data_cols, "X"), MemberMatrix(), MemberMatrix(), 0)' in text
    assert "    def fit(" not in text


def test_several_outputs_are_served_by_call_result():
    # audit-w2-gen (160b7849fb, mojo_template named_reason / named_method_text): a rows method of call form "result"
    # (several outputs) is a named method over Member.call_result (mojo_api/member.mojo), no longer LEFT
    kn = method("kneighbors", "PREDICT", "rows", query=1, outputs=[
        {"name": "distances", "kind": "array", "dtype": "F32", "shape": "[n,k]"},
        {"name": "indices", "kind": "array", "dtype": "I64", "shape": "[n,k]"}])
    text = render(manifest([estimator(methods=[method(), kn])]))[OUT]
    assert "T.kneighbors: call form" not in text
    assert "    def kneighbors(mut self, x: List[Float32], rows: Int, cols: Int) raises -> NamedOutputs:" in text
    assert ('self.member.call_result(MEMBER_OP_PREDICT, 1, f32_matrix(x, rows, cols, "X"), MemberMatrix(), '
            'MemberMatrix(), keys, values)') in text
    assert "its outputs (distances, indices) by name" in text


def test_held_by_owner_is_a_member_sent_as_its_estimator_value():
    # adapters5 (core-asks CA-3): GradScaler.step(optimizer, grads): the optimizer is the caller's Member, its held
    # arrays first in the block, sent as Member.estimator_value(); no caller `params` list
    arr = {"role": "inout", "dtypes": ["F32"], "rank": [0, 8], "optional": False, "variadic": True}
    step = method("step", "PREDICT", "result", inputs=[], call="admit", query=42,
                  positional=["max_norm", "optimizer", "params", "grads"],
                  python_positional=["optimizer", "grads", "max_norm"],
                  output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                  params=[{"name": "max_norm", "value": "float|None", "default": None, "keyword_only": False,
                           "stage": "call", "doc": ""},
                          {"name": "optimizer", "value": "estimator", "default": None, "keyword_only": False,
                           "stage": "call", "doc": "", "required": True, "reading": "estimator"}],
                  outputs=[{"name": "total_norm", "kind": "data", "dtype": "F64", "shape": None, "role": "values"}],
                  arrays=[dict(arr, name="params", held_by="optimizer"), dict(arr, name="grads")])
    text = render(manifest([estimator(methods=[method(), step])]))[OUT]
    # (lane w682c: grads, role "inout", the core writes in place: a WritableMatrix list, made only from a `mut` borrow,
    # its views in the block)
    assert "    def step(mut self, mut optimizer: Member, grads: List[WritableMatrix], *, " in text
    assert "            arrays_.append(grads[k_].view)" in text
    assert "            arrays_.append(optimizer.held[k_])" in text
    assert '        keys.append(String("optimizer"))\n        values.append(optimizer.estimator_value())' in text
    assert "params: List[MemberMatrix]" not in text and "params: List[WritableMatrix]" not in text


def test_arrays_the_core_writes_are_writable_matrices():
    # lane w682c (THE MOJO WRITABLE FORM): a method's array of role "inout" is a WritableMatrix (one, or a list), a
    # read-only one stays a MemberMatrix; an added ("holds") list keeps its views as the Member's held arrays
    inout = {"role": "inout", "dtypes": ["F32"], "rank": [0, 8], "optional": False}
    read = {"role": "input", "dtypes": ["F32"], "rank": [0, 8], "optional": False}
    zero = method("zero_grad", "PREDICT", "result", inputs=[], call="admit", query=3, positional=["grads"],
                  output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                  outputs=[{"name": "none", "kind": "none", "dtype": None, "shape": None, "role": "values"}],
                  arrays=[dict(inout, name="grads", variadic=True)])
    add = method("add_param_group", "PREDICT", "result", inputs=[], call="admit", query=9, positional=["params"],
                 output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                 outputs=[{"name": "none", "kind": "none", "dtype": None, "shape": None, "role": "values"}],
                 arrays=[dict(inout, name="params", variadic=True, holds=True), dict(read, name="scale")])
    text = render(manifest([estimator(methods=[method(), zero, add])]))[OUT]
    assert "    def zero_grad(mut self, grads: List[WritableMatrix]) raises -> NamedOutputs:" in text
    assert "            arrays_.append(grads[k_].view)" in text
    assert "params: List[WritableMatrix], scale: MemberMatrix" in text
    assert "        arrays_.append(scale)" in text
    assert "            self.member.held.append(params[k_].view)" in text
    assert "from mojo_api.values import WritableMatrix" in text


def test_result_attribute_is_one_attribute_answer_read():
    # lane w646 (method parity): a RESULT attribute (cv_results_, a meta-estimator's estimator_) is ONE
    # Member.attribute_answer read (AttributeAnswer: its fields by name and the fitted states it holds); was LEFT ("no
    # Member reader of its fields here yet")
    # (lane w646b audit: an existing state attribute beside it keeps its Member form: the new branch is reached only by
    # what mojo_offered LEFT before)
    attrs = [{"name": "estimator_", "result": True, "dtype": "I64", "rank": 0, "shape": "scalar", "doc": "The fit."},
             {"name": "best_estimator_", "state": True, "dtype": "I64", "rank": 0, "shape": "scalar", "doc": "B."}]
    text = render(manifest([estimator(methods=[method()], attributes=attrs)]))[OUT]
    assert '        return self.member.attribute_state(String("best_estimator_"), item)' in text
    assert "    def estimator_(self) raises -> AttributeAnswer:\n" in text
    assert '        return self.member.attribute_answer(String("estimator_"))' in text
    assert "no Member reader of its fields" not in text and "    AttributeAnswer," in text


def test_a_list_whose_items_are_in_their_blocks_dtype_is_read_item_by_item():
    # audit w972a: MLPRegressor.coefs_ (float64 for a float64 model) is a "list" with "dtype_from_block": its items by
    # attribute_item_f64, never the whole read a "dtype_from_block" array has (the core refuses a list read whole)
    attrs = [{"name": "coefs_", "list": {"count_at": 8, "step": 2}, "dtype_from_block": True, "dtype": "F32", "rank": 2,
              "shape": "[a,b]", "doc": "Weights."},
             {"name": "params_", "dtype_from_block": True, "dtype": "F32", "rank": 1, "shape": "[p]", "doc": "All."}]
    text = render(manifest([estimator(methods=[method()], attributes=attrs)]))[OUT]
    assert '        return self.member.attribute_item_f64(String("coefs_"), item)' in text
    assert 'attribute_stored(String("coefs_"))' not in text
    assert '        return self.member.attribute_stored(String("params_"))' in text


def test_non_fit_keywords_are_optional_arguments_of_every_overload():
    # lane w660 (method parity, docs/plans/method_parity_2026-12-23.tsv row 21; was LEFT "its keywords ... are not
    # offered (the core's defaults hold)"): a non-fit method's keywords are optional keyword-only arguments of its
    # existing overloads, packed once per call (fit_keys / fit_values); a call given one is the keyworded call
    # (Member.call_keyworded / score_keyworded: the RESULT read into the same return type), a call given none the
    # form's own call. A method without keywords keeps its form byte for byte; a Python flag selecting another method
    # (predict(X, return_std=True) is predict_std) stays left with that rule's words.
    norm = {"name": "normalize", "value": "bool", "default": True, "keyword_only": True, "doc": "Normalize."}
    level = {"name": "level", "value": "int", "default": 0, "keyword_only": True, "doc": "Level."}
    y = x_input(name="y", shape="[n]")
    transform = method("transform", "TRANSFORM", "rows", params=[norm])
    score = method("score", "SCORE", "scalar", inputs=[x_input(), y], positional=["X", "y"], params=[level])
    score["output"]["dtype"] = "F64"
    plain = method("predict", "PREDICT", "rows")
    flag = {"name": "return_std", "value": "bool", "default": False, "keyword_only": False, "doc": "Std."}
    flagged = method("predict", "PREDICT", "rows", params=[flag],
                     python_flags={"flags": [{"name": "return_std", "method": "predict_std",
                                              "returns": ["y_mean", "y_std"]}]})
    text = render(manifest([estimator(methods=[method(), transform, score, plain]),
                            estimator(name="B", methods=[method(), flagged])]))[OUT]
    assert ("    def transform(mut self, x: List[Float32], rows: Int, cols: Int, *, normalize: Optional[Bool] = None) "
            "raises -> List[Float32]:") in text
    assert ("        var fit_keys = List[String]()\n        var fit_values = List[SchemaValue]()\n"
            "        if normalize:\n            fit_keys.append(String(\"normalize\"))\n"
            "            fit_values.append(named_bool(normalize.value()))\n        if len(fit_keys) > 0:\n"
            "            return self.member.call_keyworded[DType.float32](MEMBER_OP_TRANSFORM, -1, "
            "f32_matrix(x, rows, cols, \"X\"), MemberMatrix(), MemberMatrix(), fit_keys, fit_values, MEMBER_F32)\n"
            "        return apply_float32(self.member, MEMBER_OP_TRANSFORM, x, rows, cols)") in text
    assert ("    def score(mut self, x: List[Float32], y: List[Float32], rows: Int, cols: Int, *, "
            "level: Optional[Int] = None) raises -> Float64:") in text
    assert ("            return self.member.score_keyworded(MEMBER_OP_SCORE, f32_matrix(x, rows, cols, \"X\"), "
            "f32_matrix(y, rows, 1, \"y\"), MemberMatrix(), fit_keys, fit_values)") in text
    # the existing forms beside them, unchanged
    assert ("    def predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:\n"
            "        \"\"\"`predict`: X -> F32[n,k].\"\"\"\n"
            "        return apply_float32(self.member, MEMBER_OP_PREDICT, x, rows, cols)") in text
    assert "B.predict: its keyword return_std selects the method predict_std" in text
    assert "its keywords normalize are not offered" not in text and "its keywords level are not offered" not in text
    # audit w660a: a class-codes predict's `_labels` / `_text` companions take the same keywords (they took none), and
    # without keywords they keep their exact text
    codes = method("predict", "PREDICT", "rows", params=[level])
    codes["output"] = {"form": "rows", "dtype": "I32", "shape": "[n]", "role": "class_codes"}
    plain_codes = method("predict", "PREDICT", "rows")
    plain_codes["output"] = {"form": "rows", "dtype": "I32", "shape": "[n]", "role": "class_codes"}
    text = render(manifest([estimator(name="C", methods=[method(), codes]),
                            estimator(name="D", methods=[method(), plain_codes])]))[OUT]
    c = text[text.index("struct C("):text.index("struct D(")]
    d = text[text.index("struct D("):]
    assert ("    def predict(mut self, x: List[Float32], rows: Int, cols: Int, *, level: Optional[Int] = None) raises -> "
            "List[Int32]:") in c
    assert ("    def predict_labels(mut self, x: List[Float32], rows: Int, cols: Int, *, level: Optional[Int] = None) "
            "raises -> List[Float64]:") in c
    assert ("            return self.member.call_keyworded[DType.float64](MEMBER_OP_PREDICT, -1, "
            "f32_matrix(x, rows, cols, \"X\"), MemberMatrix(), MemberMatrix(), fit_keys, fit_values, MEMBER_F64)\n"
            "        return apply_float64(self.member, MEMBER_OP_PREDICT, x, rows, cols)") in c
    assert ("    def predict_text(mut self, x: List[Float32], rows: Int, cols: Int, *, level: Optional[Int] = None) "
            "raises -> List[String]:") in c
    assert ("            return self.member.predict_text(MEMBER_OP_PREDICT, f32_matrix(x, rows, cols, \"X\"), fit_keys, "
            "fit_values)\n        return self.member.predict_text(MEMBER_OP_PREDICT, f32_matrix(x, rows, cols, \"X\"))") in c
    assert "    def predict_labels(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:" in d
    assert ("    def predict_text(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[String]:\n"
            "        \"\"\"`predict` of a fit on TEXT labels: the core writes each row's class index, mapped through "
            "classes_ (read once after the fit).\"\"\"\n"
            "        return self.member.predict_text(MEMBER_OP_PREDICT, f32_matrix(x, rows, cols, \"X\"))") in d
    assert "fit_keys" not in d[d.index("    def predict("):d.index("    def predict_labels(")]


def test_query_method_with_y_sends_y_and_weights_and_int64_rows_are_sized():
    # lane w646 (the orchestrator's generator run): AdaBoost's staged_score (op PREDICT, a query word, X, y,
    # sample_weight?) sends y and the weights (Member.call_sized), one overload per y x weights form, none identical;
    # an int64 rows output (a forest's apply) is the same sized call with no y (was LEFT)
    y = x_input(name="y", shape="[n]", class_codes=True, labels=True)
    w = x_input(name="sample_weight", shape="[n]", optional=True)
    staged = method("staged_score", "PREDICT", "rows", inputs=[x_input(), y, w], query=46)
    staged["output"]["dtype"] = "F64"
    apply_ = method("apply", "PREDICT", "rows")
    apply_["output"]["dtype"] = "I64"
    # (lane w646b audit: an X-only float32 rows method beside them keeps its apply form, byte for byte)
    plain = method("transform", "TRANSFORM", "rows")
    text = render(manifest([estimator(methods=[method(), staged, apply_, plain])]))[OUT]
    assert "        return apply_float32(self.member, MEMBER_OP_TRANSFORM, x, rows, cols)" in text
    assert "self.member.call_sized[DType.float64](MEMBER_OP_PREDICT, 46, " in text
    assert 'weights_matrix(sample_weight, rows)' in text and 'i32_matrix(y, rows, "y")' in text
    assert "query_float64(self.member, MEMBER_OP_PREDICT, 46, x, rows, cols)" not in text
    assert ('self.member.call_sized[DType.int64](MEMBER_OP_PREDICT, -1, f32_matrix(x, rows, cols, "X"), '
            'MemberMatrix(), MemberMatrix(), MEMBER_I64)') in text
    defs = [line for line in text.splitlines() if line.startswith("    def staged_score(")]
    assert len(defs) == len(set(defs)) == 4


def test_named_method_takes_y_and_optional_weights():
    # lane w646 (method parity): a named (RESULT) method with y and sample_weight sends both (was LEFT "the Mojo
    # call_named wrapper passes X only")
    y = x_input(name="y", shape="[n]")
    w = x_input(name="sample_weight", shape="[n]", optional=True)
    m = method("split", "PREDICT", "result", inputs=[x_input(), y, w], call_form="result")
    reason = mojo_template.named_reason(dict(m, output_form="result", call_form="result", c_pending=None))
    assert reason is None
    pos, kw, body, y_view, w_view = mojo_template.named_y_weights(m)
    assert pos == ["y: List[Float32]"] and kw == ["sample_weight: Optional[List[Float32]] = None"]
    assert (y_view, w_view) == ("y_view", "w_view")
    assert '        var y_view = f32_matrix(y, len(y) // 1, 1, "y")' in body


def test_none_attribute_and_protocol_call():
    attrs = [{"name": "gone_", "none": True, "dtype": "F64", "rank": 0, "shape": "[]", "doc": "Always None."}]
    call = method("__call__", "PREDICT", "rows", protocol="call")
    text = render(manifest([estimator(methods=[method(), call], attributes=attrs)]))[OUT]
    assert "    def gone_(self) -> Optional[List[Float64]]:\n" in text and "        return None" in text
    assert "    def __call__(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:" in text


def test_partial_fit_takes_its_classes_keyword():
    y = {"name": "y", "dtype": "I32", "shape": "[n]", "optional": False, "class_codes": True, "labels": False}
    pf = method("partial_fit", "PARTIAL_FIT", "self", inputs=[x_input(), y, {"name": "classes", "dtype": "F64",
                                                                            "shape": "[c]"}],
                positional=["X", "y"])
    text = render(manifest([estimator(methods=[method(), pf])]))[OUT]
    assert "class_values: Optional[List[Float64]] = None" in text
    assert 'fit_values.append(named_array(class_values.value(), 0))' in text
    assert "self.member.partial_fit(" in text


def test_kwargs_version_and_no_stage_word():
    text = render(manifest([estimator(kwargs=True)], package_version="1.2.3"))[OUT]
    # lane w620c (a parity defect: the class's **kwargs aliases were not offered): its constructor takes them by name
    assert "the aliases its Python **kwargs take" not in text
    assert "kwargs_keys: Optional[List[String]] = None, kwargs_values: Optional[List[SchemaValue]] = None" in text
    assert "                keys.append(kk_[k_].copy())" in text
    assert 'comptime MOJO_API_PACKAGE_VERSION = "1.2.3"' in text
    # no maturity stage in the generated text (AGENTS.md part 7); the toy manifest has no parameter of either name
    assert "beta" not in text and "alpha" not in text


def test_container_forms_and_rank4_shape():
    # lane forms-b (plan.container_of): a fixed tuple of mixed types a Tuple, its rows a List of Tuples, one item type a
    # List of it, a dict its keys accessor beside its own, a CSR record a CSRRecord; a rank-4 attribute's full shape
    attrs = [{"name": "fit_loop_", "dtype": "F64", "rank": 1, "shape": "[2]", "doc": "Loop.", "container": "tuple",
              "item_types": ["int", "float"]},
             {"name": "runs_", "dtype": "F64", "rank": 2, "shape": "[r,4]", "doc": "Runs.", "container": "tuple",
              "item_types": ["int", "int", "int", "float"], "container_rows": True},
             {"name": "kernel_size", "dtype": "I64", "rank": 1, "shape": "[2]", "doc": "K.", "container": "tuple",
              "item_types": ["int"]},
             {"name": "fitters_", "dtype": "I64", "rank": 0, "shape": "scalar", "doc": "F.", "list": True,
              "state": True, "container": "dict", "item_types": ["int"], "keys_from": "causes_"},
             {"name": "graph_", "dtype": "F32", "rank": 1, "shape": "[k]", "doc": "G.", "list": True,
              "container": "csr", "csr_shape": ["rows", "n_features_in_"]},
             {"name": "weight_", "dtype": "F32", "rank": 4, "shape": "[o,i,h,w]", "doc": "W."}]
    text = render(manifest([estimator(attributes=attrs)]))[OUT]
    # lane adapters-thin (K4): the core's nested RESULT read by name in Mojo's fixed types (no cast, pair or square)
    assert "def fit_loop_(self) raises -> Tuple[Int, Float64]:" in text
    assert 'var r = self.member.attribute_result(String("fit_loop_"))' in text
    assert '        return (r.int_at("0"), r.f64_at("1"))' in text
    assert "def runs_(self) raises -> List[Tuple[Int, Int, Int, Float64]]:" in text
    assert 'out.append((r.int_at(p + "0"), r.int_at(p + "1"), r.int_at(p + "2"), r.f64_at(p + "3")))' in text
    assert "def kernel_size(self) raises -> List[Int]:" in text
    assert "out.append(r.int_at(String(k)))" in text
    assert "def fitters_(self, item: Int) raises -> Member:" in text
    assert "def fitters__keys(self) raises -> List[Int]:" in text
    assert 'return self.member.attribute_ints(String("causes_"))' in text
    assert "def graph_(self) raises -> CSRAnswer:" in text
    assert 'return CSRAnswer(self.member.attribute_result(String("graph_")))' in text
    assert "def weight__shape(self) raises -> List[Int]:" in text
    assert "CSRRecord" not in text and "attribute_csr" not in text and "split_columns" not in text
    assert "lend_f32," in text and "from std.memory import ArcPointer" in text
    # lane thin5-g3: the core writes the records / named / ragged / rows_tuple containers nested for every language;
    # each is read from its RESULT by name (no ff270fa293 flat accessor); labels_dict (the dict over the labels) is the
    # core's mapping too (audit core-asks)
    py = [{"name": "scores_", "dtype": "F32", "rank": 2, "shape": "[f,m]", "doc": "S.", "container": "labels_dict",
           "keys_from": "classes_"},
          {"name": "parameter_shapes", "dtype": "I64", "rank": 1, "shape": "[s]", "doc": "P.", "container": "ragged",
           "item_types": ["int"], "keys_from": "_parameter_shape_ends"},
          {"name": "last_state", "dtype": "F32", "rank": 2, "shape": "[c,d]", "doc": "N.", "container": "named",
           "item_keys": ["z", "step_size"], "list": True},
          {"name": "weight_concentration_", "dtype": "F32", "rank": 2, "shape": "[2,k]", "doc": "W.",
           "container": "rows_tuple"}]
    text = render(manifest([estimator(attributes=py)]))[OUT]
    # (audit core-asks, item 3: labels_dict is the core's mapping, read by key as every language reads it)
    assert "def scores_(self) raises -> NamedOutputs:" in text
    assert 'return self.member.attribute_result(String("scores_"))' in text
    assert 'attribute_f32(String("scores_"))' not in text
    assert "def parameter_shapes(self) raises -> List[List[Int]]:" in text
    assert 'var r = self.member.attribute_result(String("parameter_shapes"))' in text
    assert 'row.append(r.int_at(p + "." + String(k)))' in text
    assert "def last_state(self) raises -> NamedOutputs:" in text
    assert 'return self.member.attribute_result(String("last_state"))' in text
    assert "def weight_concentration_(self) raises -> List[List[Float64]]:" in text
    assert 'one.append(r.f64(String("weight_concentration_")))' in text
    assert "out.append(r.f64(String(i)))" in text
    assert "attribute_bools" not in text and 'attribute_ints(String("parameter_shapes"))' not in text


def test_list_form_companion_writes_in_place():
    # lane thin3-g3 (thin2-core item 3): the list form's `<method>_outputs` has the core write each output straight
    # into its List (mojo_api/member.mojo list_float32 / list_float64); no RESULT read
    fit = method()
    proba = method("predict_proba", op="PREDICT_PROBA", form="rows", split_by_attribute="n_classes_per_output_",
                   output={"form": "rows", "dtype": "F32", "shape": "[n,k]", "role": "values"})
    text = render(manifest([estimator(methods=[fit, proba], role="classifier")]))[OUT]
    assert "list_outputs(" not in text and "answer.list_f" not in text
    if "def predict_proba_outputs(" in text:
        assert "return list_float32(self.member, MEMBER_OP_PREDICT_PROBA, x, rows, cols)" in text


def test_iterated_split_is_a_windows_walk():
    # thin-g3 (manifest "iterated": LeavePOut.split over split_window): the count once through the total method, then
    # a Windows whose every next() is one call of the window method (its op and query)
    split = {"name": "split", "public": "split", "op": "TRANSFORM", "query": None}
    window = {"name": "split_window", "public": "split_window", "op": "TRANSFORM", "query": 1}
    total = {"name": "get_n_splits", "public": "get_n_splits", "op": "SCORE", "query": None,
             "outputs": [{"name": "n_splits"}]}
    text = "\n".join(mojo_template.iterated_method_text(split, window, total, 4096))
    assert "def split(mut self, x: List[Float32], rows: Int, cols: Int) raises -> Windows:" in text
    assert 'var answer = self.member.call_named(MEMBER_OP_SCORE, -1, f32_matrix(x, rows, cols, "X"),' in text
    assert 'return Windows(count_value(answer, String("n_splits")), 4096, MEMBER_OP_TRANSFORM, 1)' in text
    # (lane thin3-g3: each next() answers the core's (train, test) pairs)
    assert "each a (train, test) `Split` of the core's" in text


def test_nn_block_state_lends_float32_and_named_value_is_a_value():
    # lane forms-b (PW-4): an NN_BLOCK construction's arrays move into pins the Member keeps; (named_value) a Value
    params = [{"name": "h", "value": "array", "default": None, "required": True, "keyword_only": True, "doc": "H."},
              {"name": "affine_a", "value": "array|None", "default": None, "keyword_only": True, "doc": "A."}]
    text = render(manifest([estimator(name="S", family="NN_BLOCK", params=params)]))[OUT]
    assert "var h: List[Float32], h_cols: Int" in text
    assert 'put(keys, values, "h", lend_f32(pins, h^, h_cols))' in text
    assert "var affine_a: Optional[List[Float32]] = None, affine_a_cols: Int = 0" in text
    assert 'put(keys, values, "affine_a", lend_f32(pins, affine_a.take(), affine_a_cols))' in text
    assert "var pins = List[ArcPointer[List[Float32]]]()" in text and "self.member.pins = pins^" in text
    # lane mojo-compact: the pins are the Member's, not in its words: a lending struct writes the trait's clone over
    # through Member.clone (which shares them), the one struct method of that name
    struct = text.split("struct S(")[1]
    assert struct.count("    def clone(self) raises -> Self:") == 1
    assert "        return Self(wrapped=self.member.clone())" in struct
    nv = [{"name": "classes", "value": "array|None", "default": None, "keyword_only": True, "doc": "C.",
           "named_value": True}]
    text = render(manifest([estimator(name="M", params=nv)]))[OUT]
    # (lane adapters-thin Layer 2: one `put` per constructor parameter, the same key and value)
    assert "classes: Optional[Value] = None" in text and 'put(keys, values, "classes", classes.value().named())' in text


def test_function_split_and_parts_lines():
    f = {"name": "bin_edges", "module": "prep", "path": "prep.bin_edges", "doc": "E.", "c_pending": None,
         "arrays": [{"name": "x", "rank": 2, "dtypes": ["F64"]},
                    {"name": "atom_ptr", "rank": 1, "dtypes": ["I32"], "part_of": "molecules"}],
         "params": [],
         "outputs": [{"name": "edges", "kind": "array", "split_by": "n_bins", "split_minus": -1},
                     {"name": "n_bins", "kind": "array"},
                     {"name": "shape", "kind": "array", "container": "tuple", "item_types": ["int"]}]}
    text = render(manifest(functions=[f]))[mojo_template.FUNCTIONS_OUT]
    # lane adapters-thin (K3): the core cuts edges by n_bins; no FN_*_SPLIT_* constants, n_bins not offered
    assert 'FunctionOutputs.list("edges")' in text and "_SPLIT_" not in text
    assert "prep.bin_edges's n_bins is the core's sizes of a cut output: not offered" in text
    assert 'FunctionOutputs.ints("shape")' in text
    assert "prep.bin_edges's molecules may be given as its record's parts, each an array by its name: atom_ptr." in text


def test_core11_one_item_itself_and_digest_outputs():
    # lane last-g3 (core11's output keys): resample's one unnamed item is the output itself, several a list; a digest
    # output is the core's text of the outputs it lists
    f = {"name": "resample", "module": "utils", "path": "utils.resample", "doc": "R.", "c_pending": None,
         "arrays": [{"name": "arrays", "rank": 2, "dtypes": ["F64"], "list": True}], "params": [],
         "outputs": [{"name": "resampled", "kind": "array", "per_item": "arrays", "one_item_itself": True}]}
    g = {"name": "linprog", "module": "optimize", "path": "optimize.linprog", "doc": "L.", "c_pending": None,
         "arrays": [], "params": [],
         "outputs": [{"name": "x", "kind": "array"}, {"name": "fun", "kind": "scalar"},
                     {"name": "digest_", "kind": "scalar", "dtype": "TEXT", "digest": ["x", "fun"]}]}
    text = render(manifest(functions=[f, g]))[mojo_template.FUNCTIONS_OUT]
    assert ("utils.resample's resampled: one array given answers that array itself (FunctionOutputs.get(\"resampled\"))"
            in text)
    assert 'FunctionOutputs.list("resampled")' in text
    assert ("optimize.linprog's digest_ is the digest text of x, fun, written by the core: "
            'FunctionOutputs.text("digest_")') in text


def test_round2_function_output_keys():
    # lane forms-b round 2: bool_outputs, state_family, handle_family + given_param, split_ends (true / "offsets")
    f = {"name": "cross_validate", "module": "model_selection", "path": "model_selection.cross_validate", "doc": "CV.",
         "c_pending": None, "arrays": [], "params": [{"name": "cv", "value": "int|estimator|None"}],
         "outputs": [{"name": "packed", "kind": "scalar", "text": "bool"},
                     {"name": "estimator", "kind": "array", "state_family": "estimator_family"},
                     {"name": "estimator_family", "kind": "array"},
                     {"name": "splitter", "kind": "scalar", "handle_of": "SPLIT", "handle_family": 37,
                      "given_param": "cv"},
                     {"name": "train", "kind": "array", "split_by": "train_ends", "split_ends": True},
                     {"name": "train_ends", "kind": "array"},
                     {"name": "members", "kind": "array", "split_by": "offsets", "split_ends": "offsets"},
                     {"name": "offsets", "kind": "array"}]}
    text = render(manifest(functions=[f]))[mojo_template.FUNCTIONS_OUT]
    assert 'FunctionOutputs.flag("packed")' in text
    # (lane thin3-g3: the core answers the states as (family, handle) rows; no families constant)
    assert 'FunctionOutputs.take_state("estimator", item)' in text
    assert "_STATE_FAMILY" not in text
    assert "comptime FN_MODEL_SELECTION_CROSS_VALIDATE_SPLITTER_HANDLE_FAMILY = 37" in text
    assert 'comptime FN_MODEL_SELECTION_CROSS_VALIDATE_SPLITTER_GIVEN_PARAM = "cv"' in text
    # lane adapters-thin (K3): train / members cut by the core, read with FunctionOutputs.list; no SPLIT constants
    assert 'FunctionOutputs.list("train")' in text and 'FunctionOutputs.list("members")' in text
    assert "_SPLIT_ENDS" not in text


def test_a_state_output_says_how_its_model_is_taken():
    # lane w632 (a parity defect: a function's state was an AnsweredState no method could be called on): its generated
    # line names AnsweredState.member, the Member the class wraps (mojo_api/functions.mojo)
    f = {"name": "read_h5ad", "module": "adapters.h5ad", "path": "adapters.h5ad.read_h5ad", "doc": "Read.",
         "c_pending": None, "arrays": [], "params": [{"name": "path", "value": "str"}],
         "outputs": [{"name": "adata", "kind": "state", "dtype": "I64", "rank": 1, "kind_name": "SingleCellData"}]}
    text = render(manifest(functions=[f]))[mojo_template.FUNCTIONS_OUT]
    assert ("#: adapters.h5ad.read_h5ad's adata is a new SingleCellData: var s = FunctionOutputs.take_state(\"adata\", "
            "0), then SingleCellData(wrapped=s.member()).") in text


def test_round2_method_keys():
    # lane forms-b round 2: fit_keywords_of (forwarded fit keywords), x_rank4 (doc); lane runtime-decisions: no
    # "exog_rows" doc (the core lays exog out)
    fitk = method(fit_keywords_of="estimator")
    pred = method("predict", "PREDICT", "rows", x_rank4=True)
    text = render(manifest([estimator(methods=[fitk, pred])]))[OUT]
    assert "fit_params_keys: Optional[List[String]] = None" in text
    assert "fit_params_values: Optional[List[SchemaValue]] = None" in text
    assert "                fit_keys.append(fk_[k_].copy())" in text
    assert "Images (n, c, h, w) go as x of rows n and cols c * h * w, C order." in text
    assert "exog:" not in mojo_template.mojo_forms_doc({})


def test_no_generated_case_files():
    # lane adapters-thin Layer 3: the function and split cases are replayed from the one case file by the C program;
    # the template writes no case code
    f = {"name": "f", "module": "m", "path": "m.f", "doc": "F.", "c_pending": None,
         "arrays": [{"name": "a", "rank": 1, "dtypes": ["TEXT"]}], "outputs": [], "params": []}
    files = render(manifest(functions=[f]), {"functions": [{"function": "m.f", "cases": []}]})
    assert "src/mojo_api/function_conformance_generated.mojo" not in files
    assert "run_split_conformance" not in files[OUT]


# ---- lane adapter-names: every emitted name through mojo_name (names.ident), checked by check_adapter_names

from adapter_templates import names  # noqa: E402
import check_adapter_names  # noqa: E402


def reserved_manifest():
    """A method `match`, a fit keyword `out`, a constructor parameter `read`, an attribute `case`, a dotted function."""
    fit = method(params=[{"name": "out", "doc": "A keyword.", "value": "int", "default": 1, "keyword_only": True}])
    match = method("match", "PREDICT", "rows")
    attrs = [{"name": "case", "dtype": "F64", "rank": 1, "shape": "[n]", "doc": "A case."}]
    est = estimator(methods=[fit, match], attributes=attrs,
                    params=[{"name": "read", "doc": "A setting.", "value": "int", "default": 2, "keyword_only": False}])
    f = {"name": "Cls.method", "module": "", "path": "Cls.method", "doc": "Scoped.", "c_pending": None,
         "arrays": [], "params": [], "outputs": [{"name": "out", "kind": "array"}]}
    return manifest([est], functions=[f])


def test_reserved_method_keyword_parameter_and_attribute_are_renamed():
    text = render(reserved_manifest())[OUT]
    # the method `match` is match_value, its docs give the core name; the core still runs `match`
    assert "    def match_value(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:" in text
    assert "Its core name is `match`." in text
    assert "    def match(" not in text
    # the fit keyword `out` (AGENTS.md part 6) is out_value; the core's key stays "out"
    assert "out_value: Optional[Int] = None" in text and 'fit_keys.append(String("out"))' in text
    # the constructor parameter `read` is read_value; the key stays "read"
    # (lane adapters-thin Layer 2: one helper call per parameter)
    assert "read_value: Int = 2" in text and 'put(keys, values, "read", named_int(read_value))' in text
    # the attribute `case` is case_value; the core's attribute key stays "case"
    assert "    def case_value(self)" in text and "    def case(" not in text
    assert 'String("case")' in text


def test_dotted_function_gives_a_legal_comptime_name():
    text = render(reserved_manifest())[mojo_template.FUNCTIONS_OUT]
    assert 'comptime FN_CLS_METHOD = "Cls.method"' in text
    assert mojo_template.fn_constant("Cls.method") == "FN_CLS_METHOD"
    assert names.legal("mojo", mojo_template.fn_constant("a-b.c"), "constant") is None


def test_identifiers_of_the_tiny_manifest_pass_the_check():
    rows = list(mojo_template.identifiers(mojo_template.plan.build_plans(reserved_manifest())))
    emitted = {(kind, core): out for _, kind, core, out in rows}
    assert emitted[("method", "match")] == "match_value"
    assert emitted[("attribute", "case")] == "case_value"
    assert emitted[("constant", "Cls.method")] == "FN_CLS_METHOD"
    assert ("param", "out_value") in {(k, c) for _, k, c, _ in rows}
    assert check_adapter_names.check_identifiers("mojo", rows) == []


def test_an_illegal_or_colliding_row_fails_the_check():
    bad = [("struct:T", "method", "match", "match")]
    assert any("match" in f and "mojo" in f for f in check_adapter_names.check_identifiers("mojo", bad))
    clash = [("struct:T", "method", "match", "match_value"), ("struct:T", "method", "match_value", "match_value")]
    assert any("collides" in f for f in check_adapter_names.check_identifiers("mojo", clash))


def test_load_is_the_cores_load_as():
    # lane thin6-g3: the class of a model file is checked by the core (Member.load_as), never by the struct's own compare
    text = render(manifest([estimator("T", model_file=True)]))[OUT]
    assert "        return Self(wrapped=Member.load_as(bytes, Self.class_name()))" in text
    assert "this model file holds a" not in text


def test_compact_form_writes_the_common_methods_once():
    # lanes thin6-g3 and mojo-compact (the one form; its switch deleted): the traits are written once and each struct
    # adopts one, writing only its required methods (core_words, BY VALUE; class_name for a model-file class); the
    # five common methods and load / save are not repeated
    assert not hasattr(mojo_template, "COMPACT_COMMON")
    text = render(manifest([estimator("T", model_file=True), estimator("U", model_file=False)]))[OUT]
    assert text.count("trait MojolearnModel:") == 1 and text.count("trait MojolearnModelFile(MojolearnModel):") == 1
    assert "struct T(MojolearnModelFile, Movable):" in text and "struct U(MojolearnModel, Movable):" in text
    for head in ("    def clone(self) raises -> Self:", "    def digest(self) raises -> String:",
                 "    def training_digest(self) raises -> String:", "    def runtime_numeric_mode(self) -> String:",
                 "    def runtime_vendor(self) raises -> String:", "    def save_bytes(self) raises -> List[UInt8]:",
                 "    def load(bytes: List[UInt8]) raises -> Self:"):
        assert text.count(head) == 1, head  # the trait's only
    # the required method answers a value (a reference into the struct is refused by the toolchain)
    assert "ref [self]" not in text
    assert text.count("    def core_words(self) -> MemberWords:") == 3  # the trait's and two structs'
    assert text.count("        return self.member.words()") == 2
    assert "    Member, MemberWords, Seed, Value," in text
    assert '        return String("T")' in text and '        return String("U")' not in text


def test_a_model_file_struct_with_a_core_load_writes_the_traits_load_over():
    # lane mojo-compact (STRUCT_OVERLOADS): Sequential's core constructor `load(keys, values)` is an overload beside the
    # trait's load(bytes): the struct writes load(bytes) itself (the override form of the trial), never a default
    # beside a struct overload
    seq = estimator("Seq", model_file=True)
    ld = estimator("Seq.load", constructs="Seq", methods=[], doc="Make a Seq.")
    text = render(manifest([seq, ld]))[OUT]
    struct = text.split("struct Seq(")[1]
    assert struct.count("    def load(bytes: List[UInt8]) raises -> Self:") == 1
    assert "    def load(var keys: List[String], var values: List[SchemaValue]) raises -> Seq:" in struct
    plain = render(manifest([estimator("T", model_file=True)]))[OUT].split("struct T(")[1]
    assert "def load(" not in plain


def test_a_model_file_struct_keeps_its_core_save_beside_the_traits_save_bytes():
    # audit w685a: the trait's bytes form is save_bytes (Python's runtime name), so Sequential's core method
    # save(path, optimizer) is the struct's one save, with no zero-argument save() beside it; the struct writes no
    # save_bytes of its own (the trait's default), and generation does not fail on the helper
    save = method("save", "PREDICT", "result", inputs=[], call="admit", query=1, positional=[],
                  output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                  outputs=[{"name": "result", "kind": "none", "dtype": None, "shape": None, "role": "values"}])
    text = render(manifest([estimator("Seq", methods=[method(), save], model_file=True)]))[OUT]
    struct = text.split("struct Seq(")[1].split("\nstruct ")[0]
    assert struct.count("    def save(") == 1
    assert "def save(self) raises -> List[UInt8]:" not in struct and "def save_bytes(" not in struct
    plain = render(manifest([estimator("T", model_file=True)]))[OUT].split("struct T(")[1].split("\nstruct ")[0]
    assert "def save(" not in plain and "def save_bytes(" not in plain


def test_a_core_member_named_save_bytes_fails_generation():
    # audit w685a: save_bytes is the helper of every model-file struct (the names rule: generation fails)
    clash = method("save_bytes", "PREDICT", "result", inputs=[], call="admit", query=1, positional=[],
                   output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                   outputs=[{"name": "value", "kind": "data", "dtype": "U8", "shape": None, "role": "values"}])
    try:
        render(manifest([estimator("T", methods=[method(), clash], model_file=True)]))
    except mojo_template.NameClash:
        return
    raise AssertionError("a core member named save_bytes generated")


def test_a_core_member_named_core_words_fails_generation():
    # lane mojo-compact: the trait's required method is a helper of every struct (the names rule: generation fails)
    clash = method("core_words", "PREDICT", "result", inputs=[], call="admit", query=1, positional=[],
                   output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                   outputs=[{"name": "value", "kind": "data", "dtype": "F64", "shape": None, "role": "values"}])
    try:
        render(manifest([estimator(methods=[method(), clash])]))
    except mojo_template.NameClash as why:
        assert "core_words" in str(why)
    else:
        raise AssertionError("a core method named as the trait's required method was generated")


def test_held_arrays_are_one_construction_call():
    # lane mojo-over-c: a construction's held arrays go in the one call (Member.with_block, the C entry
    # mojolearn_estimator_new_with_block): the core delivers them; no construct_block after the construction
    e = {"name": "Opt", "doc": "An optimizer.", "family": "NN_OPTIM", "construct_fit": None,
         "params": [{"name": "params", "keyword_only": False}], "held": [{"param": "params", "method": "bind_params"}],
         "dict_delivered": []}
    text = "\n".join(mojo_template.init_text(e))
    # (lane w682c: the held arrays, written in place at every step, are lent WritableMatrix; the Member keeps their
    # views)
    assert ('        self.member = Member.with_block(String("Opt"), keys^, values^, writable_views(params), '
            'List[String](), True, MemberMatrix())') in text
    assert "params: List[WritableMatrix]" in text
    assert "construct_block" not in text and 'self.member = Member(String("Opt")' not in text


def test_delivered_arrays_are_one_construction_call_when_given():
    # lane mojo-over-c: a dict param's named arrays, when given, go in the one call; else the plain construction
    e = {"name": "LM", "doc": "A model.", "family": "NN_SEQUENTIAL", "construct_fit": None,
         "params": [{"name": "parameters", "keyword_only": False}], "held": [],
         "dict_delivered": [{"param": "parameters", "method": "load_registry"}]}
    text = "\n".join(mojo_template.init_text(e))
    assert "        if parameters_keys and parameters_arrays:" in text
    assert ('            self.member = Member.with_block(String("LM"), keys^, values^, parameters_arrays.value(), '
            'parameters_keys.value(), False, MemberMatrix())') in text
    assert '            self.member = Member(String("LM"), keys^, values^)' in text
    assert "construct_block" not in text


def test_several_state_outputs_pass_their_names():
    # lane mojo-over-c: the entry keeps each state output in the call's RESULT as (family, handle) under the output's
    # name; lane mojo-audit: the generated call names them (Member._admit reads each by name: an output not made this
    # call has no field)
    states = [{"name": "body", "kind": "state", "kind_name": "Program"},
              {"name": "otherwise", "kind": "state", "kind_name": "Program"}]
    load = method("load_control", "PREDICT", "result", inputs=[], call="admit", query=7, positional=[],
                  output={"form": "result", "dtype": None, "shape": None, "role": "values"}, outputs=states)
    text = render(manifest([estimator(methods=[method(), load])]))[OUT]
    assert '        state_names_.append(String("body"))' in text
    assert '        state_names_.append(String("otherwise"))' in text
    assert ("        return self.member.call_admit_states(MEMBER_OP_PREDICT, 7, keys, values, arrays_, List[String](), "
            "flags_, state_names_, words_, states_)") in text
    assert "states_[2j + 1] (their member families)" in text


def test_struct_helpers_are_renamed_and_a_clash_fails():
    # lane matlab-mojo (the names rule): the struct's helpers are runtime_numeric_mode / runtime_vendor / kernel_devices
    # / kernel_modes (CausalLM's own numeric_mode_used / vendor_used had two definitions of one signature); a core
    # member meeting a helper fails generation
    text = render(manifest([estimator()]))[OUT]
    assert "    def runtime_numeric_mode(self) -> String:" in text and "    def runtime_vendor(self)" in text
    assert "    def kernel_devices() -> List[String]:" in text and "    def kernel_modes() -> List[String]:" in text
    assert "def numeric_mode_used(self)" not in text and "def devices()" not in text
    clash = method("digest", "PREDICT", "result", inputs=[], call="admit", query=1, positional=[],
                   output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                   outputs=[{"name": "value", "kind": "data", "dtype": "F64", "shape": None, "role": "values"}])
    try:
        render(manifest([estimator(methods=[method(), clash])]))
    except mojo_template.NameClash as why:
        assert "digest" in str(why)
    else:
        raise AssertionError("a core method named as a struct helper was generated")


def test_public_taken_method_keeps_its_core_name():
    # lane matlab-mojo (plan `public_taken`): Python's one name `forward` for two core methods: the second is its core
    # name forward_tensor (was a second `forward`)
    fwd = method("forward", "PREDICT", "rows")
    tensor = method("forward_tensor", "PREDICT", "rows", python_name="forward")
    text = render(manifest([estimator(methods=[method(), fwd, tensor])]))[OUT]
    assert "    def forward_tensor(" in text


def test_dict_arrays_params_are_offered_as_the_dict_keys_and_values():
    # lane matlab-mojo (fix-cpp-args audit, owed): fit_conformalize's fit_params / predict_params (manifest
    # "dict_arrays") are offered as `<name>_keys` / `<name>_values` and sent as the DICT naming the block's entries
    arr = {"role": "input", "dtypes": ["F32", "F64"], "rank": [1, 2], "optional": False, "variadic": False}
    dict_param = {"value": "dict|None", "default": None, "keyword_only": False, "stage": "call", "doc": "",
                  "dict_arrays": True}
    fc = method("fit_conformalize", "PREDICT", "result", inputs=[], call="admit", query=2, arrays_named=True,
                positional=["X", "y", "fit_params", "predict_params", "params_arrays"],
                output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                params=[dict(dict_param, name="fit_params"), dict(dict_param, name="predict_params")],
                outputs=[{"name": "self", "kind": "self"}],
                arrays=[dict(arr, name="X"), dict(arr, name="y"),
                        dict(arr, name="params_arrays", optional=True, variadic=True,
                             dict_of=["fit_params", "predict_params"])])
    text = render(manifest([estimator(methods=[method(), fc])]))[OUT]
    assert ("fit_params_keys: Optional[List[String]] = None, fit_params_values: Optional[List[Float64]] = None, "
            "predict_params_keys: Optional[List[String]] = None") in text
    assert '        if fit_params_keys:\n            keys.append(String("fit_params"))' in text
    assert "values.append(named_dict(predict_params_keys.value(), predict_params_values.value()))" in text
    assert "return self.member.call_admit_named(MEMBER_OP_PREDICT, 2, keys, values, arrays_, array_keys_," in text
    # audit matlab-mojo: the declared arrays go under their CORE names, written by the generated body; the caller names
    # only the variadic list's entries, one name per array
    assert ("    def fit_conformalize(mut self, X: MemberMatrix, y: MemberMatrix, params_arrays: List[MemberMatrix], "
            "params_arrays_keys: List[String], *, ") in text
    assert '        arrays_.append(X)\n        array_keys_.append(String("X"))' in text
    assert '        arrays_.append(y)\n        array_keys_.append(String("y"))' in text
    assert "        if len(params_arrays_keys) != len(params_arrays):" in text
    assert "            array_keys_.append(params_arrays_keys[k_])" in text
    assert "array_keys_: List[String]" not in text.split("def fit_conformalize(")[1].split("\n")[0]


def _named_block(name, arrays):
    return method(name, "PREDICT", "result", inputs=[], positional=[], call="admit", query=3, arrays_named=True,
                  output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                  outputs=[{"name": "self", "kind": "self"}], arrays=arrays)


def test_a_named_block_optional_array_is_sent_only_when_given():
    # lane w929 (as C++ / Rust / Go): MoEBlock.set_weights(router, MemberMatrix(), MemberMatrix()) sends the router
    # alone; the other two went as names with no data, which the core's by-name reading took for empty weights
    arr = {"role": "input", "dtypes": ["F32"], "rank": [1, 2], "optional": True, "variadic": False}
    text = render(manifest([estimator(methods=[method(), _named_block("set_weights", [
        dict(arr, name="router"), dict(arr, name="down_proj"), dict(arr, name="bias", optional=False)])])]))[OUT]
    assert ("    def set_weights(mut self, router: MemberMatrix, down_proj: MemberMatrix, bias: MemberMatrix) "
            "raises -> NamedOutputs:") in text
    for n in ("router", "down_proj"):
        assert ('        if %s.data != 0:\n            arrays_.append(%s)\n            array_keys_.append(String("%s"))\n'
                % (n, n, n)) in text
    # a required one keeps its slot, so the core refuses it by its name
    assert '\n        arrays_.append(bias)\n        array_keys_.append(String("bias"))\n' in text


def test_a_named_block_of_the_callers_names_takes_the_names_and_the_arrays():
    # one declared list, or no declared array at all (a layer's load_state_dict: it took names and no arrays, w929)
    layers = {"name": "layers", "role": "input", "dtypes": ["F32"], "rank": [1, 2], "variadic": True}
    text = render(manifest([estimator(methods=[method(), _named_block("load_layers", [layers]),
                                               _named_block("load_state_dict", [])])]))[OUT]
    for name, arg in (("load_layers", "layers"), ("load_state_dict", "arrays")):
        assert ("    def %s(mut self, array_keys_: List[String], %s: List[MemberMatrix]) raises -> NamedOutputs:"
                % (name, arg)) in text
        assert ("        for k_ in range(len(%s)):  # driver-loop: over the caller's arrays\n"
                "            arrays_.append(%s[k_])\n" % (arg, arg)) in text


def test_a_frozen_value_that_may_be_a_float_is_a_float64():
    # audit w775: wishart(df, scale) with df "int|float": the first word typed it Int, so df = 3.5 could not be passed
    def value(words, **kw):
        return dict({"name": "v", "value": words, "default": None, "required": False}, **kw)

    scale = {"name": "scale", "optional": False}
    f = {"path": "stats.wishart.mean", "arrays": [scale], "params": [value("int|float", name="df", required=True)]}
    formals, lays = mojo_template.frozen_formals("stats.wishart", f, ["df", "scale"])
    assert formals == ["df: Float64", "var scale: FunctionArray"]
    assert "        held_values.append(named_float(df))" in lays
    # an optional one, a whole number, and a method's own argument
    f = {"path": "stats.t.mean", "arrays": [], "params": [value("float|int|None", name="df"), value("int|None", name="n")]}
    assert mojo_template.frozen_formals("stats.t", f, ["df", "n"])[0] == [
        "df: Optional[Float64] = None", "n: Optional[Int] = None"]
    f = {"path": "stats.norm.interval", "arrays": [], "params": [value("int|float", name="confidence_level")]}
    formals, lays = mojo_template.frozen_own_formals(f, [{"name": "confidence_level", "array": False}])
    assert formals == ["confidence_level: Optional[Float64] = None"]
    assert "            own_values.append(named_float(confidence_level.value()))" in lays


def test_an_unused_parameter_fails_generation():
    # audit matlab-mojo (rust_template's rule, audit fix-cpp-args): a def naming a parameter its body never reads is a
    # generation failure; a docstring, a comment or a string naming it is no use; `_name` is unread on purpose
    text = "\n".join([
        "struct S(Movable):",
        "    def f(mut self, x: Int, y: Int) raises -> Int:",
        '        """y is only documented."""',
        '        var s = String("y")',
        "        return x  # y",
        "",
        "    def g(self, _z: Int, *, w: Optional[Int] = None) -> Int:",
        '        """A docstring',
        "        of two lines naming nothing.",
        '        """',
        "        if w:",
        "            return w.value()",
        "        return 0",
        "",
        "    def h(self, v: Int) -> Int: return v",
        "",
        "trait T:",
        "    def k(self, q: Int) -> Int:",
        "        ...",
    ])
    assert mojo_template.mojo_unused_parameters(text) == [(2, "f", "y")]
    try:
        mojo_template.no_unused_parameters("x.mojo", text)
    except mojo_template.UnusedParameter as why:
        assert "line 2 f(... y ...)" in str(why)
    else:
        raise AssertionError("an unused parameter was generated")
    # the whole render runs the check: a class-codes score writes its unread count unnamed
    y = {"name": "y", "dtype": "I32", "shape": "[n]", "optional": False, "class_codes": True, "labels": False}
    fit = method(inputs=[x_input(), y], positional=["X", "y"])
    score = method("score", "SCORE", "scalar", inputs=[x_input(), y], positional=["X", "y"],
                   output={"form": "scalar", "dtype": "F64", "shape": None, "role": "values"})
    text = render(manifest([estimator(role="classifier", methods=[fit, score])]))[OUT]
    for line in text.split("\n"):
        if line.startswith("    def score(") and "List[Int32]" in line:
            assert "_classes: Int" in line and " classes: Int" not in line, line


def test_two_core_members_of_one_mojo_name_fail_generation():
    # audit matlab-mojo (the names rule): a method and an attribute of one Mojo name are two definitions in one struct;
    # generation fails naming both
    clash = method("alpha", "PREDICT", "result", inputs=[], call="admit", query=1, positional=[],
                   output={"form": "result", "dtype": None, "shape": None, "role": "values"},
                   outputs=[{"name": "value", "kind": "data", "dtype": "F64", "shape": None, "role": "values"}])
    attrs = [{"name": "alpha", "dtype": "F64", "rank": 0, "shape": "[]", "doc": "A."}]
    try:
        render(manifest([estimator(methods=[method(), clash], attributes=attrs)]))
    except mojo_template.NameClash as why:
        assert "alpha" in str(why)
    else:
        raise AssertionError("a method and an attribute of one Mojo name were generated")


def test_label_sets_replace_the_counts_and_values_forms():
    # lane mojo-fix (core8 FOR THE LANGUAGE LANES): a method whose Python y is its samples' label sets (manifest
    # "python_ragged") takes one list of labels per sample, numbers or texts, through Member.call_label_sets; the
    # counts-as-X and flattened-y forms are gone (the caller's flatten-and-count)
    counts = x_input(shape="[n,1]")
    y = {"name": "y", "dtype": "I32", "shape": "[m]", "optional": False, "class_codes": True, "labels": True}
    ragged = {"y": {"counts": "X", "values": "y"}}
    fit = method(inputs=[counts, y], positional=["X", "y"], python_ragged=ragged)
    tr = method("transform", "TRANSFORM", "rows", inputs=[counts, y], positional=["X", "y"], python_ragged=ragged,
                output={"form": "rows", "dtype": "I32", "shape": "[n,k]", "role": "values"})
    ft = method("fit_transform", "FIT", "rows", inputs=[counts, y], positional=["X", "y"], python_ragged=ragged,
                fit_output="TRANSFORM", output={"form": "rows", "dtype": "I32", "shape": "[n,k]", "role": "values"})
    text = render(manifest([estimator("MLB", methods=[fit, tr, ft])]))[OUT]
    mlb = text[text.index("struct MLB("):]
    assert "    def fit(mut self, y: List[List[Float64]]) raises:" in mlb
    assert "    def fit(mut self, y: List[List[String]]) raises:" in mlb
    assert "        _ = self.member.call_label_sets(MEMBER_OP_FIT, -1, y)" in mlb
    assert "    def transform(mut self, y: List[List[Float64]]) raises -> NamedOutputs:" in mlb
    assert "        return self.member.call_label_sets(MEMBER_OP_TRANSFORM, -1, y)" in mlb
    assert "        return self.member.call_label_sets(MEMBER_OP_FIT, MEMBER_OP_TRANSFORM - 1, y)" in mlb
    assert "def fit(mut self, x: List[Float32]" not in mlb and "def transform(mut self, x: List[Float32]" not in mlb


def test_verify_goes_through_the_c_entries():
    # lane mojo-over-c: the generated verify calls mojolearn_verify_run / _coverage and reads the report's RESULT
    # through mojo_api/capi_pack.mojo; it imports no core module
    verify = {"tamper": 1, "outcomes": {"matched": 0, "differs": 1}, "kinds": {"estimator": 0, "function": 1},
              "report": [("lane", "text"), ("kind", "int"), ("outcome", "int")],
              "coverage": [("name", "text"), ("lane", "int")]}
    # the verify test's argument name and the every-test lane word, as the manifest states them (plan.build_plans'
    # "test" and "all")
    facts = manifest_facts.facts()
    verify.update({"test": facts["verify_test"], "all": facts["verify_all"]})
    text = mojo_template.verify_text(verify)
    # the C entries through the adapter's own extern declarations (mojo_api/capi_extern.mojo), the handshake first;
    # nothing imported from the core's sources
    assert "from mojo_api.capi_extern import mojolearn_verify_run, mojolearn_verify_coverage" in text
    assert "    capi_handshake()" in text and "from capi." not in text
    # every test (VERIFY_ALL, the manifest's verify_all) unless one is named: its lane by mojolearn_verify_find
    assert "comptime VERIFY_ALL = %d" % facts["verify_all"] in text
    assert ("def verify(tamper: Bool = False, %s: String = String(\"\")) raises -> List[VerifyRow]:"
            % facts["verify_test"]) in text
    assert ("    var lane = Int(VERIFY_ALL) if %s.byte_length() == 0 else _verify_lane(%s)"
            % (facts["verify_test"], facts["verify_test"])) in text
    assert "capi_check(mojolearn_verify_find(Int(name.unsafe_ptr()), Int(lane.unsafe_ptr())))" in text
    assert "    capi_check(mojolearn_verify_run(lane, VERIFY_TAMPER if tamper else 0, " in text
    assert "    capi_check(mojolearn_verify_coverage(Int(made.unsafe_ptr())))" in text
    assert "result_free(handle)" in text
    assert "from core." not in text and "verify_run_report" not in text and "process_setup" not in text


def test_a_float_default_spelled_as_an_integer_is_a_float_literal():
    # `mojo precompile` of src/mojo_api refused OPTICS's `p: Optional[Float64] = 2` (an integer literal does not
    # convert to Optional[Float64]): a float parameter's number default is a float literal whatever its spelling
    assert mojo_template.mojo_literal(2, "Optional[Float64]") == "2.0"
    assert mojo_template.mojo_literal(-1, "Float64") == "-1.0"
    assert mojo_template.mojo_literal(0.5, "Optional[Float64]") == "0.5"
    assert mojo_template.mojo_literal(2, "Optional[Int]") == "2" and mojo_template.mojo_literal(3, "Int") == "3"
    assert mojo_template.mojo_literal(True, "Bool") == "True"
    est = estimator(params=[{"name": "p", "doc": "A power.", "value": "float|None", "default": 2,
                             "keyword_only": False},
                            {"name": "tol", "doc": "A tolerance.", "value": "float", "default": 1000,
                             "keyword_only": False}])
    text = render(manifest([est]))[OUT]
    assert "p: Optional[Float64] = 2.0" in text and "tol: Float64 = 1000.0" in text
    assert "p: Optional[Float64] = 2," not in text


def test_contains_is_the_plain_method_contains():
    # Mojo's `__contains__` takes exactly (self, item); the admit form (Checkpoint, SafetensorsFile, HFConfig) takes the
    # output words and the key by keyword, so the precompile refused "'__contains__' requires 2 operands"
    contains = {"name": "contains", "public": "__contains__", "protocol": "contains"}
    assert mojo_template.method_ident(contains) == "contains"
    # a Python special name with no Mojo protocol form takes its core name, never the dunder
    assert mojo_template.method_ident(dict(contains, protocol=None)) == "contains"
    # the protocol forms Mojo writes with their own shape keep theirs
    assert mojo_template.method_ident({"name": "__call__", "public": "__call__", "protocol": "call"}) == "__call__"
    assert mojo_template.method_ident({"name": "len", "public": "__len__", "protocol": "len"}) == "__len__"


def _kw(name, value, items=None, required=False, default=None):
    p = {"name": name, "value": value, "default": default, "keyword_only": False, "stage": "call", "doc": "K."}
    if items:
        p["items"] = items
    if required:
        p["required"] = True
    return p


def _admit(name, params):
    return method(name, "PREDICT", "result", inputs=[], call="admit", query=5, positional=[],
                  output={"form": "result", "dtype": None, "shape": None, "role": "values"}, params=params,
                  outputs=[{"name": "ids", "kind": "data", "dtype": "I64", "shape": None, "role": "values"}])


def test_an_admit_methods_lists_take_their_items_type_required_first():
    """(2026-12-17) Tokenizer.encode_batch had no `texts` (a list param was left out of the typed method): each list
    is typed by its schema items, a required one a plain argument first."""
    enc = _admit("encode_batch", [_kw("texts", "list", "text", required=True),
                                  _kw("batch", "list", "integer_lists", required=True),
                                  _kw("axes", "list", "number", required=True),
                                  _kw("names", "list|None", "text"),
                                  _kw("ffn", "list", "any"),
                                  _kw("add_special_tokens", "bool", default=True)])
    text = render(manifest([estimator(methods=[method(), enc])]))[OUT]
    assert ("    def encode_batch(mut self, texts: List[String], batch: List[List[Int64]], axes: List[Float64], *, "
            "names: Optional[List[String]] = None, ffn: Optional[Value] = None, add_special_tokens: Optional[Bool] = "
            "None) raises -> NamedOutputs:") in text
    assert '        keys.append(String("texts"))\n        values.append(named_texts(texts))' in text
    assert "values.append(named_integer_lists(batch))" in text
    assert "values.append(named_numbers(axes))" in text
    assert "values.append(named_texts(names.value()))" in text
    assert "values.append(ffn.value().named())" in text
    assert "    named_integer_lists," in text


def test_an_admit_union_of_a_scalar_and_a_list_and_a_dict_are_values():
    """(2026-12-17) Session.max_pool2d's kernel_size (int|list) was an Int, an optimizer's load_state_dict state (dict)
    was left out: both are a Value now, either form given."""
    pool = _admit("max_pool2d", [_kw("kernel_size", "int|list", required=True), _kw("state", "dict", required=True)])
    text = render(manifest([estimator(methods=[method(), pool])]))[OUT]
    assert "kernel_size: Optional[Value] = None" in text and "state: Optional[Value] = None" in text
    assert "values.append(kernel_size.value().named())" in text


def test_a_constructors_byte_string_list_is_bytes():
    """(2026-12-17) Tokenizer(tokens, merges): byte-string lists were List[Float64] in the constructor."""
    e = estimator(params=[dict(_kw("tokens", "list", required=True), bytes=True)])
    text = render(manifest([e]))[OUT]
    assert "tokens: List[List[UInt8]]" in text
    assert 'put(keys, values, "tokens", named_bytes(tokens))' in text


def test_a_constructors_union_of_structured_forms_is_a_value():
    """(2026-12-17) A required array|list constructor parameter had no Mojo argument at all."""
    e = estimator(params=[_kw("centers", "array|list", required=True), _kw("only_none", "None")])
    text = render(manifest([e]))[OUT]
    assert "centers: Optional[Value] = None" in text
    assert 'put(keys, values, "centers", centers.value().named())' in text
    assert "only_none: " not in text   # only None is taken: no argument, the core's default holds


def test_a_typed_method_leaving_out_a_required_parameter_fails_generation():
    """PLANTED FAULT: a required keyword given no form (admit_form forced to None) fails generation in words, never a
    method without it."""
    enc = _admit("encode_batch", [_kw("texts", "list", "text", required=True)])
    saved = mojo_template.admit_form
    mojo_template.admit_form = lambda q: None
    try:
        render(manifest([estimator(methods=[method(), enc])]))
    except mojo_template.plan.RequiredParamOmitted as why:
        assert "texts" in str(why) and "mojo template" in str(why)
    else:
        raise AssertionError("a typed method left out its required parameter")
    finally:
        mojo_template.admit_form = saved


def test_a_list_param_without_items_fails_generation():
    enc = _admit("encode_batch", [_kw("texts", "list", required=True)])
    try:
        render(manifest([estimator(methods=[method(), enc])]))
    except mojo_template.plan.ListItemsMissing as why:
        assert "texts" in str(why)
    else:
        raise AssertionError("a list param with no items was typed by guess")


LAYERS = {"name": "layers", "value": "estimator_list|None", "default": None, "keyword_only": False, "stage": "construct",
          "doc": "L."}


def _listed(varargs=True, sequence=False):
    """Lane w664a: a class whose first parameter is an estimator list (Sequential's layers): with the class-level
    "varargs" (and, `sequence`, "sequence_of" over its method `layers`, of no input, answered by name as the real
    Sequential.layers is), or without it (Pipeline's, VotingClassifier's form: the same first list, no "varargs")."""
    methods = [method()]
    kw = {"varargs": "layers"} if varargs else {}
    if sequence:
        methods.append(method("layers", "TRANSFORM", "result", inputs=[], positional=[], outputs=[
            {"name": "records", "kind": "data", "dtype": "F64", "shape": "[n,k]", "role": "values"}]))
        kw["sequence_of"] = "layers"
    return estimator(methods=methods, params=[dict(LAYERS)], **kw)


def test_a_varargs_class_gets_a_second_init_and_a_class_without_it_its_old_text():
    """Lane w664a (lane w664's `_init_text` varargs form): `T(a.core_words(), b.core_words())`, a homogeneous variadic
    of MemberWords gathered once into the EstimatorList the first form's Value.estimators takes (the same named value,
    the same C call); a class without "varargs" gets exactly its old text: that second __init__ (and its blank line)
    and the EstimatorList import are the difference."""
    lines = render(manifest([_listed()]))[OUT].splitlines()
    sig = "    def __init__(out self, first: MemberWords, *rest: MemberWords) raises:"
    a = lines.index(sig)
    body = lines[a + 2:a + 9]
    assert body[2:] == ["        var items_ = EstimatorList()", "        items_.add(first)",
                        "        for w_ in rest:  # driver-loop: over the constructor's items (once per construction)",
                        "            items_.add(w_)",
                        '        put(keys, values, "layers", Value.estimators(items_).named())']
    b = lines.index("    def __init__(out self, *, var wrapped: Member):", a)
    assert lines[a - 1] == "" and lines[b - 1] == ""
    imported = "from mojo_api.member import EstimatorList"
    assert imported in lines
    without = render(manifest([_listed(varargs=False)]))[OUT].splitlines()
    assert sig not in without and imported not in without
    assert [x for x in lines[:a - 1] + lines[b - 1:] if x != imported] == without


def test_sequence_of_gives_len_and_getitem_over_the_methods_answer():
    """Lane w664a (`sequence_text`): the manifest's "sequence_of" (Sequential.layers) gives Python's len(model) and
    model[i] as Mojo's protocol names, __len__ and __getitem__ (a NestedItem: the RESULT owned, item i's fields read by
    their place), over the answer's root count; NestedItem imported only then."""
    lines = render(manifest([_listed(varargs=False, sequence=True)]))[OUT].splitlines()
    k = lines.index("    def __len__(mut self) raises -> Int:")
    assert lines[k + 2] == '        return max(self.layers().count(""), 0)'
    k = lines.index("    def __getitem__(mut self, i: Int) raises -> NestedItem:")
    assert lines[k + 2:k + 7] == [
        "        var answer = self.layers()", '        var n = answer.count("")', "        if i < 0 or i >= n:",
        '            raise Error("IndexError: index " + String(i) + " is out of range for " + String(n) + " items")',
        "        return NestedItem(answer^, String(i))"]
    assert "from mojo_api.member import NestedItem" in lines
    plain = render(manifest([dict(_listed(varargs=False, sequence=True), sequence_of=None)]))[OUT]
    assert "    def layers(mut self) raises -> NamedOutputs:" in plain
    assert "NestedItem" not in plain and "def __len__(mut self)" not in plain


def test_a_fit_answered_in_its_result_has_its_data_and_keyword_forms():
    # a forecaster's forecast(y, h) (no X), PLS's fit_transform (two outputs), a tree's cost_complexity_pruning_path
    # (labels), Pelt's fit_predict (X of the caller's dtype): each a form over Member.fit_result; were LEFT
    series = {"name": "y", "dtype": "F32", "shape": "[s,o]", "optional": False, "class_codes": False, "labels": False}
    h = {"name": "h", "value": "int", "default": None, "required": True}
    forecast = method("forecast", "FIT", "rows", inputs=[series], fit_output="PREDICT", params=[h],
                      python_positional=["y", "h"])
    two = [{"name": "a", "kind": "data", "dtype": "F64"}, {"name": "b", "kind": "data", "dtype": "F64"}]
    labels = x_input(name="y", shape="[n]", class_codes=True, labels=True)
    path = method("path", "FIT", "result", inputs=[x_input(), labels], fit_output="SCORE_SAMPLES", outputs=two)
    typed = method("cuts", "FIT", "result", inputs=[x_input(dtype="given")], fit_output="PREDICT", outputs=two[:1])
    typed_fit = method(inputs=[x_input(dtype="given")])
    text = render(manifest([estimator("F", methods=[method(), forecast, path]),
                            estimator("P", methods=[typed_fit, typed])]))[OUT]
    assert ("    def forecast(mut self, y: List[Float32], rows: Int, cols: Int, h: Optional[Int] = None) raises -> "
            "NamedOutputs:") in text
    assert ('        return self.member.fit_result(MemberMatrix(), f32_matrix(y, rows, cols, "y"), MemberMatrix(), '
            "MEMBER_OP_PREDICT, fit_keys, fit_values)") in text
    assert ("    def path(mut self, x: List[Float32], y: List[String], rows: Int, cols: Int, outputs: Int = 1) raises "
            "-> NamedOutputs:") in text
    assert "        var packed = text_labels(y, outputs)" in text
    assert "    def path(mut self, x: List[Float32], y: List[Int32], rows: Int, cols: Int, classes: Int) raises" in text
    assert "    def fit(mut self, x: MemberMatrix) raises:" in text
    assert "        self.member.fit(x, MemberMatrix(), MemberMatrix(), 0)" in text
    assert "    def cuts(mut self, x: MemberMatrix) raises -> NamedOutputs:" in text
    assert "no generated wrapper yet" not in text and "takes X of dtype" not in text


def test_a_fit_output_takes_its_matrix_keywords():
    # NMF.fit_transform(X, W=): the keyworded call is the one fit answered in its RESULT; a matrix keyword has its
    # columns beside it; a keyword that takes None only is not a header line
    w = {"name": "W", "value": "array|None", "default": None, "doc": "Starting W."}
    none = {"name": "callback", "value": "None", "default": None}
    fit = method(params=[w, none])
    ft = method("fit_transform", "FIT", "rows", fit_output="TRANSFORM", params=[w])
    text = render(manifest([estimator("N", methods=[fit, ft])]))[OUT]
    assert ("    def fit_transform(mut self, x: List[Float32], rows: Int, cols: Int, *, W: "
            "Optional[List[Float64]] = None, W_cols: Int = 0) raises -> List[Float32]:") in text
    assert "            fit_values.append(named_array(W.value(), W_cols))" in text
    assert ('            var answer = self.member.fit_result(f32_matrix(x, rows, cols, "X"), MemberMatrix(), '
            "MemberMatrix(), MEMBER_OP_TRANSFORM, fit_keys, fit_values)") in text
    assert "            return answer.into[DType.float32](answer.name_at(0), MEMBER_F32)" in text
    assert "the keywords callback" not in text and "fit keywords are not offered" not in text


def test_score_queries_and_interval_regressors_are_named_forms():
    # error_norm / bic / perplexity (a SCORE with a query word) and ARIMA.predict_interval (exog, several outputs)
    norm = method("error_norm", "SCORE", "scalar", query=1)
    exog = {"name": "exog", "dtype": "F32", "shape": "[s,h,e]", "optional": True, "class_codes": False,
            "labels": False}
    ends = [{"name": "mean", "kind": "data", "dtype": "F32"}, {"name": "lower", "kind": "data", "dtype": "F32"}]
    interval = method("predict_interval", "PREDICT", "result", inputs=[exog], query=2, outputs=ends)
    search = method("search", "PARTIAL_FIT", "self", inputs=[])
    text = render(manifest([estimator("C", methods=[method(), norm, interval, search])]))[OUT]
    assert "    def error_norm(mut self, x: List[Float32], rows: Int, cols: Int) raises -> Float64:" in text
    assert "            return answer.f64_at(answer.name_at(0))" in text
    assert "    def predict_interval(mut self, exog: Optional[List[Float32]] = None, *, exog_cols: Int = 1)" in text
    assert "        _ = exog\n        return answer^" in text
    assert "    def search(mut self) raises:" in text
    assert "        self.member.partial_fit(MemberMatrix(), MemberMatrix(), MemberMatrix(), 0, keys, values)" in text
    assert "C.search" not in text and "C.error_norm" not in text and "C.predict_interval" not in text


def _target(optional=False):
    return {"name": "y", "dtype": "F32", "shape": "[n]", "optional": optional, "class_codes": False, "labels": False}


def test_a_rank3_x_takes_rows_steps_and_features():
    # lane w620c (a parity defect: the Mojo API took no rank-3 X, so CSP, SPoC, Xdawn and the recurrent estimators
    # were reached only through Member by hand): the forms of X "[n,c,t]" take rows, steps, features, their view
    # f32_steps (MOJOLEARN_X_STEPS) and the helpers' view overloads
    x3 = x_input(shape="[n,c,t]")
    fit = method(inputs=[x3, _target()], positional=["X", "y"])
    tr = method("transform", "TRANSFORM", "rows", inputs=[x3])
    text = render(manifest([estimator("Sp", methods=[fit, tr])]))[OUT]
    assert ("    def fit(mut self, x: List[Float32], y: List[Float32], rows: Int, steps: Int, features: Int) "
            "raises:") in text
    assert ('self.member.fit(f32_steps(x, rows, steps, features, "X"), f32_matrix(y, rows, 1, "y"), MemberMatrix(), '
            'MEMBER_CLASSES_GIVEN)') in text
    assert ("    def transform(mut self, x: List[Float32], rows: Int, steps: Int, features: Int) raises -> "
            "List[Float32]:") in text
    assert 'return apply_float32(self.member, MEMBER_OP_TRANSFORM, f32_steps(x, rows, steps, features, "X"))' in text
    assert "    f32_steps," in text
    block = ["    def predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:",
             '        """d."""', "        return apply_int32(self.member, MEMBER_OP_PREDICT, x, rows, cols)"]
    assert mojo_template.steps_variant(block) == [
        "    def predict(mut self, x: List[Float32], rows: Int, steps: Int, features: Int) raises -> List[Int32]:",
        '        """d. X is rows x steps x features, row-major."""',
        '        return apply_int32(self.member, MEMBER_OP_PREDICT, f32_steps(x, rows, steps, features, "X"))']


def test_a_fit_whose_y_is_optional_also_fits_on_x_alone():
    # lane w620b (Python's fit(X, y=None)): the X-only overload beside the y form, no ambiguity between them
    fit = method(inputs=[x_input(), _target(optional=True)], positional=["X", "y"])
    text = render(manifest([estimator(methods=[fit])]))[OUT]
    assert "    def fit(mut self, x: List[Float32], y: List[Float32], rows: Int, cols: Int) raises:" in text
    assert "    def fit(mut self, x: List[Float32], rows: Int, cols: Int) raises:" in text


def test_two_forms_of_one_signature_fail_generation():
    # lane w620c: two forms whose arguments without a default have the same types are refused, naming the method
    assert mojo_template._required_types(
        "    def fit(mut self, mut x: Table, y: List[Float32], targets: Int = 1, *, k: Optional[Int] = None) raises:"
    ) == ("fit", ("Table", "List[Float32]"))
    blocks = [["    def fit(mut self, mut x: Table, y: List[Float32]) raises:", '        """a."""', "        pass"],
              ["    def fit(mut self, mut x: Table, sample_weight: List[Float32]) raises:", '        """b."""',
               "        pass"]]
    try:
        mojo_template._with_tables(blocks, False)
    except ValueError as why:
        assert "two forms of fit" in str(why)
    else:
        raise AssertionError("two forms of one signature were written")


def test_widened_named_forms_take_only_what_was_left():
    # lane w646b (method parity): an X-less rows method and a method answering the model (call_named n_dst 0:
    # Member.call_result), a non-SCORE scalar query, and X of the caller's dtype (a MemberMatrix view) are named forms;
    # each was LEFT. An X-only rows method beside them keeps its apply form, byte for byte.
    sample = method("sample", "PREDICT", "rows", inputs=[])
    reset = method("reset", "TRANSFORM", "self", inputs=[])
    depth = method("depth_at", "PREDICT", "scalar", query=12)
    dated = method("project", "TRANSFORM", "rows", inputs=[x_input(dtype="given")])
    plain = method("transform", "TRANSFORM", "rows")
    text = render(manifest([estimator(methods=[method(), sample, reset, depth, dated, plain])]))[OUT]
    assert "        return apply_float32(self.member, MEMBER_OP_TRANSFORM, x, rows, cols)" in text
    assert "    def sample(mut self) raises -> NamedOutputs:\n" in text
    assert "    def reset(mut self) raises:\n" in text
    assert "        _ = self.member.call_result(MEMBER_OP_TRANSFORM, -1, MemberMatrix(), MemberMatrix(), " in text
    assert "    def depth_at(mut self, x: List[Float32], rows: Int, cols: Int) raises -> Float64:\n" in text
    assert "    def project(mut self, x: MemberMatrix) raises -> NamedOutputs:\n" in text
    assert "self.member.call_result(MEMBER_OP_TRANSFORM, -1, x, MemberMatrix(), MemberMatrix(), keys, values)" in text
    assert "a method without X" not in text and "a scalar query: no Member call" not in text
    assert "takes X of dtype given" not in text
