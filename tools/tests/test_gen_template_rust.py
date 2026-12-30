# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the Rust template's ABI 11 forms (lane W2-GEN, template sub-lane T-CR): a tiny manifest with the new
keys, rendered through the template's own functions (never `render`, which reads the C header), the generated text
checked for the form. No build, no core.

    python3 -m pytest -q tools/tests/test_gen_template_rust.py

Independent cases: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import rust_template as rs  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402


def method(name, op="PREDICT", form="rows", inputs=None, outputs=None, **kw):
    m = {"name": name, "op": op, "inputs": inputs if inputs is not None else [{"name": "X", "shape": "[n,d]"}],
         "output": {"form": form, "role": "values", "dtype": "F32", "shape": "[n,k]"}, "outputs": outputs or [],
         "params": [], "fit_output": None, "query": None}
    m["positional"] = [i["name"] for i in m["inputs"]]
    m.update(kw)
    return m


def fit(**kw):
    return method("fit", op="FIT", form="self", **kw)


def estimator(methods, attributes=None, **kw):
    e = {"name": "Toy", "doc": "A toy.", "role": "transformer", "params": [], "methods": methods,
         "attributes": attributes or [], "devices": ["cpu"], "modes": ["identical"]}
    e.update(kw)
    return e


def manifest(estimators, **kw):
    m = {"schema_hash": 7, "abi_version": 11, "package_version": "0.9.2", "estimators": estimators, "functions": [],
         "constants": []}
    m.update(kw)
    return manifest_facts.with_facts(m)  # the core's facts every render requires (plan.MANIFEST_FACTS)


def text_of(e):
    return rs.estimators_text(manifest([e]))


def test_result_form_for_several_and_x_less_outputs():
    sample = method("sample", inputs=[], outputs=[{"name": "X", "kind": "array", "dtype": "F64", "shape": "[n,d]"},
                                                  {"name": "y", "kind": "array", "dtype": "I64", "shape": "[n]"}])
    assert rs.method_kind(sample)[:2] == ("result", None)
    text = text_of(estimator([fit(), sample]))
    # (lane thin6-g1: a one-call member is one `members!` row, `ro|rw name[generics](args) -> Ret = call(args);`)
    assert " ro sample() -> Outputs = call_result(" in text


def test_names_method_needs_no_cell():
    names = method("get_feature_names_out", op="NAMES", inputs=[], form="result")
    text = text_of(estimator([fit(), names]))
    assert (" ro get_feature_names_out(input_features: Option<&[&str]>) -> Vec<String> = "
            "get_feature_names_out(input_features);") in text
    assert "M_TOY__GET_FEATURE_NAMES_OUT" not in text


def test_keyword_inputs_by_name_and_public_name():
    m = method("fit", op="FIT", form="self", inputs=[{"name": "X", "shape": "[n,d]"}, {"name": "lengths", "shape": "[m]"}],
               python_name="run", python_positional=["n_iter"])
    text = text_of(estimator([m]))
    assert " rw run['a](x: impl Into<View<'a>>) -> () = fit_spec(" in text
    assert " rw run_with['a](" in text and "`lengths`, `n_iter` by name in [`Options`]" in text
    # (lane thin6-g1, docs once: the _with form names its base form, its doc not repeated)
    assert "[`Self::run`] with [`Options`]" in text


def test_result_object_struct():
    m = fit(result_object={"class": "DecomposeResult", "attributes": ["observed", "trend"]})
    text = text_of(estimator([m]))
    assert "pub struct ToyDecomposeResult {" in text and "pub observed: Option<FunctionOutput>," in text
    # lane adopt-rust-mojo (B2): the fit's own RESULT carries the result object (no attribute read after the fit)
    assert "let mut fields = self.inner.fit_result(" in text
    assert 'Ok(ToyDecomposeResult { observed: fields.take("observed"), trend: fields.take("trend") })' in text
    assert "attr_stored" not in text


def test_attributes_none_compose_stored():
    attrs = [{"name": "nothing_", "none": True, "doc": "N."},
             {"name": "monitor_", "doc": "M.", "compose": {"class": "Monitor", "fields": {"history": "history_"},
                                                          "params": {"tol": "tol"}}},
             {"name": "block_", "dtype_from_block": True, "doc": "B."}]
    text = text_of(estimator([fit()], attrs))
    assert "pub fn nothing_(&self) -> Value {" in text
    # lane adopt-rust-mojo (B1): ONE present answers the composed object, each field by its Python name; a parameter
    # as get_params writes it
    assert "pub struct ToyMonitor {" in text and "pub tol: Option<FunctionOutput>," in text
    assert 'let mut fields = self.inner.present_fields(c"monitor_")?;' in text
    assert 'Ok(ToyMonitor { history: fields.take("history"), tol: fields.take("tol") })' in text
    assert " ro block_() -> Option<FunctionOutput> = " in text


def test_model_file_gates_save_and_load():
    text = text_of(estimator([fit()], model_file=False, model_format=None))
    assert "pub const HAS_MODEL_FILE: bool = false;" in text and "pub const MODEL_FORMAT: Option<&'static str> = None;" in text
    # (lane thin4-g1, D4: the model file members are the runtime's macro, docs written once)
    assert "model_file_members!" not in text
    assert 'crate::runtime::estimator_members!("Toy", [' in text
    # (lane thin6-g1: the shell, from_inner included, is the runtime's estimator_type! macro)
    assert "crate::runtime::estimator_type! {" in text and '    ToyBuilder, c"Toy", plain\n' in text
    assert "fn from_inner(" not in text and "pub struct Toy" not in text
    text = text_of(estimator([fit()], model_file=True, model_format="mojolearn-toy-1"))
    assert 'Some("mojolearn-toy-1")' in text
    assert 'crate::runtime::model_file_members!("Toy", c"Toy");' in text
    assert 'pub const PACKAGE_VERSION: &str = "0.9.2";' in text


def test_construct_input_data_builds_and_fits():
    text = text_of(estimator([fit()], construct_input="data"))
    assert "pub fn build<'a>(self, data: impl Into<View<'a>>) -> Result<Toy> {" in text
    # ABI 14 (core-state row 28): the state and its fit on the data in ONE construction call
    assert 'let inner = Estimator::make_block_static(c"Toy", self.params, &[], Some(data.into()))?;' in text
    assert "    pub fn fit<'a>(" not in text and " rw fit['a](" not in text
    assert '    ToyBuilder, c"Toy", custom\n' in text  # its own build, not the macro's


def test_call_protocol():
    text = text_of(estimator([fit(), method("__call__", protocol="call")]))
    assert " ro call['a](x: impl Into<View<'a>>) -> Matrix<f32> = call_rows(" in text


def test_function_out_and_lists():
    f = {"path": "dsp.stack", "name": "stack", "module": "dsp", "doc": "Stacks.",
         "params": [{"name": "out", "value": "array", "default": None, "doc": "O.", "dst_of": "y"}],
         "arrays": [{"name": "xs", "list": True, "dtypes": ["F64"], "optional": False},
                    {"name": "named", "named": True, "dtypes": ["F64"], "optional": True}],
         "signature": [{"name": "xs", "array": True}, {"name": "named", "array": True}, {"name": "out", "array": False}],
         "outputs": [{"name": "y", "kind": "array", "dtype": "F64", "shape": "[n]"}]}
    text = rs.functions_text(manifest([], functions=[f]))
    assert "pub fn stack<'a>(xs: impl IntoIterator<Item = ArrayRef<'a>>) -> Stack<'a> {" in text
    assert ' { call_of!(Stack, arrays(c"xs", xs)) }' in text
    assert "        named: impl IntoIterator<Item = (&'a str, ArrayRef<'a>)> = arrays_named(\"named\", named);\n" in text
    assert "pub fn out<T: ArrayElement>(mut self, dst: &'a mut [T]) -> Self {" in text
    assert 'self.call.out(c"y", dst);' in text
    # lane last-g1 (core11): a named item of name "" is unnamed (the runtime's array_named), said in the docs; a
    # per_item output stating one_item_itself says its one-array form
    assert ": an unnamed item)" in text
    f["outputs"] = [{"name": "r", "kind": "data", "dtype": "as_item", "per_item": "named", "one_item_itself": True}]
    f["params"], f["signature"] = [], f["signature"][:2]
    text = rs.functions_text(manifest([], functions=[f]))
    assert "`r` (data; one unnamed array given: the array itself)" in text


def test_containers_are_rusts_vecs_tuples_pairs_and_csr():
    # lane forms-a (plan.container_of): the same plan entry Python / Julia / R render
    attrs = [{"name": "fit_loop_", "container": "tuple", "item_types": ["int", "float"], "dtype": "F64", "rank": 1,
              "shape": "[2]", "doc": "Loop."},
             {"name": "loss_curve_", "container": "list", "item_types": ["float"], "dtype": "F32", "rank": 1,
              "shape": "[i]", "doc": "Losses."},
             {"name": "runs_", "container": "tuple", "container_rows": True, "item_types": ["int", "int", "float"],
              "dtype": "F64", "rank": 2, "shape": "[r,3]", "doc": "Runs."},
             {"name": "fitters_", "container": "dict", "keys_from": "causes_", "item_types": ["int"], "state": True,
              "dtype": "I64", "shape": "scalar", "doc": "Fitters."},
             {"name": "graph_", "container": "csr", "csr_shape": ["n_", "n_"], "list": True, "dtype": "F32",
              "rank": 1, "shape": "[k]", "doc": "Graph."}]
    text = text_of(estimator([fit()], attrs))
    # lane adapters-thin (K4, plan attribute "nested"): every container the core writes is ONE nested read
    for a in ("fit_loop_", "loss_curve_", "runs_", "graph_"):
        assert ' ro %s() -> FunctionOutput = attribute_nested(c"%s");' % (a, a) in text
    assert "tuple_of" not in text and "attribute_csr" not in text
    # lane adopt-rust-mojo (B1): a state attribute keyed by another (plan "keyed_states") is ONE present, the states
    # by the core's key texts (the adapter builds no container)
    assert ' ro fitters_() -> Vec<(String, Estimator)> = present_named(c"fitters_");' in text
    assert "dict_of" not in text and 'c"causes_"' not in text


def test_function_forms_and_the_record_sent_as_its_parts():
    f = {"path": "chem.fp", "name": "fp", "module": "chem", "doc": "Fingerprints.", "params": [],
         "arrays": [{"name": "molecules", "dtypes": ["text"], "optional": True, "rank": 2},
                    {"name": "atom_ptr", "dtypes": ["I32"], "optional": True, "rank": 1, "part_of": "molecules"}],
         "signature": [{"name": "molecules", "array": True}, {"name": "atom_ptr", "array": True}],
         "outputs": [{"name": "edges", "kind": "data", "dtype": "F32", "split_by": "n_bins", "split_minus": 1},
                     {"name": "n_bins", "kind": "data", "dtype": "I64"},
                     {"name": "band", "kind": "array", "dtype": "F64", "container": "tuple", "item_types": ["float"]}]}
    text = rs.functions_text(manifest([], functions=[f]))
    assert ("        molecules_record: &'a Outputs = record(molecules_record, &[(\"atom_ptr\", c\"atom_ptr\")]);\n") in text
    # lane adapters-thin (K3): the split output is the core's (nested), its sizes output the core's (not offered); lane
    # thin6-g1 (thin6-core M1): a container output is no form of the adapter's (the core nests it: plan "nested")
    # (lane behind-c-a, E4: no "follows" argument: the core answers a following dtype, mojolearn_function_call_form)
    assert ('FunctionCell::formed(c"chem.fp", &[OutputForm { name: "edges", nested: true, '
            '..OutputForm::BASE }, OutputForm { name: "n_bins", sizes: true, ..OutputForm::BASE }') in text
    assert "items: &[" not in text and "width:" not in text


def _fn(outputs):
    return {"path": "m.f", "name": "f", "module": "m", "doc": "F.", "params": [],
            "arrays": [{"name": "a", "dtypes": ["F64"], "optional": False, "rank": 1}],
            "signature": [{"name": "a", "array": True}], "outputs": outputs}


def test_round2_bool_outputs():
    text = rs.functions_text(manifest([], functions=[_fn([{"name": "ok", "kind": "scalar", "dtype": "I64",
                                                          "text": "bool"}])]))
    # lane thin6-g1 (thin6-core M3): a flag is the core's BOOL scalar, read by its dtype word: no form
    assert "boolean: true" not in text


def test_round2_state_family_and_handle_family():
    text = rs.functions_text(manifest([], functions=[_fn([
        {"name": "estimator", "kind": "data", "dtype": "I64", "state_family": "fam"},
        {"name": "fam", "kind": "data", "dtype": "I64"},
        {"name": "cv", "kind": "scalar", "dtype": "I64", "handle_family": 7, "given_param": "cv"}])]))
    # lane thin3-g1 (rows 16-17): the core answers the states as (family, handle) rows; the families output leaves
    assert 'OutputForm { name: "estimator", state_rows: true, ..OutputForm::BASE }' in text
    assert 'OutputForm { name: "fam", sizes: true, ..OutputForm::BASE }' in text
    # lane adopt-rust-mojo (R17): the given handle is the core's mark ("@given.cv" in the RESULT): no `given` emitted
    assert 'OutputForm { name: "cv", handle: true, handle_family: 7, ..OutputForm::BASE }' in text
    assert "given:" not in text


def test_a_state_output_is_the_callers_estimator():
    # lane w632 (a parity defect: read_h5ad's adata was an i64 array of two numbers): ONE state as the core's
    # [family, handle] words is the one-row (family, handle) form, taken with Outputs::take_estimators
    text = rs.functions_text(manifest([], functions=[_fn([{"name": "adata", "kind": "state", "dtype": "I64",
                                                          "rank": 1, "kind_name": "SingleCellData"}])]))
    assert 'OutputForm { name: "adata", state_rows: true, ..OutputForm::BASE }' in text
    # audit w632a: ONE state is the model `call` answers (here the generic Estimator: no struct of the class written)
    assert '`adata` (state; a new SingleCellData, the model `call` answers)' in text
    assert "pub fn call(self) -> Result<crate::runtime::Estimator> {" in text
    assert 'Ok(outputs.take_estimator("adata")?)' in text
    rs.STATE_TYPES["SingleCellData"] = "SingleCellData"
    try:
        typed = rs.functions_text(manifest([], functions=[_fn([{"name": "adata", "kind": "state", "dtype": "I64",
                                                               "rank": 1, "kind_name": "SingleCellData"}])]))
    finally:
        rs.STATE_TYPES.clear()
    assert "pub fn call(self) -> Result<crate::estimators::SingleCellData> {" in typed
    assert 'Ok(crate::estimators::SingleCellData::from_inner(outputs.take_estimator("adata")?))' in typed
    # a state beside another output: the Outputs, the state taken by name
    two = rs.functions_text(manifest([], functions=[_fn([{"name": "adata", "kind": "state", "dtype": "I64", "rank": 1},
                                                         {"name": "n", "kind": "scalar", "dtype": "I64"}])]))
    assert "call_builder! { f => F<'a>, F_F [call];" in two and '`take_estimator("adata")`' in two
    assert "call_builder! { f => F<'a>, F_F;" in text and "call_builder! { f => F<'a>, F_F;" in typed  # its own `call`


def test_the_runtime_takes_one_state_and_its_struct_is_made_of_it():
    # audit w632a: Outputs::take_estimator answers the one state (refused in words otherwise); estimator_type!'s
    # from_inner is crate-visible, so functions.rs makes the class's struct of it
    runtime = (Path(__file__).resolve().parents[2] / "rust" / "mojolearn" / "src" / "runtime.rs").read_text()
    assert "    pub fn take_estimator(&self, name: &str) -> Result<Estimator> {" in runtime
    assert "            pub(crate) fn from_inner(inner: $crate::runtime::Estimator) -> Self {" in runtime


# (test_registry_lists_the_state_handle_outputs went 2026-12-14 with the conformance runner's registry)


def test_split_ends_are_the_cores():
    # lane adapters-thin (K3 (a)): the cut, its ends and offsets are the core's; the adapter reads the output whole
    text = rs.functions_text(manifest([], functions=[_fn([
        {"name": "members", "kind": "data", "dtype": "I64", "split_by": "offsets", "split_ends": "offsets"},
        {"name": "offsets", "kind": "data", "dtype": "I64"}])]))
    assert 'OutputForm { name: "members", nested: true, ..OutputForm::BASE }' in text
    assert 'OutputForm { name: "offsets", sizes: true, ..OutputForm::BASE }' in text
    assert "ends:" not in text and "by:" not in text


def test_list_form_companion_makes_the_result_call():
    # lane adapters-thin (K2): the one-array method is unchanged, the companion makes the RESULT call
    m = method("predict_proba", op="PREDICT_PROBA", split_by_attribute="n_classes_per_output_")
    text = text_of(estimator([fit(), m]))
    assert "-> Vec<Matrix<f32>> = call_list(" in text
    assert "split_refuse" not in text and "PerOutput" not in text


def test_x_table_reads_the_plan_key():
    # lane forms-c: a method whose plan says x_table documents the Table X; an X of a stated element type does not
    # (lane thin4-g1, D4: said once, in the type's doc, naming the methods)
    text = text_of(estimator([fit()]))
    assert "/// The X of `fit` may be a `Table` (numbers, texts and categorical columns, MOJOLEARN_X_TABLE)" in text
    assert text.count("may be a `Table`") == 1
    assert "may be a `Table`" not in text_of(estimator([fit(x_dtype="I64")]))
    assert {"Table", "TableColumn", "CodeElement"} <= rs.RUNTIME_NAMES


def test_round2_method_keys():
    m = fit(x_rank4=True, fit_keywords_of="estimator")
    text = text_of(estimator([m]))
    assert "give it as [`View::images`]" in text and "MOJOLEARN_INPUT_X4" in text
    assert "a fit keyword of the estimator given as `estimator`" in text
    assert "`exog` goes as the core's rows" not in text  # (lane runtime-decisions: the core lays exog out)


def test_core_containers_are_read_nested():
    # thin5-g1 (after thin4-core D1 e): the core writes records / named / ragged / rows_tuple nested for every language;
    # Rust reads them through its one nested reader (FunctionOutput, attribute_nested), no flat read
    for container in ("named", "ragged", "rows_tuple"):  # ("records" retired: audit w540-p4a)
        a = {"name": "last_state", "container": container, "item_keys": ["a"], "dtype": "F64", "rank": 1,
             "shape": "[1]", "doc": "S."}
        ap = rs.plan.attribute_plan(a)
        assert rs.container_type(ap) == "FunctionOutput", container
        assert rs.container_body(ap) == ['        self.inner.attribute_nested(c"last_state")'], container
    # audit core-asks (item 3): labels_dict is the core's mapping over the labels, read nested as every language reads
    # it (was the plain table in Rust while Python, Julia and Lean answered the map)
    a = {"name": "scores_", "container": "labels_dict", "dtype": "F64", "rank": 1, "shape": "[1]", "doc": "S."}
    ap = rs.plan.attribute_plan(a)
    assert rs.container_type(ap) == "FunctionOutput"
    assert rs.container_body(ap) == ['        self.inner.attribute_nested(c"scores_")']


def test_named_value_is_any_value():
    p = {"name": "classes", "value": "list", "default": None, "doc": "Classes.", "named_value": True}
    assert rs.value_type(rs.plan.param_plan(p)) == ("impl Into<Value>", "%(v)s.into()")


def test_builder_setters_are_one_macro_table():
    # lane thin-g1 (Layer 2): one `setters!` row per parameter, its doc kept; no setter written out whole
    params = [{"name": "alpha", "value": "float", "default": 1.0, "doc": "Strength."},
              {"name": "n_iter", "value": "int", "default": 5, "doc": "Rounds."}]
    text = text_of(estimator([fit()], params=params))
    assert "    crate::runtime::setters! {" in text
    # (lane thin6-g1, decided item 7: the doc on the row's own line, one line per typed setter)
    assert '        #[doc = " Strength. Python default: `1.0`."] alpha(f64) c"alpha" => |value| ' in text
    assert '"] n_iter(i64) c"n_iter" => |value| ' in text
    assert "        /// Strength." not in text
    assert "pub fn alpha(mut self" not in text


def test_fold_members_one_row_per_one_call_member():
    # lane thin6-g1: a one-call member folds into a members! row; a member of a longer body keeps its whole form
    lines = ["    /// A.", "    ///", "    /// B \"q\".", "    pub fn a_<'a, T: Element>(&self, x: impl Into<View<'a>>, "
             "dst: MatrixViewMut<'_, T>) -> Result<()> {", "        self.inner.call_into(M.get()?, x.into(), dst, None)",
             "    }", "", "    /// Two lines.", "    pub fn b_(&self) -> Result<String> {",
             "        let bytes = self.inner.attribute_bytes(c\"b_\")?;", "        Ok(bytes)", "    }", ""]
    out = rs.fold_members(lines)
    assert out[0] == "    crate::runtime::members! {"
    assert out[1] == ("        #[doc = \" A.\\n\\n B \\\"q\\\".\"] ro a_['a, T: Element](x: impl Into<View<'a>>, "
                      "dst: MatrixViewMut<'_, T>) -> () = call_into(M.get()?, x.into(), dst, None);")
    assert out[2:4] == ["    }", ""]
    assert out[4:] == lines[7:]


def test_no_case_data_and_no_registry():
    # (2026-12-14: the conformance runner, tests/conformance.rs, and its hidden `estimators::registry` are deleted: the
    # Rust adapter's test is its forms test over the stub library)
    text = text_of(estimator([fit()]))
    assert not hasattr(rs, "cases_text") and not hasattr(rs, "CASES_OUT") and not hasattr(rs, "registry_rs")
    assert "pub mod registry" not in text and 'feature = "conformance"' not in text
    assert "Fixture" not in text and "CASES" not in text  # no case data
    # lane last-g1: no before-fit table (the case file's entry names the stage, before_fit_method), even for a type
    # with an X-less PARTIAL_FIT method
    partial = method("partial_fit", op="PARTIAL_FIT", form="self", inputs=[{"name": "y", "shape": "[n]"}])
    text = text_of(estimator([fit(), partial]))
    assert "BEFORE_FIT" not in text


# ---- THE ONE NAME RULE (lane adapter-names: names.ident("rust", ...) through rust_ident / type_ident / camel) ---------


def _scoped_fn(name="LanguageModelTrainer.parameter_registry", module=""):
    path = "%s.%s" % (module, name) if module else name
    return {"path": path, "name": name, "module": module, "doc": "The registry.",
            "params": [{"name": "type", "value": "str", "default": "x", "doc": "T."},
                       {"name": "use", "value": "str", "default": None, "doc": "U.", "required": True}],
            "arrays": [], "signature": [{"name": "use", "array": False}, {"name": "type", "array": False}],
            "outputs": [{"name": "registry", "kind": "array", "dtype": "F64", "shape": "[n]"}]}


def test_reserved_words_take_an_underscore_never_raw():
    assert rs.rust_ident("type", "t") == "type_" and rs.rust_ident("match", "t") == "match_"
    for word in ("self", "Self", "super", "crate"):
        got = rs.rust_ident(word, "t")
        assert not got.startswith("r#") and got.endswith("_")
    assert rs.rust_ident("copy_X", "t") == "copy_x"  # the standing lower-case rule is unchanged


def test_dotted_function_is_offered_under_a_legal_name_with_its_core_name_in_the_docs():
    text = rs.functions_text(manifest([], functions=[_scoped_fn()]))
    assert "LEFT" not in text
    assert "pub fn languagemodeltrainer_parameter_registry<'a>(use_: &str) -> LanguageModelTrainerParameterRegistry<'a> {" \
        in text
    assert "/// Its core name is `LanguageModelTrainer.parameter_registry`." in text
    assert '    type_: &str = value(c"type", Value::Text(type_.to_owned()));\n' in text
    assert 'FunctionCell::new(c"LanguageModelTrainer.parameter_registry")' in text
    inner = rs.functions_text(manifest([], functions=[_scoped_fn("BatchSource.seal", "ops")]))
    assert "pub mod ops {" in inner and "pub fn batchsource_seal<'a>(" in inner
    assert "/// Its core name is `ops.BatchSource.seal`." in inner


def test_a_wrapper_is_its_signature_its_doc_and_its_data():
    """A function's text is its doc, its signature with the statements of its required arguments, one row per optional
    argument (type and doc its own) and its cell: the builder's type, `keyword`, `call` and `call_in` are runtime.rs
    `call_builder!`'s, with the docs and signatures the template wrote out before."""
    f = {"path": "la.solve", "name": "solve", "module": "la", "doc": "Solves.",
         "params": [{"name": "lower", "value": "bool", "default": False, "doc": "L."},
                    {"name": "mode", "value": "str|None", "default": None, "doc": "M."}],
         "arrays": [{"name": "a", "dtypes": ["F32"], "optional": False, "doc": "The matrix."}],
         "signature": [{"name": "a", "array": True}, {"name": "lower", "array": False}, {"name": "mode", "array": False}],
         "outputs": [{"name": "x", "kind": "data", "dtype": "F32"}]}
    text = rs.functions_text(manifest([], functions=[f]))
    begin = text.index("    /// Solves.\n")
    assert text[begin:text.index("\n}", begin)].rstrip("\n").split("\n") == [
        "    /// Solves.", "    ///",
        "    /// Its outputs: `x` (data). Optional arguments through [`Solve`].", "    ///",
        "    /// - `a`: The matrix.",
        "    pub fn solve<'a>(a: impl Into<ArrayRef<'a>>) -> Solve<'a> { call_of!(Solve, array(c\"a\", a.into())) }",
        "    call_builder! { solve => Solve<'a>, F_SOLVE [call];",
        "        /// L (default `False`).",
        '        lower: bool = value(c"lower", Value::Bool(lower));',
        "        /// M (default `None`).",
        '        mode: Option<&str> = value(c"mode", match mode { Some(v) => Value::Text(v.to_owned()), None => '
        "Value::None });",
        "    }",
        '    static F_SOLVE: FunctionCell = FunctionCell::new(c"la.solve");']
    runtime = (ROOT / "rust" / "mojolearn" / "src" / "runtime.rs").read_text()
    for member in ("pub fn $arg(mut self, $arg: $ty) -> Self {",
                   "pub fn keyword(mut self, name: &str, value: impl Into<$crate::runtime::Value>) -> Self {",
                   "pub fn call(self) -> $crate::runtime::Result<$crate::runtime::Outputs> {",
                   "pub fn call_in(self, session: &$crate::estimators::$session) -> "
                   "$crate::runtime::Result<$crate::runtime::SessionAnswer> {"):
        assert member in runtime, member


def test_a_row_that_never_sends_its_argument_fails_generation():
    assert rs.setter_row("f", "a", "i64", 'value(c"a", Value::Int(a))') == 'a: i64 = value(c"a", Value::Int(a));'
    try:
        rs.setter_row("f", "a", "i64", 'value(c"a", Value::None)')
    except rs.UnusedParameter as why:
        assert "never sends the argument a" in str(why)
    else:
        raise AssertionError("a row whose statement drops its argument was written")


def test_renamed_method_gives_its_core_name_in_its_doc():
    text = text_of(estimator([fit(), method("match")]))
    row = next(line for line in text.split("\n") if " ro match_['a](" in line)
    assert "Its core name is `match`." in row
    assert "/// Its core name is `fit`." not in text  # an unrenamed method gets no such line


def test_identifiers_pass_the_name_check_and_an_illegal_row_fails_it():
    import check_adapter_names as check
    m = manifest([estimator([fit(), method("match"), method("where")],
                            attributes=[])], functions=[_scoped_fn()],
                 constants=[{"module": "astro", "name": "GM_EARTH", "value": 3.0, "doc": "G."}])
    rows = rs.identifiers(m)
    got = {(kind, core, emitted) for _, kind, core, emitted in rows}
    assert ("method", "match", "match_") in got and ("method", "where", "where_") in got
    assert ("function", "LanguageModelTrainer.parameter_registry", "languagemodeltrainer_parameter_registry") in got
    assert ("type", "Toy", "Toy") in got and ("type", "Toy", "ToyBuilder") in got
    assert ("constant", "astro.GM_EARTH", "GM_EARTH") in got
    assert ("param", "use", "use_") in got and ("param", "type", "type_") in got
    assert check.check_identifiers("rust", rows) == []
    bad = check.check_identifiers("rust", [("est:Toy", "method", "match", "match"),
                                           ("est:Toy", "method", "a", "same"), ("est:Toy", "method", "b", "same")])
    assert len(bad) == 2 and "reserved" in bad[0] and "collides" in bad[1]


# lane thin8-g1: an estimator's check(X, *, method=None) admit method (Sequential / CausalLM) is offered on the type:
# the core routes it to the state's check; the shared rule still reads it as the top-level function
CHECK_METHOD = {"name": "check", "op": "TRANSFORM", "call": "admit", "inputs": [], "positional": ["X"], "query": 127,
                "params": [{"name": "method", "value": "str|None", "default": None, "keyword_only": True,
                            "stage": "call", "doc": "The method to check."}],
                "arrays": [{"name": "X", "role": "input", "dtypes": ["F32", "F64"], "rank": [1, 8],
                            "optional": False, "variadic": False}],
                "output": {"form": "result", "dtype": None, "shape": None, "role": "values"},
                "outputs": [{"name": "value", "kind": "data", "dtype": "U8", "shape": None, "role": "values",
                             "rank": [1, 1], "text": "json"}], "fit_output": None}


def test_a_named_block_sends_every_declared_array():
    """lane fix-cpp-args (2026-12-10): SplitConformalRegressor::fit(x_train, y_train, fit_params_arrays) sent only the
    fit_params_arrays pairs; the declared arrays are now one ArrayRef each under their core names (an optional one an
    Option sent when Some), the pairs after, a key already given skipped."""
    arrays = [{"name": "X_train", "dtypes": ["F32"], "optional": False, "variadic": False},
              {"name": "router", "dtypes": ["F32"], "optional": True, "variadic": False},
              {"name": "fit_params_arrays", "dtypes": ["F32"], "optional": True, "variadic": True,
               "dict_of": "fit_params"}]
    raw = {"name": "fit", "op": "PREDICT", "call": "admit", "inputs": [], "positional": [], "params": [], "query": 1,
           "arrays": arrays, "arrays_named": True, "output": {"form": "result", "dtype": None, "shape": None,
                                                              "role": "values"},
           "outputs": [{"name": "self", "kind": "self"}], "fit_output": None}
    text = "\n".join(rs.admit_rs({"name": "Toy", "methods": [raw]}, rs.plan.method_plan(raw), "M_TOY__FIT",
                                 rs.Names("Toy")))
    assert ("x_train: ArrayRef<'_>, router: Option<ArrayRef<'_>>, fit_params_arrays: &[(&str, ArrayRef<'_>)], "
            "options: &Options<'_>") in text
    assert '        keys_.push("X_train");\n        arrays_.push(Some(x_train));' in text
    assert '        if let Some(a) = router {\n            keys_.push("router");' in text
    assert ("        for (k, a) in fit_params_arrays.iter() {\n            if keys_.contains(k) { continue; }"
            in text)
    assert "fit_params_arrays.iter().map(|(k, _)| *k)" not in text
    assert rs.unused_parameters("impl Toy {\n" + text + "\n}") == []


def test_a_named_block_of_one_list_is_the_callers_pairs():
    # lane w929 (as C++'s test of it): a state dict's pairs, each under the caller's name, no key looked for
    raw = {"name": "load_state_dict", "op": "PREDICT", "call": "admit", "inputs": [], "positional": [], "params": [],
           "query": 1, "arrays": [{"name": "weights", "dtypes": ["F32"], "optional": False, "variadic": True}],
           "arrays_named": True, "output": {"form": "result", "dtype": None, "shape": None, "role": "values"},
           "outputs": [{"name": "self", "kind": "self"}], "fit_output": None}
    text = "\n".join(rs.admit_rs({"name": "Toy", "methods": [raw]}, rs.plan.method_plan(raw), "M_TOY__LOAD",
                                 rs.Names("Toy")))
    assert "weights: &[(&str, ArrayRef<'_>)], options: &Options<'_>" in text
    assert "        let keys_: Vec<&str> = weights.iter().map(|(k, _)| *k).collect();" in text
    assert "keys_.contains(k)" not in text


def test_a_named_parameter_the_body_never_reads_fails_generation():
    """audit fix-cpp-args (2026-12-10): rustc only warns of an unused parameter and cargo does not fail on it, so the
    template fails generation; a key literal "X_train" is no use, a format capture {n} is, `_x` and self are exempt."""
    import pytest

    dropped = "\n".join([
        "impl Conf {",
        "    /// fit takes x_train; the \"X_train\" key alone is not a use: fn fake(x_train: i32) {}",
        "    pub fn fit<'a>(&mut self, x_train: ArrayRef<'a>, fit_params_arrays: &[(&str, ArrayRef<'_>)], "
        "options: &Options<'_>) -> Result<()> {",
        "        let keys_: Vec<&str> = vec![\"X_train\"]; // x_train",
        "        let arrays_: Vec<Option<ArrayRef<'_>>> = fit_params_arrays.iter().map(|(_, a)| Some(*a)).collect();",
        "        self.inner.call_admit(&keys_, &arrays_, options)",
        "    }",
        "    pub fn len(&self, _ignored: i64, n: f64) -> Result<usize> {",
        "        Err(Error::adapter(\"RuntimeError\", format!(\"a length of {n}\")))",
        "    }",
        "    fn decl(&self, a: i64) -> i64;",
        "}"])
    assert rs.unused_parameters(dropped) == [(3, "fit", "x_train")]
    with pytest.raises(rs.UnusedParameter, match=r"line 3 fit\(\.\.\. x_train \.\.\.\)"):
        rs.no_unused_parameters("estimators.rs", dropped)
    used = dropped.replace("vec![\"X_train\"];", "vec![\"X_train\"]; let _ = x_train;")
    assert rs.no_unused_parameters("estimators.rs", used) == used
    with pytest.raises(rs.UnusedParameter, match="does not close on its line"):
        rs.unused_parameters("pub fn split(a: i64,\n    b: i64) -> i64 {\n    a + b\n}")


def test_an_estimators_check_is_its_own_admit_method():
    mp = rs.plan.method_plan(CHECK_METHOD)
    assert rs.plan.method_left_reason(mp) is not None
    assert rs.method_kind(mp)[0] == "admit"


def test_label_sets_take_y_as_one_array_per_sample():
    """lane thin8-g1 (core8): MultiLabelBinarizer's y is the samples' label sets, sent as the array list (no flatten)."""
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}}
    xy = [{"name": "X", "shape": "[n,1]"}, {"name": "y", "dtype": "I32", "shape": "[m]", "class_codes": True,
                                            "labels": True}]
    text = text_of(estimator([fit(inputs=xy, **ragged), method("transform", op="TRANSFORM", inputs=xy, **ragged)]))
    # (fixed at the merge: one-call methods are `members!` macro rows, not written-out functions)
    assert "fit(y: &[ArrayRef<'_>]) -> () = fit_label_sets(" in text
    assert "transform(y: &[ArrayRef<'_>]) -> Outputs = call_label_sets(" in text
    assert text.count("call_label_sets(") == 1 and text.count("fit_label_sets(") == 1  # (a fit answers unit by its own method)


def test_label_sets_read_from_the_plan():
    # lane mlb-fix: the kind of a label-set method comes from the plan's `label_sets` (no X, one variadic array "y"),
    # whatever its output form: the plain fit "fit", every other form "label_sets" (fit_transform included)
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}}
    xy = [{"name": "X", "shape": "[n,1]"}, {"name": "y", "dtype": "I32", "shape": "[m]", "class_codes": True,
                                            "labels": True}]
    ft = method("fit_transform", op="FIT", inputs=xy, fit_output="TRANSFORM", **ragged)
    tr = method("transform", op="TRANSFORM", inputs=xy, **ragged)
    assert rs.method_kind(fit(inputs=xy, **ragged))[0] == "fit"
    assert rs.method_kind(ft)[0] == "label_sets" and rs.method_kind(tr)[0] == "label_sets"
    text = text_of(estimator([fit(inputs=xy, **ragged), ft]))
    assert "fit_transform(y: &[ArrayRef<'_>]) -> Outputs = call_label_sets(" in text
    assert text.count("call_label_sets(") == 1 and text.count("fit_label_sets(") == 1


def test_two_core_names_are_told_apart_by_the_core_name():
    # lane left-rust, audit left-rust (rule 3 of the names rule): Python's `forward` of forward_tensor beside the method
    # `forward` is its core name, in either manifest order, never LEFT
    for order in ((0, 1), (1, 0)):
        pair = [method("forward"), method("forward_tensor", python_name="forward")]
        text = text_of(estimator([fit()] + [pair[i] for i in order]))
        assert "// LEFT" not in text
        assert " ro forward['a](" in text and " ro forward_tensor['a](" in text


def test_a_core_name_keeps_its_name_beside_the_runtime_helpers():
    # audit left-rust (orchestrator's decision): Session's close, save_state; CausalLM's vendor_used and
    # numeric_mode_used; the retired distributed IVF holder's devices keep the core's name: the runtime's helpers are release,
    # to_saved_state, runtime_vendor, runtime_numeric_mode, kernel_devices
    names = ["close", "save_state", "vendor_used", "numeric_mode_used", "devices", "modes"]
    text = text_of(estimator([fit()] + [method(n) for n in names]))
    assert "// LEFT" not in text
    for n in names:
        assert " ro %s['a](" % n in text, n
    assert "Python's `" not in text  # (no rule-3 rename line)


def test_model_file_members_are_save_bytes_and_load_bytes():
    # audit left-rust: the model file's helpers are save_bytes / save_to / load_bytes / load_from, so a class's own
    # `save` and a named constructor `load` (Sequential.load) keep their names, with or without a model file
    assert " ro save['a](" in text_of(estimator([fit(), method("save")], model_file=False))
    text = text_of(estimator([fit(), method("save")]))
    assert " ro save['a](" in text and "model_file_members!" in text


def test_a_core_name_meeting_a_runtime_helper_fails_generation():
    # audit left-rust (rule 2): never a silent rename, never a LEFT line: generation fails, naming both sides
    import pytest
    for e in (estimator([fit(), method("release")]), estimator([fit(), method("runtime_vendor")]),
              estimator([fit(), method("load_bytes")]), estimator([fit(), method("kernel_devices")])):
        with pytest.raises(rs.NameClash, match="the runtime's own member"):
            text_of(e)
    # a model file's helper is the struct's only where the model file is
    assert " ro load_bytes['a](" in text_of(estimator([fit(), method("load_bytes")], model_file=False))
    # a builder's own set / build
    with pytest.raises(rs.NameClash, match="the runtime's own member set"):
        text_of(estimator([fit()], params=[{"name": "set", "value": "int", "default": 1, "doc": "S."}]))


def test_rusts_own_clone_takes_the_suffix_and_the_header_states_the_rule():
    # audit left-rust (rule 4): Clone's `clone` is no runtime helper: the core's clone is `clone_`, its doc saying so;
    # the file's header states the names rule
    text = text_of(estimator([fit(), method("clone")]))
    assert " ro clone_['a](" in text and "Python's `clone`: the Rust name `clone` is another member's" in text
    assert "//! NAMES: a generated member keeps the core's name" in text


def test_keyword_only_x_follows_the_positional_arguments():
    # lane left-rust: econml's fit(Y, T, *, X=None) (DRLearner): y, then X, T by name (was LEFT: "does not name every
    # argument the Rust method takes")
    m = fit(inputs=[{"name": "X", "shape": "[n,d]", "optional": True}, {"name": "y", "shape": "[n]"}],
            positional=["y", "T"], python_positional=["y", "T"],
            params=[{"name": "T", "value": "array|list", "default": None, "doc": "T.", "required": True}])
    text = text_of(estimator([m]))
    assert "// LEFT" not in text
    assert "(y: impl Into<Target<'a>>, x: Option<View<'a>>)" in text


def test_list_form_companion_of_an_optional_x():
    # lane left-rust: predict_proba(X=None) (RadiusNeighborsClassifier) has its companion, X an Option as in its
    # one-array form (was LEFT: "has no Rust companion form")
    m = method("predict_proba", op="PREDICT_PROBA", split_by_attribute="n_classes_per_output_",
               inputs=[{"name": "X", "shape": "[n,d]", "optional": True}])
    text = text_of(estimator([fit(), m]))
    assert "// LEFT" not in text
    assert " ro predict_proba_outputs['a](x: Option<View<'a>>) -> Vec<Matrix<f32>> = call_list(" in text
    assert "x.unwrap_or_else(View::none)" in text


def test_construct_with_needs_no_rust_form_of_its_method():
    # lane left-rust: a construct_with type (Mamba1Block, TransformerBlock) is built in ONE call with its named arrays;
    # the delivering method (load_state_dict) need not have a Rust form (was LEFT: "which Rust does not offer")
    e = estimator([fit()], params=[{"name": "weights", "value": "dict", "reading": "named_arrays", "doc": "W."}],
                  construct_with="load_state_dict")
    text = text_of(e)
    assert "// LEFT" not in text
    assert "pub fn build(self, weights: &[(&str, ArrayRef<'_>)]) -> Result<Toy> {" in text


def test_a_core_name_that_is_no_type_name_is_its_camel_case():
    # lane left-rust: the core's make_scorer is the struct MakeScorer (as Go's type_name), every C literal and the
    # members' Python name still the core's (was NOT OFFERED: "no Rust type name"); lane w513: the private _IterableCV
    # case is gone with the class's public name
    for core, struct in (("make_scorer", "MakeScorer"),):
        text = text_of(estimator([], name=core, role="spec", model_file=False))
        assert "// LEFT" not in text and "no Rust type name" not in text, core
        assert "    %s,\n" % struct in text and "    %sBuilder, c\"%s\", plain" % (struct, core) in text, core
        assert "Its core name is `%s`." % core in text, core
        assert "estimator_members!(\"%s\"," % core in text, core


def test_a_method_that_is_no_fit_answering_the_estimator_is_one_call():
    # lane rust-offered: Sequential.relu / load_state_dict / sync_state (op TRANSFORM or PREDICT, output self) is
    # Estimator::call_self, one members! row (was LEFT: "returns the estimator from operation TRANSFORM")
    relu = method("relu", op="TRANSFORM", form="self", inputs=[])
    assert rs.method_kind(relu)[:2] == ("self", None)
    text = text_of(estimator([fit(), relu]))
    assert "// LEFT" not in text and "returns the estimator" not in text
    assert " rw relu() -> () = call_self(M_TOY__RELU.get()?, View::none(), None, None);" in text
    assert "the estimator itself, changed in place" in text
    # a named array block travels through Options::array: the method has its `_with` form
    load = method("load_state_dict", op="TRANSFORM", form="self", inputs=[],
                  arrays=[{"name": "w", "role": "input", "dtypes": ["F32"], "rank": [1, 1], "optional": False,
                           "variadic": False}])
    text = text_of(estimator([fit(), load]))
    assert " rw load_state_dict_with['a](options: &Options<'a>) -> () = call_self(" in text
    assert "Its arrays `w` by name through [`Options::array`]." in text


def test_a_complex_output_is_an_ndarray_of_the_cores_dtype():
    # lane rust-offered: RealSHT.__call__'s C64 rows (was LEFT: "an output of dtype C64 has no Rust form here")
    m = method("__call__", protocol="call")
    m["output"]["dtype"] = "C64"
    assert rs.method_kind(m)[:2] == ("rows", "any")
    text = text_of(estimator([fit(), m]))
    assert " ro call['a](x: impl Into<View<'a>>) -> NdArray = call_rows_any(" in text
    assert "call_into(" not in text  # no `_into`: a complex element is no Element


def test_a_rank_one_x_is_a_view():
    # lane rust-offered: ProphetForecaster's fit(ds [o]) / predict(ds [m]) (was LEFT: "takes X of shape [o]")
    m = method("predict", inputs=[{"name": "X", "shape": "[m]"}])
    assert rs.method_kind(m)[:2] == ("rows", "f32")
    assert rs.method_kind(method("p", inputs=[{"name": "X", "shape": "[n,c,h,w]"}]))[0] is None


def test_result_and_byte_list_attributes_have_readers():
    # lane rust-offered: a RESULT attribute in the core's form (AttributeResult) and a list of byte strings item by item
    # (were LEFT: "no Rust reader of its fields here yet", "a lengths block the manifest names no reader of")
    attrs = [{"name": "cv_results_", "shape": "scalar", "rank": 0, "dtype": "F64", "doc": "R.", "result": True},
             {"name": "tokens", "shape": "[n]", "rank": 1, "dtype": "U8", "doc": "T.", "ragged_lengths": True}]
    text = text_of(estimator([fit()], attrs))
    assert "// LEFT" not in text
    assert " ro cv_results_() -> AttributeResult = attr_result(c\"cv_results_\");" in text
    assert " ro tokens() -> Vec<Vec<u8>> = attribute_byte_items(c\"tokens\");" in text


def test_a_members_row_is_one_call_with_no_tail():
    # lane rust-offered (brief (e)): a body with a tail after the call is no members! row (it matched before, its
    # "arguments" `x).map(g`)
    sig = "    pub fn a(&self) -> Result<()> {"
    assert rs._member_row([], sig, "        self.inner.f(x).map(g)") is None
    assert rs._member_row([], sig, "        self.inner.f(M.get()?, x.into(), \")(\")") is not None


def _listed(varargs=True, sequence=False):
    """Lane w664a: a class whose first parameter is an estimator list (Sequential's layers): with the class-level
    "varargs" (and, `sequence`, "sequence_of" over its method `layers`, of no input), or without it (Pipeline's,
    VotingClassifier's form: the same first list, no "varargs")."""
    methods = [fit()]
    kw = {"varargs": "layers"} if varargs else {}
    if sequence:
        methods.append(method("layers", inputs=[], outputs=[
            {"name": "X", "kind": "array", "dtype": "F64", "shape": "[n,d]"},
            {"name": "y", "kind": "array", "dtype": "I64", "shape": "[n]"}]))
        kw["sequence_of"] = "layers"
    return estimator(methods, params=[{"name": "layers", "value": "estimator_list|None", "default": None, "doc": "L.",
                                       "keyword_only": False}], **kw)


def test_a_varargs_class_gets_with_layers_and_a_class_without_it_its_old_text():
    """Lane w664a (lane w664's varargs_rs): `Toy::with_layers(&[&a, &b])` of a slice of `&dyn AsRef<Estimator>` (so
    layers of different types are one argument), the builder with the list set by its Python name (the same C call as
    `builder().set("layers", Value::estimators(...))`); a class without "varargs" gets exactly its old text: the nine
    lines of that function (three docs, the signature, three body lines, its close and a blank) are the difference."""
    with_ = text_of(_listed()).splitlines()
    sig = "    pub fn with_layers(items: &[&dyn AsRef<Estimator>]) -> ToyBuilder {"
    assert sig in with_
    k = with_.index(sig)
    assert with_[k + 1] == "        let items_: Vec<crate::runtime::Nested> ="
    assert with_[k + 2] == ("            items.iter().map(|e| crate::runtime::Nested::from(AsRef::<Estimator>::as_ref(*e)))"
                            ".collect();")
    assert with_[k + 3] == '        Toy::builder().set("layers", Value::estimators(&items_))'
    assert with_[k + 4] == "    }"
    without = text_of(_listed(varargs=False)).splitlines()
    assert sig not in without
    assert with_[:k - 3] + with_[k + 6:] == without


def test_sequence_of_gives_len_is_empty_and_get_over_the_methods_answer():
    """Lane w664a (`sequence_rs`): the manifest's "sequence_of" (Sequential.layers) gives Python's len(model) and
    model[i] as Rust's protocol idiom, len / is_empty / get, over the answer's one output "" (the core's listed root);
    two statements each, so no members! row takes them; no "sequence_of": no such member."""
    text = text_of(_listed(varargs=False, sequence=True))
    lines = text.splitlines()
    k = lines.index("    pub fn len(&self) -> Result<usize> {")
    assert lines[k + 1:k + 3] == ["        let answer = self.layers()?;",
                                  '        Ok(answer.list("").map_or(0, |items| items.len()))']
    assert "    pub fn is_empty(&self) -> Result<bool> {" in lines
    k = lines.index("    pub fn get(&self, index: usize) -> Result<FunctionOutput> {")
    assert lines[k + 1] == '        let mut items = match self.layers()?.take("") {'
    assert " ro layers() -> Outputs = call_result(" in text
    plain = text_of(dict(_listed(varargs=False, sequence=True), sequence_of=None))
    assert " ro layers() -> Outputs = call_result(" in plain and "pub fn len(&self)" not in plain


def test_an_array_a_function_writes_is_an_array_mut():
    """Lane w682b: an array the core WRITES (the manifest's "inplace": nn.init's tensor, clip_grad_norm_'s grads, an
    optional out=) is taken as an ArrayMut, made only from a mutable borrow, so a shared slice given there does not
    compile; it went through `call.array_mut` (the same pointer). A read-only array keeps `impl Into<ArrayRef<'a>>` and
    `call.array`, as before."""
    f = {"path": "nn.fill_", "name": "fill_", "module": "nn", "doc": "Fills.",
         "params": [],
         "arrays": [{"name": "tensor", "dtypes": ["F32"], "optional": False, "inplace": True, "overwrite": True},
                    {"name": "grads", "list": True, "dtypes": ["F32"], "optional": False, "inplace": True},
                    {"name": "x", "dtypes": ["F64"], "optional": False},
                    {"name": "out", "dtypes": ["F64"], "optional": True, "inplace": True}],
         "signature": [{"name": "tensor", "array": True}, {"name": "grads", "array": True},
                       {"name": "x", "array": True}, {"name": "out", "array": True}],
         "outputs": [{"name": "result", "kind": "array", "dtype": "F32", "shape": "[...]"}]}
    text = rs.functions_text(manifest([], functions=[f]))
    assert ("(tensor: impl Into<ArrayMut<'a>>, grads: impl IntoIterator<Item = ArrayMut<'a>>, "
            "x: impl Into<ArrayRef<'a>>)") in text
    assert ('{ call_of!(Fill, array_mut(c"tensor", tensor.into()), arrays_mut(c"grads", grads), '
            'array(c"x", x.into())) }') in text
    assert "        out: impl Into<ArrayMut<'a>> = array_mut(c\"out\", out.into());\n" in text
    assert "ArrayMut, ArrayRef, FunctionCall" in text
    # audit w682d: the call by path's table of the arrays each function writes (runtime.rs `call_function` refuses a
    # shared ArrayRef for one of them): the in-place keys of the function in manifest order, no read-only one
    assert "pub(crate) static WRITTEN_ARRAYS: &[(&str, &[&str])] = &[" in text
    assert '    ("nn.fill_", &["tensor", "grads", "out"]),' in text


def test_an_admit_methods_inout_arrays_and_held_arrays_are_array_mut():
    """Lane w682b: a caller's array an admit method writes (role "inout": an optimizer's step / zero_grad grads) is
    `&[ArrayMut<'_>]`, each item passed as its ArrayRef (`a.array()`); the construction's held arrays (an optimizer's
    params) are `&[ArrayMut<'p>]`, kept as their ArrayRefs; a read-only list keeps `&[ArrayRef<'_>]` and `*a`."""
    zero = method("zero_grad", call="admit", inputs=[], positional=[], form="result", query=3,
                  arrays=[{"name": "grads", "role": "inout", "dtypes": ["F32"], "rank": [0, 8], "variadic": True,
                           "optional": False}],
                  outputs=[{"name": "none", "kind": "none"}])
    read = method("score", call="admit", inputs=[], positional=[], form="result", query=4,
                  arrays=[{"name": "values", "role": "input", "dtypes": ["F32"], "rank": [0, 8], "variadic": True,
                           "optional": False}],
                  outputs=[{"name": "none", "kind": "none"}])
    bind = method("bind_params", call="admit", inputs=[], positional=[], form="result", query=1, python_hidden=True,
                  arrays=[{"name": "params", "role": "inout", "dtypes": ["F32"], "rank": [0, 8], "variadic": True,
                           "optional": False}],
                  outputs=[{"name": "none", "kind": "none"}])
    params = [{"name": "params", "value": "list", "reading": "held_arrays", "delivered_by": "bind_params", "doc": "P.",
               "default": None}]
    text = text_of(estimator([zero, read, bind], params=params))
    assert "pub fn zero_grad(&self, grads: &[ArrayMut<'_>], options: &Options<'_>) -> Result<()> {" in text
    assert "arrays_.extend(grads.iter().map(|a| Some(a.array())));" in text
    assert "pub fn score(&self, values: &[ArrayRef<'_>], options: &Options<'_>) -> Result<()> {" in text
    assert "arrays_.extend(values.iter().map(|a| Some(*a)));" in text
    assert "pub fn build<'p>(self, params: &[ArrayMut<'p>]) -> Result<Toy<'p>> {" in text
    assert "let block_: Vec<(&str, ArrayRef<'_>)> = params.iter().map(|a| (\"\", a.array())).collect();" in text
    assert "Ok(Toy { inner, held: params.iter().map(ArrayMut::array).collect() })" in text
    assert "ArrayRef::inout" not in text


def test_the_typed_forms_lend_a_written_array_mutably():
    """Lane w682b: the forms test's call of a function whose array the core writes lends a mutable buffer of the
    expected values (`mojolearn::ArrayMut::new(&mut [..], ..)`); a read-only array is `ArrayRef::new(&[..], ..)`."""
    assert rs._rs_array(1, 0, "impl Into<ArrayMut<'a>>") == "mojolearn::ArrayMut::new(&mut [1.0f64, 2.0, 3.0], &[3]).unwrap()"
    assert rs._rs_array(2, 10, "impl Into<ArrayRef<'a>>") == "ArrayRef::new(&[11.0f64, 12.0, 13.0, 14.0], &[2, 2]).unwrap()"
