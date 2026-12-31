# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the C++ template's ABI 11 forms (lane W2-GEN, template sub-lane T-CR): a tiny manifest with the new
keys, rendered through the template's own functions, the generated text checked for the form. No build, no core.

    python3 -m pytest -q tools/tests/test_gen_template_cpp.py

Independent cases: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import cpp_template as cpp  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402


#: a fixture's inputs word (the manifest's `inputs_word` is the core's, gen_member_schema.py `method_words`; a fixture
#: states one from its inputs so the template has the word it reads)
_FIXTURE_BITS = {"X": 1, "y": 2, "sample_weight": 8, "classes": 32, "exog": 64, "lengths": 128}


def fixture_word(inputs):
    word = 0
    for i in inputs:
        word |= _FIXTURE_BITS.get(i["name"], 0)
        if i["name"] == "y":
            word |= (4 if i.get("class_codes") else 0) | (16 if i.get("labels") else 0)
            word |= 2048 if i.get("optional") else 0
    if not any(i["name"] == "X" and not i.get("optional") for i in inputs):
        word |= 256
    return word


def method(name, op="PREDICT", form="rows", inputs=None, outputs=None, **kw):
    m = {"name": name, "op": op, "inputs": inputs if inputs is not None else [{"name": "X", "shape": "[n,d]"}],
         "output": {"form": form, "role": "values", "dtype": "F32", "shape": "[n,k]"}, "outputs": outputs or [],
         "params": [], "fit_output": None, "query": None}
    m["positional"] = [i["name"] for i in m["inputs"]]
    m["inputs_word"] = fixture_word(m["inputs"])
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


def header(e):
    return cpp.estimators_hpp(manifest([e]), {n: "runtime" for n in cpp.SCOPE_RESERVED})


def test_several_outputs_take_the_result_form():
    m = method("sample", inputs=[], outputs=[{"name": "X", "kind": "array", "dtype": "F64", "shape": "[n,d]"},
                                             {"name": "y", "kind": "array", "dtype": "I64", "shape": "[n]"}])
    assert cpp.method_form(estimator([fit(), m]), m) == ("result", None)
    text = header(estimator([fit(), m]))
    assert "Outputs sample(" in text and "call_result(" in text


def test_two_known_outputs_keep_the_direct_write():
    m = method("kneighbors", outputs=[{"name": "dist", "kind": "array", "dtype": "F64", "shape": "[n,k]"},
                                      {"name": "ind", "kind": "array", "dtype": "I64", "shape": "[n,k]"}])
    assert cpp.method_form(estimator([fit(), m]), m) == ("pair", None)


def test_names_method():
    m = method("get_feature_names_out", op="NAMES", inputs=[], form="result")
    text = header(estimator([fit(), m]))
    assert "std::vector<std::string> get_feature_names_out(const Value &input_features = Value()" in text
    assert "call_names(input_features, keywords)" in text


def test_keyword_inputs_and_positional_keywords_are_borrowed():
    m = method("fit", op="FIT", form="self", inputs=[{"name": "X", "shape": "[n,d]"}, {"name": "exog", "shape": "[n,k]"}],
               python_positional=["n_iter"])
    m["positional"] = ["X"]
    text = header(estimator([m]))
    assert "const Value &exog = Value(), const Value &n_iter = Value()" in text
    assert '{{"exog", &exog}, {"n_iter", &n_iter}}' in text
    assert "MOJOLEARN_INPUT_EXOG" in text


def test_public_name_and_call_protocol():
    run = fit(python_name="run")
    call = method("__call__", protocol="call")
    text = header(estimator([run, call]))
    assert "Toy &run(" in text
    assert "Matrix<T> operator()(" in text


def test_result_object_struct():
    m = fit(result_object={"class": "DecomposeResult", "attributes": ["observed", "trend"]})
    text = header(estimator([m]))
    assert "struct DecomposeResult {" in text and "Outputs::Entry observed;" in text
    # lane adopt-go-cpp (core-forms B2): the fit's one call answers the result object in its RESULT, each field moved out
    assert "Outputs answer = call_result(" in text
    assert 'return DecomposeResult{answer.take_entry("observed"), answer.take_entry("trend")};' in text
    assert 'stored_attribute("observed")' not in text


def test_attributes_none_compose_state_stored():
    attrs = [{"name": "nothing_", "none": True, "doc": "N."},
             {"name": "monitor_", "doc": "M.", "compose": {"class": "Monitor", "fields": {"history": "history_"},
                                                          "params": {"tol": "tol"}}},
             {"name": "best_estimator_", "state": True, "doc": "B."},
             {"name": "block_", "dtype_from_block": True, "doc": "B."}]
    text = header(estimator([fit()], attrs))
    assert "none_t nothing_() const noexcept { return none; }" in text
    # audit adopt-go-cpp (core-forms B1): ONE present() of the attribute, each member its Python key's entry
    assert "        Outputs::Entry history;\n        Outputs::Entry tol;\n    };" in text
    assert ('    Monitor monitor_() { Outputs answer = present("monitor_"); '
            'return Monitor{answer.take_entry("history"), answer.take_entry("tol")}; }') in text
    assert 'stored_attribute("history_")' not in text and 'get_param("tol")' not in text
    assert 'std::vector<Estimator> best_estimator_() { return estimators_attribute("best_estimator_"); }' in text
    assert 'Outputs::Entry block_() { return stored_attribute("block_"); }' in text


def test_model_file_words_and_lending_params():
    e = estimator([fit()], params=[{"name": "dictionary", "value": "array", "default": None, "doc": "D."}],
                  model_file=False, model_format=None)
    text = header(e)
    assert "static constexpr bool has_model_file = false;" in text
    assert "void save_model(const std::string &path) = delete;" in text
    # lane thin6-g1 (decided item 7): one line per typed field, its doc on the line; pack() one call over the fields
    assert "        std::optional<Value> dictionary;  ///< array, default None: D." in text
    # (lanes w885 / w897: pack() is the LENDING detail::Pack by default, what the constructor calls, or the same fields
    # as Keywords, what Session::make sends; "true" is the lend word, nullptr no pass-through keywords)
    assert ('template <class R = detail::Pack> R pack() const { return detail::pack_fields<Params>(*this, true, '
            '{{"dictionary", &Params::dictionary}}, nullptr, static_cast<R *>(nullptr)); }') in text
    assert "pack_values.add(" not in text
    assert 'inline constexpr std::string_view package_version = "0.9.2";' in text


def test_construct_input_data_and_kwargs():
    e = estimator([fit()], construct_input="data", kwargs=True)
    text = header(e)
    assert "explicit Toy(const Input &data, const Params &params = Params())" in text
    # ABI 14 (core-state row 28): the state and its fit on the data in ONE construction call
    assert ': Model("Toy", params.pack(), {}, data) {}' in text
    # the pass-through keywords, handed on by both forms of pack() (the packed values, or Keywords for a session: w897)
    assert "Keywords kwargs;" in text
    assert "detail::pack_fields<Params>(*this, true, {}, &kwargs, static_cast<R *>(nullptr)); }" in text
    assert "Toy &fit(" not in text


def test_fold_bodies_one_line_members():
    # lane thin6-g1: a one-statement or empty member body on its signature's line, a template head joined; a longer
    # body, a nested struct and a comment pass as they are
    lines = ["    /// P.", "    template <class T = float>", "    Matrix<T> predict(const Input &X) {",
             "        return call_rows<T>(detail::Method{1, 2}, X, {});", "    }", "    explicit Toy(int a) : Model(a) {",
             "    }", "    Toy &fit(const Input &X) {", "        fit_with(X);", "        return *this;", "    }",
             "    struct Params {", "        int a;", "    };"]
    # lane g1-size2: up to three simple statements fold too (a fit's fit_with and return *this)
    assert cpp.fold_bodies(lines) == [
        "    /// P.",
        "    template <class T = float> Matrix<T> predict(const Input &X) { return call_rows<T>(detail::Method{1, 2}, "
        "X, {}); }",
        "    explicit Toy(int a) : Model(a) {}",
        "    Toy &fit(const Input &X) { fit_with(X); return *this; }"] + lines[11:]
    # a body with a block of its own stays as it is
    block = ["    void f() {", "        if (a) {", "            b();", "        }", "    }"]
    assert cpp.fold_bodies(block) == block


def test_trail_docs_puts_a_one_line_members_doc_on_its_line():
    # lane g1-size2: `///` lines above a one-line member become its `///<`; a struct and a label keep theirs
    lines = ["    /// P.", "    ///", "    /// More.", "    double p() { return 1.0; }", "    /// S.", "    struct S {",
             "    };", "    // LEFT: x", "    int q;"]
    assert cpp.trail_docs(lines) == ["    double p() { return 1.0; }  ///< P. More.", "    /// S.", "    struct S {",
                                     "    };", "    // LEFT: x", "    int q;"]


def test_function_out_and_array_list():
    f = {"path": "dsp.stack", "name": "stack", "module": "dsp", "doc": "Stacks.",
         "params": [{"name": "out", "value": "array", "default": None, "doc": "O.", "dst_of": "y"}],
         "arrays": [{"name": "xs", "list": True, "dtypes": ["F64"]}],
         "signature": [{"name": "xs", "array": True, "keyword_only": False},
                       {"name": "out", "array": False, "keyword_only": True}],
         "outputs": [{"name": "y", "kind": "array", "dtype": "F64", "shape": "[n]"}]}
    top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
    text = cpp.functions_hpp(manifest([], functions=[f]), top, {"mojolearn": top})
    assert "const std::vector<Input> &xs" in text and "const Output *out = nullptr" in text
    assert ('return table.run_lists(detail::ArrayList().list("xs", xs), detail::with(detail::Pack(), keywords), '
            '{{"y", out}}).take(0); }') in text


def test_lists_send_none_items_and_unnamed_items_and_a_per_item_output_is_outputs():
    # lane last-g1 (core11): a None item (Input()) goes as no array (Input::none_item: the core's none_item_text); an
    # item of a named list named "" goes under the bare list key (resample(*arrays)); a per_item output is Outputs
    f = {"path": "resample.resample", "name": "resample", "module": "resample", "doc": "Resamples.",
         "params": [], "arrays": [{"name": "arrays", "list": True, "named": True, "optional": True, "dtypes": ["F64"]}],
         "signature": [{"name": "arrays", "array": True, "keyword_only": False}],
         "outputs": [{"name": "resampled", "kind": "data", "dtype": "as_item", "per_item": "arrays",
                      "one_item_itself": True, "nested": True}]}
    top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
    text = cpp.functions_hpp(manifest([], functions=[f]), top, {"mojolearn": top})
    assert 'return table.run_lists(detail::ArrayList().named("arrays", arrays_), ' in text
    runtime = (ROOT / "cpp" / "include" / "mojolearn" / "mojolearn.hpp").read_text(encoding="utf-8")
    assert 'keys_.push_back(item.first.empty() ? std::string(key) : std::string(key) + "." + item.first);' in runtime
    assert "one(keys_.back().c_str(), array.present() ? array : Input::none_item());" in runtime
    assert "inline Outputs resample(" in text and ".take(0)" not in text
    assert "one unnamed array given: the array itself" in text
    g = {"path": "signal.waverec", "name": "waverec", "module": "signal", "doc": "Rebuilds.", "params": [],
         "arrays": [{"name": "coeffs", "list": True, "dtypes": ["F32"],
                     "none_item_text": "ValueError: a detail coefficient of None is not available"}],
         "signature": [{"name": "coeffs", "array": True, "keyword_only": False}],
         "outputs": [{"name": "out", "kind": "array", "dtype": "F32", "shape": "[...]"}]}
    text = cpp.functions_hpp(manifest([], functions=[g]), top, {"mojolearn": top})
    assert 'detail::ArrayList().list("coeffs", coeffs), ' in text
    assert "one(key, item.present() ? item : Input::none_item());" in runtime


def test_a_wrapper_is_its_signature_its_doc_and_one_call():
    """A function's text is its params struct, its doc and one line: its table, found once, and one call of it with its
    arrays' names, its arrays and its values. The functions of one module, one after another, stand in one namespace."""
    def solve(name):
        return {"path": "la." + name, "name": name, "module": "la", "doc": "Solves.",
                "params": [{"name": "lower", "value": "bool", "doc": "L.", "default": False}],
                "arrays": [{"name": "a", "dtypes": ["F32"], "doc": "The matrix."}, {"name": "b", "dtypes": ["F32"]}],
                "signature": [{"name": "a", "array": True, "keyword_only": False},
                              {"name": "b", "array": True, "keyword_only": False},
                              {"name": "lower", "array": False, "keyword_only": False}],
                "outputs": [{"name": "x", "kind": "data", "dtype": "F32", "shape": "[...]"}]}
    top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
    text = cpp.functions_hpp(manifest([], functions=[solve("solve"), solve("solve_again")]), top, {"mojolearn": top})
    assert text.count("namespace la {") == 1 and text.count("} // namespace la\n") == 1
    begin = text.index("/// Solves.\n")
    assert text[begin:text.index("\n\n", begin)].split("\n") == [
        "/// Solves.",
        "/// Python: solve(a, b, lower=False). Returns the array x (F32 [...]).",
        "/// Arrays:", "/// - a: The matrix.",
        "inline AnyArray solve(const Input &a, const Input &b, const solve_params &params = solve_params(), "
        "const Keywords &keywords = Keywords()) { static const detail::FunctionTable table(\"la.solve\"); "
        "return table.run({\"a\", \"b\"}, {a, b}, detail::with(params.pack(), keywords)).take(0); }"]


def test_bytes_an_estimator_or_a_word_and_a_setting_named_std_leave_nothing_out():
    # import_model's source (bytes), GradientBoostingClassifier's init (the reading "union"), nn.init.normal_'s std (a
    # field `std` would hide the namespace from every field after it)
    f = {"path": "io.read", "name": "read", "module": "io", "doc": "Reads.", "arrays": [], "outputs": [],
         "params": [{"name": "source", "value": "estimator|str|bytes", "doc": "S.", "required": True},
                    {"name": "init", "value": "str|estimator|None", "reading": "union", "doc": "I.", "default": None},
                    {"name": "std", "value": "float", "doc": "D.", "default": 1.0}],
         "signature": [{"name": n, "array": False, "keyword_only": False} for n in ("source", "init", "std")]}
    top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
    text = cpp.functions_hpp(manifest([], functions=[f]), top, {"mojolearn": top})
    assert "LEFT" not in text and "std::optional<Value> init;" in text
    assert "std::optional<Value> source;  ///< estimator or str or bytes (Value::byte_string), required: S." in text
    assert "std::optional<Value> std_;" in text and '{"std", &read_params::std_}' in text
    assert "static Value byte_string(const std::string &raw)" in (
        ROOT / "cpp" / "include" / "mojolearn" / "mojolearn.hpp").read_text(encoding="utf-8")


def test_a_scalar_in_is_a_scalar_out_and_an_array_in_an_array_out():
    # lane w1052: scipy.signal.kaiser_beta(a) takes a number and returns one; an output whose shape follows the array
    # given stays an array; a count is an integer and a flag a bool. Arm: `rank_zero_type` answering None (AnyArray)
    def text_of(name, output, arrays=()):
        f = {"path": "signal." + name, "name": name, "module": "signal", "doc": "One.",
             "params": [{"name": "a", "value": "float", "doc": "A.", "default": 1.0}],
             "arrays": [{"name": n, "dtypes": ["F64"], "optional": False, "rank": 1} for n in arrays],
             "signature": [{"name": n, "array": True, "keyword_only": False} for n in arrays]
             + [{"name": "a", "array": False, "keyword_only": False}],
             "outputs": [dict({"name": "r", "kind": "data"}, **output)]}
        top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
        return cpp.functions_hpp(manifest([], functions=[f]), top, {"mojolearn": top})

    text = text_of("kaiser_beta", {"dtype": "F64", "shape": "[]"})
    assert "inline double kaiser_beta(" in text and "keywords)).scalar(std::size_t{0}); }" in text
    text = text_of("next_fast_len", {"dtype": "I64", "shape": "[]"})
    assert "inline std::int64_t next_fast_len(" in text and "static_cast<std::int64_t>(table.run(" in text
    text = text_of("is_monotonic", {"dtype": "U8", "text": "bool", "shape": "[]"}, arrays=("Z",))
    assert "inline bool is_monotonic(" in text and ".scalar(std::size_t{0}) != 0.0; }" in text
    for output in ({"dtype": "F64", "shape": "[...]"}, {"dtype": "F64", "shape": "[n]"}, {"dtype": "entry", "shape": "[]"}):
        text = text_of("follows", output, arrays=("x",))
        assert "inline AnyArray follows(" in text and "keywords)).take(0); }" in text


def test_containers_are_vectors_tuples_maps_and_csr():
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
    text = header(estimator([fit()], attrs))
    # lane adapters-thin (K4, plan attribute "nested"): every container the core writes is ONE nested read
    for a in ("fit_loop_", "loss_curve_", "runs_", "graph_"):
        assert 'NestedValue %s() { return nested_attribute("%s"); }' % (a, a) in text
    assert "items_attribute" not in text and "tuple_attribute" not in text and "csr_attribute" not in text
    # a state attribute keyed by another (plan "keyed_states"): the core's one answer (lane adopt-go-cpp, core-forms B1:
    # mojolearn_estimator_present; was the keys read and the states read)
    assert ('std::map<std::int64_t, Estimator> fitters_() { return keyed_states<std::int64_t>("fitters_"); }') in text


def test_function_forms_and_the_record_sent_as_its_parts():
    f = {"path": "chem.fp", "name": "fp", "module": "chem", "doc": "Fingerprints.", "params": [],
         "arrays": [{"name": "molecules", "dtypes": ["text"], "optional": True, "rank": 2},
                    {"name": "atom_ptr", "dtypes": ["I32"], "optional": True, "rank": 1, "part_of": "molecules"}],
         "signature": [{"name": "molecules", "array": True}, {"name": "atom_ptr", "array": True}],
         "outputs": [{"name": "edges", "kind": "data", "dtype": "F32", "split_by": "n_bins", "split_minus": 1},
                     {"name": "n_bins", "kind": "data", "dtype": "I64"},
                     {"name": "band", "kind": "array", "dtype": "F64", "container": "tuple", "item_types": ["float"]}]}
    top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
    text = cpp.functions_hpp(manifest([], functions=[f]), top, {"mojolearn": top})
    # lane adapters-thin (K3): the split output is the core's (nested, no dst), its sizes output the core's (not
    # offered); lane thin6-g1 (thin6-core M1): a container output is no form of the adapter's (the core nests it)
    # (lane behind-c-a, E4: no `follows` argument: the core answers a following dtype, mojolearn_function_call_form)
    assert ('static const detail::FunctionTable table("chem.fp", '
            '{{"edges", false, false, 0, "", true, false}, '
            '{"n_bins", false, false, 0, "", false, true}') in text
    assert '"float"' not in text
    assert "inline Outputs fp(const Outputs &molecules, const Keywords &keywords = Keywords()) {" in text
    assert 'return fp(Input(), detail::record_part(molecules, "atom_ptr"), keywords);' in text


def _fn_text(outputs):
    f = {"path": "m.f", "name": "f", "module": "m", "doc": "F.", "params": [],
         "arrays": [{"name": "a", "dtypes": ["F64"], "optional": False, "rank": 1}],
         "signature": [{"name": "a", "array": True}], "outputs": outputs}
    top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
    return cpp.functions_hpp(manifest([], functions=[f]), top, {"mojolearn": top})


def test_tree_filled_digest_has_an_array_and_a_tree_overload():
    # lane adapters-thin (K5) and the thin-g1 audit: a float / int array is the source array itself; any other array
    # (a bool one) goes as ONE ARRAY node of a TREE through the Value overload; any value as ONE TREE plus its items
    d = {"path": "digest_value", "name": "digest_value", "module": "", "doc": "D.",
         "signature": [{"name": "value", "array": True}],
         "arrays": [{"name": "value", "dtypes": ["F32"], "optional": True, "none_positional": True},
                    {"name": "items", "dtypes": ["F32"], "list": True, "adapter_filled": "value"}],
         "params": [{"name": "structure", "value": "str|None", "adapter_filled": "value", "tree_structure": True}],
         "outputs": [{"name": "value", "kind": "data", "dtype": "F64", "shape": "[n]"}]}
    top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
    text = cpp.functions_hpp(manifest([], functions=[d]), top, {"mojolearn": top})
    assert "digest_value(const Input &value, const Keywords &keywords = Keywords())" in text
    assert "digest_value(const Value &value, const Keywords &keywords = Keywords())" in text
    # (lane w669: a TEXT array, a list of str, is the source's own path too: the core's text digest)
    assert "value.dtype() != MOJOLEARN_DTYPE_I64 && value.dtype() != MOJOLEARN_DTYPE_TEXT) {" in text
    assert "        return digest_value(Value::array_item(value), keywords);" in text
    # thin2-g1: the TREE overload is declared at namespace scope before the array overload (no block-scope declaration)
    declared = "inline AnyArray digest_value(const Value &, const Keywords &);"
    assert declared in text
    assert text.index(declared) < text.index("digest_value(const Input &value")
    assert "        AnyArray digest_value(const Value &" not in text
    assert "    const Value tree_ = Value::tree_of(value);" in text
    assert 'values.add("structure", tree_);' in text


def test_round2_bool_outputs():
    text = _fn_text([{"name": "ok", "kind": "scalar", "dtype": "I64", "text": "bool"},
                     {"name": "n", "kind": "scalar", "dtype": "I64"}])
    # lane thin6-g1 (thin6-core M3): a flag is the core's BOOL scalar, read by its dtype word: no form
    assert '{"ok",' not in text


def test_one_number_of_a_result_is_a_double():
    # audit w1033a: log_loss answers its number in a RESULT, which can carry a warning; the caller still gets the number
    text = _fn_text([{"name": "loss", "kind": "data", "entry": True, "dtype": "F64", "shape": "[]"}])
    assert "keywords)).scalar(std::size_t{0}); }" in text
    text = _fn_text([{"name": "score", "kind": "data", "entry": True, "dtype": "F64", "shape": "[...]"}])
    assert "keywords)).take(0); }" in text


def test_round2_state_family_and_handle_family():
    text = _fn_text([{"name": "estimator", "kind": "data", "dtype": "I64", "state_family": "fam"},
                     {"name": "fam", "kind": "data", "dtype": "I64"},
                     {"name": "cv", "kind": "scalar", "dtype": "I64", "handle_family": 7, "given_param": "cv"}])
    # lane thin3-g1 (rows 16-17): the core answers the states as (family, handle) rows; the families output leaves
    assert '{"estimator", true, false, 0, "", false, false}' in text
    assert '{"fam", false, false, 0, "", false, true}' in text
    assert '{"cv", false, true, 7, "cv", false, false}' in text


def test_a_state_output_is_the_callers_model():
    # lane w632 (a parity defect: read_h5ad's adata answered an empty vector and the state was never owned): ONE state
    # as the core's [family, handle] words is the one-row (family, handle) form, taken as models of their classes
    text = _fn_text([{"name": "adata", "kind": "state", "dtype": "I64", "rank": 1, "entry": True,
                      "family": "SINGLE_CELL_DATA", "kind_name": "SingleCellData"}])
    assert 'static const detail::FunctionTable table("m.f", {{"adata", true, false, 0, "", false, false}});' in text
    # audit w632a: ONE state returns the model itself (a vector of one was not what a user writes): of the declared
    # class when estimators.hpp writes it, else the generic Estimator; never the vector of take_models
    assert "inline Estimator f(const Input &a, const Keywords &keywords = Keywords()) {" in text
    assert 'keywords)).take_model<Estimator>("adata"); }' in text
    assert "take_models" not in text
    assert '#include "estimators.hpp"' in text
    cpp.CLASSES["SingleCellData"] = "SingleCellData"
    try:
        typed = _fn_text([{"name": "adata", "kind": "state", "dtype": "I64", "rank": 1, "entry": True,
                           "family": "SINGLE_CELL_DATA", "kind_name": "SingleCellData"}])
    finally:
        cpp.CLASSES.clear()
    assert "inline ::mojolearn::SingleCellData f(const Input &a, const Keywords &keywords = Keywords()) {" in typed
    assert 'keywords)).take_model<::mojolearn::SingleCellData>("adata"); }' in typed


def test_the_runtime_takes_one_state_as_a_model_of_its_class():
    # audit w632a: Outputs::take_model<M> moves the one Adopted out of the entry (its slot 0: the entry frees nothing)
    # and makes M of it; no single state is refused in words
    runtime = (Path(__file__).resolve().parents[2] / "cpp" / "include" / "mojolearn" / "mojolearn.hpp").read_text()
    assert "    template <class M>\n    M take_model(std::string_view name);" in runtime
    body = runtime[runtime.index("M Outputs::take_model(std::string_view name) {"):]
    body = body[:body.index("\n}\n")]
    assert "detail::Adopted adopted = std::move((*found->states)[0]);" in body
    assert "return M(std::move(adopted));" in body
    assert "holds no single new state" in body


# (test_registry_lists_the_state_handle_outputs went 2026-12-14 with the conformance runner's registry)


def test_split_ends_are_the_cores():
    # lane adapters-thin (K3 (a)): the cut, its ends and offsets are the core's; the adapter reads the output nested
    text = _fn_text([{"name": "members", "kind": "data", "dtype": "I64", "split_by": "offsets",
                      "split_ends": "offsets"},
                     {"name": "offsets", "kind": "data", "dtype": "I64"}])
    assert '{"members", false, false, 0, "", true, false}' in text
    assert '{"offsets", false, false, 0, "", false, true}' in text
    assert "members (data, nested: Outputs::nested)" in text and "offsets (data" not in text


def test_list_form_companion_makes_the_result_call():
    # lane adapters-thin (K2): the one-array method is unchanged (the core refuses several outputs), the companion
    # makes the RESULT call; nothing is read after the call
    m = method("predict_proba", op="PREDICT_PROBA", split_by_attribute="n_classes_per_output_")
    text = header(estimator([fit(), m]))
    assert "std::vector<Matrix<T>> predict_proba_outputs(const Input &X" in text
    assert "return call_list<T>(" in text
    assert "split_refuse" not in text and "PerOutput" not in text


def test_x_table_reads_the_plan_key():
    # lane forms-c: a method whose plan says x_table documents the Table X; an X of a stated element type does not
    # (lane thin4-g1, D4: said once, in the class doc, naming the methods)
    text = header(estimator([fit()]))
    assert "/// The X of fit may be a mojolearn::Table (numbers, texts and categorical columns, MOJOLEARN_X_TABLE)" in text
    assert text.count("may be a mojolearn::Table") == 1
    assert "may be a mojolearn::Table" not in header(estimator([fit(x_dtype="I64")]))


def test_round2_method_keys():
    m = fit(x_rank4=True, fit_keywords_of="estimator")
    text = header(estimator([m]))
    assert "Input(data, {n, c, h, w}) goes as n rows of c*h*w values in C order (MOJOLEARN_INPUT_X4)" in text
    assert "fit keywords of the estimator given as estimator (Python's **fit_params)" in text
    assert "exog goes as the core's rows" not in text  # (lane runtime-decisions: the core lays exog out)


def test_core_containers_are_read_nested():
    # thin5-g1 (after thin4-core D1 e): the core writes records / named / ragged / rows_tuple nested for every language;
    # C++ reads them through its one nested reader (NestedValue name() { return nested_attribute(...); }), no flat read
    for container in ("named", "ragged", "rows_tuple"):  # ("records" went with its last user, lane w540-p4)
        a = {"name": "last_state", "container": container, "item_keys": ["a"], "dtype": "F64", "rank": 1,
             "shape": "[1]", "doc": "S."}
        ap = cpp.plan.attribute_plan(a)
        assert cpp.attribute_nested(ap), container
        assert cpp.attribute_form(ap)[0] == "nested", container
    # audit core-asks (item 3): labels_dict is the core's mapping over the labels, read nested as every language reads
    # it (was the plain table in C++ while Python, Julia and Lean answered the map)
    a = {"name": "scores_", "container": "labels_dict", "dtype": "F64", "rank": 1, "shape": "[1]", "doc": "S."}
    ap = cpp.plan.attribute_plan(a)
    assert cpp.attribute_nested(ap) and cpp.attribute_form(ap)[0] == "nested"


def test_no_case_data_and_no_registry_are_generated():
    # (2026-12-14: cpp/tests/conformance.cpp and its registry are deleted: the C++ adapter's test is its forms test over
    # the stub library, cpp/tests/stub_forms.cpp and the generated stub_forms_typed.cpp)
    assert "OUT_CONFORMANCE" not in dir(cpp) and not hasattr(cpp, "conformance_hpp")
    assert not hasattr(cpp, "registry_hpp") and not hasattr(cpp, "OUT_REGISTRY")
    assert cpp.OUT_FORMS == "cpp/tests/stub_forms_typed.cpp"


# ---- lane adapter-names: the one name rule (names.ident("cpp", ...)) and the generator check ------------------------

import check_adapter_names  # noqa: E402


def test_reserved_and_non_identifier_names_are_renamed():
    assert cpp.cpp_name("class", "parameter") == "class_"
    assert cpp.cpp_name("NULL", "attribute") == "NULL_"
    assert cpp.cpp_name("a__b", "method") == "a_b"
    assert cpp.cpp_name("_Foo", "field") == "n_Foo"
    assert cpp.cpp_name("Cls.method", "function") == "Cls_method"
    assert cpp.cpp_name("3d", "function") == "n3d"
    assert cpp.cpp_name("alpha", "parameter") == "alpha"  # a legal name is kept as it is
    assert cpp.cpp_name("class", "parameter") == cpp.cpp_name("class", "parameter")  # deterministic


def test_c_api_macro_names_stay_refused():
    try:
        cpp.cpp_name("MOJOLEARN_X", "constant")
    except cpp.Refused:
        return
    raise AssertionError("a MOJOLEARN_* name must stay refused")


def test_free_argument_never_writes_a_double_underscore():
    assert cpp.free_argument("class_", {"class_"}) == "class_2"
    assert cpp.free_argument("arrays", {"arrays"}) == "arrays_"


def _dotted_function():
    return {"path": "Cls.registry", "name": "Cls.registry", "module": "", "doc": "The registry.",
            "params": [{"name": "class", "value": "int", "doc": "C.", "default": 1}],
            "arrays": [{"name": "a", "dtypes": ["F64"], "optional": False, "rank": 1}],
            "signature": [{"name": "a", "array": True}, {"name": "class", "array": False}],
            "outputs": [{"name": "out", "kind": "scalar", "dtype": "F64"}]}


def test_dotted_function_is_offered_with_its_core_name_in_the_docs():
    top = {n: "runtime" for n in cpp.SCOPE_RESERVED}
    text = cpp.functions_hpp(manifest([], functions=[_dotted_function()]), top, {"mojolearn": top})
    assert "LEFT: Cls.registry" not in text
    assert " Cls_registry(" in text
    assert "Its core name is `Cls.registry`." in text
    assert "struct Cls_registry_params {" in text
    assert "class_" in text


def _tricky_manifest():
    e = estimator([fit(), method("repeat"), method("delete")],
                  attributes=[{"name": "class", "doc": "C.", "dtype": "F64", "rank": 1, "shape": "[k]"}],
                  params=[{"name": "default", "value": "int", "doc": "D.", "default": 1, "keyword_only": False}])
    return manifest([e], functions=[_dotted_function()],
                    constants=[{"module": "m", "name": "NULL", "value": 1, "doc": "N."}])


def test_identifiers_of_the_tiny_manifest_pass_the_check():
    rows = cpp.identifiers(cpp.plan.build_plans(_tricky_manifest()))
    emitted = {r[3] for r in rows}
    assert {"Toy", "delete_", "default_", "Cls_registry", "NULL_"} <= emitted
    assert check_adapter_names.check_identifiers("cpp", rows) == []


def test_the_check_fails_an_illegal_or_colliding_row():
    bad = check_adapter_names.check_identifiers("cpp", [("class:Toy", "method", "delete", "delete")])
    assert bad and "cpp" in bad[0] and "delete" in bad[0] and "class:Toy" in bad[0]
    both = check_adapter_names.check_identifiers("cpp", [("namespace:mojolearn", "function", "a.b", "a_b"),
                                                         ("namespace:mojolearn", "function", "a_b", "a_b")])
    assert both and "collides" in both[0]


# lane thin8-g1: an estimator's check(X, *, method=None) admit method (Sequential / CausalLM) is offered on the class:
# the core routes it to the state's check; the shared rule still reads it as the top-level function
CHECK_METHOD = {"name": "check", "op": "TRANSFORM", "call": "admit", "inputs": [], "positional": ["X"], "query": 127,
                "params": [{"name": "method", "value": "str|None", "default": None, "keyword_only": True,
                            "stage": "call", "doc": "The method to check."}],
                "arrays": [{"name": "X", "role": "input", "dtypes": ["F32", "F64"], "rank": [1, 8],
                            "optional": False, "variadic": False}],
                "output": {"form": "result", "dtype": None, "shape": None, "role": "values"},
                "outputs": [{"name": "value", "kind": "data", "dtype": "U8", "shape": None, "role": "values",
                             "rank": [1, 1], "text": "json"}], "fit_output": None}


def test_an_estimators_check_is_its_own_admit_method():
    mp = cpp.plan.method_plan(CHECK_METHOD)
    assert cpp.plan.method_left_reason(mp) is not None
    assert cpp.cpp_method_reason(mp) is None


def test_label_sets_take_y_as_one_input_per_sample():
    """lane thin8-g1 (core8): MultiLabelBinarizer's y is the samples' label sets, sent as the array list (no flatten)."""
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}}
    xy = [{"name": "X", "shape": "[n,1]"}, {"name": "y", "dtype": "I32", "shape": "[m]", "class_codes": True,
                                            "labels": True}]
    text = header(estimator([fit(inputs=xy, **ragged), method("transform", op="TRANSFORM", inputs=xy, **ragged)]))
    assert "Toy &fit(const std::vector<Input> &y, const Keywords &keywords = Keywords())" in text
    assert "Outputs transform(const std::vector<Input> &y" in text
    assert text.count("call_label_sets(") == 2
    assert "const Input &X" not in text


def test_label_sets_read_from_the_plan_and_keep_the_core_words():
    # lane mlb-fix: the template reads the plan's `label_sets` (its one variadic array "y"), never "python_ragged";
    # fit_transform answers every output by name; the method's words keep the core's input bits (plan `core_inputs`,
    # the manifest's inputs the core's word is made from) where the plan gives them
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}}
    xy = [{"name": "X", "shape": "[n,1]"}, {"name": "y", "dtype": "I32", "shape": "[m]", "class_codes": True,
                                            "labels": True}]
    ft = method("fit_transform", op="FIT", inputs=xy, fit_output="TRANSFORM", **ragged)
    mp = cpp.plan.method_plan(ft)
    assert mp["label_sets"] and mp["inputs"] == []
    text = header(estimator([fit(inputs=xy, **ragged), ft]))
    assert "Outputs fit_transform(const std::vector<Input> &y, const Keywords &keywords = Keywords())" in text
    assert "return call_label_sets(detail::Method{MOJOLEARN_OP_FIT, MOJOLEARN_OP_TRANSFORM, " in text
    # (lane r8-cpp-rust: the word is the manifest's inputs_word, the core's, whatever the plan does with the inputs)
    assert cpp.inputs_mask(mp) == cpp.inputs_mask(ft) == ("MOJOLEARN_INPUT_X | MOJOLEARN_INPUT_Y | "
                                                          "MOJOLEARN_INPUT_Y_CODES | MOJOLEARN_INPUT_Y_LABELS")


def test_the_inputs_word_is_the_manifests_named_bit_by_bit():
    # lane r8-cpp-rust: round 8's 395 "generated words are not the core's" lines (Y_VECTOR 32768 and SPARSE 4096 the
    # template's own rule did not set): the word is read from the manifest, never rebuilt from the inputs
    m = fit(inputs=[{"name": "X", "shape": "[n,d]"}, {"name": "y", "dtype": "F32", "shape": "[n]"}],
            inputs_word=1 | 2 | 4096 | 32768)
    assert cpp.inputs_mask(m) == ("MOJOLEARN_INPUT_X | MOJOLEARN_INPUT_Y | MOJOLEARN_INPUT_SPARSE | "
                                  "MOJOLEARN_INPUT_Y_VECTOR")
    assert "MOJOLEARN_INPUT_SPARSE | MOJOLEARN_INPUT_Y_VECTOR" in header(estimator([m]))
    for bad in (None, -1, 1 << 20):
        try:
            cpp.inputs_mask(dict(m, inputs_word=bad))
        except cpp.Refused:
            continue
        raise AssertionError("inputs_word %r was taken" % (bad,))


# ---- lane left-cpp (2026-12-10): every method the C++ wrappers used to leave out gets its C++ form ----------------------

def _param(name, keyword_only=False, required=False, value="array|None"):
    return {"name": name, "value": value, "default": None, "keyword_only": keyword_only, "required": required,
            "doc": name + "."}


def test_keyword_only_data_inputs_follow_the_positional_order():
    # the meta-learners' fit(Y, T, *, X=None, sample_weight=None): the order names y and T only; X and sample_weight
    # are Python's keyword-only inputs, here optional Inputs after it (before: the fit was LEFT)
    inputs = [{"name": n, "shape": "[n,d]" if n == "X" else "[n]", "optional": True} for n in ("X", "y", "sample_weight")]
    m = fit(inputs=inputs, python_positional=["y", "T"], params=[_param("T", required=True)])
    m["positional"] = ["y", "T"]
    text = header(estimator([m]))
    assert ("Toy &fit(const Input &y = Input(), const Value &T = Value(), const Input &X = Input(), "
            "const Input &sample_weight = Input(), const Keywords &keywords = Keywords())") in text
    assert ', X, y, sample_weight, keywords, 0, {{"T", &T}})' in text
    assert "LEFT" not in text


def test_one_slot_per_name_of_the_positional_order():
    # ARIMA.forecast(steps, exog): before, exog was taken (and sent) twice and the Theta fit took a `Value y_`
    m = method("forecast", inputs=[{"name": "exog", "shape": "[n,k]", "optional": True}], form="result",
               outputs=[{"name": "mean", "kind": "array", "dtype": "F64", "shape": "[h]"}],
               python_positional=["steps", "exog"], params=[_param("steps", value="int")])
    m["positional"] = ["steps", "exog"]
    y = fit(inputs=[{"name": "y", "shape": "[n]"}], python_positional=["y", "X"])
    y["positional"] = ["y", "X"]
    text = header(estimator([y, m]))
    assert "forecast(const Value &steps = Value(), const Value &exog = Value(), const Keywords &keywords" in text
    assert '{{"steps", &steps}, {"exog", &exog}}' in text
    assert "exog_" not in text and "const Value &y_" not in text and "const Value &X_" not in text
    assert "Toy &fit(const Input &y, const Input & /* X: ignored, as Python ignores it */ = Input(), " \
           "const Keywords &keywords = Keywords())" in text


def test_unused_names_and_tuple_keywords_have_their_slots():
    # the forecasters' X_future (taken, never read) and the recurrent step's state = (h_0, c_0): before, both LEFT
    forecast = method("forecast", op="FIT", form="rows", inputs=[{"name": "y", "shape": "[n]"}], fit_output="PREDICT",
                      python_positional=["y", "h", "X", "X_future"], unused=["X", "X_future"],
                      params=[_param("h", value="int", required=True)])
    forecast["positional"] = ["y", "h", "X", "X_future"]
    step = method("step", form="result", outputs=[{"name": n, "kind": "data", "dtype": "F32"} for n in ("s", "h_n")],
                  python_positional=["state", "lengths"], python_tuple_keyword={"state": ["h_0", "c_0"]},
                  params=[_param("h_0", True), _param("c_0", True), _param("lengths")])
    step["positional"] = ["X", "state", "lengths"]
    text = header(estimator([fit(), forecast, step]))
    assert "const Input & /* X_future: ignored, as Python ignores it */ = Input()" in text
    assert ("Outputs step(const Input &X, const Value &h_0 = Value(), const Value &c_0 = Value(), "
            "const Value &lengths = Value(), const Keywords &keywords = Keywords())") in text
    assert '{{"h_0", &h_0}, {"c_0", &c_0}, {"lengths", &lengths}}' in text
    assert "LEFT" not in text


def test_complex_rows_are_read_in_the_cores_dtype():
    # RealSHT's C64 coefficients: AnyArray in the dtype the core answers (std::complex<float> through data<T>())
    call = method("__call__", op="TRANSFORM", protocol="call")
    call["output"]["dtype"] = "C64"
    text = header(estimator([fit(), call]))
    assert "AnyArray operator()(const Input &X, const Keywords &keywords = Keywords())" in text
    assert "LEFT" not in text


def test_core_names_the_runtime_once_held_are_offered_and_nothing_is_hidden():
    # audit left-cpp (orchestrator's decision): Sobol.reset, Program.save, ModelPlan.family, Session.std keep the
    # core's names; the runtime's own helpers are release / save_model / save_blob / member_family ..., so nothing is
    # hidden and no Model:: qualification is offered
    outs = [{"name": "n", "kind": "data", "dtype": "I64"}]
    reset = method("reset", inputs=[], form="result", outputs=outs)
    save = method("save", inputs=[], form="result", outputs=outs)
    std = method("std", inputs=[], form="result", outputs=outs)
    attrs = [{"name": "family", "doc": "F.", "dtype": "F64", "rank": 1, "shape": "[k]"}]
    text = header(estimator([fit(), reset, save, std], attrs, model_file=False, model_format=None))
    assert "Outputs reset(" in text and "Outputs save(" in text and "Outputs std(" in text
    assert "Matrix<T> family() { return attribute<T>(\"family\"); }" in text
    assert "void save_model(const std::string &path) = delete;" in text
    assert not any(q in text for q in ("Model::reset", "Model::save", "Model::family", "hides"))
    assert "LEFT" not in text
    for runtime in ("release", "member_family", "estimator_name", "runtime_vendor", "runtime_numeric_mode",
                    "save_model", "save_blob"):
        assert runtime in cpp.MODEL_MEMBERS
    for core in ("reset", "save", "load", "family", "estimator", "vendor_used", "numeric_mode_used"):
        assert core not in cpp.MODEL_MEMBERS


def test_a_core_name_meeting_a_runtime_model_member_fails_generation():
    # never hidden, never LEFT: generation stops, naming both sides (rename the runtime member)
    import pytest
    outs = [{"name": "n", "kind": "data", "dtype": "I64"}]
    for clash in (method("release", inputs=[], form="result", outputs=outs),
                  method("save_blob", inputs=[], form="result", outputs=outs)):
        with pytest.raises(cpp.NameClash, match="runtime Model's member %s" % clash["name"]):
            header(estimator([fit(), clash]))
    attrs = [{"name": "member_family", "doc": "F.", "dtype": "F64", "rank": 1, "shape": "[k]"}]
    with pytest.raises(cpp.NameClash, match="attribute member_family 'member_family' in class Toy meets the runtime Model's member member_family"):
        header(estimator([fit()], attrs))
    assert not issubclass(cpp.NameClash, cpp.Refused)


def test_a_python_name_two_core_methods_share_takes_the_core_name():
    # Conv2d.forward (arrays) and forward_tensor (Python's forward on a tape tensor id)
    outs = [{"name": "y", "kind": "data", "dtype": "F32"}]
    forward = method("forward", form="result", outputs=outs)
    tensor = method("forward_tensor", form="result", outputs=outs, python_name="forward")
    text = header(estimator([fit(), forward, tensor]))
    assert "Outputs forward(" in text and "Outputs forward_tensor(" in text
    assert "Python's forward for this form of its argument" in text
    assert "LEFT" not in text
    assert cpp.plan.build_plans(manifest([estimator([fit(), forward, tensor])]))["estimators"][0]["methods"][2][
        "public_taken"]


def test_contains_protocol_is_a_bool():
    m = method("contains", inputs=[], form="result", protocol="contains", call="admit",
               outputs=[{"name": "found", "kind": "int", "dtype": "I64"}],
               params=[_param("name", value="str", required=True)])
    m["positional"] = ["name"]
    text = header(estimator([fit(), m]))
    assert "bool contains(std::string name, const Keywords &keywords = Keywords())" in text
    assert '{{"name", &key_}}).words[0] != 0;' in text


def _admit_array(name, variadic=False, optional=False):
    return {"name": name, "dtypes": ["F32"], "variadic": variadic, "optional": optional}


def _named_block(name, arrays):
    """An admit method of a named array block, PLANNED as every method a template renders is (plan.method_plan states
    each word a template reads, `calls_functions` among them; a dict written here by hand had only the words of its
    day)."""
    return cpp.plan.method_plan(method(name, form="result", inputs=[], call="admit", query=1, arrays=arrays,
                                       arrays_named=True, outputs=[{"name": "self", "kind": "self"}]))


def test_named_block_sends_every_declared_array_under_its_core_name():
    # lane fix-cpp-args (2026-12-10): SplitConformalRegressor.fit(X_train, y_train, fit_params) sent only the
    # fit_params list; X_train / y_train were list arguments the body never read
    m = _named_block("fit", [_admit_array("X_train"), _admit_array("y_train"),
                             _admit_array("fit_params_arrays", variadic=True, optional=True)])
    text = "\n".join(cpp.admit_lines("Toy", m, "fit", "fit"))
    assert ("Toy &fit(const Input &X_train, const Input &y_train, const std::vector<std::pair<std::string, Input>> "
            "&fit_params_arrays, const Keywords &keywords = Keywords())") in text
    assert 'keys_.push_back("X_train");' in text and "arrays_.push_back(X_train);" in text
    assert 'keys_.push_back("y_train");' in text and "arrays_.push_back(y_train);" in text
    # the dict param's entries after the declared arrays, a key already given skipped (Python's _dict_of_block)
    assert text.index("arrays_.push_back(y_train);") < text.index("for (const auto &item : fit_params_arrays)")
    assert "std::find(keys_.begin(), keys_.end(), item.first) != keys_.end()) continue;" in text
    assert cpp.unused_parameters("struct Toy {\n" + text + "\n};") == []


def test_named_block_optional_arrays_send_only_what_is_given():
    # MoEBlock.set_weights: router, gate_up_proj, down_proj, any of them (Python's attribute setters send one)
    m = _named_block("set_weights", [_admit_array(n, optional=True) for n in ("router", "gate_up_proj", "down_proj")])
    text = "\n".join(cpp.admit_lines("Toy", m, "set_weights", "set_weights"))
    assert ("Toy &set_weights(const Input &router = Input(), const Input &gate_up_proj = Input(), "
            "const Input &down_proj = Input(), const Keywords &keywords = Keywords())") in text
    for n in ("router", "gate_up_proj", "down_proj"):
        assert "        if (%s.present()) {\n            keys_.push_back(\"%s\");\n            arrays_.push_back(%s);" % (
            n, n, n) in text
    assert cpp.unused_parameters("struct Toy {\n" + text + "\n};") == []


def test_named_block_of_one_list_is_unchanged():
    m = _named_block("load_state_dict", [_admit_array("weights", variadic=True)])
    text = "\n".join(cpp.admit_lines("Toy", m, "load_state_dict", "load_state_dict"))
    assert "for (const auto &item : weights) {\n            keys_.push_back(item.first);" in text
    assert "std::find" not in text


def test_a_named_parameter_the_body_never_reads_fails_generation():
    import pytest

    dropped = "\n".join([
        "class Toy : public Model {",
        "    /// fit: X_train is taken; the \"X_train\" key alone is not a use",
        "    Toy &fit(const std::vector<std::pair<std::string, Input>> &X_train, "
        "const std::vector<std::pair<std::string, Input>> &fit_params_arrays, const Keywords &keywords = Keywords()) {",
        "        std::vector<std::string> keys_{\"X_train\"};  // X_train",
        "        for (const auto &item : fit_params_arrays) {",
        "            keys_.push_back(item.first);",
        "        }",
        "        call_admit(method_, keys_, keywords);",
        "        return *this;",
        "    }",
        "    Outputs predict(const Input &X, const Input & /* y: ignored, as Python ignores it */ = Input(), "
        "const Keywords &keywords = Keywords()) { return call(X, keywords); }  ///< Python's predict",
        "    explicit Toy(const Params &params = Params()) : Model(\"Toy\", {{\"a\", 1}}, params.pack()) {}",
        "    template <class T = float> Matrix<T> operator()(const Input &X, const Keywords &keywords = Keywords()) "
        "{ return rows<T>(X, keywords); }",
        "    void save_model(const std::string &path) = delete;",
        "};"])
    assert cpp.unused_parameters(dropped) == [(3, "fit", "X_train")]
    with pytest.raises(cpp.UnusedParameter, match=r"line 3 fit\(\.\.\. X_train \.\.\.\)"):
        cpp.no_unused_parameters("estimators.hpp", dropped)
    assert not issubclass(cpp.UnusedParameter, cpp.Refused)
    used = dropped.replace("call_admit(method_, keys_, keywords);", "call_admit(method_, X_train, keys_, keywords);")
    assert cpp.no_unused_parameters("estimators.hpp", used) == used
    # (audit fix-cpp-args: a head the scan cannot read fails, never passes unread)
    for unread in ("inline int split(int a,\n    int b) {\n    return a + b;\n}",
                   "inline int split(int a, int b)\n{\n    return a + b;\n}"):
        with pytest.raises(cpp.UnusedParameter, match="one-line heads only"):
            cpp.unused_parameters(unread)


def test_every_named_call_of_the_runtime_sends_the_keyword_arrays():
    """Audit of lane behind-c-a: the C++ runtime DROPPED a caller's keyword arrays (Keywords::array) in call_list,
    list_into, call_pair, call_names and (before lane behind-c-a) invoke: each passed an empty array block while its
    generated method named the arrays (the unused-parameter check above sees `keywords` used and cannot catch it). Every
    mojolearn_member_call_named of the hand-written runtime passes the block of the one builder, detail::ArrayBlock;
    call_admit's form (an admit method's declared arrays, then the caller's keyword arrays) is the one other form.
    Audit adopt-go-cpp: the runtime makes ONE mojolearn_member_call_named (Model::call_named, which passes the block it
    is given); so every caller of call_named passes `block`, built just before by detail::ArrayBlock from `keywords`."""
    text = (ROOT / "cpp" / "include" / "mojolearn" / "mojolearn.hpp").read_text()
    calls = text.split("mojolearn_member_call_named(")[1:]
    assert len(calls) == 1, "the runtime makes ONE mojolearn_member_call_named (Model::call_named)"
    args = " ".join(calls[0][:1200].split())  # (the arguments as one line: a call wraps anywhere)
    assert "block.size(), block.keys(), block.ptrs()" in args, args[:300]
    assert "const detail::ArrayBlock &block" in text
    sites = re.split(r"(?<![\w:])call_named\(", text)[1:]
    callers = [s for s in sites if not s.lstrip().startswith("std::int64_t op")]  # (the definition's head)
    assert len(callers) >= 8
    for i, rest in enumerate(callers):
        args = " ".join(rest[:600].split())
        assert ", kw, block," in args, "call_named call %d passes no detail::ArrayBlock: %s" % (i, args[:200])
    # every block of a caller is the one builder's, from the caller's keywords
    builds = re.findall(r"detail::ArrayBlock block\(([^)]*)\)", text)
    assert len(builds) >= len(callers), builds
    for b in builds:
        assert b.split(",")[-1].strip() == "keywords", "an ArrayBlock built without the caller's keywords: %s" % b


def _listed(varargs=True, sequence=False):
    """Lane w664a: a class whose first parameter is an estimator list (Sequential's layers): with the class-level
    "varargs" (and, `sequence`, "sequence_of" over its method `layers`, of no input), or without it (Pipeline's,
    VotingClassifier's form: the same first list, no "varargs")."""
    methods = [fit(), method("predict")]
    kw = {"varargs": "layers"} if varargs else {}
    if sequence:
        methods.append(method("layers", inputs=[], outputs=[
            {"name": "X", "kind": "array", "dtype": "F64", "shape": "[n,d]"},
            {"name": "y", "kind": "array", "dtype": "I64", "shape": "[n]"}]))
        kw["sequence_of"] = "layers"
    return estimator(methods, params=[{"name": "layers", "value": "estimator_list|None", "default": None, "doc": "L.",
                                       "keyword_only": False}], **kw)


def test_a_varargs_class_takes_its_items_as_the_constructors_arguments():
    """Lane w664a (lane w664's varargs_constructors): the class-level "varargs" gives the initializer-list and the
    variadic constructors, both the plain constructor's one C call (detail::with_items sets the list field); a class
    without it (the same first list, Pipeline's form) gets exactly its old text: the two new lines are the only
    difference."""
    with_ = header(_listed())
    assert ('explicit Toy(std::initializer_list<Nested> items, Params params = Params()) : Model("Toy", '
            'detail::with_items(params, params.layers, items, "Toy", "layers").pack())') in with_
    assert ("template <class First, class... Rest, std::enable_if_t<detail::varargs_items_v<Toy, First, Rest...>, "
            "int> = 0>") in with_
    assert "explicit Toy(const First &first, const Rest &...rest) : Toy({Nested(first), Nested(rest)...})" in with_
    without = header(_listed(varargs=False))
    assert "std::initializer_list<Nested> items" not in without and "detail::varargs_items_v" not in without
    assert [x for x in with_.splitlines() if "std::initializer_list<Nested> items" not in x
            and "detail::varargs_items_v" not in x] == without.splitlines()


def test_sequence_of_gives_size_and_at_over_the_methods_answer():
    """Lane w664a: the manifest's "sequence_of" (Sequential.layers) gives Python's len(model) / model[i] as C++'s
    protocol idiom, size() and at(i), each one call of that method; no "sequence_of": no such member."""
    text = header(_listed(sequence=True))
    assert "std::int64_t size() { return static_cast<std::int64_t>(layers().size()); }" in text
    assert "NestedValue at(std::int64_t i) { return layers().take_nested(std::to_string(i)); }" in text
    plain = header(dict(_listed(sequence=True), sequence_of=None))
    assert "Outputs layers(" in plain and "NestedValue at(std::int64_t i)" not in plain


def test_another_operation_returning_the_model_returns_it():
    # lane w620c (a parity defect: C++ left out every method of another operation that returns the model, Python's
    # `return self`, 141 header lines): its one call_result, then the model
    m = method("partial_reset", op="TRANSFORM", form="self", query=0)
    assert cpp.method_form(estimator([fit(), m]), m) == ("self_call", None)
    text = header(estimator([fit(), m]))
    assert "Toy &partial_reset(" in text and "(void)call_result(" in text and "return *this;" in text


def test_a_required_in_place_array_is_the_callers_own():
    # lane w620c (a parity defect: clip_grad_norm_ was left out of C++, "the C++ runtime passes arrays read-only"):
    # a required in-place array is offered, the caller's own array written by the core; an optional one (an out=) is
    # still not taken (the answer comes back)
    assert cpp.function_reason({"arrays": [{"name": "grads", "inplace": True}]}) is None
    assert cpp.function_reason({"arrays": [{"name": "out", "inplace": True, "optional": True}]}) is None


def test_result_attribute_is_one_attribute_result_read():
    # lane w646 (method parity): a RESULT attribute (a search's cv_results_, a meta-estimator's estimator_) is offered as
    # ONE Model::attribute_result read (Outputs, its fields by name, the fitted models it holds taken by take_models),
    # as Go's Model.AttributeResult; it was LEFT ("no C++ reader of its fields here yet"). A RESULT attribute that is
    # also "state" keeps the state form (new models the caller owns).
    attrs = [{"name": "cv_results_", "result": True, "dtype": "F64", "shape": "scalar", "rank": 0, "doc": "C."},
             {"name": "best_estimator_", "result": True, "state": True, "dtype": "I64", "doc": "B."},
             # (lane w646b audit: an existing form beside the new one keeps its exact text)
             {"name": "block_", "dtype_from_block": True, "doc": "B."}]
    text = header(estimator([fit()], attrs))
    assert 'Outputs::Entry block_() { return stored_attribute("block_"); }' in text
    assert 'Outputs cv_results_() { return attribute_result("cv_results_"); }' in text
    assert 'std::vector<Estimator> best_estimator_() { return estimators_attribute("best_estimator_"); }' in text
    assert "no C++ reader of its fields" not in text


def test_estimator_dtype_and_byte_string_attributes_are_offered():
    # lane w660 (method parity, docs/plans/method_parity_2026-12-23.tsv row 36; were LEFT "dtype ESTIMATOR has no C++
    # element type" and "a list of byte strings split by a lengths block the manifest names no reader of"): an
    # ESTIMATOR attribute of rank 0 is its one model (Model::estimator_attribute, Go's attributeEstimator), a ragged
    # byte-string list one byte vector per item (Model::byte_items_attribute, Go's attributeByteItems). Existing forms
    # beside them keep their exact text: a state attribute, a plain U8 bytes attribute, a float matrix.
    attrs = [{"name": "lr_schedule", "shape": "scalar", "rank": 0, "dtype": "ESTIMATOR", "doc": "S."},
             {"name": "tokens", "shape": "[n]", "rank": 1, "dtype": "U8", "doc": "T.", "ragged_lengths": True},
             {"name": "best_estimator_", "result": True, "state": True, "dtype": "I64", "doc": "B."},
             {"name": "coef_", "shape": "[d]", "rank": 1, "dtype": "F32", "doc": "C."}]
    text = header(estimator([fit()], attrs))
    assert 'std::optional<Estimator> lr_schedule() { return estimator_attribute("lr_schedule"); }' in text
    assert 'std::vector<std::vector<std::uint8_t>> tokens() { return byte_items_attribute("tokens"); }' in text
    assert 'std::vector<Estimator> best_estimator_() { return estimators_attribute("best_estimator_"); }' in text
    assert "has no C++ element type" not in text and "names no reader of" not in text
    runtime = (ROOT / "cpp" / "include" / "mojolearn" / "mojolearn.hpp").read_text(encoding="utf-8")
    assert "inline std::optional<Estimator> Model::estimator_attribute(const char *name) {" in runtime
    assert "std::vector<std::vector<std::uint8_t>> byte_items_attribute(const char *name) {" in runtime


def test_weighted_rows_method_takes_the_result_form():
    # lane w646b (method parity; was LEFT "takes sample_weight for a rows output (mojolearn_member_call reads weights
    # for SCORE only)", AdaBoost's staged_score): the call that carries the weights is mojolearn_member_call_named,
    # Model::call_result; an unweighted rows method keeps its sized rows form
    inputs = [{"name": "X", "shape": "[n,d]"}, {"name": "y", "shape": "[n]"},
              {"name": "sample_weight", "shape": "[n]", "optional": True}]
    staged = method("staged_score", inputs=inputs, query=46)
    assert cpp.method_form(estimator([fit()]), staged) == ("result", None)
    assert cpp.method_form(estimator([fit()]), method("predict")) == ("rows", None)
    text = header(estimator([fit(), staged]))
    assert "sample_weight for a rows output" not in text
