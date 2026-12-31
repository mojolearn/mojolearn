# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the R template (tools/ops/adapter_templates/r_template.py) for the manifest keys of lane W2-GEN
(capi/mojolearn_api.json ABI 11): a tiny manifest dict per capability, the template's render or helpers called, the
generated text checked for its form. No R, no build, no core.

    python3 -m pytest -q tools/tests/test_gen_template_r.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "ops"))
from copyright_line import with_copyright  # noqa: E402
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import r_template  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402


def method(name, inputs=("X:F32[n,d]",), form="rows", op="PREDICT", outputs=None, **kw):
    ins = []
    for s in inputs:
        n, _, shape = s.partition(":")
        ins.append({"name": n, "shape": shape[shape.find("["):] if "[" in shape else ""})
    m = {"name": name, "op": op, "inputs": ins, "params": [],
         "output": {"form": form, "dtype": "F32", "shape": "[n]", "role": "values"},
         "outputs": outputs if outputs is not None else [{"name": name, "kind": "rows"}]}
    m.update(kw)
    return m


def fit(**kw):
    return method("fit", ("X:F32[n,d]", "y:F32[n]"), form="self", op="FIT", outputs=[], **kw)


def estimator(name="Est", methods=None, params=None, attributes=None, **kw):
    e = {"name": name, "doc": "An estimator.", "role": "regressor", "family": "LINEAR", "routed": True,
         "devices": ["cpu"], "modes": ["identical"],
         "params": params or [{"name": "alpha", "doc": "A number.", "value": "float", "default": 1.0,
                               "keyword_only": False}],
         "methods": methods if methods is not None else [fit(), method("predict")],
         "attributes": attributes or [{"name": "coef_", "shape": "[d]"}]}
    e.update(kw)
    return e


def manifest(estimators, functions=None, **kw):
    m = {"schema_hash": 7, "abi_version": 11, "package_version": "0.9.2",
         "value_kinds": {"None": 0, "int": 1, "float": 2, "bool": 3, "str": 4, "array": 6, "integers": 11,
                         "texts": 12, "datetimes": 13, "callable": 14},
         "value_flags": {"lent": 256}, "inputs": {"y": 1}, "outputs": {"rows": 0, "result": 3}, "roles": {"values": 0},
         "classes_labels": -1, "estimators": estimators, "functions": functions or [], "constants": []}
    m.update(kw)
    return manifest_facts.with_facts(m)  # the core's facts every render requires (plan.MANIFEST_FACTS)


def render(man, conformance=None, function_conformance=None):
    conf = conformance or {"schema_hash": 7, "fixture": {"rows": 1, "cols": 1, "x": [0.0], "y": [0.0],
                                                         "y_codes": [0]}, "estimators": []}
    return r_template.render(man, conf, function_conformance)


def generated(man):
    return render(man)["r/mojolearn/R/estimators_generated.R"]


def test_abi_lent_and_version_words():
    text = generated(manifest([estimator()]))
    assert ".ml_abi_version <- 11L" in text
    assert ".ml_value_flags <- c(lent = 256L)" in text
    assert '.ml_package_version <- "0.9.2"' in text
    # an older manifest: no flag, nothing lent
    old = manifest([estimator()])
    del old["value_flags"]
    assert ".ml_value_flags <- c(lent = 0L)" in generated(old)


def test_result_form_several_outputs_in_order():
    kn = method("kneighbors", outputs=[{"name": "distances", "kind": "rows"},
                                       {"name": "indices", "kind": "rows", "positions": True}])
    text = generated(manifest([estimator(methods=[fit(), kn])]))
    # (lane thin8-g2: no `outputs` order: the core keeps a RESULT's fields in the output order)
    assert 'call = "result"' in text and 'outputs = c("distances", "indices")' not in text
    # thin6-g2: no estimator positions list (the core writes positions in R's base, "none" -1; nothing is mapped)
    assert 'positions = c("indices")' not in text


def test_x_less_rows_is_result_and_names_form():
    sample = method("sample", inputs=(), params=[{"name": "n_samples", "value": "int"}])
    names = method("get_feature_names_out", inputs=(), op="NAMES", form="result",
                   params=[{"name": "input_features", "value": "texts|None"}])
    text = generated(manifest([estimator(methods=[fit(), sample, names])]))
    assert 'sample = list(output = "rows"' in text and 'call = "result"' in text
    assert 'call = "names"' in text


def test_fit_without_x_keeps_fit_path():
    # a label transformer's fit_transform(y): one rows output sized by y's rows, not a RESULT
    ft = method("fit_transform", inputs=("y:F32[n]",), op="FIT")
    assert r_template.r_call(ft) is None
    two = method("fit_transform", op="FIT", outputs=[{"name": "a", "kind": "rows"}, {"name": "b", "kind": "rows"}])
    assert r_template.r_call(two) == "result"


def test_positions_params_and_keyword_inputs():
    m = method("predict", inputs=("X:F32[n,d]", "exog:F32[n,e]"),
               params=[{"name": "node", "value": "int", "positions": True}])
    data = r_template.method_data(m)
    # (lane adopt-r-matlab, core-forms B5: keyword values go untyped; no value-type table is generated)
    assert 'exog = "array"' not in data
    assert 'position_params = c("node")' in data
    assert r_template.r_method_reason(m) is None
    # (2026-12-16) a parameter or array marked positions says on its man page that R counts it from 1; others do not
    e = {"devices": ["cpu"], "modes": ["identical"]}
    root = {"name": "root", "doc": "The root.", "positions": True}
    assert "counted from 1 as R counts" in r_template.param_doc(e, root)
    assert "counted from 1" not in r_template.param_doc(e, {"name": "alpha", "doc": "The penalty."})
    assert r_template.position_doc({"name": "permutation", "positions": True}) == r_template.POSITION_DOC
    # (2026-12-16) a function's doc line names what it takes and answers from 1 (spatial_autocorr's genes, in and
    # out); a hidden output and an unmarked one are not named; a function with none says nothing
    f = {"arrays": [{"name": "X"}, {"name": "genes", "positions": True}], "params": [{"name": "mode"}],
         "outputs": [{"name": "genes", "positions": True}, {"name": "I"}, {"name": "_at", "positions": True,
                                                                          "hidden": True}]}
    said = r_template.function_positions_doc(f)
    assert said == (" Positions count from 1 as R counts (given: genes; answered: genes); 0 and negative positions"
                    " are refused."), said
    assert r_template.function_positions_doc({"arrays": [], "params": [], "outputs": [{"name": "I"}]}) == ""
    # an estimator's page names its marked attributes, method arrays and outputs once each
    e = {"attributes": [{"name": "best_index_", "positions": True}, {"name": "coef_"}],
         "methods": [{"name": "get_normalized_expression", "arrays": [{"name": "gene_list", "positions": True}],
                      "outputs": [{"name": "values"}]},
                     {"name": "apply", "positions": True, "output": "I32[n,k]"}]}
    assert r_template.estimator_positions_doc(e) == " Positions count from 1 as R counts: best_index_, gene_list, apply."
    assert r_template.estimator_positions_doc({"attributes": [{"name": "coef_"}], "methods": []}) == ""


def test_none_compose_model_file_and_public_names():
    attrs = [{"name": "coef_", "shape": "[d]"}, {"name": "best_", "none": True},
             {"name": "monitor_", "compose": {"class": "Monitor", "fields": {"n_iter": "n_iter_"},
                                             "params": {"tol": "tol"}}}]
    run = fit(python_name="run", python_positional=["rng_key"])
    e = estimator(methods=[run, method("predict")], attributes=attrs, model_file=False)
    text = generated(manifest([e]))
    # an always-None attribute is the core's presented form (ABI 14 attribute_form), not a table entry
    assert "nones = " not in text
    assert 'composes = list("monitor_" = list(fields = c("n_iter" = "n_iter_"), params = c("tol" = "tol")))' in text
    assert "model_file = " not in text  # thin6-g2: the core refuses a model file of the class, in its words
    assert 'public = c("run" = "fit")' in text
    # the fit under its public name fits; its positional keyword is given by name
    assert "run.mojolearn_model <- function(.model, X = NULL, y = NULL, sample_weight = NULL, ...) {" in text
    assert ".ml_fitted(.ml_fit(.model, method, X, y, sample_weight, ...), method)" in text
    assert "# LEFT: Est.run: Python's positional keywords (rng_key) are given by name in R" in text


def test_result_object_nested_and_call_protocol():
    stl_fit = fit(result_object={"class": "DecomposeResult", "attributes": ["observed", "trend"]})
    nested = method("summary", inputs=(), form="result", nested_result="__")
    call = method("__call__", form="result", protocol="call")
    files = render(manifest([estimator(methods=[stl_fit, nested, call])]))
    text = files["r/mojolearn/R/estimators_generated.R"]
    assert 'result_object = c("observed", "trend"), result_class = "DecomposeResult"' in text
    # (lane adapters-thin K6: no "nested" mark: the core answers a nested_result RESULT with dotted names)
    assert "nested = TRUE" not in text
    assert '`$.mojolearn_est` <- function(x, name) .ml_dollar(x, name, "__call__")' in text
    assert 'S3method("$", mojolearn_est)' in files["r/mojolearn/NAMESPACE"]


def test_construct_input_data_and_kwargs():
    e = estimator(name="WaveletPacket", construct_input="data", kwargs=True,
                  params=[{"name": "wavelet", "doc": "A name.", "value": "str", "default": "db1",
                           "keyword_only": False}])
    text = generated(manifest([e]))
    assert 'wavelet_packet <- function(data, wavelet = "db1", ...) {' in text
    # ABI 14 (row 28): the data in the one-call construction (mojolearn_estimator_new_with_block)
    # (adapters-cost round 2: only a value the caller gave is sent; the formal still shows the default)
    assert ".ml_construct(\"WaveletPacket\", c(list(wavelet = wavelet)[c(!missing(wavelet))], .ml_extra(" in text
    assert ", x = data)" in text
    assert ".ml_construct_data" not in text


def test_function_lists_positions_out_and_part_of():
    f = {"path": "signal.stack", "module": "signal", "name": "stack", "doc": "Stacks.",
         "signature": [{"name": "arrays", "array": True, "keyword_only": False},
                       {"name": "out", "array": False, "keyword_only": True}],
         "arrays": [{"name": "arrays", "dtypes": ["F64", "BF16"], "optional": False, "list": True, "named": True},
                    {"name": "lengths", "dtypes": ["I64"], "optional": False, "part_of": "arrays"}],
         "params": [{"name": "out", "doc": "Out.", "value": "array|None", "default": None, "dst_of": "stacked"},
                    {"name": "axis", "doc": "Axis.", "value": "int", "default": 0, "positions": True}],
         "outputs": [{"name": "stacked", "kind": "array"}, {"name": "order", "kind": "array", "positions": True}]}
    f["signature"].append({"name": "axis", "array": False, "keyword_only": True})
    text = generated(manifest([estimator()], functions=[f]))
    assert 'lists = c("arrays"), named = c("arrays")' in text
    # (2026-12-14: no `positions` list of a function's outputs: its one reader, the conformance helper, went with the R
    # adapter's replay of the conformance cases; the core writes positions in R's base and nothing maps them)
    assert 'positions = c("order")' not in text and 'position_params = c("axis")' in text
    assert "LEFT: out= (out)" in text and "LEFT: a C-only part of arrays" in text and "LEFT: BF16" in text
    assert "signal$stack <- function(arrays, ..., axis = 0)" in text


def test_arrays_the_core_writes_are_named_and_out_is_left():
    """Lane w682b: a function's arrays the core writes (the manifest's "inplace") are named in its row (R/model.R
    `.ml_fresh_arrays` lends a fresh buffer for each: "overwrite" zeroed, any other one copy, returned by name); an
    optional in-place out= is no R argument (LEFT, the output returned); a function the core writes nothing of has no
    such field."""
    f = {"path": "nn.fill_", "module": "nn", "name": "fill_", "doc": "Fills.",
         "signature": [{"name": "tensor", "array": True, "keyword_only": False},
                       {"name": "out", "array": True, "keyword_only": False}],
         "arrays": [{"name": "tensor", "dtypes": ["F32"], "optional": False, "inplace": True, "overwrite": True},
                    {"name": "out", "dtypes": ["F32"], "optional": True, "inplace": True}],
         "params": [], "outputs": [{"name": "result", "kind": "data"}]}
    g = {"path": "nn.clip_", "module": "nn", "name": "clip_", "doc": "Clips.",
         "signature": [{"name": "grads", "array": True, "keyword_only": False}],
         "arrays": [{"name": "grads", "dtypes": ["F32"], "optional": False, "list": True, "inplace": True}],
         "params": [], "outputs": [{"name": "total_norm", "kind": "data"}]}
    text = generated(manifest([estimator()], functions=[f, g]))
    assert '"nn.fill_" = list(arrays = c("tensor"), outputs = c(result = "data"), inplace = c("tensor"), ' \
           'overwrite = c("tensor"))' in text
    assert 'lists = c("grads"), inplace = c("grads"))' in text
    assert "nn$fill_ <- function(tensor, ...)" in text
    assert "LEFT: out= (an array written in place)" in text
    assert text.count("inplace = c(") == 2


def test_positions_are_r_integers_by_name_pairs_and_function_mark():
    # (core/schema/int_ranges/int_ranges.json "r_int32", decided 2026-12-16: a position is R's integer; R only)
    text = generated(manifest([estimator()]))
    line = next(s for s in text.splitlines() if s.startswith(".ml_int32_names <- c("))
    for name in r_template.R_POSITION_NAMES:
        assert '"%s"' % name in line, name
    assert '"indices"' in line and line.count('"indices"') == 1
    # a splitter's split: both pair sides int64 positions -> `pairs`; a side not marked -> none
    side = {"kind": "data", "dtype": "I64", "role": "values", "positions": True}
    split = method("split", form="result", pairs=["train", "test"],
                   outputs=[dict(side, name="train"), {"name": "train_ends", "kind": "data", "dtype": "I64"},
                            dict(side, name="test"), {"name": "test_ends", "kind": "data", "dtype": "I64"}])
    assert 'pairs = c("train", "test")' in r_template.method_data(split)
    unmarked = method("split", form="result", pairs=["train", "test"],
                      outputs=[{"name": "train", "kind": "data", "dtype": "I64"},
                               {"name": "test", "kind": "data", "dtype": "I64"}])
    assert "pairs = " not in r_template.method_data(unmarked)
    assert "position_outputs = " not in r_template.method_data(split)  # (the pair sides: `pairs` covers them)
    # a method's int64 position output under a name that is not always one (RandomStream.permutation's "values")
    perm = method("permutation", inputs=(), form="result", outputs=[dict(side, name="values")])
    assert 'position_outputs = c("values")' in r_template.method_data(perm)
    # (lane w680, T11) the same output declared "entry" (int64 positions of an int x, an array x's own entries):
    # still R's position output (r_template.py `r_position_outputs` takes "I64" and "entry")
    entry = method("permutation", inputs=(), form="result", outputs=[dict(side, name="values", dtype="entry")])
    assert 'position_outputs = c("values")' in r_template.method_data(entry)
    plain = method("choice", inputs=(), form="result",
                   outputs=[{"name": "values", "kind": "data", "dtype": "entry", "role": "values"}])
    assert "position_outputs = " not in r_template.method_data(plain)
    # a function's int64 position outputs whose name is not on R's list -> `position_outputs`
    f = {"path": "model_selection.default_folds", "module": "model_selection", "name": "default_folds", "doc": "Folds.",
         "signature": [{"name": "y", "array": True, "keyword_only": False}],
         "arrays": [{"name": "y", "dtypes": ["F64"], "optional": False}], "params": [],
         "outputs": [{"name": "train", "kind": "data", "dtype": "I64", "positions": True},
                     {"name": "indices", "kind": "data", "dtype": "I64", "positions": True},
                     {"name": "train_ends", "kind": "data", "dtype": "I64"}]}
    text = generated(manifest([estimator()], functions=[f]))
    assert 'position_outputs = c("train")' in text


def test_no_generated_conformance_helpers():
    # lane adapters-thin (Layer 3): no case helper is generated (2026-12-14: the R adapter replays no conformance case;
    # its test is the forms test over the stub library, tests/stub_forms.R)
    files = render(manifest([estimator()]))
    assert not any("conformance_generated" in name for name in files)
    assert not hasattr(r_template, "conformance_r") and not hasattr(r_template, "function_conformance_r")


def test_never_raises_on_sparse_manifest():
    # estimators and methods with few keys: every helper reads with defaults
    bare = {"name": "Bare", "doc": "", "role": "spec", "params": [], "methods": [], "attributes": [], "devices": [],
            "modes": []}
    files = render(manifest([bare]))
    assert "bare <- function() {" in files["r/mojolearn/R/estimators_generated.R"]


def test_x_form_data():
    """lane thin5-g2 (thin4-core D1 a, plan.X_FORM_KEYS): a method stating an x form is written `xform = TRUE` (R/model.R
    `.ml_apply` sends no steps word and the glue presents the answer in X's terms, `ml_x_terms_dst`); any other method,
    and a method without X, writes nothing. Lane behind-c-b (E2): every form is asked of mojolearn_member_call_form with
    the call's own arguments (`ml_call_form`); the flag no longer chooses the ask."""
    for key in ("x_vector_row", "x_vector_column", "x_any_rank", "x_lead_rows"):
        assert ", xform = TRUE" in r_template.method_data(method("pdf", **{key: True})), key
    assert "xform" not in r_template.method_data(method("pdf"))
    assert "xform" not in r_template.method_data(method("sample", inputs=(), x_any_rank=True))
    glue = (ROOT / "r" / "mojolearn" / "src" / "mojolearn_glue.c").read_text()
    assert "mojolearn_member_call_form(h->family, h->state, op, flags, xv, rows, cols, x_dtype, yv, ny," in glue
    assert "mojolearn_member_output_form" not in glue
    assert "int to_dst = xform ? ml_x_terms_dst(form) : !ML_RESULT_FORMED(form[7]);" in glue
    # wave 32 (0f95ae93f6): the glue presents every described X in X's terms, so `xform` no longer reaches it (R/model.R
    # keeps spec$xform for the steps word only): ml_call takes 7 arguments, the xform argument gone
    # lane w711a (d8fabe9f8a): a data frame goes as its own columns (MOJOLEARN_X_TABLE; as.matrix deleted), the core reads
    # one of numbers as that matrix, so its answer is in X's terms too, in both entries (ml_call, ml_call_named); a table
    # with text columns has words 8 .. 16 of its form equal to its plain rank and extents (capi "FORM OF THE COMING CALL")
    assert glue.count("int xform = in.x != NULL && (in.x_dtype & (MOJOLEARN_LAYOUT_STRIDED | MOJOLEARN_X_TABLE)) != 0;") == 2
    assert glue.count("int xform =") == 2
    assert "xform_" not in glue
    assert '{"ml_call", (DL_FUNC)&ml_call, 7}' in (ROOT / "r" / "mojolearn" / "src" / "init.c").read_text()


def test_x_table_data_and_man_page():
    """lane forms-c (plan TABLE_FORM): the man page of an estimator whose family reads text columns (text_x: GBDT)
    names the table; another estimator's does not. Lane del-g2 (core12): no method data carries `x_table` (the core
    refuses a table X for a method that takes an array)."""
    assert "x_table" not in r_template.method_data(method("predict"))
    assert "x_table" not in r_template.method_data(method("sample", inputs=()))
    assert "x_table" not in r_template.method_data(method("embed", x_dtype="given"))
    pages = render(manifest([estimator(name="Gb", family="GBDT"), estimator(name="Lin")]))
    man = {k: v for k, v in pages.items() if "/man/" in k}
    assert any("cat_features" in v and "estimator Gb " in v for v in man.values())
    assert not any("cat_features" in v and "estimator Lin " in v for v in man.values())


def test_only_given_values_are_sent():
    """adapters-cost round 2: a constructor shows its defaults in its formals but sends only what the caller gave."""
    e = estimator(name="Scaler", params=[{"name": "copy", "doc": "Copy.", "value": "bool", "default": True,
                                          "keyword_only": False}])
    text = generated(manifest([e]))
    assert "scaler <- function(copy = TRUE) {" in text
    assert "list(copy = copy)[c(!missing(copy))]" in text


# ---- lane adapter-names: THE R NAME RULE (adapter_templates/names.py through r_template.r_ident)


def test_reserved_method_seed_repeat():
    """The seed: Tensor's Python method `repeat` (an R reserved word) was written bare as a methods-table key and as a
    generic (`repeat <- function(...)`: R cannot parse it). The key keeps the core's name, quoted; the generic is
    `repeat_model` (the template's `_model` convention), its S3 method and export follow, its docs name the core name,
    and the call still hands the core "repeat"."""
    e = estimator(name="Tensor", methods=[fit(), method("repeat")])
    files = render(manifest([e]))
    text = files["r/mojolearn/R/estimators_generated.R"]
    assert '"repeat" = list(output = ' in text
    assert "\n    methods = list(" in text and " repeat = list(" not in text
    assert 'repeat_model <- function(.model, ...) UseMethod("repeat_model")' in text
    assert 'repeat_model.mojolearn_model <- function(.model, ...) .ml_apply_any(.model, "repeat", ...)' in text
    assert "\nrepeat <- function" not in text
    assert "Its core name is `repeat`." in text
    ns = files["r/mojolearn/NAMESPACE"]
    assert "export(repeat_model)" in ns and "S3method(repeat_model, mojolearn_model)" in ns
    assert "export(repeat)" not in ns
    page = files["r/mojolearn/man/repeat_model.Rd"]
    assert "Its core name is `repeat`." in page


def test_reserved_formal_back_quoted_and_function_renamed():
    """A formal named by a reserved word keeps the caller's name, back-quoted (f(`in` = 1)); a FUNCTION named by one
    is renamed "_" (never a back-quoted definition) and its doc names the core name."""
    f = {"path": "repeat", "module": "", "name": "repeat", "doc": "Repeats.",
         "signature": [{"name": "x", "array": True, "keyword_only": False},
                       {"name": "in", "array": False, "keyword_only": True}],
         "arrays": [{"name": "x", "dtypes": ["F64"], "optional": False}],
         "params": [{"name": "in", "doc": "In.", "value": "int", "default": 1}],
         "outputs": [{"name": "y", "kind": "array"}]}
    files = render(manifest([estimator()], functions=[f]))
    text = files["r/mojolearn/R/estimators_generated.R"]
    assert "repeat_ <- function(x, ..., `in` = 1)" in text
    assert "list(`in` = `in`)[c(!missing(`in`))]" in text
    assert "Its core name is `repeat`." in text
    # (lane adopt-r-matlab, core-forms B5: no "values" table; the function's entry names its arrays and outputs)
    assert '"repeat" = list(arrays = c("x"), outputs = c(y = "array")' in text
    assert 'values = c("in"' not in text
    assert "export(repeat_)" in files["r/mojolearn/NAMESPACE"]
    assert r_template.r_sym("in") == "`in`" and r_template.r_sym("_x") == "`_x`"
    assert r_template.r_key("in") == '"in"' and r_template.r_key("alpha") == "alpha"


def test_generic_meeting_a_constructor_takes_method():
    """A method generic of the name of another package-level name (Conv1d's constructor conv1d and a model's method
    conv1d) is `<name>_method`; the constructor keeps its name. A method the runtime exports (vendor_used) gets no
    generic: the runtime's function serves it."""
    seq = estimator(name="Seq", methods=[fit(), method("conv1d"), method("vendor_used")])
    files = render(manifest([estimator(name="Conv1d"), seq]))
    text = files["r/mojolearn/R/estimators_generated.R"]
    assert "\nconv1d <- function(alpha = 1.0) {" in text
    assert 'conv1d_method <- function(.model, ...) UseMethod("conv1d_method")' in text
    assert 'conv1d_method.mojolearn_model <- function(.model, ...) .ml_apply_any(.model, "conv1d", ...)' in text
    assert "UseMethod(\"vendor_used\")" not in text


def test_a_layer_declaration_is_defined_under_the_name_it_exports():
    """A layer's class carries the Sequential method it declares (the manifest's "declares"): its constructor is nn_linear
    (nn_lazy_linear for the Lazy class), which NAMESPACE exports and the man page documents, and the plain name stays the
    method's generic, renamed or not (base R has a `tanh`, so that generic is tanh_model)."""
    layers = [estimator(name="Linear", declares="linear"), estimator(name="LazyLinear", declares="linear"),
              estimator(name="Tanh", declares="tanh")]
    seq = estimator(name="Seq", methods=[fit(), method("linear"), method("tanh")])
    files = render(manifest(layers + [seq]))
    text, exported = files["r/mojolearn/R/estimators_generated.R"], files["r/mojolearn/NAMESPACE"]
    defined = re.findall(r"^([A-Za-z.][\w.]*) <- function\(", text, re.M)
    for name in ("nn_linear", "nn_lazy_linear", "nn_tanh"):
        assert defined.count(name) == 1 and "export(%s)\n" % name in exported
        assert "r/mojolearn/man/%s.Rd" % name in files
    assert defined.count("linear") == 1 and 'linear <- function(.model, ...) UseMethod("linear")' in text
    assert len(defined) == len(set(defined))


def test_identifiers_pass_the_name_check():
    """identifiers() of a manifest of reserved and odd names passes check_adapter_names; a bare reserved generic,
    a back-quoted definition and two cores of one name fail it."""
    import check_adapter_names as chk
    from adapter_templates import plan
    f = {"path": "repeat", "module": "", "name": "repeat", "doc": "R.",
         "signature": [{"name": "in", "array": False, "keyword_only": False}], "arrays": [],
         "params": [{"name": "in", "doc": "In.", "value": "int", "default": 1}], "outputs": [{"name": "if",
                                                                                         "kind": "array"}]}
    man = manifest([estimator(name="Tensor", methods=[fit(), method("repeat"), method("conv1d")],
                              params=[{"name": "function", "doc": "F.", "value": "int", "default": 1,
                                       "keyword_only": False}]),
                    estimator(name="Conv1d")], functions=[f])
    rows = r_template.identifiers(plan.build_plans(man))
    assert ("package", "method", "repeat", "repeat_model") in rows
    assert ("package", "function", "repeat", "repeat_") in rows
    assert ("call:tensor", "param", "function", "`function`") in rows
    assert ("list:Tensor.methods", "key", "repeat", '"repeat"') in rows
    assert chk.check_identifiers("r", rows) == []
    bad = chk.check_identifiers("r", [("package", "method", "repeat", "repeat")])
    assert len(bad) == 1 and "repeat" in bad[0] and "package" in bad[0]
    assert chk.check_identifiers("r", [("package", "function", "repeat", "`repeat`")])
    assert chk.check_identifiers("r", [("package", "method", "a", "conv1d"), ("package", "estimator", "b", "conv1d")])
    assert chk.check_identifiers("r", [("file:man", "file", "a", "Abc"), ("file:man", "file", "b", "abc")])


def test_label_sets_are_one_positional_list_of_block_entries_y():
    # lane mlb-fix (plan `label_sets`: MultiLabelBinarizer's y, the samples' label sets): the rich data's order names y
    # (ONE positional argument, the list of sets: `fit(model, list(c(1, 2), 3))`), its one variadic array "y" in the
    # block (R/model.R `.ml_call_rich` sends each set as a block entry "y"); no X
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}, "positional": ["X", "y"]}
    tr = method("transform", ("X:F32[n,1]", "y:I32[m]"), op="TRANSFORM", **ragged)
    mp = r_template.plan.method_plan(tr)
    assert mp["label_sets"] and r_template.rich_order(mp) == ["y"]
    data = r_template.rich_data(mp)
    assert data.startswith('list(order = c("y"), ')
    assert ('arrays = list(list(name = "y", dtypes = c("F32", "F64", "I32", "I64", "TEXT"), optional = FALSE, '
            'variadic = TRUE))') in data


def test_a_named_block_states_each_declared_array_and_which_are_optional():
    # lane w929 (the behaviour C++ / Rust / Go test): the rich data names every declared array of a named block, says
    # which are optional and that the caller names the list's entries; R/model.R `.ml_call_rich` sends one given under
    # its name, leaves an optional one out, and keeps a required one's place
    arrays = [{"name": "X_train", "dtypes": ["F32"]}, {"name": "router", "dtypes": ["F32"], "optional": True},
              {"name": "fit_params_arrays", "dtypes": ["F32"], "optional": True, "variadic": True}]
    mp = r_template.plan.method_plan(method("conformalize", (), form="result", call="admit", arrays=arrays,
                                            arrays_named=True, outputs=[{"name": "self", "kind": "self"}]))
    data = r_template.rich_data(mp)
    assert data.startswith('list(order = c("X_train", "router"), ')
    assert ('arrays = list(list(name = "X_train", dtypes = c("F32"), optional = FALSE, variadic = FALSE), '
            'list(name = "router", dtypes = c("F32"), optional = TRUE, variadic = FALSE), '
            'list(name = "fit_params_arrays", dtypes = c("F32"), optional = TRUE, variadic = TRUE)), '
            'arrays_named = TRUE') in data
    runtime = (ROOT / "r" / "mojolearn" / "R" / "model.R").read_text()
    assert "      if (!isTRUE(a$optional) && !isTRUE(a$variadic) && (a$name != \"X\" || x_in_block)" in runtime
    assert "      keys <- c(keys, a$name)\n      arrays <- c(arrays, list(.ml_rich_array(v, a$dtypes)))\n" in runtime
    assert "    if (isTRUE(rich$arrays_named) && is.list(v)) {\n" in runtime


def test_inout_arrays_not_held_are_named_for_the_f32io_copy():
    # lane w56-r (test-second-wave.R:28, SGD step "grads is written in place, so it must be float32 in C order"): the
    # rich data names an array the core writes in place that is not held (`inout`: R/model.R `.ml_call_rich` sends it
    # in the glue's "f32io" form on the call's own copy); a held one stays under `held` only
    st = method("step", (), op="PREDICT", form="result",
                arrays=[{"name": "params", "dtypes": ["F32"], "variadic": True, "held": True, "role": "inout"},
                        {"name": "grads", "dtypes": ["F32", "F64"], "variadic": True, "role": "inout"}])
    mp = r_template.plan.method_plan(st)
    data = r_template.rich_data(mp)
    assert 'held = c("params")' in data
    assert 'inout = c("grads")' in data
    assert 'inout = c("params"' not in data
    # lane w646: a method that updates held arrays returns none of its other in-place arrays
    assert "returns = " not in data and r_template.returned_inout(mp) == []


def test_a_method_writing_only_the_callers_arrays_returns_them():
    # lane w646 (method parity; was LEFT "R writes no caller's array in place"): zero_grad's grads, no held array, is
    # offered and returns the written copies (R/model.R `.ml_call_rich` rich$returns)
    zg = method("zero_grad", (), op="PREDICT", form="result",
                arrays=[{"name": "grads", "dtypes": ["F32"], "variadic": True, "role": "inout"}])
    mp = r_template.plan.method_plan(zg)
    assert r_template.returned_inout(mp) == ["grads"]
    assert 'returns = c("grads")' in r_template.rich_data(mp)
    assert r_template.r_method_reason(mp) is None


# ---- lane w140 (2026-12-14): the C glue and its registration, generated (adapter_templates/r_glue.py) ----

from adapter_templates import r_glue  # noqa: E402


def test_glue_and_init_are_rendered_from_the_manifest():
    man = manifest([estimator()], device_codes={"gpu": 0, "cpu": 1, "default": 2},
                   mode_codes={"fast": 0, "identical": 1, "default": -1})
    files = render(man)
    glue, init = files[r_glue.GLUE], files[r_glue.INIT]
    assert glue.startswith("/* SPDX-License-Identifier: Apache-2.0\n * GENERATED by tools/ops/gen_adapters.py --lang r")
    assert "do not edit." in glue.split("\n")[2]
    assert "@ML_" not in glue
    # the C API version of the manifest, checked when the glue compiles (the fallback for an older header deleted)
    assert "#if MOJOLEARN_CORE_ABI_VERSION != 11\n#error" in glue
    assert "#define MOJOLEARN_VALUE_BYTES" not in glue
    # the core's words from the manifest's codes, the request word "default" left out
    assert 'case 0: return "gpu";' in glue and 'case 1: return "cpu";' in glue
    assert 'case 1: return "identical";' in glue and '"default"' not in glue.split("ml_mode_name")[1].split("}")[0]
    assert "Rf_mkString(ml_mode_name(mode))" in glue and "Rf_mkString(ml_device_name(device))" in glue
    # init.c: one prototype and one row per entry of the glue, the argument count from the signature
    assert init.startswith("/* SPDX-License-Identifier: Apache-2.0\n * GENERATED by tools/ops/gen_adapters.py --lang r")
    assert '{"ml_call", (DL_FUNC)&ml_call, 7}' in init
    assert '{"ml_new_named", (DL_FUNC)&ml_new_named, 9}' in init
    assert "SEXP ml_column(void);" in init and '{"ml_column", (DL_FUNC)&ml_column, 0}' in init
    assert len(r_glue.entries(glue)) == init.count("(DL_FUNC)&")
    assert init.rstrip().endswith("R_forceSymbols(dll, TRUE);\n}")


def test_the_glue_opens_the_library_at_run_time_through_one_table():
    """CRAN preparation (2026-12-15): the package compiles with no Mojolearn header and links no library. The glue
    includes its own mojolearn_core_api.h (the core header's constants and types, no function declaration,
    MOJOLEARN_SCHEMA_HASH from the manifest); every core function the template calls is one slot of a table that starts
    at its absent stand-in and is set once by ml_bind; the calls go through the slot (a macro per function)."""
    files = render(manifest([estimator()]))
    glue, header = files[r_glue.GLUE], files[r_glue.API_HEADER]
    assert '#include "mojolearn_core_api.h"' in glue and '#include "mojolearn_core.h"' not in glue
    # the header: the constants and types, the manifest's schema hash, no prototype and no estimators include
    assert "#define MOJOLEARN_SCHEMA_HASH 7LL" in header and "#define MOJOLEARN_CORE_ABI_VERSION" in header
    assert "typedef struct mojolearn_sparse" in header and '#include "mojolearn_estimators.h"' not in header
    assert re.search(r"^int64_t mojolearn_\w+\(", header, re.M) is None
    assert "do not edit." in header.split("\n")[2]
    functions = r_glue.core_functions(r_glue.core_header_model(ROOT), r_glue.TEMPLATE.read_text())
    names = [n for n, _ in functions]
    assert {"mojolearn_core_abi_version", "mojolearn_core_last_error", "mojolearn_member_call_named",
            "mojolearn_result_get", "mojolearn_member_free"} <= set(names)
    for name in names:
        assert "typedef int64_t (*ml_fn_%s)(" % name in glue
        assert "static int64_t ml_absent_%s(" % name in glue
        assert "#define %s (*ml_core.%s)" % (name, name) in glue
        assert '"%s"' % name in glue.split("ml_core_names[ML_CORE_COUNT]")[1].split("};")[0]
    assert "#define ML_CORE_COUNT %d" % len(names) in glue
    # the macros come after the table's setter and reset (which name the slots), before any entry calls through them
    assert glue.index("#define mojolearn_") > glue.index("static void ml_core_reset(void)")
    assert glue.index("#define mojolearn_") < glue.index("SEXP ml_bind(")
    # the stand-in of the error text copies the sentence; every other returns 2 (refused before the core)
    last_error = glue.split("static int64_t ml_absent_mojolearn_core_last_error(")[1].split("\n}")[0]
    assert "memcpy(" in last_error and "g_ml_absent" in last_error
    assert "return 2;" in glue.split("static int64_t ml_absent_mojolearn_result_get(")[1].split("\n}")[0]
    # the load-time entries R/library.R calls
    for entry, count in (("ml_core_symbols", 0), ("ml_bind", 2), ("ml_select", 4)):
        assert (entry, count) in r_glue.entries(glue)
    # a comment that names a function is no call (the stripper keeps line numbers)
    assert r_glue.c_code("/* mojolearn_a(1) */ x = mojolearn_b(2); // mojolearn_c(3)\n") .count("mojolearn_") == 1
    # the library's C API version and schema hash are checked once, in ml_bind, before the table counts as bound; an
    # entry's check is only the bound flag
    bind = glue.split("SEXP ml_bind(")[1].split("\n}\n")[0]
    assert bind.index("mojolearn_core_abi_version()") < bind.index("g_ml_bound = 1;")
    assert bind.index("mojolearn_core_schema_hash()") < bind.index("g_ml_bound = 1;")
    check = glue.split("static void ml_check_library(void) {")[1].split("\n}\n")[0]
    assert "mojolearn_" not in r_glue.c_code(check) and "g_ml_bound" in check


def test_every_man_page_has_examples_and_those_that_call_the_library_are_guarded():
    """CRAN preparation (2026-12-15): every page has an \\examples section; an example that needs the library runs
    inside if (mojolearn_available()), so R CMD check passes where it is not installed."""
    files = render(manifest([estimator()]))
    pages = {k: v for k, v in files.items() if k.startswith("r/mojolearn/man/")}
    assert pages
    for path, text in pages.items():
        assert "\\examples{" in text, path
    assert "if (mojolearn_available()) {\n  X <- matrix(" in pages["r/mojolearn/man/fit.Rd"]
    assert "\\examples{\nmojolearn_available()\n}" in pages["r/mojolearn/man/mojolearn_available.Rd"]
    assert "install_mojolearn" in r_template.RUNTIME_EXPORTS and "r/mojolearn/man/install_mojolearn.Rd" in pages
    assert r_template.rd_examples("a %% b", needs_library=False) == "\\examples{\na \\%\\% b\n}"
    assert r_template.OWNED == {"r/mojolearn/man": ("% GENERATED by tools/ops/gen_adapters.py --lang r", ".Rd")}
    # R CMD check's Rd line widths: no \usage line over 90 characters, broken only at a top-level comma
    for path, text in pages.items():
        usage = text.split("\\usage{", 1)[1].split("\n}", 1)[0] if "\\usage{\n" in text else ""
        for line in usage.split("\n"):
            assert len(line) <= r_template.RD_USAGE_WIDTH or "," not in line.strip().rstrip(","), (path, line)
    formals = ", ".join("p%d = c(1, 2, \"a, b\")" % k for k in range(12))
    usage = r_template.rd_usage_line("f", formals)
    assert all(len(line) <= r_template.RD_USAGE_WIDTH for line in usage.split("\n"))
    assert r_template.r_top_level_split(usage[2:-1].replace("\n", " ")) == r_template.r_top_level_split(formals)
    assert usage.startswith("f(p0 = ") and usage.endswith(")") and "\n    p" in usage
    assert r_template.rd_usage_line("g", "") == "g()" and r_template.rd_usage_line("h", "x = \"%\"") == 'h(x = "\\%")'
    install = pages["r/mojolearn/man/install_mojolearn.Rd"]
    assert "ask = TRUE)" in install and "ask = interactive()" not in install


def _r_definitions(text):
    """{R name: its formals as top-level parts} of every `name <- function(...)` that starts a line of R code."""
    found = {}
    for m in re.finditer(r"^([A-Za-z.][A-Za-z0-9_.$]*|`[^`]+`) <- function\(", text, re.M):
        depth, i = 1, m.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        found[m.group(1).strip("`")] = _formal_parts(text[m.end():i - 1])
    return found


def _formal_parts(formals):
    """Formals as their top-level parts, white space removed (codoc compares names and deparsed defaults)."""
    return [re.sub(r"\s+", "", p) for p in r_template.r_top_level_split(formals)]


def _rd_usages(page):
    """[(R name, formals as top-level parts)] of a page's \\usage: an S3 method by its `generic.class` name."""
    usage = page.split("\\usage{\n", 1)[1].split("\n}\n", 1)[0]
    out = []
    for entry in re.sub(r"\n    ", " ", usage).split("\n"):
        m = re.match(r"^(?:\\method\{([^}]+)\}\{([^}]+)\}|([^(]+))\((.*)\)$", entry)
        name = "%s.%s" % (m.group(1), m.group(2)) if m.group(1) else m.group(3)
        out.append((name, _formal_parts(m.group(4).replace("\\%", "%"))))
    return out


def test_every_usage_shows_the_formals_its_code_takes():
    """R CMD check codoc (2026-12-15, the first --as-cran check: 572 mismatches): every \\usage entry of a generated
    page whose function the package defines (the generated R, R/model.R) shows exactly that function's formals. The
    three shapes it held: a generated method that is no fit (code `.model, ...`, page `.model, X = NULL, y = NULL, ...`:
    570 pages), digest (the code `value, ...`, the page `value = NULL, ...` with its runtime-packed `structure`
    documented) and predict.mojolearn_model (the page without R/model.R's `X = NULL`)."""
    run = fit(python_name="run")
    digest = {"path": "digest", "name": "digest", "module": "", "doc": "The hash of a value.",
              "signature": [{"name": "value", "array": True}],
              "arrays": [{"name": "value", "dtypes": ["F32", "F64"], "optional": True, "none_positional": True},
                         {"name": "items", "dtypes": ["F64"], "list": True, "adapter_filled": "value"}],
              "params": [{"name": "structure", "doc": "The tree.", "value": "str|None", "default": None,
                          "adapter_filled": "value", "tree_structure": True}],
              "outputs": [{"name": "value", "kind": "data", "dtype": "F64", "shape": "[n]"}]}
    e = estimator(methods=[run, method("predict"), method("kneighbors"), method("score_samples")])
    files = render(manifest([e], functions=[digest]))
    code = _r_definitions(files["r/mojolearn/R/estimators_generated.R"])
    code.update(_r_definitions((ROOT / "r/mojolearn/R/model.R").read_text()))
    code.update(_r_definitions((ROOT / "r/mojolearn/R/library.R").read_text()))
    pages = {k: v for k, v in files.items() if k.startswith("r/mojolearn/man/") and "\\usage{\n" in v}
    checked = set()
    for path, page in pages.items():
        for name, formals in _rd_usages(page):
            if name in code:
                assert formals == code[name], (path, name, formals, code[name])
                checked.add(name)
    assert {"kneighbors.mojolearn_model", "score_samples.mojolearn_model", "run.mojolearn_model", "digest",
            "predict.mojolearn_model"} <= checked
    assert code["kneighbors.mojolearn_model"] == [".model", "..."]
    assert code["digest"] == ["value", "..."]
    assert code["predict.mojolearn_model"] == ["object", "newdata=X", "...", "X=NULL"]
    page = files["r/mojolearn/man/digest.Rd"]
    assert "\\item{value}" in page and "\\item{structure}" not in page
    page = files["r/mojolearn/man/kneighbors.Rd"]
    assert "\\item{X}" not in page and "\\item{...}{the method's arguments" in page


def test_glue_entries_from_signatures():
    text = ("SEXP ml_a(SEXP x) {\n}\nstatic SEXP ml_hidden(SEXP x) {\n}\n"
            "SEXP ml_b(SEXP x, SEXP y,\n          SEXP z) {\n}\nSEXP ml_c(void) {\n}\n")
    assert r_glue.entries(text) == [("ml_a", 1), ("ml_b", 3), ("ml_c", 0)]
    for bad in ("SEXP ml_a(int x) {\n}\n", "SEXP ml_a(SEXP x) {\n}\nSEXP ml_a(SEXP x) {\n}\n", "static int x;\n"):
        try:
            r_glue.entries(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_marks_are_filled_once_each():
    assert r_glue.fill("a\n@ML_X@\nb", {"@ML_X@": "1\n2"}) == "a\n1\n2\nb"
    for template, marks in (("a\n@ML_X@\n@ML_X@", {"@ML_X@": "1"}), ("a", {"@ML_X@": "1"}),
                            ("@ML_X@\n@ML_Y@", {"@ML_X@": "1"})):
        try:
            r_glue.fill(template, marks)
        except ValueError:
            continue
        raise AssertionError(template)


def test_call_check_reads_r_calls_with_their_argument_counts():
    src = ("f <- function(x) .Call(C_ml_a, x[[1L]], list(a = 1, b = c(2, 3)), if (x) 1L else 0L)\n"
           "# .Call(C_ml_gone, x) in a comment is no call\n"
           "s <- \".Call(C_ml_gone, x) in a string, with a # and a quote \\\" \"\n"
           "g <- function() .Call(mojolearn:::C_ml_b,\n  a,  # a comment, with (a paren\n  rows[i, 2L])\n"
           "h <- function() .Call(C_ml_c)\n")
    assert [(n, k) for n, k, _ in r_glue.r_calls(src)] == [("ml_a", 3), ("ml_b", 2), ("ml_c", 0)]
    assert [line for _, _, line in r_glue.r_calls(src)] == [1, 4, 7]
    found = [("ml_a", 3), ("ml_b", 2), ("ml_c", 0)]
    assert r_glue.call_problems(found, {"R/x.R": src}) == []
    problems = r_glue.call_problems([("ml_a", 2), ("ml_b", 2), ("ml_unused", 1)], {"R/x.R": src})
    assert any("R/x.R:1 calls C_ml_a with 3 arguments; the entry takes 2" in p for p in problems)
    assert any("C_ml_c, which src/mojolearn_glue.c does not define" in p for p in problems)
    assert any("ml_unused is called by no R code" in p for p in problems)
    assert r_glue.call_problems([("ml_x", 1)], {}, also_called=["ml_x"]) == []


def test_call_scanner_reads_the_forms_the_r_code_uses():
    # audit w14xa (2026-12-14): every form the .Call sites of r/mojolearn/R and tests take (multi-line calls,
    # a comment line between arguments that holds parentheses and a comma (R/model.R:2513), a trailing comment after
    # the call (as tests/testthat/test-sizing.R:45 had), the mojolearn::: prefix, nested if/else and indexing, a call
    # inside a function argument (R/model.R:633)) and what R code around them holds (backtick names with # ( and
    # quotes, %% and %in%, a single-quoted string with " and #, a string ending in an escaped backslash, a string
    # across lines)
    src = ("`odd # name (` <- 1; x <- 5 %% 2; y <- 'a \" # (' ; z <- \"ends in \\\\\"; w <- 2 %in% 1:3\n"   # 1
           "s <- \"a string\n across ( lines\"\n"                                                           # 2-3
           "f <- function(v) .ml_classed(.Call(C_ml_a, v$keys,\n"                                            # 4
           "      # adapters4: the outputs (one RESULT field per key, a named list each)\n"                  # 5
           "      if (is.null(raw)) character(0) else as.character(raw),\n"                                  # 6
           "      lapply(arrays, .ml_function_array)))[[1L]]\n"                                              # 7
           "short <- .Call(mojolearn:::C_ml_b, id, 0L, as.integer(full$length))  # no room for the (NUL\n"   # 8
           "words <- vapply(states, function(s) .Call(C_ml_c, s), numeric(1))\n"                             # 9
           "r <- .Call(C_ml_d, state, name, (if (param) 1L else 0L) + (if (bytes) 2L else 0L))\n"            # 10
           "`.Call(C_ml_gone, x)` <- 'a .Call(C_ml_gone) in a quoted name and a string'\n")                  # 11
    assert [(n, k, line) for n, k, line in r_glue.r_calls(src)] == [
        ("ml_a", 3, 4), ("ml_b", 3, 8), ("ml_c", 1, 9), ("ml_d", 3, 10)]
    # an unclosed call is refused, not read short
    try:
        r_glue.r_calls(".Call(C_ml_a, x, \"a ) in a string\"\n")
    except ValueError as e:
        assert "is not closed" in str(e)
    else:
        raise AssertionError("an unclosed .Call was read")


def test_every_r_call_of_the_checkout_matches_the_glue_on_disk():
    # the R code of this checkout against the glue on disk: every .Call names an entry with its count, every entry
    # called (the tests' probes count)
    glue = (ROOT / r_glue.GLUE).read_text()
    found = r_glue.entries(glue)
    # 36 (2026-12-14, was 40): ml_get_param and ml_attribute_items went with the R adapter's replay of the conformance
    # cases (1415e3920f; ml_state_class is ml_restore's static helper since, no entry), ml_text_protocol with its one
    # caller (bfc610efe3); the template, the glue on disk and src/init.c changed together. 37 (2026-12-14): ml_verify_lane
    # (mojolearn_verify(tamper, test) names one verify test: mojolearn_verify_find, 1afdd4cbad). 40 (2026-12-15, CRAN
    # preparation): ml_core_symbols, ml_bind and ml_select, which R/library.R calls to open the library at load
    # 41 (2026-12-15): ml_keys, the one key decoder of the core (mojolearn_result_key) that replaced R's own
    # 42 (2026-12-16): ml_int64_read, the exact words of an int64 answer
    # 46 (2026-12-23, lanes w687 / w691: the device hand-over): ml_dlpack_own, ml_dlpack_close, ml_dlpack_release, ml_dlpack_lend
    # (a DLPack tensor in, an owner out, the lend for tests)
    # 47 (2026-12-23, lane w712a, 0474a6f059): ml_sparse_slots, a sparse answer as the Matrix package's own slots, written
    # by the core (mojolearn_sparse_write); R's own conversion of the offsets went
    # 49 (2026-12-31): ml_refused_notices, the warnings a refused call gave before its refusal (7a16e351a0), and
    # ml_notice_details, what each warning is, for a program (330c5eeebc)
    assert len(found) == 49
    assert {("ml_refused_notices", 1), ("ml_notice_details", 1)} <= set(found)
    assert "ml_keys" in {n for n, _ in found}
    assert ("ml_sparse_slots", 4) in found
    assert ("ml_verify_lane", 1) in found
    assert {("ml_core_symbols", 0), ("ml_bind", 2), ("ml_select", 4)} <= set(found)
    assert not {"ml_get_param", "ml_attribute_items", "ml_state_class", "ml_text_protocol"} & {n for n, _ in found}
    assert r_glue.entries(r_glue.TEMPLATE.read_text()) == found   # the glue's entries are the template's
    assert r_glue.call_problems(found, r_glue.r_sources(None)) == []
    # (the generator writes every file through tools/ops/copyright_line.py)
    assert (ROOT / r_glue.INIT).read_text() == with_copyright(r_glue.init_c(found))


def _listed(varargs=True, sequence=False):
    """Lane w664a: a class whose first parameter is an estimator list (Sequential's layers): with the class-level
    "varargs" (and, `sequence`, "sequence_of" over its method `layers`, of no input), or without it (Pipeline's,
    VotingClassifier's form: the same first list, no "varargs")."""
    methods = [fit(), method("predict")]
    kw = {"varargs": "layers"} if varargs else {}
    if sequence:
        methods.append(method("layers", inputs=(), form="result", op="TRANSFORM",
                              outputs=[{"name": "records", "kind": "data", "dtype": "F64"}]))
        kw["sequence_of"] = "layers"
    return estimator(params=[{"name": "layers", "doc": "L.", "value": "estimator_list|None", "default": None,
                              "keyword_only": False}], methods=methods, **kw)


def _all_text(e):
    return "\n".join(v for v in render(manifest([e])).values() if isinstance(v, str))


def test_a_varargs_class_takes_its_items_as_the_dots():
    """Lane w664a (lane w664's r_varargs): the unnamed arguments are the items, sent through `.ml_varargs` (the class's
    and the parameter's names for its one refusal when `layers =` is given too) as the one list value; a class without
    "varargs" (the same first list) has no `...` of items and no `.ml_varargs`."""
    text = _all_text(_listed())
    assert "function(..., layers = NULL)" in text
    assert '.ml_varargs("Est", "layers", layers, !missing(layers), ...)))' in text
    without = _all_text(_listed(varargs=False))
    assert ".ml_varargs" not in without and "function(..., layers" not in without


def test_sequence_of_gives_length_and_double_bracket_over_the_methods_answer():
    """Lane w664a (lane w664's protocol_methods / protocol_text): the manifest's "sequence_of" (Sequential.layers) gives
    Python's len(model) and model[i] as length(x) and x[[i]] (from 1, as R counts) over the method's answer; no
    "sequence_of": no such S3 method."""
    text = _all_text(_listed(varargs=False, sequence=True))
    assert 'length.mojolearn_est <- function(x) length(.ml_apply_any(x, "layers"))' in text
    assert ('`[[.mojolearn_est` <- function(x, i, ...) if (is.character(i)) .subset2(x, i) else '
            '.ml_apply_any(x, "layers")[[i]]') in text
    plain = _all_text(dict(_listed(varargs=False, sequence=True), sequence_of=None))
    assert "length.mojolearn_est" not in plain
