# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the MATLAB template (tools/ops/adapter_templates/matlab_template.py, lane matlab-adapter): a tiny
manifest dict per capability, the template's render or helpers called, the generated text checked for its form. No
MATLAB, no Octave, no build, no core.

    python3 -m pytest -q tools/tests/test_gen_template_matlab.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import matlab_template as mt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402

PKG = "matlab/mojolearn/+mojolearn/"


def method(name, inputs=("X",), form="rows", op="PREDICT", outputs=None, **kw):
    shapes = {"X": "[n,d]", "y": "[n]", "exog": "[n,e]", "lengths": "[s]"}
    m = {"name": name, "op": op, "params": [],
         "inputs": [{"name": i, "shape": shapes.get(i, "[n]")} for i in inputs],
         "positional": [i for i in inputs if i in ("X", "y")],
         "output": {"form": form, "dtype": "F32", "shape": "[n]", "role": "values"},
         "outputs": outputs if outputs is not None else [{"name": name, "kind": "rows"}]}
    m.update(kw)
    return m


def fit(**kw):
    return method("fit", ("X", "y"), form="self", op="FIT", outputs=[], **kw)


def estimator(name="Est", methods=None, params=None, attributes=None, **kw):
    e = {"name": name, "doc": "An estimator.", "role": "regressor", "family": "LINEAR", "routed": True,
         "devices": ["cpu"], "modes": ["identical"],
         "params": params or [{"name": "alpha", "doc": "A number.", "value": "float", "default": 1.0,
                               "keyword_only": False}],
         "methods": methods if methods is not None else [fit(), method("predict")],
         "attributes": attributes or [{"name": "coef_", "shape": "[d]", "rank": 1, "doc": "An attribute."}]}
    e.update(kw)
    return e


def manifest(estimators, functions=None, constants=None, **kw):
    m = {"schema_hash": 600546916868639890, "abi_version": 11, "package_version": "0.9.2",
         "inputs": {"X": 1, "y": 2, "y_codes": 4, "sample_weight": 8, "no_x": 256},
         "outputs": {"self": 0, "rows": 1, "scalar": 2, "result": 3},
         "roles": {"values": 0, "class_codes": 1, "cluster_labels": 2},
         "estimator_list_words": {"drop": -1, "passthrough": -2}, "classes_labels": -1,
         "estimators": estimators, "functions": functions or [], "constants": constants or []}
    m.update(kw)
    return manifest_facts.with_facts(m)  # the core's facts every render requires (plan.MANIFEST_FACTS)


def render(man, conformance=None, function_conformance=None):
    conf = conformance or {"schema_hash": 7, "fixture": {"rows": 1, "cols": 1, "x": [0.0], "y": [0.0],
                                                         "y_codes": [0]}, "estimators": []}
    return mt.render(man, conf, function_conformance)


def test_registered_in_gen_adapters():
    import gen_adapters
    assert gen_adapters.TEMPLATES["matlab"] is mt


def test_estimator_class_constructor_properties_and_methods():
    kn = method("kneighbors", outputs=[{"name": "distances", "kind": "rows"},
                                       {"name": "indices", "kind": "rows", "positions": True}])
    files = render(manifest([estimator(methods=[fit(), method("predict"), kn])]))
    text = files[PKG + "Est.m"]
    assert text.startswith("classdef Est < mojolearn.Model\n")
    assert "        function obj = Est(varargin)\n            obj@mojolearn.Model('Est', varargin{:});" in text
    assert "    properties (Dependent)\n        coef_  % An attribute." in text
    assert "\n        function v = get.coef_(obj), v = obj.attribute('coef_'); end\n" in text
    assert "        function varargout = kneighbors(obj, varargin)" in text
    assert "[varargout{1:max(nargout, 1)}] = obj.apply_method('kneighbors', varargin{:});" in text
    # the runtime's verbs are Model.m's, not generated
    assert "function varargout = predict(" not in text and "function varargout = fit(" not in text


def test_schema_file_types_and_method_forms():
    kn = method("kneighbors", outputs=[{"name": "distances", "kind": "rows"}, {"name": "indices", "kind": "rows"}],
                params=[{"name": "n_neighbors", "value": "int|None"}])
    text = render(manifest([estimator(methods=[fit(), kn])]))[PKG + "+internal/ml_schema_data.m"]
    assert "\nfunction s = ml_schema_Est()\n" in text  # (lane adapters-thin Layer 2: a local function of the one file)
    assert "s.param_names = {'alpha'};" in text and "s.param_types = {'float'};" in text
    assert ("s.method_info{2} = struct('call', 'result', 'outputs', {{'distances', 'indices'}}, 'param_names', "
            "{{'n_neighbors'}}, 'param_types', {{'int|None'}}, 'positional', {{'X'}}, 'result_object', {cell(1, 0)}") in text
    # (ABI 14: no y_cols, nones or sentinels: y as given, None the core's presented form)
    assert "'y_cols'" not in text and "s.nones" not in text and "s.sentinel_names" not in text


def test_matlab_own_names_take_the_suffix_and_keep_the_core_name():
    # lane matlab-mojo (the names rule): a name MATLAB gives every object takes the one suffix (size -> size_), its
    # help naming the core name; it was LEFT ("the name size is the runtime's")
    files = render(manifest([estimator(methods=[fit(), method("size")],
                                       attributes=[{"name": "length", "shape": "", "rank": 0, "doc": "x"}])]))
    text = files[PKG + "Est.m"]
    assert "        function varargout = size_(obj, varargin)" in text
    assert "[varargout{1:max(nargout, 1)}] = obj.apply_method('size', varargin{:});" in text
    assert "        function v = get.length_(obj), v = obj.attribute('length'); end\n" in text
    assert "function varargout = size(" not in text
    assert "Est.size" not in files[PKG + "+internal/ml_generated.m"]


def test_matlab_own_names_are_read_from_their_file():
    # audit matlab-mojo: MATLAB_OWN is derived from matlab_own_names.txt (its sources in its header), not a hand set;
    # the operators the hand set missed take the suffix too
    for name in ("delete", "isvalid", "subsref", "numArgumentsFromSubscript", "uminus", "mrdivide", "power", "int32",
                 "string", "size", "sort"):
        assert name in mt.MATLAB_OWN, name
    assert "contains" not in mt.MATLAB_OWN and "sum" not in mt.MATLAB_OWN
    text = render(manifest([estimator(methods=[fit(), method("uminus")])]))[PKG + "Est.m"]
    assert "        function varargout = uminus_(obj, varargin)" in text


def test_protocol_contains_keeps_its_core_name_with_iskey_beside_it():
    # audit matlab-mojo (the names rule): Python's `key in obj` is the core method `contains`, offered by that name;
    # isKey (containers.Map's word) forwards to it
    has = method("contains", inputs=(), form="result", protocol="contains", python_name="__contains__", call="admit",
                 outputs=[{"name": "found", "kind": "int", "dtype": "I64", "shape": None, "role": "values"}],
                 params=[{"name": "name", "value": "str", "default": None, "keyword_only": False, "stage": "call",
                          "doc": "The name.", "required": True}])
    text = render(manifest([estimator(methods=[fit(), has])]))[PKG + "Est.m"]
    assert "        function varargout = contains(obj, varargin)" in text
    assert "obj.apply_method('contains', varargin{:});" in text
    assert "        function varargout = isKey(obj, varargin)" in text
    assert "[varargout{1:max(nargout, 1)}] = obj.contains(varargin{:});" in text


def test_a_runtime_name_fails_generation():
    # lane matlab-mojo (the names rule, as Rust's / Go's NameClash): a core member meeting a name of
    # +mojolearn/Model.m (read from the file) fails generation, naming both sides; never LEFT, never suffixed
    for members in ({"methods": [fit(), method("apply_method")]},
                    {"attributes": [{"name": "Params", "shape": "", "rank": 0, "doc": "x"}]}):
        try:
            render(manifest([estimator(**members)]))
        except mt.NameClash as why:
            assert "+mojolearn/Model.m" in str(why)
        else:
            raise AssertionError("a Model.m name was generated: %s" % members)


def test_public_taken_is_offered_by_its_core_name():
    # lane matlab-mojo (plan `public_taken`): Python's one name `forward` for two core methods: forward_tensor is
    # offered by its core name (was LEFT)
    tensor = method("forward_tensor", python_name="forward")
    text = render(manifest([estimator(methods=[fit(), method("forward"), tensor])]))[PKG + "Est.m"]
    assert "        function varargout = forward(obj, varargin)" in text
    assert "        function varargout = forward_tensor(obj, varargin)" in text
    assert "obj.apply_method('forward_tensor', varargin{:});" in text


def test_generated_words_and_hash_as_text():
    text = render(manifest([estimator()]))[PKG + "+internal/ml_generated.m"]
    assert "c.schema_hash = '600546916868639890';" in text
    assert "c.inputs = struct('X', 1, 'y', 2, 'y_codes', 4, 'sample_weight', 8, 'no_x', 256);" in text
    assert "c.list_words = struct('drop', -1, 'passthrough', -2);" in text


def test_function_file_spec_module_and_left():
    f = {"path": "metrics.r2_score", "module": "metrics", "name": "r2_score", "doc": "R^2.",
         "signature": [{"name": "y_true", "array": True, "keyword_only": False},
                       {"name": "y_pred", "array": True, "keyword_only": False},
                       {"name": "out", "array": False, "keyword_only": True}],
         "arrays": [{"name": "y_true", "dtypes": ["F64"], "rank": 1}, {"name": "y_pred", "dtypes": ["F64"],
                                                                       "rank": [1, 2]},
                    {"name": "lengths", "dtypes": ["I64"], "part_of": "y_true"}],
         "params": [{"name": "out", "value": "array|None", "dst_of": "score"}],
         "outputs": [{"name": "score", "kind": "scalar"}]}
    top = dict(f, path="metrics", module="", name="metrics")
    files = render(manifest([estimator()], functions=[top, f]))
    text = files[PKG + "+metrics/r2_score.m"]
    assert "mojolearn.Model.call_function('metrics.r2_score', entry.spec, varargin{:});" in text
    # (lane adapters-thin Layer 2: the spec lives in the one data file +internal/ml_function_spec.m)
    text = files[PKG + "+internal/ml_function_spec.m"] + text
    assert "'positional', {{'y_true', 'y_pred'}}" in text
    assert "'array_ranks', [1, 12]" in text
    header = files[PKG + "+internal/ml_generated.m"]
    assert "metrics.r2_score.out: out= (out): MATLAB writes no caller's array in place" in header
    # lane forms-b: a C-only part is offered (y_true given as a struct of its parts), no longer LEFT
    assert "a C-only part of y_true" not in header
    assert "'part_names', {{'lengths'}}, 'part_of', {{'y_true'}}, 'part_ranks', [13]" in text
    assert "or a struct of its parts (lengths)" in text
    # a top-level function named as a module would shadow the package: it is offered under the trailing-underscore name
    # (the names rule, lane matlab-mojo: was LEFT), never as a file that shadows the module
    assert PKG + "metrics.m" not in files and PKG + "metrics_.m" in files


def test_constants_values():
    consts = [{"module": "resample", "name": "METHODS", "value": {"percentile": 0, "basic": 1}, "doc": "Codes."},
              {"module": "astro", "name": "GM_EARTH", "value": 398600441800000.0, "doc": "GM."}]
    files = render(manifest([estimator()], constants=consts))
    assert "v = containers.Map({'percentile', 'basic'}, {0, 1}, 'UniformValues', false);" in files[
        PKG + "+resample/METHODS.m"]
    assert "v = 398600441800000;" in files[PKG + "+astro/GM_EARTH.m"]


def test_literals_exact():
    assert mt.m_int64(2 ** 62) == "(int64(1073741824) * int64(4294967296) + int64(0))"
    assert mt.m_int64(7) == "int64(7)"
    assert mt.m_str("it's") == "'it''s'"
    assert mt.m_str("a\nb%") == "sprintf('a\\nb%%')"
    assert mt.m_doubles([0.1], exact=True) == "hex2num({'3fb999999999999a'})'"
    assert mt.m_doubles([1.0, float("nan")], exact=True) == "[1, NaN]"
    assert mt.m_doubles([]) == "zeros(1, 0)"


def test_wrap_never_splits_a_quoted_text():
    items = ["a, b %d" % k for k in range(40)]
    text = mt.m_cellstr(items)
    for k in range(40):
        assert "'a, b %d'" % k in text


def test_one_schema_data_file_and_one_function_spec_file():
    # lane adapters-thin: Layer 2 (one data file of every estimator's schema, a local function each; every function's
    # spec in one data file its function file reads once) and Layer 3 (no generated case file: run_tests.m reads
    # src/capi/tests/conformance.cases)
    f = {"path": "f", "module": "", "name": "f", "doc": "F.",
         "signature": [{"name": "x", "array": True, "keyword_only": False}],
         "arrays": [{"name": "x", "dtypes": ["F64"], "rank": 2}], "params": [{"name": "k", "value": "int"}],
         "outputs": [{"name": "y", "kind": "array"}]}
    files = render(manifest([estimator(), estimator(name="Tup")], functions=[f]))
    data = files[PKG + "+internal/ml_schema_data.m"]
    assert data.startswith("function s = ml_schema_data(name)\n")
    assert "    case 'Est', s = ml_schema_Est();\n" in data and "function s = ml_schema_Tup()\ns = ml_schema_base();" in data
    # the fields most estimators have alike stand once, in ml_schema_base; an estimator states only what differs
    for line in mt.SCHEMA_BASE:
        assert data.splitlines().count(line) == 1, line
    data_one = render(manifest([estimator(construct_input="data")]))[PKG + "+internal/ml_schema_data.m"]
    assert "s.construct_input = 'data';" in data_one[data_one.index("function s = ml_schema_Est()"):]
    assert not any("ml_schema_Est.m" in name or "conformance_generated" in name for name in files)
    spec = files[PKG + "+internal/ml_function_spec.m"]
    assert "    case 'f', out = struct('spec', {struct(" in spec and "'name', 'mojolearn.f'" in spec
    assert "nargin" not in spec  # (a line per function: no list of every path, which one new name rewrapped)
    # a function's file is its signature, its help, its entry (read once) and one call
    assert files[PKG + "f.m"].endswith(
        mt.HEAD + "\npersistent entry;\n"
        "if isempty(entry), entry = mojolearn.internal.ml_function_spec('f'); end\n"
        "[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('f', entry.spec, varargin{:});\nend\n")


def test_container_forms():
    # lane forms-b (plan.container_of): an attribute's container (a tuple of typed items, rows, a dict keyed by another
    # attribute, a CSR record), a method's one output, and a function output cut by its lengths output
    attrs = [{"name": "fit_loop_", "shape": "[2]", "rank": 1, "doc": "Loop.", "container": "tuple",
              "item_types": ["int", "float"]},
             {"name": "runs_", "shape": "[r,4]", "rank": 2, "doc": "Runs.", "container": "tuple",
              "item_types": ["int", "float"], "container_rows": True},
             {"name": "fitters_", "shape": "scalar", "rank": 0, "doc": "Fitters.", "list": True, "state": True,
              "container": "dict", "item_types": ["int"], "keys_from": "causes_"},
             {"name": "graph_", "shape": "[n,n]", "rank": 2, "doc": "Graph.", "container": "csr",
              "csr_shape": ["rows", "n_features_in_"]}]
    shape = method("shape", inputs=(), outputs=[{"name": "shape", "kind": "array", "container": "tuple",
                                                 "item_types": ["int"]}])
    files = render(manifest([estimator(attributes=attrs, methods=[fit(), method("predict"), shape])]))
    schema = files[PKG + "+internal/ml_schema_data.m"]
    # lane adapters-thin (K4): an attribute's container (tuple, rows, csr) is the core's nested RESULT: no spec; a
    # keyed STATE attribute is named (plan `keyed_states`)
    assert "s.container_names" not in schema and "'csr_shape'" not in schema
    assert "s.keyed_names = {'fitters_'};" in schema and "keyed_from" not in schema
    # (lane thin5-core D3, fixed at the merge: a method's one output container is the core's nested RESULT too
    # (member_result_container): no container spec is left in the schema data)
    assert "'container', struct(" not in schema
    f = {"path": "prep.bin_edges", "module": "prep", "name": "bin_edges", "doc": "Edges.",
         "signature": [{"name": "x", "array": True, "keyword_only": False}],
         "arrays": [{"name": "x", "dtypes": ["F64"], "rank": 2}], "params": [],
         "outputs": [{"name": "edges", "kind": "array", "split_by": "n_bins", "split_minus": -1},
                     {"name": "n_bins", "kind": "array"}]}
    out = render(manifest([estimator()], functions=[f]))
    text = out[PKG + "+prep/bin_edges.m"] + out[PKG + "+internal/ml_function_spec.m"]  # (Layer 2: the spec's file)
    assert "'output_names', {{'edges'}}" in text  # the core's sizes output is never offered
    # (K3: the core cuts; the output is read nested, no split spec)
    assert "'nested_names', {{'edges'}}" in text and "'split_by'" not in text
    assert "%   Outputs, in this order: edges" in text


def test_round2_method_keys():
    # lane forms-b round 2 (wiring-core's method keys): x_rank4 / fit_keywords_of in the doc; lane runtime-decisions:
    # exog goes as given (the core lays it out), no 'exog_series_from' in method_info
    pred = method("predict", x_rank4=True)
    fitk = fit(fit_keywords_of="estimator")
    fc = method("forecast", inputs=("exog",))
    files = render(manifest([estimator(methods=[fitk, pred, fc])]))
    schema = files[PKG + "+internal/ml_schema_data.m"]
    assert "'exog_series_from'" not in schema
    assert "X may be an n x c x h x w array of images." in mt.method_doc(mt.plan.method_plan(pred))
    assert "fit keywords of the estimator given as estimator" in mt.method_doc(mt.plan.method_plan(fitk))


def test_table_x_reads_the_plan():
    # lane forms-c (plan `x_table` / `text_x`, TABLE_FORM): the class doc says which variables a table may hold. Lane
    # del-g2 (core12): no method_info carries 'x_table' (Model.method_args lays out every table X; the core refuses it
    # for a method that takes an array)
    assert mt.plan.method_plan(method("predict"))["x_table"] is True
    assert mt.plan.method_plan(method("step", call="admit"))["x_table"] is False
    assert mt.plan.method_plan(method("encode", x_dtype="U8"))["x_table"] is False
    assert mt.plan.method_plan(method("sample", inputs=()))["x_table"] is False
    gb = estimator("GB", family="GBDT")
    files = render(manifest([estimator(), gb]))
    schema = files[PKG + "+internal/ml_schema_data.m"]
    assert "'x_table'" not in mt.method_info(mt.plan.method_plan(method("predict")))
    assert "'x_table'" not in mt.method_info(mt.plan.method_plan(method("sample", inputs=())))
    assert "'x_table'" not in schema
    assert "X may be a table of numeric and logical variables" in files[PKG + "Est.m"]
    assert "cellstr, string and categorical variables as categories (cat_features)" in files[PKG + "GB.m"]


def test_x_form_info():
    """Wave 32 (12931cfbaf): no 'xform' method mark: the gateway presents the answer of every X it describes in X's
    terms (ml_x_terms_dst), as Python and Julia do; the mark had limited that to plan.X_FORM_KEYS methods, and
    InverseRealSHT's (nlat, nlon) answer came back as 1 x nlat*nlon."""
    for key in ("x_vector_row", "x_vector_column", "x_any_rank", "x_lead_rows", None):
        assert "'xform'" not in mt.method_info(mt.plan.method_plan(method("pdf", **({key: True} if key else {})))), key
    mex = (ROOT / "matlab" / "mojolearn" / "private" / "mojolearn_mex.c").read_text()
    # lane behind-c-b (E2): one ask, mojolearn_member_call_form with the call's own arguments
    assert "ml_member_call_form(family, state, op, flags, x->data, x->rows, x->cols, x->dtype, yv, ny," in mex
    # 2026-12-15: the gateway's entry list is generated into mojolearn_mex_words.h from the calls the file makes
    words = (ROOT / "matlab" / "mojolearn" / "private" / "mojolearn_mex_words.h").read_text()
    assert "X(member_call_form)" in words and "X(member_output_form_x)" not in words
    assert "X(member_output_form_x)" not in mex
    assert "int by_x = in.x.data != NULL && (in.x.dtype & MOJOLEARN_LAYOUT_STRIDED) != 0;" in mex
    assert "int to_dst = (by_x ? ml_x_terms_dst(form) : !ML_RESULT_FORMED(form[7])) && !ML_COMPLEX_FORM(form);" in mex
    model = (ROOT / PKG / "Model.m").read_text()
    assert "isfield(mi, 'xform')" not in model and "double(result) + 4 * grid);" in model


def test_round2_function_output_keys():
    # lane forms-b round 2: bool_outputs, state_family (its families output leaves), handle_family + given_param,
    # split_ends (true and "offsets")
    f = {"path": "model_selection.cross_validate", "module": "model_selection", "name": "cross_validate",
         "doc": "CV.", "signature": [{"name": "cv", "array": False, "keyword_only": False}],
         "arrays": [], "params": [{"name": "cv", "value": "int|estimator|None"}],
         "outputs": [{"name": "packed", "kind": "scalar", "text": "bool"},
                     {"name": "estimator", "kind": "array", "state_family": "estimator_family"},
                     {"name": "estimator_family", "kind": "array"},
                     {"name": "splitter", "kind": "scalar", "handle_of": "SPLIT", "handle_family": 37,
                      "given_param": "cv"},
                     {"name": "indices_train", "kind": "array", "split_by": "indices_train_ends", "split_ends": True},
                     {"name": "indices_train_ends", "kind": "array"},
                     {"name": "members", "kind": "array", "split_by": "offsets", "split_ends": "offsets"},
                     {"name": "offsets", "kind": "array"}]}
    out = render(manifest([estimator()], functions=[f]))
    text = out[PKG + "+model_selection/cross_validate.m"] + out[PKG + "+internal/ml_function_spec.m"]
    assert "'bool_outputs'" not in text  # thin6-g2: the core answers the flag as BOOL (thin6-core M3)
    assert "'state_rows', {{'estimator'}}" in text and "'state_families'" not in text
    assert "'handle_names', {{'splitter'}}, 'handle_families', [37]" in text
    # lane adapters-thin (K3): the cut outputs are read nested (the core cuts; no split marks here)
    assert "'nested_names', {{'indices_train', 'members'}}" in text and "'split_ends'" not in text
    assert "'output_names', {{'packed', 'estimator', 'splitter', 'indices_train', 'members'}}" in text


def test_a_state_output_is_the_callers_model():
    # lane w632 (a parity defect: read_h5ad's adata was answered as its two int64 numbers): ONE state as the core's
    # [family, handle] words is a 'state_rows' output, adopted by Model.function_forms as the model of its class
    f = {"path": "model_selection.cross_validate", "module": "model_selection", "name": "cross_validate",
         "doc": "Read.", "signature": [{"name": "cv", "array": False, "keyword_only": False}],
         "arrays": [], "params": [{"name": "cv", "value": "int|estimator|None"}],
         "outputs": [{"name": "adata", "kind": "state", "dtype": "I64", "rank": 1, "kind_name": "SingleCellData"}]}
    out = render(manifest([estimator()], functions=[f]))
    text = out[PKG + "+model_selection/cross_validate.m"] + out[PKG + "+internal/ml_function_spec.m"]
    assert "'state_rows', {{'adata'}}" in text
    # audit w632a: its one output is that state, so the model itself is answered (Model.function_forms 'state_one')
    assert "'state_one', {{'adata'}}" in text
    two = dict(f, outputs=f["outputs"] + [{"name": "n", "kind": "scalar", "dtype": "I64"}])
    out2 = render(manifest([estimator()], functions=[two]))
    assert "'state_one'" not in out2[PKG + "+internal/ml_function_spec.m"]


def test_the_runtime_answers_one_state_as_the_model():
    # audit w632a: Model.function_forms answers models{1} for a 'state_one' output (one state), the cell otherwise
    model = (Path(__file__).resolve().parents[2] / "matlab" / "mojolearn" / "+mojolearn" / "Model.m").read_text()
    assert "if isfield(spec, 'state_one') && any(strcmp(spec.state_one, spec.state_rows{s})) && ..." in model
    assert "                        outs{i} = models{1};" in model


def test_named_value_param_documented():
    # lane forms-b (plan "named_value"): the gateway sends it by its "array" type; the doc says which forms
    p = {"name": "classes", "doc": "Classes.", "value": "array|None", "default": None, "keyword_only": True,
         "named_value": True}
    text = render(manifest([estimator(params=[p])]))[PKG + "Est.m"]
    assert "A cell of texts, an integer array (kept exact) or numbers." in text


def test_runtime_names_cover_the_forms():
    # lane forms-b: Model.m's helpers are names no generated method or property may take; lane matlab-mojo: read from
    # Model.m itself (the hand list had gone stale), its renamed helpers among them and the old names gone
    names_ = mt.runtime_names()
    for name in ("apply_plain", "attribute_plain", "present_value", "read_result", "formed_value",
                 "datetimes", "cell_items", "function_forms", "held_params", "call_rich", "apply_method",
                 "runtime_vendor", "runtime_numeric_mode", "to_saved_state", "Estimator", "Handle", "OP_FIT"):
        assert name in names_, name
    for name in ("apply", "vendor_used", "numeric_mode_used", "save_state", "size", "disp", "delete"):
        assert name not in names_, name


def test_never_raises_on_sparse_manifest():
    bare = {"name": "Bare", "doc": "", "role": "spec", "params": [], "methods": [], "attributes": [], "devices": [],
            "modes": []}
    # (sparse entries, never raising; the core's facts are the manifest's, which every render requires)
    files = mt.render(manifest_facts.with_facts({"estimators": [bare, {"name": "_bad", "role": "spec"}]}), {}, None)
    assert PKG + "Bare.m" in files
    assert "_bad" in files[PKG + "+internal/ml_generated.m"]


def test_position_params_go_one_based():
    # lane leftovers-b (Andrew, 2026-12-08: MATLAB is 1-based like Julia and R): a position parameter's value type
    # carries "positions" (the test runner's list); the gateway sends it as given and the core shifts it by the base
    assert mt.value_type({"value": "int", "positions": True}) == "int|positions"
    assert mt.value_type({"value": "int"}) == "int"
    assert mt.value_type({"value": "array", "bools_mask": True}) == "array|integers"


# ---- lane adapter-names (2026-12-09): the one name function, the names the check sees


def _fn(path, module, name):
    return {"path": path, "module": module, "name": name, "doc": "F.", "signature": [], "arrays": [], "params": [],
            "outputs": [{"name": "value", "kind": "scalar"}]}


def test_keyword_method_renamed_and_documented():
    files = render(manifest([estimator(methods=[fit(), method("predict"), method("end")])]))
    text = files[PKG + "Est.m"]
    assert "        function varargout = end_(obj, varargin)" in text
    assert "[varargout{1:max(nargout, 1)}] = obj.apply_method('end', varargin{:});" in text
    assert "Its core name is `end`." in text
    assert "function varargout = end(" not in text


def test_keyword_attribute_renamed_reads_the_core_name():
    files = render(manifest([estimator(attributes=[{"name": "global", "shape": "", "rank": 0, "doc": "G."}])]))
    text = files[PKG + "Est.m"]
    assert "        global_  % G. Its core name is `global`." in text
    assert "        function v = get.global_(obj), v = obj.attribute('global'); end\n" in text


def test_long_name_shortened_deterministically():
    long = "a" * 70
    first, second = mt.identifier(long, "function"), mt.identifier(long, "function")
    assert first == second and len(first) == 63 and first.startswith("a" * 54 + "_")
    assert mt.identifier("a" * 69 + "b", "function") != first  # two long names of one prefix stay apart
    files = render(manifest([estimator()], functions=[_fn(long, "", long)]))
    assert PKG + first + ".m" in files
    assert ("Its core name is `%s`." % long) in files[PKG + first + ".m"]


def test_dotted_function_is_a_file_with_its_core_name():
    files = render(manifest([estimator()], functions=[_fn("Cls.parameter_registry", "", "Cls.parameter_registry")]))
    text = files[PKG + "Cls_parameter_registry.m"]
    assert text.startswith("function varargout = Cls_parameter_registry(varargin)")
    assert "Its core name is `Cls.parameter_registry`." in text
    assert "mojolearn.Model.call_function('Cls.parameter_registry', entry.spec, varargin{:});" in text


def test_case_insensitive_file_collision_takes_the_suffix():
    # lane matlab-mojo (core-vs-core, the names rule): the second name takes the one suffix, never LEFT
    files = render(manifest([estimator()], functions=[_fn("m.Foo", "m", "Foo"), _fn("m.foo", "m", "foo")]))
    assert PKG + "+m/Foo.m" in files and PKG + "+m/foo_.m" in files and PKG + "+m/foo.m" not in files
    assert "function varargout = foo_(" in files[PKG + "+m/foo_.m"]
    assert "m.foo:" not in files[PKG + "+internal/ml_generated.m"]


def test_check_catches_case_collision_and_illegal_names():
    import check_adapter_names as chk
    rows = [("file:" + PKG, "function", "Foo", "Foo"), ("file:" + PKG, "function", "foo", "foo")]
    assert any("collides" in f for f in chk.check_identifiers("matlab", rows))
    # the same two names in a class scope (MATLAB is case-sensitive there) do not collide
    assert chk.check_identifiers("matlab", [("class:C", "method", "Foo", "Foo"), ("class:C", "method", "foo", "foo")]) \
        == []
    bad = chk.check_identifiers("matlab", [("class:Est", "method", "end", "end"),
                                           ("class:Est", "method", "a.b", "a.b"),
                                           ("file:" + PKG, "function", "x" * 70, "x" * 70)])
    assert len(bad) == 3 and all(f.startswith("matlab: ") for f in bad)


def test_identifiers_of_a_tiny_manifest_are_legal():
    import check_adapter_names as chk
    man = manifest([estimator(methods=[fit(), method("predict"), method("end")])],
                   functions=[_fn("Cls.parameter_registry", "", "Cls.parameter_registry"),
                              _fn("metrics.r2_score", "metrics", "r2_score"), _fn("x" * 70, "", "x" * 70)],
                   constants=[{"module": "astro", "name": "GM_EARTH", "value": 1.0, "doc": "GM."}])
    rows = list(mt.identifiers(mt.plan.build_plans(man)))
    emitted = {r[3] for r in rows}
    assert {"Est", "end_", "Cls_parameter_registry", "r2_score", "metrics", "GM_EARTH", "astro"} <= emitted
    assert chk.check_identifiers("matlab", rows) == []


def test_label_sets_are_one_positional_cell_of_block_entries_y():
    # lane mlb-fix (plan `label_sets`: MultiLabelBinarizer's y, the samples' label sets): the rich struct's order names
    # y (ONE positional argument, the cell of sets: `fit(model, {[1 2], 3})`), its one variadic array "y" in the block
    # (Model.m call_rich sends each set as a block entry 'y'), and transform's one output named as the method (the
    # plan's form_outputs), so the matrix is answered
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}}
    tr = method("transform", ("X", "y"), op="TRANSFORM", outputs=[], **ragged)
    mp = mt.plan.method_plan(tr)
    assert mp["label_sets"] and mp["rich"]
    info = mt.rich_info(mp)
    assert info.startswith("struct('order', {{'y'}}, ")
    assert "'array_names', {{'y'}}, 'array_variadic', " in info
    assert "'out_names', {{'transform'}}, 'out_kinds', {{'array'}}" in info  # (fixed at the merge: struct() cell values are double-braced)


def test_rich_info_marks_optional_arrays():
    # lane matlab-mojo (fix-cpp-args audit): the rich struct states which declared arrays are optional, so Model.m
    # call_rich keeps a REQUIRED array that is not given as a None slot (the core reads conformal arrays by position)
    arrays = [{"name": "X_train", "dtypes": ["F64"], "optional": False},
              {"name": "y_train", "dtypes": ["F64"], "optional": False},
              {"name": "fit_params_arrays", "dtypes": ["F64"], "optional": True, "variadic": True}]
    fc = method("fit_conformalize", ("X",), op="FIT", outputs=[], arrays=arrays, call="admit")
    mp = mt.plan.method_plan(fc)
    info = mt.rich_info(mp)
    assert "'array_optional', logical([0, 0, 1])" in info


def test_a_named_block_states_each_declared_array_and_which_are_optional():
    # lane w929 (the behaviour C++ / Rust / Go test): the rich struct names every declared array of a named block and
    # says the caller names the list's entries; Model.m call_rich sends one given under its name and leaves an optional
    # one out
    arrays = [{"name": "X_train", "dtypes": ["F32"]}, {"name": "router", "dtypes": ["F32"], "optional": True},
              {"name": "fit_params_arrays", "dtypes": ["F32"], "optional": True, "variadic": True}]
    info = mt.rich_info(mt.plan.method_plan(method("conformalize", (), form="result", call="admit", arrays=arrays,
                                                   arrays_named=True, outputs=[{"name": "self", "kind": "self"}])))
    assert "'array_names', {{'X_train', 'router', 'fit_params_arrays'}}, " in info
    assert "'array_variadic', logical([0, 0, 1]), 'array_optional', logical([0, 1, 1]), " in info
    assert "'arrays_named', true, " in info
    model = (ROOT / PKG / "Model.m").read_text()
    assert ("                elseif ~isempty(v)\n                    keys{end + 1} = name; %#ok<AGROW>\n"
            "                    arrays{end + 1} = mojolearn.Model.rich_array(v, r.array_dtypes{a}); %#ok<AGROW>\n"
            "                elseif ~r.array_optional(a) && ") in model
    assert "                if r.array_variadic(a) && r.arrays_named && named_struct\n" in model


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


def test_a_varargs_class_reads_its_items_first_and_a_class_without_it_keeps_its_text():
    """Lane w664a (lane w664's matlab_varargs): the class-level "varargs" is the schema's s.varargs_param (Model.m's
    constructor takes the leading model arguments as that one list) and a help line; a class without it (the same first
    list) gets exactly its old files: those two lines are the difference."""
    with_ = render(manifest([_listed()]))
    without = render(manifest([_listed(varargs=False)]))
    schema, cls = PKG + "+internal/ml_schema_data.m", PKG + "Est.m"
    assert "s.varargs_param = 'layers';" in with_[schema]
    help_line = ("%   m = mojolearn.Est(item1, item2, ..., Name, Value, ...) gives layers as the leading arguments "
                 "(one list, as 'layers', {item1, item2} sends; the core copies them);")
    assert help_line in with_[cls].splitlines()
    assert "varargs_param" not in without[schema] and "item1, item2" not in without[cls]
    assert [x for x in with_[schema].splitlines() if "s.varargs_param = 'layers';" not in x] == \
        without[schema].splitlines()
    assert [x for x in with_[cls].splitlines() if x != help_line] == without[cls].splitlines()


def test_sequence_of_gives_len_and_getitem_over_the_methods_answer():
    """Lane w664a (`sequence_lines`): the manifest's "sequence_of" (Sequential.layers) gives Python's len(model) and
    model[i] as MATLAB's protocol names, len and getitem (from 0, as every getitem here), over the answer's cell row;
    no "sequence_of": no such method."""
    text = render(manifest([_listed(varargs=False, sequence=True)]))[PKG + "Est.m"]
    assert "        function n = len(obj)\n" in text and "            n = numel(obj.layers());\n" in text
    assert ("        function v = getitem(obj, i)\n" in text and "            items = obj.layers();\n"
            "            v = items{i + 1};\n" in text)
    plain = render(manifest([dict(_listed(varargs=False, sequence=True), sequence_of=None)]))[PKG + "Est.m"]
    assert "function varargout = layers(obj, varargin)" in plain and "function n = len(obj)" not in plain


def test_arrays_the_core_writes_go_fresh_and_out_is_left():
    """Lane w682b: a function's arrays the core writes (the manifest's "inplace") are named in its spec, so
    Model.fresh_arrays lends a fresh array (an "overwrite" one zeros, any other one copy) and the copies of the
    arrays read then written are returned after the outputs ('returned', in 'output_names'); an optional in-place
    out= is no MATLAB argument (LEFT); a function the core writes nothing of carries none of the fields."""
    fill = {"path": "nn.fill_", "module": "nn", "name": "fill_", "doc": "F.",
            "signature": [{"name": "tensor", "array": True, "keyword_only": False},
                          {"name": "out", "array": True, "keyword_only": False}],
            "arrays": [{"name": "tensor", "dtypes": ["F32"], "rank": "any", "inplace": True, "overwrite": True},
                       {"name": "out", "dtypes": ["F32"], "rank": "any", "optional": True, "inplace": True}],
            "params": [], "outputs": [{"name": "result", "kind": "data"}]}
    clip = {"path": "nn.clip_", "module": "nn", "name": "clip_", "doc": "C.",
            "signature": [{"name": "grads", "array": True, "keyword_only": False}],
            "arrays": [{"name": "grads", "dtypes": ["F32"], "rank": "any", "list": True, "inplace": True}],
            "params": [], "outputs": [{"name": "total_norm", "kind": "data"}]}
    files = render(manifest([estimator()], functions=[fill, clip, _fn("nn.plain", "nn", "plain")]))
    spec = files[PKG + "+internal/ml_function_spec.m"]
    assert "'inplace', {{'tensor'}}, 'overwrite', {{'tensor'}}, 'returned', {cell(1, 0)}" in spec
    assert "'inplace', {{'grads'}}, 'overwrite', {cell(1, 0)}, 'returned', {{'grads'}}" in spec
    assert "'output_names', {{'total_norm', 'grads'}}" in spec
    assert "'positional', {{'tensor'}}" in spec
    header = files[PKG + "+internal/ml_generated.m"]
    assert "nn.fill_.out: out= (an array written in place): MATLAB writes no caller's array in place" in header
    assert spec.count("'inplace'") == 2
