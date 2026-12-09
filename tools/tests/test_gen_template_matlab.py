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
    return m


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
    assert "        function v = get.coef_(obj)\n            v = obj.attribute('coef_');" in text
    assert "        function varargout = kneighbors(obj, varargin)" in text
    assert "[varargout{1:max(nargout, 1)}] = obj.apply('kneighbors', varargin{:});" in text
    # the runtime's verbs are Model.m's, not generated
    assert "function varargout = predict(" not in text and "function varargout = fit(" not in text


def test_schema_file_types_and_method_forms():
    kn = method("kneighbors", outputs=[{"name": "distances", "kind": "rows"}, {"name": "indices", "kind": "rows"}],
                params=[{"name": "n_neighbors", "value": "int|None"}])
    text = render(manifest([estimator(methods=[fit(), kn])]))[PKG + "+internal/ml_schema_Est.m"]
    assert text.startswith("function s = ml_schema_Est()\n")
    assert "s.param_names = {'alpha'};" in text and "s.param_types = {'float'};" in text
    assert ("s.method_info{2} = struct('call', 'result', 'outputs', {{'distances', 'indices'}}, 'param_names', "
            "{{'n_neighbors'}}, 'param_types', {{'int|None'}}, 'positional', {{'X'}}, 'result_object', {cell(1, 0)}") in text
    # (ABI 14: no y_cols, nones or sentinels: y as given, None the core's presented form)
    assert "'y_cols'" not in text and "s.nones" not in text and "s.sentinel_names" not in text


def test_reserved_names_are_left_and_reachable():
    files = render(manifest([estimator(methods=[fit(), method("size")],
                                       attributes=[{"name": "Params", "shape": "", "rank": 0, "doc": "x"}])]))
    header = files[PKG + "+internal/ml_generated.m"]
    assert "Est.size: MATLAB: the name size is the runtime's; reach it with m.apply('size', ...)" in header
    assert "Est.Params: MATLAB: the name Params is the runtime's; read it with m.attribute('Params')" in header
    assert "function varargout = size(" not in files[PKG + "Est.m"]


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
    assert "mojolearn.Model.call_function('metrics.r2_score', spec, varargin{:});" in text
    assert "'positional', {{'y_true', 'y_pred'}}" in text
    assert "'array_ranks', [1, 12]" in text
    header = files[PKG + "+internal/ml_generated.m"]
    assert "metrics.r2_score.out: out= (out): MATLAB writes no caller's array in place" in header
    # lane forms-b: a C-only part is offered (y_true given as a struct of its parts), no longer LEFT
    assert "a C-only part of y_true" not in header
    assert "'part_names', {{'lengths'}}, 'part_of', {{'y_true'}}, 'part_ranks', [13]" in text
    assert "or a struct of its parts (lengths)" in text
    # a top-level function named as a module would shadow the package: the file is left, never the module
    assert PKG + "metrics.m" not in files
    assert "metrics: MATLAB: the name metrics is also +metrics's" in header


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


def test_stated_values_keep_their_kind():
    # an int is an int64 (an exact INT whatever the parameter's type); a whole float goes as Model.as_float (else the
    # gateway would send it as an INT where the parameter takes an int); a fraction and a non-finite as literals
    assert mt.stated_m("int", "3") == ("int64(3)", None)
    assert mt.stated_m("float", 2.0) == ("mojolearn.Model.as_float(2)", None)
    assert mt.stated_m("float", 0.5) == ("0.5", None)
    assert mt.stated_m("float", "inf") == ("Inf", None)
    assert mt.stated_m("None", "") == ("[]", None)
    # MATLAB holds [5] and 5 alike, a 1 x n matrix as a row vector: the case's rank is stated (Model.shaped), so a
    # list of one and a one-row matrix reach the core in the case's rank (audit-matlab)
    assert mt.stated_m("integers", [5]) == ("mojolearn.Model.shaped(int64([5]), [1])", None)
    assert mt.stated_m("array", [[1, 2, 3]]) == ("mojolearn.Model.shaped([1, 2, 3], [1, 3])", None)
    assert mt.stated_m("array", [[1, 2], [3, 4]]) == ("[1, 2; 3, 4]", None)
    assert mt.stated_m("array", [1, 2]) == ("[1, 2]", None)


def test_wrap_never_splits_a_quoted_text():
    items = ["a, b %d" % k for k in range(40)]
    text = mt.m_cellstr(items)
    for k in range(40):
        assert "'a, b %d'" % k in text


def test_conformance_case_values():
    conf = {"schema_hash": 7, "fixtures": {"shared": {"rows": 2, "cols": 1, "x": [0.0, 1.0], "y": [0.0, 1.0],
                                                      "y_codes": [0, 1]}},
            "estimators": [{"name": "Est", "fixture": "shared", "construct": [{"param": "n", "kind": "int",
                                                                               "value": 2}],
                            "refusal": {"param": "alpha", "kind": "float", "value": -1.5, "stage": "fit",
                                        "text": "ValueError: x"},
                            "unknown_keyword": "u", "labels": False, "targets": 0, "fit_form": 1},
                           {"name": "Est2", "fixture": "shared", "skip": "own_smoke"}]}
    est2 = estimator(name="Tup")
    conf["estimators"].append({"name": "Tup", "fixture": "shared",
                               "construct": [{"param": "r", "kind": "numbers", "value": [1.0]}],
                               "unknown_keyword": "u"})
    text = render(manifest([estimator(), est2]), conformance=conf)["matlab/mojolearn/tests/conformance_generated.m"]
    assert "e.construct = {'n', int64(2)};" in text
    assert "e.value = -1.5;" in text and "e.fit_form = 'y_only';" in text
    assert "'Est2', 'own_smoke'" in text
    assert "e.construct = {'r', mojolearn.Model.shaped([1], [1])};" in text
    # the replay's coverage list: every generated class (run_tests.m fails on one with neither a case nor a reason)
    assert "c.offered = {'Est', 'Tup'};" in text
    assert "c.fixtures.shared = struct('rows', 2, 'cols', 1, 'x', [0, 1]" in text


def test_function_cases_arrays_and_refusal():
    f = {"path": "f", "module": "", "name": "f", "doc": "F.",
         "signature": [{"name": "x", "array": True, "keyword_only": False}],
         "arrays": [{"name": "x", "dtypes": ["F64"], "rank": 2}], "params": [{"name": "k", "value": "int"}],
         "outputs": [{"name": "y", "kind": "array"}]}
    doc = {"schema_hash": 7, "functions": [{"function": "f", "unknown_keyword": "TypeError: u",
                                            "refusal": {"param": "k", "kind": "int", "value": "3", "text": "bad"},
                                            "cases": [{"source": "s", "values": [{"key": "k", "kind": "int",
                                                                                  "integer": 2}],
                                                       "arrays": [{"key": "x", "dtype": "F64", "rows": 2, "cols": 2,
                                                                   "data": [1, 2, 3, 0.1]},
                                                                  {"key": "t", "dtype": "TEXT", "rows": 2, "cols": 0,
                                                                   "data": ["a", "b"]}],
                                                       "expect": [{"name": "y", "values": [1.0], "tolerance": 0}]}]},
                                           {"function": "g", "skip": "C path: owed"}]}
    text = render(manifest([estimator()], functions=[f]), function_conformance=doc)[
        "matlab/mojolearn/tests/function_conformance_generated.m"]
    assert "k.values = {'k', int64(2)};" in text
    assert "arr(hex2num({" in text and ", [2, 2])" in text
    assert "{'a'; 'b'}" in text
    assert "f.refusal = struct('param', 'k', 'value', {int64(3)}, 'text', 'bad');" in text
    assert "f.skip = 'C path: owed';" in text
    assert "function a = arr(data, shape)" in text
    assert "fc.offered = {'f'};" in text  # the replay's coverage list (run_tests.m function_coverage)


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
    schema = files[PKG + "+internal/ml_schema_Est.m"]
    assert "s.container_names = {'fit_loop_', 'runs_', 'fitters_', 'graph_'};" in schema
    assert ("struct('container', 'tuple', 'types', {{'int', 'float'}}, 'rows', false, 'keys_from', '', "
            "'csr_shape', {cell(1, 0)}, 'split_by', '', 'split_minus', 0)") in schema
    assert "'rows', true" in schema
    assert "'container', 'dict', 'types', {{'int'}}, 'rows', false, 'keys_from', 'causes_'" in schema
    assert "'container', 'csr'" in schema and "'csr_shape', {{'rows', 'n_features_in_'}}" in schema
    assert "'container', struct('container', 'tuple', 'types', {{'int'}}" in schema
    # a method without a container keeps its struct as before (no 'container' field)
    assert schema.count("'container', struct(") == 1
    f = {"path": "prep.bin_edges", "module": "prep", "name": "bin_edges", "doc": "Edges.",
         "signature": [{"name": "x", "array": True, "keyword_only": False}],
         "arrays": [{"name": "x", "dtypes": ["F64"], "rank": 2}], "params": [],
         "outputs": [{"name": "edges", "kind": "array", "split_by": "n_bins", "split_minus": -1},
                     {"name": "n_bins", "kind": "array"}]}
    text = render(manifest([estimator()], functions=[f]))[PKG + "+prep/bin_edges.m"]
    assert "'output_names', {{'edges'}}" in text  # the lengths output leaves the answer
    assert "'container_names', {{'edges'}}, 'container_specs', {{struct('container', 'list'" in text
    assert "'split_by', 'n_bins', 'split_minus', -1)" in text
    assert "%   Outputs, in this order: edges" in text


def test_round2_method_keys():
    # lane forms-b round 2 (wiring-core's method keys): x_rank4 / fit_keywords_of / exog_rows in the doc, exog_rows in
    # method_info
    pred = method("predict", x_rank4=True)
    fitk = fit(fit_keywords_of="estimator")
    fc = method("forecast", inputs=("exog",), exog_rows={"series_from": "fitted_series_"})
    files = render(manifest([estimator(methods=[fitk, pred, fc])]))
    schema = files[PKG + "+internal/ml_schema_Est.m"]
    assert "'exog_series_from', 'fitted_series_'" in schema
    assert schema.count("'exog_series_from'") == 1
    assert "X may be an n x c x h x w array of images." in mt.method_doc(mt.plan.method_plan(pred))
    assert "fit keywords of the estimator given as estimator" in mt.method_doc(mt.plan.method_plan(fitk))
    assert "exog as Python takes it" in mt.method_doc(mt.plan.method_plan(fc))


def test_table_x_reads_the_plan():
    # lane forms-c (plan `x_table` / `text_x`, TABLE_FORM): a method whose X may be a table carries 'x_table', true in
    # its method_info (Model.method_args lays a table out with table_in only then); an admit method or an X of a stated
    # element type does not; the class doc says which variables a table may hold
    assert mt.plan.method_plan(method("predict"))["x_table"] is True
    assert mt.plan.method_plan(method("step", call="admit"))["x_table"] is False
    assert mt.plan.method_plan(method("encode", x_dtype="U8"))["x_table"] is False
    assert mt.plan.method_plan(method("sample", inputs=()))["x_table"] is False
    gb = estimator("GB", family="GBDT")
    files = render(manifest([estimator(), gb]))
    schema = files[PKG + "+internal/ml_schema_Est.m"]
    assert mt.method_info(mt.plan.method_plan(method("predict"))).endswith(", 'x_table', true)")
    assert "'x_table'" not in mt.method_info(mt.plan.method_plan(method("sample", inputs=())))
    assert "'x_table', true" in schema
    assert "X may be a table of numeric and logical variables" in files[PKG + "Est.m"]
    assert "cellstr, string and categorical variables as categories (cat_features)" in files[PKG + "GB.m"]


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
    text = render(manifest([estimator()], functions=[f]))[PKG + "+model_selection/cross_validate.m"]
    assert "'bool_outputs', {{'packed'}}" in text
    assert "'state_names', {{'estimator'}}, 'state_families', {{'estimator_family'}}" in text
    assert "'handle_names', {{'splitter'}}, 'handle_families', [37], 'handle_given', {{'cv'}}" in text
    assert "'split_by', 'indices_train_ends', 'split_minus', 0, 'split_ends', 1)" in text
    assert "'split_by', 'offsets', 'split_minus', 0, 'split_ends', 2)" in text
    assert "'output_names', {{'packed', 'estimator', 'splitter', 'indices_train', 'members'}}" in text


def test_named_value_param_documented():
    # lane forms-b (plan "named_value"): the gateway sends it by its "array" type; the doc says which forms
    p = {"name": "classes", "doc": "Classes.", "value": "array|None", "default": None, "keyword_only": True,
         "named_value": True}
    text = render(manifest([estimator(params=[p])]))[PKG + "Est.m"]
    assert "A cell of texts, an integer array (kept exact) or numbers." in text


def test_runtime_names_cover_the_forms():
    # lane forms-b: Model.m's new helpers are names no generated method or property may take
    for name in ("apply_plain", "attribute_plain", "contain", "split_outputs", "fold_pairs", "is_fold_pairs",
                 "datetimes", "typed_item", "typed_row", "cell_items", "exog_rows", "series_of", "function_forms"):
        assert name in mt.RUNTIME_NAMES


def test_never_raises_on_sparse_manifest():
    bare = {"name": "Bare", "doc": "", "role": "spec", "params": [], "methods": [], "attributes": [], "devices": [],
            "modes": []}
    files = mt.render({"estimators": [bare, {"name": "_bad", "role": "spec"}]}, {}, None)
    assert PKG + "Bare.m" in files
    assert "_bad" in files[PKG + "+internal/ml_generated.m"]


def test_position_params_go_one_based():
    # lane leftovers-b (Andrew, 2026-12-08: MATLAB is 1-based like Julia and R): a position parameter's value type
    # carries "positions", so the gateway sends it with MOJOLEARN_VALUE_BASE1 (the core shifts it)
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
    assert "[varargout{1:max(nargout, 1)}] = obj.apply('end', varargin{:});" in text
    assert "Its core name is `end`." in text
    assert "function varargout = end(" not in text


def test_keyword_attribute_renamed_reads_the_core_name():
    files = render(manifest([estimator(attributes=[{"name": "global", "shape": "", "rank": 0, "doc": "G."}])]))
    text = files[PKG + "Est.m"]
    assert "        global_  % G. Its core name is `global`." in text
    assert "        function v = get.global_(obj)\n            v = obj.attribute('global');" in text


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
    assert "mojolearn.Model.call_function('Cls.parameter_registry', spec, varargin{:});" in text


def test_case_insensitive_file_collision_left_in_words():
    files = render(manifest([estimator()], functions=[_fn("m.Foo", "m", "Foo"), _fn("m.foo", "m", "foo")]))
    assert PKG + "+m/Foo.m" in files and PKG + "+m/foo.m" not in files
    assert "one file per name, case-insensitively" in files[PKG + "+internal/ml_generated.m"]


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
