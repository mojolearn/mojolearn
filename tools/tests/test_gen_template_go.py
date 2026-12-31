# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the Go template's ABI 11 forms (lane W2-GEN, sub-lane T-GM): a tiny manifest per feature, rendered
by tools/ops/adapter_templates/go_template.py, the generated text checked for the form. No build, no Go, no core:
pure functions of their inputs.

    python3 -m pytest -q tools/tests/test_gen_template_go.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import copy
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import go_template  # noqa: E402
from adapter_templates import names, plan  # noqa: E402
import check_adapter_names  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402

ESTIMATORS = "go/mojolearn/estimators_generated.go"
FUNCTIONS = "go/mojolearn/functions_generated.go"
CONFORMANCE = "go/mojolearn/conformance_generated_test.go"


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


CONFORMANCE_DOC = {"schema_hash": 7, "fixture": {"rows": 2, "cols": 1, "x": [0.0, 1.0]}, "estimators": []}


def render(man, conformance=None, function_conformance=None):
    return go_template.render(man, conformance or CONFORMANCE_DOC, function_conformance)


def test_several_outputs_are_a_tuple_in_pythons_order():
    kn = method("kneighbors", "PREDICT", "rows", query=1, outputs=[
        {"name": "distances", "kind": "array", "dtype": "F32", "shape": "[n,k]", "role": "values"},
        {"name": "indices", "kind": "array", "dtype": "I64", "shape": "[n,k]", "role": "values"}])
    text = render(manifest([estimator(methods=[method(), kn])]))[ESTIMATORS]
    assert "(r0 *Matrix[float32], r1 *Matrix[int64], err error)" in text
    assert 'modelOf(e).callTuple(tKneighborsMethod, x, nil, opts)' in text
    assert 'outputs: []string{"distances", "indices"}' in text
    assert "SHARED NEED 2" not in text


def test_names_is_op_names_and_no_core_read():
    names = method("get_feature_names_out", "NAMES", "result", inputs=[], positional=[],
                   params=[{"name": "input_features", "value": "list|None", "default": None, "keyword_only": False,
                            "stage": "call", "doc": "Names.", "items": "text"}])
    text = render(manifest([estimator(methods=[method(), names])]))[ESTIMATORS]
    assert "op: opNames" in text
    assert "opByCore" not in text
    # lane g1-size2: get_feature_names_out is the runtime's namer mixin, bound to the method's data
    assert "\tnamer\n" in text and "namer{m, tGetFeatureNamesOutMethod}" in text
    assert "func (e *T) GetFeatureNamesOut(" not in text
    # (thin6-g1, fixed at the merge: keywords go by the table form Arg(name, v); no option function per keyword)
    assert "Texts(v...)" not in text


def test_load_only_where_the_model_file_serves_the_class():
    on = render(manifest([estimator(model_file=True, model_format="mojolearn-t-1")]))[ESTIMATORS]
    # (mrun-g1, fixed at the merge: the loader is one generic instantiation, `var LoadT = loadOf[T](tInfo)`)
    assert "var LoadT = loadOf[T](" in on and "mojolearn-t-1" in on
    off = render(manifest([estimator(model_file=False)]))[ESTIMATORS]
    assert "LoadT = " not in off and "func LoadT(" not in off
    old = render(manifest([estimator()]))[ESTIMATORS]   # an older manifest: no key, Load as before
    assert "var LoadT = loadOf[T](" in old


def test_every_class_has_its_wrapper_and_the_package_version():
    text = render(manifest([estimator("A"), estimator("B")], package_version="1.2.3"))[ESTIMATORS]
    # lane g1-size2: each class's info carries its wrap (runtime.go estimatorWrapper indexes them; no generated switch)
    assert "wrap: wrapAs[A]" in text and "wrap: wrapAs[B]" in text and "func estimatorWrapper" not in text
    assert "var estimatorInfos = []*estimatorInfo{\n\taInfo,\n\tbInfo,\n}" in text
    assert 'const PackageVersion = "1.2.3"' in text


def test_construct_input_data_fits_in_the_constructor():
    text = render(manifest([estimator(construct_input="data")]))[ESTIMATORS]
    # lane go-api (THE TYPED PARAMETER STRUCT): a class of no parameter takes no struct; its options by name, read once
    assert "func NewT(data Array, more ...Option) (*T, error)" in text
    assert "o_, err_ := paramOptions(nil, more)" in text
    ps = [{"name": "alpha", "value": "float", "default": 1.0, "keyword_only": True, "stage": "construct", "doc": "A."}]
    typed = render(manifest([estimator(construct_input="data", params=ps)]))[ESTIMATORS]
    assert "func NewT(data Array, p TParams, more ...Option) (*T, error)" in typed
    assert "o_, err_ := givenOptions(p, more)" in typed
    # ABI 14 (core-state row 28): the state and its fit on the data in ONE call (newModelBlock's x)
    assert 'm_, err_ := newModelBlock("T", o_, nil, nil, data)' in text
    assert "func (e *T) Fit(" not in text


def test_python_def_is_an_alias_constructor():
    text = render(manifest([estimator(python_def="make_t")]))[ESTIMATORS]
    assert "func MakeT(" in text and "return NewT(more...)" in text
    ps = [{"name": "alpha", "value": "float", "default": 1.0, "keyword_only": True, "stage": "construct", "doc": "A."}]
    typed = render(manifest([estimator(python_def="make_t", params=ps)]))[ESTIMATORS]
    assert "func MakeT(p TParams, more ...Option) (*T, error) { return NewT(p, more...) }" in typed


def test_the_constructor_takes_one_typed_parameter_struct():
    # lane go-api (brief go-typed: Go's parameters are checked by the compiler again, in compact form): ONE struct per
    # estimator, one line per parameter (Opt of its Go type, the core's name in the tag, doc and default in the
    # trailing comment, gofmt's columns), declared beside the type; the runtime reads it once per type (paramsOf);
    # no table, no option functions
    ps = [{"name": "alpha", "value": "float", "default": 1.0, "keyword_only": True, "stage": "construct",
           "doc": "Strength."},
          {"name": "seed", "value": "int|None", "default": None, "keyword_only": True, "stage": "construct",
           "doc": "Seed."}]
    text = render(manifest([estimator(params=ps)]))[ESTIMATORS]
    assert ("type T struct {\n\t*Model\n\tcloner[T]\n}\ntype TParams struct {\n"
            "\tAlpha Opt[float64] `ml:\"alpha\"` // Strength. Default: 1.0.\n"
            "\tSeed  Opt[int]     `ml:\"seed\"`  // Seed. Default: None.\n}\n\nfunc (e *T) bind(") in text
    assert "ParamTable" not in text and "Set(name, v) gives one by name" in text
    # thin5-g1 (D3) / lane mrun-g1: the common constructors are the runtime's generic ones, one instantiation each, one
    # line apiece, consecutive and documented once in the type's doc (the call form NewT(TParams{...}))
    assert ("\nvar NewT = newOf[T, TParams](tInfo)\nvar RestoreT = restoreOf[T](tInfo)\nvar LoadT = loadOf[T](tInfo)\n"
            "var LoadTFile = loadFileOf[T](tInfo)\n") in text
    assert "func NewT(" not in text and "func RestoreT(" not in text and "// LoadT makes" not in text
    assert "NewT checks the parameters given now" in text and "RestoreT makes it again" in text
    # lane g1-size2 (THE MIXINS): bind fills the struct; no base, Clone or SetParams of the type's own (the embedded
    # Model's SetParams reads info.params, the struct's packed form)
    assert "func (e *T) bind(m *Model) {\n\t*e = T{m, cloner[T]{m}}\n}" in text
    assert "params: paramsOf[TParams], wrap: wrapAs[T], fit: tFitMethod" in text
    for gone in ("func (e *T) SetParams(", "func (e *T) base()", "func (e *T) Clone()"):
        assert gone not in text, gone
    # every generated method reads its model through modelOf (runtime.go), which reads the struct's FIRST field: a nil
    # receiver gets the runtime's nil-model refusal, Fit's included, with no guard of a method's own
    assert ("func (e *T) Fit(x Array, opts ...CallOption) error {\n"
            "\treturn errOf(modelOf(e).fit(tFitMethod, x, nil, opts))\n}") in text
    assert "if e == nil" not in text and "e.base()" not in text
    assert "type T struct {\n\t*Model\n" in text
    assert "func TAlpha(" not in text and "func TSeedNone(" not in text
    # a required parameter stays New's typed argument, before the struct
    req = dict(ps[0], name="n", value="int", required=True, default=None)
    text = render(manifest([estimator(params=[req] + ps)]))[ESTIMATORS]
    assert ('func NewT(n int, p TParams, more ...Option) (*T, error) { return newFrom[T](tInfo, '
            '[]Option{With("n", Int(int64(n)))}, p, more) }') in text.replace("{\n\treturn", "{ return").replace(
                ")\n}", ") }")


def test_struct_fields_upper_and_decimal_and_a_clash_fails():
    # the constructor options' case rule (d / D) and a big integer's second field; two parameters of one field name
    # fail (the estimator LEFT in words, never a field dropped)
    ps = [plan.param_plan({"name": n, "value": "int", "default": 0, "doc": n}) for n in ("d", "D")]
    ps.append(plan.param_plan({"name": "seed", "value": "int", "default": 0, "doc": "S.", "lent_text": True}))
    fields = [(f, ty, core, opt) for f, ty, core, opt, _doc in go_template.struct_fields(ps)]
    assert fields == [("D", "int", "d", ""), ("DUpper", "int", "D", ""), ("Seed", "int", "seed", ""),
                      ("SeedDecimal", "string", "seed", "decimal")]
    clash = [plan.param_plan({"name": n, "value": "int", "default": 0, "doc": n}) for n in ("n_iter", "n_iter_")]
    import pytest
    with pytest.raises(ValueError, match="both give the struct field NIter"):
        go_template.struct_fields(clash)


def test_result_object_is_a_struct_of_reads():
    attrs = [{"name": n, "dtype": "F64", "rank": 1, "shape": "[n]", "doc": n + "."} for n in ("observed", "trend")]
    fit = method(result_object={"class": "DecomposeResult", "attributes": ["observed", "trend"]})
    text = render(manifest([estimator(methods=[fit], attributes=attrs)]))[ESTIMATORS]
    assert "type DecomposeResult struct {\n\tObserved []float64\n\tTrend    []float64\n}" in text
    assert "func (e *T) Fit(x Array, opts ...CallOption) (*DecomposeResult, error) {" in text
    # lane adopt-go-cpp (core-forms B2): the fit's one call answers the object; its fields read from that answer
    assert "\tanswer, _, err := modelOf(e).callDynamic(tFitMethod, x, nil, opts)" in text
    assert "func (e *T) tDecomposeResultOf(answer Outputs) (*DecomposeResult, error) {" in text
    assert 'if r.Observed, err = resultVector[float64](answer, "observed"); err != nil {' in text


def test_compose_attribute_and_none_attribute():
    attrs = [{"name": "n_iter_", "dtype": "I64", "rank": 0, "shape": "[]", "doc": "Iterations."},
             {"name": "monitor_", "compose": {"class": "Monitor", "fields": {"iter": "n_iter_"},
                                              "params": {"tol": "tol"}}, "doc": "The monitor."},
             {"name": "gone_", "none": True, "dtype": "F64", "doc": "Always None."}]
    text = render(manifest([estimator(attributes=attrs)]))[ESTIMATORS]
    # audit adopt-go-cpp (core-forms B1): ONE Present of the attribute, each field the answer's Output of its Python key
    assert "type Monitor struct {\n\tIter Output\n\tTol  Output\n}" in text
    assert "func (e *T) tMonitorOf() (*Monitor, error) {" in text
    assert '\tanswer, err := modelOf(e).Present("monitor_")' in text
    assert '\tr.Iter, _ = answer.Get("iter")' in text and '\tr.Tol, _ = answer.Get("tol")' in text
    assert 'modelOf(e).Param("tol")' not in text and "e.NIter()" not in text
    assert "func (e *T) GoneUnderscore" not in text
    assert "func (e *T) Gone() (Array, error) { return nil, nil }" in text


def test_shared_attribute_is_its_mixin_after_the_model():
    # lane go-mixins: a shared fitted attribute is its runtime_mixins.go accessor (no generated method), embedded after
    # *Model so modelOf's first-field read holds (the regex still matched e.base() and every accessor was written out)
    attrs = [{"name": "n_features_in_", "dtype": "I64", "rank": 0, "shape": "[]", "doc": "Features."},
             {"name": "coef_", "dtype": "F32", "rank": 1, "shape": "[d]", "doc": "C."}]
    text = render(manifest([estimator(attributes=attrs)]))[ESTIMATORS]
    assert ("type T struct {\n\t*Model\n\tcloner[T]\n\tnFeaturesInScalar[int64]\n\tcoefVector[float32]\n}") in text
    assert "*e = T{m, cloner[T]{m}, nFeaturesInScalar[int64]{m}, coefVector[float32]{m}}" in text
    assert "func (e *T) NFeaturesIn(" not in text and "func (e *T) Coef(" not in text


def test_state_attribute_gives_typed_estimators():
    attrs = [{"name": "best_estimator_", "state": True, "dtype": "F64", "doc": "The best."}]
    text = render(manifest([estimator(attributes=attrs)]))[ESTIMATORS]
    assert "func (e *T) BestEstimator() ([]Estimator, error) {" in text
    assert 'modelOf(e).TypedEstimators("best_estimator_")' in text


def test_keyword_inputs_and_array_keywords_are_values():
    fit = method(inputs=[x_input(), {"name": "exog", "dtype": "F32", "shape": "[n,e]"},
                         {"name": "lengths", "dtype": "I64", "shape": "[s]"}],
                 params=[{"name": "weights", "value": "list|None", "default": None, "keyword_only": True,
                          "stage": "fit", "doc": "W.", "items": "number"}])
    text = render(manifest([estimator(methods=[fit])]))[ESTIMATORS]
    assert 'Keyword("exog", MatrixValue(m))' in text
    assert 'Keyword("lengths", Integers(v...))' in text
    # lane go-api (THE TYPED PARAMETER STRUCT): a method's keywords are one struct <T><Method>Args (Args; Arg by name),
    # read through methodInfo.args; an array of numbers is a []float64 field (a VectorValue in a method's Args)
    assert '\ntype TFitArgs struct {\n\tWeights Opt[[]float64] `ml:"weights"` // W. Default: None.\n}\n' in text
    assert "args: argsOf[TFitArgs]}" in text
    assert "func TFitWeights(" not in text and "Keywords" not in text


def test_protocol_call_and_public_name():
    call = method("__call__", "PREDICT", "rows", protocol="call")
    run = method("fit", python_name="run")
    text = render(manifest([estimator(methods=[run, call])]))[ESTIMATORS]
    assert "func (e *T) Call(x Array" in text
    assert "func (e *T) Run(x Array" in text


def function(name="f", arrays=None, outputs=None, params=None, **kw):
    arrays = arrays if arrays is not None else [{"name": "a", "rank": 1, "dtypes": ["F64"]}]
    f = {"name": name, "module": "m", "path": "m." + name, "doc": "F.", "c_pending": None,
         "signature": [{"name": a["name"], "array": True} for a in arrays], "params": params or [],
         "arrays": arrays, "outputs": outputs or [{"name": "out", "kind": "array", "dtype": "F64"}]}
    f.update(kw)
    return f


def test_dst_of_is_the_callers_array():
    f = function(params=[{"name": "out", "value": "array|None", "default": None, "keyword_only": True,
                          "stage": "call", "doc": "Out.", "dst_of": "out"}])
    text = render(manifest(functions=[f]))[FUNCTIONS]
    assert 'func MFOut(a Array) Option { return Dst("out", a) }' in text


def test_array_lists_and_any_rank():
    arrays = [{"name": "xs", "rank": "any", "dtypes": ["F64"], "list": True},
              {"name": "named", "rank": [2, 3], "dtypes": ["F32"], "list": True, "named": True}]
    f = function(arrays=arrays, outputs=[{"name": "y", "kind": "array", "dtype": "as_item", "list": True}])
    text = render(manifest(functions=[f]))[FUNCTIONS]
    assert "func MF(xs []Array, named []NamedArray, opts ...Option) (Outputs, error)" in text
    assert 'arrays_ = appendList(arrays_, "xs", xs, rankAsGiven)' in text
    assert 'arrays_ = appendNamed(arrays_, "named", named, rankAsGiven)' in text
    # (thin-g1 audit: the runtime's `lists` flag is deleted; a list output is one nested Output)
    assert 'lists: true' not in text
    # lane last-g1 (core11): a named list's item of Name "" is unnamed (the runtime's appendNamed), said in the docs;
    # a per_item output stating one_item_itself says its one-array form
    assert 'Name "" an unnamed item' in text
    f = function(arrays=arrays[1:], outputs=[{"name": "r", "kind": "data", "dtype": "as_item", "per_item": "named",
                                              "one_item_itself": True}])
    text = render(manifest(functions=[f]))[FUNCTIONS]
    assert "r (data; one unnamed array given: the array itself)" in text


def test_part_of_is_the_record_sent_as_its_parts():
    # lane forms-a (parity-large-a W-b): the whole is an Array or a Record; a Record's fields go as the parts
    arrays = [{"name": "a", "rank": 1, "dtypes": ["F64"], "optional": True},
              {"name": "b", "rank": 1, "dtypes": ["I64"], "part_of": "a", "optional": True}]
    text = render(manifest(functions=[function(arrays=arrays)]))[FUNCTIONS]
    assert "// LEFT: m.f:" not in text
    assert "func MF(a any, opts ...Option) (Outputs, error) {" in text
    assert '\twholeA_, err := wholeOf(a, "a")' in text
    assert '\tarrays_ = append(arrays_, fnArray{"a", wholeA_, 1})' in text
    assert '\tarrays_ = append(arrays_, fnArray{"b", partOf(a, "b"), 1})' in text


def test_containers_are_gos_slices_maps_and_csr():
    # lane forms-a (plan.container_of): the same plan entry Python / Julia / R render
    attrs = [{"name": "fit_loop_", "container": "tuple", "item_types": ["int", "float"], "dtype": "F64", "rank": 1,
              "shape": "[2]", "doc": "Loop."},
             {"name": "loss_curve_", "container": "list", "item_types": ["float"], "dtype": "F32", "rank": 1,
              "shape": "[i]", "doc": "Losses."},
             {"name": "runs_", "container": "tuple", "container_rows": True, "item_types": ["int", "int", "float"],
              "dtype": "F64", "rank": 2, "shape": "[r,3]", "doc": "Runs."},
             {"name": "ci_labels_", "container": "tuple", "dtype": "text", "rank": 1, "shape": "[c]", "doc": "L."},
             {"name": "causes_", "dtype": "I64", "rank": 1, "shape": "[k]", "doc": "Causes."},
             {"name": "fitters_", "container": "dict", "keys_from": "causes_", "item_types": ["int"], "state": True,
              "dtype": "I64", "shape": "scalar", "doc": "Fitters."},
             {"name": "graph_", "container": "csr", "csr_shape": ["n_", "n_"], "list": True, "dtype": "F32",
              "rank": 1, "shape": "[k]", "doc": "Graph."}]
    text = render(manifest([estimator(attributes=attrs)]))[ESTIMATORS]
    # lane adapters-thin (K4, plan attribute "nested"): every container the core writes is ONE nested read
    for go, name in (("LossCurve", "loss_curve_"), ("Runs", "runs_"), ("CiLabels", "ci_labels_"), ("Graph", "graph_")):
        assert ('func (e *T) %s() (Output, error) { return attributeNested(modelOf(e), "%s") }' % (go, name)) in text
    # lane g1-size2: fit_loop_ is the runtime's fitLoopAttr mixin
    assert "\tfitLoopAttr\n" in text and "fitLoopAttr{m}" in text and "func (e *T) FitLoop(" not in text
    assert "attributeTuple" not in text and "csrAttribute" not in text
    # a state attribute keyed by another (plan "keyed_states"): the core's one answer (lane adopt-go-cpp, core-forms B1:
    # runtime_forms.go keyedStates over mojolearn_estimator_present; was the keys read, the states read and dictOf)
    # (three lines: header 50 + body 49 = 99 columns, past go_template._ONE_LINE_MAX, 95)
    assert ('func (e *T) Fitters() (map[int64]Estimator, error) {\n'
            '\treturn keyedStates[int64](modelOf(e), "fitters_")\n}\n') in text
    assert "attributeItems[int64](modelOf(e), \"causes_\")" not in text


def test_function_outputs_split_and_container():
    # lane adapters-thin (K3): the split output is the core's (nested), its sizes output the core's (not offered); lane
    # thin6-g1 (thin6-core M1): a container output is no form of the adapter's (the core nests it: plan "nested")
    outputs = [{"name": "edges", "kind": "data", "dtype": "F32", "split_by": "n_bins", "split_minus": 1},
               {"name": "n_bins", "kind": "data", "dtype": "I64"},
               {"name": "band", "kind": "array", "dtype": "F64", "container": "tuple", "item_types": ["float"]}]
    text = render(manifest(functions=[function(outputs=outputs)]))[FUNCTIONS]
    assert 'forms: []outputForm{{name: "edges", nested: true}, {name: "n_bins", sizes: true}' in text
    assert "container:" not in text and "items: []string" not in text


def test_one_state_output_returns_the_model_of_its_class():
    # audit w632a (read_h5ad's adata): ONE new state returns the caller's model, of its generated type when estimators_go
    # made it, else the Estimator of its class; never the Outputs the caller had to take it from
    state = {"name": "adata", "kind": "state", "dtype": "I64", "family": "X", "kind_name": "T"}
    text = render(manifest([estimator()], functions=[function(outputs=[state])]))[FUNCTIONS]
    assert "func MF(a Array, opts ...Option) (*T, error) {" in text
    assert "\tanswer_, err_ := fnMF.call(" in text
    assert '\treturn stateAs[*T](answer_, "adata")' in text
    assert "// It returns the new T adata (a model of its class, owned by the caller)." in text
    other = dict(state, kind_name="NotMade")
    text = render(manifest([estimator()], functions=[function(outputs=[other])]))[FUNCTIONS]
    assert "func MF(a Array, opts ...Option) (Estimator, error) {" in text
    assert '\treturn stateAs[Estimator](answer_, "adata")' in text
    # a state beside other outputs: the Outputs, as before
    two = [state, {"name": "count", "kind": "scalar", "dtype": "I64"}]
    text = render(manifest([estimator()], functions=[function(outputs=two)]))[FUNCTIONS]
    assert "func MF(a Array, opts ...Option) (Outputs, error) {" in text and "stateAs" not in text


def test_round2_bool_outputs():
    # lane thin6-g1 (thin6-core M3): a flag is the core's BOOL scalar, read by its dtype word: no form
    f = function(outputs=[{"name": "converged", "kind": "scalar", "dtype": "I64", "text": "bool"}])
    text = render(manifest(functions=[f]))[FUNCTIONS]
    assert "boolean: true" not in text


def test_round2_state_family_and_handle_family():
    outputs = [{"name": "estimator", "kind": "data", "dtype": "I64", "state_family": "estimator_family"},
               {"name": "estimator_family", "kind": "data", "dtype": "I64"},
               {"name": "cv", "kind": "scalar", "dtype": "I64", "handle_family": 7, "given_param": "cv"}]
    text = render(manifest(functions=[function(outputs=outputs)]))[FUNCTIONS]
    # lane thin3-g1 (rows 16-17): the core answers the states as (family, handle) rows; the families output leaves
    assert '{name: "estimator", stateRows: true}' in text
    assert '{name: "estimator_family", sizes: true}' in text
    assert '{name: "cv", handle: true, handleFamily: 7, given: "cv"}' in text


def test_split_ends_are_the_cores():
    # lane adapters-thin (K3 (a)): the cut, its ends and offsets are the core's; the adapter reads the output whole
    outputs = [{"name": "members", "kind": "data", "dtype": "I64", "split_by": "offsets", "split_ends": "offsets"},
               {"name": "offsets", "kind": "data", "dtype": "I64"}]
    text = render(manifest(functions=[function(outputs=outputs)]))[FUNCTIONS]
    assert '{name: "members", nested: true}' in text and '{name: "offsets", sizes: true}' in text
    assert "ends:" not in text and "by:" not in text


def test_round2_x_rank4():
    text = render(manifest([estimator(methods=[method(x_rank4=True)])]))[ESTIMATORS]
    assert "X may be a rank-4 *Tensor (n x c x h x w" in text and "MOJOLEARN_INPUT_X4" in text


def test_x_table_reads_the_plan_key():
    # lane forms-c: a method whose plan says x_table documents the *Table X; an X of a stated element type does not
    text = render(manifest([estimator(methods=[method()])]))[ESTIMATORS]
    # (g1-size2, fixed at the merge: said once on the type, naming the methods; mixin methods carry no doc)
    assert "may be a *Table (Numbers, Texts, Categorical columns; MOJOLEARN_X_TABLE)" in text
    typed = render(manifest([estimator(methods=[method(x_dtype="I64")])]))[ESTIMATORS]
    assert "may be a *Table" not in typed


def test_round2_fit_keywords_of():
    text = render(manifest([estimator(methods=[method(fit_keywords_of="estimator")])]))[ESTIMATORS]
    assert "a fit keyword of the estimator given as estimator (Python's **fit_params)" in text


def test_round2_exog_goes_as_given():
    # lane runtime-decisions: the core lays exog out from any rank; no "exog_rows" doc line is left
    fit = method(inputs=[x_input(), {"name": "exog", "dtype": "F32", "shape": "[n,e]"}])
    text = render(manifest([estimator(methods=[fit])]))[ESTIMATORS]
    assert "exog goes as the core's rows" not in text


def test_core_containers_are_read_nested():
    # thin5-g1 (after thin4-core D1 e): the core writes records / named / ragged / rows_tuple nested for every language;
    # Go reads them through its one nested reader (Output, attributeNested), no flat read
    for container in ("named", "ragged", "rows_tuple"):  # ("records" retired: audit w540-p4a)
        attrs = [{"name": "last_state", "container": container, "item_keys": ["a", "b"], "dtype": "F64", "rank": 1,
                  "shape": "[2]", "doc": "S."}]
        text = render(manifest([estimator(attributes=attrs)]))[ESTIMATORS]
        assert 'func (e *T) LastState() (Output, error) { return attributeNested(modelOf(e), "last_state") }' in text, \
            container
        assert 'attributeVector[float64](modelOf(e), "last_state")' not in text, container


def test_named_value_is_a_value_kept_as_given():
    p = {"name": "classes", "value": "array|None", "default": None, "keyword_only": True, "stage": "fit",
         "doc": "Classes.", "named_value": True}
    text = render(manifest([estimator(params=[p])]))[ESTIMATORS]
    # lane thin6-g1: sent as the Value given (ParamValue); lane go-api (audit): the table row is the typed struct's
    # field now, an Opt[Value] (kept as given: Integers, Texts or VectorValue), the core's name in its tag
    assert '\ntype TParams struct {\n\tClasses Opt[Value] `ml:"classes"` // Classes. Default: None.\n}\n' in text
    assert "ParamValue" not in text


def test_no_case_file_and_no_path_index_are_generated_and_the_typed_forms_test_is():
    # (2026-12-14: the Go conformance runner and its path index `functionsByPath` are deleted: the Go adapter's test
    # is its forms test over the stub library; the template writes stub_forms_typed_test.go, the generated typed
    # entries one per signature shape)
    files = render(manifest(functions=[function()]))
    assert CONFORMANCE not in files
    assert "functionsByPath" not in files[FUNCTIONS]
    assert "go/mojolearn/stub_forms_typed_test.go" in files
    assert files["go/mojolearn/stub_forms_typed_test.go"].startswith("//go:build mojolearn_stub_forms\n")


def test_a_broken_manifest_entry_never_raises():
    broken = estimator("Odd", methods=[method(positional=None)])
    weird = copy.deepcopy(broken)
    weird["name"] = "lower"
    files = render(manifest([broken, weird, estimator("Fine")]))
    assert "// LEFT: Odd:" in files[ESTIMATORS] and "// LEFT: lower:" in files[ESTIMATORS]
    assert "var NewFine = newPlainOf[Fine](fineInfo)" in files[ESTIMATORS]


# ---- lane adapter-names: the one name rule (adapter_templates/names.py) and the generator's name check


def test_a_reserved_word_argument_takes_arg():
    f = function(arrays=[{"name": "range", "rank": 1, "dtypes": ["F64"]}],
                 signature=[{"name": "range", "array": True}])
    text = render(manifest(functions=[f]))[FUNCTIONS]
    assert "// LEFT: m.f:" not in text
    assert "func MF(rangeArg " in text
    assert "(range " not in text


def test_a_dotted_function_gives_a_legal_exported_name():
    f = function("Cls.method", module="", path="Cls.method")
    text = render(manifest(functions=[f]))[FUNCTIONS]
    assert "func ClsMethod(" in text
    assert "// ClsMethod is Cls.method:" in text
    assert names.legal("go", "ClsMethod", "function") is None


def test_a_function_with_the_name_of_an_option_takes_a_suffix():
    # lars_path's parameter `Gram` and lars_path_gram: the option keeps its name, no function is left out
    param = {"name": "Gram", "value": "int", "default": 1, "keyword_only": True, "stage": "call", "doc": "G."}
    man = manifest(functions=[function("path", params=[param]), function("path_gram", params=[dict(param, name="n")])])
    text = render(man)[FUNCTIONS]
    assert "// LEFT" not in text
    assert "func MPathGram(v int64) Option" in text and "func MPathGramFunction(a Array, " in text
    assert "// MPathGramFunction is m.path_gram:" in text and "func MPathGramFunctionN(v int64) Option" in text
    plans = plan.build_plans(man, CONFORMANCE_DOC, None)
    assert check_adapter_names.check_identifiers("go", list(go_template.identifiers(plans))) == []
    entry = next(e for e in go_template.view_entries(plans) if e["path"] == "m.path_gram")
    assert entry["functions"] == {"m.path": "MPath", "m.path_gram": "MPathGramFunction"}


def test_a_class_with_a_runtime_name_takes_a_suffix():
    text = render(manifest([estimator("Nested")]))[ESTIMATORS]
    assert "// LEFT" not in text and "type NestedEstimator struct {" in text and 'name: "Nested"' in text


def test_a_non_identifier_estimator_name_is_renamed_and_documented():
    text = render(manifest([estimator("make_thing")]))[ESTIMATORS]
    assert "type MakeThing struct {\n\t*Model\n\tcloner[MakeThing]\n" in text
    assert "// Its core name is `make_thing`." in text
    assert 'name: "make_thing", wrap: wrapAs[MakeThing]' in text
    assert "var NewMakeThing = newPlainOf[MakeThing](makeThingInfo)" in text


def test_names_colliding_after_pascal_and_illegal_names_fail_the_check():
    rows = [("package", "function", "fit_predict", go_template.pascal("fit_predict")),
            ("package", "function", "fitPredict", go_template.pascal("fitPredict"))]
    failures = check_adapter_names.check_identifiers("go", rows)
    assert len(failures) == 1 and "collides" in failures[0] and "FitPredict" in failures[0]
    failures = check_adapter_names.check_identifiers("go", [("args:func:f", "param", "len", "len"),
                                                            ("package", "function", "type", "type")])
    assert len(failures) == 2
    assert "predeclared" in failures[0] and "reserved" in failures[1]


def test_identifiers_of_a_manifest_pass_the_name_check():
    est = estimator("Est", methods=[method(), method("transform", "TRANSFORM", "rows")],
                    attributes=[{"name": "coef_", "dtype": "F32", "rank": 1, "shape": "[d]", "doc": "C."}])
    fns = [function(arrays=[{"name": "range", "rank": 1, "dtypes": ["F64"]}],
                    signature=[{"name": "range", "array": True}]),
           function("Cls.method", module="", path="Cls.method")]
    man = manifest([est, estimator("make_thing")], functions=fns)
    plans = plan.build_plans(man, CONFORMANCE_DOC, None)
    rows = list(go_template.identifiers(plans))
    emitted = {(r[0], r[3]) for r in rows}
    assert ("package", "ClsMethod") in emitted and ("package", "MakeThing") in emitted
    assert ("args:func:m.f", "rangeArg") in emitted
    assert ("type:Est", "Transform") in emitted
    assert check_adapter_names.check_identifiers("go", rows) == []
    # deterministic: the same names twice
    assert rows == list(go_template.identifiers(plan.build_plans(man, CONFORMANCE_DOC, None)))


def admit(name, arrays):
    return {"name": name, "op": "CALL", "call": "admit", "params": [], "inputs": [], "positional": [],
            "arrays": [{"name": a, "dtypes": ["F32"]} for a in arrays], "output": {"form": "result"},
            "outputs": [{"name": "out", "kind": "tensor"}]}


def test_a_named_block_sends_every_declared_array():
    """lane fix-cpp-args (2026-12-10): SplitConformalRegressor.Fit(xTrain, yTrain, fitParamsArrays) sent only the
    fitParamsArrays map; the declared arrays are now one Array each under their core names, the map's entries after."""
    fit_ = admit("conformalize", [])  # (beside the estimator's own fit)
    fit_["arrays"] = [{"name": "X_train", "dtypes": ["F32"]}, {"name": "y_train", "dtypes": ["F32"]},
                      {"name": "fit_params_arrays", "dtypes": ["F32"], "variadic": True, "optional": True,
                       "dict_of": "fit_params"}]
    fit_["arrays_named"] = True
    text = render(manifest([estimator("Conf", methods=[method(), fit_])]))[ESTIMATORS]
    assert "xTrain Array, yTrain Array, fitParamsArrays map[string]Array" in text
    assert "\tarrs_, keys_ := []Array(nil), []string(nil)\n" in text
    # (audit fix-cpp-args: a required one keeps its slot even when nil: the core reads X_train / y_train by position)
    assert '\tarrs_, keys_ = append(arrs_, xTrain), append(keys_, "X_train")\n' in text
    assert '\tarrs_, keys_ = append(arrs_, yTrain), append(keys_, "y_train")\n' in text
    assert "appendNamedArray(arrs_, keys_, \"X_train\"" not in text


def test_a_per_output_output_returns_the_nested_output():
    """Lane w651 (audit w651a's test): an admit method whose one output is PER-OUTPUT (ImportedProgram.Run's
    `outputs`) answers the core's nested list (core/member_result.mojo member_result_per_output_list: "outputs.<k>"),
    so its Go method returns the nested Output (Items), never the empty o.Array of the single-output branch."""
    run = admit("run", [])
    run["arrays"] = [{"name": "arrays", "dtypes": ["F32"], "variadic": True}]
    run["arrays_named"] = True
    run["outputs"] = [{"name": "outputs", "kind": "data", "dtype": "F32", "rank": "any", "per_output": True}]
    text = render(manifest([estimator("Prog", methods=[method(), run])]))[ESTIMATORS]
    head = next(line for line in text.splitlines() if line.startswith("func (e *Prog) Run("))
    assert head.endswith(" (Output, error) {"), head
    assert ('\treturn modelOf(e).admitOutput("outputs", progRunMethod, arrs_, keys_, []admitOut{{kind: "data"}}, opts)\n'
            in text)
    # (lane w929) a named block of one list is the caller's map, its entries under their names
    assert "\tarrs_, keys_ := namedArrays(arrays)\n" in text


def test_an_admit_method_is_one_call_and_its_one_output():
    """Each single-output kind is one line over runtime_admit.go's helper of that kind; the Go types stay as they were."""
    want = {"tensor": ("(int64, error)", "admitWord(%s)"), "int": ("(int64, error)", "admitWord(%s)"),
            "state": ("(Estimator, error)", "admitState(%s)"), "scalar": ("(float64, error)", "admitValue(%s)"),
            "none": ("error", "errOf(%s)"), "self": ("(*Est, error)", "selfOr(e, errOf(%s))"),
            "data": ("(Array, error)", None)}
    runtime = "".join((ROOT / "go" / "mojolearn" / name).read_text() for name in ("runtime_admit.go", "runtime_params.go"))
    for kind, (ret, body) in want.items():
        m = admit("run", ["a"])
        m["outputs"] = [{"name": "out", "kind": kind, "dtype": "F32"}]
        text = render(manifest([estimator("Est", methods=[method(), m])]))[ESTIMATORS]
        out = '{kind: "state", class: ""}' if kind == "state" else '{kind: "%s"}' % kind
        given = "estRunMethod, []Array{a}, nil, []admitOut{%s}, opts" % out
        answer = 'modelOf(e).admitArray("out", %s)' % given if body is None else body % (
            "modelOf(e).callAdmit(%s)" % given)
        assert "func (e *Est) Run(a Array, opts ...CallOption) %s {\n\treturn %s\n}\n" % (ret, answer) in text, kind
        helper = answer.split("(e).")[1].split("(")[0] if body is None else answer.split("(")[0]
        assert "func %s" % helper in runtime or ") %s(" % helper in runtime, helper


def test_the_functions_data_stand_together_before_the_functions():
    fs = [function(), dict(function(), path="m.g", name="g")]
    text = render(manifest(functions=fs))[FUNCTIONS]
    assert 'var fnMF = &function{path: "m.f"}\nvar fnMG = &function{path: "m.g"}\n\n// MF is m.f: ' in text


def test_a_named_block_optional_array_is_left_out_when_nil():
    """MoEBlock.SetWeights(router, gateUpProj, downProj): any of them; a nil one sends nothing (the core reads this
    block by name)."""
    sw = admit("set_weights", [])
    sw["arrays"] = [{"name": n, "dtypes": ["F32"], "optional": True} for n in ("router", "gate_up_proj", "down_proj")]
    sw["arrays_named"] = True
    text = render(manifest([estimator("Moe", methods=[method(), sw])]))[ESTIMATORS]
    assert '\tarrs_, keys_ = appendNamedArray(arrs_, keys_, "router", router)\n' in text
    assert '\tarrs_, keys_ = appendNamedArray(arrs_, keys_, "down_proj", downProj)\n' in text
    assert go_template.unused_parameters(text) == []


def test_a_named_parameter_the_body_never_reads_fails_generation():
    import pytest

    dropped = "\n".join([
        "// Fit takes xTrain; the \"X_train\" key alone is not a use",
        "func (e *Conf) Fit(xTrain map[string]Array, fitParamsArrays map[string]Array, opts ...CallOption) error {",
        "\tarrs_, keys_ := namedArrays(fitParamsArrays) // xTrain",
        '\tkeys_ = append(keys_, "xTrain")',
        "\treturn modelOf(e).callAdmit(m, arrs_, keys_, opts)",
        "}",
        "func pair(a, b Array) (Array, error) { return a, nil }",
        "func keep(Array, error) {}",
        "func (e *Conf) Name() string { return \"x\" }"])
    assert go_template.unused_parameters(dropped) == [(2, "Fit", "xTrain"), (7, "pair", "b")]
    with pytest.raises(go_template.UnusedParameter, match=r"line 2 Fit\(\.\.\. xTrain \.\.\.\)"):
        go_template.no_unused_parameters("estimators_generated.go", dropped)
    used = dropped.replace("namedArrays(fitParamsArrays)", "appendArrayEntries(nil, nil, fitParamsArrays, xTrain)")
    used = used.replace("return a, nil", "return a, b")
    assert go_template.no_unused_parameters("estimators_generated.go", used) == used
    # (audit fix-cpp-args: a head the scan cannot read fails, never passes unread)
    with pytest.raises(go_template.UnusedParameter, match="does not close on its line"):
        go_template.unused_parameters("func split(a int,\n\tb int) int {\n\treturn a + b\n}")


def test_arguments_are_scoped_per_wrapper_not_per_type():
    """The orchestrator's check run (2026-12-09, Conv2d / Session): a method taking `X` and another taking `x` are two
    Go functions; each argument is `x` in its own scope, no collision. One method taking both gives x and xArg."""
    est = estimator("Conv", methods=[method(), admit("forward", ["x"]), admit("backward", ["X"]),
                                     admit("both", ["X", "x"])])
    plans = plan.build_plans(manifest([est]), CONFORMANCE_DOC, None)
    rows = list(go_template.identifiers(plans))
    args = {(r[0], r[2]): r[3] for r in rows if r[0].startswith("args:")}
    assert args[("args:type:Conv.Forward", "x")] == "x"
    assert args[("args:type:Conv.Backward", "X")] == "x"
    assert {args[("args:type:Conv.Both", "X")], args[("args:type:Conv.Both", "x")]} == {"x", "xArg"}
    assert check_adapter_names.check_identifiers("go", rows) == []
    # pooled into one type scope, the two are reported: the check compares names only within one emitted scope
    pooled = [("args:type:Conv", "param", "X", "x"), ("args:type:Conv", "param", "x", "x")]
    assert len(check_adapter_names.check_identifiers("go", pooled)) == 1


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


def test_an_estimators_check_is_its_own_admit_method():
    mp = plan.method_plan(CHECK_METHOD)
    assert plan.method_left_reason(mp) is not None
    assert go_template.go_offer_reason(mp) is None


def test_label_sets_take_y_as_one_array_per_sample():
    """lane thin8-g1 (core8): MultiLabelBinarizer's y is the samples' label sets, sent as the array block (no flatten)."""
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}, "positional": ["X", "y"]}
    xy = [x_input(shape="[n,1]"), x_input(name="y", dtype="I32", shape="[m]", class_codes=True, labels=True)]
    est = estimator(methods=[method(inputs=xy, **ragged), method("transform", "TRANSFORM", "rows", inputs=xy, **ragged)])
    text = render(manifest([est]))[ESTIMATORS]
    assert "func (e *T) Fit(y []Array, opts ...CallOption) (*T, error) {" in text
    assert "func (e *T) Transform(y []Array, opts ...CallOption) (Outputs, error) {" in text
    assert text.count("modelOf(e).callLabelSets(") == 2


def test_label_sets_read_from_the_plan():
    # lane mlb-fix: the Go offer and method of a label-set method come from the plan's `label_sets` (no X, one variadic
    # array "y"): fit_transform (a fit output of rows) answers its outputs by name; no mixin, no X argument
    ragged = {"python_ragged": {"y": {"counts": "X", "values": "y"}}, "positional": ["X", "y"]}
    xy = [x_input(shape="[n,1]"), x_input(name="y", dtype="I32", shape="[m]", class_codes=True, labels=True)]
    ft = method("fit_transform", "FIT", "rows", inputs=xy, fit_output="TRANSFORM",
                output={"form": "rows", "dtype": "I32", "shape": "[n,k]", "role": "values"}, **ragged)
    mp = plan.method_plan(ft)
    assert mp["label_sets"] and go_template.go_offer_reason(mp) is None and go_template.method_mixin(mp) is None
    text = render(manifest([estimator(methods=[method(inputs=xy, **ragged), ft])]))[ESTIMATORS]
    assert "func (e *T) FitTransform(y []Array, opts ...CallOption) (Outputs, error) {" in text
    assert text.count("modelOf(e).callLabelSets(") == 2
    assert "FitTransform(x Array" not in text


def test_a_nested_constant_is_an_any_tree():
    # lane thin9-g1 (api-fix: FAMILIES rows hold a null first item): a dict of lists holding None is one Go any tree,
    # not "no Go form"; a non-finite leaf still has none
    rows = {"value": {"gpt": [None, "byte", "note"], "mamba": [None, "", "x"]}}
    assert go_template.const_value(rows) == (
        "var", 'map[string]any{"gpt": []any{nil, "byte", "note"}, "mamba": []any{nil, "", "x"}}')
    assert go_template.const_value({"value": [1, "a", None, 2.5]}) == ("var", '[]any{int64(1), "a", nil, float64(2.5)}')
    assert go_template.const_value({"value": [float("nan"), "a"]}) is None


def test_two_core_names_are_told_apart_and_a_core_name_keeps_its_name():
    # lane left-rust, audit left-rust (the names rule above go_template.MODEL_HELPERS): Python's `forward` of
    # forward_tensor is its core name, in either manifest order; an accessor beside a method of its name takes "Attr";
    # a class's own close, save, vendor_used, numeric_mode_used and estimators_ keep the core's name (the runtime's
    # are Release, ToSavedState, RuntimeVendor, RuntimeNumericMode, AttributeModels)
    fwd = method("forward", "PREDICT", "rows")
    tensor = method("forward_tensor", "PREDICT", "rows", python_name="forward")
    own = [method(n, "PREDICT", "rows") for n in ("close", "save", "vendor_used", "numeric_mode_used")]
    ate = {"name": "forward_", "dtype": "F64", "rank": 0, "shape": "[]", "doc": "A number."}
    ests = {"name": "estimators_", "dtype": "F64", "rank": 0, "shape": "[]", "doc": "A number."}
    for methods in ([method(), fwd, tensor] + own, [method(), tensor, fwd] + own):
        text = render(manifest([estimator(methods=methods, attributes=[ate, ests])]))[ESTIMATORS]
        assert "meets the runtime" not in text and "// LEFT" not in text  # (the header's own doc says "core name meets them")
        assert "func (e *T) Forward(" in text and "func (e *T) ForwardTensor(" in text
        for go in ("Close", "Save", "VendorUsed", "NumericModeUsed"):
            assert "func (e *T) %s(" % go in text, go
        assert "ForwardAttr()" in text and "func (e *T) Estimators()" in text
        assert "// NAMES: a generated method or accessor keeps the core's name" in text


def test_a_core_name_meeting_a_runtime_member_fails_generation():
    # audit left-rust (rule 2): never a silent rename, never a LEFT line: generation fails, naming both sides (lane
    # go-api: the *Model's Digest is IdentityDigest, so CausalLM's text digest_ keeps Digest; an identity_digest_
    # would meet it)
    import pytest
    for e in (estimator(methods=[method(), method("release", "PREDICT", "rows")]),
              estimator(attributes=[{"name": "identity_digest_", "dtype": "F64", "rank": 0, "shape": "[]",
                                     "doc": "A number."}])):
        with pytest.raises(go_template.NameClash, match="the runtime's own member"):
            render(manifest([e]))
    digest = {"name": "digest_", "dtype": "text", "rank": 0, "shape": "scalar", "doc": "The hash."}
    text = render(manifest([estimator(attributes=[digest])]))[ESTIMATORS]
    assert 'func (e *T) Digest() (string, error) { return attributeText(modelOf(e), "digest_") }' in text


def test_an_attribute_named_model_takes_the_suffix():
    # audit left-rust (rule 4): the embedded field Model is Go's word, not the runtime's to rename
    model = {"name": "model_", "dtype": "F64", "rank": 0, "shape": "[]", "doc": "A number."}
    text = render(manifest([estimator(attributes=[model])]))[ESTIMATORS]
    assert "ModelAttr()" in text and "// LEFT" not in text


def test_python_def_of_the_types_own_name_is_its_new():
    # lane left-rust: the core's make_scorer is Go's type MakeScorer; Python's function is its New (was LEFT: the
    # alias met the type)
    text = render(manifest([estimator("make_scorer", python_def="make_scorer", role="spec", methods=[])]))[ESTIMATORS]
    assert "// LEFT" not in text
    assert "type MakeScorer struct" in text and "func MakeScorer(" not in text
    assert "// MakeScorer is Python's make_scorer(...): NewMakeScorer." in text


# (lane w513: test_a_private_core_class_is_its_pascal is deleted: its one case, the core's `_IterableCV`, is no public
# name and never in the manifest)


def test_y_then_x_and_a_keyword_only_x():
    # lane left-rust: Python's (y, X, treatment) order is Go's (y, x); econml's fit(Y, T, *, X=None) takes x after y
    ys = [x_input(), {"name": "y", "dtype": "F32", "shape": "[n]", "optional": False, "class_codes": False,
                      "labels": False}]
    att = method("estimate_att", "PREDICT", "rows", inputs=ys, positional=["y", "X", "treatment"])
    assert go_template.go_positional(plan.method_plan(att)) == ["y", "x"]
    dr = method(inputs=[x_input(optional=True), ys[1]], positional=["y", "T"])
    assert go_template.go_positional(plan.method_plan(dr)) == ["y", "x"]


# ---- lane go-api: what Go did not offer (left-rust's audit, its NOT OFFERED table), by reason class


def test_text_bool_estimator_and_result_attributes_have_accessors():
    attrs = [{"name": "mode_", "dtype": "text", "rank": 0, "shape": "scalar", "doc": "M."},
             {"name": "spec_", "dtype": "text", "rank": 0, "shape": "scalar", "doc": "S.", "text": "json"},
             {"name": "names_", "dtype": "text", "rank": 1, "shape": "[k]", "doc": "N."},
             {"name": "converged_", "dtype": "F64", "as": "BOOL", "rank": 0, "shape": "scalar", "doc": "C."},
             {"name": "maybe_", "dtype": "I64", "as": "BOOL", "rank": 0, "shape": "scalar", "doc": "M.",
              "none_negative": True},
             {"name": "mask_", "dtype": "F32", "as": "BOOL", "rank": 1, "shape": "[n]", "doc": "K."},
             {"name": "schedule", "dtype": "ESTIMATOR", "rank": 0, "shape": "scalar", "doc": "L."},
             {"name": "cv_results_", "dtype": "F64", "rank": 0, "shape": "scalar", "doc": "R.", "result": True}]
    text = render(manifest([estimator(attributes=attrs)]))[ESTIMATORS]
    assert "NOT OFFERED" not in text
    for want in ('func (e *T) Mode() (string, error) { return attributeText(modelOf(e), "mode_") }',
                 'func (e *T) Spec() (JSON, error) { return attributeJSON(modelOf(e), "spec_") }',
                 'func (e *T) Names() ([]string, error) { return attributeTexts(modelOf(e), "names_") }',
                 'func (e *T) Converged() (bool, error) { return attributeBool(modelOf(e), "converged_") }',
                 'func (e *T) Maybe() (*bool, error) { return attributeOptionalBool(modelOf(e), "maybe_") }',
                 'func (e *T) Mask() ([]bool, error) { return attributeBoolVector(modelOf(e), "mask_") }',
                 'func (e *T) Schedule() (Estimator, error) { return attributeEstimator(modelOf(e), "schedule") }',
                 'func (e *T) CvResults() (Outputs, error) { return modelOf(e).AttributeResult("cv_results_") }'):
        assert want in text, want


def test_a_list_of_byte_strings_is_read_item_by_item():
    # audit go-api (lm1 G5, TrainedBpeVocabulary's tokens; was NOT OFFERED: "a lengths block the manifest names no
    # reader of"): one []byte per item, as stored, as the Rust adapter's attribute_byte_items
    tokens = [{"name": "tokens", "dtype": "U8", "rank": 1, "shape": "[n]", "doc": "Tokens.", "ragged_lengths": True}]
    text = render(manifest([estimator(attributes=tokens)]))[ESTIMATORS]
    assert "NOT OFFERED" not in text
    assert 'func (e *T) Tokens() ([][]byte, error) { return attributeByteItems(modelOf(e), "tokens") }' in text


def test_a_method_answering_the_model_and_a_number_of_another_operation():
    relu = method("relu", "TRANSFORM", "self", inputs=[], positional=[], query=1)
    linear = method("linear", "TRANSFORM", "self", inputs=[], positional=["units", "bias"], query=0,
                    params=[{"name": "units", "value": "int|float|bool|str|None|tuple|list", "default": None,
                             "keyword_only": False, "stage": "call", "doc": "Outputs.", "required": True},
                            {"name": "bias", "value": "bool", "default": True, "keyword_only": False,
                             "stage": "call", "doc": "Bias."}])
    load = method("load_state_dict", "TRANSFORM", "self", inputs=[], positional=[], query=4,
                  arrays=[{"name": "norm.weight", "role": "input", "dtypes": ["F32"], "rank": [1, 1],
                           "optional": False, "variadic": False}])
    depth = method("get_depth", "PREDICT", "scalar", inputs=[], positional=[], query=2,
                   output={"form": "scalar", "dtype": "I64", "shape": None, "role": "values"})
    text = render(manifest([estimator(methods=[method(), relu, linear, load, depth])]))[ESTIMATORS]
    assert "NOT OFFERED" not in text
    assert ("func (e *T) Relu(opts ...CallOption) (*T, error) {\n"
            "\treturn selfOr(e, modelOf(e).callSelf(tReluMethod, nil, nil, opts))\n}") in text
    # audit go-api: its call asks for its warnings and keeps them as the model's (methodInfo.self); a number's does not
    assert 'var tReluMethod = &methodInfo{name: "relu", op: opTransform' in text
    assert re.search(r'var tReluMethod = &methodInfo\{[^\n]*, self: true\}', text)
    assert not re.search(r'var tGetDepthMethod = &methodInfo\{[^\n]*self: true', text)
    # a required keyword is positional (sent with Keyword), the others the method's Args struct
    assert "func (e *T) Linear(units Value, opts ...CallOption) (*T, error) {" in text
    assert 'callSelf(tLinearMethod, nil, nil, append([]CallOption{Keyword("units", units)}, opts...))' in text
    assert '\ntype TLinearArgs struct {\n\tBias Opt[bool] `ml:"bias"` // Bias. Default: True.\n}\n' in text
    # a declared array is a positional Array, sent in the array block by its core name
    assert "func (e *T) LoadStateDict(normWeight Array, opts ...CallOption) (*T, error) {" in text
    assert 'KeywordArrays("norm.weight", normWeight)' in text
    # audit go-api: a NAMED block (an NN block's load_state_dict) is Python's one dict, a map whose entries go under
    # their names (was NOT OFFERED: "a method of form self whose array block is named")
    named = method("load_state_dict", "TRANSFORM", "self", inputs=[], positional=["strict"], query=4,
                   arrays_named=True, params=[{"name": "strict", "value": "bool", "default": True,
                                               "keyword_only": False, "stage": "call", "doc": "S."}],
                   arrays=[{"name": "norm.weight", "role": "input", "dtypes": ["F32"], "rank": [1, 1],
                            "optional": False, "variadic": False}])
    blocked = render(manifest([estimator("Block", methods=[method(), named])]))[ESTIMATORS]
    assert "NOT OFFERED" not in blocked
    assert ("func (e *Block) LoadStateDict(stateDict map[string]Array, opts ...CallOption) (*Block, error) {\n"
            "\treturn selfOr(e, modelOf(e).callSelf(blockLoadStateDictMethod, nil, nil, "
            "namedKeywordArrays(stateDict, opts)))\n}") in blocked
    assert go_template.unused_parameters(blocked) == []
    assert ("func (e *T) GetDepth(opts ...CallOption) (int64, error) {\n"
            "\treturn scalarAs[int64](modelOf(e).callDynamic(tGetDepthMethod, nil, nil, opts))\n}") in text
    assert go_template.unused_parameters(text) == []


def test_a_method_whose_python_answer_is_an_attribute_returns_it():
    state = {"name": "state", "dtype": "ESTIMATOR", "rank": 0, "shape": "scalar", "doc": "The state."}
    close = method("close", "TRANSFORM", "self", inputs=[], positional=[], query=5,
                   python_answer={"form": "attribute", "values": "state"})
    text = render(manifest([estimator("Session", methods=[close], attributes=[state], role="spec")]))[ESTIMATORS]
    assert ("func (e *Session) Close(opts ...CallOption) (Estimator, error) {\n"
            "\tif err := modelOf(e).callSelf(sessionCloseMethod, nil, nil, opts); err != nil {\n"
            "\t\tvar zero Estimator\n\t\treturn zero, err\n\t}\n"
            '\treturn attributeEstimator(modelOf(e), "state")\n}') in text


def test_an_admit_methods_positional_keywords_are_no_args_fields():
    adm = admit("step", ["x"])
    adm["params"] = [{"name": "lr", "value": "float", "default": None, "keyword_only": False, "stage": "call",
                      "doc": "L.", "required": True},
                     {"name": "momentum", "value": "float", "default": 0.0, "keyword_only": True, "stage": "call",
                      "doc": "M."}]
    text = render(manifest([estimator(methods=[method(), adm])]))[ESTIMATORS]
    assert "func (e *T) Step(x Array, lr float64, opts ...CallOption) (int64, error) {" in text
    assert '\ntype TStepArgs struct {\n\tMomentum Opt[float64] `ml:"momentum"` // M. Default: 0.0.\n}\n' in text
    assert "args: argsOf[TStepArgs]" in text


def _list(name, items, required=True, value="list"):
    p = {"name": name, "value": value, "default": None, "keyword_only": False, "stage": "call", "doc": "L.",
         "items": items}
    if required:
        p["required"] = True
    return p


def test_a_required_list_takes_its_items_go_type():
    """(2026-12-17) A list keyword is typed by its schema items: every one was []float64, so a tokenizer's encode_batch
    texts and decode_batch id lists could not be given correctly."""
    adm = admit("encode_batch", [])
    adm["params"] = [_list("texts", "text"), _list("batch", "integer_lists"), _list("axes", "number"),
                     _list("ffn", "any")]
    text = render(manifest([estimator(methods=[method(), adm])]))[ESTIMATORS]
    assert ("func (e *T) EncodeBatch(texts []string, batch [][]int64, axes []float64, ffn Value, opts ...CallOption)"
            in text)
    assert 'Keyword("texts", Texts(texts...))' in text
    assert 'Keyword("batch", IntegerLists(batch...))' in text
    assert 'Keyword("axes", VectorValue(axes))' in text
    assert 'Keyword("ffn", ffn)' in text
    # the help says how each list is given
    assert "a list of texts, Texts(v...)" in text and "IntegerLists(v...)" in text


def test_an_optional_list_is_an_args_field_of_its_items_type():
    adm = admit("step", ["x"])
    adm["params"] = [_list("names", "text", required=False, value="list|None"),
                     _list("batch", "integer_lists", required=False)]
    text = render(manifest([estimator(methods=[method(), adm])]))[ESTIMATORS]
    assert "Names Opt[[]string]" in text and "Batch Opt[[][]int64]" in text


def test_a_list_without_items_fails_generation():
    adm = admit("step", ["x"])
    p = _list("names", "text")
    del p["items"]
    adm["params"] = [p]
    try:
        render(manifest([estimator(methods=[method(), adm])]))
    except plan.ListItemsMissing as why:
        assert "names" in str(why)
    else:
        raise AssertionError("a list param with no items was typed by guess")


def test_a_required_keyword_with_no_go_type_fails_generation():
    """PLANTED FAULT: a required keyword param_fields gives no Go type (here: forced) is refused in words, never a
    method without it."""
    adm = admit("step", ["x"])
    adm["params"] = [_list("texts", "text")]
    saved = go_template.param_fields
    go_template.param_fields = lambda p, keyword=False: [] if p["name"] == "texts" else saved(p, keyword)
    try:
        render(manifest([estimator(methods=[method(), adm])]))
    except plan.RequiredParamOmitted as why:
        assert "texts" in str(why) and "go template" in str(why)
    else:
        raise AssertionError("a typed method left out its required parameter")
    finally:
        go_template.param_fields = saved


# (test_gofmt_pairs_start_the_mean_again_at_a_new_section went 2026-12-14 with `_gofmt_pairs`, which wrote only the
# deleted functionsByPath map)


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


def test_a_varargs_class_gets_new_of_and_a_class_without_it_its_old_text():
    """Lane w664a (lane w664's New<T>Of): the items as Go's variadic models through the runtime's newItemsOf (the same
    C call as the struct's list field); a class without "varargs" gets exactly its old text: the var line and the
    type doc's sentence are the difference."""
    with_ = render(manifest([_listed()]))[ESTIMATORS]
    var = 'var NewTOf = newItemsOf[T, TParams](tInfo, "layers")'
    added = (" NewTOf(p, items...) gives layers as the arguments themselves (Python's T(*layers)): one list, as p's "
             "field sends it (leave that field unset; both given are refused); they are declarations the core copies at "
             "construction. Each item is made first by its own New, its error checked (a Go constructor answers a "
             "value and an error).")
    assert var in with_.splitlines() and added in with_
    without = render(manifest([_listed(varargs=False)]))[ESTIMATORS]
    assert "NewTOf" not in without
    assert [x.replace(added, "") for x in with_.splitlines() if x != var] == without.splitlines()


def test_sequence_of_gives_len_and_at_over_the_methods_answer():
    """Lane w664a (`sequence_go`): the manifest's "sequence_of" (Sequential.layers) gives Python's len(model) and
    model[i] as Go's protocol idiom, Len and At, over the answer's one Output "" (the core's listed root); no
    "sequence_of": no such method."""
    text = render(manifest([_listed(varargs=False, sequence=True)]))[ESTIMATORS]
    lines = text.splitlines()
    k = lines.index("func (e *T) Len(opts ...CallOption) (int, error) {")
    assert lines[k + 1] == "\to, err := e.Layers(opts...)"
    assert lines[k + 5] == '\treturn len(o.Items("")), nil'
    k = lines.index("func (e *T) At(i int, opts ...CallOption) (Output, error) {")
    assert lines[k + 5] == '\titems := o.Items("")'
    assert lines[k + 7] == '\t\treturn Output{}, newError("IndexError", "index out of range")'
    plain = render(manifest([dict(_listed(varargs=False, sequence=True), sequence_of=None)]))[ESTIMATORS]
    assert "func (e *T) Len(" not in plain and "func (e *T) At(" not in plain


def test_rows_method_with_y_on_predict_sends_y():
    # lane w646b (method parity; was LEFT "Go runtime: takes y on a PREDICT call (the C call reads y for a score or a
    # transform only)", AdaBoost's staged_score): every Go call is one mojolearn_member_call_named (Model.call), which
    # carries y; the method's y is its positional argument. An X-only rows method beside it keeps its form.
    y = x_input(name="y", shape="[n]")
    staged = method("staged_score", "PREDICT", "rows", inputs=[x_input(), y], positional=["X", "y"], query=46)
    plain = method("transform", "TRANSFORM", "rows")
    text = render(manifest([estimator(methods=[method(), staged, plain])]))[ESTIMATORS]
    assert "takes y on a PREDICT call" not in text
    # (the X-only rows method keeps its form: the shared transformer part; the lane guessed a `.call(` line)
    assert "transformer[*Matrix[float32]]{m, tTransformMethod}" in text
    assert ", x, y, opts)" in text
