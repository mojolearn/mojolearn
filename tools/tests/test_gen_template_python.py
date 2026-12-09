# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the Python adapter template (tools/ops/adapter_templates/python_template.py; lane W2-GEN, ABI 11).

One tiny manifest per capability (the keys lane W2-GEN adds to capi/mojolearn_api.json), rendered by the template's
own functions; each test asserts the generated text holds the form, and that every generated module compiles. No
build, no library, no core: pure functions of their inputs.

    python3 -m pytest -q tools/tests/test_gen_template_python.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))

from adapter_templates import python_template as pt  # noqa: E402


# ---- tiny manifest builders


def inp(name, **kw):
    d = {"name": name, "dtype": "F32", "shape": "[n,d]" if name == "X" else "[n]", "optional": False,
         "class_codes": False, "labels": False}
    d.update(kw)
    return d


def method(name="fit", op="FIT", inputs=("X",), form="self", shape=None, outputs=None, params=(), **kw):
    m = {"name": name, "op": op, "fit_output": None, "inputs": [i if isinstance(i, dict) else inp(i) for i in inputs],
         "output": {"form": form, "dtype": "F32", "shape": shape, "role": "values"},
         "positional": [i["name"] if isinstance(i, dict) else i for i in inputs], "params": list(params)}
    if outputs is not None:
        m["outputs"] = outputs
    m.update(kw)
    return m


def param(name, default=None, **kw):
    p = {"name": name, "value": "float|None", "default": default, "keyword_only": False, "stage": "fit", "doc": "A."}
    p.update(kw)
    return p


def attribute(name, **kw):
    a = {"name": name, "shape": "[d]", "rank": 1, "dtype": "F32", "doc": "An attribute."}
    a.update(kw)
    return a


def estimator(name="T", methods=None, attributes=(), params=(), **kw):
    e = {"name": name, "family": "TEST", "kind": 0, "role": "transformer", "doc": "T.", "devices": ["cpu"],
         "modes": ["identical"], "params": list(params), "methods": list(methods or [method()]),
         "attributes": list(attributes)}
    e.update(kw)
    return e


def manifest(*estimators, functions=(), **kw):
    m = {"abi_version": 11, "schema_hash": 7, "package_version": "9.9.9",
         "value_kinds": {"int": 0, "float": 1, "bool": 2, "str": 3, "None": 4, "tuple": 5, "list": 5, "array": 6,
                         "dict": 7, "estimator": 8, "estimator_list": 9, "integers": 11, "texts": 12, "datetimes": 13,
                         "callable": 14},
         "value_flags": {"lent": 256},
         "inputs": {"X": 1, "y": 2}, "outputs": {"self": 0, "rows": 1, "scalar": 2, "result": 3},
         "roles": {"values": 0, "class_codes": 1, "cluster_labels": 2}, "estimator_list_words": {"drop": -1},
         "classes_labels": -1, "estimators": list(estimators), "functions": list(functions), "constants": []}
    m.update(kw)
    return m


def offered(m):
    est, left = pt.python_offered(m)
    return {e["name"]: e for e in est}, left


def estimators_text(m):
    text = pt.estimators_py(m)
    compile(text, "_generated_estimators.py", "exec")  # the generated module is valid Python
    return text


# ---- feature 2 / 3: RESULT methods and the NAMES form


def test_several_outputs_and_x_less_rows_are_read_from_a_result():
    kneighbors = method("kneighbors", op="PREDICT", inputs=("X",), form="rows", shape="[n,k]",
                        outputs=[{"name": "distances", "kind": "data"}, {"name": "indices", "kind": "data"}])
    sample = method("sample", op="PREDICT", inputs=(), form="rows", shape="[s,d]",
                    params=[param("n_samples", 1, value="int", keyword_only=True)])
    m = manifest(estimator(methods=[method(), kneighbors, sample]))
    est, left = offered(m)
    assert [x["name"] for x in est["T"]["offered_methods"]] == ["fit", "kneighbors", "sample"], left
    text = estimators_text(m)
    assert "_M_T_kneighbors = _Method('T', 'kneighbors', 0, outputs=('distances', 'indices'))" in text
    assert "_M_T_sample = _Method('T', 'sample', 0, read_all=True)" in text
    assert "return self._named(_M_T_kneighbors, X, None, None, None)" in text
    assert "def sample(self, *, n_samples=_D_M_T_sample[0]):" in text


def test_names_method_uses_the_result_names_field():
    names = method("get_feature_names_out", op="NAMES", inputs=(), form="result",
                   outputs=[{"name": "names", "kind": "data", "dtype": "text"}],
                   params=[param("input_features", None, value="list|None", keyword_only=True, stage="call")])
    text = estimators_text(manifest(estimator(methods=[method(), names])))
    assert "_Method('T', 'get_feature_names_out', 0, outputs=('names',))" in text
    assert "return self._named(_M_T_get_feature_names_out, None, None, None, _given(" in text
    assert "ndarray of str" in text


# ---- feature 1 / 11: handle-valued and None attributes; compose


def test_state_none_and_compose_attributes():
    attrs = [attribute("best_estimator_", state=True), attribute("random_state_", none=True),
             attribute("monitor_history_"), attribute("monitor_iter_", rank=0, shape="scalar", dtype="I64"),
             attribute("monitor_", compose={"class": "ConvergenceMonitor",
                                            "fields": {"history": "monitor_history_", "iter": "monitor_iter_"},
                                            "params": {"tol": "tol"}})]
    m = manifest(estimator(attributes=attrs, params=[param("tol", 0.01)]))
    est, left = offered(m)
    assert {a["name"] for a in est["T"]["offered_attributes"]} == {a["name"] for a in attrs}, left
    text = estimators_text(m)
    assert "best_estimator_ = _StateAttribute('best_estimator_'" in text
    assert "random_state_ = _NoneAttribute('random_state_'" in text
    assert ("monitor_ = _Compose('monitor_', (('history', 'monitor_history_', 1, -1), ('iter', 'monitor_iter_', 0, "
            "-1)), (('tol', 'tol'),)") in text


def test_compose_of_an_unserved_attribute_is_left_with_its_reason():
    a = attribute("monitor_", compose={"class": "C", "fields": {"history": "missing_"}, "params": {}})
    est, left = offered(manifest(estimator(attributes=[a])))
    assert not est["T"]["offered_attributes"]
    assert any(member == "monitor_" and "missing_" in why for _e, member, why in left)


# ---- feature 5: model files, modules, version (the manifest ONLY)


def test_model_file_false_makes_save_and_load_unavailable():
    text = estimators_text(manifest(estimator("A", model_file=False), estimator("B", model_file=True,
                                                                              model_format="mojolearn-b-1")))
    a = text[text.index("class A("):text.index("class B(")]
    assert "_MODEL_FILE = False" in a and "save = _Unavailable(" in a and "load_bytes = _Unavailable(" in a
    b = text[text.index("class B("):]
    assert "_MODEL_FILE = True" in b and "_MODEL_FORMAT = 'mojolearn-b-1'" in b and "_Unavailable" not in b


def test_modules_and_version_come_from_the_manifest_only():
    m = manifest(estimator("A", modules=["linear_model"]), estimator("B"))
    assert pt.public_layout(m) == {"linear_model": {"A"}}
    assert pt.public_layout(manifest(estimator("A"))) == {}  # no key: top-level only, bindings/ never read
    text = estimators_text(m)
    assert "    'linear_model': ('A',)," in text
    assert pt.package_version(m) == "9.9.9"
    assert pt.package_version({}) == "0+unknown"
    source = (OPS / "adapter_templates" / "python_template.py").read_text()
    assert "bindings\" /" not in source and "_version.py\"" not in source


def test_constants_carry_the_lent_flag():
    text = pt.constants_py(manifest(estimator()))
    compile(text, "_generated_constants.py", "exec")
    assert "VALUE_FLAGS = {'lent': 256}" in text and "ABI_VERSION = 11" in text


# ---- feature 6: result objects (STL's DecomposeResult) and attributes named like parameters


def test_result_object_method_and_its_attributes_named_like_parameters():
    attrs = [attribute(n) for n in ("observed", "seasonal", "trend", "resid", "weights")]
    fit = method("fit", inputs=(inp("y"),), result_object={"class": "DecomposeResult",
                                                            "attributes": ["observed", "seasonal", "trend", "resid",
                                                                           "weights"]})
    e = estimator("STL", methods=[fit], attributes=attrs, params=[param("seasonal", 7), param("trend", None)])
    m = manifest(e)
    est, left = offered(m)
    assert {a["name"] for a in est["STL"]["offered_attributes"]} == {"observed", "resid", "weights"}
    reasons = {member: why for _e, member, why in left}
    assert "offered as fit().seasonal (its DecomposeResult)" in reasons["seasonal"]
    text = estimators_text(m)
    assert "result_object=('DecomposeResult', (('observed', 1, -1), ('seasonal', 1, -1)" in text
    assert "return self._result_object(_M_STL_fit, self._fit(_M_STL_fit, None, y, None, None))" in text


# ---- feature 8: array-valued method keywords


def test_exog_lengths_and_classes_travel_as_named_values():
    fit = method("fit", inputs=(inp("y"), inp("exog", optional=True, shape="[n,k]")))
    pf = method("partial_fit", op="PARTIAL_FIT", inputs=("X", inp("y"), inp("classes", optional=True)))
    predict = method("predict", op="PREDICT", inputs=("X", inp("lengths", optional=True, dtype="I64")),
                     form="rows", shape="[n]")
    m = manifest(estimator(methods=[fit, pf, predict]))
    est, left = offered(m)
    assert len(est["T"]["offered_methods"]) == 3, left
    text = estimators_text(m)
    assert "self._fit(_M_T_fit, None, y, None, None, inputs=(('exog', exog),))" in text
    assert "inputs=(('classes', classes),)" in text
    assert "self._apply(_M_T_predict, X, None, None, None, inputs=(('lengths', lengths),))" in text


# ---- feature 10: X dtypes "given" and "C64"


def test_given_and_complex_x():
    given = method("fit", inputs=(inp("X", dtype="given", shape="[n]"),))
    text = estimators_text(manifest(estimator("G", methods=[given]),
                                    estimator("C", methods=[method("fit", inputs=(inp("X", dtype="C64"),))])))
    assert "_Method('G', 'fit', 0, xdtype='given')" in text
    assert "_Method('C', 'fit', 0, xdtype='C64')" in text


# ---- feature 16: protocol call, python_name / python_positional, construct_input, python_def, nested_result


def test_public_names_positional_keywords_and_call():
    run = method("fit", inputs=("X",), python_name="run", python_positional=["draws"],
                 params=[param("draws", 100, value="int", keyword_only=True)])
    call = method("__call__", op="PREDICT", inputs=("X",), form="rows", shape="[n]", protocol="call")
    text = estimators_text(manifest(estimator("M", methods=[run, call])))
    assert "def run(self, X, draws=_D_M_M_fit[0]):" in text
    assert "_M_M_fit = _Method('M', 'fit'" in text  # the core's method name stays the slot's
    assert "def __call__(self, X):" in text


def test_construct_input_fits_in_the_constructor():
    e = estimator("WaveletPacket", construct_input="data", params=[param("wavelet", "db1", value="str")],
                  methods=[method("fit", inputs=("X",))])
    text = estimators_text(manifest(e))
    assert "_CONSTRUCT_INPUT = 'data'" in text
    assert "def __init__(self, data, wavelet='db1'):" in text
    # ABI 14 (core-state row 28): the state and its fit on the data in ONE call (mojolearn_estimator_new_with_block)
    assert "self._construct((wavelet,), None, arrays=None, x=data, trees=None)" in text
    assert "    def fit(" not in text


def test_construct_input_with_a_data_parameter_is_left():
    e = estimator("W", construct_input="data", params=[param("data", None)])
    est, left = offered(manifest(e))
    assert "W" not in est and any("named data" in why for _e, _m, why in left)


def test_python_def_and_nested_result():
    nested = method("summary", op="PREDICT", inputs=(), form="result", nested_result="__",
                    outputs=[{"name": "a__b", "kind": "data"}])
    e = estimator("_Scorer2", methods=[method(), nested], python_def="make_scorer", modules=["metrics"])
    e["name"] = "Scorer"
    text = estimators_text(manifest(e))
    assert "def make_scorer(" in text and "return Scorer(" in text
    assert "PUBLIC_DEFS = ('make_scorer',)" in text
    assert "    'metrics': ('Scorer', 'make_scorer')," in text
    assert "nested='__'" in text


# ---- feature 7 / 9 / 10: functions


def function(name="f", arrays=(), outputs=(), params=(), **kw):
    sig = [{"name": a["name"], "array": True, "keyword_only": False} for a in arrays]
    sig += [{"name": p["name"], "array": False, "keyword_only": True} for p in params]
    f = {"path": "m." + name, "module": "m", "name": name, "doc": "F.", "params": list(params), "arrays": list(arrays),
         "signature": sig, "outputs": list(outputs)}
    f.update(kw)
    return f


def test_function_lists_dtypes_list_outputs_sparse_and_out():
    f = function(arrays=[{"name": "xs", "optional": False, "list": True, "dtypes": ["F64", "C64"]},
                         {"name": "named", "optional": True, "list": True, "named": True, "dtypes": ["U8"]}],
                 outputs=[{"name": "ys", "kind": "data", "list": True}, {"name": "per", "kind": "data",
                                                                         "per_item": "xs"},
                          {"name": "s", "kind": "data", "sparse": True}],
                 params=[param("out", None, dst_of="ys")])
    text = pt.functions_py(manifest(estimator(), functions=[f]))
    compile(text, "_generated_functions.py", "exec")
    assert "dtypes={'xs': ('F64', 'C64'), 'named': ('U8',)}" in text
    assert "lists={'xs': 'list', 'named': 'named'}" in text
    # (lane adapters-thin: the core answers list and per-item outputs as "<output>.<i>" fields)
    assert "list_outputs={'ys': 'ys.', 'per': 'per.'}" in text
    assert "sparse_outputs=('s',)" in text
    assert "(('ys', out),)" in text  # out= is the caller's dst, never a named value


def test_a_required_c_only_part_is_left_never_raised():
    f = function(arrays=[{"name": "x", "optional": False}, {"name": "ext", "optional": False, "part_of": "x"}])
    functions, left = pt.python_functions(manifest(estimator(), functions=[f]), set())
    assert not functions and "C-only part of x" in left[0][2]
    f["arrays"][1]["optional"] = True
    functions, left = pt.python_functions(manifest(estimator(), functions=[f]), set())
    assert functions and not left


# ---- feature 15: conformance cases


def conformance(*entries, fixtures=None):
    return {"schema_hash": 7, "fixtures": fixtures or {"shared": {"rows": 2, "cols": 1, "x": [1, 2], "y": [1, 2],
                                                                  "y_codes": [0, 1], "classes": 2}},
            "estimators": list(entries)}


def case(name="T", **kw):
    c = {"name": name, "unknown_keyword": "TypeError: x", "labels": False, "targets": 0}
    c.update(kw)
    return c


def test_conformance_new_forms_are_rendered_or_left_never_raised():
    m = manifest(estimator("A"), estimator("B"), estimator("C"), estimator("D"))
    fx = {"shared": {"rows": 2, "cols": 1, "x": [1, 2], "y": [1, 2], "y_codes": [0, 1]},
          "series_times": {"rows": 2, "cols": 1, "x": [1, 2], "y": [1, 2], "y_codes": [0, 0],
                           "times": ["2020-01-01", "2020-01-02"]}}
    text = pt.conformance_py(conformance(
        case("A", fit_keywords=[{"param": "permutation", "kind": "integers", "value": [1, 0]}]),
        case("B", fit_form="y_column"), case("C", before_fit="PARTIAL_FIT", fixture="series_times"),
        case("D", construct=[{"param": "k", "kind": "texts", "value": ["a", "b"]}]), fixtures=fx), m,
        {"functions": [{"function": "m.f", "cases": [{"values": [{"key": "k", "kind": "texts", "texts": ["a"]}],
                                                      "arrays": [{"key": "x", "dtype": "C64", "data": [1.0, 0.0],
                                                                  "shape": [1]}]}]}]})
    compile(text, "conformance_generated.py", "exec")
    # audit-w2-gen (262ce711f6, python_template runner_reason): python_capi/tests/test_conformance.py replays fit
    # keywords, the y_column / y_pairs fit forms and an X-less PARTIAL_FIT run first; only a before_fit the class
    # does not offer is LEFT
    assert "('A', 'LEFT:" not in text and "('B', 'LEFT:" not in text
    assert "('C', 'LEFT: its X-less partial fit before the fit, which the Python class does not offer')" in text
    assert "'fit_keywords': [('permutation', _ints([1, 0]))]" in text
    assert "'times': ['2020-01-01', '2020-01-02']" in text
    cases = text[text.index("CASES = ["):text.index("LEFT_CASES = [")]
    assert "'estimator': 'D'" in cases and "'construct': [('k', ['a', 'b'])]" in cases
    assert "'estimator': 'A'" in cases and "'estimator': 'B'" in cases and "'fit_form': 'y_column'" in cases
    assert "'estimator': 'C'" not in cases


def test_conformance_fit_form_numbers_read_as_words():
    assert pt.fit_form_word({"fit_form": 4}) == "y_pairs"
    assert pt.fit_form_word({}) == "xy"


@pytest.mark.parametrize("bad", [{"fit_form": 99}, {"fixture": "nowhere"},
                                 {"construct": [{"param": "k", "kind": "int", "value": "many"}]}])
def test_conformance_odd_entries_never_raise(bad):
    text = pt.conformance_py(conformance(case("A", **bad)), manifest(estimator("A")), None)
    compile(text, "conformance_generated.py", "exec")


# ---- lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G2): the wave-1 manifest forms


def test_admit_method_values_in_order_array_block_and_tensor_output():
    tensor = method("tensor", op="PREDICT", inputs=(), form="result", call="admit",
                    arrays=[{"name": "x", "dtypes": ["F32", "I64"], "rank": [0, 8]}],
                    params=[param("requires_grad", False, value="bool")],
                    outputs=[{"name": "result", "kind": "tensor"}])
    m = manifest(estimator("Session", role="spec", methods=[tensor]))
    est, left = offered(m)
    assert [x["name"] for x in est["Session"]["offered_methods"]] == ["tensor"], left
    text = estimators_text(m)
    # (genfix rounds 5 / 8: out_specs carries eight fields: name, kind, text form, class name, per_output, named,
    # python form (lane wire-gen2), dst (parity-par W-PAR3: written into the caller's into= buffer); the template is right)
    assert "admit=True" in text and "out_specs=(('result', 'tensor', None, None, False, False, None, False),)" in text
    assert "arrays=(('x', 0, ('F32', 'I64'), False, False),)" in text
    assert "_S_M_Session_tensor = ((b'requires_grad', '', None),)" in text
    assert "def tensor(self, x, requires_grad=_D_M_Session_tensor[0]):" in text
    assert ("return self._admit(_M_Session_tensor, (requires_grad,), _D_M_Session_tensor, _S_M_Session_tensor, "
            "(x,))") in text


def test_dict_of_method_takes_pythons_arrays_and_dict_params_by_position():
    # adapters3 (leftovers3 W-LO14): the conformal fit(X_train, y_train, fit_params) and fit_conformalize(X, y, groups,
    # fit_params, predict_params): the declared arrays by name and position, the dict params' array entries in the
    # named block (_dict_of_block), the dict param as its DICT (_dict_of_value); no state_dict argument
    arrays = [{"name": "X", "dtypes": ["F64"], "rank": [2, 2]}, {"name": "y", "dtypes": ["F64"], "rank": [1, 2]},
              {"name": "params_arrays", "dtypes": ["F64"], "rank": [1, 2], "variadic": True, "optional": True,
               "dict_of": ["fit_params", "predict_params"]}]
    fc = method("fit_conformalize", op="PREDICT", inputs=(), form="result", call="admit", arrays=arrays,
                arrays_named=True, outputs=[{"name": "self", "kind": "self"}],
                params=[param("groups", value="None", stage="call"), param("fit_params", value="dict|None", stage="call"),
                        param("predict_params", value="dict|None", stage="call")])
    m = manifest(estimator("Cross", role="regressor", methods=[fc]))
    est, left = offered(m)
    assert [x["name"] for x in est["Cross"]["offered_methods"]] == ["fit_conformalize"], left
    text = estimators_text(m)
    assert ("def fit_conformalize(self, X, y, groups=_D_M_Cross_fit_conformalize[0], "
            "fit_params=_D_M_Cross_fit_conformalize[1], predict_params=_D_M_Cross_fit_conformalize[2]):") in text
    assert ("(groups, _dict_of_value(fit_params), _dict_of_value(predict_params)), _D_M_Cross_fit_conformalize, "
            "_S_M_Cross_fit_conformalize, _dict_of_block({'X': X, 'y': y}, (fit_params, predict_params)))") in text
    assert "state_dict" not in text.split("def fit_conformalize", 1)[1].split("return self._admit", 1)[0]


def test_admit_output_of_an_unknown_kind_is_left():
    odd = method("odd", op="PREDICT", inputs=(), form="result", call="admit", outputs=[{"name": "r", "kind": "blob"}])
    est, left = offered(manifest(estimator("S", role="spec", methods=[odd])))
    assert not est["S"]["offered_methods"] and any("kind blob" in why for _e, _m, why in left)


def test_named_constructor_is_a_classmethod_of_its_class():
    tok = estimator("BpeTokenizer", role="spec", methods=[])
    ctor = estimator("BpeTokenizer.from_ranks_file", role="spec", constructs="BpeTokenizer",
                     constructor="from_ranks_file", methods=[],
                     params=[param("path", None, value="str", required=True, path="read")])
    text = estimators_text(manifest(tok, ctor))
    assert "    @classmethod\n    def from_ranks_file(cls, path):" in text
    assert ("return cls._construct_named(b'BpeTokenizer.from_ranks_file', (path,), _C_BpeTokenizer_from_ranks_fileD, "
            "_C_BpeTokenizer_from_ranks_fileS)") in text
    assert "_C_BpeTokenizer_from_ranks_fileS = ((b'path', '', 'path'),)" in text
    assert "'BpeTokenizer.from_ranks_file'" not in text.split("ESTIMATORS = ")[1].split("\n")[0]


def test_python_flags_call_the_flag_method_in_pythons_order():
    flags = {"flags": [{"name": "return_std", "method": "predict_std", "returns": ["mean", "std"]},
                       {"name": "return_cov", "method": "predict_cov", "returns": ["mean", "cov"]}],
             "exclusive": "RuntimeError: at most one"}
    predict = method("predict", op="PREDICT", form="rows", shape="[n]", python_flags=flags)
    std = method("predict_std", op="PREDICT_STD", form="rows", shape="[n]",
                 outputs=[{"name": "std", "kind": "array"}, {"name": "mean", "kind": "array"}])
    text = estimators_text(manifest(estimator("G", role="regressor", methods=[method(), predict, std])))
    assert "def predict(self, X, return_std=False, return_cov=False):" in text
    # ABI 14 (core-params row 26): the core chooses (mojolearn_estimator_method_for) and refuses two flags or a flag
    # whose method is not served in its words; the adapter dispatches on its answer only
    assert ("_chosen = self._method_for(1, (('return_std', return_std), ('return_cov', return_cov),))") in text
    assert "if _chosen == 2:" in text
    assert "return self._flag(self.predict_std(X), ('mean', 'std'))" in text
    assert "at most one" not in text and "which this package does not offer" not in text


def test_unused_and_python_required():
    forecast = method("forecast", op="PREDICT", form="rows", shape="[n]", positional=["X", "X_future"],
                      unused=["X_future"])
    solve = method("solve", op="PREDICT", form="rows", shape="[n]", params=[param("k", None)],
                   python_required=["k"])
    text = estimators_text(manifest(estimator(methods=[method(), forecast, solve])))
    assert "def forecast(self, X, X_future=None):" in text
    assert "return self._apply(_M_T_forecast, X, None, None, None)" in text
    assert "def solve(self, X, *, k):" in text and "_D_M_T_solve = (_REQUIRED,)" in text


def test_x_dtype_and_ragged_inputs():
    enc = method("encode_batch", op="TRANSFORM", form="rows", shape="[n]",
                 inputs=(inp("X", dtype="given", shape="[1,n]"), inp("y", shape="[d,1]", raw=True)),
                 x_dtype="U8", ragged={"X": "y"}, input_names={"X": "documents"})
    one = method("encode", op="TRANSFORM", form="rows", shape="[n]", inputs=(inp("X", dtype="given", shape="[1,n]"),),
                 x_dtype="U8", input_names={"X": "text"})
    text = estimators_text(manifest(estimator("B", role="spec", methods=[enc, one])))
    assert "def encode_batch(self, documents):" in text
    assert "_x, _y = _ragged(documents, 'U8')" in text
    assert "return self._apply(_M_B_encode_batch, _x, _y, None, None)" in text
    assert "return self._apply(_M_B_encode, _x_items(text, 'U8'), None, None, None)" in text


def test_function_result_class_texts_json_text_and_states():
    f = function("linprog", arrays=[{"name": "c", "optional": False}],
                 outputs=[{"name": "x", "kind": "data"}, {"name": "success", "kind": "data", "text": "bool"},
                          {"name": "model", "kind": "state", "kind_name": "Program"}],
                 params=[param("options", None, json_text=True)],
                 result_class={"name": "OptimizeResult", "fields": ["x", "success"],
                               "parts": [{"attribute": "info", "class": "Info", "fields": {"status": "x"}}]})
    text = pt.functions_py(manifest(estimator(), functions=[f]))
    compile(text, "_generated_functions.py", "exec")
    assert "result_class=('OptimizeResult', ('x', 'success'), (('info', 'Info', (('status', 'x'),)),))" in text
    assert "texts={'success': 'bool'}" in text and "json_text=('options',)" in text
    assert "states={'model': 'Program'}" in text
    assert "'OptimizeResult': _record_class('OptimizeResult'), 'Info': _record_class('Info')" in text


def test_none_positional_and_required_function_arrays():
    f = function("idwt", arrays=[{"name": "cA", "optional": True, "none_positional": True},
                                 {"name": "cD", "optional": True}])
    args, _arrays, _values = pt.function_signature(f)
    assert args[:2] == ["cA", "cD=None"]


def test_estimator_result_class_self_and_method_attributes_and_non_fit_forms():
    attrs = [attribute("model", self=True, c_pending="the estimator itself"), attribute("weights", python_method=True)]
    add = method("add_seasonality", op="TRANSFORM", inputs=(), form="self")
    depth = method("get_depth", op="PREDICT", inputs=(), form="scalar")
    check = method("check", op="PREDICT", inputs=(), form="scalar")
    m = manifest(estimator(attributes=attrs, methods=[method(), add, depth, check],
                           result_class={"name": "TResults"}, modules=["mm"]))
    est, left = offered(m)
    assert "check" not in [x["name"] for x in est["T"]["offered_methods"]]
    text = estimators_text(m)
    assert "model = _SelfAttribute('model'" in text
    assert "weights = _MethodAttribute('weights', 1, -1," in text
    assert "TResults = T" in text and "    'mm': ('T', 'TResults')," in text
    assert "        self._named(_M_T_add_seasonality, None, None, None, None)\n        return self" in text
    assert "_M_T_get_depth = _Method('T', 'get_depth', 0, read_all=True)" in text


def test_rank3_output_construct_input_by_name_and_construct_with():
    fwd = method("forward", op="TRANSFORM", inputs=(inp("X", shape="[n,t,f]"),), form="rows", shape="[n,t,f]")
    load = method("load_state_dict", op="TRANSFORM", inputs=(), form="self", arrays_named=True,
                  arrays=[{"name": "norm.weight", "dtypes": ["F32"]}])
    block = estimator("Mamba1Block", role="spec", construct_with="load_state_dict", methods=[fwd, load],
                      params=[param("weights", None, required=True, reading="named_arrays", value="dict")])
    feed = estimator("BatchFeed", construct_input="batches",
                     methods=[method("fit", inputs=(), arrays=[{"name": "batches", "role": "data", "dtypes": ["I32"],
                                                                 "rank": 4}])])
    text = estimators_text(manifest(block, feed))
    assert "rank3=True" in text
    assert "_DELIVERED = frozenset(('weights',))" in text
    # ABI 14 (core-state row 28): the named arrays are the construction's block, in ONE call
    assert "self._construct((weights,), None, arrays=list((weights or {}).items()), x=None, trees=None)" in text
    assert "def load_state_dict(self, state_dict):" in text
    assert "return self._arrays_call(_M_Mamba1Block_load_state_dict, state_dict, None)" in text
    assert "def __init__(self, batches):" in text
    assert "self._construct((), None, arrays=[('batches', batches)], x=None, trees=None)" in text


# ---- lane adapter-names: the one Python name rule (adapter_templates/names.py) and the generator's name check


def test_python_names_keep_every_legal_name_and_rename_only_illegal_ones():
    assert pt.py_name("n_features_in_", "attribute") == "n_features_in_"
    assert pt.py_name("SmallByteLanguageModelTrainer.parameter_registry", "function") == \
        "SmallByteLanguageModelTrainer__parameter_registry"
    assert pt.py_name("conv1.weight_", "attribute") == "conv1__weight_"
    assert pt.py_name("lambda", "keyword") == "lambda_"
    assert pt.py_name("3d", "attribute") == "n3d"
    assert pt.py_name("a-b", "attribute") == "a_b"
    with pytest.raises(pt.Refused, match="is a Python keyword"):
        pt.identifier("lambda", "the keyword")  # a keyword the core receives by name keeps its name or is left
    with pytest.raises(pt.Refused, match="not a Python identifier"):
        pt.identifier("a.b", "the keyword")


def test_a_dotted_attribute_is_a_property_of_its_python_name_read_by_its_core_name():
    m = manifest(estimator(attributes=[attribute("conv1.weight_", doc="conv1's weights.")]))
    est, left = offered(m)
    a = est["T"]["offered_attributes"][0]
    assert a["py_name"] == "conv1__weight_"
    text = estimators_text(m)
    assert "    conv1__weight_ = _Attribute('conv1.weight_', 1, " in text
    assert "Its core name is `conv1.weight_`." in text
    assert not [x for x in left if x[1] == "conv1.weight_"]


def test_a_renamed_attribute_that_meets_another_name_is_left():
    m = manifest(estimator(attributes=[attribute("a.b_"), attribute("a__b_")]))
    est, left = offered(m)
    assert [x for x in left if x[1] == "a.b_" and "also another name" in x[2]]


def test_the_dotted_function_keeps_its_def_name_and_python_name():
    f = function(name="Cls.method", module="", path="Cls.method")
    m = manifest(estimator("Cls"), functions=[f])
    text = pt.functions_py(m)
    compile(text, "_generated_functions.py", "exec")
    assert "def Cls__method(" in text
    assert "('Cls', 'method', Cls__method)" in text


def test_identifiers_of_a_tiny_manifest_pass_the_name_check():
    import check_adapter_names as chk
    f = function(name="Cls.method", module="", path="Cls.method")
    m = manifest(estimator("Cls", attributes=[attribute("conv1.weight_")], params=[param("alpha", 1.0)]),
                 functions=[f, function(name="g", arrays=[{"name": "x", "optional": False}])])
    rows = list(pt.identifiers(pt._plans_of(m)))
    assert ("class:Cls", "attribute", "conv1.weight_", "conv1__weight_") in rows
    assert ("module:_generated_functions", "function", "Cls.method", "Cls__method") in rows
    assert chk.check_identifiers("python", rows) == []


def test_the_name_check_fails_an_illegal_or_colliding_python_name():
    import check_adapter_names as chk
    bad = chk.check_identifiers("python", [("class:T", "keyword", "lambda", "lambda")])
    assert bad and "python" in bad[0] and "lambda" in bad[0] and "class:T" in bad[0]
    clash = chk.check_identifiers("python", [("class:T", "attribute", "a.b", "a__b"),
                                             ("class:T", "attribute", "a__b", "a__b")])
    assert clash and "collides" in clash[0]
