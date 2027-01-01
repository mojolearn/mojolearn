# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the Python adapter template (tools/ops/adapter_templates/python_template.py; lane W2-GEN, ABI 11).

One tiny manifest per capability (the keys lane W2-GEN adds to capi/mojolearn_api.json), rendered by the template's
own functions; each test asserts the generated text holds the form, and that every generated module compiles. No
build, no library, no core: pure functions of their inputs.

    python3 -m pytest -q tools/tests/test_gen_template_python.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))

from adapter_templates import python_template as pt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402


@pytest.fixture(autouse=True)
def _fixture_methods_have_texts(monkeypatch):
    """The manifests written here state forms, not prose: a method with neither "doc" nor a standard text reads a stand-in
    (the generator refuses such a method of a real schema: test_gen_member_schema.py)."""
    class Texts(dict):
        def __missing__(self, name):
            return "The fixture's `%s`." % name
    monkeypatch.setattr(pt, "METHOD_DOCS", Texts(pt.METHOD_DOCS))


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
    return manifest_facts.with_facts(m)  # the core's facts every render requires (plan.MANIFEST_FACTS)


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
                   params=[param("input_features", None, value="list|None", keyword_only=True, stage="call",
                                 items="text")])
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
    # (lane py-thin: a handle-valued attribute is the same RESULT read, `_StateAttribute` merged into `_ResultAttribute`)
    assert "best_estimator_ = _ResultAttribute('best_estimator_'" in text and "_StateAttribute" not in text
    assert "random_state_ = _NoneAttribute('random_state_'" in text
    # (lane adopt-py, core-forms B1: the core composes the fields; only the name, doc and class are emitted)
    assert "monitor_ = _Compose('monitor_', " in text and "'ConvergenceMonitor')" in text
    assert "monitor_history_', 1, -1)" not in text.split("monitor_ = _Compose(", 1)[1].split("\n", 1)[0]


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
    # (lane adopt-py, core-forms B2: the fit answers the object in ONE call, `_fit`; no `_result_object` wrapper)
    assert "return self._fit(_M_STL_fit, None, y, None, None)" in text and "self._result_object(" not in text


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
    # (lane py-thin, core10 M3: a C64 X is its strided descriptor like any X: the core converts it; no slot word)
    assert "_Method('C', 'fit', 0)" in text


def test_core10_words_left_the_generated_estimators():
    # lane py-thin (core10 M6 / M14): the core counts an "array_one" keyword's tuples, and a list_of RESULT is read by
    # the one nested reader: no `array_one=` slot word, no `_list_of_items`, `_StateAttribute` or `_dict_given`
    fit = method("fit", params=[param("eval_set", None, value="list|None", array_block=True,
                                      list_one_text="ValueError: eval_set accepts one (X, y) pair")])
    text = estimators_text(manifest(estimator("E", methods=[fit])))
    for gone in ("array_one", "_list_of_items", "_StateAttribute", "_dict_given"):
        assert gone not in text, gone
    assert "_nest_flat" in text and "_kw_given" in text  # (the runtime names the generated file imports)


def test_x_form_methods_emit_no_xform_word():
    # (lane py-thin, core10 M3: every X is a descriptor, so every sizing call with X takes the x form: no slot word)
    m = method("forward", op="PREDICT", inputs=("X",), form="rows", shape="[n,d]", x_lead_rows=True)
    text = estimators_text(manifest(estimator("L", methods=[method(), m])))
    assert "_M_L_forward = _Method(" in text
    assert "xform" not in text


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
    # (core12 last-py N3: every array is described; the core admits the dtypes each takes, so none is emitted)
    assert "dtypes=" not in text
    assert "lists={'xs': 'list', 'named': 'named'}" in text
    # (lane adapters-thin: the core answers list and per-item outputs as "<output>.<i>" fields)
    assert "list_outputs={'ys': 'ys.', 'per': 'per.'}" in text
    assert "sparse_outputs=('s',)" in text
    assert "(('ys', out),)" in text  # out= is the caller's dst, never a named value


def test_arrays_the_core_writes_are_named_for_the_read_only_refusal():
    # lane w682b: a function's arrays the core writes (the manifest's "inplace") are in its fn_forms, so the runtime
    # refuses a read-only one before the call (`_inplace_writable`); a function the core writes nothing of has none
    arrays = [{"name": "tensor", "optional": False, "dtypes": ["F32"], "inplace": True, "overwrite": True},
              {"name": "x", "optional": False, "dtypes": ["F32"]}]
    text = pt.functions_py(manifest(estimator(), functions=[function("fill_", arrays=arrays,
                                                                     outputs=[{"name": "result", "kind": "data"}]),
                                                            function("plain", arrays=arrays[1:],
                                                                     outputs=[{"name": "y", "kind": "data"}])]))
    compile(text, "_generated_functions.py", "exec")
    assert "'inplace': ('tensor',)" in text
    assert text.count("'inplace'") == 1


def test_a_named_list_answered_one_item_itself_is_star_args():
    # lane last-py (core11 item 3): resample(*arrays): a NAMED list whose per-item output answers ONE unnamed item as
    # itself ("one_item_itself") is Python's *args, sent as a plain list (each item keyed by the list's name)
    arrays = [{"name": "arrays", "optional": True, "list": True, "named": True, "dtypes": ["F32"]}]
    out = {"name": "resampled", "kind": "data", "dtype": "as_item", "per_item": "arrays", "one_item_itself": True}
    text = pt.functions_py(manifest(estimator(), functions=[function("r", arrays=arrays, outputs=[out],
                                                                     params=[param("replace", True)])]))
    compile(text, "_generated_functions.py", "exec")
    assert "def r(*arrays, replace=" in text
    assert "star='arrays'" in text and "lists={'arrays': 'list'}" in text
    assert "one array gives its result alone" in text
    # without "one_item_itself" a named list stays the dict of named arrays
    del out["one_item_itself"]
    text = pt.functions_py(manifest(estimator(), functions=[function("r", arrays=arrays, outputs=[out])]))
    assert "def r(*arrays" not in text and "lists={'arrays': 'named'}" in text


def test_star_args_whose_values_are_computed_with_are_no_rows_to_hand_back():
    # lane w1214a: only a per-item output in its item's own dtype ("as_item") is rows of what the caller gave, so only
    # there the runtime is told `star=` (a list goes as its row positions). f_oneway(*samples), block_diag(*arrs) and
    # obrientransform(*samples), whose output is a list of new arrays, send the values
    samples = [{"name": "samples", "optional": False, "list": True, "dtypes": ["F64"]}]
    one = {"name": "D", "kind": "data", "dtype": "F64"}
    for out in (one, dict(one, list=True), dict(one, per_item="samples")):
        text = pt.functions_py(manifest(estimator(), functions=[function("g", arrays=samples, outputs=[out])]))
        compile(text, "_generated_functions.py", "exec")
        assert "def g(*samples)" in text and "lists={'samples': 'list'}" in text
        assert "star=" not in text and "a list: for each array its" not in text


@pytest.mark.parametrize("key, default", [("or_array", ""), ("python_list", ""), ("inplace", "=None")])
def test_a_list_the_reference_takes_as_one_argument_is_no_star_args(key, default):
    # lane w1214a: make_splprep(x) and NdBSpline(...)(xi) (one array or a tuple of them), consensus_score(a, b) (the
    # manifest's "python_list") and special.airy(z, out=(ai, aip, bi, bip)) (arrays written in place)
    last = {"name": "b", "optional": bool(default), "list": True, "dtypes": ["F64"], key: True}
    f = function("g", arrays=[{"name": "a", "optional": False, "dtypes": ["F64"]}, last],
                 outputs=[{"name": "y", "kind": "data", "dtype": "F64"}], params=[param("k", 3)])
    text = pt.functions_py(manifest(estimator(), functions=[f]))
    compile(text, "_generated_functions.py", "exec")
    assert "def g(a, b%s, *, k=" % default in text and "star=" not in text


def test_a_list_that_takes_one_value_alone_is_named_so():
    # audit w1235a: SciPy's args of optimize.elementwise ("python_one_alone"): the runtime takes args=2.0 for args=(2.0,)
    arrays = [{"name": "a", "optional": False, "dtypes": ["F64"]},
              {"name": "args", "optional": True, "list": True, "python_list": True, "python_one_alone": True, "dtypes": ["F64"]}]
    text = pt.functions_py(manifest(estimator(), functions=[function(
        "g", arrays=arrays, outputs=[{"name": "y", "kind": "data", "dtype": "F64"}])]))
    compile(text, "_generated_functions.py", "exec")
    assert "lists={'args': 'one_alone'}" in text and "or one number" in text


def test_owed_py_forms_render_valid_python():
    # audit owed-py: the lane's function forms render as valid Python: "core_unknown" (**_unknown sent as named values;
    # a function with NO other value too, whose values tuple needs its trailing comma), "entry_omits" (omits=),
    # "python_unpack" (a plain tuple laid out as its arrays by exact type) and "python_kept"'s Returns words
    y = {"name": "y", "kind": "data", "entry": True}
    zf = {"name": "zf", "kind": "data", "entry": True, "entry_omits": True}
    bare = function("u", outputs=[y], core_unknown=True)
    lf = function("lf", arrays=[inp("x", shape="[...]")], outputs=[y, zf], params=[param("axis", -1)],
                  core_unknown=True)
    ls = function("ls", arrays=[inp("lu", optional=True), inp("piv", optional=True), inp("b")],
                  params=[param("lu_and_piv", None)], outputs=[y],
                  python_unpack={"param": "lu_and_piv", "arrays": ["lu", "piv"]})
    kp = function("kp", arrays=[inp("a")], outputs=[dict(y, name="lu"), dict(y, name="piv"), dict(zf, name="a")],
                  python_kept={"name": "LUPair", "tuple": ["lu", "piv"]})
    text = pt.functions_py(manifest(estimator(), functions=[bare, lf, ls, kp]))
    compile(text, "_generated_functions.py", "exec")
    assert "**_unknown" in text and "*_unknown_values(_unknown)," in text
    assert "omits=('zf',)" in text and "omits=('a',)" in text
    # (the plain-tuple unpack line is checked on the COMMITTED generated file: this toy function renders through the
    # branch without it, and the generators' --check keeps the committed file equal to what the template emits)
    import os as _os
    _real = open(_os.path.join(_os.path.dirname(__file__), "..", "..", "python_capi", "mojolearn_capi",
                               "_generated_functions.py")).read()
    assert "    if type(lu_and_piv) is tuple or type(lu_and_piv) is list:" in _real
    assert "the tuple (lu, piv), the other outputs its attributes" in text


def test_none_item_text_is_the_core_s():
    # lane last-py (core11 R7): no `_no_none_items` wrap; the None item goes to the core, which refuses it in its words
    arrays = [{"name": "coeffs", "optional": False, "list": True, "dtypes": ["F64"],
               "none_item_text": "ValueError: a detail coefficient of None is not available"}]
    text = pt.functions_py(manifest(estimator(), functions=[function("w", arrays=arrays,
                                                                     outputs=[{"name": "y", "kind": "data"}])]))
    compile(text, "_generated_functions.py", "exec")
    assert "_no_none_items" not in text and "detail coefficient" not in text


def test_a_required_c_only_part_is_left_never_raised():
    f = function(arrays=[{"name": "x", "optional": False}, {"name": "ext", "optional": False, "part_of": "x"}])
    functions, left = pt.python_functions(manifest(estimator(), functions=[f]), set())
    assert not functions and "C-only part of x" in left[0][2]
    f["arrays"][1]["optional"] = True
    functions, left = pt.python_functions(manifest(estimator(), functions=[f]), set())
    assert functions and not left


# ---- feature 15: conformance cases


def test_no_generated_conformance_file():
    # thin-core audit (Layer 3 for Python): the template writes no case file and keeps no case emitter (2026-12-14: the
    # Python adapter replays no conformance case; the C program's is the one replay, the adapter's test its forms test)
    import inspect
    assert "conformance_generated" not in inspect.getsource(pt.render)
    assert not hasattr(pt, "conformance_py") and not hasattr(pt, "case_value") and not hasattr(pt, "runner_reason")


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


def test_a_named_block_of_optional_arrays_is_the_callers_dict_as_given():
    # lane w929 (the behaviour C++ / Rust / Go test): MoEBlock.set_weights: any of its arrays; the block is the dict the
    # caller gives, so an array not given is not in it
    arrays = [{"name": n, "dtypes": ["F32"], "optional": True} for n in ("router", "down_proj")]
    sw = method("set_weights", op="PREDICT", inputs=(), form="result", call="admit", arrays=arrays, arrays_named=True,
                outputs=[{"name": "self", "kind": "self"}])
    text = estimators_text(manifest(estimator("Moe", role="spec", methods=[sw])))
    assert "    def set_weights(self, state_dict):" in text
    assert "_S_M_Moe_set_weights, state_dict)" in text


def test_admit_output_of_an_unknown_kind_is_left():
    odd = method("odd", op="PREDICT", inputs=(), form="result", call="admit", outputs=[{"name": "r", "kind": "blob"}])
    est, left = offered(manifest(estimator("S", role="spec", methods=[odd])))
    assert not est["S"]["offered_methods"] and any("kind blob" in why for _e, _m, why in left)


def test_named_constructor_is_a_classmethod_of_its_class():
    trainer = estimator("LanguageModelTrainer", role="spec", methods=[])
    # (lane w685: LanguageModelTrainer.load, the one loader name; was from_checkpoint)
    ctor = estimator("LanguageModelTrainer.load", role="spec", constructs="LanguageModelTrainer",
                     constructor="load", methods=[],
                     params=[param("path", None, value="str", required=True, path="read")])
    text = estimators_text(manifest(trainer, ctor))
    assert "    @classmethod\n    def load(cls, path):" in text
    assert ("return cls._construct_named(b'LanguageModelTrainer.load', (path,), "
            "_C_LanguageModelTrainer_loadD, "
            "_C_LanguageModelTrainer_loadS)") in text
    assert "_C_LanguageModelTrainer_loadS = ((b'path', '', 'path'),)" in text
    assert "'LanguageModelTrainer.load'" not in text.split("ESTIMATORS = ")[1].split("\n")[0]


def test_a_model_file_class_offers_its_own_save():
    # lane w685: Sequential.save(path, *, optimizer=True) on a class WITH a model file is offered (it writes the same
    # model file mojolearn_model_save gives, with its sidecar and keywords), shadowing the runtime's save(path)
    save = method("save", op="PREDICT", inputs=(), form="result", call="admit",
                  params=[param("path", None, value="str", required=True, path="write")],
                  outputs=[{"name": "result", "kind": "none"}])
    est, left = offered(manifest(estimator("S", role="spec", methods=[save], model_file=True)))
    assert [m["name"] for m in est["S"]["offered_methods"]] == ["save"], left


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
    # lane thin3-core (row 31): the items go as the call's array list; the core joins them and makes y their lengths
    assert "_ragged(" not in text
    assert "return self._apply(_M_B_encode_batch, _ragged_items(documents, 'U8'), None, None, None)" in text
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


def test_function_result_class_only_when_an_output_is_answered():
    f = function("make", outputs=[{"name": "X", "kind": "data"}, {"name": "info", "kind": "data"}],
                 result_class={"name": "Bunch", "fields": ["X", "info"], "when": "info"})
    text = pt.functions_py(manifest(estimator(), functions=[f]))
    compile(text, "_generated_functions.py", "exec")
    assert "result_class=('Bunch', ('X', 'info'), (), (), 'info')" in text


def test_a_record_and_its_rows_as_a_pair():
    # lane w844: to_tree's rd=True, SciPy's (root, nodes)
    second = {"output": "nodes", "fields": ["id", "dist"], "whole": ["id"]}
    f = function("to_tree", outputs=[{"name": "id", "kind": "data"}, {"name": "nodes", "kind": "data"}],
                 result_class={"name": "ClusterNode", "fields": ["id"]}, python_second=second)
    text = pt.functions_py(manifest(estimator(), functions=[f]))
    compile(text, "_generated_functions.py", "exec")
    assert "'python_second': {'output': 'nodes'" in text


def test_none_positional_and_required_function_arrays():
    f = function("idwt", arrays=[{"name": "cA", "optional": True, "none_positional": True},
                                 {"name": "cD", "optional": True}])
    args, _arrays, _values = pt.function_signature(f)
    assert args[:2] == ["cA", "cD=None"]


def test_a_required_argument_after_a_tuples_optional_items():
    # lane w846: lsim(system, U, T): system's items past the first are no arguments of their own, so their defaults do
    # not stand before the required U; a real optional argument before a required one is still no Python signature
    def item(name, k):
        return {"name": name, "optional": k > 1, "python_tuple": {"param": "system", "item": k}}
    f = function("lsim", arrays=[item("s0", 0), item("s1", 1), item("s2", 2), {"name": "U", "optional": False},
                                 {"name": "T", "optional": True}])
    text = pt.functions_py(manifest(estimator(), functions=[f]))
    compile(text, "_generated_functions.py", "exec")
    assert "def lsim(system, U, T=None" in text
    g = function("late", arrays=[{"name": "a", "optional": True}, {"name": "b", "optional": False}])
    with pytest.raises(pt.Refused):
        pt.function_signature(g)


def test_a_functions_arrays_and_outputs_carry_their_texts():
    # lane w846: the manifest's array and output "doc" stand in the function's docstring
    f = function("area", arrays=[{"name": "x", "optional": False, "doc": "The sides."}],
                 outputs=[{"name": "y", "kind": "data", "dtype": "F32", "doc": "The area of each square."}])
    text = pt.functions_py(manifest(estimator(), functions=[f]))
    compile(text, "_generated_functions.py", "exec")
    assert "        The sides." in text and "        The area of each square." in text


def test_a_tuple_argument_that_may_be_its_first_item_alone():
    # lane w746a: scipy.linalg's c_or_cr, a first column c or the pair (c, r), and cossin's X, one matrix or the tuple of
    # four blocks (an array named as the argument itself): "python_tuple" with "alone"
    def item(name, param, k, **kw):
        return dict({"name": name, "optional": k > 0, "python_tuple": dict({"param": param, "item": k}, **kw)})
    # solve_toeplitz's order in core/schema/functions/linalg_structured.json: c, b, then keyword-only r and the rest (an
    # optional r before the required b is no Python signature: the function is left out, `function_signature`)
    f = function("solve_toeplitz", arrays=[item("c", "c_or_cr", 0, alone=True), item("r", "c_or_cr", 1, alone=True),
                                           {"name": "b", "optional": False}], params=[param("check_finite", True)],
                 signature=[{"name": "c", "array": True, "keyword_only": False},
                            {"name": "b", "array": True, "keyword_only": False},
                            {"name": "r", "array": True, "keyword_only": True},
                            {"name": "check_finite", "array": False, "keyword_only": True}])
    g = function("cossin", arrays=[item("X", "X", 0, alone=True), item("X12", "X", 1, alone=True)])
    h = function("fit_on", arrays=[item("X_eval", "eval_set", 0), item("y_eval", "eval_set", 1)])
    text = pt.functions_py(manifest(estimator(), functions=[f, g, h]))
    compile(text, "_generated_functions.py", "exec")
    assert "def solve_toeplitz(c_or_cr, b" in text and "def cossin(X" in text and "X12" not in text.split(
        "def cossin(X")[1].split(")")[0]
    assert "_item(_tuple_of(c_or_cr), 0)" in text and "_item(_tuple_of(c_or_cr), 1)" in text
    assert "_item(_tuple_of(X), 0)" in text and "_item(_tuple_of(X), 1)" in text
    # a tuple argument without "alone" is read as the tuple it is
    assert "_item(eval_set, 0)" in text and "_tuple_of(eval_set)" not in text
    # "each" (lane w819: count_neighbors' weights): one array is every item, and nothing given is None
    w = function("count", arrays=[{"name": "data", "optional": False}] + [
        dict(item(n, "weights", k, alone="each"), optional=True) for k, n in enumerate(("weights", "other_weights"))])
    text = pt.functions_py(manifest(estimator(), functions=[w]))
    compile(text, "_generated_functions.py", "exec")
    assert "def count(data, weights=None" in text and "other_weights=" not in text
    assert "_item(_tuple_of(weights, 2), 0)" in text and "_item(_tuple_of(weights, 2), 1)" in text


def test_the_runtime_reads_a_lone_item_as_item_0():
    # `_tuple_of` and `_item` of the runtime itself, taken out of its source: importing it would load the library
    import ast
    source = (ROOT / "python_capi" / "mojolearn_capi" / "_runtime.py").read_text()
    wanted = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in ("_item", "_tuple_of")]
    assert sorted(n.name for n in wanted) == ["_item", "_tuple_of"]
    scope = {"_Estimator": type("_Estimator", (), {})}  # (the class `_item` tells a value object by)
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "_runtime.py", "exec"), scope)
    item, of = scope["_item"], scope["_tuple_of"]
    column, row = [1.0, 2.0], [1.0, 3.0]
    # a list is one array, never two items; a tuple is its items; a missing one is None
    assert item(of(column), 0) is column and item(of(column), 1) is None
    assert item(of((column, row)), 0) is column and item(of((column, row)), 1) is row
    assert of(None) is None and item(of(None), 0) is None
    # one array that stands for both items (lane w819)
    assert item(of(column, 2), 0) is column and item(of(column, 2), 1) is column
    assert item(of((column, None), 2), 1) is None and of(None, 2) is None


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
    # (lane core-audit: the `rank3` slot word is gone: no reader since the core answers a staged output at rank 3)
    assert "rank3=True" not in text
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
    assert pt.py_name("LanguageModelTrainer.parameter_registry", "function") == \
        "LanguageModelTrainer__parameter_registry"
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
    rows = list(pt.identifiers(pt.plan.plans_of(m)))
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


def test_docs_are_written_once_and_compose_to_the_literal():
    """lane thin6-core (item 4): the generated estimators and functions carry every docstring line once (`_DOC_LINES`);
    a class's, a method's and a function's doc are rows composed at import to the characters the literal held. The
    runtime's own composers are run here, out of its file (the module itself needs the library)."""
    import ast
    lines = ["    First line \\ with \"\"\" quotes.", "", "    Parameters", "    ----------", "    x : int"]
    literal = "\n".join(pt.doc_head(lines, 4))  # no table active: the literal
    value = ast.literal_eval(literal.strip())
    table = pt._DocTable()
    rows = table.ref([lines[0].strip()] + lines[1:])
    source = (ROOT / "python_capi" / "mojolearn_capi" / "_runtime.py").read_text(encoding="utf-8")
    wanted = [n for n in ast.parse(source).body if getattr(n, "name", None) in ("_doc_reader", "_doc_writer")
              or isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "_DOC_NAME"]
    space = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "_runtime.py", "exec"), space)
    assert space["_DOC_NAME"] == pt._DocTable.WIDTH
    exec("\n".join(table.table_lines()) + "\n@_doc_writer(_doc)(%s)\ndef f(x):\n    return x\n" % rows, space)
    assert space["f"].__doc__ == value and space["f"](3) == 3
    text = estimators_text(manifest(estimator(methods=[method()])))
    assert "_DOC_LINES = (" in text and "_doc = _doc_reader(_DOC_LINES)" in text
    assert "    __doc__ = _doc('" in text and "_set_docs(T, (('fit', '" in text and '"""' not in text.split(
        "class T(", 1)[1].split("\n", 2)[1]
    text = pt.functions_py(manifest(estimator(), functions=[function("g", arrays=[inp("x")])]))
    assert "\n@_documented('" in text and "\ndef g(x):\n    return _function_call(_F_m_g, " in text


def test_a_doc_line_added_to_one_class_moves_no_other_class():
    """The rows are named by their text and the table is in the names' order: another class's text, its rows' names
    included, is the same whatever a class before it says."""
    def text_of(doc):
        first = estimator(methods=[method()])
        first.update(name="First", doc=doc)
        text = estimators_text(manifest(first, estimator(methods=[method()])))
        return text[text.index("# ---- T\n"):text.index("#: the offered estimators")], text
    (one, whole), (two, more) = text_of("A class."), text_of("Another class. " + "It has a longer text. " * 20)
    assert one == two and "__doc__ = _doc('" in one
    table = [t.split("_DOC_LINES = (\n", 1)[1].split("\n)\n", 1)[0].split("\n") for t in (whole, more)]
    kept = set(table[0]) & set(table[1])
    assert [x for x in table[0] if x in kept] == [x for x in table[1] if x in kept] and len(kept) >= len(table[0]) - 1


def test_c_signatures_are_generated_from_the_header():
    """lane thin6-core (item 5): the runtime's ctypes table is the header's prototypes by the stated convention (was a
    hand table checked by tools/ops/check_python_signatures.py)."""
    text = ("int64_t mojolearn_a(void);\n"
            "/* a comment */ int64_t mojolearn_b(int64_t state, const char *name, char *buf, int64_t *length,\n"
            "    const char *const *keys, const double *numbers, double value, const int64_t *const *handles);\n")
    table = pt.c_signatures(text)
    assert table == {"mojolearn_a": (), "mojolearn_b": ("I", "S", "V", "PI", "PS", "PD", "D", "V")}
    header = pt.c_signatures(pt.HEADER_PATH.read_text(encoding="utf-8"))
    assert header["mojolearn_result_free"] == ("I",) and header["mojolearn_core_abi_version"] == ()
    assert header["mojolearn_member_output_form_x"] == ("I", "I", "I", "I", "V", "I", "I", "I", "PI")
    assert not (ROOT / "tools" / "ops" / "check_python_signatures.py").exists()
    runtime = (ROOT / "python_capi" / "mojolearn_capi" / "_runtime.py").read_text(encoding="utf-8")
    assert '"mojolearn_member_call_named": (' not in runtime and "_K.C_SIGNATURES" in runtime


# ---- lane api-fix (2026-12-09): the template forms the final API comparison found lost (api-parity2-a / -b / -c)


def _class_text(text, name):
    return text.split("class %s(" % name, 1)[1].split("\nclass ", 1)[0]


def test_a_property_setter_is_bound_after_and_reads_through_the_attribute_of_its_name():
    # api-parity2-a row 22: bound before the attribute descriptor, the setter was replaced by it (50 dead setters)
    setter = method("set_indices", op="PREDICT", inputs=(), form="result", call="admit",
                    arrays=[{"name": "value", "dtypes": ["I64"], "rank": [0, 8]}], python_property_setter="indices_",
                    outputs=[{"name": "none", "kind": "none"}])
    state = method("set_state", op="PREDICT", inputs=(), form="result", call="admit", arrays=[], arrays_named=True,
                   python_property_setter="state", outputs=[{"name": "none", "kind": "none"}])
    m = manifest(estimator("Pool", role="spec", methods=[setter, state],
                           attributes=[attribute("indices_"), attribute("state")]))
    body = _class_text(estimators_text(m), "Pool")
    assert "    indices_ = _PropertySetter('indices_', 'set_indices', indices_)" in body
    assert body.index("    indices_ = _Attribute(") < body.index("    indices_ = _PropertySetter(")
    # (a named array block's setter takes a list, named "<prop>.<i>" by the runtime)
    assert "    state = _PropertySetter('state', 'set_state', state, named=True)" in body


def test_varargs_on_an_admission_method():
    # api-parity2-c row 1: Session.einsum(equation, *operands) (lane w664: the key "varargs", was "python_star")
    einsum = method("einsum", op="PREDICT", inputs=(), form="result", call="admit", varargs="operands",
                    params=[param("equation", None, value="str", required=True, stage="call"),
                            param("operands", None, value="list", required=True, stage="call", items="any")],
                    outputs=[{"name": "result", "kind": "tensor"}])
    text = estimators_text(manifest(estimator("Session", role="spec", methods=[einsum])))
    assert "    def einsum(self, equation, *operands):" in text
    assert "(equation, list(operands))" in text


def test_a_class_level_varargs_and_sequence_of():
    """Lane w664a: the class-level "varargs" (lane w640's Sequential(*layers), the key renamed by lane w664) makes the
    first parameter Python's *args, sent as one list (None when no item is given), the later ones keyword-only; the
    class-level "sequence_of" gives __len__ / __getitem__ over that property's answer. A class with the same first
    list and neither key (Pipeline's form) keeps its plain signature."""
    ps = [param("layers", None, value="estimator_list|None", stage="construct"),
          param("alpha", None, keyword_only=True, stage="construct")]
    text = estimators_text(manifest(estimator("Seq", params=ps, varargs="layers", sequence_of="layers")))
    assert "    def __init__(self, *layers, alpha=None):" in text
    assert "        layers = list(layers) or None" in text
    assert "    def __len__(self):" in text and "        return len(self.layers)" in text
    assert "        return self.layers[index]" in text
    plain = estimators_text(manifest(estimator("Seq", params=ps)))
    assert "    def __init__(self, layers=None, *, alpha=None):" in plain
    assert "*layers" not in plain and "def __len__(self):" not in plain


def test_an_optional_data_arrays_number_default_is_its_signature_default():
    # api-parity2-b row 14: mcrisk's delta(..., q=0.0); a default that is no number stays None
    f = function("delta", arrays=[{"name": "S", "optional": False},
                                  {"name": "q", "optional": True, "default_python": "0.0"},
                                  {"name": "bounds", "optional": True, "default_python": "(0, None)"},
                                  {"name": "mu", "optional": True, "default_python": "GM_EARTH"}])
    args, _arrays, _values = pt.function_signature(f)
    assert args == ["S", "q=0.0", "bounds=None", "mu=GM_EARTH"]
    # a public constant's name left as it is sends no array: the core's absent value is that constant
    assert ("mu", "None if mu is GM_EARTH else mu") in _arrays


def test_a_class_offering_forward_is_callable_as_it():
    # api-parity2-b rows 4-6, 10: the old `__call__ = forward`
    fwd = method("forward", op="TRANSFORM", inputs=(inp("X", shape="[n,t,f]"),), form="rows", shape="[n,t,f]")
    body = _class_text(estimators_text(manifest(estimator("Block", role="spec", methods=[fwd]))), "Block")
    assert "    __call__ = forward" in body
    assert body.index("    def forward(") < body.index("    __call__ = forward")


def test_a_class_that_answers_its_line_prints_it():
    # lane w1160: CausalLM, CausalLMState and models.Tokenizer: repr() is the core's to_text
    line = method("to_text", op="PREDICT", inputs=(), form="result", call="admit",
                  outputs=[{"name": "value", "kind": "data", "dtype": "U8", "text": "utf8"}])
    body = _class_text(estimators_text(manifest(estimator("LM", role="spec", methods=[line]))), "LM")
    assert "    def to_text(self" in body
    assert ("    def __repr__(self):\n        return self.to_text() if self.__dict__.get('_handle') else "
            "_Estimator.__repr__(self)") in body  # (a closed one: the line every estimator has, never a refusal)


def test_python_layer_args_call_the_layer_method_they_name():
    # api-parity2-a row 56: Sequential.add("linear", 16) is linear(16)
    add = method("add", op="TRANSFORM", inputs=(), form="self", python_positional=["kind"], python_layer_args="kind",
                 params=[param("kind", None, value="str", required=True, stage="call")])
    text = estimators_text(manifest(estimator("Seq", role="spec", methods=[add])))
    assert "    def add(self, kind, *args, **kwargs):" in text
    assert "            return _layer(*args, **kwargs)" in text


def test_a_check_of_a_named_array_keeps_the_arrays_name():
    # api-parity2-b row 11: CausalLM.check(ids, *, method=None)
    check = method("check", op="PREDICT", inputs=(), form="result", call="admit",
                   arrays=[{"name": "ids", "dtypes": ["I64"], "rank": 2}],
                   params=[param("method", None, value="str|None", stage="call")],
                   outputs=[{"name": "value", "kind": "data", "dtype": "U8", "text": "json"}])
    text = estimators_text(manifest(estimator("LM", role="spec", methods=[check])))
    assert "    def check(self, ids, *, method=None, **kwargs):" in text
    assert "        return _Estimator.check(self, ids, method=method, **kwargs)" in text


def test_python_call_function_makes_the_object_callable():
    # api-parity2-b row 13: make_scorer's scorer(estimator, X, y)
    text = estimators_text(manifest(estimator("Scorer", role="spec", methods=[],
                                              python_call_function="model_selection.scorer_call")))
    assert "        return FUNCTIONS['model_selection']['scorer_call'](self, *args, **kwargs)" in text


def test_python_static_functions_are_static_methods():
    # audit w1104a: scikit-learn's ElasticNet.path = staticmethod(enet_path)
    text = estimators_text(manifest(estimator("Net", methods=[], python_static_functions={
        "path": "linear_model.enet_path"})))
    assert "    @staticmethod\n    def path(*args, **kwargs):" in text
    assert "        return FUNCTIONS['linear_model']['enet_path'](*args, **kwargs)" in text


def test_refused_methods_say_why():
    # lane w1107: an optimizer's hooks: AttributeError with the manifest's reason, so hasattr() answers False
    text = estimators_text(manifest(estimator("Net", methods=[], refused_methods={"register_step_pre_hook": "no hooks"})))
    assert "    register_step_pre_hook = _Unavailable('no hooks')" in text


def test_python_record_class_is_a_class_the_function_makes():
    # api-parity2-b rows 1-2: lowbit.BF16Weight(bits) is a class with `format` and a repr
    f = function("BF16Weight", arrays=[{"name": "bits", "optional": False}],
                 outputs=[{"name": "bits", "kind": "data"}, {"name": "repr", "kind": "data"}],
                 python_record_class={"constants": {"format": "bfloat16"}, "repr": "repr"})
    text = pt.functions_py(manifest(estimator(), functions=[f]))
    compile(text, "_generated_functions.py", "exec")
    assert "def _BF16Weight_make(bits):" in text
    assert ("BF16Weight = _record_type('BF16Weight', _BF16Weight_make, {'format': 'bfloat16'}, 'repr', "
            "_BF16Weight_make.__doc__)") in text
    assert "'BF16Weight': BF16Weight" in text


def test_a_tuple_argument_left_out_of_the_positional_order_is_keyword_only():
    # api-parity2-a row 58: Sequential.fit(..., graph=None), graph = (edge_index, edge_weight)
    arrays = [{"name": "graph", "dtypes": ["I64"], "rank": 2, "optional": True},
              {"name": "graph_weight", "dtypes": ["F32"], "rank": 1, "optional": True}]
    fit = method("fit", inputs=("X", "y"), arrays=arrays, python_tuple_keyword={"graph": ["graph", "graph_weight"]})
    text = estimators_text(manifest(estimator("Seq", role="regressor", methods=[fit])))
    head = text.split("    def fit(self", 1)[1].split("\n", 1)[0]
    assert "graph=None" in head
    assert "graph, graph_weight = _tuple_items(graph, (None, None,))" in text


def test_label_sets_take_one_argument_y():
    # mlb-fix's FOR api-fix: MultiLabelBinarizer.fit(y), the sets as the block's entries "y" (the core counts them)
    ragged = {"y": {"counts": "X", "values": "y"}}
    fit = method("fit", inputs=(inp("X", shape="[n,1]"), "y"), python_ragged=ragged)
    tr = method("transform", op="TRANSFORM", inputs=(inp("X", shape="[n,1]"), "y"), form="rows", shape="[n,k]",
                python_ragged=ragged)
    text = estimators_text(manifest(estimator("MLB", role="transformer", methods=[fit, tr])))
    assert "    def fit(self, y):" in text and "return self._label_sets(_M_MLB_fit, y)" in text
    assert "    def transform(self, y):" in text and "return self._label_sets(_M_MLB_transform, y)" in text
    assert "_ragged_labels" not in text


def test_a_class_with_a_model_file_takes_its_own_load_constructor():
    # api-parity2-a row 59: Sequential.load(path, numeric_mode, device) is the class's, not the runtime's
    seq = estimator("Seq", role="regressor", model_file=True, model_format="MLCKPT01")
    load = estimator("Seq.load", role="regressor", constructs="Seq", constructor="load", methods=[],
                     params=[param("path", None, value="str", required=True, path="read"),
                             param("numeric_mode", None, value="str|None")])
    est, left = offered(manifest(seq, load))
    assert not any(name == "Seq.load" for name, _m, _why in left), left
    assert "    def load(cls, path, numeric_mode=" in estimators_text(manifest(seq, load))


# ---- audit w513a: python -m mojolearn after the verify functions moved into the module `verification`

#: the command words and selector flags (with how many values each takes) of v0.9.1's `python -m mojolearn`, byte for
#: byte: the move renames library functions only, never a command, an argument or an exit code
OLD_CLI_WORDS = ("env", "check-fixture", "install-reference", "identity", "verify-model", "verify-generation",
                 "verify-causal-lm", "verify-graph", "verify-distributed-program", "verify-partitioned-program",
                 "conformance export", "conformance validate", "conformance diff")
#: lane w1211: the commands of the catalog, after them, each the function catalog.<command>
CATALOG_CLI_WORDS = ("search", "describe", "example", "installed", "portability", "solvers")
OLD_CLI_FLAGS = (("--tamper-test", 0), ("--cross-check", 1), ("--compare", 2), ("--commitment", 1),
                 ("--challenge", 1), ("--report", 0), ("--recipe", 1), ("--show-paths", 0), ("--check", 1))
#: the 20 verify functions, each `verification.<name>` (was the top-level `verify_<name>`)
VERIFICATION_NAMES = ("causal_lm", "challenge", "check_fixture", "check_model", "commitment", "compare", "cross_check",
                      "distributed_program", "env", "generation", "graph", "identity", "install_reference", "lanes",
                      "model", "partitioned_program", "recipe", "report", "show_paths", "tamper_test")


def _schema_function_paths():
    """Every public function path of src/core/schema/functions/*.json (its file's module, a dot, its name)."""
    out = set()
    for path in sorted((ROOT / "src" / "core" / "schema" / "functions").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        module = doc.get("module") or ""
        out |= {(module + "." if module else "") + f["name"] for f in doc.get("functions") or [] if isinstance(f, dict)}
    return out


def test_the_command_words_are_unchanged_and_every_command_names_a_schema_function():
    assert tuple(c for c, _p in pt.CLI_COMMANDS) == OLD_CLI_WORDS + CATALOG_CLI_WORDS
    assert all(p == "catalog." + c for c, p in pt.CLI_COMMANDS if c in CATALOG_CLI_WORDS)
    assert tuple((s[0], s[2]) for s in pt.CLI_SELECTORS) == OLD_CLI_FLAGS
    targets = [p for _c, p in pt.CLI_COMMANDS] + [s[1] for s in pt.CLI_SELECTORS] + ["verification.lanes"]
    paths = _schema_function_paths()
    assert [p for p in targets if p not in paths] == []
    moved = [p for p in targets if not p.startswith(("conformance_", "catalog."))]
    assert all(p.startswith("verification.") for p in moved), moved


def test_no_verify_function_keeps_its_old_top_level_spelling():
    paths = _schema_function_paths()
    for name in VERIFICATION_NAMES:
        assert "verification." + name in paths, name
        assert "verify_" + name not in paths, name
    for name in ("activity_begin", "activity_end", "mode_policy_mask"):
        assert "diagnostics." + name in paths and name not in paths, name
    assert "models.verify_catalog_entry" in paths  # stays where it is


def test_a_command_whose_function_is_missing_is_refused_loudly():
    # (a rename the table missed made the command vanish from the command line unseen)
    with pytest.raises(ValueError, match="names no function of the manifest"):
        pt.main_py(manifest(estimator(), functions=[function("other")]))


def test_the_dispatch_reads_the_function_by_module_and_name():
    # FUNCTIONS[module][name]: "verification.lanes" under "verification", "conformance_export" under the package ("")
    paths = sorted(_schema_function_paths())
    functions = [function(p.rsplit(".", 1)[-1], path=p, module=p.rsplit(".", 1)[0] if "." in p else "")
                 for p in paths if p.startswith(("verification.", "conformance_", "catalog."))]
    text = pt.main_py(manifest(estimator(), functions=functions))
    compile(text, "__main__.py", "exec")
    assert "    module, _dot, name = path.rpartition('.')" in text
    assert "    answer = _F.FUNCTIONS[module][name](*first, **given)" in text
    assert "'verify-model'" in text and "'verification.model'" in text and "'verification.tamper_test'" in text


def test_a_command_whose_answer_is_a_text_prints_it_as_it_is(capsys):
    # lane w1211: the generated command line over a stand-in of the functions: the positional word, a switch, a switch that
    # can be said both ways, a number, the plain text printed as it is, and a refusal on the error stream with exit 2
    paths = sorted(_schema_function_paths())
    functions = [function(p.rsplit(".", 1)[-1], path=p, module=p.rsplit(".", 1)[0] if "." in p else "")
                 for p in paths if p.startswith(("verification.", "conformance_", "catalog.")) and p != "catalog.search"]
    search = function("search", path="catalog.search", module="catalog",
                      params=[param("query", None, value="str", required=True),
                              param("differentiable", None, value="bool|None"), param("limit", 20, value="int"),
                              param("as_json", False, value="bool")],
                      outputs=[{"name": "text", "kind": "data", "dtype": "U8", "text": "utf8"}])
    search["signature"][0]["keyword_only"] = False
    text = pt.main_py(manifest(estimator(), functions=functions + [search]))
    assert "TEXTS = ('catalog.search',)" in text
    calls = []

    def asked(*first, **given):
        calls.append((first, given))
        if first == ("?",):
            raise ValueError("query '?' holds no word")
        return "linear_model.Ridge\testimator\tLeast squares."

    class Functions:
        FUNCTIONS = {"catalog": {"search": asked}}

    for line, instead in (("from . import _generated_functions as _F", "_F = stand_in"),
                          ("from ._runtime import error_details", "error_details = lambda e: {'reason': str(e)}")):
        assert line in text
        text = text.replace(line, instead)
    held = {"__name__": "mojolearn_capi.__main__", "stand_in": Functions}
    exec(compile(text, "__main__.py", "exec"), held)
    assert held["main"](["search", "ridge", "--no-differentiable", "--limit", "3", "--json"]) == 0
    assert held["main"](["search", "ridge", "--differentiable"]) == 0
    assert calls == [(("ridge",), {"differentiable": False, "limit": 3, "as_json": True}),
                     (("ridge",), {"differentiable": True})]
    assert capsys.readouterr().out == "linear_model.Ridge\testimator\tLeast squares.\n" * 2
    assert held["main"](["search", "?"]) == 2
    told = capsys.readouterr()
    assert told.out == "" and "query '?' holds no word" in told.err
    # (under --json the refusal is the object every command answers)
    assert held["main"](["search", "?", "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {"reason": "query '?' holds no word"}


def test_the_command_line_prints_a_refusal_as_its_object_under_json(capsys):
    # lane w1212: with --json a refused command prints {error, operation, argument, reason, supported, see} and exits 2;
    # without it the exception is raised as before
    paths = sorted(_schema_function_paths())
    functions = [function(p.rsplit(".", 1)[-1], path=p, module=p.rsplit(".", 1)[0] if "." in p else "")
                 for p in paths if p.startswith(("verification.", "conformance_", "catalog."))]
    text = pt.main_py(manifest(estimator(), functions=functions))
    text = text.replace("from . import _generated_functions as _F\n", "_F = None\n")
    text = text.replace("from ._runtime import error_details\n",
                        "error_details = lambda e: {'error': 'INVALID_ARGUMENT', 'reason': str(e)}\n")
    words = {"__name__": "main_under_test"}
    exec(compile(text, "__main__.py", "exec"), words)
    assert words["main"](["cross-vendor", "worker", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "INVALID_ARGUMENT"
    with pytest.raises(ValueError):
        words["main"](["cross-vendor", "worker"])


def test_a_keyword_named_x_on_a_method_without_an_x_input_is_offered():
    # lane w620c (a parity defect: FeatureHasher.fit(X=None, y=None) and DictVectorizer.fit(X), whose X is a keyword
    # value the core's hook reads, inputs [], were refused "its keyword X is also an input's name", so Python alone had
    # neither class): a keyword is refused only when the method takes an input of that name
    fit = method("fit", op="TRANSFORM", inputs=(), form="self", query=0, python_positional=["X", "y"],
                 params=[param("X", None, value="list|None", stage="call", items="any"),
                         param("y", None, value="list|None", stage="call", items="any")])
    est, left = offered(manifest(estimator("H", methods=[fit])))
    assert "H" in est, left
    clash = method("fit", inputs=("X",), params=[param("X", None, value="list|None", items="any")])
    _est, left = offered(manifest(estimator("K", methods=[clash])))
    assert any("its keyword X is also an input's name" in str(row) for row in left), left


def test_every_single_cell_data_method_has_a_python_signature():
    # lane w651 (a parity defect: SingleCellData.set was not offered in Python, "its required argument data follows an
    # optional one": set(slot, key='', data) has no Python signature, so a Python user could read an .h5ad file but not
    # build a container): in the schema's Python positional order of every method of the container (set, get, keys,
    # describe; its constructor takes nothing) no required argument follows an optional one: block_signature's rule
    schema = json.loads((ROOT / "src/core/schema/single_cell_data.json").read_text(encoding="utf-8"))
    (scd,) = schema["estimators"]
    assert scd["params"] == [] and scd["signature"] == []
    for m in scd["methods"]:
        arrays = {a["name"]: not a.get("optional") for a in m.get("arrays") or []}
        params = {p["name"]: bool(p.get("required")) for p in m["params"] if not p.get("keyword_only")}
        order = list(m.get("python_positional") or []) or list(params)
        seen_optional = None
        for name in order:
            required = arrays[name] if name in arrays else params[name]
            assert not (required and seen_optional), "%s: required %s follows optional %s" % (
                m["name"], name, seen_optional)
            seen_optional = seen_optional or (None if required else name)
    by = {m["name"]: m for m in scd["methods"]}
    assert by["set"]["python_positional"] == ["slot", "key", "data"]
    assert next(p for p in by["set"]["params"] if p["name"] == "key").get("required") is True
