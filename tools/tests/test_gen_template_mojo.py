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

OUT = mojo_template.OUT
CASES = mojo_template.FUNCTION_CASES_OUT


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
    return m


def render(man, function_conformance=None):
    return mojo_template.render(man, {"estimators": []}, function_conformance)


def test_names_returns_the_string_list_with_its_text_keyword():
    names = method("get_feature_names_out", "NAMES", "result", inputs=[], positional=[],
                   params=[{"name": "input_features", "value": "list|None", "default": None, "keyword_only": False,
                            "stage": "call", "doc": "Names."}])
    text = render(manifest([estimator(methods=[method(), names])]))[OUT]
    assert ("def get_feature_names_out(mut self, *, input_features: Optional[List[String]] = None) raises -> "
            "List[String]:") in text
    assert "values.append(named_texts(input_features.value()))" in text
    assert '.texts(String("names"))' in text


def test_result_object_struct_and_its_reader():
    attrs = [{"name": n, "dtype": "F64", "rank": 1, "shape": "[n]", "doc": n + "."} for n in ("observed", "trend")]
    fit = method(result_object={"class": "DecomposeResult", "attributes": ["observed", "trend"]})
    text = render(manifest([estimator(methods=[fit], attributes=attrs)]))[OUT]
    assert "struct DecomposeResult(Movable):" in text
    assert "    def __init__(out self, var observed: List[Float64], var trend: List[Float64]):" in text
    assert "    def decompose_result(self) raises -> DecomposeResult:" in text
    assert ('return DecomposeResult(self.member.attribute_as_f64(String("observed")), '
            'self.member.attribute_as_f64(String("trend")))') in text


def test_load_and_save_only_where_the_model_file_serves_the_class():
    on = render(manifest([estimator(model_file=True)]))[OUT]
    assert "    def load(bytes: List[UInt8]) raises -> Self:" in on and "def save(self)" in on
    assert "        return Self(wrapped=member^)" in on
    assert "        return Self(wrapped=self.member.clone())" in on
    off = render(manifest([estimator(model_file=False)]))[OUT]
    assert "def load(" not in off and "def save(self)" not in off
    assert "T: save / load: the model file does not serve this class" in off
    assert "def clone(self) raises -> Self:" in off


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
    assert "    def step(mut self, mut optimizer: Member, grads: List[MemberMatrix], *, " in text
    assert "            arrays_.append(optimizer.held[k_])" in text
    assert '        keys.append(String("optimizer"))\n        values.append(optimizer.estimator_value())' in text
    assert "params: List[MemberMatrix]" not in text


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


def test_kwargs_version_and_beta():
    text = render(manifest([estimator(kwargs=True)], package_version="1.2.3"))[OUT]
    assert "the aliases its Python **kwargs take" in text
    assert 'comptime MOJO_API_PACKAGE_VERSION = "1.2.3"' in text
    assert "Mojolearn is beta" in text and "alpha" not in text


def test_function_cases_texts_text_arrays_and_a_left_rank():
    f = {"name": "f", "module": "m", "path": "m.f", "doc": "F.", "c_pending": None,
         "arrays": [{"name": "a", "rank": 1, "dtypes": ["TEXT"]}], "outputs": [], "params": []}
    fc = {"functions": [{"function": "m.f", "unknown_keyword": "TypeError: bogus", "cases": [
        {"source": "c", "values": [{"key": "t", "kind": "texts", "texts": ["a", "b"]}],
         "arrays": [{"key": "a", "dtype": "TEXT", "rows": 2, "cols": 4, "data": ["x", "y"]}],
         "expect": [{"name": "out", "text": "x\x00"}]},
        {"source": "r", "arrays": [{"key": "a", "dtype": "F64", "rows": 2, "cols": 4, "shape": [2, 2, 2],
                                    "data": [0.0] * 8}], "expect": []}]}]}
    text = render(manifest(functions=[f]), fc)[CASES]
    assert 'named_texts(_texts([String("a"), String("b")]))' in text
    assert "arrays_c0.append(FunctionArray.text(a_c0_0))" in text
    assert '_expect_text(out_c0, String("out"), want_c0_0, String(' in text
    assert "FunctionArray has no rank above 2" in text
