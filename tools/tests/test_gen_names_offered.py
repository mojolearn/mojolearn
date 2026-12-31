# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EVERY NAME OF THE SCHEMA IS IN EVERY LANGUAGE (audit w1232a): what a generated file says it leaves out has its reason in
src/capi/tests/stand_in/forms_exclusions.json ("left"), and the forms whose absence that reading found: the frozen
distributions whose functions hold different values, a class or a method with a name of the runtime's, a required argument
after an optional one, one name's array form and tensor form. Small manifests by hand; no build, no core.

    python3 -m pytest -q tools/tests/test_gen_names_offered.py
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter_templates import (cpp_template, go_template, julia_template, lean_template, mojo_template, plan,  # noqa: E402
                               python_template, rust_template)
import manifest_facts  # noqa: E402

EXCLUSIONS = ROOT / "src" / "capi" / "tests" / "stand_in" / "forms_exclusions.json"
#: each language's generated files that say what they leave out
FILES = {
    "cpp": ["cpp/include/mojolearn/estimators.hpp", "cpp/include/mojolearn/functions.hpp"],
    "go": ["go/mojolearn/estimators_generated.go", "go/mojolearn/functions_generated.go"],
    "rust": ["rust/mojolearn/src/estimators.rs", "rust/mojolearn/src/functions.rs"],
    "lean": ["lean/Mojolearn/Generated.lean"],
    "julia": ["julia/Mojolearn.jl/src/estimators_generated.jl", "julia/Mojolearn.jl/src/functions_generated.jl"],
    "r": ["r/mojolearn/R/estimators_generated.R"],
    "matlab": ["matlab/mojolearn/+mojolearn/+internal/ml_generated.m"],
    "python": ["python_capi/mojolearn_capi/_generated_estimators.py", "python_capi/mojolearn_capi/_generated_functions.py"],
    "mojo": ["src/mojo_api/estimators_generated.mojo", "src/mojo_api/functions_generated.mojo"]}
#: a row of the list at a file's head: the comment mark, three blanks (Mojo's docstring: them alone), the name, the reason
HEAD_ROW = re.compile(r"^\W{0,3}   (?=\S)[^:]+: ")
LEFT = re.compile(r"^\s*(?://[/!]?|--|#|%)\s*LEFT: ")


def left_lines(text):
    """The lines of a generated file that say what it leaves out."""
    found, listed = [], False
    for line in text.splitlines():
        if "NOT OFFERED IN THIS PASS" in line:
            listed = True
        elif LEFT.match(line) or (listed and HEAD_ROW.match(line)):
            found.append(line)
        else:
            listed = False
    return found


@pytest.mark.parametrize("language", sorted(FILES))
def test_what_a_language_leaves_out_has_its_reason(language):
    reasons = (json.loads(EXCLUSIONS.read_text(encoding="utf-8")).get(language) or {}).get("left") or {}
    bare = [line for name in FILES[language] for line in left_lines((ROOT / name).read_text(encoding="utf-8"))
            if not any(words in line for words in reasons)]
    assert bare == [], "%d names %s leaves out with no reason, the first: %s" % (len(bare), language, bare[:5])


def test_the_lines_that_leave_a_name_out_are_found():
    text = "\n".join(["// x", "// NOT OFFERED IN THIS PASS (plan.py):", "//   A.b: C++: no form", "//   C: no fit", "#pragma",
                      "    // LEFT: D.e: a reason", "int f();  // was LEFT: before"])
    assert left_lines(text) == ["//   A.b: C++: no form", "//   C: no fit", "    // LEFT: D.e: a reason"]
    assert left_lines(' NOT OFFERED IN THIS PASS:\n   P: fit takes X\n"""\n   q: r') == ["   P: fit takes X"]


# ---- the frozen distributions


VALUES = {"device": "str|None", "allow_singular": "bool"}


def law_function(module, name, required, optional, values, holds):
    names = required + optional + values
    return {"path": module + "." + name, "module": module, "name": name, "doc": "A law's %s." % name, "c_pending": None,
            "signature": [{"name": n, "array": n not in VALUES, "keyword_only": n == "device"} for n in names],
            # (the rank is stated by every array of the manifest, "[...]" as "any": Go writes it)
            "arrays": [{"name": n, "dtypes": ["F64"], "shape": "[...]", "rank": "any", "optional": n in optional, "doc": "An array."}
                       for n in required + optional],
            "params": [{"name": n, "value": VALUES[n], "default": None if n == "device" else False, "doc": "A value.",
                        "keyword_only": n == "device"} for n in values],
            "outputs": [{"name": "out", "kind": "data", "dtype": "F64", "shape": "[...]"}],
            "frozen": {"holds": holds, "doc": "A frozen law."}}


def laws():
    """multivariate_normal's (pdf has a value that entropy has not) and matrix_normal's (pdf's own mean is optional and stands
    before the held arrays) shapes."""
    wide, matrix = ["mean", "cov", "device"], ["rowcov", "colcov", "device"]
    return manifest_facts.with_facts({
        "schema_hash": 7, "abi_version": 17, "package_version": "0", "estimators": [], "constants": [], "functions": [
            law_function("stats.wide", "pdf", ["x"], ["mean", "cov"], ["allow_singular", "device"], wide),
            law_function("stats.wide", "entropy", [], ["mean", "cov"], ["device"], wide),
            law_function("stats.matrix", "pdf", ["X"], ["mean", "rowcov", "colcov"], ["device"], matrix),
            law_function("stats.matrix", "entropy", [], ["rowcov", "colcov"], ["device"], matrix)]})


def test_cpp_holds_the_values_every_function_of_the_law_has():
    top = {n: "runtime" for n in cpp_template.SCOPE_RESERVED}
    text = cpp_template.functions_hpp(plan.language_plans("cpp", laws()), top, {"mojolearn": top})
    assert "LEFT" not in text and text.count("struct frozen {") == 2
    assert "entropy_params params_;" in text and "pdf_params params_;" in text  # (the wide law's; the matrix law's first)
    assert "pdf_params params = pdf_params()" in text  # (allow_singular is pdf's own)


def test_go_and_rust_have_both_frozen_forms():
    text = go_template.render(laws(), {"schema_hash": 7, "fixture": {"rows": 2, "cols": 1, "x": [0.0, 1.0]}, "estimators": []})[
        "go/mojolearn/functions_generated.go"]
    assert "// LEFT" not in text
    assert "func (d StatsMatrixFrozen) Pdf(xArg Array, meanArg Array) (Outputs, error) {" in text or (
        "type StatsMatrixFrozen struct" in text and "type StatsWideFrozen struct" in text)
    text = rust_template.functions_text(plan.language_plans("rust", laws()))
    assert "// LEFT" not in text and text.count("pub struct Frozen<'a> {") == 2


# ---- names of the runtime's


# (inputs_word: the core's MOJOLEARN_INPUT_* mask of the inputs, X alone, which the manifest states and C++ writes)
FIT = {"name": "fit", "op": "FIT", "fit_output": None, "inputs": [{"name": "X", "dtype": "F32", "shape": "[n,d]"}], "inputs_word": 1,
       "output": {"form": "self", "dtype": None, "shape": None, "role": "values"}, "positional": ["X"], "params": [],
       "doc": "Fit."}


def manifest(estimators, functions=()):
    return manifest_facts.with_facts({"schema_hash": 7, "abi_version": 17, "package_version": "0", "constants": [],
                                      "estimators": list(estimators), "functions": list(functions)})


def estimator(name, methods=(FIT,), params=(), **kw):
    return dict({"name": name, "family": "F", "kind": 0, "role": "transformer", "doc": "A class.", "devices": ["cpu"],
                 "modes": ["identical"], "routed": True, "c_pending": None, "params": list(params), "attributes": [],
                 "methods": [dict(m) for m in methods]}, **kw)


def test_a_class_with_a_name_of_the_runtimes_is_there():
    # GEE's Nested, beside the runtimes' Nested value; Rust's Session, whose builder had the name of a runtime trait
    text = cpp_template.estimators_hpp(manifest([estimator("Nested")]), {n: "runtime" for n in cpp_template.SCOPE_RESERVED})
    assert "LEFT" not in text and "class NestedEstimator : public Model {" in text and 'Model("Nested", ' in text
    offered, left = rust_template.rust_offered(plan.build_plans(manifest([estimator("Nested"), estimator("Session")])))
    assert [e["name"] for e in offered] == ["Nested", "Session"] and left == []
    assert rust_template.rust_type("Nested", "t") == "NestedEstimator" and rust_template.rust_type("Session", "t") == "Session"
    assert "pub trait SessionClass {" in (ROOT / "rust/mojolearn/src/runtime.rs").read_text(encoding="utf-8")
    assert "Nested" not in lean_template.RUNTIME_NAMES
    assert "inductive NestedEstimator where" in (ROOT / "lean/Mojolearn/Runtime.lean").read_text(encoding="utf-8")


def test_an_argument_named_kwargs_leaves_no_function_out():
    # SciPy's least_squares(fun, x0, .., args=(), kwargs={})
    f = {"path": "optimize.ls", "module": "optimize", "name": "ls", "doc": "Least squares.", "c_pending": None,
         "signature": [{"name": "x0", "array": True, "keyword_only": False}, {"name": "kwargs", "array": False, "keyword_only": False}],
         "arrays": [{"name": "x0", "dtypes": ["F32"], "shape": "[n]", "optional": False, "doc": "X."}],
         "params": [{"name": "kwargs", "value": "dict|None", "default": None, "doc": "K.", "keyword_only": False}],
         "outputs": [{"name": "x", "kind": "data", "dtype": "F32", "shape": "[n]"}]}
    functions, left = julia_template.julia_functions(plan.build_plans(manifest([], [f])))
    text = "\n".join(julia_template.function_text(functions[0]))
    assert left == [] and "ls(x0; kwargs = Mojolearn._UNSET, rest_...) = " in text and text.count(", rest_)") == 1
    plans = plan.language_plans("lean", manifest([], [f]))
    functions, left = lean_template.lean_functions(plans, lean_template.module_namespaces(plans, []), [])
    text = "\n".join(lean_template.function_text(functions[0], 0))
    assert left == [] and "(kwargs_ : Arg := .unset) (kwargs : Kwargs := #[])" in text and '("kwargs", kwargs_)' in text


# ---- Python


def admit(name, params=(), arrays=(), **kw):
    return dict({"name": name, "op": "PREDICT", "fit_output": None, "inputs": [], "call": "admit", "query": 1, "doc": "D.",
                 "output": {"form": "result", "dtype": None, "shape": None, "role": "values"}, "params": list(params),
                 "outputs": [{"name": "y", "kind": "tensor", "dtype": "I64", "doc": "Y."}], "arrays": list(arrays),
                 "positional": [a["name"] for a in arrays] + [p["name"] for p in params if not p.get("keyword_only")]}, **kw)


def value(name, kind="int", **kw):
    return dict({"name": name, "value": kind, "default": None, "keyword_only": False, "stage": "call", "doc": "V."}, **kw)


def block(name, **kw):
    return dict({"name": name, "role": "input", "dtypes": ["F32"], "rank": 2, "optional": False, "variadic": False,
                 "doc": "An array."}, **kw)


def python_text(*estimators):
    man = manifest(estimators)
    _offered, left = python_template.python_offered(man)
    text = python_template.estimators_py(man)
    compile(text, "_generated_estimators.py", "exec")
    return text, left


def test_a_saved_state_goes_back_by_its_own_name():
    # torch's load_state_dict(state_dict): the argument and the named arrays it holds had one name
    load = admit("load_state_dict", [value("state_dict", "dict", required=True, python_dict_flatten=True)], arrays_named=True,
                 outputs=[{"name": "none", "kind": "none", "dtype": None, "doc": "Nothing."}])
    text, left = python_text(estimator("SGD", [FIT, load]))
    assert left == [] and "def load_state_dict(self, state_dict):" in text
    assert "_arrays, state_dict = _flatten_dict(state_dict)" in text and "_S_M_SGD_load_state_dict, _arrays)" in text


def test_a_required_value_after_an_optional_one_is_refused_by_the_core():
    # torch.gather(input, dim, index), whose dim NumPy's axis may name; CyclicLR(optimizer, base_lr=None, max_lr)
    gather = admit("gather", [value("input", required=True), value("dim", "int|None"), value("index", required=True)])
    text, left = python_text(estimator("S", [FIT, gather], [value("base_lr", "float|None"), value("max_lr", "float", required=True)]))
    assert left == [] and "def gather(self, input, dim=_D_M_S_gather[1], index=_D_M_S_gather[2]):" in text
    assert "def __init__(self, base_lr=None, max_lr=_REQUIRED):" in text
    assert "_D_M_S_gather = (_REQUIRED, None, _REQUIRED)" in text


def test_an_optional_input_before_a_required_one_has_no_default():
    # scikit-learn's DummyClassifier.score(X, y, sample_weight=None), whose X may be None; and y goes with every call
    inputs = [{"name": "X", "dtype": "F32", "shape": "[n,d]", "optional": True}, {"name": "y", "dtype": "F32", "shape": "[n]"},
              {"name": "sample_weight", "dtype": "F32", "shape": "[n]", "optional": True}]
    score = dict(FIT, name="score", op="SCORE", inputs=inputs, positional=["X", "y", "sample_weight"],
                 output={"form": "scalar", "dtype": "F64", "shape": None, "role": "values"})
    staged = dict(score, name="staged_score", op="PREDICT", inputs=[dict(inputs[0], optional=False)] + inputs[1:], query=46,
                  output={"form": "rows", "dtype": "F64", "shape": "[t]", "role": "values"})
    text, left = python_text(estimator("D", [FIT, score, staged]))
    assert left == [] and "def score(self, X, y, sample_weight=None):" in text
    assert "self._named(_M_D_staged_score, X, y, sample_weight, None)" in text


def test_one_names_array_form_and_tensor_form_are_one_method():
    tensor = value("x", required=True, reading="tensor")
    session = value("session", "estimator|None", keyword_only=True)
    text, left = python_text(estimator("Conv", [
        FIT, admit("forward", arrays=[block("x")]), admit("forward_tensor", [tensor, session], python_name="forward"),
        # (a backward whose tensor form the schema lists dy first, in place of x first)
        admit("backward", arrays=[block("x"), block("dy")]),
        admit("backward_tensor", [tensor, value("dy_tensor", "int|None", reading="tensor", form_of="dy"), session],
              [block("dy", optional=True)], python_name="backward")]))
    assert left == []
    for name in ("forward", "backward"):
        assert "    def %s(self, *args, **kwargs):" % name in text
        assert "return self._%s_tensor(*args, **kwargs)" % name in text and "def _%s_array(self, x" % name in text
    assert "        given = args[0] if len(args) > 0 else kwargs.get('x')" in text
    assert "def _backward_tensor(self, x, dy=None, *, session=" in text


def test_a_tensor_form_whose_one_argument_may_be_either():
    # LayerNorm.backward(dy): the tensor form takes dy as an array or as a tensor, and no argument comes before it
    text, left = python_text(estimator("Norm", [
        FIT, admit("backward", arrays=[block("dy")]),
        admit("backward_tensor", [value("dy_tensor", "int|None", reading="tensor", form_of="dy"),
                                  value("session", "estimator|None", keyword_only=True)],
              [block("dy", optional=True)], python_name="backward")]))
    assert left == [] and "        given = args[0] if len(args) > 0 else kwargs.get('dy')" in text
    assert "def _backward_tensor(self, dy=None, *, session=" in text and "def _backward_array(self, dy" in text


# ---- the names a language has already


def test_an_object_with_a_name_of_the_runtimes_and_one_in_lower_case():
    # scipy.odr's Model, beside the C++ runtime's Model, and numpy.poly1d in Rust, which the functions that answer one
    # (special.legendre) name as its own row does (test_gen_objects.py has the classes written with these names)
    assert cpp_template.object_class("Model") == "ModelObject" and cpp_template.object_class("Data") == "Data"
    assert rust_template.object_type("poly1d", "t") == "Poly1d" and rust_template.object_type("BSpline", "t") == "BSpline"


# ---- Mojo


def test_mojo_fits_the_series_of_a_vector_of_times():
    # ProphetForecaster.fit(t [o], y [s,o]): the shared offer refused every fit on a vector X
    fit = dict(FIT, inputs=[{"name": "X", "dtype": "given", "shape": "[o]"}, {"name": "y", "dtype": "F32", "shape": "[s,o]"}],
               positional=["X", "y"])
    text = mojo_template.render(manifest([estimator("P", [fit])]), {"estimators": []}, None)[mojo_template.OUT]
    assert "struct P(" in text and "fit takes X" not in text
    assert "    def fit(mut self, x: MemberMatrix, y: List[Float32], series: Int = 1) raises:" in text
    assert 'f32_matrix(y, series, rows, "y")' in text


@pytest.mark.parametrize("x, y, want", [("[n,d]", "[n]", (None, "1")), ("[n,d]", "[n,1]", (None, "1")), ("[n,d]", "[n,2]", (None, "2")),
                                        ("[n,d]", "[n,c]", ("targets", "targets")), ("[o]", "[s,o]", ("series", None))])
def test_mojo_gives_a_y_its_columns(x, y, want):
    # (a survival forest's y of two columns could not be given at all: its length was checked against one)
    assert mojo_template.y_columns({"inputs": [{"name": "X", "shape": x}, {"name": "y", "shape": y}]}) == want


def test_a_list_of_outputs_takes_the_methods_value():
    # DecisionTreeClassifier.predict_proba(X, check_input=True): a class of C++ and a method of Mojo without it
    proba = dict(FIT, name="predict_proba", op="PREDICT_PROBA", positional=["X", "check_input"], python_positional=["check_input"],
                 split_by_attribute="n_classes_per_output_", params=[value("check_input", "bool", default=True)],
                 output={"form": "rows", "dtype": "F64", "shape": "[n,c]", "role": "values"})
    man = manifest([estimator("Tree", [FIT, proba])])
    text = mojo_template.render(man, {"estimators": []}, None)[mojo_template.OUT]
    assert "are not offered" not in text and "def predict_proba_outputs(mut self, x: List[Float32], rows: Int, cols: Int, check_input: " in text
    assert "if len(self.member.list_counts(MEMBER_OP_PREDICT_PROBA)) == 0:" in text
    text = cpp_template.estimators_hpp(man, {n: "runtime" for n in cpp_template.SCOPE_RESERVED})
    assert "LEFT" not in text
    assert "predict_proba_outputs(const Input &X, const Value &check_input = Value(), const Keywords &keywords = Keywords())" in text
