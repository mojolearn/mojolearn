# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the Lean 4 template (lane lean4, 2026-12-07): tiny manifests rendered through the template's own
functions, the generated text checked for its forms. No Lean, no build, no core.

    python3 -m pytest -q tools/tests/test_gen_template_lean.py

Independent cases: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import lean_template as ln  # noqa: E402


def method(name, op="PREDICT", form="rows", inputs=None, outputs=None, **kw):
    m = {"name": name, "op": op, "inputs": inputs if inputs is not None else [{"name": "X", "shape": "[n,d]"}],
         "output": {"form": form, "role": "values", "dtype": "F32", "shape": "[n,k]"}, "outputs": outputs or [],
         "params": [], "fit_output": None, "query": None}
    m["positional"] = [i["name"] for i in m["inputs"]]
    m.update(kw)
    return m


def fit(**kw):
    inputs = kw.pop("inputs", [{"name": "X", "shape": "[n,d]"}, {"name": "y", "shape": "[n]"},
                               {"name": "sample_weight", "shape": "[n]", "optional": True}])
    return method("fit", op="FIT", form="self", inputs=inputs, **kw)


def estimator(methods, attributes=None, params=None, **kw):
    e = {"name": "Toy", "doc": "A toy.", "role": "regressor", "params": params or [], "methods": methods,
         "attributes": attributes or [], "devices": ["cpu"], "modes": ["identical"]}
    e.update(kw)
    return e


def manifest(estimators, **kw):
    m = {"schema_hash": 7, "abi_version": 14, "package_version": "0.9.2", "estimators": estimators,
         "functions": [], "constants": []}
    m.update(kw)
    return m


def offered_text(e):
    estimators, left = ln.lean_offered(manifest([e]))
    text = "\n".join(ln.estimator_text(estimators[0], 0)[0]) if estimators else ""
    return text, left


def test_names():
    assert ln.camel("fit_intercept") == "fitIntercept"
    assert ln.camel("n_features_in_") == "nFeaturesIn_"
    assert ln.camel("coef_") == "coef_"
    assert ln.camel("C") == "C" and ln.camel("X") == "X"
    assert ln.camel("predict_proba") == "predictProba"
    assert ln.pascal("models.config") == "Models.Config" and ln.pascal("linear_model") == "LinearModel"
    assert ln.ident("from") == "«from»" and ln.ident("alpha") == "alpha"
    assert ln.lean_string('a"b\\c\n') == '"a\\"b\\\\c\\n"'
    assert ln.lean_float(float("inf")) == "(1.0 / 0.0)" and ln.lean_float(-0.5) == "(-0.5)"
    assert ln.lean_float(1e-9) == "1e-09" and ln.lean_float(1.5e20) == "1.5e20"


def test_estimator_forms_and_slots():
    params = [{"name": "alpha", "value": "float", "default": 1.0, "doc": "Strength."},
              {"name": "from", "value": "str", "default": "a", "choices": ["a", "b"], "doc": "Where -/ from."}]
    attrs = [{"name": "coef_", "shape": "[d]", "doc": "C."}, {"name": "n_features_in_", "shape": "scalar", "doc": "N."}]
    text, left = offered_text(estimator([fit(), method("predict"), method("score", op="SCORE", form="scalar",
                                                                          inputs=[{"name": "X"}, {"name": "y"}])],
                                        attrs, params))
    assert not left
    assert "structure Toy where\n" in text and "  model : Estimator" in text
    assert "instance : Coe Toy Estimator := ⟨Toy.model⟩" in text
    assert "  alpha : Arg := .unset" in text and "  «from» : Arg := .unset" in text
    assert "Where - / from." in text and 'One of: "a", "b". Default: `"a"`.' in text
    assert 'def Params.toArgs (p : Params) : Array (String × Arg) :=\n  #[("alpha", p.alpha), ("from", p.«from»)]' in text
    assert ("def fit (m : Toy) (X : NDArray) (y : NDArray) (sampleWeight : Option NDArray := Option.none) "
            "(kwargs : Kwargs := #[]) : IO Unit := do\n"
            '  let _ ← Runtime.call m.model 0 "fit" (Option.some X) (Option.some y) sampleWeight kwargs') in text
    assert ('def predict (m : Toy) (X : NDArray) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 1 "predict" (Option.some X) Option.none Option.none kwargs') in text
    assert 'Runtime.call m.model 2 "score" (Option.some X) (Option.some y) Option.none kwargs' in text
    assert 'def nFeaturesIn_ (m : Toy) : IO Value := Runtime.attribute m.model "n_features_in_" 0' in text
    assert 'def loadState (bytes : ByteArray) : IO Toy := do return ⟨← Estimator.loadState bytes "Toy"⟩' in text
    assert "def saveModel (m : Toy)" in text


def test_left_out_with_reasons():
    rich = method("forward", call="admit", outputs=[{"name": "out", "kind": "tensor"}])
    clash = method("clone")
    text, left = offered_text(estimator([fit(), rich, clash, method("__len__", protocol="len")], model_file=False))
    reasons = {m: why for _, m, why in left}
    assert "neural surface" in reasons["forward"]
    assert "taken" in reasons["clone"]
    assert "protocol" in reasons["__len__"]
    assert "def saveModel" not in text
    _, left = offered_text(estimator([method("predict")]))
    assert left and left[0][1] is None


def test_keywords_and_keyword_inputs():
    m = method("predict", inputs=[{"name": "X"}, {"name": "exog", "optional": True}],
               params=[{"name": "return_std", "value": "bool", "default": False, "doc": "R."}])
    text, left = offered_text(estimator([fit(), m]))
    assert not left
    assert ("def predict (m : Toy) (X : NDArray) (exog : Option NDArray := Option.none) "
            "(returnStd : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value :=") in text
    assert '(Runtime.given #[("exog", Runtime.opt exog), ("return_std", returnStd)] kwargs)' in text


def test_construct_input_data():
    text, left = offered_text(estimator([fit()], construct_input="data"))
    assert not left
    assert "def new (data : NDArray) (p : Params := {}) (kwargs : Kwargs := #[]) : IO Toy := do" in text
    assert "(Option.some data)⟩" in text and "def fit " not in text


def test_functions_and_namespaces():
    f = {"path": "metrics.r2_score", "name": "r2_score", "module": "metrics", "doc": "R2.",
         "signature": [{"name": "y_true", "array": True}, {"name": "xs", "array": True},
                       {"name": "sample_weight", "array": True}, {"name": "multioutput", "array": False},
                       {"name": "out", "array": False}],
         "arrays": [{"name": "y_true", "dtypes": ["F32"], "optional": False},
                    {"name": "xs", "dtypes": ["F64"], "list": True, "optional": False},
                    {"name": "sample_weight", "dtypes": ["F32"], "optional": True}],
         "params": [{"name": "multioutput", "value": "str"}, {"name": "out", "value": "array", "dst_of": "score"}],
         "outputs": [{"name": "score", "kind": "data"}]}
    g = dict(f, path="runtime.set_x", name="set_x", module="runtime")
    m = manifest([], functions=[f, g])
    ns = ln.module_namespaces(m, [])
    assert ns["metrics"] == "Metrics" and ns["runtime"] == "RuntimeModule"
    functions, left = ln.lean_functions(m, ns, [])
    assert any("out=" in why for _, _, why in left)
    text = "\n".join(ln.function_text(functions[0], 3))
    assert ("def r2Score (yTrue : NDArray) (xs : Array NDArray) (sampleWeight : Option NDArray := Option.none) "
            "(multioutput : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value :=") in text
    assert ('Runtime.function 3 "metrics.r2_score" (#[("y_true", (Option.some yTrue)), ("sample_weight", '
            'sampleWeight)] ++ xs.map (fun a => ("xs", Option.some a))) '
            '(Runtime.given #[("multioutput", multioutput)] kwargs)') in text
    parts = ln.function_parts(functions)
    assert "namespace Mojolearn.RuntimeModule" in parts["Functions.Part00"]


def test_constants_typed():
    consts = [{"module": "astro", "name": "GM_EARTH", "value": 3.5, "doc": "G."},
              {"module": "chem", "name": "NAMES", "value": ["a", "b"], "doc": "N."},
              {"module": "resample", "name": "CODES", "value": {"mean": 0, "std": 1}, "doc": "C."},
              {"module": "x", "name": "MIXED", "value": [1, "a", None], "doc": "M."},
              {"module": "x", "name": "end", "value": 1, "doc": "E."}]
    text, left = ln.constants_text(manifest([], constants=consts), ln.module_namespaces(manifest([], constants=consts),
                                                                                       []), [], [])
    assert "def GM_EARTH : Float := 3.5" in text
    assert 'def NAMES : Array String := #["a", "b"]' in text
    assert 'def CODES : Array (String × Int64) := #[("mean", 0), ("std", 1)]' in text
    assert 'def MIXED : Value := Value.list #[Value.int 1, Value.text "a", Value.none]' in text
    assert "def schemaHash : UInt64 := 7" in text and "initialize Runtime.expectSchema schemaHash" in text
    assert any("keyword" in why for _, _, why in left)


def test_verify_tables():
    m = manifest([], verify_report=[["lane", "text"], ["kind", "int64"], ["outcome", "int64"]],
                 verify_coverage=[["name", "text"], ["lane", "int64"]], verify_flags={"tamper": 1},
                 verify_outcomes={"matched": 0, "differs": 1}, verify_kinds={"estimator": 0, "function": 1})
    text = ln.verify_text(m)
    assert 'def verifyOutcomeWords : Array String := #["matched", "differs"]' in text
    assert "structure VerifyRow where\n  lane : String\n  kind : String\n  outcome : String" in text
    assert "structure CoverageRow where\n  name : String\n  lane : Bool" in text
    assert "def verify (tamper : Bool := false) : IO (Array VerifyRow) := do" in text
    assert "lane := lane.getD i 0 != 0" in text


def test_render_never_raises_and_aggregates():
    e = estimator([fit(), method("predict")])
    conf = {"schema_hash": 7, "fixtures": {"shared": {"rows": 2, "cols": 1, "x": [0.0, 1.0], "y": [0.0, 1.0],
                                                      "y_codes": [0, 1]}},
            "estimators": [{"name": "Toy", "construct": [{"param": "alpha", "kind": "float", "value": "nan"}],
                            "refusal": {"param": "alpha", "kind": "float", "value": -1, "stage": "fit",
                                        "text": "ValueError: no"},
                            "unknown_keyword": "TypeError: bogus", "digest": True},
                           {"name": "Gone", "skip": "c_pending"}]}
    files = ln.render(manifest([e]), conf)
    agg = files["lean/Mojolearn/Generated.lean"]
    assert "import Mojolearn.Generated.Estimators.Part00" in agg and "import Mojolearn.Generated.Verify" in agg
    assert "lean/Mojolearn/Generated/Estimators/Part00.lean" in files
    cases = files["lean/Tests/ConformanceGenerated.lean"]
    assert '("alpha", Value.float (0.0 / 0.0))' in cases and 'Option.some ("alpha", Value.float (-1.0)' in cases
    assert '("Gone", "c_pending")' in cases and 'def offered : Array String := #["Toy"]' in cases
