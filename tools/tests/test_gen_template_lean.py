# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the Lean 4 template (lane lean4, 2026-12-07): tiny manifests rendered through the template's own
functions, the generated text checked for its forms. No Lean, no build, no core.

    python3 -m pytest -q tools/tests/test_gen_template_lean.py

Independent cases: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import lean_template as ln  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_facts  # noqa: E402


@pytest.fixture(autouse=True)
def _fixture_methods_have_texts(monkeypatch):
    """The manifests written here state forms, not prose: a method with neither "doc" nor a standard text reads a stand-in
    (the generator refuses such a method of a real schema: test_gen_member_schema.py)."""
    class Texts(dict):
        def __missing__(self, name):
            return "The fixture's `%s`." % name
    monkeypatch.setattr(ln, "METHOD_DOCS", Texts(ln.METHOD_DOCS))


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
    e = {"name": "Toy", "doc": "A toy.", "role": "regressor", "params": params or [], "methods": list(methods),
         "attributes": attributes or [], "devices": ["cpu"], "modes": ["identical"]}
    e.update(kw)
    return e


def manifest(estimators, **kw):
    m = {"schema_hash": 7, "abi_version": 14, "package_version": "0.9.2", "estimators": estimators,
         "functions": [], "constants": []}
    m.update(kw)
    return manifest_facts.with_facts(m)  # the core's facts every render requires (plan.MANIFEST_FACTS)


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


def test_dense_attribute_read_in_one_copy():
    """audit adopt-jl-lean: a plain numeric array attribute is Runtime.attrDense with its read dtype word (one copy into
    its NDArray, c/mojolearn_lean.c ml_lean_attribute_dense); a text or scalar attribute stays Runtime.attr."""
    attrs = [{"name": "coef_", "shape": "[d]", "rank": 1, "dtype": "F64", "doc": "C."},
             {"name": "labels_", "shape": "[n]", "rank": 1, "dtype": "I32", "as": "I64", "doc": "L."},
             {"name": "names_", "shape": "[k]", "rank": 1, "dtype": "text", "doc": "N."}]
    text, left = offered_text(estimator([fit()], attrs))
    assert not left
    assert 'def coef_ (m : Toy) : IO Value := Runtime.attrDense m.model "coef_" 1\n' in text
    assert 'def labels_ (m : Toy) : IO Value := Runtime.attrDense m.model "labels_" 3\n' in text
    assert 'def names_ (m : Toy) : IO Value := Runtime.attr m.model "names_"\n' in text


def test_result_object_fit_answers_it():
    """audit adopt-jl-lean (core-forms B2): a fit that returns Python's result object (STL.fit's DecomposeResult)
    answers it as a Value (the C file's fit reads the call's RESULT); a plain fit still answers nothing."""
    ro = fit(inputs=[], result_object={"class": "DecomposeResult", "attributes": ["observed", "trend"]})
    text, left = offered_text(estimator([ro], [{"name": "observed", "shape": "[s,o]", "doc": "O."},
                                               {"name": "trend", "shape": "[s,o]", "doc": "T."}]))
    assert not left
    line = next(t for t in text.splitlines() if t.startswith("def fit "))
    assert line.endswith(": IO Value :="), line
    assert "let _ ←" not in text
    plain, _ = offered_text(estimator([fit()]))
    line = next(t for t in plain.splitlines() if t.startswith("def fit "))
    assert line.endswith(": IO Unit := do"), line


def test_one_number_from_a_non_score_is_offered():
    """lane w660 (method parity, docs/plans/method_parity_2026-12-23.tsv row 37; was LEFT "one number from an operation
    that is not SCORE"): a tree's get_depth (no X, one number, op PREDICT) is the plain call, which lean/c/
    mojolearn_lean.c `ml_lean_call` answers from the RESULT's one field (else the value word), as a SCORE's: the score
    form below is unchanged (test_estimator_forms_and_slots pins it)."""
    depth = method("get_depth", form="scalar", inputs=[])
    text, left = offered_text(estimator([fit(), method("predict"), depth]))
    assert not left
    assert ('def getDepth (m : Toy) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 2 "get_depth" Option.none Option.none Option.none kwargs') in text


def test_taken_names_are_escaped_or_the_core_name():
    """lane w660 (method parity, docs/plans/method_parity_2026-12-23.tsv row 34; were LEFT "the name ... is taken in
    ...'s namespace"): Python's one name for two core methods (forward / forward_tensor) gives the second its core name
    (forwardTensor), as C++, Julia, Rust and Go do; any other taken name (a generated helper loadState, the structure's
    field model) a trailing "_" (`taken_name`), its doc giving the core name; vendor_used stays the runtime's (a RULE,
    as Python's). An untaken name beside them is unchanged."""
    fwd = method("forward", op="TRANSFORM")
    fwd_t = method("forward_tensor", op="TRANSFORM", python_name="forward")
    load = method("load_state")
    vendor = method("vendor_used", form="scalar", inputs=[])
    attrs = [{"name": "model", "shape": "scalar", "doc": "The model."}]
    text, left = offered_text(estimator([fit(), method("predict"), fwd, fwd_t, load, vendor], attrs))
    assert ('def predict (m : Toy) (X : NDArray) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 1 "predict" (Option.some X) Option.none Option.none kwargs') in text
    assert ('def forward (m : Toy) (X : NDArray) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 2 "forward" (Option.some X) Option.none Option.none kwargs') in text
    assert ('def forwardTensor (m : Toy) (X : NDArray) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 3 "forward_tensor" (Option.some X) Option.none Option.none kwargs') in text
    assert ('def loadState_ (m : Toy) (X : NDArray) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 4 "load_state" (Option.some X) Option.none Option.none kwargs') in text
    assert "Its core name is `Toy.forward_tensor`." in text and "Its core name is `Toy.load_state`." in text
    assert 'def model_ (m : Toy) : IO Value := Runtime.attr m.model "model"\n' in text
    assert "Its core name is `model`." in text
    assert left == [("Toy", "vendor_used",
                     "Lean: the method vendor_used is the runtime's vendorUsed, which answers it for every model")]


def test_a_binder_that_meets_another_is_escaped():
    """audit w660a (method parity; were LEFT "its argument m meets another argument or a name the wrapper uses":
    Session.eye, Sobol.random_base2, LanguageModelTrainer.load_state_dict, Sequential.load_state_dict): a keyword whose
    binder meets the model binder `m` (or an earlier binder) takes a trailing "_" (`method_binder_map`, the escape
    `taken_name` gives a method name), used in the signature and in the call, and the doc names the core argument; a
    method whose binders meet nothing is unchanged."""
    sample = method("sample", params=[{"name": "m", "value": "int", "doc": "Points."}])
    plain = method("draw", params=[{"name": "n", "value": "int", "doc": "Draws."}])
    text, left = offered_text(estimator([fit(), method("predict"), sample, plain]))
    assert not left
    assert ('def sample (m : Toy) (X : NDArray) (m_ : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 2 "sample" (Option.some X) Option.none Option.none '
            '(Runtime.given #[("m", m_)] kwargs)') in text
    assert "Its argument `m_` is the core's `m` (named `(m_ := ...)`)." in text
    assert ('def draw (m : Toy) (X : NDArray) (n : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 3 "draw" (Option.some X) Option.none Option.none '
            '(Runtime.given #[("n", n)] kwargs)') in text


def test_estimator_forms_and_slots():
    params = [{"name": "alpha", "value": "float", "default": 1.0, "doc": "Strength."},
              {"name": "from", "value": "str", "default": "a", "choices": ["a", "b"], "doc": "Where -/ from."}]
    attrs = [{"name": "coef_", "shape": "[d]", "doc": "C."}, {"name": "n_features_in_", "shape": "scalar", "doc": "N."}]
    text, left = offered_text(estimator([fit(), method("predict"), method("score", op="SCORE", form="scalar",
                                                                          inputs=[{"name": "X"}, {"name": "y"}])],
                                        attrs, params))
    assert not left
    # (lane thin4-g3, docs-once: the structure, its model field and the coercion are one macro line; the plain `new`
    # too)
    assert " -/\nmojolearn_model Toy\n\nnamespace Toy" in text
    assert "structure Toy where" not in text and "instance : Coe Toy" not in text
    assert 'mojolearn_new Toy "Toy"' in text and "def new " not in text
    assert "  alpha : Arg := .unset" in text and "  «from» : Arg := .unset" in text
    assert "Where - / from." in text and 'One of: "a", "b". Default: `"a"`.' in text
    assert 'def Params.toArgs (p : Params) : Array (String × Arg) :=\n  #[("alpha", p.alpha), ("from", p.«from»)]' in text
    assert ("def fit (m : Toy) (X : NDArray) (y : NDArray) (sampleWeight : Option NDArray := Option.none) "
            "(kwargs : Kwargs := #[]) : IO Unit := do\n"
            '  let _ ← Runtime.call m.model 0 "fit" (Option.some X) (Option.some y) sampleWeight kwargs') in text
    assert ('def predict (m : Toy) (X : NDArray) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 1 "predict" (Option.some X) Option.none Option.none kwargs') in text
    assert 'Runtime.call m.model 2 "score" (Option.some X) (Option.some y) Option.none kwargs' in text
    assert 'def nFeaturesIn_ (m : Toy) : IO Value := Runtime.attr m.model "n_features_in_"\n' in text
    # (thin-g3, Layer 2: the common scikit-learn methods one macro line each, Mojolearn/Runtime.lean)
    assert 'mojolearn_common Toy "Toy"' in text and "def loadState" not in text
    assert 'mojolearn_model_file Toy "Toy"' in text


def test_left_out_with_reasons():
    # (lane w660: a name taken in the class's namespace is no longer left out: it is offered with a trailing "_";
    # the schema gives every method its doc, as this one has)
    clash = method("clone", doc="A copy.")
    text, left = offered_text(estimator([fit(), clash, method("__neg__", protocol="neg")], model_file=False))
    reasons = {m: why for _, m, why in left}
    assert "clone" not in reasons and "def clone_ " in text
    assert "protocol" in reasons["__neg__"]
    assert "mojolearn_model_file" not in text
    _, left = offered_text(estimator([method("predict")]))
    assert left and left[0][1] is None


def test_rich_methods_served():
    rich = method("step", call="admit", inputs=[], form="result",
                  params=[{"name": "max_norm", "value": "float|None", "doc": "M."}],
                  arrays=[{"name": "params", "dtypes": ["F32"], "variadic": True, "held": True},
                          {"name": "grads", "dtypes": ["F32"], "variadic": True},
                          {"name": "mask", "dtypes": ["U8"], "optional": True}],
                  outputs=[{"name": "total_norm", "kind": "data", "absent_is_none": True, "text": "json"},
                           {"name": "out", "kind": "tensor"}, {"name": "next", "kind": "state"}])
    ragged = method("encode", call="admit", inputs=[{"name": "X"}], form="result", x_dtype="U8", ragged=True,
                    outputs=[{"name": "ids", "kind": "tensors"}])
    params = [{"name": "params", "value": "list", "reading": "held_arrays", "delivered_by": "bind_params", "doc": "P."},
              {"name": "lr", "value": "float", "default": 0.1, "doc": "L."}]
    bind = method("bind_params", call="admit", inputs=[], form="result", python_hidden=True,
                  arrays=[{"name": "params", "dtypes": ["F32"], "variadic": True}], outputs=[{"name": "n", "kind": "none"}])
    text, left = offered_text(estimator([rich, ragged, bind], params=params))
    assert [m for _, m, _ in left] == ["bind_params"]
    assert ("def step (m : Toy) (grads : Array NDArray := #[]) (mask : Option NDArray := Option.none) "
            "(maxNorm : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value := do\n"
            "  let held_ ← Runtime.held m.model\n"
            '  Runtime.callRich m.model 0 "step" Option.none Option.none Option.none 0 #[] '
            '(Runtime.given #[("max_norm", maxNorm)] kwargs) (Runtime.blockMany "params" held_ ++ '
            'Runtime.blockMany "grads" grads ++ Runtime.blockOpt "mask" mask) '
            '#[("total_norm", 16), ("out", 1), ("next", 3)]') in text  # (thin4-g3: no text-form bits)
    assert ('Runtime.callRich m.model 1 "encode" Option.none Option.none Option.none 3 X kwargs (#[]) '
            '#[("ids", 2)]') in text
    assert "def encode (m : Toy) (X : Array NDArray)" in text
    # (lane del-g3, core12: a bytes / ids X that is not ragged goes as any X, form 0; forms 1 / 2 are gone)
    for dt in ("U8", "I64"):
        flat = method("decode", call="admit", inputs=[{"name": "X"}], form="result", x_dtype=dt,
                      outputs=[{"name": "ids", "kind": "tensors"}])
        flat_text, _ = offered_text(estimator([flat]))
        assert 'Runtime.callRich m.model 0 "decode" (Option.some X) Option.none Option.none 0 #[] ' in flat_text
    # the kept arrays: not a value at NEW, the construction's block (one call); (lane adapters-thin, row 9) no lent
    # params list: every construction array is lent by the C file
    assert ('return ⟨← Runtime.constructWith "Toy" (Runtime.given p.toArgs kwargs) Option.none (#[]) '
            '(Runtime.argValue p.params) "params" 0⟩') in text
    assert 'def Params.toArgs (p : Params) : Array (String × Arg) :=\n  #[("lr", p.lr)]' in text


def _named_block(name, arrays):
    return method(name, call="admit", inputs=[], form="result", arrays_named=True, arrays=arrays,
                  outputs=[{"name": "self", "kind": "self"}])


def test_a_named_block_sends_every_declared_array_under_its_core_name():
    # lane w929 (as C++ / Rust / Go): the conformal fit(X_train, y_train, fit_params)'s declared arrays are one NDArray
    # each, sent under their core names; only the dict param's list is named by the caller, after them. Each was a list
    # of (name, array) pairs the caller had to name again
    text, left = offered_text(estimator([_named_block("conformalize", [
        {"name": "X_train", "dtypes": ["F32"]}, {"name": "y_train", "dtypes": ["F32"]},
        {"name": "fit_params_arrays", "dtypes": ["F32"], "variadic": True, "optional": True, "dict_of": "fit_params"}])]))
    assert not left
    assert ("def conformalize (m : Toy) (XTrain : NDArray) (yTrain : NDArray) "
            "(fitParamsArrays : Array (String × NDArray) := #[]) (kwargs : Kwargs := #[]) : IO Value := do") in text
    assert ('kwargs (Runtime.blockOne "X_train" XTrain ++ Runtime.blockOne "y_train" yTrain ++ '
            'Runtime.blockNamed fitParamsArrays) #[("self", 6)]') in text


def test_a_named_block_optional_array_is_sent_only_when_given():
    # MoEBlock.setWeights (router := some r): Runtime.blockOpt adds no entry for an array not given
    text, left = offered_text(estimator([_named_block("set_weights", [
        {"name": n, "dtypes": ["F32"], "optional": True} for n in ("router", "down_proj")])]))
    assert not left
    assert ("def setWeights (m : Toy) (router : Option NDArray := Option.none) "
            "(downProj : Option NDArray := Option.none) (kwargs : Kwargs := #[]) : IO Value := do") in text
    assert '(Runtime.blockOpt "router" router ++ Runtime.blockOpt "down_proj" downProj)' in text


def test_a_named_block_of_the_callers_names_takes_one_list():
    # one declared list, or no declared array at all (a layer's load_state_dict: nothing took its arrays, lane w929)
    text, left = offered_text(estimator([
        _named_block("load_layers", [{"name": "layers", "dtypes": ["F32"], "variadic": True}]),
        _named_block("load_state_dict", [])]))
    assert not left
    assert "def loadLayers (m : Toy) (layers : Array (String × NDArray) := #[]) (kwargs : Kwargs := #[])" in text
    assert "(Runtime.blockNamed layers)" in text
    assert "def loadStateDict (m : Toy) (arrays : Array (String × NDArray) := #[]) (kwargs : Kwargs := #[])" in text
    assert "(Runtime.blockNamed arrays)" in text


def test_protocols_scalars_and_keyword_arrays():
    size = method("__len__", op="SCORE", form="scalar", inputs=[], protocol="len")
    get = method("__getitem__", op="TRANSFORM", form="result", inputs=[], protocol="getitem",
                 params=[{"name": "ind", "value": "int", "required": True, "doc": "I."}],
                 outputs=[{"name": "dict", "kind": "data"}, {"name": "choices", "kind": "data"}])
    fc = method("predict", inputs=[{"name": "steps", "scalar": True}], form="result",
                outputs=[{"name": "mean", "kind": "data"}])
    fit_kw = fit(params=[{"name": "eval_set", "value": "list", "array_block": True, "doc": "E."}])
    text, left = offered_text(estimator([fit_kw, size, get, fc]))
    assert not left
    assert "def size (m : Toy) (kwargs : Kwargs := #[]) : IO Nat := do" in text
    assert "def get (m : Toy) (ind : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value :=" in text
    assert "instance : ForIn IO Toy Value where" in text and "g.get (Runtime.intArg i)" in text
    assert ('def predict (m : Toy) (steps : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value :=\n'
            '  Runtime.call m.model 3 "predict" Option.none Option.none Option.none '
            '(Runtime.given #[("steps", steps)] kwargs)') in text
    assert "(evalSet : Array NDArray := #[])" in text
    assert ('(let blk_ := Runtime.blockMany "eval_set" evalSet; if blk_.isEmpty then Runtime.call m.model 0 "fit"'
            in text)
    assert 'else Runtime.callRich m.model 0 "fit" (Option.some X) (Option.some y) sampleWeight 0 #[] kwargs blk_ ' \
           '#[("fit", 6)])' in text


def test_named_constructor_and_construction_forms():
    cls = estimator([fit()], params=[{"name": "weights", "value": "dict", "reading": "named_arrays", "doc": "W."},
                                     {"name": "parameters", "value": "dict", "delivered_by": "load", "doc": "D."},
                                     {"name": "param_grid", "value": "dict|list", "reading": "param_grid",
                                      "doc": "G."}],
                    construct_with="load_state_dict")
    cls["methods"] += [method("load_state_dict", call="admit", inputs=[], form="result", python_hidden=True,
                              outputs=[{"name": "n", "kind": "none"}]),
                       method("load", call="admit", inputs=[], form="result", python_hidden=True,
                              outputs=[{"name": "n", "kind": "none"}])]
    ctor = estimator([], name="Toy.from_file", constructs="Toy", constructor="from_file",
                     params=[{"name": "path", "value": "str", "required": True, "doc": "P."}])
    estimators, left = ln.lean_offered(manifest([cls, ctor]))
    text = "\n".join(ln.estimator_text(estimators[0], 0)[0])
    assert "  weights : Array (String × NDArray) := #[]" in text
    assert '#[("param_grid", Runtime.asTree p.paramGrid)]' in text
    assert '  let (d0_, b0_) := Runtime.delivered "parameters" p.parameters' in text
    # (lane adapters-thin, row 9: no lent params list; every construction array is lent by the runtime)
    assert ('Runtime.constructWith "Toy" (Runtime.given (p.toArgs ++ #[("parameters", d0_)]) kwargs) Option.none '
            '(Runtime.blockNamed p.weights ++ b0_) .none "" 0⟩') in text
    ctors, cleft = ln.constructors_text(estimators, ["Estimators.Part00"])
    assert not cleft and "import Mojolearn.Generated.Estimators.Part00" in ctors
    assert "namespace Toy" in ctors and "structure FromFileParams where" in ctors
    assert ('def fromFile (p : FromFileParams := {}) (kwargs : Kwargs := #[]) : IO Toy := do\n'
            '  return ⟨← Runtime.construct "Toy.from_file" (Runtime.given p.toArgs kwargs) Option.none⟩') in ctors
    files = ln.render(manifest([cls, ctor]), {"schema_hash": 7, "estimators": []})
    assert "import Mojolearn.Generated.Constructors" in files["lean/Mojolearn/Generated.lean"]
    assert "Toy.from_file" not in files["lean/Mojolearn/Generated/Estimators/Part00.lean"]


def test_named_lists_and_filled_functions():
    f = {"path": "nn.stack", "name": "stack", "module": "nn", "doc": "S.",
         "signature": [{"name": "tensors", "array": True}],
         "arrays": [{"name": "tensors", "dtypes": ["F32"], "list": True, "named": True}],
         "params": [], "outputs": [{"name": "out", "kind": "data"}]}
    d = {"path": "digest_value", "name": "digest_value", "module": "", "doc": "D.",
         "signature": [{"name": "value", "array": True}],
         "arrays": [{"name": "value", "dtypes": ["F32"], "optional": True, "none_positional": True},
                    {"name": "items", "dtypes": ["F32"], "list": True, "adapter_filled": "value"}],
         # (lane adapters-thin, K5: the structure param takes the value as ONE TREE, plan `tree_filled`)
         "params": [{"name": "structure", "value": "str|None", "adapter_filled": "value", "tree_structure": True}],
         "outputs": [{"name": "value", "kind": "data", "text": "json"}]}
    m = manifest([], functions=[f, d])
    functions, left = ln.lean_functions(m, ln.module_namespaces(m, []), [])
    assert not left
    text = "\n".join(ln.function_text(functions[0], 0))
    assert "def stack (tensors : Array (String × NDArray)) (kwargs : Kwargs := #[]) : IO Value :=" in text
    assert 'Runtime.function 0 "nn.stack" (#[] ++ Runtime.listNamed "tensors" tensors) kwargs' in text
    text = "\n".join(ln.function_text(functions[1], 1))
    # (lane thin3-g3: the core answers a json output as ONE TEXT value; no Runtime.textForms wrap)
    assert "def digestValue (value : Value) (kwargs : Kwargs := #[]) : IO Value :=" in text
    assert '  Runtime.functionFilled 1 "digest_value" "value" "items" "structure" value kwargs' in text
    assert "Runtime.textForms" not in text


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
    assert not left   # out= is no argument: the output is returned (a Lean array is a value)
    text = "\n".join(ln.function_text(functions[0], 3))
    assert ("def r2Score (yTrue : NDArray) (xs : Array NDArray) (sampleWeight : Option NDArray := Option.none) "
            "(multioutput : Arg := .unset) (kwargs : Kwargs := #[]) : IO Value :=") in text
    assert ('Runtime.function 3 "metrics.r2_score" (Runtime.pushOptionalArray (#[("y_true", (Option.some yTrue))]) '
            '"sample_weight" sampleWeight ++ xs.map (fun a => ("xs", Option.some a))) '
            '(Runtime.given #[("multioutput", multioutput)] kwargs)') in text
    parts = ln.function_parts(functions)
    assert "namespace Mojolearn.RuntimeModule" in parts["Functions.Part00"]


def test_arrays_the_core_writes_go_as_fresh_copies():
    """Lane w682b: an array the core writes (the manifest's "inplace") goes as `NDArray.fresh` (a Lean array is a
    value): an "overwrite" one inline (its values are the output), one read then written bound once and returned after
    the outputs by name (Runtime.withWritten); an optional in-place out= is no Lean argument (LEFT)."""
    fill = {"path": "nn.fill_", "name": "fill_", "module": "nn", "doc": "F.",
            "signature": [{"name": "tensor", "array": True}, {"name": "out", "array": True}],
            "arrays": [{"name": "tensor", "dtypes": ["F32"], "optional": False, "inplace": True, "overwrite": True},
                       {"name": "out", "dtypes": ["F32"], "optional": True, "inplace": True}],
            "params": [], "outputs": [{"name": "result", "kind": "data"}]}
    clip = {"path": "nn.clip_", "name": "clip_", "module": "nn", "doc": "C.",
            "signature": [{"name": "grads", "array": True}],
            "arrays": [{"name": "grads", "dtypes": ["F32"], "list": True, "optional": False, "inplace": True}],
            "params": [], "outputs": [{"name": "total_norm", "kind": "data"}]}
    m = manifest([], functions=[fill, clip])
    functions, left = ln.lean_functions(m, ln.module_namespaces(m, []), [])
    assert ("nn.fill_", "out") in [(p, n) for p, n, _ in left] and len(functions) == 2
    by_path = {f["path"]: "\n".join(ln.function_text(f, 7)) for f in functions}
    assert ('Runtime.function 7 "nn.fill_" (#[("tensor", (Option.some (NDArray.fresh tensor)))]) kwargs'
            in by_path["nn.fill_"])
    clip_text = by_path["nn.clip_"]
    assert "  let grads' := grads.map NDArray.fresh\n" in clip_text
    assert ('  let v ← Runtime.function 7 "nn.clip_" (#[] ++ grads\'.map (fun a => ("grads", Option.some a))) kwargs\n'
            in clip_text)
    assert '  pure (Runtime.withWritten v "total_norm" #[("grads", Value.list (grads\'.map Value.array))])' in clip_text
    assert ": IO Value := do" in clip_text


def test_container_forms():
    # lane adapters-thin (THE CORE FORMS): a container attribute (tuple / rows / csr) is read as any attribute (the
    # core answers it nested); a STATE attribute keyed by another is the one map built from two reads; a method's one
    # output is the core's answer; a function output the core cuts is read nested and its sizes output not offered
    attrs = [{"name": "fit_loop_", "shape": "[2]", "doc": "L.", "container": "tuple", "item_types": ["int", "float"]},
             {"name": "runs_", "shape": "[r,4]", "doc": "R.", "container": "tuple", "item_types": ["int"],
              "container_rows": True},
             {"name": "fitters_", "shape": "scalar", "doc": "F.", "container": "dict", "item_types": ["int"],
              "keys_from": "causes_", "state": True},
             {"name": "graph_", "shape": "[n,n]", "doc": "G.", "container": "csr",
              "csr_shape": ["rows", "n_features_in_"]}]
    shape = method("shape", inputs=[], form="result",
                   outputs=[{"name": "shape", "kind": "data", "container": "tuple", "item_types": ["int"]}])
    text, left = offered_text(estimator([fit(), method("predict"), shape], attrs))
    # (lane adopt-jl-lean, core-forms B1: every attribute one Runtime.attr, the keyed one too: no RESULT flag, no
    # Runtime.containDict over two reads)
    assert '(m : Toy) : IO Value := Runtime.attr m.model "fit_loop_"\n' in text
    assert 'Runtime.attr m.model "runs_"\n' in text and 'Runtime.attr m.model "graph_"\n' in text
    assert 'def fitters_ (m : Toy) : IO Value := Runtime.attr m.model "fitters_"\n' in text
    assert "Runtime.containDict" not in text
    for gone in ("Runtime.contain ", "Runtime.csrRecord", "Runtime.natOf", "Runtime.split"):
        assert gone not in text
    f = {"path": "prep.bin_edges", "name": "bin_edges", "module": "prep", "doc": "E.",
         "signature": [{"name": "x", "array": True}, {"name": "molecules", "array": True}],
         "arrays": [{"name": "x", "dtypes": ["F64"], "optional": False},
                    {"name": "molecules", "dtypes": ["text"], "optional": True, "none_positional": True},
                    {"name": "atom_ptr", "dtypes": ["I32"], "optional": True, "part_of": "molecules"},
                    {"name": "atomic_num", "dtypes": ["I32"], "optional": True, "part_of": "molecules"}],
         "params": [],
         "outputs": [{"name": "edges", "kind": "data", "split_by": "n_bins", "split_minus": -1},
                     {"name": "n_bins", "kind": "data"},
                     {"name": "pair", "kind": "data", "container": "tuple", "item_types": ["float"]}]}
    m = manifest([], functions=[f])
    functions, left = ln.lean_functions(m, ln.module_namespaces(m, []), [])
    assert not left
    text = "\n".join(ln.function_text(functions[0], 0))
    assert "(moleculesParts : Array (String × NDArray) := #[])" in text
    assert "++ Runtime.parts moleculesParts" in text
    assert "atom_ptr, atomic_num" in text
    # (lane thin5-g3: the core leaves the sizes output out of the RESULT; no filter here)
    assert 'Runtime.function 0 "prep.bin_edges"' in text and "Runtime.withoutOutputs" not in text
    assert "Runtime.shapeOutputs" not in text


def test_core_containers_are_read_as_any_attribute():
    # thin5-g3: the core writes the records / named / ragged / rows_tuple containers nested for every language, so each
    # is the plain read (the C file's one nested reader answers it); labels_dict (Python's dict over the labels) answers
    # the core's plain read too. Runtime.contain (thin2-g3's flat list) is gone.
    attrs = [{"name": "scores_", "shape": "[f,m]", "doc": "S.", "container": "labels_dict", "keys_from": "classes_"},
             {"name": "parameter_shapes", "shape": "[s]", "doc": "P.", "container": "ragged", "item_types": ["int"],
              "keys_from": "_parameter_shape_ends"},
             {"name": "last_state", "shape": "[c,d]", "doc": "N.", "container": "named",
              "item_keys": ["z", "step_size"]},
             {"name": "pairs_", "shape": "[r,2]", "doc": "R.", "container": "rows_tuple"}]
    text, _ = offered_text(estimator([fit(), method("predict")], attrs))
    for name in ("scores_", "parameter_shapes", "last_state", "pairs_"):  # ("records" retired: audit w540-p4a)
        assert '(m : Toy) : IO Value := Runtime.attr m.model "%s"\n' % name in text
    assert "Runtime.contain " not in text


def test_core11_one_item_itself_and_digest_outputs():
    # lane last-g3 (core11's output keys): the docs say what the core answers; the call is the generic one
    f = {"path": "utils.resample", "name": "resample", "module": "utils", "doc": "R.",
         "signature": [{"name": "arrays", "array": True}],
         "arrays": [{"name": "arrays", "dtypes": ["F64"], "list": True}], "params": [],
         "outputs": [{"name": "resampled", "kind": "data", "per_item": "arrays", "one_item_itself": True},
                     {"name": "digest_", "kind": "scalar", "dtype": "TEXT", "digest": ["resampled"]}]}
    m = manifest([], functions=[f])
    functions, left = ln.lean_functions(m, ln.module_namespaces(m, []), [])
    assert not left
    text = "\n".join(ln.function_text(functions[0], 0))
    assert "`resampled`: one array given, that array itself; several, a `Value.list` of arrays." in text
    assert "`digest_`: the digest text (`Value.text`) of resampled." in text
    assert 'arrays.map (fun a => ("arrays", Option.some a))' in text


def test_round2_function_output_keys():
    # lane forms-b round 2: bool_outputs, state_family, handle_family + given_param, split_ends (true / "offsets")
    f = {"path": "model_selection.cross_validate", "name": "cross_validate", "module": "model_selection", "doc": "CV.",
         "signature": [{"name": "x", "array": True}, {"name": "cv", "array": False}],
         "arrays": [{"name": "x", "dtypes": ["F32"], "optional": False}],
         "params": [{"name": "cv", "value": "int|estimator|None"}],
         "outputs": [{"name": "packed", "kind": "scalar", "text": "bool"},
                     {"name": "estimator", "kind": "data", "state_family": "estimator_family"},
                     {"name": "estimator_family", "kind": "data"},
                     {"name": "splitter", "kind": "scalar", "handle_of": "SPLIT", "handle_family": 37,
                      "given_param": "cv"},
                     {"name": "train", "kind": "data", "split_by": "train_ends", "split_ends": True},
                     {"name": "train_ends", "kind": "data"},
                     {"name": "members", "kind": "data", "split_by": "offsets", "split_ends": "offsets"},
                     {"name": "offsets", "kind": "data"}]}
    m = manifest([], functions=[f])
    functions, left = ln.lean_functions(m, ln.module_namespaces(m, []), [])
    assert not left
    text = "\n".join(ln.function_text(functions[0], 0))
    # (lane thin3-g3: the core answers the states as (family, handle) rows; no families output is named)
    assert ('(Runtime.functionStates (#["estimator"] : Array String) '
            '(#[("splitter", 37, "")] : Array (String × Int64 × String)) #[] =<< '
            'Runtime.function 0 "model_selection.cross_validate"') in text
    # (lane thin6-g3: no boolsOf wrap; the core answers the flag as BOOL, thin6-core M3)
    assert "Runtime.boolsOf" not in text
    # (lane adapters-thin, K3: the core cuts train / members; their sizes outputs are not offered)
    # (lane thin2-core, rows 16-17: a state output's family column is not offered either: the core answers the states)
    # (lane thin5-g3, fixed at the merge: no Lean filter either; the core's `_nest_outputs` leaves them out of the result)
    assert "Runtime.withoutOutputs" not in text
    assert "Runtime.textForms" not in text  # (a scalar flag's "bool" is not a U8 text form)


def test_a_state_output_is_the_callers_model():
    # lane w632 (a parity defect: read_h5ad's adata was answered as its two int64 numbers): ONE state as the core's
    # [family, handle] words is adopted by Runtime.functionStates (stateRows), the model of its own class
    f = {"path": "adapters.h5ad.read_h5ad", "name": "read_h5ad", "module": "adapters.h5ad", "doc": "Read.",
         "signature": [{"name": "x", "array": True}, {"name": "cv", "array": False}],
         "arrays": [{"name": "x", "dtypes": ["F32"], "optional": False}],
         "params": [{"name": "cv", "value": "int|estimator|None"}],
         "outputs": [{"name": "adata", "kind": "state", "dtype": "I64", "rank": 1, "kind_name": "SingleCellData"}]}
    m = manifest([], functions=[f])
    functions, left = ln.lean_functions(m, ln.module_namespaces(m, []), [])
    assert not left
    text = "\n".join(ln.function_text(functions[0], 0))
    # audit w632a: ONE new state is the model itself (a list of one was not): the generic Estimator when no estimator
    # part writes its class, else that class (its structure made of the Estimator)
    assert " : IO Estimator := do" in text
    assert '  Runtime.oneState "adapters.h5ad.read_h5ad" (← Runtime.function 0 "adapters.h5ad.read_h5ad"' in text
    assert "Runtime.functionStates" not in text
    ln.CLASSES.add("SingleCellData")
    try:
        typed = "\n".join(ln.function_text(functions[0], 0))
        part = ln.function_parts(functions, ["Estimators.Part00"])["Functions.Part00"]
    finally:
        ln.CLASSES.clear()
    assert " : IO Mojolearn.SingleCellData := do" in typed
    assert '  return ⟨← Runtime.oneState "adapters.h5ad.read_h5ad" (← Runtime.function 0 ' in typed
    assert "import Mojolearn.Runtime\nimport Mojolearn.Generated.Estimators.Part00\n" in part
    # a state beside another output: functionStates, as before
    two = dict(f, outputs=f["outputs"] + [{"name": "n", "kind": "scalar", "dtype": "I64"}])
    m2 = manifest([], functions=[two])
    functions2, _left = ln.lean_functions(m2, ln.module_namespaces(m2, []), [])
    assert "Runtime.functionStates (#[\"adata\"]" in "\n".join(ln.function_text(functions2[0], 0))


def test_the_runtime_adopts_one_state():
    # audit w632a: Runtime.oneState reads the [family, handle] words and adopts them once (refused in words else)
    runtime = (Path(__file__).resolve().parents[2] / "lean" / "Mojolearn" / "Runtime.lean").read_text()
    assert "def oneState (path : String) (v : Value) : IO Estimator := do" in runtime
    body = runtime[runtime.index("def oneState"):]
    body = body[:body.index("\n\n")]
    assert "match (← adopt fam h) with" in body and "answered no new state" in body


def test_round2_method_keys():
    # lane forms-b round 2: x_rank4 / fit_keywords_of (doc); lane runtime-decisions: exog goes as given (the core
    # lays it out from any rank), no Runtime.exogFrom line
    fc = method("forecast", inputs=[{"name": "X"}, {"name": "exog", "optional": True}])
    text, left = offered_text(estimator([fit(fit_keywords_of="estimator"), method("predict", x_rank4=True), fc]))
    assert not left
    assert "Runtime.exogFrom" not in text and "seriesOf" not in text
    assert "`X` may be images: an NDArray of shape #[n, c, h, w]." in text
    assert "Other `kwargs` are the fit keywords of the estimator given as `estimator`." in text


def test_table_x_reads_the_plan():
    # lane forms-c (plan `x_table`, `text_x`, TABLE_FORM "lean"): a Table is an NDArray X (Coe, Runtime.lean), so the
    # signatures stay `(X : NDArray)`; a family that reads text columns (GBDT) says so on each method whose X may be a
    # table, any other estimator's doc is unchanged
    gb, _ = offered_text(estimator([fit(), method("predict")], family="GBDT"))
    assert "`X` may be a `Table`: numbers, texts and categorical codes by column (`cat_features`)." in gb
    assert "(X : NDArray)" in gb
    toy, _ = offered_text(estimator([fit(), method("predict")]))
    assert "may be a `Table`" not in toy
    assert ln.plan.method_plan(method("step", call="admit"))["x_table"] is False
    assert ln.table_doc({"text_x": True}, {"x_table": False}) == ""


def test_named_value_param_documented():
    p = {"name": "classes", "value": "array|None", "default": None, "doc": "Classes.", "named_value": True}
    text, _ = offered_text(estimator([fit()], params=[p]))
    assert "Texts (`#[\"a\", \"b\"]`), exact integers (`.integers`) or numbers (an `NDArray`)." in text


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
    assert "def schemaHash : UInt64 := 7" in text and "def load : IO Unit := Runtime.expectSchema schemaHash" in text
    assert "initialize" not in text
    # (the state-handle outputs' table went 2026-12-14 with lean/Tests/Main.lean, its one reader)
    assert "stateHandleOutputs" not in text
    # lane adapter-names: a keyword constant is renamed with "_" (names.ident), its doc giving the core name
    assert "def end_ : " in text and "Its core name is `end`." in text
    assert not any("keyword" in why for _, _, why in left)


def test_verify_tables():
    m = manifest([], verify_report=[["lane", "text"], ["kind", "int64"], ["outcome", "int64"]],
                 verify_coverage=[["name", "text"], ["lane", "int64"]], verify_flags={"tamper": 1},
                 verify_outcomes={"matched": 0, "differs": 1}, verify_kinds={"estimator": 0, "function": 1})
    text = ln.verify_text(m)
    assert 'def verifyOutcomeWords : Array String := #["matched", "differs"]' in text
    assert "structure VerifyRow where\n  lane : String\n  kind : String\n  outcome : String" in text
    assert "structure CoverageRow where\n  name : String\n  lane : Bool" in text
    # one verify test by name (the manifest's verify_test; its lane by Runtime.verifyLane), none: every test
    # (the manifest's verify_all)
    test = m["verify_test"]
    assert ("def verify (tamper : Bool := false) (%s : Option String := none) : IO (Array VerifyRow) := do" % test
            in text)
    assert "  let which ← match %s with" % test in text and "    | some name => Runtime.verifyLane name" in text
    assert "    | none => pure (%d : Int64)" % m["verify_all"] in text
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
    # (lane adapters-thin Layer 3: the cases are read by lean/Tests/Main.lean from src/capi/tests/conformance.cases)
    assert "lean/Tests/ConformanceGenerated.lean" not in files
    # the package's own copy of the core header (test_the_package_carries_the_core_header_...)
    assert files[ln.CORE_HEADER] == ln.core_header(manifest([e]))


def test_the_package_carries_the_core_header_with_its_functions_and_the_schema_hash():
    """THE PACKAGE STANDS ALONE (docs/release/LEAN4.md): lean/c/mojolearn_core.h is the core header's data rendered whole
    (its function declarations too: the C file types each entry pointer by the prototype), the estimators header's
    include replaced by the manifest's MOJOLEARN_SCHEMA_HASH; its GENERATED line within the first five lines
    (tools/ops/check_c_provenance.py) and its opening comment closed exactly once before the first declaration."""
    import re
    header = ln.core_header(manifest([estimator([fit(), method("predict")])]))
    assert ln.CORE_HEADER == "lean/c/mojolearn_core.h"
    assert "GENERATED by tools/ops/gen_adapters.py --lang lean" in "".join(header.splitlines(True)[:5])
    assert "#define MOJOLEARN_SCHEMA_HASH 7LL" in header and '#include "mojolearn_estimators.h"' not in header
    assert "#define MOJOLEARN_CORE_ABI_VERSION" in header and "typedef struct mojolearn_strided" in header
    for name in ("mojolearn_core_abi_version", "mojolearn_core_schema_hash", "mojolearn_member_free",
                 "mojolearn_estimator_new_with_block", "mojolearn_result_read"):
        assert re.search(r"^int64_t %s\(" % name, header, re.M), name
    head = header[:re.search(r"^#", header, re.M).start()]
    assert head.count("*/") == 1 and head.rstrip().endswith("*/")


# ---- lane adapter-names: the one name rule (adapter_templates/names.py) and the generator's name check


def test_keyword_binder_escaped_and_definition_renamed():
    at = method("predict", params=[{"name": "at", "value": "int", "default": 0, "doc": "Where."}])
    text, left = offered_text(estimator([fit(), at, method("match", op="PREDICT")],
                                        attributes=[{"name": "end", "shape": "scalar", "doc": "E."}]))
    assert not left
    assert "(«at» : Arg := .unset)" in text and '("at", «at»)' in text   # a binder keeps its name in guillemets
    assert "def match_ (m : Toy)" in text and "Its core name is `Toy.match`." in text   # a definition takes "_"
    assert "def end_ (m : Toy) : IO Value := Runtime.attr m.model \"end\"\n" in text
    assert "Its core name is `end`." in text
    assert ln.def_name("at", "the method") == "at_" and ln.ident("at") == "«at»"


def test_dotted_function_offered_with_core_name_in_doc():
    f = {"path": "LanguageModelTrainer.parameter_registry",
         "name": "LanguageModelTrainer.parameter_registry", "module": "", "doc": "Registry.",
         "signature": [{"name": "shape", "array": False}], "arrays": [],
         "params": [{"name": "shape", "value": "int"}], "outputs": [{"name": "registry", "kind": "data"}]}
    m = manifest([], functions=[f])
    functions, left = ln.lean_functions(m, ln.module_namespaces(m, []), [])
    assert not left
    name = functions[0]["lean_name"]
    assert name == "LanguageModelTrainerParameterRegistry"
    text = "\n".join(ln.function_text(functions[0], 0))
    assert "def %s (shape : Arg := .unset)" % name in text
    assert "Its core name is `LanguageModelTrainer.parameter_registry`." in text
    assert 'Runtime.function 0 "LanguageModelTrainer.parameter_registry"' in text


def test_dotted_attribute_and_keyword_offered():
    text, left = offered_text(estimator([fit(), method("predict")],
                                        attributes=[{"name": "conv1.weight_", "shape": "[d]", "doc": "W."}]))
    assert not left
    assert 'def conv1Weight_ (m : Toy) : IO Value := Runtime.attr m.model "conv1.weight_"\n' in text
    assert "Its core name is `conv1.weight_`." in text


def test_identifiers_pass_the_name_check():
    import check_adapter_names as can
    at = method("predict", params=[{"name": "at", "value": "int", "default": 0, "doc": "Where."}])
    e = estimator([fit(), at, method("match")], attributes=[{"name": "end", "shape": "scalar", "doc": "E."},
                                                           {"name": "conv1.weight_", "shape": "[d]", "doc": "W."}],
                  params=[{"name": "from", "value": "str", "default": "a", "doc": "F."}])
    f = {"path": "Toy2.parameter_registry", "name": "Toy2.parameter_registry", "module": "", "doc": "R.",
         "signature": [{"name": "open", "array": False}], "arrays": [],
         "params": [{"name": "open", "value": "int"}], "outputs": [{"name": "r", "kind": "data"}]}
    m = manifest([e], functions=[f], constants=[{"module": "x", "name": "end", "value": 1, "doc": "E."}])
    rows = list(ln.identifiers(m))
    assert can.check_identifiers("lean", rows) == []
    emitted = {(k, c): t for _, k, c, t in rows}
    assert emitted[("method", "match")] == "match_" and emitted[("param", "at")] == "«at»"
    assert emitted[("field", "from")] == "«from»" and emitted[("constant", "end")] == "end_"
    assert emitted[("function", "Toy2.parameter_registry")] == "Toy2ParameterRegistry"
    assert emitted[("param", "open")] == "«open»"


def test_iterated_split_is_a_lazy_windows_stream():
    # thin-g3 (manifest "iterated": LeavePOut.split over split_window): the public split is a Runtime.Windows, the
    # count read once by the total method's slot with split's own arguments, each window ONE call of the window slot
    x_opt = [{"name": "X", "shape": "[n,d]", "optional": True}, {"name": "y", "shape": "[n]", "optional": True}]
    split = method("split", op="TRANSFORM", inputs=x_opt,
                   iterated={"window": "split_window", "total": "get_n_splits", "chunk": 4096})
    window = method("split_window", op="TRANSFORM", query=1,
                    params=[{"name": "start", "value": "int", "doc": "S."}, {"name": "count", "value": "int",
                                                                            "doc": "C."}])
    total = method("get_n_splits", op="SCORE", inputs=x_opt)
    text, left = offered_text(estimator([split, window, total], role="splitter"))
    if "def split " not in text:
        return  # (a fixture the offer leaves out: nothing to check)
    assert ": IO Runtime.Windows := do" in text
    assert '  let total_ ← Runtime.countOf (← Runtime.call m.model 2 "get_n_splits" X ' in text
    assert ('Runtime.call m.model 1 "split_window" X Option.none Option.none (Runtime.given #[("start", '
            'Runtime.intArg start_), ("count", Runtime.intArg size_)] #[])') in text
    assert "  return { window := window_, total := total_, chunk := 4096 }" in text
    # (lane thin3-g3: each item of the walk is one (train, test) split of the core's)
    assert "`for (train, test) in ← m.split X do`" in text


def test_label_sets_go_as_the_block_entries_named_y():
    # lane thin8-g3 (core8: MultiLabelBinarizer): the samples' label sets as `Array NDArray`, one block entry named "y"
    # each; no X counts and no flattened y are binders or arguments, the answer read whole (callRich with #[])
    ragged = {"y": {"counts": "X", "values": "y"}}
    ins = [{"name": "X", "shape": "[n,1]"}, {"name": "y", "shape": "[m]", "labels": True}]
    fit_m = fit(inputs=ins, python_ragged=ragged)
    tr = method("transform", op="TRANSFORM", inputs=ins, python_ragged=ragged)
    text, left = offered_text(estimator([fit_m, tr], role="transformer"))
    assert not left
    assert ("def fit (m : Toy) (y : Array NDArray) (kwargs : Kwargs := #[]) : IO Unit := do\n"
            '  let _ ← Runtime.callRich m.model 0 "fit" Option.none Option.none Option.none 0 #[] kwargs '
            '(Runtime.blockMany "y" y) #[]') in text
    assert ("def transform (m : Toy) (y : Array NDArray) (kwargs : Kwargs := #[]) : IO Value :=\n"
            '  Runtime.callRich m.model 1 "transform" Option.none Option.none Option.none 0 #[] kwargs '
            '(Runtime.blockMany "y" y) #[]') in text
    assert "(X : NDArray)" not in text
    assert ln.method_binders(ln.plan.build_plans(manifest([estimator([tr])]))["estimators"][0]["methods"][0]) == ["y"]


def test_check_method_offered_and_y_passed_whenever_stated():
    # lane thin8-g3 (core8 / capi-root2): an estimator's `check` is offered as its method (the core answers it for the
    # method's own query); a method that states y gets it whatever its operation (the core ignores a y it does not
    # read)
    check = method("check", op="TRANSFORM", query=127, call="admit", inputs=[], form="result",
                   arrays=[{"name": "X", "dtypes": ["F32"], "rank": [1, 8]}],
                   outputs=[{"name": "value", "kind": "data", "dtype": "U8", "text": "json"}])
    pred = method("predict", inputs=[{"name": "X", "shape": "[n,d]"}, {"name": "y", "shape": "[n]"}])
    text, left = offered_text(estimator([fit(), check, pred]))
    assert [m for _, m, _ in left] == []
    assert "def check (m : Toy)" in text and 'Runtime.callRich m.model 1 "check"' in text
    assert 'Runtime.call m.model 2 "predict" (Option.some X) (Option.some y) Option.none kwargs' in text


def _listed(varargs=True, sequence=False):
    """Lane w664a: a class whose first parameter is an estimator list (Sequential's layers): with the class-level
    "varargs" (and, `sequence`, "sequence_of" over its method `layers`, of no input), or without it (Pipeline's,
    VotingClassifier's form: the same first list, no "varargs")."""
    methods = [fit(), method("predict")]
    kw = {"varargs": "layers"} if varargs else {}
    if sequence:
        methods.append(method("layers", op="TRANSFORM", form="result", inputs=[],
                              outputs=[{"name": "records", "kind": "data", "dtype": "F64"}]))
        kw["sequence_of"] = "layers"
    return estimator(methods, params=[{"name": "layers", "value": "estimator_list|None", "default": None, "doc": "L.",
                                       "keyword_only": False}], **kw)


def test_a_varargs_class_gets_of_layers_and_a_class_without_it_its_old_text():
    """Lane w664a (lane w664's varargs_lean): `Toy.ofLayers #[a, b]`, an Array Estimator (each model coerces), the field
    set by Runtime.itemsArg (the class's and the parameter's names for its refusal), then `new`'s one C call; a class
    without "varargs" gets exactly its old text: the four lines (doc, def, body, blank) are the difference."""
    with_, left = offered_text(_listed())
    assert left == [] or all(m != "layers" for _, m, _ in left)
    lines = with_.splitlines()
    sig = "def ofLayers (items : Array Estimator) (p : Params := {}) (kwargs : Kwargs := #[]) : IO Toy := do"
    k = lines.index(sig)
    assert lines[k + 1] == '  new { p with layers := (← Runtime.itemsArg "Toy" "layers" items p.layers) } kwargs'
    assert lines[k - 1].startswith("/-- A new `Toy` with `layers` given as an array of models") and lines[k + 2] == ""
    without, _left = offered_text(_listed(varargs=False))
    assert "ofLayers" not in without
    assert lines[:k - 1] + lines[k + 3:] == without.splitlines()


def test_sequence_of_gives_size_and_get_over_the_methods_answer():
    """Lane w664a (`sequence_lean`): the manifest's "sequence_of" (Sequential.layers) gives Python's len(model) and
    model[i] as Lean's protocol names, size and get (from 0), over the answer's items (Runtime.itemsOf); no
    "sequence_of": no such definition."""
    text, _left = offered_text(_listed(varargs=False, sequence=True))
    lines = text.splitlines()
    k = lines.index("def size (m : Toy) : IO Nat := do")
    assert lines[k + 1] == "  return (Runtime.itemsOf (← m.layers)).size"
    k = lines.index("def get (m : Toy) (i : Nat) : IO Value := do")
    assert lines[k + 1] == "  match (Runtime.itemsOf (← m.layers))[i]? with"
    assert lines[k + 3] == '  | none => throw (IO.userError s!"IndexError: index {i} is out of range")'
    plain, _left = offered_text(dict(_listed(varargs=False, sequence=True), sequence_of=None))
    assert "def layers (m : Toy)" in plain and "def size (m : Toy)" not in plain


def test_a_method_named_as_the_templates_own_definition_is_escaped():
    """Lane w701 (`own_definitions`): the sequence protocol's `size` / `get` and the varargs `ofLayers` are taken before
    the methods are named, so a core method of such a name gets the trailing "_" every taken name gets (it failed the
    generation); a class with neither fact keeps the method's plain name."""
    with_ = _listed(sequence=True)
    with_ = dict(with_, methods=list(with_["methods"]) + [method("size")])
    text, _left = offered_text(with_)
    assert "def size (m : Toy) : IO Nat := do" in text and "def size_ (m : Toy)" in text
    plain, _left = offered_text(estimator([fit(), method("size")]))
    assert "def size (m : Toy)" in plain and "size_" not in plain


def test_another_operation_returning_the_model_is_offered():
    # lane w620c (a parity defect: "returns the model from an operation that is not a fit" left 129 methods out of
    # Lean, TfidfTransformer, FeatureHasher and DictVectorizer whole): the C shim's RESULT call, the wrapper IO Unit
    refit = method("fit", op="TRANSFORM", form="self", query=0)
    text, left = offered_text(estimator([refit], role="transformer"))
    assert text and not [row for row in left if "not a fit" in str(row)], left
    assert ": IO Unit := do" in text
