# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Self-tests of the Python type stubs (tools/ops/adapter_templates/python_stubs.py): the writer on a tiny manifest, a
kind no table knows refused, the hand-written stubs against their modules, and the syntax of every stub in the tree.

    python3 -m pytest -q tools/tests/test_python_stubs.py

No library and no type checker: pure functions and syntax trees. The cases are independent (`-n auto` splits them)."""
import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter_templates import plan, python_stubs as ps, python_template as pt  # noqa: E402
from adapter_templates.summary import summary  # noqa: E402
from test_gen_template_python import _fixture_methods_have_texts  # noqa: E402,F401  (a fixture every test here takes)
from test_gen_template_python import attribute, estimator, function, manifest, method, param  # noqa: E402
import package_parts  # noqa: E402

PACKAGE = ROOT / "python_capi" / "mojolearn_capi"
STUBS = sorted(PACKAGE.rglob("*.pyi"))


def stubs(m):
    plans = plan.build_plans(m)
    texts = {"constants": pt.constants_py(plans), "estimators": pt.estimators_py(plans), "functions": pt.functions_py(plans)}
    made = ps.stub_files(plans, texts)
    for path, text in made.items():
        ast.parse(text, path)  # every stub is valid Python
    return {path[len(pt.MOD) + 1:]: text for path, text in made.items()}


def toy(**kw):
    return estimator("Toy", doc="Toy clustering. It has a second sentence.", modules=["cluster"],
                     methods=[method(), method("predict", op="PREDICT", form="rows", shape="[n]")],
                     attributes=[attribute("centers_", doc="The centers. Sorted.")],
                     params=[param("mode", "a", value="str", choices=["a", "b"]),
                             param("tol", None, value="float|None", keyword_only=True)], **kw)


def rate(**kw):
    arrays = [{"name": "x", "optional": False, "dtypes": ["F64"]}, {"name": "w", "optional": True, "dtypes": ["F32"]}]
    return function("rate", arrays=arrays, params=[param("kind", "slow", value="str|int", choices=["slow", "quick"])],
                    outputs=[{"name": "r", "kind": "data", "dtype": "F64", "rank": 0}], **kw)


def test_an_estimator_with_an_enumerated_parameter_and_a_fitted_attribute():
    text = stubs(manifest(toy()))["cluster.pyi"]
    assert 'class Toy(_SavedEstimator):\n    """Toy clustering."""\n' in text
    assert '    def __init__(self, mode: Literal["a", "b"] = ..., *, tol: Float | None = ...) -> None: ...' in text
    assert '    mode: Literal["a", "b"]\n    tol: Float | None\n' in text
    assert "    def fit(self, X: ArrayLike) -> Self:\n" in text and "    def predict(self, X: ArrayLike) -> NDArray:\n" in text
    assert '    centers_: NDArray\n    """The centers."""\n' in text
    assert "from typing import Literal\n" in text and "from typing_extensions import Self\n" in text
    assert "from ._typing import ArrayLike, Float, NDArray\n" in text


def test_an_estimator_is_lent_to_the_package_and_a_class_with_no_model_file_has_no_save():
    made = stubs(manifest(toy(model_file=False)))
    assert "from .cluster import Toy as Toy\n" in made["__init__.pyi"] and "    'Toy',\n" in made["__init__.pyi"]
    assert "from . import cluster as cluster\n" in made["__init__.pyi"]
    assert "class Toy(_Estimator):" in made["cluster.pyi"] and "save" not in made["cluster.pyi"]


def test_a_function_and_several_outputs():
    pair = function("pair", arrays=[{"name": "x", "optional": False, "dtypes": ["F64"]}],
                    outputs=[{"name": "a", "kind": "data", "dtype": "F64"}, {"name": "b", "kind": "int"}])
    text = stubs(manifest(toy(), functions=[rate(), pair]))["m.pyi"]
    assert ('def rate(x: ArrayLike, w: ArrayLike | None = ..., *, kind: Literal["slow", "quick"] | Int = ...) -> float:\n'
            '    """F."""\n') in text
    assert "def pair(x: ArrayLike) -> tuple[NDArray, int]:\n" in text


def test_several_outputs_none_of_which_has_a_python_name_are_a_class_with_an_empty_body():
    # (a transformer block's state_dict: "q_proj.weight", "k_proj.weight", ..: `stubs` reads each file as Python)
    held = method("weights", op="TRANSFORM", inputs=(), form="result", outputs=[data("q.weight"), data("k.weight")])
    e = estimator("Toy", doc="Toy.", modules=["cluster"], methods=[method(), held])
    assert "class _Toy_weights(tuple[NDArray, NDArray]): ...\n" in stubs(manifest(e))["cluster.pyi"]


X = {"name": "x", "optional": False, "dtypes": ["F64"]}


def data(name, **kw):
    return dict({"name": name, "kind": "data", "dtype": "F64"}, **kw)


def exists(name, argument, *values):
    return data(name, conditional=True, exists_for={"param": argument, "values": list(values)})


def test_arrays_given_one_by_one_and_arrays_written_in_place():
    several = dict(X, name="samples", list=True)
    out = dict(X, name="out", list=True, optional=True, inplace=True)
    text = stubs(manifest(toy(), functions=[
        function("diag", arrays=[several], outputs=[data("d")]),
        function("split", arrays=[several], outputs=[data("train", dtype="as_item", per_item="samples")]),
        function("airy", arrays=[X, out], outputs=[data("a"), data("b")])]))["m.pyi"]
    assert "def diag(*samples: ArrayLike) -> NDArray:\n" in text
    assert "def split(*samples: ArrayLike) -> list[Any]:\n" in text
    assert "def airy(x: ArrayLike, out: Sequence[ArrayLike] | None = ...) -> tuple[NDArray, NDArray]:\n" in text


def test_an_answer_that_is_one_list_with_methods_and_a_pair_that_holds_a_list():
    """Lane w1362, audit w1391: tensor.tensor_train's list of cores has a method; tensor.cp_to_tensor takes (weights, factors)
    as one argument, where portfolio's pair is two bounds. A bunch with no "list" is the tuple it was."""
    parts = [data("weights"), data("factors", list=True)]
    bunch = {"name": "Parts", "tuple": ["weights", "factors"], "methods": {"to_tensor": {"function": "again"}}}
    train = {"name": "Train", "tuple": ["factors"], "list": True, "methods": {"to_tensor": {"function": "again"}}}
    weights, factors = dict(X, name="weights", optional=True), dict(X, name="factors", list=True, python_list=True)
    low, high = dict(X, name="low", optional=True), dict(X, name="high", optional=True)
    functions = [function("cp", arrays=[X], outputs=parts, python_bunch=bunch),
                 function("train", arrays=[X], outputs=parts[1:], python_bunch=train),
                 function("whole", arrays=[weights, factors], outputs=[data("t")], python_pair={"parts": ["weights", "factors"]}),
                 function("least", arrays=[low, high], outputs=[data("t")], python_pair={"bounds": ["low", "high"]})]
    text = stubs(manifest(toy(), functions=functions))["m.pyi"]
    assert "class _cp_answer(tuple[NDArray, list[NDArray]]):\n" in text
    assert "class _train_answer(list[NDArray]):\n    factors: list[NDArray]\n    def to_tensor(self, " in text
    assert "parts: tuple[ArrayLike | None, Sequence[ArrayLike]]" in text
    assert "bounds: tuple[ArrayLike | None, ArrayLike | None] | None" in text
    made = pt.functions_py(plan.build_plans(manifest(toy(), functions=functions)))
    assert "_pair_item(parts, 0, 'parts', 'm.whole', 'weights, factors')" in made
    assert "_pair_item(bounds, 0, 'bounds', 'm.least')" in made  # (a pair of bounds is written as it was)


def test_a_yes_or_no_argument_that_decides_the_outputs_gives_an_overload_each():
    paths = function("paths", arrays=[X], params=[param("return_pred", False, value="bool")],
                     outputs=[data("dist"), exists("pred", "return_pred", True)])
    text = stubs(manifest(toy(), functions=[paths]))["m.pyi"]
    assert ('@overload\ndef paths(x: ArrayLike, *, return_pred: Literal[False] = ...) -> NDArray:\n    """F."""\n'
            '@overload\ndef paths(x: ArrayLike, *, return_pred: Literal[True]) -> tuple[NDArray, NDArray]:\n    """F."""\n'
            '@overload\ndef paths(x: ArrayLike, *, return_pred: bool = ...) -> NDArray | tuple[NDArray, NDArray]:\n') in text
    assert "from typing import Literal, overload\n" in text


def test_an_enumerated_argument_that_decides_the_outputs_gives_an_overload_a_value():
    design = function("design", arrays=[X], params=[param("output", "ba", value="str", choices=["ba", "sos"])],
                      outputs=[exists("b", "output", "ba"), exists("a", "output", "ba"), exists("sos", "output", "sos")])
    text = stubs(manifest(toy(), functions=[design]))["m.pyi"]
    assert 'def design(x: ArrayLike, *, output: Literal["ba"] = ...) -> tuple[NDArray, NDArray]:\n' in text
    assert 'def design(x: ArrayLike, *, output: Literal["sos"]) -> NDArray:\n' in text
    assert text.count("def design(") == 2 and "Varies" not in text


def test_more_forms_than_overloads_are_worth_give_the_default_form_and_any_other():
    names = ["a", "b", "c", "d"]
    f = function("many", arrays=[X], params=[param(n, False, value="bool") for n in names],
                 outputs=[data("y")] + [exists("of_" + n, n, True) for n in names])
    text = stubs(manifest(toy(), functions=[f]))["m.pyi"]
    assert text.count("def many(") == 2 and "d: Literal[False] = ...) -> NDArray:\n" in text
    assert "d: bool = ...) -> Varies:\n" in text


def test_a_flag_that_answers_another_method_gives_an_overload_each():
    flags = {"flags": [{"name": "return_std", "method": "predict_std", "returns": ["mean", "std"]},
                       {"name": "return_cov", "method": "predict_cov", "returns": ["mean", "cov"]}]}
    more = [method("predict_" + n, op=op, form="rows", shape="[n]", outputs=[data("mean"), data(n)])
            for n, op in (("std", "PREDICT_STD"), ("cov", "PREDICT"))]
    predict = method("predict", op="PREDICT", form="rows", shape="[n]", python_flags=flags)
    text = stubs(manifest(estimator("G", modules=["gp"], methods=[method(), predict] + more)))["gp.pyi"]
    head, pair = "    def predict(self, X: ArrayLike, ", "tuple[NDArray, NDArray]"
    assert head + "return_std: Literal[False] = ..., return_cov: Literal[False] = ...) -> NDArray:\n" in text
    assert head + "return_std: Literal[True], return_cov: Literal[False] = ...) -> %s:\n" % pair in text
    # (an argument with no default may not follow one that has: by name, or with the one before it given)
    assert head + "return_std: Literal[False] = ..., *, return_cov: Literal[True]) -> %s:\n" % pair in text
    assert head + "return_std: Literal[False], return_cov: Literal[True]) -> %s:\n" % pair in text
    assert head + "return_std: bool = ..., return_cov: bool = ...) -> NDArray | %s:\n" % pair in text
    assert text.count("    @overload\n    def predict(") == 5


def test_a_class_method_a_property_and_a_session_s_method():
    made = estimator("Net.from_text", role="spec", constructs="Net", constructor="from_text", methods=[],
                     params=[param("text", None, value="str", required=True)])
    einsum = method("einsum", op="PREDICT", inputs=(), form="result", call="admit", varargs="operands",
                    params=[param("equation", None, value="str", required=True, stage="call"),
                            param("operands", None, value="list", required=True, stage="call", items="any")],
                    outputs=[{"name": "result", "kind": "tensor"}])
    rate_ = method("rate", op="PREDICT", inputs=(), form="result", call="admit", python_property=True,
                   outputs=[{"name": "rate", "kind": "scalar"}])
    text = stubs(manifest(estimator("Net", role="spec", modules=["nets"], methods=[einsum, rate_]), made))["nets.pyi"]
    assert "    @classmethod\n    def from_text(cls, text: str) -> Self:\n" in text
    assert "    @property\n    def rate(self) -> float:\n" in text
    assert "    def einsum(self, equation: str, *operands: Varies) -> int:\n" in text


def test_a_callable_distribution_module():
    f = function("cdf", arrays=[X], params=[param("loc", 0.0, value="float"), param("scale", 1.0, value="float")],
                 outputs=[data("p")])
    f.update(module="stats.norm", path="stats.norm.cdf", frozen={"holds": ["loc", "scale"], "doc": "A normal law, held."})
    f["signature"] = [dict(s, keyword_only=False) for s in f["signature"]]
    made = stubs(manifest(toy(), functions=[f]))
    text = made["stats/norm.pyi"]
    assert "    def __call__(self, loc: Float = ..., scale: Float = ...) -> _frozen:\n" in text
    assert "    @staticmethod\n    def cdf(x: ArrayLike, loc: Float = ..., scale: Float = ...) -> NDArray:\n" in text
    assert "    def cdf(self, x: ArrayLike) -> NDArray:\n" in text and "\ncdf = _law.cdf\n" in text
    assert "norm: _law_norm\n" in made["stats/__init__.pyi"]


def test_every_kind_with_no_row_is_told_at_once():
    e = estimator("Toy", params=[param("odd", 1, value="quaternion")], attributes=[attribute("odd_", dtype="F128")])
    with pytest.raises(ps.StubError) as refused:
        stubs(manifest(e))
    assert "'quaternion'" in str(refused.value) and "'F128'" in str(refused.value)


def test_a_member_named_as_a_builtin_does_not_hide_it():
    e = estimator("Toy", methods=[method(), method("float", op="PREDICT", form="rows", shape="[n]", doc="As floats.")],
                  attributes=[attribute("loss_", rank=0, shape="scalar", dtype="F64")])
    text = stubs(manifest(e))["__init__.pyi"]
    assert "    loss_: builtins.float\n" in text and "import builtins\n" in text


@pytest.mark.parametrize("m, words", [
    (lambda: manifest(estimator("Toy", params=[param("odd", 1, value="int|quaternion")])),
     "Toy odd: VALUES has no row for 'quaternion'"),
    (lambda: manifest(estimator("Toy", attributes=[attribute("odd_", dtype="F128")])),
     "Toy.odd_: ANSWER_ARRAYS has no row for 'F128'"),
    (lambda: manifest(toy(), functions=[function("g", outputs=[{"name": "r", "kind": "sound"}])]),
     "m.g output r: OUTPUTS has no row for 'sound'"),
])
def test_an_unknown_kind_is_refused_and_named(m, words):
    with pytest.raises(ps.StubError) as refused:
        stubs(m())
    assert words in str(refused.value)


def test_every_row_names_only_what_the_writer_can_import():
    typing = {n.name for n in ast.parse(ps.TYPING).body if isinstance(n, ast.ClassDef)}
    typing |= {n.target.id for n in ast.parse(ps.TYPING).body if isinstance(n, ast.AnnAssign)}
    assert {n for n, at in ps.IMPORTS.items() if at == "._typing"} <= typing
    tables = (ps.VALUES, ps.LIST_ITEMS, ps.READINGS, ps.ALSO_TAKES, ps.STAR_ITEMS, ps.ARRAY_DTYPES, ps.ANSWER_ARRAYS,
              ps.ANSWER_NUMBERS, ps.TEXTS, ps.OUTPUTS, ps.CONTAINERS, ps.ITEMS, ps.METHOD_RESULTS, ps.ANSWER_FORMS,
              ps.FUNCTION_RESULTS, ps.FORMS)
    for table in tables:
        for kind, annotation in table.items():
            if annotation is None:
                continue
            plain = annotation.replace("%s", "int")
            ast.parse(plain, mode="eval")
            words = {w for w in ps._TOKEN.findall(plain) if w[0] not in "\"@"} - {"None"}
            assert words <= set(ps.IMPORTS) | ps.BUILTINS, (kind, annotation)


# ---- the hand-written stubs


def defined(path):
    """({name: its class or def}, the names it imports for others) of a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    lent = {a.asname for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names if a.asname == a.name}
    return names, lent


def signature(node):
    """The names, kinds and which have a default of a def's arguments, its private ones left out."""
    a = node.args
    plain = [x.arg for x in a.args]
    held = [False] * (len(plain) - len(a.defaults)) + [True] * len(a.defaults)
    return ([(n, h) for n, h in zip(plain, held) if not n.startswith("_")], a.vararg and a.vararg.arg,
            [(x.arg, d is not None) for x, d in zip(a.kwonlyargs, a.kw_defaults)], a.kwarg and a.kwarg.arg)


def methods(node):
    return {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}


@pytest.mark.parametrize("name", ["_runtime", "gpu_plugins", "adapters/max"])
def test_a_hand_written_stub_is_its_module(name):
    stub, _ = defined(PACKAGE / (name + ".pyi"))
    module, _ = defined(PACKAGE / (name + ".py"))
    for n, node in stub.items():
        real = module["_Estimator" if n == "_SavedEstimator" else n]  # (the one class for type checkers only)
        if isinstance(node, ast.FunctionDef):
            assert signature(node) == signature(real), n
            continue
        for m, inner in methods(node).items():
            assert signature(inner) == signature(methods(real)[m]), "%s.%s" % (n, m)


def public(path):
    """({the public names a file defines at its top}, its `__all__`, every statement that adds to it read)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names, listed = set(), []
    for n in tree.body:
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)):
            names.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = [t.id for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)]
            names.update(targets)
            if targets == ["__all__"]:
                listed += ast.literal_eval(n.value)
        elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "__all__.append":
            listed.append(ast.literal_eval(n.value.args[0]))
    return {n for n in names if not n.startswith("_")}, listed


@pytest.mark.parametrize("name", ["gpu_plugins", "adapters/max"])
def test_a_hand_written_stub_names_what_its_module_has_and_nothing_else(name):
    stub, module = public(PACKAGE / (name + ".pyi")), public(PACKAGE / (name + ".py"))
    assert stub[0] == module[0] == set(module[1]) and stub[1] == module[1]


def test_the_runtime_stub_s_classes_have_the_members_of_the_module_s_and_no_other():
    stub, _ = defined(PACKAGE / "_runtime.pyi")
    module, _ = defined(PACKAGE / "_runtime.py")
    for name, node in stub.items():
        if not isinstance(node, ast.ClassDef) or name == "_SavedEstimator":
            continue
        written = set(methods(node))
        if name == "_Estimator":  # (what an estimator with a model file has besides is in the class for type checkers)
            written |= set(methods(stub["_SavedEstimator"]))
        real = module[name]
        fields = {n.target.id for n in node.body if isinstance(n, ast.AnnAssign)}
        held = {t.attr for n in ast.walk(real) if isinstance(n, ast.Assign) for t in n.targets
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"}
        lacking = {n for n in held | set(methods(real)) if not n.startswith("_")} - written - fields
        if name == "_FittedObject":
            # (what `_as` sets, and the last answer that `_remember` keeps for scipy.odr's ODR (lane w1232a), are fields of
            # each class that has them: python_stubs.py, the "holds" and plan.object_remembers)
            lacking -= {"extrapolate", "output"}
        assert not lacking, "%s: the stub lacks %s" % (name, sorted(lacking))
        said = {x.attr for x in ast.walk(real) if isinstance(x, ast.Attribute)}
        said |= {x.value for x in ast.walk(real) if isinstance(x, ast.Constant) and isinstance(x.value, str)}
        said |= {x.name for x in ast.walk(real) if isinstance(x, ast.FunctionDef)}
        assert fields <= said, "%s: the module has no %s" % (name, sorted(fields - said))


def test_the_runtime_stub_has_every_name_the_package_takes_from_it():
    stub, lent = defined(PACKAGE / "_runtime.pyi")
    init = (PACKAGE / "__init__.py").read_text(encoding="utf-8")
    top, exceptions = ps.package_names(init)
    assert "resident" in top and "NotFittedError" in exceptions
    refusals = ps.exception_modules((PACKAGE / "_runtime.py").read_text(encoding="utf-8"))
    placed = [n for names in ps.RUNTIME_PLACES.values() for n in names]
    assert all(n in init for n in placed) and all('"%s"' % m in init for m in ps.RUNTIME_PLACES)
    named = [n for n, at in ps.IMPORTS.items() if at == "._runtime"]
    wanted = {*top, *exceptions, *refusals, *placed, *named} - {"__version__"}
    assert wanted <= set(stub) | lent


def test_the_front_end_s_own_functions_are_the_module_s():
    module, _ = defined(PACKAGE / "adapters" / "anndata.py")
    for name, arguments, _answer, _doc in ps.FRONT_END_FUNCTIONS:
        made = ast.parse("def f(%s): ..." % ", ".join(a + ("=0" if held else "") for a, _t, held in arguments)).body[0]
        assert signature(made) == signature(module[name]), name


# ---- the tree


@pytest.mark.parametrize("path", STUBS, ids=lambda p: str(p.relative_to(PACKAGE)))
def test_every_stub_of_the_package_is_valid_python(path):
    ast.parse(path.read_text(encoding="utf-8"), str(path))


def test_a_wheel_carries_the_stubs_and_their_marker(tmp_path):
    for name in ("a.py", "py.typed", "stats/__init__.pyi", "stats/norm.pyi", "models/x.onnx", "__pycache__/a.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("")
    found = [p.relative_to(tmp_path).as_posix() for p in package_parts.source_files(tmp_path)]
    assert found == ["a.py", "py.typed", "stats/__init__.pyi", "stats/norm.pyi"]
    assert (PACKAGE / "py.typed").is_file()


def test_the_summary_is_the_first_sentence():
    assert summary("K-means clustering. Lloyd's algorithm.") == "K-means clustering."
    assert summary("A fit (e.g. Ridge) of\n  rows. More.") == "A fit (e.g. Ridge) of rows."
    assert summary("Tol 0.5 is kept") == "Tol 0.5 is kept" and summary(None) == ""
