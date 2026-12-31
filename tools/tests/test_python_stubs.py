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
from test_gen_template_python import attribute, estimator, function, manifest, method, param  # noqa: E402
import wheel_sources  # noqa: E402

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
    found = [p.relative_to(tmp_path).as_posix() for p in wheel_sources.adapter_files(tmp_path)]
    assert found == ["a.py", "py.typed", "stats/__init__.pyi", "stats/norm.pyi"]
    assert (PACKAGE / "py.typed").is_file()


def test_the_summary_is_the_first_sentence():
    assert summary("K-means clustering. Lloyd's algorithm.") == "K-means clustering."
    assert summary("A fit (e.g. Ridge) of\n  rows. More.") == "A fit (e.g. Ridge) of rows."
    assert summary("Tol 0.5 is kept") == "Tol 0.5 is kept" and summary(None) == ""
