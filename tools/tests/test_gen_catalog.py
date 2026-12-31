# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_catalog.py over a tree of three operations: an estimator, a function of a module and one of the package itself.
Every expected value is worked out here from the tree's own words. The library's own rules are read by tools/ops/rule_readers.py
(tools/tests/test_rule_units.py); here two lines stand in for them.

    python3 -m pytest -q tools/tests/test_gen_catalog.py

The cases are independent, each in its own directory: pytest-xdist splits them (`-n auto`) when installed.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_catalog as C  # noqa: E402
import rule_readers  # noqa: E402
from test_gen_template_python import attribute, estimator, function, manifest, method, param  # noqa: E402


class Rules:
    """What the library's rules answer: signal.wave has one, which serves x; Scaler.transform has one."""
    served_arguments = staticmethod(rule_readers.served_arguments)

    @staticmethod
    def ruled():
        return {"signal.wave": 1, "Scaler.transform": 2}

    @staticmethod
    def composed_classes():
        return frozenset()

    @staticmethod
    def refusal_words(path):
        return ". Its rule serves x and no window" if path == "signal.wave" else ""


SCALER = estimator(
    "Scaler", doc="Scales each column (e.g. to unit variance). As scikit-learn's.", devices=["cpu", "gpu"], modules=["preprocessing"],
    sklearn_tags={"input_tags.sparse": True},
    methods=[method(), method("transform", op="TRANSFORM", form="rows", shape="[n,d]", rows_independent=True)],
    attributes=[attribute("scale_")],
    params=[param("top", None, default_number="inf", value="float", doc="The largest scale."),
            param("inner", None, value="estimator|None", reading="estimator"),
            param("random_state", None, value="int|None", keyword_only=True)])
WAVE = function(
    "wave", module="signal", path="signal.wave", devices=["cpu", "gpu"], modes=["identical", "fast"],
    doc="A wave of x, as SciPy's. Example: wave([1, 2], width=2) is [3, 5]. It is float64.",
    arrays=[{"name": "x", "optional": False, "dtypes": ["F64"], "shape": "[n]", "doc": "The samples."},
            {"name": "taper", "optional": True, "dtypes": ["F64"], "shape": "[n]"}],
    params=[param("width", 3, value="int")],
    outputs=[{"name": "y", "kind": "array", "shape": "[n]", "dtype": "F64"},
             {"name": "phase", "kind": "scalar", "shape": None, "dtype": "F64", "conditional": True}])
TOTAL = function("total", module="", path="total", devices=["cpu"], modes=["identical"], doc="The sum of x.",
                 arrays=[{"name": "x", "optional": False, "dtypes": ["F64"], "shape": "[...]"}],
                 outputs=[{"name": "sum", "kind": "scalar", "shape": None, "dtype": "F64"}])

SESSION = [
    {"method": "tensor", "values": [{"key": "requires_grad", "kind": "bool", "integer": 1}], "as": "$t"},
    {"method": "tensor", "values": [{"key": "requires_grad", "kind": "bool", "integer": 1}], "as": "$unread"},
    {"method": "tensor", "as": "$x"},
    {"method": "function", "values": [
        {"key": "function", "kind": "str", "text": "signal.wave"},
        {"key": "arguments", "kind": "str", "text": '{"x": {"@input": 0}, "taper": {"@input": 1}, "width": 2}'},
        {"key": "inputs", "ref": "$x"}, {"key": "inputs", "ref": "$t"}]},
    {"method": "function", "values": [
        {"key": "function", "kind": "str", "text": "total"}, {"key": "arguments", "kind": "str", "text": '{"x": {"@input": 0}}'},
        {"key": "inputs", "ref": "$unread"}]},
    {"method": "backward"},
    {"method": "grad", "values": [{"key": "h", "ref": "$t"}]}]
REPORT = [{"function": "Scaler.fit", "uploads": 0, "downloads": 0}, {"function": "signal.wave", "uploads": 1, "downloads": 0}]


@pytest.fixture
def tree(tmp_path):
    """The three operations' tree, with a recipe in two languages."""
    def put(rel, data):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data))
    put("src/capi/mojolearn_api.json", manifest(SCALER, functions=[WAVE, TOTAL], package_version="0.9.2.dev0", schema_hash=7))
    put("src/core/verify_coverage.tsv", "# GENERATED\nname\tkind\town\tcovered\tlanes\trefused_by\twhy\n"
        "Scaler\testimator\t1\t2\tidentity.pipe[fit,call:transform]; Scaler[fit]\t\t\n"
        "signal.wave\tfunction\t0\t1\tidentity.wave[fn:signal.wave]\t\t-\ntotal\tfunction\t0\t0\t\tidentity.no\tnone\n")
    put("src/core/schema/verify_lanes.d/a.json", {"lanes": [
        {"lane": "identity.wave", "calls": SESSION},
        {"lane": "identity.moved", "expect": [{"name": "report", "text": json.dumps(REPORT)}], "calls": []}]})
    put("src/core/schema/functions/signal.json", {"module": "signal", "functions": [
        {"name": "wave", "keywords": ["ripple"], "since": "0.9.1"}]})
    put("docs-site/api_exclude.txt", "# name\treason\n")
    put("recipes/scale/recipe.json", {"title": "Scale columns", "keywords": ["normalize"], "operations": ["preprocessing.Scaler"]})
    put("recipes/scale/recipe.py", "print(1)\n")
    put("recipes/scale/recipe.jl", "println(1)\n")
    return tmp_path


def made(tree, commit="c1"):
    return C.catalog_files(C.Source(tree, Rules, commit))


def rows(files, name):
    return [line.split("\t") for line in files[name].decode().split("\n")[:-1]]


def entries(files):
    return {r[0]: json.loads(files["shards/" + r[4]][int(r[5]):int(r[5]) + int(r[6])]) for r in rows(files, "index.tsv")}


def test_the_index_has_a_line_an_operation_in_the_order_of_the_paths(tree):
    files, notes = made(tree)
    assert notes == []
    index = rows(files, "index.tsv")
    assert [r[:3] + r[4:5] for r in index] == [
        ["preprocessing.Scaler", "estimator", "preprocessing", "preprocessing.jsonl"],
        ["signal.wave", "function", "signal", "signal.jsonl"], ["total", "function", "mojolearn", "mojolearn.jsonl"]]
    assert [r[7] for r in index] == ["Scales each column (e.g. to unit variance).", "A wave of x, as SciPy's.", "The sum of x."]
    assert [r[8] for r in index] == ["preprocessing scaler scikit-learn sklearn", "signal wave ripple scipy", "total"]
    assert all(len(r) == 9 for r in index)


def test_each_facet_is_a_bit_of_the_facets_table(tree):
    files, _ = made(tree)
    names = {name: 1 << int(bit) for bit, name, _ in rows(files, "facets.tsv")}
    assert len(set(names.values())) == len(C.FACETS) == len(names)
    held = {r[0]: {n for n, bit in names.items() if int(r[3]) & bit} for r in rows(files, "index.tsv")}
    assert held == {
        "preprocessing.Scaler": {"cpu", "gpu", "identical", "differentiable", "composable", "fits_on_device", "has_example",
                                 "verified", "estimator", "sparse_input", "batched", "seeded"},
        "signal.wave": {"cpu", "gpu", "identical", "fast", "differentiable", "composable", "has_example", "verified", "function"},
        "total": {"cpu", "identical", "composable", "function"}}
    assert {path: set(e["facets"]) for path, e in entries(files).items()} == held
    # (by hand, for one: cpu 1, identical 4, composable 32, function 1024)
    assert int(rows(files, "index.tsv")[2][3]) == 1061


def test_an_offset_and_a_length_are_the_bytes_of_the_entry(tree):
    files, _ = made(tree)
    assert {path: e["path"] for path, e in entries(files).items()} == {r[0]: r[0] for r in rows(files, "index.tsv")}
    for name in ("preprocessing", "signal", "mojolearn"):
        assert files["shards/%s.jsonl" % name].count(b"\n") == 1


def test_an_entry_answers_what_a_caller_needs(tree):
    e = entries(made(tree)[0])
    wave, scaler, total = e["signal.wave"], e["preprocessing.Scaler"], e["total"]
    assert wave["signature"] == "wave(x, taper=None, *, width=3)" and total["signature"] == "total(x)"
    assert [(p["name"], p["kind"], p["required"], p["default"], p["shape"], p["dtype"]) for p in wave["parameters"]] == [
        ("x", "array", True, None, "[n]", "F64"), ("taper", "array", False, None, "[n]", "F64"), ("width", "int", False, 3, None, None)]
    assert wave["returns"] == [{"name": "y", "kind": "array", "shape": "[n]", "dtype": "F64"},
                               {"name": "phase", "kind": "scalar", "shape": None, "dtype": "F64", "optional": True}]
    assert wave["example"] == "wave([1, 2], width=2) is [3, 5]." and wave["since"] == "0.9.1" and total["since"] is None
    assert wave["devices"] == ["cpu", "gpu"] and wave["modes"] == ["identical", "fast"]
    assert scaler["signature"] == "Scaler(top=inf, inner=None, *, random_state=None)"
    assert scaler["parameters"][0] == {"name": "top", "kind": "float", "required": False, "default": "inf", "shape": None,
                                       "dtype": None, "doc": "The largest scale."}
    assert [(m["name"], m["signature"]) for m in scaler["methods"]] == [("fit", "fit(X)"), ("transform", "transform(X)")]
    assert scaler["methods"][1]["returns"] == [{"name": "transform", "kind": "array", "shape": "[n,d]", "dtype": "F32"}]
    assert [a["name"] for a in scaler["attributes"]] == ["scale_"]
    assert scaler["example"] == "print(1)\n" and scaler["recipes"] == ["scale"]


def test_the_gradient_the_copies_the_tests_and_the_composition_are_read(tree):
    e = entries(made(tree)[0])
    wave, scaler, total = e["signal.wave"], e["preprocessing.Scaler"], e["total"]
    # x by the rule's own list; taper by the test that reads its gradient; total's gradient is read by none
    assert wave["differentiable_in"] == ["x", "taper"] and total["differentiable_in"] == []
    assert scaler["differentiable_in"] == ["transform.X"]
    assert wave["restrictions"] == ["Gradient: Its rule serves x and no window"]
    assert wave["host_crossings"] == [
        "signal.wave: 1 to the device and 0 from it in one call (counted by the verify test identity.moved)"]
    assert scaler["host_crossings"] == []
    assert [e[p]["composable"] for p in ("preprocessing.Scaler", "signal.wave", "total")] == ["member", "node", "node"]
    assert scaler["verify"] == {"tests": ["Scaler", "identity.pipe"], "count": 2,
                                "command": "python -m mojolearn verify --lanes Scaler,identity.pipe"}
    assert total["verify"] == {"tests": [], "count": 0, "command": None}


def test_a_refused_call_and_a_test_on_the_cpu_are_no_evidence():
    assert C.lane_gradients({"calls": SESSION}) == [("signal.wave", "taper")]
    assert C.lane_gradients({"calls": SESSION, "expect_refusal": "no"}) == []
    assert C.lane_gradients({"calls": SESSION[:-1] + [dict(SESSION[-1], refusal="no")]}) == []
    said = {"expect": [{"name": "report", "text": json.dumps(REPORT)}]}
    assert C.lane_transfers(said) == [("Scaler.fit", 0, 0), ("signal.wave", 1, 0)]
    assert C.lane_transfers(dict(said, construct={"device": "cpu"})) == []


def test_the_first_sentence():
    assert C.sentence("Solve dy/dt = f(t, y) (SciPy's solve_ivp), float32. fun is a program.") == (
        "Solve dy/dt = f(t, y) (SciPy's solve_ivp), float32.")
    assert C.sentence("Forests (Breiman 2001. Random forests) as L. Breiman et al. made them. More.") == (
        "Forests (Breiman 2001. Random forests) as L. Breiman et al. made them.")
    assert C.sentence("At 3.5 of x. Then") == "At 3.5 of x." and C.sentence("no stop") == "no stop" and C.sentence(None) == ""
    assert C.cut("word " * 60).endswith("word...") and len(C.cut("word " * 60)) <= C.SUMMARY_MAX
    assert C.path_words("ensemble.RandomForestClassifier") == ["ensemble", "randomforestclassifier", "random", "forest", "classifier"]


def test_what_is_installed(tree):
    said = json.loads(made(tree)[0]["installed.json"])
    assert said == {"format": C.FORMAT, "package": "mojolearn", "package_version": "0.9.2.dev0", "development_build": True,
                    "schema_hash": 7, "abi_version": 11,
                    "counts": {"operations": 3, "functions": 2, "estimators": 1, "domains": 3, "recipes": 1},
                    "generated_from_commit": "c1", "documentation_version": "0.9.2.dev0"}


def test_the_recipes_are_listed_and_carried(tree):
    files, _ = made(tree)
    assert rows(files, "recipes.tsv") == [
        ["name", "title", "keywords", "path", "language", "operations"],
        ["scale", "Scale columns", "normalize", "recipes/scale/recipe.py", "python", "preprocessing.Scaler"],
        ["scale", "Scale columns", "normalize", "recipes/scale/recipe.jl", "julia", "preprocessing.Scaler"]]
    assert files["recipes/scale/recipe.jl"] == b"println(1)\n"
    (tree / "recipes/scale/recipe.json").write_text(json.dumps({"title": "Scale", "operations": ["preprocessing.Lost"]}))
    assert made(tree)[1] == ["the recipe scale uses preprocessing.Lost, no operation of the catalog"]
    (tree / "recipes/scale/recipe.json").write_text(json.dumps({"title": "Scale"}))
    with pytest.raises(C.CatalogError, match="recipes/scale"):
        made(tree)


@pytest.mark.parametrize("source", sorted(C.Source.NEEDED))
def test_a_missing_source_is_refused_by_its_name(tree, source):
    path = tree / source
    path.rename(tree / "away")
    with pytest.raises(C.CatalogError, match=source.replace(".", r"\.")):
        C.Source(tree, Rules, "c1")


def test_a_name_kept_out_of_the_public_docs_is_in_no_file(tree):
    (tree / "docs-site/api_exclude.txt").write_text("signal.wave\tbroken\nScaler.transform\tbroken\nScaler.scale_\tbroken\n")
    files, _ = made(tree)
    assert [r[0] for r in rows(files, "index.tsv")] == ["preprocessing.Scaler", "total"] and "shards/signal.jsonl" not in files
    scaler = entries(files)["preprocessing.Scaler"]
    assert [m["name"] for m in scaler["methods"]] == ["fit"] and scaler["attributes"] == []


def test_the_check_names_what_is_stale_and_leaves_the_other_generators_files(tree, tmp_path_factory):
    out = tmp_path_factory.mktemp("catalog")
    files, _ = made(tree)
    C.write(files, out)
    assert C.differences(files, out) == []
    assert C.differences(made(tree, "c2")[0], out) == []  # (another commit of the same sources)
    (out / "languages").mkdir()
    (out / "languages/index.tsv").write_text("another's")
    (out / "shards/gone.jsonl").write_text("{}\n")
    (out / "shards/signal.jsonl").write_bytes(files["shards/signal.jsonl"].replace(b"wave", b"rave"))
    (out / "facets.tsv").unlink()
    assert C.differences(files, out) == ["facets.tsv is missing", "shards/gone.jsonl is no longer written",
                                         "shards/signal.jsonl differs"]
    C.write(files, out)
    assert C.differences(files, out) == [] and (out / "languages/index.tsv").read_text() == "another's"


def test_the_command_writes_and_checks(tree, tmp_path_factory, monkeypatch, capsys):
    out, source = tmp_path_factory.mktemp("catalog") / "new", C.Source
    monkeypatch.setattr(C, "Source", lambda commit=None: source(tree, Rules, commit))
    assert C.main(["--check", str(out)]) == 1
    assert C.main(["--out", str(out), "--commit", "c1"]) == 0 and C.main(["--check", str(out)]) == 0
    manifest_file = tree / "src/capi/mojolearn_api.json"
    manifest_file.write_text(manifest_file.read_text().replace("The sum of x.", "The total of x."))
    capsys.readouterr()
    assert C.main(["--check", str(out)]) == 1
    said = capsys.readouterr().out
    assert "CATALOG index.tsv differs" in said and "CATALOG shards/mojolearn.jsonl differs" in said and "signal.jsonl" not in said
    (tree / "src/core/verify_coverage.tsv").unlink()
    assert C.main(["--out", str(out)]) == 1 and "src/core/verify_coverage.tsv" in capsys.readouterr().out
