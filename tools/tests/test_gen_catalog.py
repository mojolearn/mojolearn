# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_catalog.py over a tree of three operations: an estimator, a function of a module and one of the package itself.
Every expected value is worked out here from the tree's own words. The library's own rules are read by tools/ops/rule_readers.py
(tools/tests/test_rule_units.py); here two lines stand in for them.

    python3 -m pytest -q tools/tests/test_gen_catalog.py

The cases are independent, each in its own directory: pytest-xdist splits them (`-n auto`) when installed.
"""
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_catalog as C  # noqa: E402
import rule_readers  # noqa: E402
from test_gen_objects import attached  # noqa: E402
from test_gen_template_python import attribute, estimator, function, manifest, method, param  # noqa: E402


class Rules:
    """What the library's rules answer: signal.wave has one, which serves x; Scaler.transform has one."""
    served_arguments = staticmethod(rule_readers.served_arguments)

    @staticmethod
    def ruled():
        return {"signal.wave": 1, "Scaler.transform": 2}

    @staticmethod
    def composed_classes():
        return {}

    @staticmethod
    def class_forms():
        return {"Scaler.transform": "over"}

    @staticmethod
    def class_reasons():
        return {}

    @staticmethod
    def refusal_words(path):
        return ". Its rule serves x and no window" if path == "signal.wave" else ""

    @staticmethod
    def twice_differentiable(path):
        return path == "signal.wave"

    @staticmethod
    def twice_arguments(path):
        return ("x",) if path == "signal.wave" else ()


SCALER = estimator(
    "Scaler", doc="Scales each column (e.g. to unit variance). As scikit-learn's.", devices=["cpu", "gpu"], modules=["preprocessing"],
    sklearn_tags={"input_tags.sparse": True},
    methods=[method(), method("transform", op="TRANSFORM", form="rows", shape="[n,d]", rows_independent=True)],
    attributes=[attribute("scale_")],
    params=[param("top", None, default_number="inf", value="float", doc="The largest scale."),
            param("inner", None, value="estimator|None", reading="estimator"),
            param("random_state", None, value="int|None", keyword_only=True)])
WAVE = function(
    "wave", module="signal", path="signal.wave", devices=["cpu", "gpu"], modes=["identical", "fast"], repeatable=True, elementwise=True,
    doc="A wave of x, as SciPy's. Example: wave([1, 2], width=2) is [3, 5]. It is float64.",
    arrays=[{"name": "x", "optional": False, "dtypes": ["F64"], "shape": "[n]", "doc": "The samples."},
            {"name": "taper", "optional": True, "dtypes": ["F64"], "shape": "[n]"}],
    params=[param("width", 3, value="int")],
    outputs=[{"name": "y", "kind": "array", "shape": "[n]", "dtype": "F64"},
             {"name": "phase", "kind": "scalar", "shape": None, "dtype": "F64", "conditional": True}])
TOTAL = function("total", module="", path="total", devices=["cpu"], modes=["identical"], doc="The sum of x.", repeatable=True,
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
    put("src/core/schema/functions/signal.json", {
        "module": "signal",
        "shared": {"params": {"width": {"type": "number", "min": {"value": 1, "inclusive": True}, "max": {"value": 9, "inclusive": False}}}},
        "functions": [{"name": "wave", "keywords": ["ripple"], "since": "0.9.1", "params": ["width"]}]})
    put("src/core/schema/gradient_reasons.tsv", "# path\treason\twhy\n")
    put("docs-site/api_exclude.txt", "# name\treason\n")
    put("recipes/scale/recipe.json", {"title": "Scale columns", "keywords": ["normalize"], "operations": ["preprocessing.Scaler"]})
    put("recipes/scale/recipe.py", "print(1)\n")
    put("recipes/scale/recipe.jl", "println(1)\n")
    return tmp_path


def made(tree, commit="c1", rules=Rules):
    return C.catalog_files(C.Source(tree, rules, commit))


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
    # (the planner is told of a function's call, and nothing of a method's, which takes the object's state: src/autograd/op_declared.mojo)
    assert held == {
        "preprocessing.Scaler": {"cpu", "gpu", "identical", "differentiable", "composable", "residency_written", "has_example",
                                 "verified", "estimator", "sparse_input", "batched", "seeded", "program_capturable", "answers_array"},
        "signal.wave": {"cpu", "gpu", "identical", "fast", "differentiable", "composable", "has_example", "verified", "function",
                        "program_capturable", "optimizer_declared", "repeatable", "elementwise", "residency_unverified",
                        "twice_differentiable", "answers_array", "counted_copies"},
        "total": {"cpu", "identical", "composable", "function", "program_capturable", "gradient_owed", "optimizer_declared",
                  "repeatable", "host_stated", "answers_number", "host_operation"}}
    assert {path: set(e["facets"]) for path, e in entries(files).items()} == held
    # (by hand, for one: cpu 1, identical 4, composable 32, function 1024, program_capturable 16384, optimizer_declared 32768,
    # gradient_owed 65536, repeatable 131072, host_stated 524288, answers_number 2^30 = 1073741824, host_operation 2^35 = 34359738368)
    assert int(rows(files, "index.tsv")[2][3]) == 771109 + 1073741824 + 34359738368


def test_an_offset_and_a_length_are_the_bytes_of_the_entry(tree):
    files, _ = made(tree)
    assert {path: e["path"] for path, e in entries(files).items()} == {r[0]: r[0] for r in rows(files, "index.tsv")}
    for name in ("preprocessing", "signal", "mojolearn"):
        assert files["shards/%s.jsonl" % name].count(b"\n") == 1


def test_an_entry_answers_what_a_caller_needs(tree):
    e = entries(made(tree)[0])
    wave, scaler, total = e["signal.wave"], e["preprocessing.Scaler"], e["total"]
    assert wave["signature"] == "wave(x, taper=None, *, width=3)" and total["signature"] == "total(x)"
    # (what nothing states is left out: a required one's default, a value's shape and dtype, an absent doc)
    assert wave["parameters"] == [
        {"name": "x", "kind": "array", "required": True, "shape": "[n]", "rank": 1, "dtype": "F64", "doc": "The samples."},
        {"name": "taper", "kind": "array", "required": False, "shape": "[n]", "rank": 1, "dtype": "F64"},
        {"name": "width", "kind": "int", "required": False, "default": 3, "doc": "A.", "minimum": 1, "exclusive_maximum": 9}]
    # (x and taper have one length, by the symbol they share)
    assert wave["dimensions"] == {"n": ["x.0", "taper.0"]} and total["dimensions"] == {}
    assert wave["returns"] == [{"name": "y", "kind": "array", "shape": "[n]", "dtype": "F64"},
                               {"name": "phase", "kind": "scalar", "dtype": "F64", "optional": True}]
    assert wave["doc"] == WAVE["doc"] and "summary" not in wave
    assert wave["example"] == "wave([1, 2], width=2) is [3, 5]." and wave["since"] == "0.9.1" and total["since"] is None
    assert wave["devices"] == ["cpu", "gpu"] and wave["modes"] == ["identical", "fast"]
    assert scaler["signature"] == "Scaler(top=inf, inner=None, *, random_state=None)"
    assert scaler["parameters"][0] == {"name": "top", "kind": "float", "required": False, "default": "inf",
                                       "doc": "The largest scale."}
    assert scaler["parameters"][1]["default"] is None  # (None is this one's default, and said)
    assert [(m["name"], m["signature"]) for m in scaler["methods"]] == [("fit", "fit(X)"), ("transform", "transform(X)")]
    assert scaler["methods"][0]["parameters"] == [
        {"name": "X", "kind": "array", "required": True, "shape": "[n,d]", "rank": 2, "dtype": "F32"}]
    assert scaler["methods"][1]["returns"] == [{"name": "transform", "kind": "array", "shape": "[n,d]", "dtype": "F32"}]
    assert [a["name"] for a in scaler["attributes"]] == ["scale_"]
    # (its transform reads what its fit found; a function needs none)
    assert scaler["needs_fit"] is True and "needs_fit" not in wave
    assert scaler["example"] == "print(1)\n" and scaler["recipes"] == ["scale"]


def test_the_gradient_the_copies_the_tests_and_the_composition_are_read(tree):
    e = entries(made(tree)[0])
    wave, scaler, total = e["signal.wave"], e["preprocessing.Scaler"], e["total"]
    # x by the rule's own list; taper by the test that reads its gradient; total's gradient is read by none
    assert wave["differentiable_in"] == ["x", "taper"] and total["differentiable_in"] == []
    assert scaler["differentiable_in"] == ["transform.X"]
    # by argument: wave's rule has a rule in x alone; width, a whole number, is a setting; total's rule is owed; Scaler's fit has none
    assert wave["gradients"] == [{"argument": "x", "derivative": True, "order": 2}, {"argument": "taper", "derivative": True, "order": 1}]
    assert total["gradients"] == [{"argument": "x", "derivative": False, "reason": "owed"}]
    assert scaler["gradients"] == [{"argument": "fit.X", "derivative": False, "reason": "unserved"},
                                   {"argument": "transform.X", "derivative": True, "order": 1}]
    # wave declares itself elementwise, so a mapped program holds one call of it; total does not; a class is no function's call
    assert (wave["vmap"], total["vmap"], scaler["vmap"]) == ("one_call", "once_a_unit", None)
    assert wave["restrictions"] == ["Gradient: Its rule serves x and no window"]
    assert wave["host_crossings"] == [
        "signal.wave: 1 to the device and 0 from it in one call (counted by the verify test identity.moved)"]
    assert scaler["host_crossings"] == []
    # (a test states no copy in Scaler's fit, and no GPU has passed it; wave's call has one, which nothing states; total's schema names no GPU)
    assert [(x["residency"], x["residency_why"], x["resident_on"]) for x in (scaler, wave, total)] == [
        ("written", None, []), ("missing", None, []), ("host_stated", "it runs on the CPU alone (its schema's devices)", [])]
    # (what crosses in a call, by the same test's report: none in Scaler's fit, one to the device in wave's, and total is the host's)
    assert [x["transfers"] for x in (scaler, wave, total)] == [
        {"word": "zero_copy"},
        {"word": "counted", "to_device": 1, "from_device": 0, "test": "identity.moved", "some_calls_make_none": False}, {"word": "host"}]
    assert [e[p]["composable"] for p in ("preprocessing.Scaler", "signal.wave", "total")] == ["member", "node", "node"]
    assert scaler["verify"] == {"tests": ["Scaler", "identity.pipe"], "count": 2,
                                "command": "python -m mojolearn verify --lanes Scaler,identity.pipe"}
    assert total["verify"] == {"tests": [], "count": 0, "command": None}


def test_a_rule_that_names_no_argument_sets_no_bit(tree):
    # total's rule is a sentence; the class's rule is of a method it has not; Scaler is made of members beside: X of transform
    class Prose(Rules):
        ruled = staticmethod(lambda: {"signal.wave": 1, "total": 3, "Scaler.score": 4})
        refusal_words = staticmethod(lambda path: ". Its rule serves a matrix" if path == "total" else "")
    files, notes = made(tree, rules=Prose)
    e, bits = entries(files), {r[0]: int(r[3]) for r in rows(files, "index.tsv")}
    assert e["total"]["differentiable_in"] == [] and e["total"]["restrictions"] == ["Gradient: Its rule serves a matrix"]
    assert e["preprocessing.Scaler"]["differentiable_in"] == [] and e["preprocessing.Scaler"]["restrictions"] == [C.UNNAMED]
    # (wave's rule says nothing, and a verify test reads the gradient of taper: named, so set)
    assert e["signal.wave"]["differentiable_in"] == ["taper"] and e["signal.wave"]["restrictions"] == []
    assert {path: bool(bit & 16) for path, bit in bits.items()} == {"preprocessing.Scaler": False, "signal.wave": True, "total": False}
    assert len(notes) == 1 and notes[0].startswith("2 operations have a derivative rule and no argument") and "total" in notes[0]

    class Members(Rules):
        ruled = staticmethod(lambda: {})
        composed_classes = staticmethod(lambda: {"Scaler": ("transform", "predict")})
    assert entries(made(tree, rules=Members)[0])["preprocessing.Scaler"]["differentiable_in"] == ["transform.X"]


def test_words_that_can_not_be_read_name_their_family_and_nothing_is_written(tree, tmp_path_factory, monkeypatch, capsys):
    class Unread(Rules):
        @staticmethod
        def refusal_words(path):
            if path == "total":
                raise rule_readers.Unread("both", {"m.rows": "NameError: a", "n.rows": "NameError: b"})
            if path == "signal.wave":
                raise rule_readers.Unread("one", {"m.rows": "NameError: c"}, ". Its rule serves x")
            return ""
    files, notes = made(tree, rules=Unread)
    # (a line a family, with how many operations it is lost for; the operations in the index's order: signal.wave, total)
    assert notes == ["UNREAD m.rows: the words of 2 operations' gradients could not be read (the first, signal.wave: NameError: c)",
                     "UNREAD n.rows: the words of 1 operations' gradients could not be read (the first, total: NameError: b)"]
    assert entries(files)["signal.wave"]["differentiable_in"] == ["x", "taper"]  # (what another family says of it is kept)
    out, source = tmp_path_factory.mktemp("catalog") / "new", C.Source
    monkeypatch.setattr(C, "Source", lambda commit=None: source(tree, Unread, commit))
    assert C.main(["--out", str(out)]) == 1 and not out.exists() and "UNREAD n.rows" in capsys.readouterr().out


def test_an_object_says_what_is_lost_of_its_methods(kinds):
    # (m.Curve's methods are functions of the module that are no operations of their own: lost there, nobody else would say it)
    class Unread(Rules):
        @staticmethod
        def refusal_words(path):
            if path.startswith("m."):
                raise rule_readers.Unread("lost", {"m.rows": "NameError: a"})
            return ""
    notes = made(kinds, rules=Unread)[1]
    assert len(notes) == 1 and notes[0].startswith("UNREAD m.rows: ") and "the first, m.Curve: NameError: a" in notes[0]


# ---- the other kinds of operation

def curve_functions():
    """The functions of tools/tests/test_gen_objects.py's module, with its two objects: Curve(x, y) and Loop(x, y), which makes one."""
    problems, functions = attached()
    assert problems == []
    return [dict({k: v for k, v in f.items() if not k.startswith(("_", "lean_"))}, devices=["cpu"], modes=["identical"])
            for f in functions]


@pytest.fixture
def kinds(tree):
    """The tree with an operation of each other kind."""
    xs = {"name": "xs", "optional": False, "list": True, "dtypes": ["F64"], "shape": "[n]"}
    x = {"name": "x", "optional": False, "dtypes": ["F64"], "shape": "[n]"}
    common = dict(devices=["cpu"], modes=["identical"])
    functions = [
        WAVE, TOTAL, *curve_functions(),
        function("stack", module="", path="stack", arrays=[xs], params=[param("axis", 0, value="int")], **common),
        function("lowest", module="optimize", path="optimize.lowest", arrays=[x], params=[
            param("scale", None, python_tuple={"param": "args", "item": 0}),
            param("shift", None, python_tuple={"param": "args", "item": 1}), param("random_state", 0, value="int")], **common),
        function("nonzero", module="sparse", path="sparse.nonzero", arrays=[
            {"name": "A", "optional": False, "dtypes": ["F32", "SPARSE"], "shape": "[n,m]"}], **common),
        function("clock", module="", path="clock", outputs=[{"name": "value", "kind": "data", "dtype": "U8"}], **common),
        function("soon", module="", path="soon", arrays=[x], c_pending="its entry is not routed", **common)]
    load = estimator("Scaler.load", doc="Reads a scaler from a file. It is as it was.", constructs="Scaler", constructor="load",
                     params=[param("path", None, value="str", required=True, doc="The file.")])
    (tree / "src/capi/mojolearn_api.json").write_text(json.dumps(manifest(
        SCALER, dict(load, methods=[]), functions=functions, package_version="0.9.2.dev0", schema_hash=7)))
    (tree / "src/core/schema/functions/clock.json").write_text(json.dumps({
        "shared": {"function": {"process_state": True}}, "functions": [{"name": "clock"}]}))
    return tree


def test_an_operation_of_each_other_kind(kinds):
    files, notes = made(kinds)
    e = entries(files)
    facets = {path: set(x["facets"]) for path, x in e.items()}
    # what the C interface does not serve yet is no operation
    assert notes == [] and "soon" not in e
    # a variadic function: its arrays by position, in one parameter
    assert e["stack"]["signature"] == "stack(*xs, axis=0)" and e["stack"]["parameters"][0] == {
        "name": "xs", "kind": "arrays", "required": True, "shape": "[n]", "rank": 1, "dtype": "F64"}
    # Python's one tuple of two values: the signature has it, the rows say what they are items of
    lowest = e["optimize.lowest"]
    assert lowest["signature"] == "lowest(x, *, args=(), random_state=0)"
    assert [(p["name"], p.get("item_of")) for p in lowest["parameters"]] == [
        ("x", None), ("scale", "args"), ("shift", "args"), ("random_state", None)]
    assert "seeded" in facets["optimize.lowest"] and "seeded" not in facets["stack"]
    assert "sparse_input" in facets["sparse.nonzero"] and e["sparse.nonzero"]["parameters"][0]["dtype"] == "F32|SPARSE"
    # what reads the process is no step of a computation
    assert e["clock"]["composable"] == "no" and e["stack"]["composable"] == "no" and e["total"]["composable"] == "node"
    # a named constructor, a line of its own after its class's
    load = e["preprocessing.Scaler.load"]
    assert load["signature"] == "Scaler.load(path)" and load["kind"] == "estimator" and load["returns"] == [
        {"name": "Scaler", "kind": "estimator"}]
    assert load["parameters"] == [{"name": "path", "kind": "str", "required": True, "doc": "The file."}]
    # a class made by one call, and one that makes another's
    curve, loop = e["m.Curve"], e["m.Loop"]
    assert (curve["kind"], loop["kind"]) == ("function", "function")
    assert curve["signature"] == "Curve(x, y, word=None, *, device=None)" and loop["signature"] == "Loop(x, y, *, device=None)"
    assert [p["name"] for p in curve["parameters"]] == ["x", "y", "word", "device"]
    assert curve["returns"] == loop["returns"] == [{"name": "Curve", "kind": "object"}]
    assert [m["name"] for m in curve["methods"]] == [m["name"] for m in loop["methods"]] == ["__call__", "slope"]
    paths = [r[0] for r in rows(files, "index.tsv")]
    assert paths == sorted(paths, key=str.encode) and paths.index("preprocessing.Scaler") + 1 == paths.index("preprocessing.Scaler.load")


# ---- what a call must satisfy, as data

def test_the_range_of_a_number():
    low, high = {"value": 0, "inclusive": True}, {"value": "inf", "inclusive": False}
    assert C.number_range({"type": "number", "min": low, "max": high}) == {"minimum": 0, "exclusive_maximum": "inf"}
    # a union's range is its number's, whatever words stand beside it; two number forms that differ, or an array, state none
    none, word = {"accept": "none"}, {"accept": "spelling", "spellings": {"auto": 1}}
    assert C.number_range({"forms": [none, word, {"accept": "int", "min": low}]}) == {"minimum": 0}
    assert C.number_range({"forms": [{"accept": "int", "min": low}, {"accept": "number"}]}) == {}
    assert C.number_range({"forms": [{"accept": "int", "min": low}, {"accept": "array"}]}) == {}
    assert C.number_range({"forms": [none, word]}) == C.number_range({"type": "enum"}) == {}


def test_the_rank_and_the_axes_that_agree():
    assert [C.rank_of(s) for s in ("[]", "[n]", "[n,d]", "[n] or [n,k]", "[...]", "[n,...]", None)] == [0, 1, 2, [1, 2], "any", "any", None]
    rows = [{"name": "A", "kind": "array", "shape": "[n,n]"}, {"name": "b", "kind": "array", "shape": "[n] or [n,k]"},
            {"name": "xs", "kind": "arrays", "shape": "[n]"}, {"name": "tol", "kind": "float"}, {"name": "w", "kind": "array", "shape": "[k]"},
            {"name": "z", "kind": "array", "shape": "[m,...]"}]
    # A is square and has b's rows; w has b's columns; the items of a list may differ; nothing else has z's m
    assert C.dimensions_of(rows) == {"n": ["A.0", "A.1", "b.0"], "k": ["b.1", "w.0"]}
    # an array whose rank the core reads at the call binds no length, whatever symbol packs it
    assert C.array_row({"name": "a", "shape": "[n]", "any_rank": True, "dtypes": ["F32"], "cast_from": ["F64", "I32"]}) == {
        "name": "a", "kind": "array", "required": True, "shape": "[...]", "rank": "any", "dtype": "F32", "cast_from": "F64|I32"}
    assert C.shape_told({"shape": "[a,b] or [a,b,c]", "fold_tail": True}) == "[a,b,...]"


def test_what_an_operation_takes_and_answers():
    objective = param("fun", None, value="estimator|None", doc="The function: a UserObjective whose program answers one value.")
    assert C.takes_words([{"dtypes": ["F32", "I32"]}, {"dtypes": ["I32"]}, {"dtypes": ["TEXT"]}, {"dtypes": ["C64"]}], [objective]) == {
        "integers", "text", "complex", "program"}
    assert C.takes_words([{"dtypes": ["F32", "I32"]}], [param("inner", None, value="estimator|None", doc="The member.")]) == set()
    assert C.answers_words([{"kind": "scalar", "dtype": "F64"}]) == {"number"}
    assert C.answers_words([{"kind": "data", "dtype": "I32"}, {"kind": "state"}, {"kind": "data", "dtype": "TEXT"}]) == {
        "array", "integers", "object", "text"}


def test_the_derivative_of_each_argument():
    rows = [{"name": "x", "kind": "array", "dtype": "F32"}, {"name": "codes", "kind": "array", "dtype": "I32"},
            {"name": "names", "kind": "array", "dtype": "TEXT"}, {"name": "tol", "kind": "float"}, {"name": "axis", "kind": "int|None"}]
    assert C.gradient_rows(rows, ["x", "slope.at"], None, ("x",)) == [
        {"argument": "x", "derivative": True, "order": 2}, {"argument": "codes", "derivative": False, "reason": "integer"},
        {"argument": "tol", "derivative": False, "reason": "unserved"}, {"argument": "slope.at", "derivative": True, "order": 1}]
    assert C.gradient_rows(rows[:1], [], "order") == [{"argument": "x", "derivative": False, "reason": "order"}]


# ---- the two tables of what a schema row does not hold, each line held to the code that decides it

def schema_functions():
    """{a function's path: (the names of its arguments, those of its answers)} of the library's own schema files."""
    def names(rows):
        return {r if isinstance(r, str) else r.get("name") or r.get("like") for r in rows or []}
    out = {}
    for file in (ROOT / "src/core/schema/functions").glob("*.json"):
        doc = C.function_schema_file.expand(json.loads(file.read_text()), [])
        for f in doc.get("functions") or []:
            out[("%s.%s" % (doc.get("module") or "", f["name"])).lstrip(".")] = (names(f.get("arrays")) | names(f.get("params")), names(f.get("outputs")))
    # a class by its constructor, "nn.Conv2d()", and its methods, "nn.Conv2d().forward"
    for e in json.loads((ROOT / "src/capi/mojolearn_api.json").read_text())["estimators"]:
        path = "".join(m + "." for m in (e.get("modules") or [])[:1]) + (e.get("py_def") or e["name"]) + "()"
        out[path] = (names(e["params"]), {e["constructs"]} if e.get("constructs") else set())  # (nn.FNO() makes a Sequential)
        for m in e["methods"]:
            out["%s.%s" % (path, m["name"])] = (names(m.get("inputs")) | names(m.get("arrays")) | names(m.get("params")),
                                                names(m.get("outputs")) or {m["name"]})
    return out


def test_a_stated_fact_names_an_argument_and_the_words_of_its_code():
    functions, sources, wrong = schema_functions(), {}, []
    lines = C.read_call_facts(ROOT / C.CALL_TABLE)
    assert lines and len({line[:3] for line in lines}) == len(lines)
    for where, name, fact, value, file, words in lines:
        fits = [path for path in functions if C.fnmatch.fnmatchcase(path, where)] if "*" in where else [where]
        answer = name.startswith("->")
        held = [functions.get(path, ((), ()))[answer] for path in fits]
        if not any(names if name == C.EVERY_ANSWER else name.removeprefix("->") in names for names in held):
            wrong.append("%s has no %s" % (where, name))
        if fact == "shape_of" and not any(value in functions.get(path, ((), ()))[0] for path in fits):
            wrong.append("%s has no argument %s" % (where, value))
        if file not in sources:
            source = ROOT / "src" / file
            sources[file] = source.read_text() if source.is_file() else ""
        if words not in sources[file]:
            wrong.append("%s %s %s: src/%s does not say %s" % (where, name, fact, file, words))
    assert wrong == []


def test_a_fact_of_a_path_goes_before_one_of_a_pattern(tmp_path):
    table = tmp_path / "facts.tsv"
    table.write_text("# a comment\nm.*\teps\tminimum\t0\tf\tw\nm.*\teps\tmaximum\t0.5\tf\tw\nm.*\t->x\tshape\t[n]\tf\tw\n"
                     "m.a\teps\tminimum\t2\tf\tw\nm.a\t->x\trule\tmatmul\tf\tw\n")
    lines = C.read_call_facts(table)
    assert C.call_facts_of(lines, "m.a") == {"eps": {"minimum": 2, "maximum": 0.5}, "->x": {"rule": "matmul"}}
    assert C.call_facts_of(lines, "m.b") == {"eps": {"minimum": 0, "maximum": 0.5}, "->x": {"shape": "[n]"}}
    assert C.call_facts_of(lines, "k.a") == {}
    # "->*" is every answer that no line names, whether a path or a pattern names it
    table.write_text("m.a\t->*\tshape\t[]\tf\tw\nm.*\t->x\tshape\t[n]\tf\tw\n")
    forms = C.call_facts_of(C.read_call_facts(table), "m.a")
    f = {"outputs": [{"name": n, "kind": "data", "shape": "[...]", "dtype": "F64"} for n in ("x", "loc", "scale")]}
    assert [r["shape"] for r in C.function_returns(f, forms)] == ["[n]", "[]", "[]"]
    assert [r["shape"] for r in C.function_returns(f)] == ["[...]"] * 3
    # an expression: an answer's rule, and an argument's truth, which stands beside its form
    table.write_text("m.a\t->x\trule\ty[1:] + [n]\tf\tw\nm.a\ty\tshape\t[n,...]\tf\tw\nm.a\ty\tmust\tlen(y) < 4\tf\tw\n")
    forms = C.call_facts_of(C.read_call_facts(table), "m.a")
    assert forms == {"->x": {"rule": "y[1:] + [n]"}, "y": {"shape": "[n,...]", "must": "len(y) < 4"}}
    assert C.array_row({"name": "y", "shape": "[...]"}, told=forms["y"])["must"] == "len(y) < 4"
    assert C.told_row({"name": "y", "kind": "array", "required": True, "shape": "[n]", "rank": 1}, {"must": "count(y) > 1"}) == {
        "name": "y", "kind": "array", "required": True, "shape": "[n]", "rank": 1, "must": "count(y) > 1"}
    for bad in ("m.a\t->x\tminimum\t2\tf\tw", "m.a\tx\trule\tmatmul\tf\tw", "m.a\t->x\trule\tproduct\tf\tw", "m.a\tx\tshape\tn by n\tf\tw",
                "m.a\tx\tlength\t3\tf\tw", "m.a\tx\tshape\t[n]\tf", "m.a\t->x\trule\tsorted(y)\tf\tw", "m.a\t->x\tmust\tlen(y) == 2\tf\tw",
                "m.a\ty\tmust\tlen(y) = 2\tf\tw"):
        table.write_text(bad + "\n")
        with pytest.raises(C.CatalogError, match="facts.tsv:1: "):
            C.read_call_facts(table)


def test_a_class_has_lines_of_its_own(tree):
    table = tree / C.CALL_TABLE
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("preprocessing.Scaler()\ttop\tundecided\tno array\tf\tw\npreprocessing.*().transform\t->transform\tshape_of\tX\tf\tw\n"
                     "preprocessing.*\tX\tshape\t[never]\tf\tw\n")
    scaler = entries(made(tree)[0])["preprocessing.Scaler"]
    assert scaler["parameters"][0]["undecided"] == "no array" and "undecided" not in scaler["parameters"][1]
    fit, transform = scaler["methods"]
    # (the line goes before the schema's shape of the answer; a module's pattern without parentheses fits no class)
    assert transform["returns"] == [{"name": "transform", "kind": "array", "shape_of": "X", "dtype": "F32"}]
    assert fit["parameters"][0]["shape"] == transform["parameters"][0]["shape"] == "[n,d]"


def test_a_list_of_numbers_says_its_shape_and_a_number_takes_none():
    def said(**p):
        out = C.value_row(dict({"name": "v", "type": "number_list", "value": "list|array", "required": True}, **p))
        return out.get("shape"), out.get("rank")
    assert said() == ("[*v_0]", "any") and said(type="numbers", length=2) == ("[*2]", "any")
    assert said(value="list|tuple") == said(type="number", value="float") == (None, None)
    # (a list whose axes the core reads too is a matrix, or may be: the table says it)
    assert said(flat_matrix=True) == said(pack={"count_tail": 1, "cols_word": 2}) == said(rank_word=3) == (None, None)
    # the table's line goes before it, and a line that stars bring to a plain number says nothing of it
    params = [{"name": "v", "type": "number_list", "value": "list|array"}, {"name": "w", "type": "union", "value": "str|array"},
              {"name": "k", "type": "number", "value": "int"}]
    f = {"signature": [{"name": p["name"], "array": False} for p in params], "arrays": [], "params": params}
    told = {name: {"shape": "[2] or [n,2]"} for name in ("v", "k")}
    assert [(r.get("shape"), r.get("rank")) for r in C.function_parameters(f, forms=told)] == [("[2] or [n,2]", [1, 2]), (None, None), (None, None)]


def test_what_a_schema_says_in_place_of_a_shape():
    assert [C.shape_of_rank("v", rank) for rank in (0, [1, 1], [2, 2], [1, 2], "any", None, [0, 8], "call")] == [
        "[]", "[v_0]", "[v_0,v_1]", "[v_0] or [v_0,v_1]", None, None, None, None]
    given, answer = {"name": "v", "kind": "array", "required": True}, {"name": "load.state", "kind": "data"}
    assert C.by_schema(given, {"rank": [1, 2]}) == dict(given, shape="[v_0] or [v_0,v_1]", rank=[1, 2])
    assert C.by_schema(answer, {"rank": [1, 1]}) == dict(answer, shape="[load_state_0]")
    assert C.by_schema(given, {"rank": [0, 8], "variadic": True}) == dict(given, undecided=C.SEVERAL)
    assert C.by_schema(answer, {"rank": "any", "named": True}) == dict(answer, undecided=C.MAPPED)
    assert C.by_schema(answer, {"rank": "any"}) is answer and C.by_schema(dict(given, shape="[n]"), {"rank": [2, 2]})["shape"] == "[n]"
    assert C.rank_of("[1,d] or [d,1]") == 2


def test_the_axes_of_a_stack_are_counted_from_its_end():
    a, b = ({"name": n, "kind": "array", "shape": s} for n, s in (("a", "[...,n,n]"), ("b", "[n] or [...,n,k]")))
    assert C.dimensions_of([a, b]) == {"n": ["a.-2", "a.-1", "b.-2"]}
    # a number, a formula and a number of the call are no symbols: nothing is bound by them
    rows = [{"name": "box", "kind": "array", "shape": "[2,d]"}, {"name": "m", "kind": "array", "shape": "[2,n + 3,d]"},
            {"name": "u", "kind": "array", "shape": "[=horizon,n + 3]"}, {"name": "v", "kind": "array", "shape": "[=horizon]"}]
    assert C.dimensions_of(rows) == {"d": ["box.1", "m.2"]}
    assert C.rank_of("[...,n,n]") == "any"
    # a count of numbers in any shape, and rows that stand on any axes before the last
    counts = [{"name": n, "kind": "tensor", "shape": s} for n, s in (("u", "[*m,d]"), ("w", "[*d]"), ("v", "[*m,s]"), ("z", "[*4 * d]"))]
    assert C.dimensions_of(counts) == {"m": ["u.rows", "v.rows"], "d": ["u.-1", "w.count"]} and C.rank_of("[*m,d]") == "any"


def test_a_tensor_of_a_session_is_called_one():
    assert C.value_row({"name": "x", "value": "int", "reading": "tensor", "required": True})["kind"] == "tensor"
    assert C.value_row({"name": "xs", "value": "list", "reading": "tensor", "required": True})["kind"] == "tensors"
    assert C.value_row({"name": "w", "value": "int|None", "reading": "tensor", "default": None})["kind"] == "tensor|None"
    assert C.value_row({"name": "k", "value": "int", "required": True})["kind"] == "int"


#: an operation of a session's that a captured program calls otherwise (src/autograd/program_tools.mojo `program_op_name`)
RECORDED_AS = {"sub": "subtract", "mul": "multiply", "div": "divide", "eq": "compare", "not_equal": "compare", "greater": "compare",
               "greater_equal": "compare", "less": "compare", "less_equal": "compare", "logical_and": "logical", "logical_or": "logical",
               "logical_xor": "compare", "one_hot": "compare", "eye": "compare", "masked_fill": "where", "tril": "where", "triu": "where",
               "logical_not": "logical", "neg": "scale", "square": "multiply", "rsqrt": "reciprocal", "outer": "multiply",
               "hardsigmoid": "hard_sigmoid", "hardswish": "hard_swish", "clamp": "clip", "unsqueeze": "reshape", "squeeze": "reshape",
               "flatten": "reshape", "cat": "concat", "stack": "concat", "roll": "concat", "min": "max", "any": "any_all", "all": "any_all",
               "var": "sum", "std": "sum", "argmin": "argmax", "cumprod": "multiply", "cummax": "maximum", "cummin": "minimum",
               "arange": "cumsum", "sort": "gather", "topk": "gather", "argsort": "topk", "tile": "expand", "repeat": "expand",
               "repeat_interleave": "expand", "slice": "narrow", "index_select": "take", "scatter_reduce": "scatter", "scatter_nd": "scatter",
               "embedding_bag": "embedding", "einsum": "matmul", "mse_loss": "mse", "l1_loss": "mae", "huber_loss": "huber",
               "conv2d": {"conv2d", "conv2d_dilated"}, "pad": {"pad", "pad_mode"}, "conv_block": "cnn_conv_block", "conv_linear": "cnn_linear",
               "adaptive_avg_pool1d": "adaptive_avg_pool1d / adaptive_avg_pool2d", "adaptive_avg_pool2d": "adaptive_avg_pool1d / adaptive_avg_pool2d",
               "adaptive_max_pool1d": "adaptive_max_pool1d / adaptive_max_pool2d", "adaptive_max_pool2d": "adaptive_max_pool1d / adaptive_max_pool2d",
               "mamba_step": {"mamba1_step", "mamba2_step", "mamba3_step"}, "lstm": "rnn_scan", "gru": "rnn_scan", "rnn": "rnn_scan",
               "lm_head_loss": "lm_head_v2", "non_max_suppression": {"non_max_suppression", "non_max_suppression count"},
               **{form + d: form for form in ("fft", "ifft", "rfft", "irfft") for d in ("n", "2")}}


def test_the_sessions_operations_are_methods_by_their_numbers():
    table = C.read_session_operations(ROOT / C.SESSION_TABLE)
    session = next(e for e in json.loads((ROOT / "src/core/schema/nn_session.json").read_text())["estimators"] if e["name"] == C.SESSION)
    methods = {m["name"]: m for m in session["methods"]}
    named = rule_readers.constant("autograd.program_tools", "program_op_name")
    for method, (codes, arrays, answers) in table.items():
        rows = {p["name"]: p for p in (methods[method].get("params") or []) + (methods[method].get("arrays") or []) if isinstance(p, dict)}
        assert {name for name, *_ in arrays} <= set(rows), method
        assert {name for name, p in rows.items() if p.get("type") == "tensor" and p.get("required")} <= {name for name, *_ in arrays}, method
        # (an answer behind the first is named, and so is the argument whose shape one has)
        assert {name for name, _ in answers[1:]} <= {o["name"] for o in methods[method]["outputs"]}, method
        assert {told["shape_of"] for _, told in answers if "shape_of" in told} <= set(rows), method
        recorded = RECORDED_AS.get(method, method)
        assert {named(code).removesuffix("_nd") for code in codes} == (recorded if isinstance(recorded, set) else {recorded}), method


def test_a_line_of_a_sessions_operation(tmp_path):
    table = tmp_path / "ops.tsv"
    table.write_text("f\t2,3\t-w=*;~n=[*b];+x=[b,c / =groups]\tsame;idx=[n,pool:l:0:1]\ng\t30\t-\tshape_of:x\nh\t4\tx=*\t-\n")
    assert C.read_session_operations(table) == {
        "f": ([2, 3], [("w", None, "-"), ("n", "[*b]", "~"), ("x", "[b,c / =groups]", "+")],
              [(None, {"rule": "same"}), ("idx", {"shape": "[n,pool:l:0:1]"})]),
        "g": ([30], [], [(None, {"shape_of": "x"})]), "h": ([4], [("x", None, "")], [])}
    for bad in ("f\tx\tx=*\tsame", "f\t2\tx=*\tproduct", "f\t2\tx=*\tsame;y=product", "f\t2\tx=*\tsame\nf\t2\tx=*\tsame"):
        table.write_text(bad + "\n")
        with pytest.raises(C.CatalogError, match="ops.tsv:"):
            C.read_session_operations(table)


def shapes_of_the_tables():
    """Every shape that the two tables state, and every answer's form."""
    session = C.read_session_operations(ROOT / C.SESSION_TABLE).values()
    shapes = [shape for _, arrays, _ in session for _, shape, _ in arrays if shape]
    told = [form for _, _, answers in session for _, form in answers]
    told += [{fact: value} for _, _, fact, value, _, _ in C.read_call_facts(ROOT / C.CALL_TABLE) if fact in C.FORM_FACTS]
    return shapes + [form["shape"] for form in told if "shape" in form], told


def test_each_rule_of_an_answer_is_one_the_core_knows():
    text = (ROOT / "src/catalog/answer_shapes.mojo").read_text()
    assert [rule for rule in C.RULES if 'rule == "%s"' % rule not in text] == []
    used = {form["rule"] for form in shapes_of_the_tables()[1] if "rule" in form}
    assert {rule for rule in used if C.read_expression(rule) is None or rule.isidentifier()} == set(C.RULES)  # (none is idle)


def expressions():
    """[(the path or the pattern, the name, the expression)] of CALL_TABLE."""
    return [(where, name, value) for where, name, fact, value, _, _ in C.read_call_facts(ROOT / C.CALL_TABLE)
            if fact == C.TRUTH or fact == "rule" and value not in C.RULES]


def test_what_an_expression_is_made_of():
    read = C.read_expression
    assert read("broadcast(n, p[:-1]) + [k, k // 2]") == ({"n", "p", "k"}, set())
    assert read("without(x, call.axis, call.keepdims) if call.axis is not None else []") == ({"x"}, {"axis", "keepdims"})
    assert read("call.reduction == 'none' and not len(x) >= 2") == ({"x"}, {"reduction"})
    for bad in ("x +", "x / 2", "x @ 2", "sorted(x)", "len(x, y)", "x.shape", "1 < n < 3", "n is 3", "x == None", "x[::2]", "n * 0.5", "{x}",
                "lambda: x", "x if y", "max(a for a in x)", "broadcast(*x)", "without(x, axis=1)"):
        assert read(bad) is None, bad


def test_an_expression_reads_what_its_call_has():
    """Each name of an expression is an array of every function it speaks of, or a symbol of the shapes that the schema or the table states; each
    call.x is an argument. Its functions are the core's own, each used and each said (SHAPE_WORDS)."""
    functions, wrong = schema_functions(), []
    symbols = {m for shape in shapes_of_the_tables()[0] for m in C.re.findall(r"[A-Za-z_]\w*", shape)}
    for file in (ROOT / "src/core/schema/functions").glob("*.json"):
        symbols |= {m for shape in C.re.findall(r'"shape": *"([^"]*)"', file.read_text()) for m in C.re.findall(r"[A-Za-z_]\w*", shape)}
    for where, name, text in expressions():
        names, called = C.read_expression(text)
        fits = [p for p in functions if C.fnmatch.fnmatchcase(p, where)] if "*" in where else [where]
        for path in fits:
            arguments, answers = functions.get(path, (set(), set()))
            if name not in ("->*",) and name.removeprefix("->") not in (answers if name.startswith("->") else arguments):
                continue
            wrong += ["%s %s: %s has no argument %s" % (where, name, path, n) for n in sorted(called - arguments)]
            wrong += ["%s %s: %s has no array and no symbol %s" % (where, name, path, n) for n in sorted(names - arguments - symbols - {"unknown"})]
    assert wrong == []
    used = {word for _, _, text in expressions() for word in C.re.findall(r"\b(\w+)\(", text)}
    said = {word.removesuffix("()") for word, kind, _ in C.SHAPE_WORDS if kind == "function"}
    core = (ROOT / "src/catalog/shape_expression.mojo").read_text()
    assert used == said == set(C.FUNCTIONS) and [w for w in said if 'name == "%s"' % w not in core] == []


def test_each_operator_of_a_shape_is_one_the_core_knows_with_its_operands():
    """An operator's line in SHAPE_WORDS shows it with its operands ("conv:l:k:a:n"): as many as src/catalog/call_numbers.mojo takes."""
    said = {word: meaning.split(" ")[0].count(":") for word, kind, meaning in C.SHAPE_WORDS if kind == "operator"}
    text = (ROOT / "src/catalog/call_numbers.mojo").read_text()
    assert {word: int(count) for word, count in C.re.findall(r'if word == "(\w+)" and count == (\d)', text)} == said
    used = {}
    for shape in shapes_of_the_tables()[0]:
        for form in C.shape_forms(shape):
            assert form.count("...") <= 1 and not any(axis.startswith("*") for axis in form[1:]), shape
            for axis in form:
                terms = axis.removeprefix("*").split(" ")
                assert set(terms[1::2]) <= {"+", "-", "*", "/", "//"} and len(terms) % 2 == 1 or axis == "...", shape
                for term in terms[::2]:
                    word, *operands = term.split(":")
                    if operands:
                        used.setdefault(word, set()).add(len(operands))
    assert {word: {count} for word, count in said.items()} == used


def test_the_words_of_the_shapes_are_written_once(tree):
    files, _ = made(tree)
    words = rows(files, "shape_words.tsv")
    assert [tuple(line) for line in words] == [line for line in C.SHAPE_WORDS]
    assert len({line[0] for line in words}) == len(words) and {line[1] for line in words} == {
        "rule", "operator", "form", "expression", "function"}


def test_where_a_sparse_matrix_goes():
    takes = {"rule": "kernel", "output": "csr"}
    m = {"name": "transform", "public": "transform", "op": "TRANSFORM", "inputs": [{"name": "X", "optional": False, "shape": "[n,d]", "dtype": "F32"}],
         "arrays": [], "params": [], "outputs": [], "output_form": "rows", "output_shape": "[n,k]", "output_dtype": "F32"}
    assert "sparse" not in C.method_parameters(m)[0] and "sparse_of" not in C.method_returns(m)[0]
    # a method that takes a sparse X, and then answers a sparse matrix
    m.update(sparse=takes, sparse_output="csr")
    assert C.method_parameters(m)[0]["sparse"] is True and C.method_returns(m)[0]["sparse_of"] == "X"
    assert C.array_row({"name": "A", "dtypes": ["F32", "SPARSE"], "sparse_dtype": True})["sparse"] is True
    assert C.output_row({"name": "B", "sparse": True, "dtype": "F32"})["sparse"] is True


def test_what_is_counted_of_the_shapes(tree):
    def one(**rows):
        return C.facts_state({"parameters": [], "returns": [], **rows})
    x, silent = {"name": "x", "kind": "array", "shape": "[n]"}, {"name": "z", "kind": "array", "shape": "[...]"}
    assert one(parameters=[x]) == ("complete", []) and one(parameters=[{"name": "k", "kind": "int"}]) == ("none", [])
    assert one(parameters=[x], returns=[silent]) == ("partial", ["->z"]) and one(parameters=[silent]) == ("unknown", ["z"])
    # (a text answered has no axes to state; an answer of numbers without a shape is silent)
    assert one(parameters=[x], returns=[{"name": "status", "kind": "array", "dtype": "TEXT"}]) == ("complete", [])
    assert one(parameters=[x], returns=[{"name": "nnz", "kind": "array", "dtype": "I64"}]) == ("partial", ["->nnz"])
    # (why a shape can not be said is a statement; so are a rule, and the argument whose shape an answer has)
    for told in ({"undecided": "as many as it finds"}, {"rule": "same"}, {"rule": "x[1:]"}, {"shape_of": "x"}, {"must": "len(z) == 2"}):
        assert one(parameters=[x], returns=[dict(silent, **told)]) == ("complete", [])
    # (and of an argument of any shape, that the answer has its shape, or follows from it by a rule)
    other = dict(silent, name="y")
    assert one(parameters=[silent, other], returns=[dict(x, rule="broadcast")]) == ("complete", [])
    assert one(parameters=[silent, other], returns=[dict(x, shape_of="z")]) == ("partial", ["y"])
    assert one(methods=[{"name": "at", "parameters": [silent], "returns": [x]}]) == ("partial", ["at.z"])
    # AN ANSWER IS COUNTED WHATEVER ITS CLASS WORD: an array that the entry sizes is "data". alexandergovern takes samples of any shape and
    # answers two of them by a rule, which says how the samples are taken too; without the rule all three are silent
    samples = {"name": "samples", "kind": "arrays", "shape": "[...]"}
    both = [{"name": n, "kind": "data", "shape": "[...]", "dtype": "F64"} for n in ("statistic", "pvalue")]
    assert one(parameters=[samples], returns=[dict(r, rule="reduce_all") for r in both]) == ("complete", [])
    assert one(parameters=[samples], returns=both) == ("unknown", ["samples", "->statistic", "->pvalue"])
    # each word of an array, and one that no schema has yet, silent and stated; a number or an object has no axes to state
    for word in ("array", "data", "tensor", "tensors", "ragged"):
        assert one(returns=[dict(silent, kind=word)]) == ("unknown", ["->z"]) and one(returns=[dict(x, kind=word)]) == ("complete", [])
        assert one(returns=[{"name": "z", "kind": word}]) == ("unknown", ["->z"])
    for word in C.NO_AXES + ("BpeTokenizer",):
        assert one(returns=[{"name": "z", "kind": word, "dtype": "I64"}]) == ("none", [])
    # what a Session has of an object's maker is an answer of it
    assert one(returns=[{"name": "Curve", "kind": "object"}], session={"returns": [dict(silent, kind="data")]}) == ("unknown", ["->z"])
    # a method the schema states no answer of answers nothing
    closed = {"outputs": [], "output_form": None, "output_shape": None, "output_dtype": None, "public": "close"}
    assert C.method_returns(closed) == [{"name": "close", "kind": "none"}]
    assert C.method_returns(dict(closed, output_form="rows", public="predict")) == [{"name": "predict", "kind": "array"}]
    said, table = C.facts_table(made(tree)[0])
    # total takes an x of any shape, which nothing states more of, and answers a number
    assert said == ["mojolearn: 0 complete, 0 partial, 1 unknown, 0 none", "preprocessing: 1 complete, 0 partial, 0 unknown, 0 none",
                    "signal: 1 complete, 0 partial, 0 unknown, 0 none", "all: 2 complete, 0 partial, 1 unknown, 0 none"]
    assert table == "total\tunknown\tx\n"


def test_an_elementwise_answer_has_the_arrays_broadcast(tree):
    """Of the library's elementwise functions nearly every one answers an array that the entry sizes, a "data": its row says the rule too."""
    bend = function("bend", module="signal", path="signal.bend", devices=["cpu"], modes=["identical"], repeatable=True, elementwise=True,
                    doc="Bends x.", arrays=[{"name": "x", "optional": False, "dtypes": ["F64"], "shape": "[...]"}],
                    outputs=[{"name": "y", "kind": "data", "shape": "[...]", "dtype": "F64"}])
    (tree / "src/capi/mojolearn_api.json").write_text(json.dumps(
        manifest(SCALER, functions=[WAVE, TOTAL, bend], package_version="0.9.2.dev0", schema_hash=7)))
    e = entries(made(tree)[0])["signal.bend"]
    assert e["returns"] == [{"name": "y", "kind": "data", "shape": "[...]", "dtype": "F64", "rule": "broadcast"}]
    assert C.facts_state(e) == ("complete", [])


def test_what_a_backward_does_with_a_sessions_operands():
    table = C.read_session_operations(ROOT / C.SESSION_TABLE)
    said = C.session_gradients({m: table[m] for m in ("matmul", "argmax", "detach", "mse_loss")})
    assert said["matmul.input"] == said["matmul.other"] == {"derivative": True, "order": 2}
    # a step has no slope, and detach is asked to end it: a backward passes neither, and refuses neither
    assert said["argmax.input"] == said["detach.input"] == {"derivative": False, "reason": C.STOPS}
    assert said["mse_loss.input"]["derivative"] is True
    assert said["mse_loss.weight"] == {"derivative": False, "reason": C.UNSERVED}
    # a mark goes before the number: the lengths of sequences end a backward, and a mask's branch that is the input is reached
    marked = C.session_gradients({m: table[m] for m in ("lstm", "tril", "gather")})
    assert marked["lstm.lengths"] == marked["gather.index"] == {"derivative": False, "reason": C.STOPS}
    assert marked["tril.input"] == {"derivative": True, "order": 1} and marked["lstm.weight_hh"]["derivative"] is True


def test_a_reduction_without_a_derivative_is_said_by_its_word():
    """The words of REDUCTIONS are those the session admits, and the numbers the scatter's own."""
    table = C.read_session_operations(ROOT / C.SESSION_TABLE)
    said = C.session_gradients({m: table[m] for m in C.REDUCTIONS})
    assert said["scatter.input"] == said["scatter.src"] == {"derivative": True, "order": 1, "unless": {"reduce": ["multiply"]}}
    assert said["scatter_reduce.src"]["unless"] == {"reduce": ["prod", "amin", "amax"]}
    assert said["scatter_nd.updates"]["unless"] == {"reduction": ["mul", "min", "max"]}
    assert "unless" not in said["scatter.index"] and "unless" not in C.session_gradients({"matmul": table["matmul"]})["matmul.input"]
    admitted = (ROOT / "src/autograd/session_op_admit.mojo").read_text() + (ROOT / "src/autograd/nn_scatter.mojo").read_text()
    for _, words in C.REDUCTIONS.values():
        assert [w for w in words if '== "%s"' % w not in admitted] == []
    kinds = (ROOT / "src/autograd/nn_scatter_ops.mojo").read_text()
    for name, number in C.REDUCTIONS["scatter_nd"][1].items():
        assert "comptime SCT_ND_%s = %d\n" % (name.upper(), number) in kinds


def test_an_objects_methods_are_found_by_the_paths_a_session_calls(kinds):
    files, _ = made(kinds)
    index, e = {r[0]: r[8].split(" ") for r in rows(files, "index.tsv")}, entries(files)
    curve = e["m.Curve"]
    # (a session makes a curve by m.fit, which answers what the object holds)
    assert curve["composable"] == "node" and curve["session"]["operation"] == "m.fit"
    assert [r["name"] for r in curve["session"]["returns"]] == ["c", "rows", "k"]
    call, slope = curve["methods"]
    assert (call["session"], slope["session"]) == ("m.at", "m.slope")
    # its x is the function's t; the arrays c and rows are the object's
    assert [(p["name"], p.get("argument")) for p in call["parameters"]][0] == ("x", "t")
    assert [r["name"] for r in call["holds"]] == [r["name"] for r in slope["holds"]] == ["c", "rows"]
    # no path a Session calls is a dead end: each is an operation, or leads to its object
    paths = [m["session"] for x in e.values() for m in x.get("methods", ()) if "session" in m]
    paths += [x["session"]["operation"] for x in e.values() if "session" in x]
    assert paths and [p for p in paths if p not in index and not any(p in words for words in index.values())] == []


def test_an_object_is_found_by_the_words_its_row_states(kinds):
    (kinds / "src/core/schema/functions/m.json").write_text(json.dumps({
        "module": "m", "functions": [{"name": "fit", "keywords": ["maker"]}],
        # (a row with the name of its own function is that function's line: what it states is not read)
        "objects": [{"name": "Curve", "keywords": ["spline", "smooth-curve"], "since": "0.9.2"}, {"name": "Loop"},
                    {"name": "fit", "keywords": ["lost"]}]}))
    files, _ = made(kinds)
    index, e = {r[0]: r[8].split(" ") for r in rows(files, "index.tsv")}, entries(files)
    assert {"spline", "smooth-curve"} <= set(index["m.Curve"]) and e["m.Curve"]["since"] == "0.9.2"
    assert "spline" not in index["m.Loop"] and e["m.Loop"].get("since") is None
    assert not any("lost" in words for words in index.values())


# ---- what a solver's program may hold, and the operations of one problem (lane w1451)

LANGUAGE = ('comptime _OPS_ADD = 2\ncomptime _OPS_SCALE = 12\ncomptime _OPS_SUM = 15\ncomptime _OPS_FULL = 30\n'
            'comptime _OPS_FUNCTION = 310\n\n\ndef _language() -> String:\n    return String("add, "\n'
            '                  + "sum and neg")  # (said)\n\n\n'
            'def _unary_op(code: Int) -> Int:\n    return 0\n\n\n'
            'def _binary_op(code: Int) -> Int:\n    if code == _OPS_ADD:\n        return 1\n    return 0\n\n\n'
            'def um_lower_record_sized(code: Int,\n                          na: Int) raises:\n    if code == _OPS_SUM and na == 1:\n        return\n\n'
            '    if code == _OPS_SCALE:\n        return\n\n\n'
            '# the reverse pass reads more\ndef _adj_wide(code: Int):\n    if code == _OPS_FULL or code == _OPS_FUNCTION:\n        return\n')
SESSIONS = "add\t2\tx=*;y=*\tbroadcast\nneg\t12\tx=*\tsame\nsum\t35,15\tx=*\treduce\nfull\t30\t-\tfull\n"


def test_the_evaluators_operations_are_its_words_and_its_codes(tmp_path):
    (tmp_path / "ops.tsv").write_text(SESSIONS)
    session, file = C.read_session_operations(tmp_path / "ops.tsv"), tmp_path / "lower.mojo"
    assert C.evaluated_operations(file, session) == []  # (no such file)
    # (what the reverse pass alone reads, full and a call of the library, is no operation that the evaluator runs)
    file.write_text(LANGUAGE)
    assert C.evaluated_operations(file, session) == [
        {"name": "add", "rule": "broadcast"}, {"name": "sum", "rule": "reduce"}, {"name": "neg", "rule": "same"}]
    for old, new, why in (("    if code == _OPS_SCALE:", "    if code == 12:", "neg is read by none of its codes"),
                          ("    if code == _OPS_SCALE:", "    if code == _OPS_SCALE or code == _OPS_FULL:", "no word says the operation 30"),
                          ("def _binary_op(", "def _pair_op(", "no function _binary_op")):
        assert old in LANGUAGE
        file.write_text(LANGUAGE.replace(old, new))
        with pytest.raises(C.CatalogError, match=why):
            C.evaluated_operations(file, session)


def test_the_texts_that_list_a_solvers_operations_list_the_evaluators():
    names = [r["name"] for r in C.evaluated_operations(ROOT / C.EVALUATOR, C.read_session_operations(ROOT / C.SESSION_TABLE))]
    assert {"add", "slice", "cat", "detach", "where", "less"} <= set(names) and len(set(names)) == len(names)
    assert not {"softmax", "linear", "gelu"} & set(names)  # (read by the reverse pass alone: a solver refuses them)
    doc = json.loads((ROOT / "src/core/schema/optimize_objective.json").read_text())["estimators"][0]["params"][0]["doc"]
    assert ", ".join(names[:-1]) + " and " + names[-1] in doc
    page = (ROOT / "docs/agents/composition.md").read_text().split("these\noperations: ", 1)[1].split("(`mojolearn", 1)[0]
    assert [w for w in C.re.findall(r"`([^`]*)`", page) if C.re.fullmatch(r"\w+", w)] == names


def test_an_entry_names_the_other_operations_of_its_problem(tree):
    table = tree / C.BESIDE_TABLE
    table.write_text("# a comment\nmake a wave\tsignal.wave total\nadd up\ttotal signal.wave preprocessing.Scaler\n")
    told = entries(made(tree)[0])
    assert told["total"]["see_also"] == {"make a wave": ["signal.wave"], "add up": ["signal.wave", "preprocessing.Scaler"]}
    assert told["preprocessing.Scaler"]["see_also"] == {"add up": ["total", "signal.wave"]}
    for wrong, why in (("p\ttotal\n", "two operations or more"), ("p\ttotal total\n", "two operations or more"),
                       ("p\ttotal signal.wave\np\ttotal signal.wave\n", "said twice"), ("p\ttotal signal.none\n", "no operation has the path signal.none")):
        table.write_text(wrong)
        with pytest.raises(C.CatalogError, match=why):
            made(tree)


# ---- the solvers' tables

def solver_tables():
    return {name: [line.split("\t") for line in (ROOT / "src/core/schema" / name).read_text().split("\n") if line] for name in C.SOLVERS}


def test_the_solvers_tables_name_what_there_is():
    tables, paths, methods = solver_tables(), set(), {}
    for file in (ROOT / "src/core/schema/functions").glob("*.json"):
        doc = C.function_schema_file.expand(json.loads(file.read_text()), [])
        for f in doc.get("functions") or []:
            path = "%s.%s" % (doc.get("module"), f["name"])
            paths.add(path)
            methods[path] = {w for p in f.get("params") or [] if isinstance(p, dict) and p.get("name") == "method"
                             for w in C.gen_member_schema.choices(p) or ()}
        paths |= {"%s.%s" % (doc.get("module"), o["name"]) for o in doc.get("objects") or [] if isinstance(o, dict) and "name" in o}
    assert C.solver_problems(tables, paths, methods) == []
    # a size is stated where arithmetic gives it: one variable; an n by n matrix, whose numbers pass 2^31 - 1 above 46340; a grid of 20^n
    # points; the 2^n corners of a box; 15 n members of n numbers, 2^30 in all. What a method is good at is said by its properties
    assert 46340 ** 2 <= 2 ** 31 - 1 < 46341 ** 2 and 15 * 8460 ** 2 <= 2 ** 30 < 15 * 8461 ** 2 and 20 ** 7 <= 2 ** 31 - 1 < 20 ** 8
    assert {row[5] for row in tables["solver_methods.tsv"][1:]} <= {"-", "1", "7", "30", "8460", "46340"}


def test_what_is_wrong_in_the_solvers_tables_is_said():
    head, row = C.SOLVERS["solver_methods.tsv"], ["m.f", "a", "bounds", "bounds", "-", "9", "why"]
    words = [C.SOLVERS["solver_properties.tsv"], ["bounds", "must", "limits"], ["linear", "structure", "a line"]]

    def said(*rows):
        return C.solver_problems({"solver_methods.tsv": [head, *rows], "solver_properties.tsv": words}, {"m.f"}, {"m.f": {"a"}})
    assert said(row) == []
    assert said(["m.g", "-", "-", "-", "-", "-", "why"]) == ["solver_methods.tsv: m.g -: no operation has this path"]
    assert said(["m.f", "b", "-", "-", "-", "-", "why"]) == ["solver_methods.tsv: m.f b: m.f takes no such method"]
    assert said(["m.f", "a", "bounds", "linear", "bound", "-", "why"]) == [
        "solver_methods.tsv: m.f a: no property is named bound", "solver_methods.tsv: m.f a: it needs bounds and does not take it"]
    assert said(row[:6]) == ["solver_methods.tsv: row 1 has 6 of the 7 cells, or an empty one"]


# ---- the small catalog the verify tests of the unit `catalog` read is one this generator would write

VERIFY_TESTS = [test for name in ("w1211", "w1353", "w1378", "w1420", "w1428")
                for test in json.loads((ROOT / ("src/core/schema/verify_lanes.d/catalog_%s.json" % name)).read_text())["lanes"]]


def test_the_pairs_of_families_state_the_shapes_of_the_tables():
    """The verify tests of lane w1420 judge compositions by entries written by hand: what the two tables state of an operation is what its
    entry there says."""
    facts, session, held = C.read_call_facts(ROOT / C.CALL_TABLE), C.read_session_operations(ROOT / C.SESSION_TABLE), set()
    lines = {line for test in VERIFY_TESTS if test["lane"].split(".")[1] in ("w1420", "w1428")  # (an operation may have another entry in another test)
             for f in test["verify"]["files"] if f["name"].startswith("shards/") for line in f["text"].split("\n")[:-1]}
    for entry in map(json.loads, sorted(lines)):
        path = entry["path"]
        calls = [(C.call_facts_of(facts, path), entry)]
        if path == "ops.Session":
            calls = []
            for m in entry["methods"]:
                _, arrays, answers = session[m["name"]]
                told = {name: {"shape": shape} for name, shape, _ in arrays if shape}
                calls.append(({**told, "->result": answers[0][1]}, m))
        for told, call in calls:
            for mark, listed in (("", call["parameters"]), ("->", call["returns"])):
                for r in listed:
                    for fact, value in told.get(mark + r["name"], {}).items():
                        assert r.get(fact) == value, (path, r["name"])
                        held.add((path, r["name"]))
    assert len(held) >= 20 and {path for path, _ in held} >= {"ops.Session", "ot.dist", "ot.emd2", "linalg.solve", "control.lqr"}


@pytest.mark.parametrize("test", VERIFY_TESTS, ids=lambda t: t["lane"].split(".", 1)[-1])
def test_the_verify_tests_small_catalogs_are_in_the_generators_form(test):
    files = {f["name"]: f["text"] for f in test["verify"]["files"]}
    if files["index.tsv"] == "not read\n":  # (a question that reads another file alone)
        return
    index = [line.split("\t") for line in files["index.tsv"].split("\n")[:-1]]
    assert files["index.tsv"] == "".join(C.tsv(*r) for r in sorted(index, key=lambda r: r[0].encode()))
    # the facets' lines: lines of the generator's own table, in its order (their meanings may be cut short)
    said = files["facets.tsv"]
    lines = [line.split("\t") for line in said.split("\n")[:-1]]
    assert said.endswith("\n") and all(len(line) == 3 and line[2] for line in lines)
    named = [line[:2] for line in lines]
    assert named == [[str(bit), name] for bit, name, *_ in C.FACETS if [str(bit), name] in named]
    for path, kind, domain, facets, shard, offset, length, summary, words in index:
        assert kind in ("function", "estimator") and domain == path.split(".")[0] and shard == domain + ".jsonl"
        assert int(facets) & ~sum(1 << int(bit) for bit, _ in named) == 0 and summary == C.cut(C.sentence(summary))
        assert words.split(" ")[:len(C.path_words(path))] == C.path_words(path), (path, words)
        if "shards/" + shard in files:
            line = files["shards/" + shard].encode()[int(offset):int(offset) + int(length)]
            entry = json.loads(line)
            assert C.one_json(entry).encode() == line and entry["path"] == path and entry["kind"] == kind
    if "recipes.tsv" in files:
        assert files["recipes.tsv"].split("\n")[0].split("\t") == ["name", "title", "keywords", "path", "language", "operations"]
        assert all(line.count("\t") == 5 for line in files["recipes.tsv"].split("\n")[:-1])


def test_a_catalog_past_its_budget_is_not_written(tree, tmp_path_factory, monkeypatch, capsys):
    out, source = tmp_path_factory.mktemp("catalog") / "new", C.Source
    files, _ = made(tree)
    monkeypatch.setattr(C, "Source", lambda commit=None: source(tree, Rules, commit))
    assert C.over_budget(files) == [] and 0 < C.packed_size(files) < sum(map(len, files.values())) + 11 * len(files)
    monkeypatch.setattr(C, "INDEX_BUDGET", len(files["index.tsv"]) - 1)
    assert C.main(["--out", str(out)]) == 1 and not out.exists()
    assert "the index is %d bytes, over its budget" % len(files["index.tsv"]) in capsys.readouterr().out


def test_a_refused_call_and_a_test_on_the_cpu_are_no_evidence():
    assert C.lane_gradients({"calls": SESSION}) == [("signal.wave", "taper")]
    assert C.lane_gradients({"calls": SESSION, "expect_refusal": "no"}) == []
    assert C.lane_gradients({"calls": SESSION[:-1] + [dict(SESSION[-1], refusal="no")]}) == []
    said = {"expect": [{"name": "report", "text": json.dumps(REPORT)}]}
    assert C.lane_transfers(said) == [("Scaler.fit", 0, 0), ("signal.wave", 1, 0)]
    assert C.lane_transfers(dict(said, construct={"device": "cpu"})) == []


def test_the_beginning_of_a_report_and_the_backward_before_it():
    # (a test that states the first rows of a report: the rows a backward adds are in its digest)
    first = json.dumps([{"function": "signal.wave", "uploads": 0, "downloads": 0}], indent=2)[:-2]
    report = {"method": "function_report"}
    lane = {"expect": [{"name": "report", "contains": first}], "calls": SESSION[:5] + [report] + SESSION[5:]}
    assert C.lane_transfers(lane) == [("signal.wave", 0, 0)]
    assert C.lane_backwards(lane) == []  # (the report is read before the backward)
    # (nor is a report of the calls alone enough: what the rule's own programs call has no row in it. The session's whole count is)
    assert C.lane_backwards(dict(lane, calls=SESSION + [report])) == []
    total = [{"name": "report", "text": json.dumps([{"function": C.WHOLE, "uploads": 0, "downloads": 0}])}]
    after = dict(lane, calls=SESSION + [report, dict(report, expect=total)])
    assert C.lane_backwards(after) == ["signal.wave"]
    crossed = [{"name": "report", "text": total[0]["text"].replace('"downloads": 0', '"downloads": 1')}]
    assert C.lane_backwards(dict(lane, calls=SESSION + [report, dict(report, expect=crossed)])) == []
    assert C.lane_backwards(dict(after, expect=[{"name": "report", "contains": first.replace('"uploads": 0', '"uploads": 1')}])) == []
    assert C.lane_transfers({"expect": [{"name": "report", "contains": "\"function\": \"signal.wave\""}]}) == []
    # (a row that states one number and not the other is no count of the call)
    for one in ("uploads", "downloads"):
        half = [{"name": "report", "text": json.dumps([{"function": "signal.wave", one: 0}])}]
        assert C.lane_transfers({"expect": half}) == []
    # (what a CPU library alone is expected to copy says nothing of a GPU)
    each = [{"name": "report", "column": column, "text": json.dumps([{"function": "signal.wave", "uploads": 0, "downloads": down}])}
            for column, down in (("cpu", 0), ("gpu", 2))]
    assert C.lane_transfers({"expect": each}) == [("signal.wave", 0, 2)]


def test_the_copies_of_an_optional_argument_are_shown_and_decide_nothing():
    setting = C.SETTING_TESTS + "signal.wave.bounds"
    there, home = (0, 0, "identity.residency.signal.wave"), (0, 1, setting)

    def transfers(*rows):
        held = types.SimpleNamespace(moved={"signal.wave": list(rows)}, keys={there[2]: "k", setting: "s"}, passed={("cuda", there[2]): ("k", "c")})
        return C.Source.transfers(held, ["signal.wave"], ["signal.wave"])
    said = ["signal.wave: 0 to the device and 1 from it in one call given an argument that the host reads (counted by the verify test %s)" % setting]
    # (the same row twice, as the test calls it twice, is said once)
    assert transfers(there, home, home)[:3] == (True, said, ["cuda"]) and transfers(home)[:3] == (False, said, [])
    assert transfers(there, (0, 1, "identity.other"))[0] is False
    # (and the entry names the argument beside the word of a call without it)
    counts = transfers(there, home)[3]
    assert counts == ([there], [("bounds", *home)])
    assert C.Facts(residency=("resident", ""), counts=counts).transfers == {
        "word": "zero_copy", "arguments": [{"argument": "bounds", "to_device": 0, "from_device": 1, "test": setting}]}


def test_a_layer_has_the_copies_of_the_model_that_holds_it(tmp_path):
    def lane(name, down, function="Sequential"):
        made = {"function": function, "arguments": '{"layers": [{"@make": "Conv2d"}, {"@make": "Flatten"}]}'}
        return {"lane": name, "calls": [{"method": "function", "values": [{"key": k, "text": v} for k, v in made.items()]}],
                "expect": [{"name": "report", "text": json.dumps([{"function": function + ".forward", "uploads": 0, "downloads": down}])}]}
    assert C.layers_said([lane("identity.stays", 0)]) == [("Conv2d", "identity.stays"), ("Flatten", "identity.stays")]
    # (a model that copies says nothing of its layers, nor does another class's report)
    assert C.layers_said([lane("identity.home", 1), lane("identity.other", 0, "Ridge")]) == []
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"lanes": [lane("identity.stays", 0)]}))
    # (what a person's test counts stays what its report names)
    read, layers = C.lanes_and_layers(path)
    assert read == C.lanes_read(path) and read[1] == [("Sequential.forward", 0, 0, "identity.stays")] and len(layers) == 2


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
    # (the reader's number is this one)
    assert "\ncomptime CATALOG_FORMAT = %d\n" % C.FORMAT in (ROOT / "src/catalog/kept.mojo").read_text()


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
