# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OBJECTS THAT HOLD A FIT (lane w779; a functions file's "objects": tools/ops/gen_function_schema.py `attach_objects`),
over a small module of three functions: what the schema's check takes and refuses, what adapter_templates/plan.py
`objects` hands to every language, and what the templates whose classes are written out make of it. That a made object's
call is its function's call is each adapter's own forms test."""
import ast
import copy
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))
from adapter_templates import (cpp_template, go_template, julia_template, lean_template, matlab_template,  # noqa: E402
                               mojo_template, plan, python_template, r_template, rust_template)


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_objects", OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fn = _load("gen_function_schema")


class Gen:
    """The names of gen_member_schema.py that `attach_objects` calls."""

    def __init__(self):
        self.problems = []

    def check_catalog_words(self, entry, where):
        """(the real one reports to its own module's list: here that words that are no list, or hold a space or a capital, are named)"""
        words = entry.get("keywords", ["a"])
        if not isinstance(words, list) or not words or any(not isinstance(w, str) or w != w.lower() or " " in w for w in words):
            self.problem(where, "keywords is a nonempty list of lower-case words without spaces")

    def problem(self, where, text):
        self.problems.append("%s: %s" % (where, text))

    def _keys(self, d, allowed, where):
        extra = sorted(set(d) - set(allowed))
        if extra:
            self.problem(where, "unknown keys %s" % extra)
        return not extra


def array(name, **more):
    return dict({"name": name, "optional": False, "dtypes": ["F64"]}, **more)


def value(name, words, **more):
    return plan.param_plan(dict({"name": name, "value": words, "default": None}, **more))


def function(name, signature, arrays, params, outputs):
    star = signature.index("*") if "*" in signature else len(signature)
    names = [n for n in signature if n != "*"]
    kinds = {a["name"]: ("array", a) for a in arrays}
    kinds.update({p["name"]: ("param", p) for p in params})
    f = {"name": name, "_module": "m", "_path": "m." + name, "path": "m." + name, "module": "m", "doc": "A function.",
         "arrays": arrays, "params": params, "outputs": [{"name": n, "dtype": d} for n, d in outputs],
         "lean_namespace": "M", "lean_name": lean_template.camel(name),
         "lean_signature": [(kinds[n][0], n, "required" if kinds[n][1].get("required", not kinds[n][1].get(
             "optional", kinds[n][0] == "param")) else "optional", kinds[n][1]) for n in names]}
    f["_manifest"] = f
    f["numbers"] = []  # (plan.function_plan states it for every function: no array here also takes one number)
    f["_schema_signature"] = signature
    f["signature"] = signature
    f["_keyword_only"] = {n: signature.index(n) > star for n in names}
    return f


def module():
    """fit(x, y, word) -> c, k; at(c, k, t, order, word) -> y; slope(c, k, order) -> c, k."""
    return [
        function("fit", ["x", "y", "word", "*", "device"], [array("x"), array("y")],
                 [value("word", "str|bool"), value("device", "str|None")], [("c", "F64"), ("rows", "I64"), ("k", "I64")]),
        function("at", ["c", "rows", "k", "t", "order", "word", "*", "device"], [array("c"), array("rows"), array("t")],
                 [value("k", "int", required=True), value("order", "int", default=0), value("word", "str|bool"),
                  value("device", "str|None")], [("y", "F64")]),
        function("slope", ["c", "rows", "k", "order", "*", "device"], [array("c"), array("rows")],
                 [value("k", "int", required=True), value("order", "int", default=1), value("device", "str|None")],
                 [("c", "F64"), ("rows", "I64"), ("k", "I64")])]


ROWS = [
    {"name": "Curve", "doc": "A curve.", "signature": ["x", "y", "word", "*", "device"], "fit": "fit",
     "keeps": ["c", "rows", "k"],
     "defaults": [{"param": "word", "value": True}],
     "methods": [{"name": "__call__", "function": "at", "signature": ["x", "order", "word"], "names": {"x": "t"}},
                 {"name": "slope", "function": "slope", "signature": ["order"], "answers": "Curve",
                  "sets": [{"param": "word", "value": False, "when": {"word": "around"}}]}]},
    {"name": "Loop", "doc": "A closed curve.", "makes": "Curve", "signature": ["x", "y", "*", "device"], "fit": "fit",
     "keeps": ["c", "rows", "k"], "defaults": [{"param": "word", "value": "around"}]},
]


def attached(rows=None):
    """(the problems, the functions as the manifest gives them to the templates)"""
    gen, functions = Gen(), module()
    fn.attach_objects(gen, functions, "m", copy.deepcopy(ROWS) if rows is None else rows, "w")
    for f in functions:
        only = f["_keyword_only"]
        arrays = {a["name"] for a in f["arrays"]}
        f["signature"] = [{"name": n, "keyword_only": only[n], "array": n in arrays}
                          for n in f["_schema_signature"] if n != "*"]
    return gen.problems, functions


def changed(row, method=None, **values):
    rows = copy.deepcopy(ROWS)
    (rows[row] if method is None else rows[row]["methods"][method]).update(values)
    return rows


def test_the_schema_s_check_writes_the_record():
    problems, functions = attached()
    assert problems == []
    records = [r for f in functions for r in f.get("objects") or []]
    assert [f["name"] for f in functions if f.get("objects")] == ["at"]  # (with the function of __call__)
    curve, loop = records
    assert curve["keeps"] == [{"name": "c", "value": False}, {"name": "rows", "value": False}, {"name": "k", "value": True}]
    assert curve["holds"] == ["word", "device"] and curve["fit"] == "m.fit"
    assert curve["fit_takes"] == ["x", "y", "word", "device"]
    call, slope = curve["methods"]
    assert [(a["name"], a["argument"], a["array"], a["required"], a["held"]) for a in call["own"]] == [
        ("x", "t", True, True, False), ("order", "order", False, False, False), ("word", "word", False, False, True)]
    assert call["held"] == ["c", "rows", "k", "word", "device"] and slope["held"] == ["c", "rows", "k", "device"]
    assert slope["sets"] == [{"param": "word", "value": False, "when": ["word", "around"]}]
    assert loop["makes"] == "Curve" and loop["holds"] == ["device"] and "methods" not in loop


@pytest.mark.parametrize("rows, want", [
    (changed(0, fit="nothing"), "its fit nothing is no function"),
    (changed(0, keeps=["c", "z"]), "keeps names outputs of its fit"),
    (changed(0, signature=["x", "word"]), "its fit requires ['y']"),
    (changed(0, signature=["x", "y", "word", "z"]), "its arguments ['z'] go nowhere"),
    (changed(0, colour="red"), "unknown keys ['colour']"),
    (changed(0, keywords=["A spline"]), "w object Curve: keywords is a nonempty list"),
    (changed(0, signature=["x", "word", "y", "*", "device"]), "w object Curve: its required argument y stands after word"),
    (changed(0, method=0, function="nothing"), "calls nothing"),
    (changed(0, method=0, names={"x": "z"}), "takes no ['x']"),
    (changed(0, method=0, signature=["order"], names={}), "requires ['t']"),
    (changed(0, stands_for={"array": "k"}), "stands_for is"),  # (held as a value, no array)
    (changed(0, stands_for={"array": "c", "shape": 1}), "stands_for is"),
    (changed(1, stands_for={"array": "c"}), "belong to an object with methods of its own"),
    (changed(0, method=1, operators=["__matmul__"]), "operators ['__matmul__']"),
    (changed(0, method=0, operators=["__add__"]), "operators"),  # (it takes three arguments)
    (changed(0, method=0, property=True), "a property takes no argument"),
    (changed(0, method=1, answers="Nothing"), "answers Nothing"),
    (changed(0, method=1, sets=[{"param": "z", "value": 1}]), "a rule is"),
    (changed(1, makes="Nothing"), "makes one stated before it"),
    (changed(1, defaults=[]), "its methods need ['word']"),
])
def test_the_schema_s_check_refuses(rows, want):
    problems, _ = attached(rows)
    assert any(want in p for p in problems), (want, problems)


#: lane w1222: an object whose methods take an array of its constructor's, and one made with the same methods that has none
#: (SciPy's LinearOperator(.., args=) and aslinearoperator(A))
LENT = [
    {"name": "Lent", "doc": "Numbers.", "signature": ["x", "args", "*", "device"], "fit": "lend", "keeps": ["c"],
     "methods": [{"name": "__call__", "function": "applied", "signature": ["t"]}]},
    {"name": "Bare", "doc": "Numbers alone.", "makes": "Lent", "signature": ["x", "*", "device"], "fit": "lend", "keeps": ["c"]},
]


def lent(optional):
    """(the problems, the functions) of LENT, where `applied` can do without its array `args` or cannot"""
    gen, functions = Gen(), [
        function("lend", ["x", "args", "*", "device"], [array("x"), array("args", optional=True)],
                 [value("device", "str|None")], [("c", "F64")]),
        function("applied", ["c", "t", "args", "*", "device"], [array("c"), array("t"), array("args", optional=optional)],
                 [value("device", "str|None")], [("y", "F64")])]
    fn.attach_objects(gen, functions, "m", copy.deepcopy(LENT), "w")
    for f in functions:
        only, arrays = f["_keyword_only"], {a["name"] for a in f["arrays"]}
        f["signature"] = [{"name": n, "keyword_only": only[n], "array": n in arrays}
                          for n in f["_schema_signature"] if n != "*"]
    return gen.problems, functions


def test_an_object_made_without_an_array_its_methods_can_do_without():
    problems, functions = lent(True)
    assert problems == []
    held, bare = plan.objects(functions)
    assert held["holds"] == ["args", "device"] and bare["holds"] == ["device"]
    assert plan.object_may_lack([held, bare], held) == ["args"] and plan.object_may_lack([held], held) == []
    # Python's methods read what is held by its name: the class says there is none
    text = python_text(functions)
    whole, made = text[text.index("class m_Lent("):].split("class m_Bare(", 1)
    assert "\n    args = None\n" in whole and "\n    args = None\n" not in made and "args=self.args" in whole
    # Lean's structure has the field with its default, which the other constructor leaves
    text = lean_template.objects_text(functions, ["Functions.Part00"])
    assert "  args : Option NDArray := Option.none\n" in text
    assert "args :=" not in text[text.index("def Bare.new"):].split("\n\n", 1)[0]


def test_an_object_made_without_an_array_a_method_needs_is_refused():
    problems, _ = lent(False)
    assert any("w object Bare: its methods need ['args'], which it does not hold" in p for p in problems), problems


def test_an_object_that_is_not_called_and_stands_for_its_array():
    rows = changed(0, stands_for={"array": "c", "with": {"flag": True}})[:1]
    rows[0]["methods"] = [dict(rows[0]["methods"][0], name="value"), dict(rows[0]["methods"][1], operators=["__neg__"])]
    problems, functions = attached(rows)
    assert problems == []
    curve, = [r for f in functions for r in f.get("objects") or []]
    assert [f["name"] for f in functions if f.get("objects")] == ["at"]  # (with its first method's function)
    # (lane w823: the row does not say "all_languages", so only Python converts, with the value that goes with the array)
    assert curve["stands_for"] == {"array": "c", "with": {"flag": True}, "all_languages": False}
    assert plan.object_stands_for({"kind": curve}) is None
    # (lane w1325: with "all_languages" each language's array carries the value that goes with it)
    problems, functions = attached(changed(0, stands_for={"array": "c", "with": {"flag": True}, "all_languages": True}))
    assert problems == []
    curve = plan.objects(functions)[0]
    assert plan.object_stands_for(curve) == "c" and plan.object_stands_with(curve) == [("flag", None, None, True)]
    problems, _ = attached(changed(0, stands_for={"array": "c", "all_languages": False}))  # (the key is stated, or absent)
    assert any("stands_for is" in p for p in problems), problems
    assert "operators" not in curve["methods"][0] and curve["methods"][1]["operators"] == ["__neg__"]
    # (stated nowhere, neither is in the record)
    curve, _ = [r for f in attached()[1] for r in f.get("objects") or []]
    assert "stands_for" not in curve and all("operators" not in m for m in curve["methods"])


def test_the_plan_reads_the_records_once_for_every_language():
    _, functions = attached()
    curve, loop = plan.objects(functions)
    assert curve["fit"] is functions[0] and curve["keeps"] == [("c", False), ("rows", False), ("k", True)]
    assert loop["kind"]["name"] == "Curve" and [m["function"]["name"] for m in loop["kind"]["methods"]] == ["at", "slope"]
    assert not curve["same_name"]
    assert plan.object_spec(curve, "x")[0] and not plan.object_spec(curve, "word")[0]
    with pytest.raises(ValueError):
        plan.object_spec(curve, "z")
    # a language that does not offer one of the functions has neither object
    assert plan.objects(functions[:2]) == []
    assert plan.object_rules(curve["defaults"]) == [("word", [(True, None)])]


def test_what_the_fit_answers_is_not_asked_of_the_caller():
    """A spline's degree k: the fit has a default for it and answers it, and the evaluation needs it. The constructor
    takes it as the fit does (UnivariateSpline(x, y)); required after w=None it was no Python at all."""
    fit = {"arrays": [{"name": "x"}, {"name": "w", "optional": True}], "params": [{"name": "k", "default": 3}]}
    at = {"arrays": [{"name": "at"}], "params": [{"name": "k", "required": True}, {"name": "s", "required": True}]}
    row = {"module": "m", "name": "Curve", "fit": fit, "keeps": [("k", False)],
           "kind": {"methods": [{"held": ["k", "s"], "function": at}]}}
    assert plan.object_spec(row, "k") == (False, {"name": "k", "default": 3})
    assert plan.object_spec(row, "s") == (False, {"name": "s", "required": True})
    assert plan.object_spec(dict(row, keeps=[]), "k")[1]["required"]  # (held only when given: the caller's to give)


def test_a_held_value_the_fit_does_not_answer_is_required_in_its_place():
    """The curve holds the caller's k, its fit answering c and rows alone: at needs k, which then stands after word's
    default. By name alone (after "*") it is no positional order."""
    outputs = [{"name": "c", "dtype": "F64"}, {"name": "rows", "dtype": "I64"}]
    for signature, refused in ((["x", "y", "word", "k", "*", "device"], True), (["x", "y", "k", "word", "*", "device"], False),
                               (["x", "y", "word", "*", "k", "device"], False)):
        gen, functions = Gen(), module()
        functions[0]["outputs"] = outputs
        row = dict(ROWS[0], signature=signature, keeps=["c", "rows"], methods=ROWS[0]["methods"][:1])
        fn.attach_objects(gen, functions, "m", [copy.deepcopy(row)], "w")
        assert any("its required argument k stands after word" in p for p in gen.problems) == refused, gen.problems


def test_an_argument_apart_from_the_held_one_of_its_name_falls_to_the_functions_default():
    """SparseLinearDML.effect_interval(alpha): a level, and the object holds the lasso's alpha. Not given, it is the
    function's own default and never the held value."""
    for apart, stands_in in ((None, True), (["word"], False)):
        gen, functions = Gen(), module()
        methods = copy.deepcopy(ROWS[0]["methods"][:1])
        if apart:
            methods[0]["apart"] = apart
        fn.attach_objects(gen, functions, "m", [dict(copy.deepcopy(ROWS[0]), methods=methods, defaults=[])], "w")
        assert gen.problems == [], gen.problems
        row = next(r for f in functions for r in f.get("objects") or [] if r["name"] == "Curve")
        method = row["methods"][0]
        assert {a["name"]: a["held"] for a in method["own"]}["word"] == stands_in
        assert ("word" in method["held"]) == stands_in
    gen, functions = Gen(), module()
    methods = copy.deepcopy(ROWS[0]["methods"][:1])
    methods[0]["apart"] = ["order"]  # (the object holds no order)
    fn.attach_objects(gen, functions, "m", [dict(copy.deepcopy(ROWS[0]), methods=methods, defaults=[])], "w")
    assert any("apart names optional arguments" in p for p in gen.problems), gen.problems


def test_the_mojo_structs():
    _, functions = attached()
    text = mojo_template.objects_text({"words": {}, "functions": functions})
    assert "struct Curve(Movable):" in text and "struct Loop(Movable):" in text
    assert ("    def __init__(out self, var x: FunctionArray, var y: FunctionArray, word: Optional[Value] = None, "
            "device: Optional[String] = None) raises:") in text
    assert '        if held.lacks("word"):\n            held.put("word", named_bool(True))' in text
    assert '            held.put("word", named_text(String("around")))' in text
    assert ("    def __call__(mut self, var x: FunctionArray, order: Optional[Int] = None, word: Optional[Value] = None) "
            "raises -> FunctionOutputs:") in text
    assert '        own.put_array("t", x^)' in text and '            own.put_given("word", word.value().named())' in text
    assert '        var numbers: List[String] = ["k"]\n        var integers: List[String] = ["rows"]' in text
    assert text.count("        return Curve(wrapped=made^)") == 2  # (Curve's slope and Loop's)
    assert mojo_template.no_unused_parameters("objects", text) == text


def test_a_mojo_name_that_two_modules_have_gets_its_module_in_front():
    # lane w1325: cde.CubicSpline beside interpolate.CubicSpline, odr.Model beside infer.Model: every object is in one file
    _, first = attached()
    _, second = attached()
    for f in second:
        f["path"] = f["_path"] = "deep.n." + f["name"]
        f["module"] = f["_module"] = "deep.n"
        for r in f.get("objects") or []:
            r["module"] = "deep.n"
            r["fit"] = "deep.n." + r["fit"].rsplit(".", 1)[1]
            for m in r.get("methods") or []:
                m["function"] = "deep.n." + m["function"].rsplit(".", 1)[1]
    for f in second:  # (Loop is in the first module alone)
        f["objects"] = [r for r in f.get("objects") or [] if r["name"] == "Curve"]
    functions = first + second
    named = mojo_template.object_name_of(functions)
    assert [named("m", "Curve"), named("deep.n", "Curve"), named("m", "Loop")] == ["MCurve", "DeepNCurve", "Loop"]
    text = mojo_template.objects_text({"words": {}, "functions": functions})
    assert [line.split("(")[0] for line in text.split("\n") if line.startswith("struct ")].count("struct Curve") == 0
    assert all(text.count("struct %s(Movable):" % name) == 1 for name in ("MCurve", "DeepNCurve", "Loop"))
    # (what a method answers is the object of its own module)
    assert text.count("        return MCurve(wrapped=made^)") == 2 and text.count("        return DeepNCurve(wrapped=made^)") == 1


def test_the_cpp_classes():
    _, functions = attached()
    top, scopes, lines = {}, {}, []
    for o in plan.objects(functions):
        lines += cpp_template.object_lines(o, top, scopes)
    text = "\n".join(lines)
    assert "class Curve : public detail::HeldFit {" in text and "class Loop : public Curve {" in text
    assert "    explicit Curve(const Input &x, const Input &y, const Keywords &params = Keywords()) {" in text
    assert "    AnyArray operator()(const Input &x, const Keywords &params = Keywords()) const {" in text
    assert "    Curve slope(const Keywords &params = Keywords()) const {" in text
    assert '{{"word", Value(false), "word", "around"}}' in text
    assert cpp_template.no_unused_parameters("objects", text) == text


def test_the_cpp_class_with_a_name_of_the_runtimes():
    # scipy.odr's Model, and unilinear, which is made as one: neither may name the runtime's Model
    rows = copy.deepcopy(ROWS)
    rows[0]["name"] = rows[0]["methods"][1]["answers"] = rows[1]["makes"] = "Model"
    problems, functions = attached(rows)
    assert problems == []
    text = "\n".join(line for o in plan.objects(functions) for line in cpp_template.object_lines(o, {}, {}))
    assert "class ModelObject : public detail::HeldFit {" in text and "class Loop : public ModelObject {" in text
    assert " : ModelObject(detail::Unmade())" in text and "    ModelObject slope(" in text and "Its core name is `Model`." in text


def test_the_lean_structures():
    _, functions = attached()
    text = lean_template.objects_text(functions, ["Functions.Part00"])
    assert "structure Curve where\n" in text and "structure Loop" not in text
    assert "  k : Arg\n" in text and "  c : NDArray\n" in text and "  word : Arg := .unset\n" in text
    assert ("def Curve.new (x : NDArray) (y : NDArray) (word : Arg := .unset) (device : Arg := .unset) : IO Curve := do"
            ) in text
    assert "def Loop.new (x : NDArray) (y : NDArray) (device : Arg := .unset) : IO Curve := do" in text
    assert 'k := ← Held.number "m.Curve" "k" answer' in text and "word := Held.over word (.given (.bool true))" in text
    assert ("def Curve.call (s : Curve) (x : NDArray) (order : Arg := .unset) (word : Arg := .unset) : IO Value :=\n"
            "  _root_.Mojolearn.M.at") in text
    assert "(t := x)" in text and "(word := (Held.over word s.word))" in text
    assert 'word := if Held.says s.word "around" then .given (.bool false) else s.word' in text


#: a function that answers its object, and an object whose points are one array or several, one of its methods with a default
#: that is not its function's
MORE = ROWS + [
    {"name": "make", "makes": "Curve", "fit": "make", "keeps": ["c", "rows", "k"], "defaults": [{"param": "word", "value": True}],
     "doc": "A curve made by its function."},
    {"name": "Near", "doc": "The nearest value.", "signature": ["x", "y", "*", "device"],
     "methods": [{"name": "__call__", "function": "near", "signature": ["xi", "order"], "varargs": "xi"},
                 {"name": "slope", "function": "near", "signature": ["xi", "order"], "sets": [{"param": "order", "value": 1}]}]},
]


def more(rows=MORE, problems=()):
    """`attached` with a fourth function, near(x, y, xi, order), a fifth, make, which is fit under a public name, and the
    rows MORE, or `rows` with the words that each of their `problems` holds."""
    gen, functions = Gen(), module() + [function(
        "near", ["x", "y", "xi", "order", "*", "device"], [array("x"), array("y"), array("xi", list=True, or_array=True)],
        [value("order", "int", default=0), value("device", "str|None")], [("y", "F64")]), function(
        "make", ["x", "y", "word", "*", "device"], [array("x"), array("y")],
        [value("word", "str|bool"), value("device", "str|None")], [("c", "F64"), ("rows", "I64"), ("k", "I64")])]
    functions[3]["lean_signature"][2] = ("array", "xi", "points", functions[3]["arrays"][2])
    fn.attach_objects(gen, functions, "m", copy.deepcopy(rows), "w")
    assert len(gen.problems) == len(problems) and all(w in p for w, p in zip(problems, gen.problems)), gen.problems
    for f in functions:
        only, arrays = f["_keyword_only"], {a["name"] for a in f["arrays"]}
        f["signature"] = [{"name": n, "keyword_only": only[n], "array": n in arrays}
                          for n in f["_schema_signature"] if n != "*"]
    return functions


def test_an_own_argument_the_function_requires_is_never_a_held_one():
    rows = [dict(ROWS[0], signature=["x", "y", "word", "*", "device", "t"], methods=[
        {"name": "__call__", "function": "at", "signature": ["t"]}])]
    gen, functions = Gen(), module()
    fn.attach_objects(gen, functions, "m", rows, "w")
    record = functions[1]["objects"][0]
    assert not record["methods"][0]["own"][0]["held"] and "t" not in record["holds"]
    assert any("['t'] go nowhere" in p for p in gen.problems)  # (the constructor's own t has no use)


@pytest.mark.parametrize("method, want", [
    ({"varargs": "x"}, "varargs names the method's first argument, an or_array list"),
    ({"sets": [{"param": "word", "value": 1}]}, "a rule is"),  # (held, so None stands for the held one)
    ({"sets": [{"param": "order", "value": 1, "when": {"order": "a"}}]}, "a rule on its own argument has no"),
])
def test_the_schema_s_check_refuses_a_method(method, want):
    problems, _ = attached(changed(0, method=0, **method))
    assert any(want in p for p in problems), (want, problems)


def test_a_function_that_answers_an_object_is_known_to_every_language():
    functions = more()
    assert {path: o["makes"] for path, o in plan.object_answers(functions).items()} == {"m.make": "Curve"}
    # (and stays public, while what the classes call is no function of its own)
    assert set(plan.method_bodies(functions)) == {"m.fit", "m.at", "m.slope", "m.near"}


#: an object that keeps its data, with a method that changes it (its own argument stands for the held one), one whose answer
#: has no data, a function under the class's name and an attribute of several held ones (lane w785)
CHANGING = [dict(
    ROWS[0], tuples={"both": ["c", "k"]},
    statics=[{"name": "from_pair", "function": "slope", "source": {"name": "pair", "holds": ["c", "rows", "k"]}}],
    methods=[ROWS[0]["methods"][0], dict(ROWS[0]["methods"][1], drops=["x", "y"]),
             {"name": "set_word", "function": "fit", "signature": ["word"], "needs": ["word"], "answers": "Curve",
              "in_place": True}])]


def test_a_method_that_changes_its_object():
    problems, functions = attached(copy.deepcopy(CHANGING))
    assert problems == []
    curve, = plan.objects(functions)
    _, slope, word = curve["kind"]["methods"]
    assert word["in_place"] and word["keeps"] == [("c", False), ("rows", False), ("k", True)] and not word["drops"]
    assert [(a["name"], a["required"], a["held"], a["replaces"]) for a in word["own"]] == [("word", True, False, True)]
    assert word["own"][0]["spec"]["required"] and not functions[0]["params"][0]["required"]
    assert word["held"] == ["x", "y", "device"] and slope["drops"] == ["x", "y"] and not slope["own"][0]["replaces"]
    assert curve["kind"]["tuples"] == {"both": ["c", "k"]}
    static, = curve["kind"]["statics"]
    assert static["function"]["name"] == "slope" and static["source"] == {"name": "pair", "holds": ["c", "rows", "k"]}
    # (a name alone: the class's own constructor, construct_fast)
    problems, functions = attached(changed(0, statics=[{"name": "construct_fast"}]))
    assert problems == [] and plan.objects(functions)[0]["kind"]["statics"] == [
        {"name": "construct_fast", "function": None, "source": None}]
    # a language that does not offer the static's function has the object without it
    assert plan.objects(attached(changed(0))[1])[0]["kind"]["statics"] == []


@pytest.mark.parametrize("row, method, values, want", [
    (0, 1, {"drops": ["z"]}, "drops what is not held"),
    (0, 1, {"drops": ["c"]}, "drops what is not held, or what it answers"),
    (0, 1, {"needs": ["c"]}, "needs names arguments of its own"),
    (0, 0, {"in_place": True}, "answers no object"),
    (0, None, {"tuples": {"both": ["c", "z"]}}, "are not all held"),
    (0, None, {"statics": [{"name": "a", "function": "nothing"}]}, "which is no function of the module"),
    (0, None, {"statics": [{"name": "a", "function": "fit", "source": {"name": "b", "holds": ["z"]}}]}, "source is"),
    (1, None, {"tuples": {"both": ["c", "k"]}}, "belong to an object with methods of its own"),
])
def test_the_schema_s_check_refuses_a_change(row, method, values, want):
    problems, _ = attached(changed(row, method=method, **values))
    assert any(want in p for p in problems), (want, problems)


def test_a_declaration_answers_a_symbol_and_takes_equations_in_python_alone():
    """lane S13: x = system.state('x'); system.equations(D(x) == v, ..)"""
    def declared(which):
        rows = copy.deepcopy(CHANGING)
        rows[0]["methods"][2]["python_symbols"] = which
        problems, functions = attached(rows)
        return problems, functions
    problems, functions = declared("answers")
    assert problems == []
    text = "\n".join(python_template.object_lines(functions, python_template.function_def_names(functions)))
    assert "    def set_word(self, word):" in text and "        return _Symbol(word)\n" in text
    assert "    def D(x):" in text and "    def symbol(name):" in text
    other = mojo_template.objects_text({"words": {}, "functions": functions})
    assert other == mojo_template.objects_text({"words": {}, "functions": attached(copy.deepcopy(CHANGING))[1]})
    problems, functions = declared("takes")
    assert problems == []
    text = "\n".join(python_template.object_lines(functions, python_template.function_def_names(functions)))
    assert "    def set_word(self, *word):" in text and "        word = _statements(word)\n" in text
    assert "return _Symbol(word)" not in text
    assert any("method set_word: python_symbols is" in p for p in declared("both")[0])
    rows = copy.deepcopy(CHANGING)
    rows[0]["methods"][1]["python_symbols"] = "answers"  # (it changes no object)
    assert any("method slope: python_symbols is" in p for p in attached(rows)[0])


def test_the_mojo_method_that_changes_its_object():
    _, functions = attached(copy.deepcopy(CHANGING))
    text = mojo_template.objects_text({"words": {}, "functions": functions})
    assert "    def set_word(mut self, word: Value) raises -> Curve:" in text
    assert '        var uses: List[String] = ["x", "y"]\n' in text
    assert "        var got = self.held.call_with(self._ids[2], takes, uses, own^)\n" in text
    assert "        made.adopt(changed^)\n" in text and '        var drops: List[String] = ["x", "y"]\n' in text
    assert "        var made = self.held.answered(got^, keeps, numbers, integers, drops)\n" in text


def test_the_cpp_method_that_changes_its_object():
    _, functions = attached(copy.deepcopy(CHANGING))
    text = "\n".join(line for o in plan.objects(functions) for line in cpp_template.object_lines(o, {}, {}))
    assert "    Curve set_word(const Keywords &params = Keywords()) const {" in text
    assert " made.become(method, table, Arrays{}, params); return made; }" in text
    assert '{"word"}, {}};' in text and '{"x", "y"}};' in text  # (what stands for a held one; what is dropped)


def test_the_lean_method_that_changes_its_object():
    _, functions = attached(copy.deepcopy(CHANGING))
    text = lean_template.objects_text(functions, ["Functions.Part00"])
    assert "  x : Option NDArray := Option.none\n" in text and "x := some x" in text
    assert "def Curve.setWord (s : Curve) (word : Arg) : IO Curve := do\n" in text
    assert "word := word" in text and "x := Option.none, y := Option.none" in text
    assert '(x := (← Held.heldArray "m.fit" "x" s.x))' in text


def test_a_lean_method_with_an_argument_called_s():
    rows = copy.deepcopy(CHANGING)
    rows[0]["methods"][0]["names"], rows[0]["methods"][0]["signature"] = {"s": "t"}, ["s", "order", "word"]
    text = lean_template.objects_text(attached(rows)[1], ["Functions.Part00"])
    assert "def Curve.call (self_ : Curve) (s : NDArray)" in text and "(c := self_.c)" in text


#: an object with the reference's operators that is one of its arrays where a function takes one (lane w813; "stands_for"
#: in every language, which that lane wrote "given": one key with lane w805's since lane w823's merge)
JOINED = [{"name": "Curve", "doc": "A curve.", "signature": ["x", "y", "word", "*", "device"], "fit": "fit",
           "keeps": ["c", "rows", "k"], "stands_for": {"array": "c", "all_languages": True}, "operand": {"c": "d"},
           "operators": {"*": {"object": "joined", "value": "scaled", "reflected": "scaled"}, "-": {"alone": "negated"}},
           "methods": [ROWS[0]["methods"][0],
                       {"name": "joined", "function": "joined", "signature": ["d"], "answers": "Curve"},
                       {"name": "scaled", "function": "scaled", "signature": ["factor"], "answers": "Curve"},
                       {"name": "negated", "function": "negated", "signature": [], "answers": "Curve"}]}]


def joined(extra=(), **values):
    """(the problems, the functions) of `module` with three functions of a curve that answer one, and the row JOINED."""
    outputs = [("c", "F64"), ("rows", "I64"), ("k", "I64")]
    three = [function(name, own + ["*", "c", "rows", "k", "device"], [array(n) for n in own + ["c", "rows"]],
                      [value("k", "int", required=True), value("device", "str|None")], outputs)
             for name, own in (("joined", ["d"]), ("scaled", ["factor"]), ("negated", []))]
    gen, functions = Gen(), module() + three + list(extra)
    fn.attach_objects(gen, functions, "m", [dict(copy.deepcopy(JOINED[0]), **values)], "w")
    for f in functions:
        only, arrays = f["_keyword_only"], {a["name"] for a in f["arrays"]}
        f["signature"] = [{"name": n, "keyword_only": only[n], "array": n in arrays}
                          for n in f["_schema_signature"] if n != "*"]
    return gen.problems, functions


def curve_joined():
    problems, functions = joined()
    assert problems == []
    curve, = plan.objects(functions)
    return curve


@pytest.mark.parametrize("values, want", [
    ({"operators": {"%": {"value": "scaled"}}}, "operators is"),
    ({"operators": {"*": {"right": "scaled"}}}, "operators is"),
    ({"operators": {"*": {"value": "lost"}}}, "operator *: lost is no method for its 'value' form"),
    ({"operators": {"@": {"value": "scaled"}}}, "operator @: scaled is no method for its 'value' form"),  # (A @ x is an array)
    ({"operators": {"*": {"value": "negated"}}}, "operator *: negated is no method for its 'value' form"),
    ({"operators": {"-": {"alone": "scaled"}}}, "operator -: scaled is no method for its 'alone' form"),
    ({"operators": {"*": {"object": "scaled"}}}, "operator *: scaled is no method for its 'object' form"),
    ({"operand": {}}, "operator *: joined is no method for its 'object' form"),
    ({"operand": {"c": "d", "z": "d"}}, "operand names what the object does not hold"),
    ({"stands_for": {"array": "k", "all_languages": True}}, "stands_for is"),  # (an output of its fit, held as a value)
    ({"stands_for": {"array": "x", "all_languages": True}}, "stands_for is"),  # (its fit's argument: not held)
    ({"stands_for": "c"}, "stands_for is"),  # (lane w813's form of the key, a name alone)
    ({"given": "c"}, "unknown keys ['given']"),
    # (operators are stated one way: lane w813's table, or lane w805's method by method)
    ({"methods": JOINED[0]["methods"][:3] + [dict(JOINED[0]["methods"][3], operators=["__neg__"])]},
     "operators are stated one way"),
])
def test_the_schema_s_check_refuses_an_operator(values, want):
    problems, _ = joined(**values)
    assert any(want in p for p in problems), (want, problems)


def test_the_two_operators_of_python_alone():
    # lane w1188 (sparse.linalg.LinearOperator): "@" and "**" stand beside the table every language reads, in Python alone
    problems, functions = joined(operators={"-": {"alone": "negated"}, "@": {"object": "joined"}, "**": {"value": "scaled"}})
    assert problems == []
    curve, = plan.objects(functions)
    assert set(curve["kind"]["operators"]) == {"-"}
    assert set(curve["kind"]["python_operators"]) == {"@", "**"}
    text = "\n".join(python_template.object_operators_py(curve))
    assert "def __matmul__(self, other):" in text and "def __pow__(self, other):" in text and "def __neg__(self):" in text


#: lane w1232a: the same curve with numpy.poly1d's spellings: c[at], c == d, c(d) and c / d, a quotient and a remainder
SPELLED = {"operators": {"-": {"alone": "negated"}, "/": {"object": "parted", "value": "scaled"}, "[]": {"value": "part"},
                         "==": {"object": "same"}, "()": {"object": "joined"}},
           "methods": JOINED[0]["methods"] + [
               {"name": "parted", "function": "parted", "signature": ["d"]},
               {"name": "part", "function": "part", "signature": ["at"]},
               {"name": "same", "function": "same", "signature": ["d"]}]}


def spelled(**values):
    """(the problems, the functions) of `joined` with the row SPELLED and the three functions it adds."""
    held, device = [array("c"), array("rows")], value("device", "str|None")
    whole = value("k", "int", required=True)
    extra = [function("parted", ["d", "*", "c", "rows", "k", "device"], [array("d")] + held, [whole, device],
                      [("quotient", "F64"), ("remainder", "F64")]),
             function("part", ["at", "*", "c", "rows", "k", "device"], held, [value("at", "int", required=True), whole, device],
                      [("value", "F64")]),
             function("same", ["d", "*", "c", "rows", "k", "device"], [array("d")] + held, [whole, device], [("equal", "U8")])]
    extra[2]["outputs"][0]["text"] = "bool"
    return joined(extra=extra, **dict(copy.deepcopy(SPELLED), **values))


@pytest.mark.parametrize("values, want", [
    ({"operators": {"[]": {"object": "part"}}}, "operators is"),
    ({"operators": {"==": {"value": "same"}}}, "operators is"),
    ({"operators": {"[]": {"value": "scaled"}}}, "operator []: scaled is no method for its 'value' form"),  # (of an array)
    ({"operators": {"==": {"object": "parted"}}}, "operator ==: parted is no method for its 'object' form"),  # (no bool)
    ({"operators": {"()": {"object": "parted"}}}, "operator (): parted is no method for its 'object' form"),  # (no curve)
    ({"operators": {"*": {"object": "parted"}}}, "operator *: parted is no method for its 'object' form"),  # (only "/" may)
])
def test_the_schema_s_check_refuses_a_spelling(values, want):
    problems, _ = spelled(**values)
    assert any(want in p for p in problems), (want, problems)


def test_the_spellings_of_an_object_in_every_language_that_has_them():
    problems, functions = spelled()
    assert problems == []
    curve, = plan.objects(functions)
    assert curve["kind"]["operators"] == {"-": {"alone": "negated"}, "/": {"value": "scaled"}}
    assert curve["kind"]["spellings"] == {"/": {"object": "parted"}, "[]": {"value": "part"}, "==": {"object": "same"},
                                          "()": {"object": "joined"}}
    text = "\n".join(python_template.object_operators_py(curve))
    assert "    def __truediv__(self, other):\n        return self._operate(other, 'parted', 'scaled', {'c': 'd'})" in text
    assert "    def __getitem__(self, k):\n        return self.part(k)" in text and "    __hash__ = None" in text
    assert "    def __eq__(self, other):\n        made = self._operate(other, 'same', None, {'c': 'd'})" in text
    whole = "\n".join(python_template.object_lines(functions, python_template.function_def_names(functions)))
    assert ("        if isinstance(x, _FittedObject):\n            made = self._operate(x, 'joined', None, {'c': 'd'})\n"
            "            if made is not NotImplemented:\n                return made\n") in whole
    text = "\n".join(cpp_template.object_lines(curve, {}, {}))
    assert '    AnyArray operator[](std::int64_t k) const { return part({{"at", k}}); }' in text
    assert ('    bool operator==(const Curve &other) const { return *static_cast<const unsigned char *>('
            'same(other.lent("c")).raw()) != 0; }') in text
    assert "    bool operator!=(const Curve &other) const { return !(*this == other); }" in text
    assert '    Curve operator()(const Curve &other) const { return joined(other.lent("c")); }' in text
    assert '    Outputs operator/(const Curve &other) const { return parted(other.lent("c")); }' in text
    text = mojo_template.objects_text({"words": {}, "functions": functions})
    assert "    def __getitem__(mut self, k: " in text and "        return self.part(k)\n" in text
    assert "    def __eq__(mut self, other: Self) raises -> Bool:" in text and '        return got.flag("equal")\n' in text
    assert "    def __call__(mut self, other: Self) raises -> Self:" in text
    assert "    def __truediv__(mut self, other: Self) raises -> FunctionOutputs:" in text
    text = lean_template.objects_text(functions, ["Functions.Part00"])
    assert "instance : GetElem Curve Nat (IO Value) (fun _ _ => True) where\n  getElem p k _ := p.part " in text
    assert "instance : HDiv Curve Curve (IO Value) where\n  hDiv a b := a.parted (d := b.c)" in text
    text = "\n".join(rust_template.object_operators_rs(curve, "Curve", "", "m"))
    assert "impl<'a> std::ops::Div<&'a Curve<'a>> for &'a Curve<'a> {\n    type Output = crate::runtime::Result<Outputs>;" in text
    assert "impl<'a> std::ops::Div<ArrayRef<'a>> for &'a Curve<'a> {\n    type Output = crate::runtime::Result<Curve<'a>>;" in text
    text = "\n".join(julia_template.object_operators_jl([curve]))
    for symbol, form, method in (("[]", "value", "part"), ("==", "object", "same"), ("()", "object", "joined"),
                                 ("/", "object", "parted"), ("/", "value", "scaled")):
        assert '    ("m.Curve", Symbol("%s"), :%s) => "%s",' % (symbol, form, method) in text
    text = "\n".join(r_template.object_operators_r([curve]))
    assert '"[]" = list(value = "part")' in text and '"/" = list(object = "parted", value = "scaled")' in text
    assert '"()" = list(object = "joined")' in text and '"==" = list(object = "same")' in text


def test_the_runtimes_read_the_spellings():
    # (R's and Julia's operators are the runtime's, over the tables above)
    runtime = (ROOT / "r/mojolearn/R/model.R").read_text(encoding="utf-8")
    for part in ('forms[["[]"]]$value', 'forms[["()"]]$object', '"==" = as.logical(out)'):
        assert part in runtime, part
    runtime = (ROOT / "julia/Mojolearn.jl/src/runtime.jl").read_text(encoding="utf-8")
    for part in ("Base.getindex(o::FittedObject, k)", "(o::FittedObject)(q::FittedObject; keywords...)",
                 "Base.:(==)(a::FittedObject, b::FittedObject)", "Base.hash(o::FittedObject, h::UInt)"):
        assert part in runtime, part


def test_an_object_given_as_an_array_its_constructor_takes():
    # lane w819: a k-d tree holds no fit; where a function takes a tree it is its points, the array every method needs
    row = {"name": "Tree", "doc": "A tree.", "signature": ["c", "*", "device"],
           "stands_for": {"array": "c", "all_languages": True},
           "methods": [{"name": "joined", "function": "joined", "signature": ["d"]}]}
    outputs = [("e", "F64")]
    f = function("joined", ["d", "c", "*", "device"], [array("d"), array("c")], [value("device", "str|None")], outputs)
    gen = Gen()
    fn.attach_objects(gen, [f], "m", [row], "w")
    assert gen.problems == []
    # (every method needs c, so the tree always holds it: every language converts, plan.object_stands_for)
    assert f["objects"][0]["stands_for"] == {"array": "c", "with": {}, "all_languages": True}
    assert plan.object_stands_for({"kind": f["objects"][0]}) == "c"
    gen = Gen()
    fn.attach_objects(gen, [f], "m", [dict(row, stands_for={"array": "d", "all_languages": True})], "w")
    assert any("stands_for is" in p for p in gen.problems), gen.problems


def test_an_array_that_may_be_absent_stands_for_its_object_in_python_alone():
    # lane w823 (the merge of lane w805's "stands_for" with lane w813's "given"): an array a method takes of what the
    # object holds, but which the constructor need not be given, is no conversion written into a type
    row = {"name": "Tree", "doc": "A tree.", "signature": ["c", "*", "device"], "stands_for": {"array": "c"},
           "methods": [{"name": "joined", "function": "joined", "signature": ["d"]}]}
    f = function("joined", ["d", "c", "*", "device"], [array("d"), array("c", optional=True)],
                 [value("device", "str|None")], [("e", "F64")])
    gen = Gen()
    fn.attach_objects(gen, [f], "m", [row], "w")
    assert gen.problems == []
    record = f["objects"][0]
    assert record["stands_for"] == {"array": "c", "with": {}, "all_languages": False}
    assert plan.object_stands_for({"kind": record}) is None
    gen = Gen()
    fn.attach_objects(gen, [f], "m", [dict(row, stands_for={"array": "c", "all_languages": True})], "w")
    assert any("stands_for is" in p for p in gen.problems), gen.problems


def test_an_array_the_object_holds_goes_with_the_one_it_stands_for():
    # lane w1311: a control path is its coefficients where a function takes a path, and its knots go with them
    row = {"name": "Tree", "doc": "A tree.", "signature": ["c", "d", "*", "device"],
           "stands_for": {"array": "c", "with": {"kind": "cubic", "knots": {"held": "d"}}},
           "methods": [{"name": "joined", "function": "joined", "signature": ["x"]}]}
    f = function("joined", ["x", "c", "d", "*", "device"], [array("x"), array("c"), array("d")],
                 [value("device", "str|None")], [("e", "F64")])
    gen = Gen()
    fn.attach_objects(gen, [f], "m", [row], "w")
    assert gen.problems == []
    record = f["objects"][0]
    assert record["stands_for"] == {"array": "c", "with": {"kind": "cubic", "knots": {"held": "d"}}, "all_languages": False}
    assert plan.object_stands_for({"kind": record}) is None
    # (lane w1325: in every language, where the row says so)
    gen, everywhere = Gen(), dict(row["stands_for"], all_languages=True)
    del f["objects"]
    fn.attach_objects(gen, [f], "m", [dict(row, stands_for=everywhere)], "w")
    assert gen.problems == []
    assert f["objects"][0]["stands_for"] == everywhere
    for held in ({"held": "x"}, {"other": "d"}):  # (not held, and no such word)
        gen = Gen()
        fn.attach_objects(gen, [f], "m", [dict(row, stands_for={"array": "c", "with": {"knots": held}})], "w")
        assert any("stands_for is" in p for p in gen.problems), gen.problems


def test_what_a_method_returns_in_python():
    rows = copy.deepcopy(CHANGING)
    rows[0]["methods"][2]["returns"] = "self"
    problems, functions = attached(rows)
    assert problems == []
    assert [m["returns"] for m in plan.objects(functions)[0]["kind"]["methods"]] == [None, None, "self"]
    problems, _ = attached(changed(0, method=1, returns="self"))
    assert any("returns is an in_place method's" in p for p in problems), problems


def test_the_operators_in_python():
    text = "\n".join(python_template.object_operators_py(curve_joined()))
    assert "    def __mul__(self, other):\n        return self._operate(other, 'joined', 'scaled', {'c': 'd'})" in text
    assert "    def __rmul__(self, other):\n        return self._operate(other, None, 'scaled', {})" in text
    assert "    def __neg__(self):\n        return self.negated()" in text and "__sub__" not in text
    assert "    __array_ufunc__ = None" in text and "_given" not in text
    # (the array it is where a function takes one: the class's `_stands_for`, which `object_lines` writes for every object
    # that states one; every language's conversion reads the same record)
    curve = curve_joined()
    assert curve["kind"]["stands_for"] == {"array": "c", "with": {}, "all_languages": True}
    assert plan.object_stands_for(curve) == "c"


def test_the_operators_in_cpp():
    text = "\n".join(cpp_template.object_lines(curve_joined(), {}, {}))
    assert '    Curve operator*(const Curve &other) const { return joined(other.lent("c")); }' in text
    assert "    Curve operator*(const Input &value) const { return scaled(value); }" in text
    assert ("    friend Curve operator*(const Input &value, const Curve &object) { return object.scaled(value); }") in text
    assert "    Curve operator-() const { return negated(); }" in text
    assert '    operator Input() const { return lent("c"); }' in text


def test_the_operators_in_mojo():
    _, functions = joined()
    text = mojo_template.objects_text({"words": {}, "functions": functions})
    assert "    def __mul__(mut self, other: Self) raises -> Self:" in text
    assert '        var operand: List[String] = ["c"]\n' in text and '        var targets: List[String] = ["d"]\n' in text
    assert "        var own = other.held.lent(operand, targets)\n        var got = self.held.call_with(self._ids[1]" in text
    for dunder in ("__mul__", "__rmul__"):
        assert "    def %s(mut self, var other: FunctionArray) raises -> Self:" % dunder in text
    assert "    def __neg__(mut self) raises -> Self:" in text and "        return self.negated()" in text
    assert '    def given(self) raises -> FunctionArray:' in text and '        return self.held.array("c")' in text


def test_the_operators_in_lean():
    text = lean_template.objects_text(joined()[1], ["Functions.Part00"])
    assert "instance : HMul Curve Curve (IO Curve) where\n  hMul a b := a.joined (d := b.c)" in text
    assert "instance : HMul Curve NDArray (IO Curve) where\n  hMul a k := a.scaled k" in text
    assert "instance : Coe Curve NDArray := ⟨fun s => s.c⟩" in text and "HSub" not in text


def test_the_operators_in_rust():
    text = "\n".join(rust_template.object_operators_rs(curve_joined(), "Curve", "", "m"))
    assert "impl<'a> From<&'a Curve<'_>> for ArrayRef<'a> {" in text and '        object.0.given(c"c")' in text
    assert "impl<'a> std::ops::Mul<&'a Curve<'a>> for &'a Curve<'a> {" in text
    assert 'MethodCall::new(&M_CURVE_JOINED, &self.0).lend_held(&other.0, &[(c"c", c"d")]).call()' in text
    assert "impl<'a> std::ops::Mul<ArrayRef<'a>> for &'a Curve<'a> {" in text
    assert 'MethodCall::new(&M_CURVE_SCALED, &self.0).lend(c"factor", k).call()' in text
    assert "impl<'a> std::ops::Mul<&'a Curve<'a>> for ArrayRef<'a> {" in text
    assert 'MethodCall::new(&M_CURVE_SCALED, &other.0).lend(c"factor", self).call()' in text
    assert "impl<'a> std::ops::Neg for &'a Curve<'a> {" in text and "    fn neg(self) -> Self::Output {" in text


def test_the_operators_in_julia_and_r():
    rows = [curve_joined()]
    text = "\n".join(julia_template.object_operators_jl(rows))
    assert '    ("m.Curve", Symbol("*"), :object) => "joined",' in text
    assert '    ("m.Curve", Symbol("*"), :reflected) => "scaled",' in text
    assert '    ("m.Curve", Symbol("-"), :alone) => "negated",' in text
    assert '    "m.Curve" => ["c" => Symbol("d")],' in text and '    "m.Curve" => "c",' in text
    text = "\n".join(r_template.object_operators_r(rows))
    assert '"*" = list(object = "joined", reflected = "scaled", value = "scaled")' in text
    assert '"-" = list(alone = "negated")' in text and '.ml_object_given <- list("m.Curve" = "c")' in text


def test_the_array_an_object_is_in_go_and_matlab():
    curve = curve_joined()
    text = "\n".join(go_template.object_given_go(curve, "MCurve"))
    assert 'func (o MCurve) DType() DType { return o.heldFit.Array("c").DType() }' in text
    assert 'func (o MCurve) Shape() []int { return o.heldFit.Array("c").Shape() }' in text
    assert 'func (o MCurve) view() (arrayView, error) { return o.heldFit.Array("c").view() }' in text
    plain = plan.objects(attached()[1])[0]
    assert go_template.object_given_go(plain, "MCurve") == [] and python_template.object_operators_py(plain) == []
    assert "        row.given = 'c';" in matlab_template.object_data_file([(curve, None)])
    assert "        row.given = '';" in matlab_template.object_data_file([(plain, None)])


def test_the_mojo_points_and_the_def_that_answers_an_object():
    text = mojo_template.objects_text({"words": {}, "functions": more()})
    assert "from mojo_api.objects import HeldFit, Points\n" in text
    assert ("\ndef make(var x: FunctionArray, var y: FunctionArray, word: Optional[Value] = None, "
            "device: Optional[String] = None) raises -> Curve:\n") in text
    assert "\n    return Curve(wrapped=held^)\n" in text and "struct make" not in text and "\ndef fit(" not in text
    # (make's path is a constant of the package, the bodies' are the objects' own)
    assert "from mojo_api.functions_generated import FN_M_MAKE\n" in text and '\ncomptime _FN_M_NEAR = "m.near"\n' in text
    assert "    def __call__(mut self, var xi: Points, order: Optional[Int] = None) raises -> FunctionOutputs:" in text
    assert '        own.put_points("xi", xi^)' in text
    assert '        if own.lacks("order"):\n            own.put("order", named_int(1))' in text


def test_the_cpp_points_and_the_object_a_function_answers():
    functions = more()
    cpp_template.OBJECT_ANSWERS.clear()
    cpp_template.OBJECT_ANSWERS.update(plan.object_answers(functions))
    try:
        top, scopes, lines = {}, {}, []
        for o in plan.objects(functions):
            if not o["same_name"]:
                lines += cpp_template.object_lines(o, top, scopes)
    finally:
        cpp_template.OBJECT_ANSWERS.clear()
    text = "\n".join(lines)
    assert text.count("static Curve answered(const detail::ObjectRow &row, const detail::Pack &given, Outputs answer) {") == 1
    assert "    AnyArray operator()(const Points &xi, const Keywords &params = Keywords()) const {" in text
    assert ' for (const Input &item : xi) own.emplace_back("xi", item); ' in text
    assert '{{"order", Value(std::int64_t{1}), "", ""}}' in text


#: an object that is not called and whose methods change it or answer an object of another class, whose row comes after it
#: (a solver with step() and dense_output(), lanes w804 and w809), and that class
STEPPING = [
    {"name": "Stepper", "doc": "A stepper.", "signature": ["x", "y", "word", "*", "device"], "fit": "fit",
     "keeps": ["c", "rows", "k"],
     "methods": [{"name": "remake", "function": "fit", "signature": [], "answers": "Stepper", "in_place": True},
                 {"name": "slope", "function": "slope", "signature": ["order"], "answers": "Point"}]},
    {"name": "Point", "doc": "A point.", "signature": ["c", "rows", "k", "*", "device"],
     "methods": [{"name": "__call__", "function": "at", "signature": ["t", "order"]}]},
]


def test_an_object_that_is_not_called():
    problems, functions = attached(copy.deepcopy(STEPPING))
    assert problems == []
    assert [f["name"] for f in functions if f.get("objects")] == ["fit", "at"]  # (kept with its first method's function)
    stepper, point = plan.objects(functions)
    assert [m["name"] for m in stepper["kind"]["methods"]] == ["remake", "slope"]
    assert stepper["kind"]["methods"][1]["answers"] == "Point"
    assert point["fit"] is None and point["holds"] == ["c", "rows", "k", "device"]


def test_the_cpp_method_that_answers_another_class():
    _, functions = attached(copy.deepcopy(STEPPING))
    top, scopes, lines, later = {}, {}, [], []
    for o in plan.objects(functions):
        lines += cpp_template.object_lines(o, top, scopes, later)
    classes, behind = "\n".join(lines), "\n".join(later)
    assert "class Point;" in classes and classes.index("class Point;") < classes.index("class Stepper :")
    assert "    Point slope(const Keywords &params = Keywords()) const;" in classes
    assert "inline Point Stepper::slope(const Keywords &params) const {" in behind
    assert "        return Point::made_from(*this, method, table, Arrays{}, params);" in behind
    assert "    Stepper remake() const {" in classes and "operator()" not in classes[:classes.index("class Point :")]
    assert "    explicit Point(detail::Unmade) {}" in classes  # (never the constructor of no arguments)
    text = classes + "\n" + behind
    assert cpp_template.no_unused_parameters("objects", text) == text


def test_the_lean_method_that_answers_another_class():
    _, functions = attached(copy.deepcopy(STEPPING))
    text = lean_template.objects_text(functions, ["Functions.Part00"])
    assert text.index("structure Point where") < text.index("def Stepper.slope (s : Stepper)")
    assert ": IO Point := do\n" in text
    assert 'k := ← Held.number "m.slope" "k" answer, device := s.device }' in text
    assert "`Point.call` gives its values" in text and "`Stepper.call`" not in text


def test_the_mojo_method_that_answers_another_class():
    _, functions = attached(copy.deepcopy(STEPPING))
    text = mojo_template.objects_text({"words": {}, "functions": functions})
    point = text[text.index("struct Point(Movable):"):]
    assert "    def __init__(out self, *, var wrapped: HeldFit) raises:" in point
    assert ") raises -> Point:" in text and "        return Point(wrapped=made^)" in text
    # (a Point's calls send every array it holds: it does not get the stepper's own)
    assert '        var drops: List[String] = ["word", "x", "y"]\n' in text


def python_text(functions):
    return "\n".join(python_template.object_lines(functions, python_template.function_def_names(functions)))


def test_the_python_object_that_is_not_called():
    text = python_text(attached(copy.deepcopy(STEPPING))[1])
    stepper = text[text.index("class m_Stepper(_FittedObject):"):text.index("class m_Point(_FittedObject):")]
    assert "def __call__(" not in stepper and "    def remake(self):" in stepper
    assert "        self._change(('c', 'rows', 'k'), ('k',), ('c', 'rows', 'k'), _fit(" in stepper
    assert "        return self._like(m_Point, ('c', 'rows', 'k'), ('k',), ('c', 'rows', 'k'), _slope(" in stepper


def test_the_base_class_and_the_class_tests_of_an_object():
    """lane w1305: SciPy's sparray and spmatrix, isspmatrix and isspmatrix_<format>"""
    rows = changed(0, family="base", family_tests=["is_base", "is_curve"])
    rows[1].update(family="base", family_tests=["is_base"])
    problems, functions = attached(rows)
    assert problems == []
    text = python_text(functions)
    assert "FAMILIES = {\n    'm': {'base': ('Curve', 'Loop')},\n}" in text
    assert "FAMILY_TESTS = {\n    'm': {'is_base': ('Curve', 'Loop'), 'is_curve': ('Curve',)},\n}" in text
    # (lane w1332) R: an S3 class before the object's own, and a function; Julia: a value to ask `in`; MATLAB: a function. A Loop
    # makes a Curve, so every value of the family is one
    asks = plan.object_asks(functions)
    assert [(a["name"], a["base"], a["kinds"]) for a in asks] == [
        ("base", True, ["m.Curve"]), ("is_base", False, ["m.Curve"]), ("is_curve", False, ["m.Curve"])]
    text = "\n".join(r_template.object_asks_r(functions))
    assert '.ml_object_bases <- list("m.Curve" = c("base"))' in text
    assert 'm$is_base <- function(x) .ml_object_is(x, c("m.Curve"))' in text and "m$base <-" not in text
    assert 'const base = Mojolearn._ObjectFamily(String["m.Curve"])' in "\n".join(julia_template.object_ask_text(asks[0]))
    assert 'is_base(x) = x in Mojolearn._ObjectFamily(String["m.Curve"])' in "\n".join(julia_template.object_ask_text(asks[1]))
    assert "any(strcmp(x.ml_kind, {'m.Curve'}));" in matlab_template.object_ask_file(asks[1])
    for bad in ({"family": 1}, {"family": "at"}, {"family": "base", "family_tests": "is_base"}, {"family_tests": ["is_base"]}):
        assert any("family is the name of a base class" in p for p in attached(changed(0, **bad))[0]), bad


#: an object whose method answers further outputs beside it when asked (SciPy's Rotation.reduce(left, right, return_indices))
TURNS = [{"name": "Turn", "doc": "A turn.", "signature": ["quat", "*", "device"], "fit": "turn", "keeps": ["quat"], "methods": [
    {"name": "least", "function": "least", "signature": ["left", "right"], "answers": "Turn",
     "python_beside": {"param": "which", "outputs": {"left_best": "left", "right_best": "right"}}}]}]


def turns(rows):
    gen, functions = Gen(), [
        function("turn", ["quat", "*", "device"], [array("quat")], [value("device", "str|None")], [("quat", "F64")]),
        function("least", ["quat", "left", "right", "which", "*", "device"],
                 [array("quat"), array("left", optional=True), array("right", optional=True)],
                 [value("which", "bool", default=False), value("device", "str|None")],
                 [("quat", "F64"), ("left_best", "I64"), ("right_best", "I64")])]
    fn.attach_objects(gen, functions, "m", copy.deepcopy(rows), "w")
    for f in functions:
        only, arrays = f["_keyword_only"], {a["name"] for a in f["arrays"]}
        f["signature"] = [{"name": n, "keyword_only": only[n], "array": n in arrays}
                          for n in f["_schema_signature"] if n != "*"]
    return gen.problems, functions


def test_the_python_method_that_answers_more_beside_its_object():
    problems, functions = turns(TURNS)
    assert problems == []
    text = python_text(functions)
    assert "    def least(self, left=None, right=None, which=" in text
    assert ("        return self._beside(m_Turn, 'quat', _least(quat=self.quat, left=left, right=right, which=which, "
            "device=self.device), which, (left, right,))") in text
    # the other languages' method answers the object alone, and the function that answers the rest stays theirs
    assert "which" not in lean_template.objects_text(functions, ["Functions.Part00"]).split("def Turn.least", 1)[1].split(
        "\n\n", 1)[0]
    assert set(plan.method_bodies(functions)) == {"m.turn"}


@pytest.mark.parametrize("beside", [
    {"param": "which", "outputs": {"left_best": "left"}},  # (an output nobody is told of)
    {"param": "device_", "outputs": {"left_best": "left", "right_best": "right"}},  # (no argument of the function)
    {"param": "which", "outputs": {"left_best": "left", "right_best": "word"}},  # (no array of the method's)
])
def test_the_schema_s_check_refuses_another_python_beside(beside):
    rows = copy.deepcopy(TURNS)
    rows[0]["methods"][0]["python_beside"] = beside
    problems, _ = turns(rows)
    assert any("python_beside of least is" in p for p in problems), problems


#: lane w1232a (scipy.odr): a method that goes on from the last answer (ODR.restart), and an object that is ready (odr.unilinear)
WALKING = [dict(ROWS[0], methods=ROWS[0]["methods"] + [
               {"name": "walk", "function": "walk", "signature": ["order", "before"], "remembers": {"before": "work"}}]),
           {"name": "ready", "doc": "A curve that is ready.", "makes": "Curve", "ready": True, "signature": ["*", "device"],
            "fit": "started", "keeps": ["c", "rows", "k"], "defaults": [{"param": "word", "value": "around"}]}]


def walking(rows):
    gen, functions = Gen(), module() + [
        function("walk", ["c", "rows", "k", "order", "*", "before", "device"],
                 [array("c"), array("rows"), array("before", optional=True)],
                 [value("k", "int", required=True), value("order", "int", default=1), value("device", "str|None")],
                 [("y", "F64"), ("work", "F64")]),
        function("started", ["*", "device"], [], [value("device", "str|None")], [("c", "F64"), ("rows", "I64"), ("k", "I64")])]
    fn.attach_objects(gen, functions, "m", copy.deepcopy(rows), "w")
    for f in functions:
        only, arrays = f["_keyword_only"], {a["name"] for a in f["arrays"]}
        f["signature"] = [{"name": n, "keyword_only": only[n], "array": n in arrays}
                          for n in f["_schema_signature"] if n != "*"]
    return gen.problems, functions


@pytest.mark.parametrize("change, want", [
    (lambda rows: rows[0]["methods"][2].update(remembers={"nothing": "work"}), "method walk: remembers is"),
    (lambda rows: rows[0]["methods"][2].update(remembers={"before": "nothing"}), "method walk: remembers is"),
    (lambda rows: rows[0]["methods"][1].update(remembers={"before": "c"}), "method slope: remembers is"),  # (it answers one)
    (lambda rows: rows[1].update(ready=1), "ready is true"),
    (lambda rows: rows[1].update(signature=["x", "y", "*", "device"], fit="fit"), "ready is true"),  # (a fit that needs x)
    (lambda rows: rows[0].update(ready=True), "ready is true"),  # (a class of its own)
])
def test_the_schema_s_check_refuses_another_ready_or_remembers(change, want):
    rows = copy.deepcopy(WALKING)
    change(rows)
    problems, _ = walking(rows)
    assert any(want in p for p in problems), (want, problems)


def test_a_method_whose_reference_takes_star_args():
    """lane w1330: NumPyro's SVI.run(rng_key, num_steps, *args, stable_update=False)"""
    rows = copy.deepcopy(WALKING)
    rows[0]["methods"][2] = {"name": "walk", "function": "walk", "signature": ["before", "order"], "python_args": "before"}
    problems, functions = walking(rows)
    assert problems == []
    text = "\n".join(python_template.object_lines(functions, python_template.function_def_names(functions)))
    assert "    def walk(self, *before, order=_FD_F_m_walk[0]):" in text and "before=_one_behind_another(before)" in text
    rows[0]["methods"][2]["python_args"] = "order"  # (a value)
    assert any("method walk: python_args names" in p for p in walking(rows)[0])


def test_a_method_whose_several_arguments_go_by_name_too():
    def near(**keys):
        method = dict({"name": "__call__", "function": "near", "signature": ["xi"], "varargs": "xi"}, **keys)
        return MORE[:-1] + [dict(MORE[-1], methods=[method, MORE[-1]["methods"][1]])]
    functions = more(near(python_names="q"))
    text = "\n".join(python_template.object_lines(functions, python_template.function_def_names(functions)))
    assert "    def __call__(self, *xi, **named):" in text and "        xi = _by_place_or_name(xi, named, 'q')\n" in text
    for wrong in ({"python_names": "q0"}, {"python_names": "q", "signature": ["xi", "order"]}):
        more(near(**wrong), ["python_names is the letters"])


def test_a_method_that_goes_on_from_the_last_answer():
    problems, functions = walking(WALKING)
    assert problems == []
    curve = plan.objects(functions)[0]
    assert plan.object_remembers(curve) == ["before"] and curve["kind"]["methods"][2]["held"] == ["c", "rows", "k", "device"]
    text = "\n".join(python_template.object_lines(functions, python_template.function_def_names(functions)))
    assert "    output = None\n    before = None\n" in text
    # (order's default is its function's own default object, as every method's: a value that is it is not sent)
    assert "    def walk(self, order=_FD_F_m_walk[0], before=None):" in text and "self.before if before is None else before" in text
    assert "        return self._remember({'before': 'work'}, " in text
    # (every other language's method takes it)
    assert "self.walk" not in text and "before" in "\n".join(cpp_template.object_lines(curve, {}, {}))
    assert "before : Option NDArray := Option.none" in lean_template.objects_text(functions, ["Functions.Part00"])
    assert "var before: Optional[FunctionArray] = None" in mojo_template.objects_text({"words": {}, "functions": functions})


def test_an_object_that_is_ready():
    _, functions = walking(WALKING)
    ready = plan.objects(functions)[1]
    assert ready["ready"] is True
    text = "\n".join(python_template.object_lines(functions, python_template.function_def_names(functions)))
    assert text.count("    _ready = True\n") == 1 and "class m_ready(m_Curve):" in text
    text = "\n".join(julia_template.object_text(ready))
    assert 'const ready = Mojolearn._ReadyObject("m.ready")' in text and "_object_new" not in text
    text = "\n".join(r_template.objects_text(functions))
    assert '.ml_object_ready <- list(c("m", "ready"))' in text and "m$ready <- function(" in text
    assert ".ml_objects_ready(asNamespace(pkgname))" in (ROOT / "r/mojolearn/R/model.R").read_text(encoding="utf-8")


def test_the_python_object_that_is_ready_is_made_when_it_is_read():
    # (the runtime's own function, taken out of the file: the module needs the library)
    text = (ROOT / "python_capi/mojolearn_capi/_runtime.py").read_text(encoding="utf-8")
    node, = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "_ready_object"]
    names = {}
    exec(compile(ast.Module([node], []), "_runtime.py", "exec"), names)  # noqa: S102
    made = []

    class Model:
        def __init__(self):
            made.append(self)
            self._holds = ("model",)
            self.model = 7

    class unilinear(Model):
        pass
    one = names["_ready_object"](unilinear)
    assert made == [] and isinstance(one, Model)
    assert copy.copy(one).model == 7 and one.model == 7 and len(made) == 1
    with pytest.raises(AttributeError, match="nothing"):
        one.nothing
    with pytest.raises(AttributeError, match="nothing"):
        unilinear().nothing


#: a constructor whose first argument is a list of arrays, which Python takes by position (SciPy's Rbf(x, y, d))
SUMS = [{"name": "Sum", "doc": "A sum.", "varargs": "parts", "signature": ["parts", "word", "*", "device"],
         "methods": [{"name": "__call__", "function": "total", "signature": ["t"]}]}]


def sums(rows):
    gen, functions = Gen(), module() + [function(
        "total", ["parts", "t", "word", "*", "device"], [array("parts", list=True), array("t")],
        [value("word", "str|bool"), value("device", "str|None")], [("y", "F64")])]
    fn.attach_objects(gen, functions, "m", copy.deepcopy(rows), "w")
    for f in functions:
        only, arrays = f["_keyword_only"], {a["name"] for a in f["arrays"]}
        f["signature"] = [{"name": n, "keyword_only": only[n], "array": n in arrays}
                          for n in f["_schema_signature"] if n != "*"]
    return gen.problems, functions


def test_the_python_constructor_of_several_arrays():
    problems, functions = sums(SUMS)
    assert problems == []
    text = python_text(functions)
    assert "    def __init__(self, *parts, word=" in text and "parts, *," not in text
    assert "'parts': parts" in text and "parts=self.parts" in text


def test_the_schema_s_check_refuses_other_varargs():
    problems, _ = sums([dict(SUMS[0], varargs="word")])
    assert any("varargs names the constructor's first argument, a list of arrays" in p for p in problems), problems
    problems, _ = attached(changed(0, varargs="x"))  # (one array, not a list)
    assert any("varargs names the constructor's first argument, a list of arrays" in p for p in problems), problems


def test_the_python_constructor_without_checks_of_a_class_without_an_axis():
    text = python_text(attached(changed(0, statics=[{"name": "construct_fast"}]))[1])
    made = text[text.index("    def construct_fast(cls, x, y, word="):]
    assert "        m_Curve.__init__(made, x=x, y=y, word=word, device=device)\n        return made" in made
    assert "made.axis" not in text


def test_the_lean_points_and_the_def_that_answers_an_object():
    functions = more()
    text = lean_template.objects_text(functions, ["Functions.Part00"])
    assert ("\ndef make (x : NDArray) (y : NDArray) (word : Arg := .unset) (device : Arg := .unset) (kwargs : Kwargs := #[]) : "
            "IO Curve := do\n  let answer ← Runtime.function 4 \"m.make\"") in text
    # (a method's body is private to this file, under its number of the functions' table)
    assert "\nprivate def fit (x : NDArray)" in text and 'Runtime.function 3 "m.near"' in text and "\ndef near " not in text
    assert "def Near.call (s : Near) (xi : Points) (order : Arg := .unset) : IO Value :=" in text
    assert "(order := (Held.over order (.given (.int 1))))" in text
    parts = "".join(lean_template.function_parts(functions).values())
    assert not [n for n in ("fit", "at", "slope", "near", "make") if "def %s " % n in parts]
