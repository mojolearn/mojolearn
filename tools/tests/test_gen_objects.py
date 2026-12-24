# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OBJECTS THAT HOLD A FIT (lane w779; a functions file's "objects": tools/ops/gen_function_schema.py `attach_objects`),
over a small module of three functions: what the schema's check takes and refuses, what adapter_templates/plan.py
`objects` hands to every language, and what the templates whose classes are written out make of it. That a made object's
call is its function's call is each adapter's own forms test."""
import copy
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))
from adapter_templates import cpp_template, lean_template, mojo_template, plan, python_template  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_objects", OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fn = _load("gen_function_schema")


class Gen:
    """The two names of gen_member_schema.py that `attach_objects` calls."""

    def __init__(self):
        self.problems = []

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


def test_an_object_that_is_not_called_and_stands_for_its_array():
    rows = changed(0, stands_for={"array": "c", "with": {"flag": True}})[:1]
    rows[0]["methods"] = [dict(rows[0]["methods"][0], name="value"), dict(rows[0]["methods"][1], operators=["__neg__"])]
    problems, functions = attached(rows)
    assert problems == []
    curve, = [r for f in functions for r in f.get("objects") or []]
    assert [f["name"] for f in functions if f.get("objects")] == ["at"]  # (with its first method's function)
    assert curve["stands_for"] == {"array": "c", "with": {"flag": True}}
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
    {"name": "fit", "makes": "Curve", "fit": "fit", "keeps": ["c", "rows", "k"], "defaults": [{"param": "word", "value": True}],
     "doc": "A curve made by its function."},
    {"name": "Near", "doc": "The nearest value.", "signature": ["x", "y", "*", "device"],
     "methods": [{"name": "__call__", "function": "near", "signature": ["xi", "order"], "varargs": "xi"},
                 {"name": "slope", "function": "near", "signature": ["xi", "order"], "sets": [{"param": "order", "value": 1}]}]},
]


def more():
    """`attached` with a fourth function, near(x, y, xi, order), and the rows MORE."""
    gen, functions = Gen(), module() + [function(
        "near", ["x", "y", "xi", "order", "*", "device"], [array("x"), array("y"), array("xi", list=True, or_array=True)],
        [value("order", "int", default=0), value("device", "str|None")], [("y", "F64")])]
    functions[3]["lean_signature"][2] = ("array", "xi", "points", functions[3]["arrays"][2])
    fn.attach_objects(gen, functions, "m", copy.deepcopy(MORE), "w")
    assert gen.problems == []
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
    assert {path: o["makes"] for path, o in plan.object_answers(functions).items()} == {"m.fit": "Curve"}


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
    assert "        made.become(method, table, Arrays{}, params);" in text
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


def test_the_mojo_points_and_the_def_that_answers_an_object():
    text = mojo_template.objects_text({"words": {}, "functions": more()})
    assert "from mojo_api.objects import HeldFit, Points\n" in text
    assert ("\ndef fit(var x: FunctionArray, var y: FunctionArray, word: Optional[Value] = None, "
            "device: Optional[String] = None) raises -> Curve:\n") in text
    assert "\n    return Curve(wrapped=held^)\n" in text and "struct fit" not in text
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
    assert '        for (const Input &item : xi) own.emplace_back("xi", item);' in text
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
    return "\n".join(python_template.object_lines(functions, {f["path"]: f["name"] for f in functions}))


def test_the_python_object_that_is_not_called():
    text = python_text(attached(copy.deepcopy(STEPPING))[1])
    stepper = text[text.index("class m_Stepper(_FittedObject):"):text.index("class m_Point(_FittedObject):")]
    assert "def __call__(" not in stepper and "    def remake(self):" in stepper
    assert "        self._change(('c', 'rows', 'k'), ('k',), ('c', 'rows', 'k'), fit(" in stepper
    assert "        return self._like(m_Point, ('c', 'rows', 'k'), ('k',), ('c', 'rows', 'k'), slope(" in stepper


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
    assert ("def fit (x : NDArray) (y : NDArray) (word : Arg := .unset) (device : Arg := .unset) (kwargs : Kwargs := #[]) : "
            "IO Curve := do\n  let answer ← Runtime.function 0 \"m.fit\"") in text
    assert "def Near.call (s : Near) (xi : Points) (order : Arg := .unset) : IO Value :=" in text
    assert "(order := (Held.over order (.given (.int 1))))" in text
    assert "def fit " not in "".join(lean_template.function_parts(functions).values())
