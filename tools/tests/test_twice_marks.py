# SPDX-License-Identifier: Apache-2.0
"""tools/ops/twice_marks.py and the reading it asks (tools/ops/rule_readers.py `twice_read`): A MARK IS NEVER A GUESS. Each case plants
a formula, a law's row or a rule written with the kit, and asks that what is proven is marked and that what is not is left off with
its reason; then the tree's own kit and its first rows.

    python3 -m pytest -q tools/tests/test_twice_marks.py

The cases are independent, each with a package name of its own: pytest-xdist splits them (`-n auto`) when installed.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import rule_readers  # noqa: E402
import twice_marks  # noqa: E402

SPECIAL = """erf|z|1.1283791670955126*exp(-z*z)
gammaln|x|digamma(x)
digamma,psi|z|polygamma(1,z)
polygamma|n,x|-|polygamma(n+1,x)
log1p|x|1/(1+x)
xlogy|x,y|log(y)|where(eq(x,0),0,x/y)
entr|x|-log(x)-1
bad|x|nosuch(x)
half|v,z|-|0.5*exp(z)
"""


@pytest.fixture
def kept(monkeypatch):
    """The reader's kept answers of the paths and rows a case plants are dropped when it ends; the special table is SPECIAL."""
    own = (rule_readers.law_twice, rule_readers.twice_read, rule_readers.twice_rows)
    monkeypatch.setattr(rule_readers, "special_rows", lambda: rule_readers.lines_of(SPECIAL))
    yield monkeypatch
    for held in own:
        held.cache_clear()


def test_a_formula_is_proven_by_its_calls_and_a_differentiated_one_by_their_rows_too(kept):
    kept.setattr(rule_readers, "ruled", lambda: {"stats.plantedlaw.pdf": 1})
    reason = rule_readers.formula_reason
    assert reason("1.1283791670955126*exp(-z*z)", False) == "" and reason("where(eq(x,0),0,x/y)", False) == ""
    assert "nosuch" in reason("2*nosuch(x)", False)
    # a differentiated formula: lgamma's tangent is its row's digamma; log1p's row holds no call
    assert reason("xlogy(a-1,X)-X-lgamma(a)+log1p(X)", True) == ""
    # a function that has a rule, whose own derivative calls what has none: known where it is called, not where it is differentiated
    assert reason("bad(X)", False) == "" and "nosuch" in reason("bad(X)", True)
    # what an expression writes out itself, by the functions it is made of; a named form without nodes of its own is not judged
    assert reason("ld(X,c)/ldp(1,c)", False) == "" and reason("gent(a)", True) == ""
    assert "logkv" in reason("xlogy(p-1,X)-logkv(p,b)", False)
    # a law's function in a formula: called, it needs a rule; differentiated, it has no tangent
    assert reason("plantedlaw.pdf(X,n-1)", False) == "" and "no tangent" in reason("plantedlaw.pdf(X,n-1)", True)
    assert "otherlaw.pdf" in reason("otherlaw.pdf(X)", False)


LAWS = """plantedgamma|a-|xlogy(a-1,X)-X-lgamma(a)||a-1
plantednone|n--|none|
plantedfisk|c|log(c)+log1p(pow(X,c))|c*log(X)|c-1
plantedodd|c|nosuch(X)|
plantedratio|K,m--|:1/X&log(X)|r:nosuch(X)
"""
MASSES = """plantedmass|mu,n--|X*log(mu)-mu-lgamma(X+1)|
"""
FIRST = 2000000


def law_rule(line, form, mass=False):
    return FIRST + 8 * ((1000 if mass else 0) + line) + form


def test_a_law_is_read_through_its_row(kept):
    tables = {(rule_readers.LAWS[0], rule_readers.LAWS[1]): LAWS, (rule_readers.LAWS[0], rule_readers.LAWS[2]): MASSES,
              rule_readers.LAW_FIRST: FIRST}
    real = rule_readers.constant
    kept.setattr(rule_readers, "constant",
                 lambda module, name: tables[module, name] if (module, name) in tables else real(module, name))
    ruled = {"stats.plantedmoments": 8860, "stats.plantednone.pdf": 9000, "stats.plantedmass.logpmf": law_rule(0, 6, True),
             "stats.plantedmass.pmf": law_rule(0, 7, True)}
    for line, law in enumerate(("plantedgamma", "plantednone", "plantedfisk", "plantedodd", "plantedratio")):
        for form, method in enumerate(("logpdf", "pdf", "cdf", "sf", "logcdf", "logsf")):
            ruled.setdefault("stats.%s.%s" % (law, method), law_rule(line, form))
    del ruled["stats.plantednone.logpdf"]
    kept.setattr(rule_readers, "ruled", lambda: ruled)
    law = rule_readers.law_twice
    # a density: x, loc, scale and every shape that is not marked "--"
    assert law("stats.plantedgamma.logpdf") == (("x", "loc", "scale", "a"), "") == law("stats.plantedgamma.pdf")
    # a distribution function: the shapes without a mark alone, and the law's own density has to have a rule of the table
    assert law("stats.plantedgamma.cdf") == (("x", "loc", "scale"), "")
    assert law("stats.plantedfisk.logsf") == (("x", "loc", "scale", "c"), "")
    arguments, why = law("stats.plantednone.cdf")
    assert arguments == () and "another family" in why
    arguments, why = law("stats.plantednone.logcdf")
    assert arguments == () and "stats.plantednone.logpdf, which has no rule" in why
    # a row whose formula holds what has no rule: nothing in its density; in its distribution functions x, loc and scale, since their
    # backward CALLS the density and differentiates none of its formula, and the shape is left out with why
    arguments, why = law("stats.plantedodd.pdf")
    assert arguments == () and "nosuch" in why
    assert law("stats.plantedodd.cdf") == (("x", "loc", "scale"), "the row serves c and gives no distribution formula")
    arguments, why = law("stats.plantedratio.sf")
    assert arguments == ("x", "loc", "scale") and "nosuch" in why
    assert law("stats.plantedratio.logpdf") == (("x", "loc", "scale", "K"), "")
    # a mass: the parameters that are no whole number, and never k or loc
    assert law("stats.plantedmass.logpmf") == (("mu",), "") == law("stats.plantedmass.pmf")
    # a function of stats that no row of a law rules is not a law's
    assert law("stats.plantedmoments") is None
    assert rule_readers.twice_read("stats.plantedgamma.cdf") == (("x", "loc", "scale"), rule_readers.BY_LAW, "")
    assert rule_readers.twice_arguments("stats.plantedmoments") == ()


RULES = """from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark

comptime _SCATTER_ND = 117
comptime _COS = 62


def _helper(mut p: RuleProgram, v: Int) raises -> Int:
    var turned = p.transpose(v)
    return p.matmul(turned, v)


def _good(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var y = r.keep_answer()
    var g = r.gradient()
    var s = _helper(r.backward, y)
    var z = r.backward.call(String("m.f"), [s, g], rule_mark(String("a"), 0), r.backward.dims(g))
    var c = r.backward._unary(_COS, z)
    r.give(0, r.backward.mul(c, r.backward.sign(g)))
    return True


def _keeps(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var v = r.keep_output(1, call.out_shape.dims())
    r.give(0, v)
    return True


def _raw(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var g = r.gradient()
    var d = r.backward.node(_SCATTER_ND, [g], List[Int](), List[Float32](), call.out_shape)
    r.give(0, d)
    return True


def _calls_what_has_no_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var g = r.gradient()
    var d = r.backward.call(String("m.none"), [g], String(""), r.backward.dims(g))
    r.give(0, d)
    return True


def _calls_by_a_name_not_in_the_text(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var g = r.gradient()
    var d = r.backward.call(call.name, [g], String(""), r.backward.dims(g))
    r.give(0, d)
    return True


def _through_a_graph(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var a = RuleArgs(call.array_keys, call.array_inputs, 1)
    return True


def _stated(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg("x")
    var terms = s.formula(String("-p*log(p)"), [String("p")], [x])
    return s.p.scale(_typed[2](s.p, terms), Float32(2))


def _typed[K: Int](mut p: RuleProgram, v: Int) raises -> Int:
    return p.matmul(v, v)


def _typed_badly[K: Int](mut p: RuleProgram, v: Int) raises -> Int:
    return p.node(_SCATTER_ND, [v], List[Int](), List[Float32](), p.shapes[v])


def _states_through_a_bad_helper(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return _typed_badly[2](s.p, s.arg("x"))


def _states_a_sort(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return s.sorted(s.arg("x"))


def _states_a_formula_of_what_is_unknown(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return s.formula(String("nosuch(p)"), [String("p")], [s.arg("x")])


def _states_a_formula_made_up(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return s.formula(String("p") + call.name, [String("p")], [s.arg("x")])


def _states_another_output(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return s.p.mul(s.arg("x"), s.others[0])


def _states_a_call(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var y = s.call(String("m.f"), [String("a")], [s.arg("x")], [1])
    return s.special(String("log1p"), [y])


def _states_a_special_function_that_is_not_proven(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return s.special(String("bad"), [s.arg("x")])


def _hands_it_to_what_is_not_found(call: RuleCall, mut s: RuleStatement) raises -> Int:
    return nowhere(s, 1)


def _chooses_a_code(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var g = r.gradient()
    r.give(0, r.backward._unary(_COS if call.output == 0 else _SCATTER_ND, g))
    return True
"""


@pytest.fixture
def planted(tmp_path, kept):
    """The module of RULES, read in the tree's place under a package name of its own (the reader keeps what it has read by a module's
    name). The kit's own methods are read, and kept, before the tree is taken away."""
    assert rule_readers.program_methods()["matmul"] == "" and rule_readers.recorded("log")
    package = "planted_" + re.sub(r"\W", "_", tmp_path.name)
    kept.setattr(rule_readers, "SRC", tmp_path)
    kept.setattr(rule_readers, "ROOT", tmp_path)
    kept.setattr(rule_readers, "ruled", lambda: {"m.f": 700, "m.g": 701, "m.h": 702})
    (tmp_path / package).mkdir()
    (tmp_path / package / "rules.mojo").write_text(RULES)
    return package + ".rules"


def test_a_rule_of_the_kit_is_proven_by_its_text_and_by_what_it_calls(planted):
    reasons, read = rule_readers.kit_reading(planted, "_good")
    assert reasons == () and {"keep_answer", "gradient", "give", "transpose", "matmul", "call", "call m.f", "_unary", "mul", "sign",
                              "dims"} <= set(read)


@pytest.mark.parametrize("function, said", [
    ("_keeps", "keep_output"),
    ("_raw", "_SCATTER_ND (117)"),
    ("_calls_what_has_no_rule", "m.none, which has no rule"),
    ("_calls_by_a_name_not_in_the_text", "whose name is not in the text"),
    ("_through_a_graph", "RuleArgs"),
    ("_helper", "given no RuleBuild"),
    ("_absent", "has no function _absent"),
    # audit w1430: a rule written as its function's own formula, and three texts that were read as proven
    ("_states_through_a_bad_helper", "_SCATTER_ND (117)"),
    ("_states_a_sort", "sorted reads at places"),
    ("_states_a_formula_of_what_is_unknown", "nosuch"),
    ("_states_a_formula_made_up", "a formula whose text is not in the text"),
    ("_states_another_output", "reads another output of its node"),
    ("_states_a_call", "the rule of m.f is not proven"),
    ("_states_a_special_function_that_is_not_proven", "special.bad: nosuch"),
    ("_hands_it_to_what_is_not_found", "hands the rule's program to nowhere"),
    ("_chooses_a_code", "a node whose code is not a name"),
])
def test_what_is_not_proven_is_said(planted, function, said):
    reasons, _ = rule_readers.kit_reading(planted, function)
    assert reasons and said in " ".join(reasons)


def test_a_statement_is_proven_by_its_steps_and_by_the_rules_of_what_it_calls(planted, tmp_path):
    reasons, read = rule_readers.kit_reading(planted, "_stated")
    assert reasons == () and {"arg", "formula -p*log(p)", "scale", "matmul"} <= set(read)
    # the function it calls is linked to a rule that is proven: then the statement is too, and a rule read through itself is not
    table = tmp_path / rule_readers.TWICE_ROWS
    table.parent.mkdir(parents=True)
    table.write_text("m.f\ta\t%s:_good\tread\nm.g\tx\t%s:_states_a_call\tread\n" % ((planted,) * 2))
    rule_readers.twice_rows.cache_clear()
    rule_readers.twice_read.cache_clear()
    rule_readers.kit_reading.cache_clear()
    assert rule_readers.twice_read("m.g") == (("x",), rule_readers.BY_PROGRAM, "") and not rule_readers.READING
    rule_readers.READING.append("m.f")
    try:
        assert "read through itself" in rule_readers.inlined_reason("m.f")
    finally:
        rule_readers.READING.pop()
    assert rule_readers.arguments_from('f(a, [b, c], "x,y)", g(d)) + 1', 2) == ["a", "[b, c]", '"x,y)"', "g(d)"]


def test_a_row_is_a_link_and_the_mark_is_the_readings(planted, tmp_path):
    table = tmp_path / rule_readers.TWICE_ROWS
    table.parent.mkdir(parents=True)
    table.write_text("# a note\nm.f\ta,b\t%s:_good\tread\nm.g\tx\t%s:_keeps\tread\nm.lost\tx\t%s:_good\tread\n" % ((planted,) * 3))
    rule_readers.twice_rows.cache_clear()
    assert rule_readers.twice_read("m.f") == (("a", "b"), rule_readers.BY_PROGRAM, "")
    arguments, how, why = rule_readers.twice_read("m.g")
    assert arguments == () and how == rule_readers.BY_PROGRAM and "keep_output" in why
    # a rule that no row names, and a row whose path has no rule
    arguments, how, why = rule_readers.twice_read("m.h")
    assert arguments == () and how == rule_readers.BY_NOTHING and rule_readers.TWICE_ROWS in why
    assert rule_readers.twice_read("m.lost")[0] == () and "has no rule" in rule_readers.twice_read("m.lost")[2]
    assert rule_readers.twice_differentiable("m.f") and not rule_readers.twice_differentiable("m.g")
    # the tool: the rows that make no mark are named
    found = [twice_marks.judged(path) for path in ("m.f", "m.g", "m.h")]
    wrong = twice_marks.unmade(found)
    assert len(wrong) == 2 and wrong[0].startswith("m.g: ") and "keep_output" in wrong[0] and wrong[1].startswith("m.lost: ")
    assert twice_marks.proposed_of(planted) == [(planted + ":" + name, " ".join(rule_readers.kit_reading(planted, name)[1]))
                                                for name in ("_good", "_stated", "_states_a_call")]


FAMILY = """from autograd.function_rule_kit import RuleBuild, RuleCall

comptime _SCATTER_ND = 117
comptime _FIRST = 700


struct Planted:
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "m.f":
            return _FIRST
        if name == "m.g":
            return _FIRST + 1
        return _FIRST + 2 if name == "m.h" else -1

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == _FIRST + 2

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == _FIRST:
            return _by_name(call, r, False)
        return _by_name(call, r, True)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        var last = call.name.endswith(".h")
        if not last:
            return s.sorted(s.arg("x"))
        return s.exp(s.arg("x"))


def _by_name(call: RuleCall, mut r: RuleBuild, scattered: Bool) raises -> Bool:
    var g = r.gradient()
    if scattered:
        r.give(0, r.backward.node(_SCATTER_ND, [g], List[Int](), List[Float32](), call.out_shape))
    elif call.output == 1:
        r.give_zero(0)
    else:
        r.give(0, r.backward.scale(g, Float32(2)))
    return True


def rule_rows_planted(name: String):
    return rule_rows_of[Planted](name)
"""


def test_one_body_that_rules_several_functions_is_read_for_each_alone(planted, kept, tmp_path):
    package = planted.split(".")[0]
    (tmp_path / package / "family.mojo").write_text(FAMILY)
    module = package + ".family"
    kept.setattr(rule_readers, "all_rows", lambda: {"rule_rows_planted": module})
    kept.setattr(rule_readers, "function_units", lambda: {"m.f": "u", "m.g": "u", "m.h": "u"})
    read = rule_readers.path_reading
    read.cache_clear()
    try:
        reasons, steps, reached = read("m.f")
        assert reasons == () and "scale" in steps and "give_zero" in steps
        assert reached == (module + ":Planted.written", module + ":_by_name")
        assert "_SCATTER_ND (117)" in " ".join(read("m.g")[0])  # (the same body, by the flag its dispatch gives it)
        assert read("m.h") == ((), ("arg", "exp"), (module + ":Planted.state",))  # (`last` is the name's own, and true)
        assert "no family" in read("m.lost")[0][0]
        # a row of the table that names the shared body is proven for the one path and not for the other; the tool writes such rows
        table = tmp_path / rule_readers.TWICE_ROWS
        table.parent.mkdir(parents=True)
        table.write_text("m.f\ta\t%s:_by_name\tread\nm.g\ta\t%s:_by_name\tread\n" % (module, module))
        rule_readers.twice_rows.cache_clear()
        rule_readers.twice_read.cache_clear()
        assert rule_readers.twice_read("m.f")[0] == ("a",)
        assert rule_readers.twice_read("m.g")[0] == () and "_SCATTER_ND" in rule_readers.twice_read("m.g")[2]
        kept.setattr(rule_readers, "refusal_words", lambda path: ". Its rule serves a")
        assert twice_marks.row_of(("m.f", ["a", "b"]))[0].split("\t")[:3] == ["m.f", "a", module + ":_by_name"]
        row, why = twice_marks.row_of(("m.g", ["a", "b"]))
        assert row == "" and "_SCATTER_ND" in why
    finally:
        read.cache_clear()


def test_a_branch_is_dropped_only_where_the_name_or_the_rule_decides_it(planted):
    def left(text, **bound):
        lines = rule_readers.logical_lines(text)
        return [line for _, line in rule_readers.decided(lines, dict(bound), planted, "m.f")[0]]
    assert left('if rule == 3:\n    a()\nelif rule == 4:\n    b()\nelse:\n    c()\nd()', rule=4) == ["b()", "d()"]
    assert left('if n == 3:\n    a()\nelif rule == 4:\n    b()\nelse:\n    c()', rule=4) == ["if n == 3:", "a()", "elif rule == 4:", "b()"]
    assert left('if call.name == "m.f" and n > 1:\n    return a()\nb()') == ['if call.name == "m.f" and n > 1:', "return a()", "b()"]
    assert left('if call.name == "m.g" and n > 1:\n    return a()\nb()') == ["b()"]
    assert left('return a() if call.name.startswith("m.") else b()') == ["return a()"]
    # a name that changes, or that a call could write, decides nothing; a return inside a loop ends the loop alone
    assert left('var k = 1\nk += 1\nif k == 1:\n    a()')[-1] == "a()" and left('var k = 1\nf(k)\nif k == 2:\n    a()')[-1] == "a()"
    assert left('for i in range(n):\n    return a()\nb()') == ["for i in range(n):", "return a()", "b()"]
    # a part of the name, a name that is set again, and one that a branch sets: known in the order of the text
    assert left('var n = String(call.name[byte=2:])\nif n == "f":\n    a()\nelse:\n    b()')[1:] == ["a()"]
    assert left('var n = call.name.copy()\nvar m = String(n[byte=2:])\nn = m^\nif n == "m.f":\n    a()\nb()')[3:] == ["b()"]
    assert left('var k = 1\nif z:\n    k = 2\nif k == 1:\n    a()\nb()')[3:] == ["if k == 1:", "a()", "b()"]
    assert left('var k = 1\nif rule == 4:\n    k = 2\nif k == 1:\n    a()\nb()', rule=4) == ["var k = 1", "k = 2", "b()"]
    assert left('var k = 1\nfor i in range(3):\n    if k == 1:\n        a()\n    k = 2')[2] == "if k == 1:"
    # a call over two lines is one statement
    assert left('f(a,\n  b)\ng()') == ["f(a, b)", "g()"]


def test_a_tables_row_a_cut_text_and_a_structs_field_are_known(planted, tmp_path):
    known = rule_readers.worked_out
    assert known('rule_cut("a|b|c", ord("|"))[1]', {}, planted, None) == "b"
    assert known("call.name.byte_length()", {}, planted, "m.f") == 3 and known('call.name.rfind(".")', {}, planted, "m.f") == 1
    assert known("-2 < n", {"n": 1}, planted, None) is True
    # one of two whole numbers, and it is not known which: a comparison is known where both answer alike
    assert known("3 if z else 1", {}, planted, None) == (3, 1)
    assert known("k > 0", {"k": (3, 1)}, planted, None) is True and known("k > 1", {"k": (3, 1)}, planted, None) is None
    lines = rule_readers.logical_lines('var row = String("")\n_ = rule_row(T, call.name, row)\nif row.endswith("|two"):\n    a()\nelse:\n    b()')
    left = rule_readers.decided(lines, {"T": "m.g|one\nm.f,m.h|two"}, planted, "m.f")[0]
    assert [line for _, line in left][2:] == ["a()"]
    module = planted.split(".")[0] + ".held"
    (tmp_path / planted.split(".")[0] / "held.mojo").write_text(
        "struct Held:\n    var code: Int\n    var seen: Int\n\n    def __init__(out self, code: Int):\n        self.code = code\n        self.seen = 0\n"
        "        self.seen += 1\n\n    def moved(mut self):\n        self.code = 9\n")
    assert rule_readers.fields_made("s", "Held(2)", {}, module, None) == {"s.code": 2}
    assert rule_readers.fields_written([(0, "s.moved()")], module) == {"s.code"}


def test_every_text_that_the_statements_can_make_is_read_or_none(planted):
    def texts(argument, body):
        found = rule_readers.possible_texts(argument, body, {}, planted, "m.f")
        return found if found is None else set(found)
    assert texts("t", 'var t = String("a")\nt += "+b"\nt += "+c"') == {"a", "a+b", "a+c", "a+b+b", "a+b+c", "a+c+b", "a+c+c"}
    assert texts("t", 'var t = String("a") if z else String("b")') == {"a", "b"}
    assert texts("t", 'var t = String("a")\nt = String("-") + t') == {"a", "-a"}
    assert texts("t", 'var n = call.whole("n", 0)\nvar t = String("a*") + String(n)') == {"a*1"}
    assert texts("t", "var t = other") is None and texts("t", 'var t = String("a")\nt += other') is None
    # the items of a list that the text reads by a place: written out, or appended; None where it could be written otherwise
    of_list = 'var l: List[String] = [\n    String("a"),\n    String("b"),\n]'
    assert texts('String("x+") + l[k]', of_list) == {"x+a", "x+b"}
    appended = 'var l = List[String]()\nl.append(String("a"))\nif z:\n    l.append(String("b"))'
    assert texts("l[k]", appended) == {"a", "b"}
    for more in ("\nl[0] = other", "\nnowhere(l)", "\nl.append(other)"):
        assert texts("l[k]", appended + more) is None
    # too many to put three side by side: once alone where every part begins with a sign, else none
    many = "var l: List[String] = [%s]\nvar t = String(\"1\")\nfor k in range(9):\n    t += " % ", ".join('String("p%d")' % k for k in range(50))
    assert texts("t", many + 'String("+") + l[k]') == {"1"} | {"1+p%d" % k for k in range(50)}
    assert texts("t", many + "l[k]") is None


def test_an_operations_code_can_be_a_number_written_out(planted, tmp_path):
    module = planted.split(".")[0] + ".codes"
    (tmp_path / planted.split(".")[0] / "codes.mojo").write_text("".join(
        "def %s(call: RuleCall, mut s: RuleStatement) raises -> Int:\n    var x = s.arg(\"x\")\n"
        "    return s.p.node(%d, [x], [0], List[Float32](), s.p.shapes[x])\n\n\n" % one for one in (("_runs", 75), ("_scatters", 117))))
    assert rule_readers.kit_reading(module, "_runs")[0] == ()
    assert "117" in " ".join(rule_readers.kit_reading(module, "_scatters")[0])


@pytest.mark.parametrize("line", ["m.f\ta\tmodule:function","m.f\ta\tmodule\tread", "m.f\t\tmodule:function\tread",
                                  "m.f\ta\tm:f\tread\nm.f\ta\tm:f\tread"])
def test_a_line_that_is_no_row_is_refused(planted, tmp_path, line):
    table = tmp_path / rule_readers.TWICE_ROWS
    table.parent.mkdir(parents=True)
    table.write_text(line + "\n")
    rule_readers.twice_rows.cache_clear()
    with pytest.raises(rule_readers.Unread):
        rule_readers.twice_rows()


def test_the_counts_say_how_each_mark_was_read_and_why_the_others_have_none(kept):
    found = [("special.f", ("x",), "table", ""),
             ("stats.l.pdf", ("x", "loc"), "law", "the row serves c and gives no distribution formula"),
             ("linalg.g", ("a",), "program", ""),
             ("linalg.h", (), "", "its rule is written as a program that no row of T names"),
             ("linalg.k", (), "program", "m.f keeps a value that is no input and not the answer (keep_output)")]
    lines = twice_marks.counts(found)
    assert lines[0] == "twice_marks: 5 functions with a rule; 3 marked (1 law, 1 program, 1 table); 2 not"
    assert lines[1] == "  marked, by domain: linalg 1, special 1, stats 1"
    assert len(lines) == 4 and all(line.startswith("  not marked, 1: ") for line in lines[2:])

    def lost(path):
        raise rule_readers.Unread("a family's text does not run")
    kept.setattr(rule_readers, "twice_read", lost)
    assert twice_marks.judged("m.f") == ("m.f", (), twice_marks.UNREAD, "a family's text does not run")


def test_the_kit_of_the_tree_and_its_first_rows():
    methods = rule_readers.program_methods()
    # every operation the kit's methods write today is one the recorded backward differentiates; the methods that take a code, and a
    # call of the library, are judged where they are used
    assert not {name: why for name, why in methods.items() if why}
    assert {"matmul", "flip", "pattern", "pad", "power", "output", "pair_matmul"} <= set(methods)
    assert not set(rule_readers.RAW_METHODS) & set(methods) and "call" not in methods
    rows = rule_readers.twice_rows()
    assert "linalg.inv" in rows and rows["linalg.solve"][0] == ("a", "b")
    for path, (arguments, module, function) in rows.items():
        function = function.removesuffix(rule_readers.WITH_OUTPUTS)
        struct, _, method = function.rpartition(".")  # (a family whose rule is written in its own `written` or `state`)
        assert arguments and (method in rule_readers.struct_text(module, struct) if struct else
                              function in rule_readers.defs_of(module)), path
    # every row of the tree makes its mark (what --check asks), and a rule that holds on a surface alone has none
    assert twice_marks.unmade([twice_marks.judged(path) for path in sorted(rows)]) == []
    assert not {"spatial.geometric_slerp", "spatial.transform.rotation_from_matrix", "signal.remez", "special.voigt_profile",
                "logistic_inference"} & set(rows)
    # the likelihoods are read off the laws' tables; a density is the other reading's
    assert set(rule_readers.law_statement_twice("stats.norm.nnlf")[0]) == {"x", "theta"}
    assert rule_readers.law_statement_twice("stats.norm.pdf") is None
    # a rule that keeps its answer and writes products alone; and one that keeps another output, which the reading does not follow
    assert rule_readers.kit_reading("decomposition.rules_linalg", "_inv")[0] == ()
    assert any("keep_output" in why for why in rule_readers.kit_reading("decomposition.rules_linalg", "_eigh")[0])
