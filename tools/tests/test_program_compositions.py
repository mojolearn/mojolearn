# SPDX-License-Identifier: Apache-2.0
"""tools/ops/program_compositions.py and tools/ops/verify_inherited.py (lane w1473): the draw is the same every time and leaves no pair of classes and no
operation out; a value by hand; the facts of a graph; a mark that is not what its writer's sources say is refused; which tests of a marked function
follow from others, and what an admission asks for in their place. Nothing of the library runs.

    python3 -m pytest -q tools/tests/test_program_compositions.py

The cases are independent: pytest-xdist splits them (`-n auto`) when installed.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import core_verify_admit as A  # noqa: E402
import core_verify_merge as M  # noqa: E402
import program_compositions as P  # noqa: E402
import release_changed as R  # noqa: E402
import verify_inherited as V  # noqa: E402
from release_tool import ledger as L  # noqa: E402


@pytest.fixture(autouse=True)
def the_switch_is_off(monkeypatch):
    monkeypatch.delenv("CORE_INHERIT", raising=False)


@pytest.fixture(scope="module")
def written():
    return P.tests(SRC)


def test_the_draw_is_one_draw():
    assert [P.Draw("a").unit() for _ in range(2)][0] == P.Draw("a").unit() != P.Draw("b").unit()
    a, b = P.whole_set(P.point_programs), P.whole_set(P.point_programs)
    assert [(n, p.nodes, [h.v for h in p.held]) for n, p, _, _ in a] == [(n, p.nodes, [h.v for h in p.held]) for n, p, _, _ in b]


def test_another_process_with_another_hash_order_writes_the_same_tests(written):
    said = "import sys, json, hashlib; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import program_compositions as P; " \
           "print(hashlib.sha256(json.dumps(P.tests(Path(sys.argv[2]))).encode()).hexdigest())"
    one = subprocess.run([sys.executable, "-c", said, str(ROOT / "tools" / "ops"), str(SRC)], env=dict(os.environ, PYTHONHASHSEED="7"),
                         capture_output=True, text=True, check=True).stdout.strip()
    assert one == hashlib.sha256(json.dumps(written).encode()).hexdigest()


def test_the_functions_are_the_mathematical_ones():
    for name, xs in (("exp", (-699.0, -30.0, -0.3, 0.0, 1.0, 7.9, 29.0)), ("log", (2e-3, 0.5, 0.7072, 1.0, 1.5, 2e4)), ("sin", (-29.9, -1.6, 0.0, 0.8, 3.1, 29.0)),
                     ("cos", (-29.9, -1.6, 0.0, 0.8, 3.1, 29.0)), ("tanh", (-9.0, -0.3, 0.0099, 0.0101, 1e-6, 2.0, 40.0)), ("erf", (-7.0, -5.9, -0.5, 0.0, 1e-5, 2.2, 3.9))):
        for x in xs:
            assert getattr(P, name)(x) == pytest.approx(getattr(math, name)(x), rel=1e-13, abs=1e-15), (name, x)
    for name, like, xs in (("arctan", math.atan, (-40.0, -1.0, -0.3, 0.0, 1e-3, 0.9, 1.1)), ("arcsin", math.asin, (-0.97, -0.5, 0.0, 0.2, 0.979)), ("tan", math.tan, (-1.29, 0.0, 0.5, 1.2))):
        for x in xs:
            assert getattr(P, name)(x) == pytest.approx(like(x), rel=1e-13, abs=1e-15), (name, x)
    assert P.power(1.7, -1.5) == pytest.approx(1.7 ** -1.5, rel=1e-14) and P.power(9.0, 0.5) == pytest.approx(3.0, rel=1e-14)
    assert [P.up(x) for x in (0.00123, 0.25, 99.1)] == [0.0013, 0.25, 100.0]
    # (nothing of the tool asks the C library for one of them)
    assert not re.search(r"math\.(exp|log|sin|cos|tanh|erf|pow|log10|log1p|expm1)\b", (ROOT / "tools/ops/program_compositions.py").read_text(encoding="utf-8"))


def test_a_set_that_is_late_is_not_taken():
    used = P.Used()
    assert used.on_time(P.STEPS, 0, 12) and not used.on_time(P.STEPS, 1, 12) and not used.on_time(P.STEPS, 11, 12)
    used.ops = dict.fromkeys((op for ops in P.CLASSES.values() for op in ops), 1)
    used.pairs = {(a, b): 1 for a in P.STEPS for b in P.STEPS}
    assert used.lacks(P.STEPS) == [] and used.on_time(P.STEPS, 11, 12)
    del used.pairs["solver", "indexing"]
    assert used.lacks(P.STEPS) == ["indexing behind solver"] and not used.on_time(P.STEPS, 11, 12)


def test_the_order_of_a_sum_shows_where_its_arms_look(written):
    lanes = {x["lane"]: x for x in written[0]}
    for name, op in (("identity.composed.primitive-sum", "SUM"), ("identity.composed.primitive-mean", "MEAN")):
        numbers = lanes[name]["calls"][-1]["arrays"][0]["data"]
        assert len(numbers) == 67 and P.order_shows(op, [P.single(x) for x in numbers])
    assert P.added([1.0] * 130) == 130.0 and not P.order_shows("SUM", [1.0] * 130)
    tests_of = {name: tests for name, _, _, tests, _ in written[1]}
    assert tests_of["composed-reduction-gpu"] == tests_of["composed-reduction-cpu"] == ["identity.composed.primitive-sum", "identity.composed.primitive-mean"]
    # (the one kernel that every GPU of an `identical` build adds a row's blocks with)
    assert "autograd/fold_kernels.mojo" in (SRC / "autograd/sabotage/w1473_fold_descends_gpu.patch").read_text(encoding="utf-8")


def test_the_reports_words_are_of_the_passes_it_lists():
    """Program.validate lists the operations of the passes it runs alone; the others' rows say "unknown" (check_fusion)."""
    text = (SRC / "autograd/program_validate.mojo").read_text(encoding="utf-8")
    body = text[text.index("def check_fusion("):text.index("def _kept_nodes(")]
    assert {"_views", "_hoist_word_maps", "_duplicates", "_fuse_chains"} == set(re.findall(r"^ +(_views|_hoist_word_maps|_duplicates|_fuse_\w+|_fold_\w+)\(", body, re.M))
    assert set(P.UNLISTED) == {"number_fold", "linear_fusion"} and P.worked_on("number_fold").endswith("\"unknown\",\n      \"on_with_optimize\": true")
    assert P.worked_on("linear_fusion") != P.worked_on("broadcast_map_hoist").replace("broadcast_map_hoist", "linear_fusion")


def test_a_gradient_of_every_class_is_stated_by_hand(written):
    """The stated gradients against differences of the value, which the hand did not use."""
    held = {x["lane"]: x for x in written[0] if ".gradient-" in x["lane"]}
    assert set(held) == {"identity.composed.gradient-" + word for word in P.STEPS}
    for x in held.values():
        runs = [c for c in x["calls"] if c.get("method") == "run"]
        assert len(runs) == 2 and runs[0]["expect"] == runs[1]["expect"] and x["expect_source"].startswith("By hand.")
    x = P.Value(1, 2, [1.0, 0.5])
    p = P.Program(1, 2)
    v = p.put("MATMUL", [p.put("MATMUL", ["x", p.hold(2, 3, [1, 2, 3, 4, 5, 6])]), p.hold(3, 1, [1, 2, -1])])
    p.put("MUL", [v, v])
    assert P.pulled(p, x, P.Value(1, 1, [1.0])).v == pytest.approx(held["identity.composed.gradient-linear-algebra"]["calls"][-1]["expect"][0]["values"], rel=1e-5)


def test_the_tests_cover_every_pair_and_every_operation(written):
    lanes, arms = written
    names = [x["lane"] for x in lanes]
    codes = P.lowered_codes(SRC)
    late = set(P.WRITTEN) & set(codes.values())
    every = [op for ops in P.CLASSES.values() for op in ops] + sorted(late)
    assert len(set(names)) == len(names) == len(every) + len(P.STEPS) + 4 * P.SESSION_PROGRAMS + 2 * P.POINT_PROGRAMS + 2 * (len(P.PASSES) + 2) + 2 + (
        3 * P.CHAINS if late else 0) == (138 if late else 127)
    covered = P.Cover(lanes, codes)
    assert covered.own == set(every)
    assert covered.depth >= P.DEPTH and covered.passes == set(P.PASSES)
    assert covered.pairs >= {(a, b) for a in P.STEPS for b in P.STEPS}
    assert covered.ops >= {op for ops in P.CLASSES.values() for op in ops}
    for x in lanes:
        assert sum(1 for c in x["calls"] if c.get("tamper")) == 1, x["lane"]
        if "same_as" in x:
            assert x["same_as"] in names
        made = [c["as"] for c in x["calls"] if "as" in c] + [n for c in x["calls"] for n in c.get("also") or {}]
        assert len(made) == len(set(made)), x["lane"]
    for name, patch, column, tests, why in arms:
        assert (SRC / patch).is_file() and column in ("cpu", "gpu", "cpu+gpu") and tests and why and set(tests) <= set(names), name
    assert json.loads(json.dumps(lanes)) == lanes


def test_a_program_by_hand():
    p = P.Program(1, 3)
    v = p.put("SCALE", ["x"], factor=2.0)
    v = p.put("SUB", [v, p.hold(1, 1, [1.0])])
    p.put("MEAN", [v], axis=1)
    x = P.Value(1, 3, [1.0, 2.0, 6.0])
    assert [one.v for one in p.values(x)] == [[2.0, 4.0, 12.0], [1.0, 3.0, 11.0], [5.0]]
    assert P.facts(p.graph()) == ({"SCALE", "SUB", "MEAN"}, {("elementwise", "elementwise"), ("elementwise", "reduction")}, 3)
    a = P.Value(2, 2, [4.0, 1.0, 1.0, 3.0])
    assert P.solved(a, P.Value(2, 1, [6.0, 7.0])) == pytest.approx([1.0, 2.0])
    # (1e-40 is read as 0 by float32's kernels, and is a number of float64)
    small = P.Program(1, 1)
    small.put("SCALE", ["x"], factor=1e-40)
    assert small.values(P.Value(1, 1, [1.0]))[0].v == [0.0] and small.values(P.Value(1, 1, [1.0]), P.WIDE)[0].v == [1e-40]


#: u as a column, its second row, the sine of it, in a line
WORDS = [1, 1, 1, 2, 0, 4, 14, 1, 0, 2, 2, 1, 0, 40, 1, 1, 6, 0, 0, 2, 1, 1, 1, 0, 61, 1, 2, 0, 0, 33, 1, 3, 2, 0, 1, 0, 1, 4, 1, 1]


def test_a_records_graph():
    codes = P.lowered_codes(SRC)
    graph = P.record_graph(WORDS, codes)
    assert graph == [("RESHAPE", []), ("NARROW", [0]), ("SIN", [1]), ("RESHAPE", [2])]
    assert P.facts(graph)[2] == 4
    with pytest.raises(P.Refused, match="end early"):
        P.record_graph(WORDS[:12], codes)
    with pytest.raises(P.Refused, match="calls the library"):
        P.record_graph([1, 1, 1, 2, 0, 1, 310, 1, 0, 0, 0, 1, 1, 1, 2], codes)
    with pytest.raises(P.Refused, match="does not take"):
        P.record_graph([1, 1, 1, 2, 0, 1, 7777, 1, 0, 0, 0, 1, 1, 1, 2], codes)


def marks():
    out = {}
    for name, module in (("pde_lines", "pde"), ("integrate_equations", "integrate")):
        for f in json.loads((SRC / "core" / "schema" / "functions" / (name + ".json")).read_text(encoding="utf-8"))["functions"]:
            if "composed" in f:
                out["%s.%s" % (module, f["name"])] = f
    return out


def test_the_two_marks_are_what_their_writers_say_and_others_are_refused():
    held = marks()
    assert set(held) == {"pde.method_of_lines", "integrate.system_program"}
    for f in held.values():
        P.check_mark(SRC, f["composed"])
    good = held["pde.method_of_lines"]["composed"]
    for wrong, said in ((dict(good, classes=["elementwise"]), "the classes"), (dict(good, passes=good["passes"][1:]), "the passes"),
                        (dict(good, writer=["mol/no_such.mojo"]), "is not there"), (dict(good, depth=3), "is {"), (True, "is {")):
        with pytest.raises(P.Refused, match=said):
            P.check_mark(SRC, wrong)
    # a writer that the mark leaves out is found beside the one it names
    with pytest.raises(P.Refused, match="equations/compiled.mojo makes a program's record"):
        P.check_mark(SRC, dict(held["integrate.system_program"]["composed"], writer=["equations/expr.mojo"]))
    assert P.takes_a_program(held["pde.method_of_lines"]) and not P.takes_a_program(held["integrate.system_program"])


def tree_with_more(tmp_path):
    """A source tree whose point evaluator has the comparison, the choice and the five functions, as lane w1474 writes them."""
    for name in (P.LOWERING, P.OPTIMIZER, P.ELEMENTARY):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / P.OPTIMIZER).write_text((SRC / P.OPTIMIZER).read_text(encoding="utf-8"), encoding="utf-8")
    language, end, rest = (SRC / P.LOWERING).read_text(encoding="utf-8").partition(P.LANGUAGE_ENDS)
    more = "".join("comptime _OPS_%s = %d\n" % pair for pair in (("WHERE", 68), ("COMPARE", 69)) if "_OPS_%s = " % pair[0] not in language)
    (tmp_path / P.LOWERING).write_text("%s\n%s# %s%s" % (language, more, end, rest), encoding="utf-8")
    (tmp_path / P.ELEMENTARY).write_text("".join("comptime EW_%s = %d\n" % pair for pair in (
        ("LOG1P", 0), ("EXPM1", 1), ("ARCTAN", 2), ("ARCSIN", 3), ("TAN", 4), ("COUNT", 5), ("CODE", 320))), encoding="utf-8")
    return tmp_path


def test_the_language_is_read_to_its_end_and_no_further(tmp_path):
    here = P.lowered_codes(SRC)
    assert not {"SOFTMAX", "LINEAR", "GELU", "CLIP"} & set(here.values()) and here[14] == here[33] == "RESHAPE" and here[2] == "ADD"
    more = P.lowered_codes(tree_with_more(tmp_path))
    assert set(here.items()) <= set(more.items()) and more[68] == "WHERE" and more[69] == "COMPARE"
    assert [more[k] for k in range(320, 325)] == list(P.WRITTEN)
    lower = tmp_path / P.LOWERING
    text = lower.read_text(encoding="utf-8")
    lower.write_text("comptime _OPS_NOBODYS = 999\n" + text, encoding="utf-8")
    with pytest.raises(P.Refused, match="takes NOBODYS, which no class"):
        P.lowered_codes(tmp_path)
    lower.write_text(text.replace("comptime _OPS_ERF = 48\n", ""), encoding="utf-8")
    with pytest.raises(P.Refused, match="no longer takes ERF"):
        P.lowered_codes(tmp_path)
    lower.write_text(text.replace(P.LANGUAGE_ENDS, "another line"), encoding="utf-8")
    with pytest.raises(P.Refused, match="where its language ends"):
        P.lowered_codes(tmp_path)


def test_new_operations_are_drawn_and_covered_like_the_others(tmp_path, written):
    """In a tree that has them: the point evaluator's programs hold the comparison and the choice, and the equations' the five functions."""
    src = tree_with_more(tmp_path)
    codes = P.lowered_codes(src)
    lanes, _ = P.tests(src)
    names = {x["lane"] for x in lanes}
    assert len(lanes) == len(names) == 138
    assert json.dumps(P.tests(src)[0]) == json.dumps(lanes)
    point = P.whole_set(P.point_programs)
    assert set(P.LATER) <= {op for _, program, _, _ in point for op, _, _ in program.nodes}
    with pytest.raises(P.Refused, match="hold COMPARE, WHERE, which it does not take"):
        P.complete(point, P.POINT_STEPS, "the point evaluator", P.LATER)
    covered = P.Cover(lanes, codes)
    assert set(P.WRITTEN) | set(P.LATER) <= covered.own & covered.ops and covered.depth >= P.DEPTH
    chains = [x for x in lanes if ".equation-" in x["lane"]]
    assert len(chains) == 3 * P.CHAINS
    for x in chains:
        graph = P.record_graph(next(P.stated_words(c) for c in x["calls"] if P.stated_words(c)), codes)
        ops, _, depth = P.facts(graph)
        assert depth == P.DEPTH and set(P.WRITTEN) <= ops and [reads for _, reads in graph] == [[]] + [[k] for k in range(len(graph) - 1)]
    # a program of an equation with one of them is covered; without these tests it is not
    words = P.equation_words(["LOG1P", "TANH"], P.raw_codes(src))
    mark = {"integrate.system_program": {"writer": ["x"], "classes": ["elementwise", "indexing"], "passes": ["x"]}}
    one = lane([{"function": "integrate.system_program", "expect": [{"name": "int_words", "values": words}]}, {"on": "$p", "method": "run"}])
    assert P.inherited(one, mark, covered, codes, {})[1] == ""
    assert "the operation LOG1P" in P.inherited(one, mark, P.Cover(written[0], codes), codes, {})[1] or "LOG1P" in P.lowered_codes(SRC).values()
    # the composition tests call a marked function too, and none of them is ever left out
    for x in chains:
        assert P.inherited(x, mark, covered, codes, {})[1]


def test_the_words_of_an_equations_program():
    """By hand: "D(x) == tanh(log1p(x))" of (t, x): x as a column, log1p 320 of it, tanh 8 of that, a line of it."""
    raw = {"RESHAPE": 14, "RESHAPE_N": 33, "LOG1P": 320, "TANH": 8}
    assert P.equation_words(["LOG1P", "TANH"], raw) == [3, 2, 1, 1, 1, 1, 0, 0, 0, 4, 14, 1, 1, 2, 1, 1, 0, 320, 1, 2, 0, 0, 8, 1, 3, 0, 0, 33, 1, 4, 2, 0, 1, 0,
                                                        1, 5, 1, 1]
    assert P.equation_words(["TANH"], raw) == [1, 2, 1, 1, 1, 1, 0, 3, 14, 1, 1, 2, 1, 1, 0, 8, 1, 2, 0, 0, 33, 1, 3, 2, 0, 1, 0, 1, 4, 1, 1]


def test_a_comparison_is_taken_only_where_no_rounding_turns_it():
    x, y = P.Value(1, 3, [1.0, 2.0, 3.0], 1e-3), P.Value(1, 1, [2.5])
    assert P.applied("COMPARE", {"kind": 2}, [x, y], P.UNIT).v == [1.0, 1.0, 0.0]
    assert P.applied("COMPARE", {"kind": 1}, [x, y], P.UNIT).v == [0.0, 0.0, 1.0]
    assert P.applied("COMPARE", {"kind": 3}, [x, P.Value(1, 1, [2.0005])], P.UNIT) is None
    chosen = P.applied("WHERE", {}, [P.Value(1, 3, [1.0, 0.0, 1.0]), x, P.Value(2, 1, [7.0, 9.0])], P.UNIT)
    assert (chosen.rows, chosen.cols, chosen.v) == (2, 3, [1.0, 7.0, 3.0, 1.0, 9.0, 3.0])
    assert all(P.COMPARED[k][1](p, q) != P.COMPARED[P.CONTRARY[k]][1](p, q) for k in range(6) for p, q in ((1, 2), (2, 2), (3, 2)))


CONVERT = '''comptime SCALE: StaticString = """
arrays x
numbers a b
# what a reader skips
k = sub x a
k = mul k b
p = lt k 0
y = where p 0 k
answer y
"""
comptime LIGHT: StaticString = """
arrays x
y = div 299792458 x
answer y
"""


struct Scale(ComposedText):
    @staticmethod
    def text() -> String:
        return String(SCALE)


struct Light(ComposedText):
    @staticmethod
    def text() -> String:
        return String(LIGHT)


comptime _SCALE = SharedSlot[ComposedHome[Scale], _SCALE_NAME, 1]
comptime _LIGHT = SharedSlot[ComposedHome[Light], _LIGHT_NAME, 1]


def scale_program() raises -> HeldPointer:
    return composed_held(_SCALE.get_or_create_ptr())


def light_program() raises -> HeldPointer:
    return composed_held(_LIGHT.get_or_create_ptr())
'''
ENTRY = "    var ask = ComposedAsk(scale_program() if operation == 4 else light_program(), True, n, there.there)\n"
RUNNER = '''def _names() -> List[String]:
    var names: List[String] = ["add", "sub", "mul", "div",
                               "log1p", "tan"]
    return names^


comptime _OF_TWO = 4


def _compared(name: String) -> Int:
    var names: List[String] = ["eq", "gt", "lt"]
    return -1
'''


def stored(tmp_path, convert=CONVERT, entry=ENTRY):
    for name, text in (("constants/convert.mojo", convert), ("constants/entry.mojo", entry), (P.RUNNER, RUNNER)):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return {"entry": {"host": "constants/entry.mojo entry_v1", "operation": 4}}


def test_a_stored_bodys_mark_is_held_to_its_text_and_its_entry(tmp_path):
    row = stored(tmp_path)
    good = {"body": "constants/convert.mojo", "program": "SCALE", "word": "f64", "classes": ["elementwise"]}
    P.check_mark(tmp_path, good, row)
    P.check_mark(tmp_path, dict(good, program="LIGHT"), row)
    graph, word = P.stored_body(tmp_path, good, row)
    assert P.facts(graph) == ({"SUB", "MUL", "COMPARE", "WHERE", "FULL"}, {("elementwise", "elementwise")}, 4) and word == "f64"
    assert P.facts(P.stored_body(tmp_path, dict(good, program="LIGHT"), row)[0]) == ({"DIV", "FULL"}, set(), 1)
    for wrong, said in ((dict(good, word="f32"), "run in f64"), (dict(good, classes=["elementwise", "reduction"]), "the program SCALE has elementwise"),
                        (dict(good, program="NOBODYS"), "holds no stored program"), (dict(good, depth=4), "of a stored body is"),
                        (dict(good, body="constants/none.mojo"), "is not there")):
        with pytest.raises(P.Refused, match=said):
            P.check_mark(tmp_path, wrong, row)
    # the sources move and the mark does not: a program the entry no longer asks for, another word, an operation nobody knows
    for convert, entry, said in ((CONVERT, ENTRY.replace("scale_program()", "other()"), "does not ask the runner for the program SCALE"),
                                 (CONVERT, ENTRY.replace("True", "wide"), "run in f32\\+f64"),
                                 (CONVERT.replace("mul k b", "sum k b"), ENTRY, "is no statement"), (CONVERT.replace("mul k b", "mul k c"), ENTRY, "names 'c'")):
        with pytest.raises(P.Refused, match=said):
            P.check_mark(tmp_path, good, stored(tmp_path, convert, entry))


def test_a_stored_bodys_tests_run_on_every_column(tmp_path):
    row = dict(stored(tmp_path), composed={"body": "constants/convert.mojo", "program": "LIGHT", "word": "f64", "classes": ["elementwise"]})
    lanes = tmp_path / "core" / "schema" / "verify_lanes.d"
    lanes.mkdir(parents=True)
    (lanes / "one.json").write_text(json.dumps({"lanes": [{"lane": "t.light", "function": "constants.lambda2nu"}, {"lane": "t.other", "function": "f.g"}]}))
    rows = P.inheritance(tmp_path, {"constants.lambda2nu": row, "f.g": {}})
    assert [r[:5] for r in rows] == [("t.light", False, ["constants.lambda2nu"], ["elementwise"], 1)] and "no composition test runs through that unit" in rows[0][5]


def test_a_stated_program_that_the_writers_do_not_put_says_the_mark_is_false(written):
    covered, codes = P.Cover(written[0], P.lowered_codes(SRC)), P.lowered_codes(SRC)
    mark = {"f.writes": {"writer": ["x"], "classes": ["elementwise", "indexing"], "passes": ["x"]}}
    with pytest.raises(P.Refused, match="holds SIN, which the writers"):
        P.inherited(lane(composed()), mark, covered, codes, {}, {"f.writes": {"RESHAPE", "NARROW"}})
    assert P.inherited(lane(composed()), mark, covered, codes, {}, {"f.writes": {"RESHAPE", "NARROW", "SIN"}})[1] == ""
    # a call that is refused, a program that calls the library, and a test of one call run everywhere
    assert "does not state" in P.inherited(lane([{"function": "f.writes", "expect_refusal": "no"}]), mark, covered, codes, {})[1]
    assert "calls the library" in P.inherited(lane(composed([1, 1, 1, 2, 0, 1, 310, 1, 0, 0, 0, 1, 1, 1, 2])), mark, covered, codes, {})[1]
    assert P.inherited({"lane": "t.one", "function": "f.writes"}, mark, covered, codes, {})[1]


def lane(calls, **more):
    return dict({"lane": "t.one", "estimator": "Session", "calls": calls}, **more)


def composed(words=WORDS):
    return [{"function": "f.writes", "values": [], "expect": [{"name": "int_words", "values": words}]},
            {"method": "load_program", "as": "$p"}, {"on": "$p", "method": "run", "digest": True}]


def test_which_tests_follow_from_others(written):
    covered, codes = P.Cover(written[0], P.lowered_codes(SRC)), P.lowered_codes(SRC)
    mark = {"f.writes": {"writer": ["x"], "classes": ["elementwise", "indexing"], "passes": ["x"]}}

    def why(x, evidence=None):
        return P.inherited(x, mark, covered, codes, evidence or {})
    tests_of, said = why(lane(composed()))
    assert said == "" and set(tests_of) == set(covered.tests)
    assert "does not state" in why(lane([{"function": "f.writes"}]))[1]
    assert "it calls g.other" in why(lane(composed() + [{"function": "g.other"}]))[1]
    assert "t.g" in why(lane(composed() + [{"function": "g.other"}]), {"g.other": ["t.g"]})[0]
    # (a test is no evidence of itself)
    assert "it calls g.other" in why(lane(composed() + [{"function": "g.other"}]), {"g.other": ["t.one"]})[1]
    assert "it asks fit" in why(lane(composed() + [{"on": "$p", "method": "fit"}]))[1]
    assert "of a place" in why(lane(composed(), resident=True))[1]
    # a program deeper than the tests, and one with an operation they have not
    n = covered.depth + 1
    deep = [1, 1, 1, 1, 0, n] + [w for k in range(n) for w in (61, 1, k, 0, 0)] + [1, n, 1, 1]
    assert "a depth of %d" % n in why(lane(composed(deep)))[1]
    covered.own.discard("SIN")
    assert "the operation SIN by a test of its own" in why(lane(composed()))[1]
    covered.ops.discard("SIN")
    assert "the operation SIN" in why(lane(composed()))[1]


def test_the_repositorys_marked_tests(written, monkeypatch):
    monkeypatch.setattr(P, "cover", lambda src: P.Cover(written[0], P.lowered_codes(SRC)))
    rows = {row[0]: row for row in P.inheritance(SRC, marks())}
    name, follows, functions, classes, depth, tests_of = rows["identity.w1473.lines-program"]
    assert follows and functions == ["pde.method_of_lines"] and classes == ["elementwise", "indexing"] and depth == 11
    name, follows, functions, classes, depth, tests_of = rows["identity.w1473.system-program"]
    assert follows and depth == 5 and any(t.startswith("identity.s13.") for t in tests_of) and name not in tests_of
    assert not rows["identity.s9.heat-dirichlet"][1] and "int_words" in rows["identity.s9.heat-dirichlet"][5]


# ---- what a column leaves out, and what stands in its place

FOLLOWS = {"c.one": ["e.a", "e.b"]}


def test_a_cpu_column_and_a_whole_unit_leave_nothing_out():
    lanes = {"u": ["c.one", "x"], "v": ["c.one"], "w": ["c.one", "a,b"]}
    assert V.left_out(lanes, "mojolearn_core", FOLLOWS) == {}
    assert V.left_out(lanes, "mojolearn_core_sm_80_identical", FOLLOWS) == {"u": ["c.one"]}
    assert V.without(lanes, {"u": ["c.one"]})["u"] == ["x"]


def cell(name, outcome="MATCHED", answer="CORRECT"):
    return {"lane": name, "outcome": outcome, "answer": answer}


def judged(gpu, cpu=("c.one", "e.a", "e.b"), left=("c.one",), on=True):
    docs = {"cpu": {"cells": [cell(n) for n in cpu]}, "cuda": {"cells": gpu, "inherited": [{"lane": t, "unit": "u"} for t in left]}}
    return V.judged(docs, ("cpu",), FOLLOWS, on)


def planned(tmp_path, monkeypatch, *more):
    """(the tests that each unit of a GPU column is to run, what was left out) as release_changed.py `plan` writes them."""
    monkeypatch.setattr(R, "index_lanes", lambda: {"u": ["c.one", "x"], "v": ["c.one.twin", "e.a"]})
    monkeypatch.setattr(R, "device_word", lambda name: "card|1")
    monkeypatch.setattr(V, "table", lambda path=None: FOLLOWS)
    out, libs = tmp_path / "out", tmp_path / "libs"
    libs.mkdir(exist_ok=True)
    assert R.main(["plan", "--lib-dir", str(libs), "--name", "mojolearn_core_sm_80_identical", "--units", "u,v", "--out", str(out), "--facts-column", "", *more]) == 0
    plan = json.loads((out / "reuse-plan.json").read_text())
    return {u: row["run"] for u, row in plan["units"].items()}, V.note(out), sorted(p.relative_to(out).as_posix() for p in out.rglob("tests"))


def test_by_default_every_test_runs_whatever_the_table_says(tmp_path, monkeypatch):
    every = {"u": ["c.one", "x"], "v": ["c.one.twin", "e.a"]}
    ran, left, asked = planned(tmp_path, monkeypatch, "--inherit")
    assert ran == {"u": ["x"], "v": every["v"]} and left == {"u": ["c.one"]} and asked == ["units/u/parts/0/tests"]
    # the same directory again without the switch: nothing of the first run's note is left, and each unit is asked for whole
    ran, left, asked = planned(tmp_path, monkeypatch)
    assert ran == every and left == {} and asked == [] and not (tmp_path / "out" / V.NOTE).exists()
    # with no table at all: the default reads none
    monkeypatch.setattr(V, "table", lambda path=None: pytest.fail("the default path read the table of inherited tests"))
    monkeypatch.setattr(R, "index_lanes", lambda: every)
    assert R.main(["plan", "--lib-dir", str(tmp_path / "libs"), "--name", "mojolearn_core_sm_80_identical", "--units", "u,v", "--out", str(tmp_path / "two"),
                   "--facts-column", ""]) == 0


def test_nothing_gives_the_switch():
    """The words of the switch stand in the tools that read it and in no workflow, task or job that could give it."""
    readers = {"tools/release_changed.py", "tools/release_core_columns.py", "tools/ops/core_verify_column.sh", "tools/ops/core_verify_merge.py",
               "tools/ops/core_verify_admit.py", "tools/ops/verify_inherited.py", "tools/ops/gen_verify_table.py", "tools/release_tool/ledger.py",
               "tools/tests/test_program_compositions.py"}
    said = subprocess.run(["git", "grep", "-l", "-E", "CORE_INHERIT|--inherit", "--", "tools", ".github", "pixi.toml"], cwd=ROOT, capture_output=True,
                          text=True).stdout.split()
    assert set(said) <= readers, sorted(set(said) - readers)
    column = (ROOT / "tools/ops/core_verify_column.sh").read_text(encoding="utf-8")
    assert "\ninherit=0 " in column and '[ "$inherit" = 1 ] && plan_args+=(--inherit)' in column
    assert "tools/ops/verify_inherited.py" in R.HARNESS_FILES
    base = (ROOT / "tools/release_tool/base.py").read_text(encoding="utf-8")
    assert '"tools/ops/verify_inherited.py"' in base[base.index("COLUMN_RUNNER = ("):].split(")", 1)[0]


def document(column, cells, left=()):
    """A column's evidence document, as core_verify_merge.py writes it."""
    cpu = column == "cpu"
    doc = {"format": M.EVIDENCE_FORMAT, "provenance": {"version": "9.9.9", "numeric_mode": "identical", "device_code": 1 if cpu else 3, "schema_hash": 7,
                                                       "vendor": L.vendor_word(column)},
           "selection": {}, "cells": [dict(c, kind=0, digest="d" + c["lane"]) for c in cells], "counts": {}, "verdict": "VERIFIED", "exit": 0, "units": {"u": {}}}
    return dict(doc, inherited=[{"lane": t, "unit": "u"} for t in left]) if left else doc


def test_a_column_that_left_a_test_out_is_not_admitted_while_the_switch_is_off(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "index_lanes", lambda: {"u": ["c.one", "e.a", "e.b"]})
    monkeypatch.setattr(V, "table", lambda path=None: FOLLOWS)
    ran = [cell("e.a"), cell("e.b")]
    paths = {}
    for column, doc in (("cpu", document("cpu", ran + [cell("c.one")])), ("cuda", document("cuda", ran, ("c.one",)))):
        paths[column] = str(tmp_path / (column + ".json"))
        Path(paths[column]).write_text(json.dumps(doc))
    off = A.admit("9.9.9", paths)
    assert off["verdict"] == "NOT ADMITTED" and off["inherited"] == [] and "the switch" in off["unfounded"][0]["text"]
    assert L.evidence_row("cuda", paths["cuda"], "9.9.9")["status"] == "blocked-provenance"
    monkeypatch.setenv("CORE_INHERIT", "1")
    on = A.admit("9.9.9", paths)
    assert on["verdict"] == "ADMITTED" and [r["lane"] for r in on["inherited"]] == ["c.one"] and on["columns"]["cuda"]["lanes"] == 2
    row = L.evidence_row("cuda", paths["cuda"], "9.9.9")
    assert row["status"] == "passed" and row["lanes"] == 2 and row["inherited"] == 1
    # a test that is neither run nor named is missing, whatever the switch says
    Path(paths["cuda"]).write_text(json.dumps(document("cuda", ran)))
    assert L.evidence_row("cuda", paths["cuda"], "9.9.9")["status"] == "blocked-provenance"


def test_an_inherited_test_stands_on_tests_that_ran_there():
    stands, falls = judged([cell("e.a"), cell("e.b", answer="NONE")])
    assert not falls and stands == [{"lane": "c.one", "column": "cuda", "evidence": 2, "tests": ["e.a", "e.b"]}]
    for gpu, cpu, left, said in (([cell("e.a")], ("c.one",), ("c.one",), "1 of its 2"), ([cell("e.a"), cell("e.b", "DIFFERS")], ("c.one",), ("c.one",), "e.b"),
                                 ([cell("e.a"), cell("e.b", "OWED")], ("c.one",), ("c.one",), "e.b"), ([cell("e.a"), cell("e.b")], ("e.a",), ("c.one",), "on cpu"),
                                 ([cell("e.a"), cell("e.b"), cell("c.one")], ("c.one",), ("c.one",), "a cell too"),
                                 ([cell("e.a")], ("c.one",), ("e.b",), "the table does not say")):
        stands, falls = judged(gpu, cpu, left)
        assert not stands and len(falls) == 1 and said in falls[0]["text"]
    assert V.judged({"cuda": {"cells": []}}, ("cpu",)) == ([], [])
    stands, falls = judged([cell("e.a"), cell("e.b")], on=False)
    assert not stands and "the switch" in falls[0]["text"]


def test_the_table_reads(tmp_path):
    path = tmp_path / "t.tsv"
    path.write_text("# a note\ntest\tstands\tfunctions\tclasses\tdepth\tevidence\nc.one\tinherited\tf\telementwise\t3\te.a,e.b\nc.two\truns\tf\t-\t0\twhy not\n")
    assert V.table(path) == FOLLOWS
    path.write_text("c.one\tinherited\tf\n")
    with pytest.raises(V.TableError):
        V.table(path)
