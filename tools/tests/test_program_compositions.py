# SPDX-License-Identifier: Apache-2.0
"""tools/ops/program_compositions.py and tools/ops/verify_inherited.py (lane w1473): the draw is the same every time and leaves no pair of classes and no
operation out; a value by hand; the facts of a graph; a mark that is not what its writer's sources say is refused; which tests of a marked function
follow from others, and what an admission asks for in their place. Nothing of the library runs.

    python3 -m pytest -q tools/tests/test_program_compositions.py

The cases are independent: pytest-xdist splits them (`-n auto`) when installed.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import program_compositions as P  # noqa: E402
import verify_inherited as V  # noqa: E402


@pytest.fixture(scope="module")
def written():
    return P.tests(SRC)


def test_the_draw_is_one_draw():
    assert [P.Draw("a").unit() for _ in range(2)][0] == P.Draw("a").unit() != P.Draw("b").unit()
    a, b = P.whole_set(P.point_programs), P.whole_set(P.point_programs)
    assert [(n, p.nodes, [h.v for h in p.held]) for n, p, _, _ in a] == [(n, p.nodes, [h.v for h in p.held]) for n, p, _, _ in b]


def test_the_tests_cover_every_pair_and_every_operation(written):
    lanes, arms = written
    names = [x["lane"] for x in lanes]
    every = [op for ops in P.CLASSES.values() for op in ops]
    assert len(set(names)) == len(names) == len(every) + 4 * P.SESSION_PROGRAMS + 2 * P.POINT_PROGRAMS + 2 * (len(P.PASSES) + 2) + 2
    covered = P.Cover(lanes)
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


def lane(calls, **more):
    return dict({"lane": "t.one", "estimator": "Session", "calls": calls}, **more)


def composed(words=WORDS):
    return [{"function": "f.writes", "values": [], "expect": [{"name": "int_words", "values": words}]},
            {"method": "load_program", "as": "$p"}, {"on": "$p", "method": "run", "digest": True}]


def test_which_tests_follow_from_others(written):
    covered, codes = P.Cover(written[0]), P.lowered_codes(SRC)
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
    monkeypatch.setattr(P, "cover", lambda src: P.Cover(written[0]))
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


def judged(gpu, cpu=("c.one", "e.a", "e.b"), left=("c.one",)):
    docs = {"cpu": {"cells": [cell(n) for n in cpu]}, "cuda": {"cells": gpu, "inherited": [{"lane": t, "unit": "u"} for t in left]}}
    return V.judged(docs, ("cpu",), FOLLOWS)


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


def test_the_table_reads(tmp_path):
    path = tmp_path / "t.tsv"
    path.write_text("# a note\ntest\tstands\tfunctions\tclasses\tdepth\tevidence\nc.one\tinherited\tf\telementwise\t3\te.a,e.b\nc.two\truns\tf\t-\t0\twhy not\n")
    assert V.table(path) == FOLLOWS
    path.write_text("c.one\tinherited\tf\n")
    with pytest.raises(V.TableError):
        V.table(path)
