# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_property_tests.py: the expressions' derivatives against ones worked by hand, the bounds, what each property refuses (a row without
a fault arm first), the calls of a planted row, and the repository's own table: every row makes a test within the budget. Nothing of the
library runs.

    python3 -m pytest -q tools/tests/test_gen_property_tests.py

The cases are independent: pytest-xdist splits them (`-n auto`) when installed.
"""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import gen_property_tests as G  # noqa: E402

ARM = "\t".join(("planted-arm", "pde/sabotage/leapfrog.patch", "capi", "cpu+gpu", "core:a.test", "what it drops"))


def row(**more):
    """A planted row: two heat steps of one mode, which keep the sum and quarter the mode."""
    case = {"say": "Two steps.", "because": "1 - 2 r = 1/2 a step.",
            "tensors": {"u0": {"shape": [4], "is": [0, 8, 0, 0]}},
            "calls": [{"function": "pde.heat", "with": {"u0": "$u0", "diffusivity": 0.25, "dt": 1.0, "steps": 2}, "gives": {"u": 0}}],
            "functionals": [{"name": "M", "before": "$u0", "after": "$u", "weights": "1", "becomes": "M"},
                            {"name": "S", "before": "$u0", "after": "$u", "weights": "sin(pi*i/2)", "becomes": "S/4"}]}
    case.update(more.pop("case", {}))
    out = {"name": "planted", "property": "conserved", "function": "pde.heat", "bound": "held size=32", "arm": "planted-arm", "why": "a term.",
           "case": case}
    out.update(more)
    return out


def table(*rows):
    return "\n".join("\t".join(json.dumps(r[c]) if c == "case" else r[c] for c in G.COLUMNS) for r in rows) + "\n"


def refusal(r, arms=ARM):
    tests, _, wrong, _ = G.made(table(r), arms, ROOT / "src")
    assert not tests and len(wrong) == 1
    return wrong[0]


def words(numbers=None, solution=None, at=None):
    return G.words_of({"let": numbers or {}, "solution": solution or {}, "at": at or {}})


@pytest.mark.parametrize("text, value", [
    ("D(x**3, x)", 12.0), ("D2(x**3, x)", 12.0), ("D(1/x, x)", -0.25), ("D2(1/x, x)", 0.25), ("D2(sin(3*x), x)", -9 * math.sin(6)),
    ("D(exp(-2*x), x)", -2 * math.exp(-4)), ("D2(log(x), x)", -0.25), ("D2(sqrt(x), x)", -0.25 / 2 ** 1.5), ("D(u, x)", 4.0), ("D(y, x)", 0.0),
    ("D2(tanh(x), x)", -2 * math.tanh(2) * (1 - math.tanh(2) ** 2)), ("D2(x*sin(x), x)", 2 * math.cos(2) - 2 * math.sin(2)),
    ("7//2", 3), ("-2**2", -4)])
def test_an_expression_and_its_derivatives(text, value):
    assert G.number(text, words({"x": 2, "y": 5}, {"u": "x**2"})) == pytest.approx(value, rel=1e-14, abs=1e-14)


@pytest.mark.parametrize("text", ["z", "x if x else 1", "__import__('os')", "x.real", "'a'", "True", "D(x, 2)", "x +"])
def test_what_is_no_expression_is_refused(text):
    with pytest.raises(G.Refused):
        G.number(text, words({"x": 2}))


def test_an_array_by_indices_and_coordinates():
    w = words(at={"x": "i/2", "y": "x + j"})
    assert G.elements("x + 10*y", [2, 2], w) == [0, 10, 5.5, 15.5]
    assert G.elements([[1, "1/4"], [0, 2]], [2, 2], w) == [1, 0.25, 0, 2]
    with pytest.raises(G.Refused):
        G.elements([1, 2, 3], [2], w)


@pytest.mark.parametrize("text, error", [
    ("bits", 0.0), ("held size=4", 2.0 ** -21), ("rounding ops=3 steps=5 size=2", 2.0 ** -19), ("rounding64 ops=3 steps=5 size=2", 2.0 ** -48),
    ("transform points=4 norm=2", 2.0 ** -18), ("integrator steps=10 rtol=1e-3 atol=1e-3 size=1 grows=2", 0.04), ("argued error=1/8", 0.125),
    # 3 x 2 u (1 + 2 x 2 x 2) x 1 x 1, the growth 2^(2 - 1)
    ("solve n=2 cond=1 size=1", 54 * 2.0 ** -24), ("iteration tol=0 size=1 n=2", 2.0 ** -20)])
def test_a_bound_is_its_formula(text, error):
    assert G.Bound(text, words()).one() == pytest.approx(error, rel=1e-12)


@pytest.mark.parametrize("text", ["", "about 1e-6", "held", "held size=1 size=2", "held size", "bits ops=1", "argued error=-1"])
def test_a_bound_in_other_words_is_refused(text):
    with pytest.raises(G.Refused):
        G.Bound(text, words())


def test_a_stated_bound_is_rounded_up_and_a_sum_weighs_it():
    assert [G.up(x) for x in (0, 1.01e-4, 0.25, 1e-3)] == [0, 1.1e-4, 0.25, 1e-3]
    bound = G.Bound("argued error=0.5", words())
    assert bound.summed([1, -2]) == pytest.approx(3 * (0.5 + 3 * 2.0 ** -24))
    assert G.Bound("held size=1", words()).summed([1, -2]) == 2.0 ** -23


def test_the_calls_of_a_planted_row():
    tests, arms, wrong, cost = G.made(table(row()), ARM, ROOT / "src")
    assert not wrong and list(tests) == ["pde"]
    (lane,) = tests["pde"]
    assert lane["lane"] == "identity.property.conserved.planted" and lane["construct"] == {"record": False} and "make" not in lane
    calls = lane["calls"]
    assert [k for k, c in enumerate(calls) if c.get("tamper")] == [0] and calls[0]["arrays"][0]["data"] == [0.0, 8.0, 0.0, 0.0]
    node = calls[1]
    assert json.loads(node["values"][1]["text"]) == {"u0": {"@input": 0}, "diffusivity": 0.25, "dt": 1.0, "steps": 2}
    assert node["values"][2:] == [{"key": "inputs", "ref": calls[0]["as"]}] and list(node["also"].values()) == ["field:outputs#0"]
    read = [c for c in calls if c["method"] == "numpy"]
    assert [c["expect"][0]["values"] for c in read] == [[8.0], [2.0]] and all(c["digest"] and c["expect"][0]["atol"] == 3.9e-6 for c in read)
    weights = [c for c in calls if c["method"] == "tensor"][1]
    assert weights["arrays"][0]["data"] == [0.0, 1.0, 0.0, -1.0]  # (sin(pi) is 0, not 1e-16)
    assert "definition" in lane["expect_source"] and "planted-arm" in lane["note"]
    (line,) = arms
    assert line.split("\t")[:5] == ["property-planted-arm", "pde/sabotage/leapfrog.patch", "capi", "cpu+gpu", "core:" + lane["lane"]]
    assert cost["conserved"][0][0] == len(calls)


def test_a_row_without_an_arm_is_refused():
    assert "names no fault arm" in refusal(row(arm=""))
    assert "names no fault arm" in refusal(row(why=" "))
    assert "no fault arm 'another'" in refusal(row(arm="another"))
    assert "is not there" in refusal(row(arm="new-arm=pde/sabotage/no_such.patch"))
    assert "has a row of its own" in refusal(row(arm="planted-arm=pde/sabotage/leapfrog.patch"))
    assert "moves the column 'gpu' alone" in refusal(row(), ARM.replace("cpu+gpu", "gpu"))
    # an arm of this file's own block is no arm that a person wrote
    block = "\n".join((G.MARKS[0], ARM, G.MARKS[1])) + "\n"
    assert "no fault arm" in refusal(row(), block)


def test_an_arm_of_its_own_is_written_by_its_name():
    tests, arms, wrong, _ = G.made(table(row(arm="own=pde/sabotage/leapfrog.patch")), "", ROOT / "src")
    assert not wrong and arms[0].split("\t")[0] == "own" and len(arms[0].split("\t")) == 6


def test_what_a_solver_that_does_nothing_would_pass_is_refused():
    still = [{"name": "M", "before": "$u0", "after": "$u", "weights": "1", "becomes": "M"}]
    assert "a solver that does nothing passes" in refusal(row(case={"functionals": still}))


def test_the_other_refusals():
    linear = {"tensors": {"v": {"shape": [2], "is": [1, 0]}, "w": {"shape": [2], "is": [0, 1]}},
              "calls": [{"function": "pde.heat", "with": {"u0": "$v"}, "gives": {"u": 0, "g": 1}}],
              "image": "$u", "against": "$w", "pairs": [["$v", "$g"]], "value": 0}
    assert "two sides that are both 0 agree" in refusal(row(property="adjoint", case=linear))
    first = {"of": "d", "along": [1], "steps": [0.5, 0.25], "remainder": "h + h**2", "answer": "$u", "shape": [1],
             "tensors": {"d": {"shape": [1], "is": [1]}}, "calls": [{"function": "pde.heat", "with": {"diffusivity": "@$d"}, "gives": {"u": 0}}]}
    assert "does not begin with h^2" in refusal(row(property="taylor", case=first))
    assert "does not solve the equation" in refusal(row(property="manufactured", case={
        "solution": {"u": "x**2"}, "at": {"x": "i"}, "nodes": [3], "law": ["D2(u, x) - 1"]}))
    slow = {"sizes": [2, 4], "order": 2, "misses": "1/n"}
    assert "does not fall as the order 2" in refusal(row(property="order", case=slow))
    assert "the second twice the first" in refusal(row(property="order", case=dict(slow, sizes=[2, 6])))
    assert "hides what the finer size misses" in refusal(row(property="order", bound="argued error=1", case=dict(slow, misses="1/n**2")))
    assert "starts at what it has to find" in refusal(row(property="recovery", case={"from": {"a": [[1], [1.01]]}}))
    assert "has a sparse argument" in refusal(row(property="sparse-dense"))
    assert "does not call pde.wave" in refusal(row(function="pde.wave"))
    wide = {"tensors": {"u0": {"shape": [300], "is": "1 + sin(pi*i/2)"}}}
    assert "a test has at most" in refusal(row(case=wide, bound="bits"))
    tests, _, wrong, _ = G.made("a\tb\n" + table(row(), row()), ARM, ROOT / "src")
    assert len(tests["pde"]) == 1 and len(wrong) == 2 and "2 columns for 7" in wrong[0] and "stands twice" in wrong[1]


def test_a_program_is_made_of_the_sessions_operations():
    text = G.Text("t", False)
    text.program("f", {"takes": {"t": [1], "y": [1, 2]}, "gives": "2*(y @ K)**2 - exp(-y)/4 + 1", "holds": {"K": [[0, 1], [1, 0]]}}, words())
    assert [c["method"] for c in text.calls] == ["full", "full", "tensor", "matmul", "mul", "scale", "scale", "exp", "scale", "sub", "full",
                                                 "add", "capture", "save"]
    capture = text.calls[-2]
    assert [v["key"] for v in capture["values"]] == ["inputs", "inputs", "outputs"]
    with pytest.raises(G.Refused):
        text.program("g", {"takes": {"y": [2]}, "gives": "3"}, words())
    with pytest.raises(G.Refused):
        text.program("g", {"takes": {"y": [2], "z": [3]}, "gives": "y + z"}, words())
    apart = G.Text("t", True)
    apart.program("f", {"takes": {"y": [1]}, "gives": "y*y"}, words())
    assert all(c["on"] == 0 for c in apart.calls[:-1])  # (a session that records takes no capture)


def test_a_call_that_writes_a_program_gives_it_to_the_next_and_a_sized_program_is_made_a_size():
    case = {"programs": {"f": {"takes": {"t": [1], "u": ["n"]}, "gives": "2*u"}},
            "calls": [{"direct": "pde.method_of_lines", "with": {"program": "%f", "terms": ["u_xx"]},
                       "arrays": {"x": {"dtype": "F64", "shape": ["n"], "is": "i/n"}}, "makes": "lines"}]}
    text = G.Text("t", False)
    for n in (2, 4):
        here = G.words_of(case, {"n": n})
        G.started(text, case, here)
        G.called(text, case, here, None)
    made = [c for c in text.calls if c.get("function")]
    assert [c["arrays"][0]["data"] for c in made] == [[0.0, 0.5], [0.0, 0.25, 0.5, 0.75]] and not any("expect" in c or "digest" in c for c in made)
    assert made[0]["values"][1] == {"key": "terms", "kind": "texts", "texts": ["u_xx"]}
    assert [c["values"][-1]["text"] for c in made] == ["{verify_dir}/property-t-lines-2.prog", "{verify_dir}/property-t-lines-4.prog"]
    assert text.argument("%lines", here, []) == {"@make": "UserObjective", "program": "{verify_dir}/property-t-lines-4.prog"}
    objects = [c["as"] for c in text.calls if c.get("make")]
    assert [c["values"][0]["ref"] for c in made] == objects and len(set(objects)) == 2


def test_a_functional_may_have_a_bound_of_its_own():
    loose = [{"name": "M", "before": "$u0", "after": "$u", "weights": "1", "becomes": "M", "bound": "argued error=0.5"},
             {"name": "S", "before": "$u0", "after": "$u", "weights": "sin(pi*i/2)", "becomes": "S/4"}]
    tests, _, wrong, _ = G.made(table(row(case={"functionals": loose})), ARM, ROOT / "src")
    assert not wrong
    assert [c["expect"][0]["atol"] for c in tests["pde"][0]["calls"] if c.get("expect")] == [2.1, 3.9e-6]


def test_the_repositorys_rows_make_their_tests():
    arm_text = (ROOT / G.ARMS).read_text(encoding="utf-8")
    tests, arms, wrong, cost = G.made((ROOT / G.TABLE).read_text(encoding="utf-8"), arm_text, ROOT / "src")
    assert wrong == []
    assert set(cost) == set(G.PROPERTIES)
    lanes = [x for held in tests.values() for x in held]
    assert len({x["lane"] for x in lanes}) == len(lanes)
    for x in lanes:
        names = [c["as"] for c in x["calls"] if "as" in c] + [n for c in x["calls"] for n in c.get("also") or {}]
        assert len(names) == len(set(names)) and sum(1 for c in x["calls"] if c.get("tamper")) == 1, x["lane"]
        assert all(c.get("digest") for c in x["calls"] if c.get("expect")), x["lane"]
    assert all(len(line.split("\t")) == 6 for line in arms)
    for domain, held in tests.items():
        assert [x["lane"] for x in json.loads(G.file_text(domain, held))["lanes"]] == [x["lane"] for x in held]


def test_numbers_of_the_repositorys_rows_by_hand():
    tests, *_ = G.made((ROOT / G.TABLE).read_text(encoding="utf-8"), (ROOT / G.ARMS).read_text(encoding="utf-8"), ROOT / "src")
    lanes = {x["lane"].removeprefix(G.NAME): x for held in tests.values() for x in held}

    def stated(name):
        return [c["expect"][0]["values"] for c in lanes[name]["calls"] if c.get("method") == "numpy"]
    # two upwind steps of (0, 4, 8, 0, 0, 0, 2, 0) by hand: (0.5, 1, 4, 5, 2, 0, 0.5, 1)
    assert stated("conserved.advection-upwind") == [[14.0], [-2.0], [-5.0]]
    assert stated("conserved.wave-leapfrog") == [[12.0], [-3.0], [1.0]]
    assert stated("conserved.shallow-water-walls") == [[15.0], [2.875]]
    assert stated("manufactured.fem-parabola") == [[1.0, 2.25, 3.0, 3.0]]
    assert stated("taylor.fisher-information") == [[2.0, 5.0, 7.0, 13.0, 12.0, 21.0], [7.5], [1.875]]
    assert stated("taylor.heat-diffusivity") == [[-6.0], [0.125], [0.03125]]
    assert [round(v[0], 7) for v in stated("taylor.shooting-rate")[1:]] == [-0.007217, -0.0268564]
    # a taylor row's `read`: the two choices of cells at the start and after each step, how far they are from others at the start alone
    passes = stated("taylor.fem-two-adaptive-passes")
    assert passes[:2] == passes[4:6] == passes[6:8] == [[0, 1], [0, 1, 0]] and len(passes) == 11
    assert [[round(v, 4) for v in values] for values in passes[2:4]] == [[0.6688, 0.3], [0.0683, 0.1767]]
    assert [round(v[0], 7) for v in stated("order.ivp-rk23-third-order")] == [2.7087674, 2.716832]
    # a ring of (2, 1, 0, 1, 1, 2, 0, 1): C = 2 - 0 + 1 - 0, S = 1 - 1 + 2 - 1, turned by 4/3 and times e^(-1/3) = 0.7165313
    assert [round(v[0], 6) for v in stated("conserved.lines-ring-mass")] == [8.0, -0.190759, 2.257827, 8.0]
    # node 0 at both sizes: h^2 and the cosine's factor, 0.0625 + 0.295842 and 0.015625 + 0.292368
    assert [round(v[0], 4) for v in stated("order.lines-order-at-the-end")] == [0.3583, 0.308]
    assert stated("residual.minres-shifted") == [[1.0, -2.0], [0.0, 0.0]]
    assert len(stated("limit.shooting-one-segment")) == 12


def test_the_block_replaces_itself():
    text = G.with_rows("a\tb\n", ["x"])
    assert text == "a\tb\n%s\nx\n%s\n" % G.MARKS and G.with_rows(text, ["x"]) == text and G.without_block(text) == "a\tb\n"
