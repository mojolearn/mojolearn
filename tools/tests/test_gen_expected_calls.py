# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_expected_calls.py: the typed forms tests' expectation is the schema's alone."""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import gen_expected_calls  # noqa: E402

TOOL = ROOT / "tools" / "ops" / "gen_expected_calls.py"


def test_it_imports_nothing_of_the_adapter_generator():
    # the point of the file: a mistake in adapter_templates/ can never reappear in the expectation
    # (method_bodies, which says which functions no language exports, reads the manifest alone: it imports nothing)
    for path, wanted in ((TOOL, {"argparse", "json", "os", "sys", "method_bodies"}),
                         (TOOL.with_name("method_bodies.py"), set())):
        names = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module or "")
        assert names <= wanted, names
    assert "adapter_templates" not in TOOL.read_text(encoding="utf-8").split('"""', 2)[2]


def test_a_method_body_is_no_typed_case_and_is_still_answered():
    # (the class's method makes its call, and a hand-written forms test reads that record from the stand-in)
    data = gen_expected_calls.build(_manifest())
    served = _manifest()["functions"]
    bodies = gen_expected_calls.method_bodies(served, class_forms=True)
    assert "spatial.transform.rotation_as_matrix" in bodies and "interpolate.splev" not in bodies
    assert not set(bodies) & {c["path"] for c in data["functions"]}
    assert set(bodies) & {a["path"] for a in data["answers"]}


def test_the_checked_in_file_is_current():
    assert gen_expected_calls.main(["--check"]) == 0


def _manifest():
    return json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text(encoding="utf-8"))


def test_one_case_per_shape_and_every_value_away_from_its_default():
    data = gen_expected_calls.build(_manifest())
    shapes = [json.dumps(c["shape"], sort_keys=True) for c in data["functions"]]
    assert data["functions"] and len(shapes) == len(set(shapes))
    for c in data["functions"]:
        heads = [h for h, _p in c["expect"]]
        assert heads[0] == "function " + c["path"]
        assert len({tuple(a["data"]) if a["rank"] == 1 else str(a["data"]) for a in c["arrays"]}) == len(c["arrays"])
        for v in c["values"]:
            assert ("array " if v["name"] in c["numbers"] else "value ") + v["name"] in heads
    paths = {a["path"] for a in data["answers"]}
    assert {c["path"] for c in data["functions"]} <= paths


def test_a_number_given_for_an_array_is_expected_among_the_arrays():
    # one function gives its "or_number" array as a named number, which the record shows as an array of that sum; another
    # of the same kind gives the array itself. By hand: x at rank 1, [1, 2, 3]; mu the number 0.5
    def f(name):
        return {"path": "m." + name, "module": "m", "name": name, "params": [], "signature": [
                    {"name": n, "array": True, "keyword_only": False} for n in ("x", "mu")],
                "arrays": [{"name": "x", "rank": "any"}, {"name": "mu", "rank": "any", "optional": True, "or_number": True}],
                "outputs": [{"name": "y", "kind": "data", "dtype": "F32", "rank": 1}]}
    named, given = gen_expected_calls.build({"functions": [f("a"), f("b"), f("c")]})["functions"]
    assert named["path"] == "m.a" and named["numbers"] == ["mu"] and [a["name"] for a in named["arrays"]] == ["x"]
    assert named["values"] == [{"name": "mu", "kind": "float", "value": 0.5, "required": False}]
    assert named["expect"] == [["function m.a", []], ["array x", ["rank=1", "shape=3", "sum=6"]], ["array mu", ["sum=0.5"]]]
    assert named["session"][1] == ["value arguments", ["tx,#1", "tmu,f0.5"]]
    assert given["path"] == "m.b" and given["numbers"] == [] and [a["name"] for a in given["arrays"]] == ["x", "mu"]


def test_a_result_class_function_is_answered_and_never_a_typed_case():
    # (2026-12-16: the stand-in answers a function whose result is a result class, portfolio.min_variance's
    # PortfolioResult, so a forms test reads the class built from its fields; it is still no typed case)
    data = gen_expected_calls.build(_manifest())
    classed = {f["path"] for f in _manifest().get("functions") or [] if isinstance(f.get("result_class"), dict)}
    assert "portfolio.min_variance" in classed
    assert "portfolio.min_variance" in {a["path"] for a in data["answers"]}
    assert not classed & {c["path"] for c in data["functions"]}


def test_a_number_is_written_as_the_stand_in_writes_it():
    assert gen_expected_calls.number(6.0) == "6" and gen_expected_calls.number(-0.0) == "-0"
    assert gen_expected_calls.number(0.25) == "0.25" and gen_expected_calls.number(1e20) == "1e+20"
    assert gen_expected_calls.escaped("a|b\\") == "a\\x7cb\\x5c"


def test_the_sessions_script_names_every_step_and_a_planted_lost_keyword_shows():
    # (lane w897) the estimator form's script: the settings by name in the record, a setting not given absent from it
    script = gen_expected_calls.build(_manifest())["session_calls"]
    for step in ("made", "fit", "transform", "fit_transform", "read"):
        assert script[step][0][0] == "value function", step
    assert script["class"] in " ".join(script["made"][0][1])
    assert script["values"] and script["absent"]
    sent = script["made"][1][1]
    assert len(sent) == len(script["values"]) and not {p for p in sent if p.startswith("t%s," % script["absent"][0])}
    assert len(set(script["ids"].values())) == len(script["ids"])
