# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the function schema generator (tools/ops/gen_function_schema.py; lane R2 GEN-3; spec
docs/plans/C_LIBRARY_PASS3_SPEC.md section 4): rule zero of a function file, the entry check against the entry
file's machine-read lines, the table / header / conformance / manifest emission, the Python signature check. Pure
functions of their inputs over files written into a temporary repository; one test loads the repository's own files.

    python3 -m pytest -q tools/tests/test_gen_function_schema.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import copy
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))

_spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
_fspec = importlib.util.spec_from_file_location("gen_function_schema", OPS / "gen_function_schema.py")
fn = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(fn)

ENTRY = '''comptime XFAM_ABI = "mojolearn.xfam.v1"
comptime XFAM_OPERATIONS = "0 alpha -;1 beta p"
comptime XFAM_ADDRESSES = 3
comptime XFAM_INTS = 2
comptime XFAM_FLOATS = 1


def xfam_entry_v1(operation: Int) -> Int:
    return 0
'''
# the counts under a shorter prefix, in a file the entry imports from (astro: ASTRO_NATIVE_ABI_NAME, ASTRO_OPERATIONS)
PLAN = '''comptime ASTRO_NATIVE_ABI_NAME = "mojolearn.astro.v1"
comptime ASTRO_OPERATIONS = 24
'''
WORDS_ENTRY = '''from core.astro_plan import ASTRO_NATIVE_ABI_NAME


def astro_run_v1(address: Int, count: Int) -> Int:
    return 0
'''


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "x_entry.mojo").write_text(ENTRY)
    (tmp_path / "core" / "astro_plan.mojo").write_text(PLAN)
    (tmp_path / "core" / "astro_run.mojo").write_text(WORDS_ENTRY)
    monkeypatch.setattr(gen, "REPO", tmp_path)
    monkeypatch.setattr(fn, "REPO", tmp_path)
    monkeypatch.setattr(fn, "FUNCTION_DIR", tmp_path / "core" / "schema" / "functions")
    return tmp_path


def value(name="p", **kw):
    p = {"name": name, "type": "number", "default": 2.0, "stage": "construct", "value": "float", "doc": "P.",
         "kind_texts": ["", "", "TypeError: p", "TypeError: no {repr}", "TypeError: no None"], "pack": {"float": 0}}
    p.update(kw)
    return p


def beta(**kw):
    f = {"name": "beta", "python": "metrics.beta", "doc": "B.", "signature": ["y_true", "y_pred", "*", "p"],
         "devices": ["cpu", "gpu"], "modes": ["identical"],
         "entry": {"table": "mojolearn.xfam.v1", "operation": 1, "host": "core/x_entry.mojo xfam_entry_v1",
                   "layout": "descriptor"},
         "arrays": [{"name": "y_true", "role": "y_true", "dtypes": ["F32", "F64"], "shape": "[n]",
                     "pack": {"address": 0}, "rows_int": 0},
                    {"name": "y_pred", "role": "y_pred", "dtypes": ["F32"], "shape": "[n] or [n,k]",
                     "pack": {"address": 1}, "cols_int": 1, "cast": "F32"}],
         "params": [value()],
         "outputs": [{"name": "score", "kind": "scalar", "dtype": "F64"},
                     {"name": "curve", "kind": "data", "dtype": "F64"},
                     {"name": "per_row", "kind": "array", "dtype": "F32", "shape": "[n]", "pack": {"address": 2}}]}
    f.update(kw)
    f.update({"_file": "metrics.json", "_module": "metrics", "_path": "metrics.beta"})
    return f


def checked(f):
    del gen._PROBLEMS[:]
    ok = fn.check_function(gen, f)
    return ok, list(gen._PROBLEMS)


def test_a_function_obeys_rule_zero(repo):
    f = beta()
    ok, found = checked(f)
    assert ok and found == []
    assert f["_entry"]["prefix"] == "XFAM" and f["_entry"]["INTS"] == 2 and f["_entry"]["operations"].startswith("0 ")


RULE_ZERO = [
    ("unknown function key", {"aliases": []}, "unknown key 'aliases'"),
    ("operation not listed", {"entry": {"table": "mojolearn.xfam.v1", "operation": 2,
                                        "host": "core/x_entry.mojo xfam_entry_v1", "layout": "descriptor"}},
     "operation 2 is not listed by XFAM_OPERATIONS"),
    ("unknown table", {"entry": {"table": "mojolearn.nope.v1", "operation": 0,
                                 "host": "core/x_entry.mojo xfam_entry_v1", "layout": "descriptor"}},
     "no `comptime <PREFIX>_ABI = \"mojolearn.nope.v1\"`"),
    ("entry function missing", {"entry": {"table": "mojolearn.xfam.v1", "operation": 0,
                                          "host": "core/x_entry.mojo xfam_entry_v2", "layout": "descriptor"}},
     "defines no `def xfam_entry_v2(`"),
    ("unknown layout", {"entry": {"table": "mojolearn.xfam.v1", "operation": 0,
                                  "host": "core/x_entry.mojo xfam_entry_v1", "layout": "stack"}}, "layout 'stack'"),
    ("float word past the entry's", {"params": [value(pack={"float": 1})]}, "packs float word 1; the entry has 1"),
    ("one word twice", {"arrays": [{"name": "y_true", "role": "y_true", "dtypes": ["F32"], "shape": "[n]",
                                    "pack": {"address": 0}},
                                   {"name": "y_pred", "role": "y_pred", "dtypes": ["F32"], "shape": "[n]",
                                    "pack": {"address": 0}}]}, "both pack address word 0"),
    ("a stage of the estimator's", {"params": [value(stage="fit")]}, "a function param's stage is"),
    ("estimator pack kind", {"params": [value(pack={"word": 3})]}, "packs int / float / address, not 'word'"),
    ("array dtypes", {"arrays": [{"name": "y_true", "role": "y_true", "dtypes": ["U8"], "shape": "[n]",
                                  "pack": {"address": 0}},
                                 {"name": "y_pred", "role": "y_pred", "dtypes": ["F32"], "shape": "[n]",
                                  "pack": {"address": 1}}]}, "dtypes is a nonempty list"),
    ("array needs its address", {"arrays": [{"name": "y_true", "role": "y_true", "dtypes": ["F32"], "shape": "[n]"},
                                            {"name": "y_pred", "role": "y_pred", "dtypes": ["F32"], "shape": "[n]",
                                             "pack": {"address": 1}}]}, "packs its address"),
    ("scalar output shape", {"outputs": [{"name": "score", "kind": "scalar", "dtype": "F64", "shape": "[n]"}]},
     "a scalar output has no shape"),
    ("output kind", {"outputs": [{"name": "score", "kind": "tuple", "dtype": "F64"}]}, "kind 'tuple'"),
    ("signature names", {"signature": ["y_true", "*", "p"]}, "names other values than the arrays and params"),
    ("takes_estimator", {"takes_estimator": True}, "takes_estimator is true exactly when"),
    ("missing fixture", {"fixture": "checks/oracle_fixtures/metrics/beta.oracle"}, "does not exist"),
    ("conformance refusal", {"conformance": {"refusal": {"param": "q", "kind": "str", "value": "x", "text": "t"}}},
     "refusal.param names a param"),
    ("python form", {"python": "beta()"}, "python is the defining file"),
]


@pytest.mark.parametrize("what,change,want", RULE_ZERO, ids=[c[0] for c in RULE_ZERO])
def test_rule_zero_refuses(repo, what, change, want):
    _, found = checked(beta(**change))
    assert any(want in x for x in found), found


def test_words_layout_and_counts_under_a_shorter_prefix(repo):
    f = beta(entry={"table": "mojolearn.astro.v1", "operation": 23, "host": "core/astro_run.mojo astro_run_v1",
                    "layout": "words"},
             params=[value(pack={"word": 4})],
             arrays=[{"name": "y_true", "role": "data", "dtypes": ["F64"], "shape": "[n]", "pack": {"word": 0}},
                     {"name": "y_pred", "role": "data", "dtypes": ["F64"], "shape": "[n]", "pack": {"word": 1}}],
             outputs=[{"name": "score", "kind": "scalar", "dtype": "F64"}])
    ok, found = checked(f)
    assert found == [] and f["_entry"]["prefix"] == "ASTRO" and f["_entry"]["operations"] == 24
    _, found = checked(beta(entry=dict(f["entry"], operation=24), params=f["params"], arrays=f["arrays"],
                            outputs=f["outputs"]))
    assert any("operation 24 is not below ASTRO's operation count 24" in x for x in found)
    _, found = checked(beta(entry=f["entry"], params=[value(pack={"int": 0})], arrays=f["arrays"],
                            outputs=f["outputs"]))
    assert any("packs word, not 'int'" in x for x in found)
    _, found = checked(beta(entry=f["entry"], params=f["params"], arrays=[dict(f["arrays"][0], rows_int=0),
                                                                          f["arrays"][1]], outputs=f["outputs"]))
    assert any("rows_int is a descriptor entry's int word" in x for x in found)


def write_file(repo, name, module, functions):
    d = repo / "core" / "schema" / "functions"
    d.mkdir(parents=True, exist_ok=True)
    import json
    clean = [{k: v for k, v in f.items() if not k.startswith("_")} for f in functions]
    (d / name).write_text(json.dumps({"module": module, "functions": clean}))


def test_several_files_one_module_and_a_path_twice(repo):
    alpha = beta(name="alpha", entry=dict(beta()["entry"], operation=0), python="metrics.alpha")
    write_file(repo, "metrics_a.json", "metrics", [beta()])
    write_file(repo, "metrics_b.json", "metrics", [alpha])
    del gen._PROBLEMS[:]
    out = fn.load_functions(gen, [], {"F32": 0, "F64": 1, "I32": 2, "I64": 3})
    assert gen._PROBLEMS == [] and [f["_path"] for f in out] == ["metrics.beta", "metrics.alpha"]
    assert out[0]["_manifest"]["path"] == "metrics.beta"
    write_file(repo, "metrics_c.json", "metrics", [beta()])
    del gen._PROBLEMS[:]
    fn.load_functions(gen, [], {})
    assert any("the public path metrics.beta is given twice" in x for x in gen._PROBLEMS)
    write_file(repo, "zz.json", "Metrics", [])
    del gen._PROBLEMS[:]
    fn.load_functions(gen, [], {})
    assert any("module is the public module" in x for x in gen._PROBLEMS)


ABI = {"F32": 0, "F64": 1, "I32": 2, "I64": 3}


def test_table_emission(repo):
    f = beta()
    checked(f)
    lines = fn.function_lines(gen, 0, f, ABI, gen.Texts())
    for want in ('    var e = SchemaFunction("beta", "metrics")', "    e.devices = 3", "    e.modes = 2",
                 '    e.entry_table = "mojolearn.xfam.v1"', "    e.entry_operation = 1", "    e.entry_layout = 0",
                 "    e.entry_host = True",
                 '    e.array_names.append("y_true")', "    e.array_dtypes.append(3)", "    e.array_ranks.append(1)",
                 "    e.array_ranks.append(2)", "    e.array_cast.append(-1)", "    e.array_cast.append(0)",
                 "    e.array_pack.append(1)", "    e.array_rows_int.append(0)", "    e.array_cols_int.append(1)",
                 '    e.output_names.append("curve")', "    e.output_kinds.append(0)", "    e.output_kinds.append(2)",
                 "    e.output_ranks.append(-1)", '    e.output_shapes.append("[n]")', "    e.output_pack.append(2)",
                 "    p0.pack = SCHEMA_PACK_FLOAT", "    p0.index = 0", "    e.params.append(p0^)"):
        assert want in lines, want
    assert "    e.entry_device = True" not in lines and "    e.takes_estimator = True" not in lines
    text = fn.mojo_text(gen, [f], ABI, 7)
    assert "comptime FUNCTION_INDEX_METRICS_BETA = 0" in text and "comptime FUNCTION_COUNT = 1" in text
    assert 'return String("metrics.beta")' in text and "SchemaFunction," in text
    header = fn.c_text(gen, [f], 7)
    assert '#define MOJOLEARN_FN_METRICS_BETA "metrics.beta"' in header
    assert " *   array  y_true " in header and " *   output curve " in header


def test_path_names_refuse_a_collision():
    a = {"_path": "a_b.c"}
    b = {"_path": "a.b_c"}
    with pytest.raises(gen.SchemaError):
        fn.path_names(gen, [a, b])
    assert fn.path_names(gen, [a]) == ["A_B_C"]


def test_manifest_and_conformance(repo):
    f = beta()
    checked(f)
    m = fn.manifest_function(gen, f, ABI)
    assert [s["name"] for s in m["signature"]] == ["y_true", "y_pred", "p"]
    assert m["signature"][2] == {"name": "p", "array": False, "keyword_only": True}
    assert m["params"][0]["keyword_only"] is True and m["params"][0]["name"] == "p"
    assert m["arrays"][1] == {"name": "y_pred", "role": "y_pred", "dtypes": ["F32"], "shape": "[n] or [n,k]",
                              "optional": False}
    assert m["outputs"][1] == {"name": "curve", "kind": "data", "dtype": "F64", "shape": None}
    case = fn.conformance_entry(gen, f)
    assert case["owes_fixture"] is True and case["fixture"] is None and case["twice"] is True
    assert case["refusal"] == {"param": "p", "kind": "str", "value": "bogus", "stage": "construct",
                               "text": "TypeError: no 'bogus'"}
    assert case["unknown_keyword"] == "TypeError: beta() got an unexpected keyword argument 'bogus'"
    assert case["data_outputs"] == ["curve"]
    given = {"param": "p", "kind": "None", "value": None, "text": "TypeError: no None"}
    assert fn.conformance_entry(gen, dict(f, conformance={"refusal": given}))["refusal"] == given
    assert fn.conformance_entry(gen, dict(f, c_pending="NotImplementedError: later")) == {
        "function": "metrics.beta", "skip": "c_pending"}


def test_signature_check(repo):
    py = repo / "bindings" / "mojolearn"
    py.mkdir(parents=True)
    (py / "m.py").write_text("def beta(y_true, y_pred, *, p=2.0):\n    pass\n\n\n"
                             "def gamma(y_true, y_pred=None, *, p=3.0):\n    pass\n")
    f = beta(python="bindings/mojolearn/m.py")
    assert fn.signature_problems(gen, [f]) == []
    g = beta(python="bindings/mojolearn/m.py gamma")
    found = fn.signature_problems(gen, [g])
    assert any("(y_pred): optional False, Python default None" in x for x in found)
    assert any("(p): Python default 3.0, schema 2.0" in x for x in found)
    assert fn.signature_problems(gen, [beta(python="bindings/mojolearn/m.py delta")]) == [
        "metrics.beta: no module-level def delta in bindings/mojolearn/m.py"]
    assert fn.unchecked([beta(), f]) == ["metrics.beta"]


def test_function_params_take_the_pass3_readings(repo):
    est = {"name": "estimator", "type": "estimator", "value": "estimator", "default": None, "required": True,
           "stage": "construct", "doc": "E.", "kind_texts": ["TypeError: e"] * 4 + ["TypeError: none"],
           "roles": ["regressor"], "role_text": "ValueError: {nested} is no regressor"}
    f = beta(params=[value(), est], signature=["estimator", "y_true", "y_pred", "*", "p"], takes_estimator=True)
    _, found = checked(f)
    assert found == []
    m = fn.manifest_function(gen, f, ABI)
    assert m["takes_estimator"] is True and m["params"][0]["reading"] == "estimator"
    del gen._PROBLEMS[:]
    gen.check_estimator_refs([], [dict(f, params=[dict(est, roles=["Nope"])])])
    assert any("roles names 'Nope'" in x for x in gen._PROBLEMS)


def test_repository_function_schemas_load():
    # the repository's own core/schema/functions/*.json (none before the F lanes merge): rule zero, the entries
    estimators, functions, constants, digest = gen.load_all()
    assert isinstance(functions, list) and len(constants) == 48 and isinstance(digest, int)
    assert fn.signature_problems(gen, functions) == []
    fn.outputs_of(gen, functions, gen.abi_numbers(), digest)
    assert copy.deepcopy(functions) == functions
