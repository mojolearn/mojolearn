# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the function schema generator (tools/ops/gen_function_schema.py; lane R2 GEN-3; spec
docs/plans/C_LIBRARY_PASS3_SPEC.md section 4 with lane F0's call layout, p3-f0-RESULT.md CONTRACT DEVIATIONS 1-2):
rule zero of a function file, the entry check against the entry file's machine-read lines, the request's words, the
table / header / conformance / manifest emission, the lanes' cases header, the Python signature check. Pure functions
of their inputs over files written into a temporary repository; one test loads the repository's own files.

    python3 -m pytest -q tools/tests/test_gen_function_schema.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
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


class NamedTexts(gen.Texts):
    """The text pool, each emitted reference written as the text's logical name instead of its pool entry `_T<n>`, so
    an assertion reads WHICH text a field holds (lane schema-compact; the real references: test_table_emission)."""

    def add(self, name, text):
        super().add(name, text)
        return "String(%s)" % name

    def kind(self, name, text, param, owner):
        super().kind(name, text, param, owner)
        return name


ENTRY = '''comptime XFAM_ABI = "mojolearn.xfam.v1"
comptime XFAM_OPERATIONS = "0 alpha -;1 beta p"
comptime XFAM_ADDRESSES = 4
comptime XFAM_INTS = 3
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
ABI = {"F32": 0, "F64": 1, "I32": 2, "I64": 3}
# a wider request for the F0 audit's keys and the ABI 9 ranks (lane RECONCILE)
YENTRY = '''comptime YFAM_ABI = "mojolearn.yfam.v1"
comptime YFAM_OPERATION_COUNT = 2
comptime YFAM_ADDRESSES = 8
comptime YFAM_INTS = 8
comptime YFAM_FLOATS = 1


def yfam_entry_v1(operation: Int) -> Int:
    return 0
'''


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A fake repository at tmp_path; returns its Mojo import root, tmp_path / "src" (the sources sit under src/ since
    2026-12-09, and the generators resolve import-root-relative paths through their SRC constant)."""
    src = tmp_path / "src"
    (src / "core").mkdir(parents=True)
    (src / "core" / "x_entry.mojo").write_text(ENTRY)
    (src / "core" / "astro_plan.mojo").write_text(PLAN)
    (src / "core" / "astro_run.mojo").write_text(WORDS_ENTRY)
    (src / "core" / "y_entry.mojo").write_text(YENTRY)
    (src / "capi" / "tests").mkdir(parents=True)
    monkeypatch.setattr(gen, "REPO", tmp_path)
    monkeypatch.setattr(fn, "REPO", tmp_path)
    monkeypatch.setattr(gen, "SRC", src, raising=False)
    monkeypatch.setattr(fn, "SRC", src, raising=False)
    monkeypatch.setattr(fn, "FUNCTION_DIR", src / "core" / "schema" / "functions")
    monkeypatch.setattr(fn, "CASES_DIR", src / "capi" / "tests")
    return src


def value(name="p", **kw):
    p = {"name": name, "type": "number", "default": 2.0, "stage": "construct", "value": "float", "doc": "P.",
         "kind_texts": ["", "", "TypeError: p", "TypeError: no {repr}", "TypeError: no None"], "pack": {"float": 0}}
    p.update(kw)
    return p


def beta(**kw):
    """r2_score-like: two arrays over symbols n (int 0) and k (int 1), one float value, a scalar, an array output and
    a data output counted by a hidden one."""
    f = {"name": "beta", "doc": "B.", "signature": ["y_true", "y_pred", "*", "p"],
         "devices": ["cpu", "gpu"], "modes": ["identical"],
         "entry": {"table": "mojolearn.xfam.v1", "operation": 1, "host": "core/x_entry.mojo xfam_entry_v1",
                   "layout": "descriptor"},
         "dims": {"n": {"int": 0}, "k": {"int": 1}},
         "arrays": [{"name": "y_true", "role": "y_true", "dtypes": ["F64", "labels"], "cast": "F64", "shape": "[n]",
                     "pack": {"address": 0}, "dtype_pack": {"int": 2},
                     "finite_text": "ValueError: {fn}(): {name} has NaN"},
                    {"name": "y_pred", "role": "y_pred", "dtypes": ["F32"], "shape": "[n] or [n,k]",
                     "pack": {"address": 1}, "cast": "F32"}],
         "params": [value()],
         "outputs": [{"name": "score", "kind": "scalar", "dtype": "F64", "pack": {"address": 2}},
                     {"name": "curve", "kind": "data", "dtype": "F64", "pack": {"address": 3}, "bound": "n + 1",
                      "count": {"output": "count", "at": 0}, "count_minus": 1},
                     {"name": "count", "kind": "scalar", "dtype": "I64", "result": True, "hidden": True,
                      "elements": 1}]}
    f.update(kw)
    f.update({"_file": "metrics.json", "_module": "metrics", "_path": "metrics.beta"})
    return f


def checked(f):
    del gen._PROBLEMS[:]
    ok = fn.check_function(gen, f)
    return ok, list(gen._PROBLEMS)


def test_a_count_source_sits_on_the_frame(repo):
    # F0 `function_plan_make`: a data output's count comes from a hidden output held on the call's frame, never from
    # one that goes to the result word
    _, found = checked(beta())
    assert any("count names a hidden, non-data output on the call's frame" in x for x in found), found


def good():
    """beta with a count output on the frame, every word apart."""
    f = beta()
    f["outputs"] = [{"name": "score", "kind": "scalar", "dtype": "F64", "pack": {"address": 2}},
                    {"name": "curve", "kind": "data", "dtype": "F64", "pack": {"address": 3}, "bound": "n + 1",
                     "count": "result", "count_minus": 1},
                    {"name": "per_row", "kind": "array", "dtype": "F32", "shape": "[n]", "result": True,
                     "capacity": {"int": 1}}]
    f["dims"] = {"n": {"int": 0}, "k": None}
    return f


def test_a_good_function(repo):
    f = good()
    ok, found = checked(f)
    assert ok and found == [], found
    assert f["_request"]["prefix"] == "XFAM" and (f["_request"]["addresses"], f["_request"]["ints"],
                                                  f["_request"]["floats"]) == (4, 3, 1)


def test_an_operation_list_in_a_comment_is_read_as_the_list(repo):
    # lane w1434: a list only this generator reads stands in a comment, which no library's key holds
    entry = repo / "core" / "x_entry.mojo"
    entry.write_text(ENTRY.replace("comptime XFAM_OPERATIONS", "# comptime XFAM_OPERATIONS"))
    ok, found = checked(good())
    assert ok and found == [], found
    entry.write_text(entry.read_text().replace(";1 beta p", ""))
    assert any("operation 1 is not listed by XFAM_OPERATIONS" in x for x in checked(good())[1])
    # the laws' two lists stand so
    for rel, prefix in (("core/special_tails_entry.mojo", "SPECIAL_TAILS"), ("core/stats_dist_entry.mojo", "STATS_DIST")):
        text = (ROOT / "src" / rel).read_text()
        assert text.count('\n# comptime %s_OPERATIONS = "0 ' % prefix) == 1, rel


RULE_ZERO = [
    ("unknown function key", {"aliases": []}, "unknown key 'aliases'"),
    ("operation not listed", {"entry": {"table": "mojolearn.xfam.v1", "operation": 2,
                                        "host": "core/x_entry.mojo xfam_entry_v1", "layout": "descriptor"}},
     "operation 2 is not listed by XFAM_OPERATIONS"),
    ("counts disagree", {"entry": {"table": "mojolearn.xfam.v1", "operation": 1, "ints": 5,
                                   "host": "core/x_entry.mojo xfam_entry_v1", "layout": "descriptor"}},
     "ints 5, the entry file's XFAM_INTS 3"),
    ("unknown table", {"entry": {"table": "mojolearn.nope.v1", "operation": 0,
                                 "host": "core/x_entry.mojo xfam_entry_v1", "layout": "descriptor"}},
     "no `comptime <PREFIX>_ABI = \"mojolearn.nope.v1\"`"),
    ("entry function missing", {"entry": {"table": "mojolearn.xfam.v1", "operation": 0,
                                          "host": "core/x_entry.mojo xfam_entry_v2", "layout": "descriptor"}},
     "defines no `def xfam_entry_v2(`"),
    ("unknown layout", {"entry": {"table": "mojolearn.xfam.v1", "operation": 0,
                                  "host": "core/x_entry.mojo xfam_entry_v1", "layout": "stack"}}, "layout 'stack'"),
    ("float word past the request", {"params": [value(pack={"float": 1})]}, "float word 1; the request has 1"),
    ("dim and value in one word", {"params": [value(pack={"int": 0}, value="int", default=2,
                                                    kind_texts=["", "x", "x", "x", "x"])]}, "both go to int word 0"),
    ("a stage of the call", {"params": [value(stage="call")]}, "a function param's stage is"),
    ("estimator pack kind", {"params": [value(pack={"word": 3})]}, "packs int / float / address, not 'word'"),
    # (W2-GEN, audit-p3-f3b SN5: none_flag_word is a function param's too; ESTIMATOR_ONLY is pack_also / fresh_word)
    ("estimator-only keys", {"params": [value(fresh_word=2)]}, "fresh_word is an estimator param's"),
    # (W2-GEN: U8 is an array dtype now, ARRAY_DTYPE_MASK; U16 is none)
    ("array dtypes", {"arrays": [dict(good()["arrays"][0], dtypes=["Z99"]), good()["arrays"][1]]},
     "dtypes is a nonempty list"),
    ("labels need dtype_pack", {"arrays": [{k: v for k, v in good()["arrays"][0].items() if k != "dtype_pack"},
                                           good()["arrays"][1]]}, "gives dtype_pack"),
    ("shape symbol", {"arrays": [dict(good()["arrays"][0], shape="[m]"), good()["arrays"][1]]},
     "shape names 'm', not a symbol of dims"),
    ("array needs its address", {"arrays": [{k: v for k, v in good()["arrays"][0].items() if k != "pack"},
                                            good()["arrays"][1]]}, "packs its address"),
    ("surface placeholders", {"mismatch_text": "ValueError: {fn} {bogus}"}, "placeholder {bogus}"),
    ("scalar output shape", {"outputs": [{"name": "score", "kind": "scalar", "dtype": "F64", "shape": "[n]",
                                          "pack": {"address": 2}}]}, "a scalar output has no shape"),
    ("output pack or result", {"outputs": [{"name": "score", "kind": "scalar", "dtype": "F64"}]},
     "goes to its \"pack\""),
    ("data needs bound and count", {"outputs": [{"name": "c", "kind": "data", "dtype": "F64",
                                                 "pack": {"address": 3}}]}, "gives its \"bound\""),
    ("bound form", {"outputs": [{"name": "c", "kind": "data", "dtype": "F64", "pack": {"address": 3},
                                 "bound": "n plus 1", "count": "result"}]}, "bound is"),
    ("output kind", {"outputs": [{"name": "score", "kind": "tuple", "dtype": "F64"}]}, "kind 'tuple'"),
    ("output dtype", {"outputs": [{"name": "score", "kind": "scalar", "dtype": "labels", "result": True}]},
     "dtype 'labels'"),
    ("signature names", {"signature": ["y_true", "*", "p"]}, "names other values than the arrays and params"),
    ("takes_estimator", {"takes_estimator": True}, "takes_estimator is true exactly when"),
    ("missing fixture", {"fixture": "checks/oracle_fixtures/metrics/beta.oracle"}, "does not exist"),
    ("conformance refusal", {"conformance": {"refusal": {"param": "q", "kind": "str", "value": "x", "text": "t"}}},
     "refusal.param names a param"),
    ("command form", {"command": "beta()"}, "command is the command line"),
    ("retired python key", {"python": "metrics.beta"}, "unknown key 'python'"),
    ("fixed word kind", {"fixed": [{"word": 2, "value": 1}]}, "fixed word is {\"int\": k} / {\"float\": k}"),
    ("mode_word form", {"mode_word": {"int": 2}}, "mode_word is"),
    # (lane w813: a value object given in Python as another argument of the call)
    ("python_given names", {"python_given": {"y_true": {"state": "nope"}}}, "python_given is {<argument>"),
    ("python_given argument", {"python_given": {"nope": {"array": "y_true"}}}, "python_given is {<argument>"),
    ("python_given form", {"python_given": {"y_true": {"handle": "y_pred"}}}, "python_given is {<argument>"),
]


@pytest.mark.parametrize("what,change,want", RULE_ZERO, ids=[c[0] for c in RULE_ZERO])
def test_rule_zero_refuses(repo, what, change, want):
    f = good()
    f.update(change)
    _, found = checked(f)
    assert any(want in x for x in found), found


def words_function(**kw):
    f = good()
    f.update(entry={"table": "mojolearn.astro.v1", "operation": 23, "host": "core/astro_run.mojo astro_run_v1",
                    "layout": "words", "words": 8},
             dims={"n": {"word": 2}},
             params=[value(pack={"word": 4})],
             arrays=[{"name": "y_true", "role": "data", "dtypes": ["F64"], "shape": "[n]", "pack": {"word": 0}},
                     {"name": "y_pred", "role": "data", "dtypes": ["F64"], "shape": "[n]", "pack": {"word": 1}}],
             outputs=[{"name": "score", "kind": "scalar", "dtype": "F64", "pack": {"word": 3}}])
    f.update(kw)
    return f


def test_words_layout_and_counts_under_a_shorter_prefix(repo):
    f = words_function()
    ok, found = checked(f)
    assert found == [] and f["_request"]["prefix"] == "ASTRO" and f["_request"]["ints"] == 8
    _, found = checked(words_function(entry=dict(f["entry"], operation=24)))
    assert any("operation 24 is not below ASTRO's operation count 24" in x for x in found)
    _, found = checked(words_function(params=[value(pack={"int": 0})]))
    assert any("packs word, not 'int'" in x for x in found)
    _, found = checked(words_function(entry=dict(f["entry"], ints=3)))
    assert any("ints is a descriptor entry's count" in x for x in found)
    _, found = checked(words_function(params=[value(pack={"word": 8})]))
    assert any("word word 8; the request has 8" in x for x in found)


def test_estimator_packs_of_the_params(repo):
    # F0 CONTRACT DEVIATIONS 2: int k -> WORD_BITS k; float k -> WORD ints + k; word -> by its reading; address -> AUX
    req = {"ints": 3, "floats": 1, "layout": "descriptor"}
    assert fn.estimator_pack(value(pack={"int": 1}), req) == {"word_bits": 1}
    assert fn.estimator_pack(value(pack={"float": 0}), req) == {"word": 3}
    assert fn.estimator_pack(value(pack={"address": 2}), req) == {"aux": 2}
    assert fn.estimator_pack(value(pack={"word": 4}), req) == {"word": 4}
    assert fn.estimator_pack(value(pack={"word": 4}, value="int"), req) == {"word_bits": 4}
    assert fn.estimator_pack(value(pack={"word": 4}, truncate=True), req) == {"word_bits": 4}
    assert fn.estimator_pack({"name": "x"}, req) is None
    assert fn.param_words(req) == 4 and fn.param_words({"ints": 8, "floats": 0, "layout": "words"}) == 8


def write_file(repo, name, module, functions):
    d = repo / "core" / "schema" / "functions"
    d.mkdir(parents=True, exist_ok=True)
    clean = [{k: v for k, v in f.items() if not k.startswith("_")} for f in functions]
    (d / name).write_text(json.dumps({"module": module, "functions": clean}))


def test_several_files_one_module_and_a_path_twice(repo):
    alpha = dict(good(), name="alpha", entry=dict(good()["entry"], operation=0))  # (the schema's `python` key is retired: lane legacy-py)
    write_file(repo, "metrics_a.json", "metrics", [good()])
    write_file(repo, "metrics_b.json", "metrics", [alpha])
    del gen._PROBLEMS[:]
    out = fn.load_functions(gen, [], ABI)
    assert gen._PROBLEMS == [] and [f["_path"] for f in out] == ["metrics.beta", "metrics.alpha"]
    assert out[0]["_manifest"]["path"] == "metrics.beta"
    write_file(repo, "metrics_c.json", "metrics", [good()])
    del gen._PROBLEMS[:]
    fn.load_functions(gen, [], ABI)
    assert any("the public path metrics.beta is given twice" in x for x in gen._PROBLEMS)
    write_file(repo, "zz.json", "Metrics", [])
    del gen._PROBLEMS[:]
    fn.load_functions(gen, [], ABI)
    assert any("module is the public module" in x for x in gen._PROBLEMS)


def test_a_files_shared_words_are_written_into_its_functions():
    """lane w705b (tools/ops/function_schema_file.py): "shared" states once what a file's functions have in common: the
    keys every function has unless it states its own (its entry merged key by key) and the array and param specs named
    by a string; an unknown name, an unused spec and an unknown shared key are refused."""
    sys.path.insert(0, str(OPS))
    import function_schema_file as fsf
    doc = {"module": "stats.norm",
           "shared": {"function": {"devices": ["cpu"], "entry": {"table": "t.v1", "addresses": 8}},
                      "arrays": {"loc": {"role": "data"}}, "params": {"device": {"type": "device"}}},
           "functions": [{"name": "mean", "entry": {"operation": 0}, "arrays": ["loc"], "params": ["device"]},
                         {"name": "moment", "entry": {"operation": 7}, "devices": ["gpu"],
                          "arrays": [{"name": "order", "role": "data"}, "loc"], "params": ["device"]}]}
    out = fsf.expand(doc)
    assert "shared" not in out and "shared" in doc
    mean, moment = out["functions"]
    assert mean == {"name": "mean", "devices": ["cpu"], "entry": {"table": "t.v1", "addresses": 8, "operation": 0},
                    "arrays": [{"name": "loc", "role": "data"}], "params": [{"name": "device", "type": "device"}]}
    assert moment["devices"] == ["gpu"] and [a["name"] for a in moment["arrays"]] == ["order", "loc"]
    assert mean["arrays"][0] is not moment["arrays"][1]  # (each function its own specs)
    # (lane w765) a shared spec with the function's own keys over it, under its own name
    like = fsf.expand(dict(doc, functions=[{"name": "f", "arrays": [{"like": "loc", "name": "low", "doc": "d"}],
                                            "params": [{"like": "device", "default": 1}]}]))["functions"][0]
    assert like["arrays"] == [{"name": "low", "role": "data", "doc": "d"}]
    assert like["params"] == [{"name": "device", "type": "device", "default": 1}]
    # (lane w844) the arrays that go with the shared params: a function with params of its own has them only if it says so
    ufuncs = {"module": "m", "shared": {"function": {"params": ["casting"], "more_arrays": ["where"]},
                                        "arrays": {"x": {}, "where": {"role": "data"}, "outs": {"list": True}},
                                        "params": {"casting": {}}},
              "functions": [{"name": "f", "arrays": ["x"]}, {"name": "g", "arrays": ["x"], "params": []},
                            {"name": "h", "arrays": ["x"], "params": ["casting"],
                             "more_arrays": [{"like": "outs", "name": "out"}, "where"]}]}
    names = [[a["name"] for a in f["arrays"]] for f in fsf.expand(ufuncs)["functions"]]
    assert names == [["x", "where"], ["x"], ["x", "out", "where"]]
    assert all("more_arrays" not in f for f in fsf.expand(ufuncs)["functions"])
    # (lane w813) the outputs of another function of the file, each function its own
    twins = {"module": "m", "shared": {}, "functions": [{"name": "f", "outputs": [{"name": "y"}]},
                                                        {"name": "g", "outputs": {"like": "f"}}]}
    f, g = fsf.expand(twins)["functions"]
    assert g["outputs"] == [{"name": "y"}] and g["outputs"] is not f["outputs"]
    # (lane w889) what the entry reads on the device: "given" is the array's own dtypes, "host_read" takes the key away
    reads = {"module": "m", "shared": {"arrays": {"x": {"dtypes": ["F32", "F64"], "device_read": "given"}}},
             "functions": [{"name": "f", "arrays": ["x", {"like": "x", "name": "z", "dtypes": ["F64"]}]},
                           {"name": "g", "arrays": ["x", {"like": "x", "name": "n"}], "host_read": ["n"]}]}
    f, g = fsf.expand(reads)["functions"]
    assert [a.get("device_read") for a in f["arrays"]] == [["F32", "F64"], ["F64"]]
    assert [a.get("device_read") for a in g["arrays"]] == [["F32", "F64"], None] and "host_read" not in g
    lost = []
    fsf.expand(dict(reads, functions=[{"name": "f", "arrays": ["x"], "host_read": ["n"]}]), lost)
    assert any("host_read names 'n'" in w for w in lost), lost
    plain = {"module": "m", "functions": []}
    assert fsf.expand(plain) is plain
    for bad, want in ((dict(twins, functions=[{"name": "g", "outputs": {"like": "lost"}}]), "outputs is a list, or"),
                      (dict(twins, functions=[{"name": "g", "outputs": {"like": "g"}}]), "outputs is a list, or"),
(dict(doc, functions=[{"name": "f", "arrays": ["scale"]}]), "names 'scale'"),
                      (dict(doc, shared={"arrays": {"loc": {}, "lost": {}}, "params": {"device": {}}}), "used by no"),
                      (dict(doc, shared={"extra": {}}), "shared is an object")):
        wrong = []
        fsf.expand(bad, wrong)
        assert any(want in w for w in wrong), (want, wrong)
        with pytest.raises(ValueError):
            fsf.expand(bad)


def test_a_row_of_a_template_is_written_out_whole():
    """lane w745 (tools/ops/function_schema_file.py): a file with "template" and "row" has the template's functions with
    the row's words, its operation (base + stride * code + operation) and its shapes' request words; a word the row does
    not state and a function the template does not have are refused."""
    sys.path.insert(0, str(OPS))
    import function_schema_file as fsf
    shapes = [{"name": "dfn", "doc": "n"}, {"name": "dfd", "doc": "d"}, {"name": "nc", "doc": "c"}]
    row = {"name": "ncf", "title": "noncentral F", "code": 32, "shapes": shapes, "law": "L", "density": "D",
           "domain": "bad"}
    doc = {"module": "stats.ncf", "template": "stats_continuous", "row": row,
           "functions": [{"name": "cdf", "example": "E."}, {"name": "rvs"}]}
    out = fsf.expand(doc)
    assert "template" not in out and "row" not in out and "row" in doc
    cdf, rvs = out["functions"]
    assert cdf["entry"]["operation"] == 136 + 8 * 32 and rvs["entry"]["operation"] == 208 + 16 * 32 + 10
    # lane w822: the entry table by the law's range (core/law_ranges.mojo: codes 36 and 92 of this template)
    for code, tails, summary in ((35, "tails.v1", "distributions.v1"), (36, "tails.further.v1", "distributions.further.v1"),
                                 (91, "tails.further.v1", "distributions.further.v1"),
                                 (92, "tails.last.v1", "distributions.last.v1")):
        pair = fsf.expand(dict(doc, row=dict(row, code=code)))["functions"]
        assert [f["entry"]["table"] for f in pair] == ["mojolearn.special." + tails, "mojolearn.stats." + summary]
    assert cdf["signature"] == ["x", "dfn", "dfd", "nc", "loc", "scale", "*", "device"]
    assert [a["name"] for a in cdf["arrays"]] == ["x", "dfn", "dfd", "nc", "loc", "scale"]
    assert [a["pack"]["address"] for a in cdf["arrays"]] == [0, 1, 2, 5, 3, 4]
    # (lanes w889, w1279) every array of every method is read on the device, a fourth shape and a draw's parameters too
    assert all(a["device_read"] == a["dtypes"] for a in cdf["arrays"] + rvs["arrays"])
    four = fsf.expand(dict(doc, row=dict(row, shapes=shapes + [{"name": "z", "doc": "z"}])))["functions"][0]
    assert "z" in [a["name"] for a in four["arrays"]] and all(a["device_read"] == a["dtypes"] for a in four["arrays"])
    assert cdf["doc"].endswith(" Example: E.") and "<<" not in json.dumps(out)
    assert out["frozen"]["holds"] == ["dfn", "dfd", "nc", "loc", "scale", "device"]
    held = fsf.expand({"module": "stats.gamma", "template": "stats_fit", "functions": [{"name": "fit"}],
                       "row": {"name": "gamma", "title": "gamma", "code": 5, "shapes": shapes[:1], "estimate": "e",
                               "without_loc": "w", "without_scale": "v", "moments": "m"}})["functions"][0]
    assert held["signature"] == ["data", "dfn", "*", "f0", "floc", "fscale", "loc", "scale", "method", "censored", "device"]
    assert [(q["name"], q.get("none_flag_word"), q["pack"]) for q in held["params"][:1]] == [("dfn", 24, {"float": 5})]
    assert held["entry"]["operation"] == 5 and [o["name"] for o in held["outputs"]] == ["dfn", "loc", "scale"]
    # every row of the fits in the repo: the two functions at its distribution's code, no word left open, and a verify
    # test for every fit (lane w774: none is refused any more)
    # (stats_vonmises_fisher_fit.json is a fit of its own, no row of the template)
    rows = {path: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((OPS.parents[1] / "src/core/schema/functions").glob("stats_*_fit.json"))}
    rows = {path: doc_ for path, doc_ in rows.items() if doc_.get("template") == "stats_fit"}
    assert len(rows) == 109
    codes = set()
    for path, doc_ in rows.items():
        whole = fsf.expand(doc_)
        fit, nnlf = whole["functions"]
        assert (fit["name"], nnlf["name"]) == ("fit", "nnlf") and "<<" not in json.dumps(whole), path.name
        assert nnlf["entry"]["operation"] == fit["entry"]["operation"] + 256, path.name
        codes.add(fit["entry"]["operation"])
        assert "verify_none" not in fit["conformance"] and "verify_none" not in nnlf["conformance"], path.name
    assert codes == set(range(6)) | set(range(13, 105)) | set(range(116, 127))
    # the further discrete laws: a third shape in slot 4, nine methods, each at its own operation
    laws = [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((OPS.parents[1] / "src/core/schema/functions").glob("stats_*.json"))]
    laws = [doc_ for doc_ in laws if doc_.get("template") == "stats_discrete"]
    # (lane w808: poisson_binom and the two noncentral hypergeometric laws stand after the integral laws' codes)
    assert sorted(doc_["row"]["code"] for doc_ in laws) == list(range(11)) + [22, 23, 24]
    for doc_ in laws:
        whole = fsf.expand(doc_)
        assert "<<" not in json.dumps(whole), doc_["module"]
        pmf = whole["functions"][0]
        assert (pmf["name"], pmf["entry"]["operation"]) == ("pmf", 872 + 8 * doc_["row"]["code"] + 4), doc_["module"]
        wanted = {0: 0, 1: 1, 2: 2, 3: 4, 4: 7}  # (a fourth shape after the compute entry's address)
        assert [a["pack"]["address"] for a in pmf["arrays"][:-1]] == [wanted[k] for k in range(len(pmf["arrays"]) - 1)]
        assert pmf["arrays"][-1]["name"] == "loc" and pmf["arrays"][-1]["pack"]["address"] == 3
    for bad, want in ((dict(doc, functions=[{"name": "fit"}]), "not one of the template"),
                      (dict(doc, row={k: v for k, v in row.items() if k != "law"}), "<<law>>"),
                      (dict(doc, template="none_such"), "template names a file")):
        with pytest.raises(ValueError, match=want):
            fsf.expand(bad)


def test_the_distributions_of_a_case_file_are_written_out_into_cases():
    """lane w745: each row of a method is one case at the entry's parameters, with its own derivation where it states
    one; a row of the wrong length and an unknown method are refused; the file's own cases follow."""
    sys.path.insert(0, str(OPS))
    import function_schema_file as fsf
    own = {"function": "stats.expon.rvs"}
    entry = {"name": "expon", "at": {"loc": 1.0}, "why": "w", "cdf": [[[1.0, 2.0], [0.0, 0.5], 1e-3, "own"]],
             "stats": [["mk", [2.0, 6.0], 0]], "support": [[1.0, "inf"]], "rvs": [[0, 1.5, 0]],
             "expect": [[{"func": "log", "ub": 3.0, "conditional": True}, 0.5, 0]], "nnlf": [[[0.0, 1.0], [2.0], 2.0, 0]],
             "fit": [[[1.0, 3.0], {"floc": 0.0}, {"loc": 0.0, "scale": 2.0}, 0], [[1.0], {}, "ValueError: no", 0]]}
    out = fsf.expand_cases({"source": "s", "distributions": [entry], "cases": [own]})
    assert "distributions" not in out and out["cases"][-1] is own
    cdf, stats, support, rvs = out["cases"][:4]
    assert cdf["function"] == "stats.expon.cdf" and cdf["fixture"] == "own" and stats["fixture"] == "w"
    assert [(a["key"], a["shape"], a["data"]) for a in cdf["arrays"]] == [("x", [2], [1.0, 2.0]), ("loc", [], [1.0])]
    assert cdf["expect"] == [{"name": "result", "shape": [2], "values": [0.0, 0.5], "tolerance": 1e-3}]
    assert [e["name"] for e in stats["expect"]] == ["mean", "kurtosis"]
    assert [e["values"] for e in support["expect"]] == [[1.0], ["inf"]]
    assert rvs["values"] == [{"key": "random_state", "kind": "int", "integer": 0}]
    expect, nnlf, fit, no = out["cases"][4:8]
    assert expect["values"] == [{"key": "func", "kind": "str", "text": "log"},
                                {"key": "conditional", "kind": "bool", "integer": 1}]
    assert [(a["key"], a["data"]) for a in expect["arrays"]] == [("loc", [1.0]), ("ub", [3.0])]
    assert [(a["key"], a["data"]) for a in nnlf["arrays"]] == [("theta", [0.0, 1.0]), ("x", [2.0])]
    assert [a["key"] for a in fit["arrays"]] == ["data"] and [e["name"] for e in fit["expect"]] == ["loc", "scale"]
    assert fit["values"] == [{"key": "floc", "kind": "float", "number": 0.0}] and fit["refusal"] is None
    assert no["refusal"] == "ValueError: no" and no["expect"] == []
    for bad in ({"cdf": [[1.0, 2.0]]}, {"levy": [[1.0, 2.0]]}):
        with pytest.raises(ValueError):
            fsf.expand_cases({"distributions": [dict({"name": "expon"}, **bad)]})


def test_a_law_is_asked_at_arrays_of_loc_and_scale_from_its_standard_answers():
    """lane w1345: "located" derives a case of each method at two elements of loc and scale by the location-scale identity, after the
    file's own cases; its "rows" become no case of their own; the points give back the very z; a discrete law moves by loc alone."""
    sys.path.insert(0, str(OPS))
    import function_schema_file as fsf
    expon = {"name": "expon", "at": {}, "pdf": [[[-1.0, 1.0], [0.0, 0.25], 0]], "logcdf": [[[3.0], [-0.5], 0]], "ppf": [[[0.0, 0.5], [0.0, 4.0], 0]],
             "mean": [[1.0, 0]], "var": [[2.0, 0]], "median": [[0.7, 0]], "support": [[0.0, "inf"]], "entropy": [[1.0, 0]], "rvs": [[0, 0.5, 0]],
             "fit": [[[1.0, 3.0], {"floc": 0.0}, {"loc": 0.0, "scale": 2.0}, 0]]}
    count = {"name": "geom", "at": {"p": 0.5}, "grid": {"k": [1.0], "q": [0.5], "only": ["pmf", "ppf", "mean", "var"],
                                                        "answers": {"pmf": [0.5], "ppf": [1.0], "mean": 2.0, "var": 2.0},
                                                        "rtol": {"pmf": 0, "ppf": 0, "mean": 0, "var": 0}}}
    own = {"function": "stats.expon.cdf"}
    out = fsf.expand_cases({"source": "s", "cases": [own], "located": {"from": [], "why": "w", "rows": [expon, count]}})["cases"]
    assert out[0] is own and "located" not in out[0]

    def of(name):
        return [({a["key"]: a["data"] for a in c["arrays"]}, {e["name"]: e["values"] for e in c["expect"]}, c) for c in out[1:]
                if c["function"] == "stats." + name]
    (arrays, answers, _case), = of("expon.pdf")
    z = [(x - l) / s for x, l, s in zip(arrays["x"], arrays["loc"], arrays["scale"])]
    assert z == [1.0, 1.0] and arrays["scale"] == [2.0, 0.5] and answers == {"result": [0.125, 0.5]}
    (arrays, answers, _case), = of("expon.logcdf")
    assert [(x - l) / s for x, l, s in zip(arrays["x"], arrays["loc"], arrays["scale"])] == [3.0, 3.0] and answers["result"] == [-0.5, -0.5]
    assert of("expon.ppf")[0][1] == {"result": [9.0, -1.0]} and of("expon.mean")[0][1] == {"result": [3.0, -2.5]}
    assert of("expon.var")[0][1] == {"result": [8.0, 0.5]} and of("expon.support")[0][1] == {"low": [1.0, -3.0], "high": ["inf", "inf"]}
    assert of("expon.stats")[0][1] == {"mean": [3.0, -2.5], "variance": [8.0, 0.5]}
    # E x^2 at loc 1, scale 2: 1 + 4 + 4 * 3; at loc -3, scale 1/2: 9 - 3 + 3 / 4
    assert of("expon.moment")[0][1] == {"result": [17.0, 6.75]}
    square, within = of("expon.expect")
    assert square[1] == {"result": [17.0, 6.75]}
    assert within[1] == {"result": [3.0, -2.5]} and all(l < a < u for l, a, u in zip(within[0]["lb"], [3.0, -2.5], within[0]["ub"]))
    assert {v["key"] for v in within[2]["values"]} == {"func", "conditional"}
    (arrays, answers, case), = of("expon.rvs")
    assert (arrays, answers) == ({"loc": [1.0], "scale": [2.0]}, {"result": [2.0]}) and case["values"][0]["tuple"] == [1]
    assert of("geom.pmf")[0][:2] == ({"k": [3.0, -2.0], "p": [0.5], "loc": [2.0, -3.0]}, {"result": [0.5, 0.5]})
    assert of("geom.ppf")[0][1] == {"result": [3.0, -2.0]} and of("geom.mean")[0][1] == {"result": [4.0, -1.0]}
    assert not of("geom.expect") and not of("geom.median") and not of("geom.fit")
    (guesses, censored) = of("expon.fit")
    given = {v["key"]: v.get("number") for v in guesses[2]["values"]}
    assert given == {"floc": 0.0, "loc": 0.0, "scale": 2.5} and guesses[1] == {"loc": [0.0], "scale": [2.0]}
    assert censored[0] == {"data": ["-inf", 3.0, 3.0, "inf"]} and censored[1]["scale"] == [2.0]
    assert abs(censored[1]["loc"][0] - 1.6) < 1e-12 and "censored" in {v["key"] for v in censored[2]["values"]}
    for bad in ({"why": "w"}, {"from": [], "why": "w", "more": 1}, {"from": ["function_conformance_none_such.json"], "why": "w"}):
        with pytest.raises(ValueError, match="located"):
            fsf.expand_cases({"cases": [], "located": bad})


def test_an_accuracy_grid_is_written_out_into_cases():
    """lane w831: a "grid" is one case a method at its one set of points, held to the file's relative error of the method or the
    entry's own; a discrete law's points are named k; answers that are missing, or not filled in yet, are refused."""
    sys.path.insert(0, str(OPS))
    import function_schema_file as fsf
    rtol = dict({m: 1e-12 for m in fsf.GRID_X + fsf.GRID_K + fsf.GRID_Q + fsf.GRID_PLAIN + ("sk",)}, atol_sk=1e-13)
    answers = {"pdf": [1.0, 0.5], "cdf": [0.0, 0.5], "ppf": [2.0], "mean": 3.0, "sk": [0.0, 6.0]}
    entry = {"name": "expon", "at": {"loc": 1.0}, "why": "w",
             "grid": {"x": [1.0, 2.0], "q": [0.5], "only": list(answers), "rtol": {"ppf": 1e-9}, "answers": answers}}
    out = fsf.expand_cases({"source": "s", "grid": {"rtol": rtol}, "distributions": [entry]})
    assert set(out) == {"source", "cases"}
    by = {c["function"]: c for c in out["cases"]}
    assert set(by) == {"stats.expon." + m for m in ("pdf", "cdf", "ppf", "mean", "stats")}
    assert [(a["key"], a["data"]) for a in by["stats.expon.cdf"]["arrays"]] == [("x", [1.0, 2.0]), ("loc", [1.0])]
    assert by["stats.expon.cdf"]["expect"] == [
        {"name": "result", "shape": [2], "values": [0.0, 0.5], "tolerance": 0, "rtol": 1e-12}]
    assert by["stats.expon.ppf"]["expect"][0]["rtol"] == 1e-9
    assert [(e["name"], e["values"], e["tolerance"]) for e in by["stats.expon.stats"]["expect"]] == [
        ("skewness", [0.0], 1e-13), ("kurtosis", [6.0], 1e-13)]
    count = {"name": "zipf", "at": {"a": 2.0}, "why": "w", "grid": {"k": [1.0], "q": [0.5], "answers": {
        "pmf": [0.6], "logpmf": [-0.5], "cdf": [0.6], "sf": [0.4], "ppf": [1.0], "mean": "inf", "var": "nan", "sk": ["nan", "nan"]}}}
    out = fsf.expand_cases({"grid": {"rtol": rtol}, "distributions": [count]})["cases"]
    assert [c["arrays"][0]["key"] for c in out[:5]] == ["k", "k", "k", "k", "q"] and out[5]["expect"][0]["values"] == ["inf"]
    for bad in ({"answers": "FILL mpmath"}, {"answers": dict(answers, cdf="FILL scipy")}, {"answers": {"pdf": [1.0, 0.5]}},
                {"answers": dict(answers, cdf=[0.0])}, {"k": [1.0]}):
        with pytest.raises(ValueError, match="grid"):
            fsf.expand_cases({"grid": {"rtol": rtol}, "distributions": [dict(entry, grid=dict(entry["grid"], **bad))]})
    call = ["stats.f", "w", {}, {}, {"result": 1.0}, {"rtol": 1e-9, "atol": 1e-300}]
    expect = fsf.expand_cases({"calls": [call]})["cases"][0]["expect"][0]
    assert (expect["tolerance"], expect["rtol"]) == (1e-300, 1e-9)
    with pytest.raises(ValueError):
        fsf.expand_cases({"calls": [call[:5] + [{"relative": 1e-9}]]})


def test_the_calls_of_a_case_file_are_written_out_into_cases():
    """lane w765: a row is one case: nested lists give an array's and an answer's shape, a {"list": ..} an array list, a
    keyword's kind its JSON type; a text in place of the answers is the refusal; a malformed row is refused."""
    sys.path.insert(0, str(OPS))
    import function_schema_file as fsf
    row = ["stats.f", "w", {"a": [[1, 2, 3], [4, 5, 6]], "samples": {"list": [[1], [2, 3]]}},
           {"axis": None, "n": 2, "keepdims": True, "p": 0.5, "limits": [0, 1], "tail": "left"},
           {"result": [[1.0], [2.0]], "count": 3}, 1e-12]
    out = fsf.expand_cases({"source": "s", "calls": [row, ["stats.f", "no", {}, {}, "ValueError: no"]]})
    assert "calls" not in out
    case, no = out["cases"]
    assert [(a["key"], a["shape"], a["rows"], a["cols"], a["data"]) for a in case["arrays"]] == [
        ("a", [2, 3], 2, 3, [1, 2, 3, 4, 5, 6]), ("samples", [1], 1, 0, [1]), ("samples", [2], 2, 0, [2, 3])]
    assert [v["kind"] for v in case["values"]] == ["None", "int", "bool", "float", "numbers", "str"]
    assert [(e["name"], e["shape"], e["values"]) for e in case["expect"]] == [
        ("result", [2, 1], [1.0, 2.0]), ("count", [], [3])]
    assert case["refusal"] is None and no["refusal"] == "ValueError: no" and no["expect"] == []
    # (audit w765b: rows that judge nothing, or whose nested lists are ragged, are refused, not written out)
    for bad in (["stats.f", "w", {}, {}], ["stats.f", "w", {}, {}, {"result": 1.0}], ["stats.f", "w", {}, {}, {}, 0],
                ["stats.f", "w", {}, {}, ""], ["stats.f", "w", {}, {}, {"result": 1.0}, None],
                ["stats.f", "w", {}, {}, {"result": 1.0}, -1], ["stats.f", "w", {"a": [[1], [2, 3]]}, {}, {"result": 1.0}, 0],
                ["stats.f", "w", {}, {}, {"result": [[1.0], [2.0, 3.0]]}, 0],
                ["stats.f", "w", {"a": {"lists": [1]}}, {}, {"result": 1.0}, 0]):
        with pytest.raises(ValueError):
            fsf.expand_cases({"calls": [bad]})


def test_a_frozen_form_holds_every_function_s_arguments():
    """lane w656 (T9), lane w705b: a file's "frozen" (FILE_KEYS' note) holds names every function takes, in one order,
    a function's own arguments (none, one or several) among them; a function without them or in another order, an own
    required argument after them, an unknown key, an empty holds list or a top-level module is refused."""
    def doc(holds, sigs, module="stats.norm", **extra):
        frozen = dict({"holds": holds, "doc": "A frozen normal distribution."}, **extra)
        return {"module": module, "frozen": frozen,
                "functions": [{"name": "f%d" % k, "signature": s} for k, s in enumerate(sigs)]}
    good_sigs = [["x", "loc", "scale", "*", "device"], ["q", "loc", "scale", "*", "device"],
                 ["loc", "scale", "*", "device"], ["loc", "scale", "size", "random_state", "*", "device"]]
    late = doc(["loc", "scale", "device"], [["loc", "scale", "x", "*", "device"]])
    late["functions"][0]["arrays"] = [{"name": "x"}]
    del gen._PROBLEMS[:]
    assert fn.frozen_problems(gen, doc(["loc", "scale", "device"], good_sigs), "w") == ["loc", "scale", "device"]
    assert gen._PROBLEMS == []
    assert fn.frozen_problems(gen, {"module": "m", "functions": []}, "w") is None
    for bad, want in ((doc(["scale", "loc", "device"], good_sigs), "but its signature is"),
                      (doc(["df", "loc", "device"], good_sigs), "but its signature is"),
                      (late, "its required argument x stands after"),
                      (doc(["loc", "scale", "device"], [["loc", "size", "scale", "*", "device"]]),
                       "its own argument size stands between"),
                      (doc(["loc", "scale", "device"], good_sigs, extra_key=1), "extra_key"),
                      (doc([], good_sigs), "nonempty list"),
                      (doc(["loc", "scale", "device"], good_sigs, module=""), "top-level module")):
        del gen._PROBLEMS[:]
        fn.frozen_problems(gen, bad, "w")
        assert any(want in x for x in gen._PROBLEMS), (want, gen._PROBLEMS)
    del gen._PROBLEMS[:]


def test_table_emission(repo):
    f = good()
    f["params"] = [value(pack={"int": 1}, value="int", default=2, kind_texts=["", "x", "x", "x", "x"])]
    f["outputs"][2] = {k: v for k, v in f["outputs"][2].items() if k != "capacity"}  # int 1 is the param's
    f["fixed"] = [{"float": 0, "value": 0.5}]
    ok, found = checked(f)
    assert found == [], found
    texts = NamedTexts()
    params = fn.params_lines(gen, 0, f, texts)
    for want in ('    var e = SchemaEstimator("beta", -1, 0, 4)', '    e.function = String("")',
                 "    e.devices = 3", "    e.modes = 2", "    e.fixed_index.append(3)", "    e.fixed_value.append(0.5)",
                 "    p0.pack = SCHEMA_PACK_WORD_BITS", "    p0.index = 1", "    e.params.append(p0^)"):
        assert want in params, want
    layout = fn.layout_lines(gen, 0, f, ABI, texts)
    for want in ('    var lay = FunctionLayout(String("beta"), String("metrics.beta"), String("mojolearn.xfam.v1"), '
                 "1, 0, 4, 3, 1)",
                 '    lay.dims.append(String("n"))', "    lay.dim_slots.append(0)", "    lay.dim_slots.append(-1)",
                 '    var a0 = FunctionArraySpec(String("y_true"), FUNCTION_DTYPE_F64 | FUNCTION_DTYPE_LABELS, 1, 1, 0)',
                 "    a0.dim0 = 0",
                 "    a0.dtype_slot = 2", "    a0.finite_text = String(SCHEMA_TEXT_FN_METRICS_BETA_Y_TRUE_FINITE_TEXT)",
                 '    var a1 = FunctionArraySpec(String("y_pred"), FUNCTION_DTYPE_F32, 0, FUNCTION_RANK_1_OR_2, 1)',
                 "    a1.dim1 = 1",
                 '    var o0 = FunctionOutputSpec(String("score"), 0, 1, 0, 2)',
                 '    var o1 = FunctionOutputSpec(String("curve"), 2, 1, 1, 3)', "    o1.bound_dim = 0",
                 "    o1.bound_add = 1", "    o1.count_output = -1", "    o1.count_minus = 1",
                 '    var o2 = FunctionOutputSpec(String("per_row"), 1, 0, 1, -1)', "    o2.from_result = True",
                 "    o2.dim0 = 0", "    lay.devices = 3", "    return lay^"):
        assert want in layout, want
    assert "    a1.dim0 = 0" in layout and "    lay.result_object = True" not in layout
    # lane w55-fn-verify-tables (2026-12-13): the table is PACKED; fn.mojo_text is its INDEX (count, indexes,
    # the paths' text and directory, the readers that decode a function's rows), no statement and no text constant
    text = fn.mojo_text(gen, [f])
    assert "SCHEMA_HASH" not in text  # (lane w1113: the hash of the whole schema is core/member_schema_hash.mojo's alone)
    for want in ("comptime FUNCTION_SCHEMA_COUNT = 1",
                 "comptime FUNCTION_INDEX_METRICS_BETA = 0", 'comptime _PATHS: StaticString = "metrics.beta"',
                 'comptime _PATH_PLACES: StaticString = "000000012"',
                 "def function_schema_path(index: Int) -> String:", "def function_schema_find(name: String) -> Int:",
                 "def function_schema_params(index: Int) raises -> SchemaEstimator:",
                 "    return schema_decode_estimator(function_schema_row(index, True))",
                 "def function_schema_layout(index: Int) raises -> FunctionLayout:",
                 "    var layout = function_layout_decode(function_schema_row(index, False))",
                 # lane w755: a row of another build's module is refused by the path it carries
                 "    if layout.path != function_schema_path(index):", "    return layout^",
                 # the reach line tools/ops/capi_split.py FUNCTION_LAYOUT_RE reads (path -> route table)
                 '# FunctionLayout(String("beta"), String("metrics.beta"), String("mojolearn.xfam.v1")'):
        assert want in text, want
    assert "SCHEMA_TEXT_" not in text and "comptime _T0" not in text and "def _params_0" not in text
    # THE ROWS: the same statements, packed (the real gen.Texts pool resolved to the texts), read back by the Python
    # mirror of the Mojo reader: the layout row gives the constructor's words and every statement's field in order,
    # the params row the estimator schema's own record (tools/ops/gen_member_schema.py `unpack_estimator`)
    pool_texts = gen.Texts("_T")
    bodies = (fn.params_lines(gen, 0, f, pool_texts), fn.layout_lines(gen, 0, f, ABI, pool_texts))
    pool_texts.prove()
    named = gen.text_resolver(pool_texts)
    packing = fn.FunctionPacking(gen)
    pool = packing.pr.Pool()
    params_row = packing.params_row(bodies[0], named, pool)
    layout_row = packing.layout_row(bodies[1], named, pool)
    struct_name, head, ops = packing.unpacked_layout(layout_row, pool.packed())
    assert struct_name == "FunctionLayout" and head == ["beta", "metrics.beta", "mojolearn.xfam.v1", 1, 0, 4, 3, 1]
    assert [value for key, value in ops if key == "dims"][0] == "n" and ("devices", 3) in ops
    arrays = [value for key, value in ops if key == "arrays"]
    assert arrays[0][0] == "FunctionArraySpec" and arrays[0][1] == ["y_true", 2 | 64, 1, 1, 0]
    assert ("dim0", 0) in arrays[0][2] and ("dtype_slot", 2) in arrays[0][2]
    assert arrays[1][1] == ["y_pred", 1, 0, 12, 1]  # FUNCTION_DTYPE_F32, FUNCTION_RANK_1_OR_2: core's own values
    outputs = [value for key, value in ops if key == "outputs"]
    assert [o[1][0] for o in outputs] == ["score", "curve", "per_row"] and ("from_result", True) in outputs[2][2]
    assert ("bound_dim", 0) in outputs[1][2] and ("count_output", -1) in outputs[1][2]
    stamp, estimator = gen.unpack_estimator(packing.schema_layout, params_row, pool.packed())
    assert stamp == packing.schema_stamp and estimator[0] == "SchemaEstimator" and estimator[1][0] == "beta"
    assert ("fixed_index", 3) in estimator[2] and ("fixed_value", 0.5) in estimator[2]
    assert [value[1][0] for key, value in estimator[2] if key == "params"]  # its params, each a SchemaParam record
    # a function whose entry table no unit's rows file routes is the front's; the single form and the split form name
    # every owner; the decoder is the layout's own
    owners = fn.function_owners(gen, [f], units=[])
    assert owners == [(fn.FRONT_OWNER, [0])]
    single = fn.rows_single_text(gen, packing.pr, owners, 1)
    assert 'comptime _OWNERS: StaticString = "000"' in single and "function_schema_rows_front(row, params)" in single
    split = fn.rows_split_text(gen, packing.pr, owners, 1)
    assert "SEAM_FUNCTION_SCHEMA_ROWS" in split and "def function_schema_row(index: Int, params: Bool)" in split
    for text in (single, split):
        assert 'comptime _ROWS_AT: StaticString = "0000"' in text and "    var row = _row_at(_ROWS_AT, index)" in text
    groups = packing.ps.packed_groups([0], lambda i, group_pool: [packing.params_row(bodies[0], named, group_pool),
                                                                 packing.layout_row(bodies[1], named, group_pool)],
                                      lambda i: "metrics.beta")
    rows = fn.rows_text(packing.pr, fn.FRONT_OWNER, groups, [f], [0])
    for want in ("comptime _P0: StaticString = ", "comptime _E0: StaticString = ", "comptime _L0: StaticString = ",
                 "def function_schema_rows_front(row: Int, params: Bool) raises -> PackedText:",
                 "            return packed_text(_E0, _P0)", "        return packed_text(_L0, _P0)"):
        assert want in rows, want
    decoder = packing.decoder_text()
    assert "comptime FUNCTION_LAYOUT_STAMP = %d" % packing.stamp in decoder
    assert "def function_layout_decode(row: PackedText) raises -> FunctionLayout:" in decoder
    assert "def _array_spec(mut r: PackedReader, owner: String) raises -> FunctionArraySpec:" in decoder
    header = fn.c_text(gen, [f], 7)
    assert '#define MOJOLEARN_FN_METRICS_BETA "metrics.beta"' in header and " *   output curve " in header


def test_a_function_added_to_one_unit_changes_no_other_units_rows_module(repo):
    # lane w755: a rows module numbers its functions among themselves; only the index modules hold the table index. The
    # table [a0, b0, a1] and the same with one function of unit a put in the middle: unit b's module is the same bytes
    pr = fn.packed_statements().packed_rows

    def module(owner, paths, indexes):
        functions = [{"_path": p} for p in paths]
        groups = [("pool", [("E " + paths[i], "L " + paths[i]) for i in indexes])]
        return fn.rows_text(pr, owner, groups, functions, indexes)
    before, after = ["a0", "b0", "a1"], ["a0", "anew", "b0", "a1"]
    assert module("b", before, [1]) == module("b", after, [2])
    assert module("a", before, [0, 2]) != module("a", after, [0, 1, 3])
    text = module("a", after, [0, 1, 3])
    assert "    if row == 2:" in text and "_E3" not in text and "index ==" not in text
    owners = [("front", []), ("a", [0, 1, 3]), ("b", [2])]
    # (ROW_NUMBER_WIDTH digits a function: 4 since the metricsfn rows module passed 1,000 functions, 2026-12-23)
    assert fn._owner_letters(gen, owners, 4) == "001001002001" and fn._row_numbers(gen, owners, 4) == "0000000100000002"
    # a number the directory's digits cannot hold is refused, never cut
    most = 10 ** fn.ROW_NUMBER_WIDTH
    assert fn._row_numbers(gen, [("a", list(range(most)))], most).endswith("9999")
    with pytest.raises(gen.SchemaError):
        fn._row_numbers(gen, [("a", list(range(most + 1)))], most + 1)


def test_fixed_int_bits_and_mode_word(repo):
    f = good()
    f["fixed"] = [{"int": 2, "value": -1}]
    f["arrays"][0] = {k: v for k, v in f["arrays"][0].items() if k != "dtype_pack"}
    f["arrays"][0]["dtypes"] = ["F64"]
    f["mode_word"] = {"int": 2, "identical": 1, "fast": 0}
    _, found = checked(f)
    assert any("both go to int word 2" in x for x in found)
    f["fixed"] = [{"int": 1, "value": -1}]
    f["outputs"][2] = {k: v for k, v in f["outputs"][2].items() if k != "capacity"}
    _, found = checked(f)
    assert found == [], found
    lines = fn.params_lines(gen, 0, f, NamedTexts())
    assert "    e.fixed_value.append(bitcast[DType.float64](Int64(-1)))" in lines
    assert "    e.mode_word = 2" in lines and "    e.mode_identical = bitcast[DType.float64](Int64(1))" in lines


def test_path_names_refuse_a_collision():
    a = {"_path": "a_b.c"}
    b = {"_path": "a.b_c"}
    with pytest.raises(gen.SchemaError):
        fn.path_names(gen, [a, b])
    assert fn.path_names(gen, [a]) == ["A_B_C"]


def test_manifest_and_conformance(repo):
    f = good()
    checked(f)
    m = fn.manifest_function(gen, f)
    assert [s["name"] for s in m["signature"]] == ["y_true", "y_pred", "p"]
    assert m["signature"][2] == {"name": "p", "array": False, "keyword_only": True}
    assert m["params"][0]["keyword_only"] is True and m["params"][0]["name"] == "p"
    # lane RECONCILE: "[n] or [n,k]" is the rank range [1, 2] (3 is a real rank under ABI 9); cast_from (all four
    # when not given) and inplace are an adapter's to know
    assert m["arrays"][1] == {"name": "y_pred", "role": "y_pred", "dtypes": ["F32"], "cast": "F32",
                              "cast_from": ["F32", "F64", "I32", "I64"], "shape": "[n] or [n,k]", "rank": [1, 2],
                              "optional": False, "inplace": False, "order": "C"}  # "order": lane AUDIT-P3-F9 SHARED NEED A (wave-1 wiring)
    assert [o["name"] for o in m["outputs"]] == ["score", "curve", "per_row"]
    assert m["outputs"][1] == {"name": "curve", "kind": "data", "dtype": "F64", "shape": None, "rank": 1,
                               "conditional": False}
    case = fn.conformance_entry(gen, f)
    # lane P3-W1B (the W1b brief, item 8): the cases travel inline; the oracle path is provenance ("source") only
    assert case["owes_case"] is True and case["cases"] == [] and case["source"] is None and case["twice"] is True
    lane_case = {"function": "metrics.beta", "fixture": "bindings/mojolearn/metrics.py:1",
                 "arrays": [{"key": "y_true", "dtype": "F64", "rows": 2, "data": [1.0, 2.0]}],
                 "expect": [{"name": "score", "values": [0.5]}], "refusal": None}
    inline = fn.conformance_entry(gen, f, [lane_case])
    assert inline["owes_case"] is False and inline["cases"] == [{
        "source": "bindings/mojolearn/metrics.py:1", "values": [],
        "arrays": [{"key": "y_true", "dtype": "F64", "rows": 2, "data": [1.0, 2.0]}],
        "expect": [{"name": "score", "values": [0.5]}], "refusal": None}]
    assert case["refusal"] == {"param": "p", "kind": "str", "value": "bogus", "stage": "construct",
                               "text": "TypeError: no 'bogus'"}
    assert case["unknown_keyword"] == "TypeError: beta() got an unexpected keyword argument 'bogus'"
    assert case["data_outputs"] == ["curve"]
    assert fn.conformance_entry(gen, dict(f, c_pending="NotImplementedError: later")) == {
        "function": "metrics.beta", "skip": "c_pending"}


def test_a_function_without_a_succeeding_case_takes_its_verify_lane_call(repo):
    # w5-glcm (the runners' "LEFT: its stated refusal needs values no succeeding case gives"): the first plain core
    # verify lane's call is the succeeding case; a lane naming a {verify_dir} path, making a state or expecting a refusal
    # is not; a function with a succeeding case of its own takes none
    f = good()
    checked(f)
    arrays = [{"key": "y_true", "dtype": "F64", "rows": 2, "data": [1.0, 2.0]}]
    lanes = [{"name": "l.file", "function": "metrics.beta", "values": [{"key": "p", "kind": "str",
                                                                         "text": "{verify_dir}/x"}], "arrays": arrays,
              "verify": {}, "expect_refusal": ""},
             {"name": "l.refused", "function": "metrics.beta", "values": [], "arrays": arrays, "verify": {},
              "expect_refusal": "ValueError: no"},
             {"name": "l.plain", "function": "metrics.beta", "values": [], "arrays": arrays, "verify": {},
              "expect_refusal": ""}]
    entry = fn.conformance_entry(gen, f, (), (), lanes)
    assert entry["owes_case"] is False and entry["cases"] == [{
        "source": "the core verify lane l.plain: its call succeeds, twice with the same bits (the core verify "
                  "compares its digest)", "values": [], "arrays": arrays, "expect": [], "refusal": None}]
    refused = {"function": "metrics.beta", "fixture": "x:1", "arrays": arrays, "refusal": "TypeError: no"}
    assert len(fn.conformance_entry(gen, f, [refused], (), lanes)["cases"]) == 2
    own = {"function": "metrics.beta", "fixture": "x:1", "arrays": arrays, "expect": [], "refusal": None}
    assert len(fn.conformance_entry(gen, f, [own], (), lanes)["cases"]) == 1


def test_hidden_outputs(repo):
    # the curves' totals (F0 SHARED NEEDS F1): a hidden output on the frame counts a data output; it is no output of
    # the function's (manifest, header) but is in the layout
    f = good()
    f["outputs"][0] = {"name": "score", "kind": "scalar", "dtype": "F64", "result": True}
    f["outputs"][1] = dict(f["outputs"][1], count={"output": "totals", "at": 1})
    f["outputs"].append({"name": "totals", "kind": "scalar", "dtype": "I64", "pack": {"address": 2},
                         "hidden": True, "elements": 2})
    _, found = checked(f)
    assert found == [], found
    assert [o["name"] for o in fn.manifest_function(gen, f)["outputs"]] == ["score", "curve", "per_row"]
    assert " *   output totals" not in fn.c_text(gen, [f], 7)
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    for want in ("    o1.count_output = 3", "    o1.count_at = 1", "    o3.hidden = True", "    o3.elements = 2",
                 "    o0.from_result = True"):
        assert want in layout, want
    f["outputs"][1]["count"] = {"output": "totals", "at": 2}
    _, found = checked(f)
    assert any("holding element 2" in x for x in found)
    f["outputs"][1]["count"] = {"output": "totals", "at": 0}
    f["outputs"][3]["pack"] = {"address": 0}
    _, found = checked(f)
    assert any("both go to address word 0" in x for x in found)


def test_lanes_cases_header(repo):
    f = good()
    checked(f)
    (repo / "capi" / "tests" / "function_conformance_f1.json").write_text(json.dumps({"cases": [
        {"function": "metrics.beta", "fixture": "sklearn r2_score docstring",
         "values": [{"key": "p", "kind": "float", "number": 2.0},
                    {"key": "w", "kind": "numbers", "tuple": [1, 2]}],
         "arrays": [{"key": "y_true", "dtype": "F64", "rows": 2, "cols": 0, "data": [3.0, "nan"]},
                    {"key": "y_pred", "dtype": "F32", "rows": 2, "data": [2.5, 0.0]}],
         "expect": [{"name": "score", "values": [0.948608137044967], "tolerance": 1e-6}]},
        {"function": "metrics.beta", "fixture": "x.py:1", "refusal": "ValueError: no"}]}))
    del gen._PROBLEMS[:]
    cases = fn.load_cases(gen, [f])
    assert gen._PROBLEMS == [] and len(cases) == 2
    # (lane thin2-core: the C runner reads these cases from the case file, capi/tests/function_cases_load.h; the
    # generated function_conformance.h and cases_c_text are gone) the inline form the X record carries, as data
    first, second = (fn.inline_case(c) for _name, c in cases)
    assert first["arrays"][0]["data"] == [3.0, "nan"] and first["values"][1]["tuple"] == [1, 2]
    assert first["source"] == "sklearn r2_score docstring" and "column" not in first
    assert second["refusal"] == "ValueError: no" and second["values"] == [] and second["arrays"] == []
    assert not hasattr(fn, "cases_c_text") and not hasattr(fn, "CASES_OUT")
    (repo / "capi" / "tests" / "function_conformance_f9.json").write_text(json.dumps({"cases": [
        {"function": "metrics.nope", "fixture": "x"},
        {"function": "metrics.beta", "fixture": "x", "arrays": [{"key": "a", "dtype": "F64", "rows": 3,
                                                                 "data": [1.0]}]}]}))
    del gen._PROBLEMS[:]
    fn.load_cases(gen, [f])
    assert any("metrics.nope" in x for x in gen._PROBLEMS)
    assert any("holds 1 elements, rows x cols is 3" in x for x in gen._PROBLEMS)


def test_cli_check():
    # a function's "command" (lane legacy-py: was the retired "python" key's CLI form) is checked against the shipped
    # adapter's commands (the template's CLI_COMMANDS / CLI_SELECTORS); a function without one has nothing to check
    f = good()
    assert fn.cli_problems([f]) == []
    assert fn.cli_problems([dict(f, command="python -m mojolearn verify")]) == []
    found = fn.cli_problems([dict(f, command="python -m mojolearn no-such-command")])
    assert any("no command 'no-such-command'" in x for x in found), found
    found = fn.cli_problems([dict(f, command="python -m mojolearn verify --no-such-flag")])
    assert any("no flag '--no-such-flag'" in x for x in found), found


def test_function_params_take_the_pass3_readings(repo):
    est = {"name": "estimator", "type": "estimator", "value": "estimator", "default": None, "required": True,
           "stage": "construct", "doc": "E.", "kind_texts": ["TypeError: e"] * 4 + ["TypeError: none"],
           "roles": ["regressor"], "role_text": "ValueError: {nested} is no {role}"}
    f = good()
    f.update(params=[value(), est], signature=["estimator", "y_true", "y_pred", "*", "p"], takes_estimator=True)
    _, found = checked(f)
    assert found == [], found
    m = fn.manifest_function(gen, f)
    assert m["takes_estimator"] is True and m["params"][0]["reading"] == "estimator"


def wide(**kw):
    """The F0 audit's contract keys (p3-f0-audit-RESULT.md, the contract table) and ABI 9 ranks on one function: a
    symbol a param gives (dim_params, fft's n), a rank-3 and a rank-0 array, cast_from / min_rows / inplace, an
    array output sized "m // 2 + 1", two outputs on one param's value (`when`), a lent text and a lent value's
    count. Every word apart: ints 0 b, 1 m, 2 n, 3 norm, 4 text length, 5 weights count, 6 / 7 capacities;
    addresses 0 x, 1 out_buf, 2 program, 3 weights, 4 spectrum, 5 full, 6 total."""
    ints = ["", "TypeError: i", "TypeError: i", "TypeError: no {repr}", "TypeError: no None"]
    f = {"name": "gamma", "doc": "G.",
         "signature": ["x", "out_buf", "*", "n", "norm", "program", "weights"],
         "devices": ["cpu"], "modes": ["identical"],
         "entry": {"table": "mojolearn.yfam.v1", "operation": 1, "host": "core/y_entry.mojo yfam_entry_v1",
                   "layout": "descriptor"},
         "dims": {"b": {"int": 0}, "h": None, "w": None, "m": {"int": 1}},
         "dim_params": {"m": {"int": 2, "fallback": "h"}},
         "arrays": [{"name": "x", "role": "x", "dtypes": ["F32"], "cast": "F32", "cast_from": ["F64"],
                     "shape": "[b,h,w]", "pack": {"address": 0}, "min_rows": 1},
                    {"name": "out_buf", "role": "data", "dtypes": ["F64"], "shape": "[]", "pack": {"address": 1},
                     "inplace": True}],
         "params": [value("n", value="int", default=-1, kind_texts=ints, pack={"int": 2}),
                    value("norm", value="int", default=0, kind_texts=ints, pack={"int": 3}),
                    {"name": "program", "type": "program", "value": "str|None", "default": None,
                     "stage": "construct", "doc": "P.",
                     "kind_texts": ["TypeError: p", "TypeError: p", "TypeError: p", "", ""]},
                    {"name": "weights", "type": "number_list", "value": "list|None", "items": "number",
                     "default": None, "stage": "construct", "doc": "W.", "pack": {"address": 3},
                     "kind_texts": ["TypeError: w", "TypeError: w", "TypeError: w", "TypeError: w", ""]}],
         "texts": [{"param": "program", "address": 2, "length": {"int": 4}}],
         "aux_counts": [{"address": 3, "count": {"int": 5}}],
         "outputs": [{"name": "spectrum", "kind": "array", "dtype": "F64", "shape": "[m]", "bound": "m // 2 + 1",
                      "pack": {"address": 4}, "capacity": {"int": 6}, "when": {"int": 3, "equals": 0}},
                     {"name": "full", "kind": "array", "dtype": "F64", "shape": "[b,h,w]", "pack": {"address": 5},
                      "capacity": {"int": 7}, "when": {"int": 3, "not": 0}},
                     {"name": "total", "kind": "scalar", "dtype": "F64", "pack": {"address": 6}}]}
    f.update(kw)
    f.update({"_file": "fft.json", "_module": "fft", "_path": "fft.gamma"})
    return f


def test_f0_audit_keys_and_ranks(repo):
    f = wide()
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    for want in ("    lay.dim_param_slots.append(-1)", "    lay.dim_param_slots.append(2)",
                 "    lay.dim_fallback.append(1)",
                 '    var a0 = FunctionArraySpec(String("x"), FUNCTION_DTYPE_F32, 0, 3, 0)', "    a0.dim0 = 0",
                 "    a0.dim1 = 1", "    a0.axes.append(2)", "    a0.cast_from = FUNCTION_DTYPE_F64",
                 "    a0.min_rows = 1",
                 '    var a1 = FunctionArraySpec(String("out_buf"), FUNCTION_DTYPE_F64, -1, 0, 1)', "    a1.inplace = True",
                 '    var o0 = FunctionOutputSpec(String("spectrum"), 1, 1, 1, 4)', "    o0.dim0 = 3",
                 "    o0.bound_div = 2", "    o0.bound_add = 1", "    o0.when_slot = 3", "    o0.when_value = 0",
                 '    var o1 = FunctionOutputSpec(String("full"), 1, 1, 3, 5)', "    o1.axes.append(2)",
                 "    o1.when_equal = False",
                 '    lay.texts.append(FunctionTextSpec(String("program"), 2, 4))',
                 "    lay.aux_count_index.append(3)", "    lay.aux_count_slot.append(5)"):
        assert want in layout, want
    assert sum(1 for x in layout if x.startswith("    lay.dim_param_slots.append(")) == 4
    assert "    o0.bound_dim = 3" not in layout and "    a1.dim0 = 0" not in layout
    m = fn.manifest_function(gen, f)
    assert (m["arrays"][0]["rank"], m["arrays"][0]["cast_from"], m["arrays"][1]["rank"],
            m["arrays"][1]["inplace"]) == (3, ["F64"], 0, True)
    assert [o["conditional"] for o in m["outputs"]] == [True, True, False]
    assert [o["rank"] for o in m["outputs"]] == [1, 3, 0]
    assert fn.shape_dims("[a,b,c,d,e,f,g,h,i]") is None and fn.shape_dims("[a,b,c,d,e,f,g,h]")[0] == 8


def test_w682a_overwrite_array(repo):
    # lane w682a (nn.init's tensor): an inplace array the entry writes whole is emitted with `overwrite`, which the
    # core reads to lend a buffer without converting the caller's values in (core/function_call.mojo)
    f = wide(arrays=[wide()["arrays"][0], dict(wide()["arrays"][1], overwrite=True)])
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert "    a1.inplace = True" in layout and "    a1.overwrite = True" in layout
    assert "    a0.overwrite = True" not in layout
    # lane w682b: the manifest carries it for the adapters that lend a fresh buffer (R, MATLAB, Lean: nothing copied
    # in for an overwrite array, one copy for any other in-place array); absent on every other array
    m = fn.manifest_function(gen, f)
    assert m["arrays"][1].get("overwrite") is True and "overwrite" not in m["arrays"][0]


def test_w701b_device_write_array(repo):
    # an inplace array whose entry writes device memory too: emitted for the core (`_device_views`), no adapter fact
    # (its dtype word is int 8: `wide` fills the entry's eight, 0 .. 7, so this entry's request has nine)
    (repo / "core" / "y_entry.mojo").write_text(YENTRY.replace("YFAM_INTS = 8", "YFAM_INTS = 9"))
    f = wide(arrays=[wide()["arrays"][0], dict(wide()["arrays"][1], device_write=True, dtype_pack={"int": 8})])
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert "    a1.device_write = True" in layout and "    a0.device_write = True" not in layout
    assert "device_write" not in fn.manifest_function(gen, f)["arrays"][1]


def test_w880_device_read_array(repo):
    # an array whose entry reads device memory in the listed dtypes: emitted as their mask (`_device_views`), no adapter
    # fact; refused for a dtype the array does not take, an array the entry writes, no dtype word, a finite rule
    (repo / "core" / "y_entry.mojo").write_text(YENTRY.replace("YFAM_INTS = 8", "YFAM_INTS = 9"))
    first = dict(wide()["arrays"][0], dtype_pack={"int": 8})
    entry = dict(wide()["entry"], device="core/y_entry.mojo yfam_entry_v1")
    taken = ["F32"]

    def with_first(devices=("cpu", "gpu"), **keys):
        return wide(devices=list(devices), entry=entry, arrays=[dict(first, **keys), wide()["arrays"][1]])
    f = with_first(device_read=taken)
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert "    a0.device_read = FUNCTION_DTYPE_F32" in layout
    assert not any("a1.device_read" in line for line in layout)
    assert not any("finite_text is read there" in str(p) for p in
                   checked(with_first(device_read=taken, finite_text="ValueError: {name} must be finite"))[1])
    # (lane w910a) a function that lends keeps an output its buffer beside "entry_result"; one that does not may not
    for lent, refused in ((with_first(device_read=taken), False), (wide(), True)):
        found = checked(dict(lent, entry_result=True))[1]
        assert any("with entry_result every visible output" in str(p) for p in found) is refused, found
    # (lane w891) an array taking "labels" takes the four dtypes of numeric labels as given: it may read them there
    labels = dict(with_first(device_read=taken))
    labels["arrays"] = [dict({k: v for k, v in labels["arrays"][0].items() if k not in ("cast", "cast_from")},
                             dtypes=["labels"]), labels["arrays"][1]]
    assert not any("device_read lists dtypes" in str(p) for p in checked(labels)[1])
    # (lanes w923a, w928) a dtype the call casts from, and float32 where it casts to float64: lent as they are, widened there
    for keys, refused in (({"cast_from": ["I32"], "device_read": ["F64", "F32", "I32"]}, False),
                          ({"cast_from": ["I32"], "device_read": ["I64"]}, True)):
        found = checked(with_first(dtypes=["F64"], cast="F64", **keys))[1]
        assert any("device_read lists dtypes" in str(p) for p in found) is refused, found
    assert "device_read" not in fn.manifest_function(gen, f)["arrays"][0]
    # (lane w1424) an output may say that it is a record which always lies in host memory; the manifest and the layout do not hold it
    assert "host_record" in fn.OUTPUT_KEYS
    # (lane w1416) a record whose settings the entry reads on the host says how many copies that is: no row of the layout holds it
    record = with_first(device_read=taken, head_home=2)
    assert not any("head_home" in str(p) for p in checked(record)[1]) and "head_home" not in fn.manifest_function(gen, record)["arrays"][0]
    assert fn.layout_lines(gen, 0, record, ABI, NamedTexts()) == layout
    for keys, words in (({"device_read": taken, "head_home": True}, "head_home takes a count"), ({"head_home": 1}, "head_home takes a count"),
                        ({"device_read": True}, "device_read lists dtypes"), ({"device_read": []}, "device_read lists"),
                        ({"device_read": ["BF16"]}, "device_read lists dtypes"),
                        ({"device_read": taken, "inplace": True}, "device_read is for an array the entry only reads"),
                        # (lane w906: the core tests a lent float32 or complex64 array where it lies, no other dtype)
                        ({"device_read": ["F64"], "dtypes": ["F32", "F64"], "finite_text": "x"},
                         "a device_read array with a finite_text"),
                        ({"device_read": taken, "devices": ("cpu",)}, "device_read is for a function served on the gpu")):
        _ok, found = checked(with_first(**keys))
        assert any(words in str(x) for x in found), (keys, found)


def test_w746a_python_tuple_alone(repo):
    # lane w746 ("alone": the Python argument is item 0 by itself, or the tuple): carried by the manifest for the Python
    # adapter alone; any other value or key is refused
    def with_tuple(spec):
        return wide(arrays=[dict(wide()["arrays"][0], python_tuple=spec), wide()["arrays"][1]])
    for spec in ({"param": "x_or_xy", "item": 0}, {"param": "x_or_xy", "item": 0, "alone": True},
                 {"param": "x_or_xy", "item": 0, "alone": "each"}):  # ("each", lane w819: every item)
        f = with_tuple(spec)
        ok, found = checked(f)
        assert ok and found == [], found
        assert fn.manifest_function(gen, f)["arrays"][0]["python_tuple"] == spec
    for spec in ({"param": "x_or_xy", "item": 0, "alone": False}, {"param": "x_or_xy", "item": 0, "only": True},
                 {"param": "x_or_xy"}, {"param": "x_or_xy", "item": -1}):
        _ok, found = checked(with_tuple(spec))
        assert any("python_tuple is" in str(x) for x in found), spec


def test_w746a_other_languages_take_each_item_as_its_own_argument():
    # the arrays of a Python tuple argument are C arrays of their own names, so an adapter that does not read the word
    # gives each one its own argument: no template but Python's reads it
    templates = OPS / "adapter_templates"
    for name in ("cpp", "go", "julia", "lean", "matlab", "mojo", "r", "rust"):
        text = (templates / (name + "_template.py")).read_text()
        assert '"python_tuple"' not in text and "'python_tuple'" not in text, name


WIDE_RULE_ZERO = [
    ("device_write without inplace", {"arrays": [dict(wide()["arrays"][0], device_write=True), wide()["arrays"][1]]},
     "device_write takes true, on an inplace array"),
    ("device_write without its dtype word", {"arrays": [wide()["arrays"][0],
                                                        dict(wide()["arrays"][1], device_write=True)]},
     "a device_write array gives dtype_pack"),
    ("when on no param", {"outputs": [dict(wide()["outputs"][0], when={"int": 6, "equals": 0})]},
     "when reads int 6, which no param packs"),
    ("when form", {"outputs": [dict(wide()["outputs"][0], when={"int": 3})]}, "when is {\"int\": k"),
    ("dim_params fallback", {"dim_params": {"m": {"int": 2, "fallback": "z"}}}, "fallback 'z' is another symbol"),
    # (W2-GEN audit-p3-f6a N2: an aux_counts count int (wide's int 5) may feed dim_params; int 6 is a capacity)
    ("dim_params slot", {"dim_params": {"m": {"int": 6}}}, "reads int 6, which no param, fixed word or aux count packs"),
    ("lent text of a number", {"texts": [{"param": "n", "address": 2, "length": {"int": 4}}]},
     "param 'n' takes no str"),
    ("aux count of no lent value", {"aux_counts": [{"address": 2, "count": {"int": 5}}]},
     "address 2 is no param's"),
    # (W2-GEN, audit-p3-f3b SN3: an inplace array may be optional; lane w3-core 2026-12-12: it may be cast, written
    # back after the call, but never from complex128: the core writes back no complex cast, lane w3-audit)
    ("inplace cast", {"arrays": [wide()["arrays"][0], dict(wide()["arrays"][1], optional=True, cast="F64",
                                                           cast_from=["F32", "C128"])]},
     "an inplace array is never cast from C128"),
    ("cast_from without cast", {"arrays": [wide()["arrays"][0], dict(wide()["arrays"][1], inplace=None,
                                                                      cast_from=["F32"])]},
     "cast_from goes with cast"),
    # (lane w682a: "overwrite" only on one required inplace array, which the entry always writes whole)
    ("overwrite without inplace", {"arrays": [dict(wide()["arrays"][0], overwrite=True), wide()["arrays"][1]]},
     "overwrite takes true, on an inplace array"),
    ("overwrite optional", {"arrays": [wide()["arrays"][0], dict(wide()["arrays"][1], overwrite=True,
                                                                 optional=True)]},
     "an overwrite array is one required array"),
    ("array bound symbol", {"outputs": [dict(wide()["outputs"][0], bound="b // 2 + 1")]},
     "names its shape's first symbol"),
    ("rank above 8", {"arrays": [dict(wide()["arrays"][0], shape="[b,h,w,b,h,w,b,h,w]"), wide()["arrays"][1]]},
     "at most 8 axes"),
    ("rank-0 output", {"outputs": [dict(wide()["outputs"][1], shape="[]")]}, "an array output's shape is"),
]


def test_genfix_texts_list_and_part_of_a_param(repo):
    # lane GENFIX (pharmacometrics.simulate): a lent TEXTS value ("count") may be a list param's (a list of str);
    # without "count" a list param still lends no text
    listed = wide(texts=[{"param": "weights", "address": 2, "length": {"int": 4}, "count": {"int": 4}}])
    assert not any("takes no str" in x for x in checked(listed)[1])
    plain = wide(texts=[{"param": "weights", "address": 2, "length": {"int": 4}}])
    assert any("param 'weights' takes no str" in x for x in checked(plain)[1])
    # an optional array may be a C-only part of a PARAM's value (simulate's term arrays of `terms`), not in signature
    part = {"name": "weight_parts", "role": "data", "dtypes": ["F64"], "shape": "[h]", "pack": {"address": 7},
            "optional": True, "part_of": "weights"}
    f = wide(arrays=wide()["arrays"] + [part])
    found = checked(f)[1]
    assert not any("part_of names" in x for x in found) and not any("names other values" in x for x in found), found
    bad = wide(arrays=wide()["arrays"] + [dict(part, part_of="nothing")])
    assert any("part_of names another array or a param" in x for x in checked(bad)[1])


@pytest.mark.parametrize("what,change,want", WIDE_RULE_ZERO, ids=[c[0] for c in WIDE_RULE_ZERO])
def test_f0_audit_keys_rule_zero(repo, what, change, want):
    f = wide()
    f.update(change)
    _, found = checked(f)
    assert any(want in x for x in found), found


# ---- pass 3 wave 1 (lane W1C-GEN: F1 S1-S3, P3-F9 SN 5 / 7, audit-p3-f9 SN A, audit-new-signal SN 1)


def test_w1_complementary_outputs_share_a_buffer(repo):
    # lane P3-F1 S2: two outputs whose `when` are complementary on one int share their address and capacity int
    f = wide()
    f["outputs"] = [dict(f["outputs"][0]), dict(f["outputs"][1], pack={"address": 4}, capacity={"int": 6}),
                    f["outputs"][2]]
    ok, found = checked(f)
    assert ok and found == [], found
    same = wide()
    same["outputs"] = [dict(same["outputs"][0]), dict(same["outputs"][1], pack={"address": 4},
                                                      when={"int": 3, "equals": 0}), same["outputs"][2]]
    assert any("both go to address word 4" in x for x in checked(same)[1])
    # W2-GEN (tfr_array_multitaper): outputs whose "equals" values on one int all differ share the word too
    three = wide()
    three["outputs"] = [dict(three["outputs"][0], when={"int": 3, "equals": 0}),
                        dict(three["outputs"][1], pack={"address": 4}, capacity={"int": 6},
                             when={"int": 3, "equals": 1}),
                        dict(three["outputs"][1], name="third", pack={"address": 4}, capacity={"int": 6},
                             when={"int": 3, "equals": 2}), three["outputs"][2]]
    ok, found = checked(three)
    assert ok and found == [], found


def test_w1_u8_and_json_outputs(repo):
    # lane P3-F9 SN 5: U8 for an array / data output; "text": "json" carried to the manifest
    f = good()
    f["outputs"] = [f["outputs"][0], dict(f["outputs"][1], dtype="U8", text="json"), f["outputs"][2]]
    ok, found = checked(f)
    assert ok and found == [], found
    assert fn.manifest_function(gen, f)["outputs"][1]["text"] == "json"
    bad = good()
    bad["outputs"] = [dict(bad["outputs"][0], dtype="U8"), dict(bad["outputs"][1], text="json"), bad["outputs"][2]]
    found = checked(bad)[1]
    assert any("a scalar one of F32 / F64 / I32 / I64" in x for x in found) and any("text is json" in x for x in found)


def test_w1_array_order_rank_and_mismatch(repo):
    # audit-p3-f9 SN A3 (order F), P3-F9 SN 7 (rank_pack), P3-F1 S1 / S3 (mismatch_text, {got_shape})
    f = good()
    f["arrays"] = [dict(f["arrays"][0], shape_text="ValueError: {name} got shape {got_shape}"),
                   dict(f["arrays"][1], order="F", rank_pack={"int": 2},
                        mismatch_text={"n": "ValueError: {name} has {got} rows for {expected}"})]
    f["arrays"][0].pop("dtype_pack")
    f["arrays"][0]["dtypes"] = ["F64"]
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert "    a1.column_major = True" in layout and "    a1.rank_slot = 2" in layout
    assert "    a1.mismatch_dims.append(0)" in layout
    assert any(x.startswith("    a1.mismatch_texts.append(String(SCHEMA_TEXT_FN_METRICS_BETA_Y_PRED_MISMATCH_N")
               for x in layout)
    assert fn.manifest_function(gen, f)["arrays"][1]["order"] == "F"
    bad = good()
    bad["arrays"] = [bad["arrays"][0], dict(bad["arrays"][1], order="K", mismatch_text={"z": "x"})]
    found = checked(bad)[1]
    assert any("order is \"C\"" in x for x in found) and any("mismatch_text names 'z'" in x for x in found)


# ---- W2-GEN (the second wiring pass: the function audits' settled names, one spelling each)


def entry_fn(**kw):
    """An entry-minted function on yfam (ints 8: 0 rank, 1 .. 7 nothing yet; addresses 8): an any-rank array with its
    rank / extents words, an entry output of any rank and a list of fields."""
    f = wide()
    f.update({"dims": {"b": None}, "arrays": [{"name": "x", "role": "x", "dtypes": ["F32", "C64"], "cast": "F32",
                                               "cast_from": ["F64", "U8"], "shape": "[...]", "pack": {"address": 0},
                                               "rank_pack": {"int": 0}}],
              "params": [], "texts": [], "aux_counts": [], "signature": ["x"], "entry_result": True,
              "outputs": [{"name": "out", "kind": "data", "entry": True, "dtype": "C64", "shape": "[...]"},
                          {"name": "coeffs", "kind": "data", "entry": True, "list": True, "dtype": "F64"}]})
    f.pop("dim_params", None)
    f.update(kw)
    return f


def test_w2_entry_result_and_any_rank(repo):
    f = entry_fn()
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    for want in ('    var a0 = FunctionArraySpec(String("x"), FUNCTION_DTYPE_F32 | FUNCTION_DTYPE_C64, 0, '
                 'FUNCTION_RANK_ANY, 0)', "    a0.rank_slot = 0",
                 "    a0.cast_from = FUNCTION_DTYPE_F64 | FUNCTION_DTYPE_U8",
                 '    var o0 = FunctionOutputSpec(String("out"), 2, 11, FUNCTION_RANK_ANY, -1)', "    o0.by_entry = True",
                 "    lay.entry_result = True"):
        assert want in layout, want
    # "or_number" is a word of the call layout, on the row that has it alone (FunctionArraySpec.or_number)
    assert "    a0.or_number = True" not in layout
    assert "    a0.or_number = True" in fn.layout_lines(
        gen, 0, dict(f, arrays=[dict(f["arrays"][0], or_number=True)] + f["arrays"][1:]), ABI, NamedTexts())
    m = fn.manifest_function(gen, f)
    assert m["entry_result"] is True and m["arrays"][0]["rank"] == "any"
    assert m["outputs"][0]["rank"] == "any" and m["outputs"][1]["list"] is True
    # (lane w55-fn-verify-tables: the packed table names no word; the words a layout's statements hold are valued from
    # core/function_call.mojo when packed, and one it does not declare is refused there)
    words = fn.FunctionPacking(gen).names
    assert words["FUNCTION_DTYPE_C64"] == 2048 and words["FUNCTION_RANK_ANY"] == 13 and words["FUNCTION_DTYPE_U8"] == 16
    # extents_pack takes eight ints: 1 .. 8 is past yfam's 8 ints
    bad = entry_fn(arrays=[dict(entry_fn()["arrays"][0], extents_pack={"int": 1})])
    assert any("goes to int word 8; the request has 8" in x for x in checked(bad)[1])
    # every visible output is "entry" exactly when "entry_result"
    mixed = entry_fn(outputs=[entry_fn()["outputs"][0], {"name": "t", "kind": "scalar", "dtype": "F64",
                                                         "pack": {"address": 1}}])
    assert any("every visible output is \"entry\"" in x for x in checked(mixed)[1])
    assert any("entry_result takes true" in x for x in checked(entry_fn(entry_result={"address": 13}))[1])
    # F3a's plain any-rank array (W2-CORE's map: declared shape kept, rank + extents words)
    plain = entry_fn(dims={"n": None}, arrays=[dict(entry_fn()["arrays"][0], shape="[n,n]", any_rank=True,
                                                    extents_pack={"int": 0}, rank_pack={"int": 0})])
    assert any("both go to int word 0" in x for x in checked(plain)[1])
    lone = entry_fn(dims={"n": None}, arrays=[dict(entry_fn()["arrays"][0], shape="[n,n]", any_rank=True)])
    assert any("gives rank_pack and extents_pack" in x for x in checked(lone)[1])


def test_w998_signature_marks_states_and_device_answers(repo):
    # lane w998 (the node core): the three things a Session's function node reads that the generator writes.
    # 1. an ARRAY the function writes in place is ">@name" in the signature's arguments, a list of them ">@+name"
    #    (autograd/function_bind.mojo `_put_written`); `wide`'s second array, out_buf, is one
    f = wide()
    parts = fn.signature_text(f).split(";")
    assert len(parts) == 4, parts  # (no output is a state: four parts, as before)
    assert ">@out_buf" in parts[0].split(","), parts[0]
    assert ">out_buf" not in parts[0].split(","), parts[0]
    listed = wide(arrays=[wide()["arrays"][0], dict(wide()["arrays"][1], list=True)])
    assert ">@+out_buf" in fn.signature_text(listed).split(";")[0].split(",")
    # (lane w1214a: a last list is "@*name", every array left by position, unless the reference takes it as ONE argument:
    # one array or a tuple of them ("or_array"), or the schema's "python_list")
    for key, mark in ((None, "@*"), ("or_array", "@|"), ("python_list", "@+")):
        last = dict(beta()["arrays"][1], list=True, **({key: True} if key else {}))
        text = fn.signature_text(beta(arrays=[beta()["arrays"][0], last])).split(";")[0].split(",")
        assert text == ["@y_true", mark + "y_pred", "*", "p"], text
    # 2. the FIFTH part: the visible outputs that are states (kind "state", or "handle_of"); a hidden one is left out
    g = entry_fn()
    g["outputs"] = g["outputs"] + [{"name": "splitter", "kind": "scalar", "dtype": "I64", "handle_of": "KFold"},
                                   {"name": "program", "kind": "state"},
                                   {"name": "kept", "kind": "state", "hidden": True}]
    five = fn.signature_text(g).split(";")
    assert len(five) == 5 and five[4] == "splitter,program", five
    assert fn.signature_text(entry_fn()).count(";") == 3
    # (lane w1362, audit w1391) the SECOND part: the outputs a tuple-bunch unpacks into; a bunch that is one "list" is the
    # output itself, and its part is empty, as with no bunch at all
    names = [o["name"] for o in entry_fn()["outputs"]]
    pair = {"name": "Pair", "tuple": names}
    assert fn.signature_text(entry_fn()).split(";")[1] == ""
    assert fn.signature_text(dict(entry_fn(), python_bunch=pair)).split(";")[1] == ",".join(names)
    alone = dict(pair, tuple=names[:1], list=True)
    assert fn.signature_text(dict(entry_fn(), python_bunch=alone)) == fn.signature_text(entry_fn())
    # 3. "device_answers": {"int": k}, on a function whose entry mints its RESULT: FunctionLayout.answers_slot
    h = entry_fn(device_answers={"int": 7})
    ok, found = checked(h)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, h, ABI, NamedTexts())
    assert "    lay.answers_slot = 7" in layout
    bare = entry_fn()  # (the check reads the entry's words, which the layout is written from)
    assert checked(bare) == (True, [])
    plain = fn.layout_lines(gen, 0, bare, ABI, NamedTexts())
    assert not any("lay.answers_slot" in line for line in ([plain] if isinstance(plain, str) else plain))
    assert any("device_answers is {\"int\": k} of a function with \"entry_result\": true" in x
               for x in checked(wide(device_answers={"int": 7}))[1])
    assert any("device_answers is {\"int\": k}" in x for x in checked(entry_fn(device_answers={"int": -1}))[1])
    assert any("device_answers is {\"int\": k}" in x for x in checked(entry_fn(device_answers=7))[1])
    # (int 0 is the array's rank word: a word taken twice is a problem named, and the function's lines may still be written)
    assert any("device_answers both go to int word 0" in x for x in checked(entry_fn(device_answers={"int": 0}))[1])
    # 4. lane w1026: "kept_output": {"int": k, "field": "<name>"}, on a function whose entry mints its RESULT:
    # FunctionLayout.kept_slot / kept_field; the field is no output of the function and no reserved name
    k = entry_fn(kept_output={"int": 7, "field": "spectra"})
    ok, found = checked(k)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, k, ABI, NamedTexts())
    assert "    lay.kept_slot = 7" in layout and '    lay.kept_field = String("spectra")' in layout
    assert not any("lay.kept_" in line for line in ([plain] if isinstance(plain, str) else plain))
    assert any("kept_output is {\"int\": k, \"field\": \"<name>\"}" in x
               for x in checked(wide(kept_output={"int": 7, "field": "spectra"}))[1])
    assert any("kept_output is {\"int\": k" in x for x in checked(entry_fn(kept_output={"int": 7}))[1])
    assert any("kept_output is {\"int\": k" in x for x in checked(entry_fn(kept_output={"int": 7, "field": "@kept"}))[1])
    assert any("kept_output both go to int word 0" in x  # (int 0 is the array's rank word)
               for x in checked(entry_fn(kept_output={"int": 0, "field": "spectra"}))[1])


def declared_fn(**kw):
    """`entry_fn` as a map of elements: one array of any shape in, one out."""
    return entry_fn(**dict({"outputs": [entry_fn()["outputs"][0]]}, **kw))


def test_w1260_a_row_declares_repeatable_and_elementwise(repo):
    # what mojolearn_function_describe answers the planner (core/function_call.mojo FUNCTION_REPEATABLE, _ELEMENTWISE):
    # a row with neither key, with the one, with both
    for keys, flags in (({}, []), ({"repeatable": True}, ["repeatable"]),
                        ({"repeatable": True, "elementwise": True}, ["repeatable", "elementwise"])):
        f = declared_fn(**keys)
        ok, found = checked(f)
        assert ok and found == [], found
        layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
        assert [x for x in layout if "lay.repeatable" in x or "lay.elementwise" in x] == ["    lay.%s = True" % x for x in flags]
        manifest = fn.manifest_function(gen, f)
        assert [x for x in ("repeatable", "elementwise") if x in manifest] == flags and all(manifest[x] is True for x in flags)
        # the packed row carries them, by the struct's own two fields
        packing = fn.FunctionPacking(gen)
        texts, pool = gen.Texts("_T"), packing.pr.Pool()
        lines = fn.layout_lines(gen, 0, f, ABI, texts)
        texts.prove()
        _, _, ops = packing.unpacked_layout(packing.layout_row(lines, gen.text_resolver(texts), pool), pool.packed())
        assert [key for key, held in ops if key in ("repeatable", "elementwise") and held is True] == flags


@pytest.mark.parametrize("seed, row, fixed", [
    ({"default": 0}, {}, True),  # a number
    ({"default": None, "none": 0}, {}, True),  # None is packed as a number, and the body cannot tell
    ({"default": None, "same_answer": True}, {}, True),
    ({"default": None}, {}, False),
    ({"default": None, "none": 0, "none_flag_word": 10}, {}, False),  # the body is told of None: its row has to say
    ({"default": None, "none": 0, "none_flag_word": 10}, {"unseeded": "fixed"}, True),
    ({"default": None, "none": 0, "forms": [{"accept": "none"}, {"accept": "int"}]}, {}, True),
    # lane w1455: a number left out and a None that is told apart: its row has to say (permutation_test_score's does)
    ({"default": 0, "forms": [{"accept": "none", "words": {"20": 0}}, {"accept": "int"}]}, {}, False),
    ({"default": 0, "forms": [{"accept": "none", "words": {"20": 0}}, {"accept": "int"}]}, {"unseeded": "fixed"}, True),
    ({"default": 0}, {"process_state": True}, False),
])
def test_w1455_what_a_seed_left_out_means(seed, row, fixed):
    assert fn.unseeded_fixed(dict(row, name="f", params=[dict(seed, name="random_state")])) is fixed
    # a parameter that only holds the word is no seed
    assert fn.unseeded_fixed({"name": "f", "params": [dict(seed, name="bin_seeding")]}) is False


R = {"repeatable": True}
RE = {"repeatable": True, "elementwise": True}
SEEDED = [value(name="random_state", type="number", default=None, none=0.0, value="int|None",
                kind_texts=["", "TypeError: p", "TypeError: p", "TypeError: p", ""], pack={"int": 7})]
DECLARED_WRONG = [
    ("a malformed repeatable", {"repeatable": "yes"}, "repeatable takes true"),
    ("false is left out", {"repeatable": False}, "repeatable takes true"),
    ("a malformed elementwise", {"repeatable": True, "elementwise": 1}, "elementwise takes true"),
    ("elementwise alone", {"elementwise": True}, "elementwise needs repeatable"),
    ("process state", dict(R, process_state=True), "repeatable and process_state exclude each other"),
    ("a seed", dict(R, params=SEEDED, signature=["x", "random_state"]), "takes random_state, which a draw is seeded by"),
    ("a generator by another name", dict(R, params=[dict(SEEDED[0], name="qrng")], signature=["x", "qrng"]),
     "takes qrng, which a draw is seeded by"),
    # audit w1260a: a draw that no seed's name says, and a file
    ("a draw without a seed's name", dict(R, params=[dict(SEEDED[0], name="n_resamples")], signature=["x", "n_resamples"]),
     "takes n_resamples, a setting of a draw"),
    ("a choice that draws", dict(R, params=[dict(SEEDED[0], name="init", type="enum", spellings={"k-means++": 0, "random": 1})],
                                 signature=["x", "init"]), "init='random' draws"),
    ("a choice that draws, in a union", dict(R, params=[{"name": "init", "type": "union", "stage": "construct", "forms": [
        {"accept": "none"}, {"accept": "spelling", "spellings": {"Randomized": 1}}]}], signature=["x", "init"]),
     "init='Randomized' draws"),
    ("a file", dict(R, params=[dict(SEEDED[0], name="source", type="ignored", path="read")], signature=["x", "source"]),
     "source is a file"),
    ("an object", dict(R, params=[{"name": "model", "type": "estimator", "stage": "construct"}], signature=["x", "model"]),
     "model takes an object"),
    ("an object in a union", dict(R, params=[{"name": "f", "type": "union", "forms": [{"accept": "none"}, {"accept": "estimator"}],
                                              "stage": "construct"}], signature=["x", "f"]), "f takes an object"),
    ("an array written by every call", dict(R, arrays=[dict(entry_fn()["arrays"][0], inplace=True)]),
     "every call writes the array x in place"),
    ("a state answered", dict(R, outputs=[{"name": "made", "kind": "state"}]), "the output made is an object"),
    ("a handle answered", dict(R, outputs=[{"name": "cv", "kind": "scalar", "dtype": "I64", "handle_of": "KFold"}]),
     "the output cv is an object"),
    ("a rank that is stated", dict(RE, dims={"n": None}, arrays=[dict(entry_fn()["arrays"][0], shape="[n]")]),
     "elementwise: x has the shape [n], not [...]"),
    ("one number answered", dict(RE, outputs=[dict(entry_fn()["outputs"][0], shape="[]")]),
     "elementwise: out has the shape [], not [...]"),
    ("no array taken", dict(RE, arrays=[], signature=[]), "elementwise: the function takes no array"),
]


@pytest.mark.parametrize("what,change,want", DECLARED_WRONG, ids=[c[0] for c in DECLARED_WRONG])
def test_w1260_what_the_row_says_against_its_declaration_is_refused(repo, what, change, want):
    # (`check_declared` alone: the same rows break other rules of `check_function` too)
    del gen._PROBLEMS[:]
    fn.check_declared(gen, declared_fn(**change), "row")
    assert any(want in x for x in gen._PROBLEMS), gen._PROBLEMS


def test_w1260_the_whole_check_reaches_the_declaration(repo):
    assert any("elementwise needs repeatable" in x for x in checked(declared_fn(elementwise=True))[1])
    assert any("repeatable takes true" in x for x in checked(declared_fn(repeatable=0))[1])


def test_w1301_a_row_declares_batched(repo):
    # what mojolearn_function_describe answers a transform (core/function_call.mojo FUNCTION_BATCHED) and what it then asks
    # by (`_batched_says`): a row without the key, with true (every array, every answer), with the mapping
    some = {"arrays": ["x"], "outputs": ["out"], "needs": ["x"], "unless": {"x": ["lm", True, 2]}, "ranks": {"x": 1}, "axes": "any"}
    said = ["array:x", "output:out", "needs:x", 'unless:x="lm"', "unless:x=true", "unless:x=2", "rank:x=1", "axes:any"]
    for keys, texts in (({}, None), ({"batched": True}, []), ({"batched": some}, said)):
        f = declared_fn(**keys)
        ok, found = checked(f)
        assert ok and found == [], found
        layout = [x for x in fn.layout_lines(gen, 0, f, ABI, NamedTexts()) if "lay.batched" in x]
        want = [] if texts is None else ["    lay.batched = True"] + [
            "    lay.batched_says.append(String(%s))" % gen.mojo_str(t) for t in texts]
        assert layout == want
        assert ("batched" in fn.manifest_function(gen, f)) == (texts is not None)
        assert fn.batched_says(f) == (texts or [])


OBJECT = [{"name": "f", "type": "union", "forms": [{"accept": "none"}, {"accept": "estimator"}], "stage": "construct"}]
BATCHED_WRONG = [
    ("a malformed batched", {"batched": "yes"}, "batched takes true, or a mapping"),
    ("process state", {"batched": True, "process_state": True}, "batched and process_state exclude each other"),
    ("a seed", dict(batched=True, params=SEEDED, signature=["x", "random_state"]), "takes random_state, which a draw is seeded by"),
    ("a file", dict(batched=True, params=[dict(SEEDED[0], name="source", type="ignored", path="read")], signature=["x", "source"]),
     "source is a file"),
    ("an array written by every call", dict(batched=True, arrays=[dict(entry_fn()["arrays"][0], inplace=True)]),
     "every call writes the array x in place"),
    ("a state answered", dict(batched=True, outputs=[{"name": "made", "kind": "state"}]), "the output made is an object"),
    ("no array taken", dict(batched=True, arrays=[], signature=[]), "batched: the function takes no array"),
    ("a mapping without outputs", {"batched": {"arrays": ["x"]}}, "names \"arrays\" and \"outputs\""),
    ("an unknown key", {"batched": {"arrays": ["x"], "outputs": ["out"], "when": {}}}, "names \"arrays\" and \"outputs\""),
    ("an array that is none", {"batched": {"arrays": ["y"], "outputs": ["out"]}}, "arrays names y, which is no array"),
    ("an output that is none", {"batched": {"arrays": ["x"], "outputs": ["y"]}}, "outputs names y, which is no visible output"),
    ("a needed argument that is none", {"batched": {"arrays": ["x"], "outputs": ["out"], "needs": ["t"]}},
     "needs names t, which is no array or param"),
    ("an excluded argument that is none", {"batched": {"arrays": ["x"], "outputs": ["out"], "unless": {"t": [1]}}},
     "unless names t, which is no argument"),
    ("excluded values that are no list", {"batched": {"arrays": ["x"], "outputs": ["out"], "unless": {"x": "lm"}}},
     "unless's values of x are a list"),
    ("ranks of another array", {"batched": {"arrays": ["x"], "outputs": ["out"], "ranks": {"y": 1}}}, "ranks gives each array"),
    ("axes without ranks", {"batched": {"arrays": ["x"], "outputs": ["out"], "axes": "any"}}, "axes takes \"any\", beside ranks"),
]


@pytest.mark.parametrize("what,change,want", BATCHED_WRONG, ids=[c[0] for c in BATCHED_WRONG])
def test_w1301_what_the_row_says_against_batched_is_refused(repo, what, change, want):
    del gen._PROBLEMS[:]
    fn.check_batched(gen, declared_fn(**change), "row")
    assert any(want in x for x in gen._PROBLEMS), gen._PROBLEMS


def test_w1301_batched_takes_an_object_and_needs_no_repeatable(repo):
    # (a solver's program is given to every problem alike: integrate.solve_ivp's fun; "repeatable" refuses such a row)
    del gen._PROBLEMS[:]
    fn.check_batched(gen, declared_fn(batched={"arrays": ["x"], "outputs": ["out"]}, params=OBJECT, signature=["x", "f"]), "row")
    assert gen._PROBLEMS == []
    assert any("batched takes true" in x for x in checked(declared_fn(batched=0))[1])  # (the whole check reaches it)


def test_w1260_an_optional_array_to_write_is_no_write_of_every_call(repo):
    # (a ufunc's out=: a node that is given one says "@inplace" in its own words and is never stamped)
    written = dict(entry_fn()["arrays"][0], name="out_", optional=True, inplace=True)
    del gen._PROBLEMS[:]
    fn.check_declared(gen, declared_fn(**dict(RE, arrays=[entry_fn()["arrays"][0], written], signature=["x", "out_"])), "row")
    assert gen._PROBLEMS == []


def test_w1260_a_file_declares_by_the_names_of_its_functions():
    sys.path.insert(0, str(OPS))
    import function_schema_file as fsf
    doc = {"module": "m", "functions": [{"name": "f"}, {"name": "g"}, {"name": "h"}],
           "declares": {"elementwise": ["f"], "repeatable": ["g"]}}
    out = fsf.expand(doc)
    assert "declares" not in out and "declares" in doc
    # h was added and nobody has read it: it declares nothing
    assert out["functions"] == [{"name": "f", "repeatable": True, "elementwise": True}, {"name": "g", "repeatable": True},
                                {"name": "h"}]
    # beside the file's shared words
    shared = fsf.expand(dict(doc, shared={"function": {"devices": ["cpu"]}}))["functions"]
    assert shared[0] == {"name": "f", "devices": ["cpu"], "repeatable": True, "elementwise": True} and "repeatable" not in shared[2]
    for said, want in (({"repeatable": ["lost"]}, "names lost, which is no function of the file"),
                       ({"elementwise": ["f"], "repeatable": ["f"]}, "names f twice"),
                       ({"repeatable": []}, "declares is"), ({"pure": ["f"]}, "declares is"), (["f"], "declares is"),
                       ({"repeatable": "f"}, "declares is")):
        with pytest.raises(ValueError, match=want):
            fsf.expand(dict(doc, declares=said))
    with pytest.raises(ValueError, match="names f, whose own row states it"):
        fsf.expand(dict(doc, functions=[{"name": "f", "repeatable": True}], declares={"repeatable": ["f"]}))


def test_w1260_the_distributions_declare_by_their_template():
    sys.path.insert(0, str(OPS))
    import function_schema_file as fsf
    folder = OPS.parents[1] / "src/core/schema/functions"

    def held(name):
        found = fsf.expand(json.loads((folder / name).read_text(encoding="utf-8")))["functions"]
        return ({f["name"] for f in found if f.get("elementwise")},
                {f["name"] for f in found if f.get("repeatable") and not f.get("elementwise")},
                {f["name"] for f in found if not f.get("repeatable")})
    maps = {"pdf", "logpdf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf", "mean", "var", "std", "median", "support", "stats",
            "entropy", "expect"}
    # confidence and order are read by value, for the whole call; a draw declares nothing
    assert held("stats_expon.json") == (maps, {"interval", "moment"}, {"rvs"})
    assert held("stats_expon_fit.json") == (set(), {"fit", "nnlf"}, set())
    discrete = {"pmf", "logpmf", "cdf", "sf", "ppf", "mean", "var", "std", "stats"}
    assert held("stats_zipf.json") == (discrete, set(), set())
    # (its p is a list of trials along the last axis: an element of the answer reads the whole list)
    assert held("stats_poisson_binom.json") == (set(), discrete, set())


def test_per_item_names_an_array_list_only(repo):
    # lane w630a (2026-12-23): the genfix4 "fields by key" form (per_item naming an earlier entry TEXT output, whose one
    # row was read_h5ad's `elements`) is deleted with that row (read_h5ad answers a SingleCellData, task L7): such a
    # per_item is refused, and no manifest output carries "fields_by_key"
    keys = {"name": "keys", "kind": "data", "entry": True, "dtype": "TEXT", "shape": "[...]"}
    fields = {"name": "elements", "kind": "data", "entry": True, "per_item": "keys", "dtype": "as_item"}
    assert any("per_item names an ARRAY LIST" in x for x in checked(entry_fn(outputs=[keys, fields]))[1])
    m = fn.manifest_function(gen, entry_fn(outputs=[keys]))["outputs"][0]
    assert "fields_by_key" not in m


def test_genfix_entry_decided_dtype(repo):
    # lane GENFIX (audit-p3-f1b, wiring-contracts NEEDED #1): an entry output whose dtype the entry decides per call
    # (metrics' int64 count or float score) is dtype "entry", code -1; refused on any output that is not an entry one
    f = entry_fn(outputs=[{"name": "score", "kind": "data", "entry": True, "dtype": "entry", "shape": "[...]"}])
    ok, found = checked(f)
    assert ok and found == [], found
    assert fn.output_code(gen, ABI, "entry") == -1
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert '    var o0 = FunctionOutputSpec(String("score"), 2, -1, FUNCTION_RANK_ANY, -1)' in layout
    plain = good()
    plain["outputs"] = [dict(plain["outputs"][0], dtype="entry")]
    assert any("dtype 'entry'" in x for x in checked(plain)[1])


def test_genfix3_float_form_value_word_is_a_float_slot(repo):
    # lane GENFIX3: a number form's "value" word below the entry's ints is an int slot (the core writes the Int64 of
    # the value there: AUDIT-W2-CORE, SchemaEstimator.int_words); expm_multiply's start named int 16 after ints 71
    def with_word(word):
        q = {"name": "q", "type": "union", "default": None, "stage": "construct", "value": "float|None", "doc": "Q.",
             "forms": [{"accept": "none", "words": {"2": 0}}, {"accept": "number", "words": {word: "value", "2": 1}}],
             "kind_texts": ["", "", "", "TypeError: q takes a number or None, got {repr}", ""]}
        return beta(params=[value(), q])
    message = "a number form's value word 1 is an int slot (the entry's ints are 3)"
    assert any(message in x for x in checked(with_word("1"))[1])
    assert not any("a number form's value word" in x for x in checked(with_word("3"))[1])


def test_w741_takes_estimator_counts_a_union_s_estimator_form(repo):
    # lane w741 (its test: w741a): brentq's f, least_squares' and solve_ivp's fun are unions whose "estimator" form
    # reads a state: such a function takes an estimator, as one with an "estimator" param does; a union without that
    # form does not. Before, only the param's own type was read, and takes_estimator: true was refused on them
    def with_forms(takes, *forms):
        q = {"name": "q", "type": "union", "default": None, "stage": "construct", "value": "float|None", "doc": "Q.",
             "forms": [{"accept": "none", "words": {"2": 0}}] + list(forms),
             "kind_texts": ["", "", "", "TypeError: q takes no str, got {repr}", ""]}
        f = beta(params=[value(), q], signature=["y_true", "y_pred", "*", "p", "q"])
        if takes is not None:
            f["takes_estimator"] = takes
        return checked(f)[1]
    message = "takes_estimator is true exactly when"
    state, number = {"accept": "estimator", "words": {"2": "handle"}}, {"accept": "number", "words": {"3": "value"}}
    assert not any(message in x for x in with_forms(True, state))
    assert any(message in x for x in with_forms(None, state))
    assert any(message in x for x in with_forms(True, number))
    assert not any(message in x for x in with_forms(None, number))


def test_genfix_fixed_length_array_output(repo):
    # lane GENFIX (pharmacometrics.npde's npde_tests "[11]"): an array output of a fixed length: rank 1, no symbol,
    # its rows the count (bound_add; dim0 stays -1)
    f = good()
    f["outputs"][2] = dict(f["outputs"][2], shape="[11]")
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert "    o2.bound_add = 11" in layout and not any(x.startswith("    o2.dim0") for x in layout)
    assert fn.output_rank(f["outputs"][2]) == 1 and fn.manifest_output(gen, f, f["outputs"][2])["rank"] == 1
    bounded = good()
    bounded["outputs"][2] = dict(bounded["outputs"][2], shape="[11]", bound="n")
    assert any("a count shape" in x for x in checked(bounded)[1])
    zero = good()
    zero["outputs"][2] = dict(zero["outputs"][2], shape="[0]")
    assert any("an array output's shape is" in x for x in checked(zero)[1])


def test_w2_shapes_ranks_and_dtypes(repo):
    assert fn.shape_dims("[...]") == (fn.RANK_ANY, []) and fn.RANK_ANY == 13 and fn.RANK_2_OR_3 == 14
    assert fn.shape_dims("[a,b] or [a,b,c]") == (fn.RANK_2_OR_3, ["a", "b", "c"])
    assert fn.shape_dims("[a,b] or [b,a,c]") is None
    assert fn.rank_word(fn.RANK_2_OR_3) == "FUNCTION_RANK_2_OR_3"
    assert fn.ARRAY_DTYPE_MASK["C64"] == 2048 and fn.ARRAY_DTYPE_MASK["text"] == 32 and fn.ARRAY_DTYPE_MASK["I8"] == 1024
    assert fn.output_code(gen, ABI, "TEXT") == 5 and fn.output_code(gen, ABI, "as_item") == -1
    f = good()
    f["arrays"] = [dict(f["arrays"][0], dtypes=["labels", "text"], shape="[n] or [n,k]"), f["arrays"][1]]
    f["arrays"][0].pop("cast")
    ok, found = checked(f)
    assert ok and found == [], found
    bad = good()
    bad["arrays"] = [dict(bad["arrays"][0], dtypes=["text"], shape="[n]"), bad["arrays"][1]]
    found = checked(bad)[1]
    assert any("a text array's shape is" in x for x in found) and any("never cast" in x for x in found)


def list_fn():
    """train_test_split-like: an ARRAY LIST and its per-item outputs, counted by a hidden frame output."""
    f = good()
    f["arrays"] = [{"name": "arrays", "role": "data", "dtypes": ["F32", "F64", "I32", "I64"], "shape": "[n] or [n,k]",
                    "pack": {"address": 0}, "list": True, "min_text": "At least one array required as input",
                    "same_rows": True}]
    f["signature"] = ["arrays", "*", "p"]
    f["outputs"] = [{"name": "train", "kind": "data", "dtype": "as_item", "per_item": "arrays", "bound": "n",
                     "count": {"output": "sizes", "at": 0}},
                    {"name": "sizes", "kind": "scalar", "dtype": "I64", "pack": {"address": 2}, "hidden": True,
                     "elements": 2}]
    return f


def test_w2_array_list_and_per_item(repo):
    f = list_fn()
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert "    a0.list = True" in layout and "    o0.per_item = 0" in layout
    # (Texts.add returns the constant as `String(<name>)`, as every other text line of the layout)
    assert "    a0.min_text = String(SCHEMA_TEXT_FN_METRICS_BETA_ARRAYS_MIN)" in layout
    # (a per_item output's rank is its item's: FUNCTION_RANK_ANY, W2-GEN 4fe259a59e output_rank; core/function_call.mojo
    # _per_item_fields takes each item view's rank, never the spec's)
    assert '    var o0 = FunctionOutputSpec(String("train"), 2, -1, FUNCTION_RANK_ANY, -1)' in layout
    m = fn.manifest_function(gen, f)
    assert m["arrays"][0]["list"] is True and m["arrays"][0]["min_items"] == 1 and m["outputs"][0]["per_item"] == "arrays"
    bad = list_fn()
    bad["arrays"] = [dict(bad["arrays"][0], list=None, named=True)]
    bad["outputs"] = [dict(bad["outputs"][0], per_item="nope"), bad["outputs"][1]]
    found = checked(bad)[1]
    assert any("belong to an ARRAY LIST" in x for x in found) and any("per_item names an ARRAY LIST" in x for x in found)


def test_w1009_device_answers_of_a_function_with_as_item_pieces(repo):
    # lane w1009 (model_selection.train_test_split): "device_answers" is also taken on a function WITHOUT
    # "entry_result" whose ARRAY LIST has a per-item output in its item's dtype ("as_item"): the pieces of an item lent
    # on the device are left to its entry (core/function_call.mojo FUNCTION_LATE_PIECES reads FunctionLayout.answers_slot)
    f = list_fn()
    f["device_answers"] = {"int": 2}  # (int 0 is n; the fixture's request has three ints)
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    lines = [layout] if isinstance(layout, str) else layout
    assert "    lay.answers_slot = 2" in lines
    assert not any("lay.entry_result" in line for line in lines)
    # a taken int is refused as any other word taken twice
    taken = list_fn()
    taken["device_answers"] = {"int": 0}
    assert any("dim n and device_answers both go to int word 0" in x for x in checked(taken)[1])
    # a per-item output of a fixed dtype is no "as_item" piece: the key is refused in the generator's words
    fixed = list_fn()
    fixed["outputs"] = [dict(fixed["outputs"][0], dtype="F64"), fixed["outputs"][1]]
    fixed["device_answers"] = {"int": 2}
    assert any("or of one with an \"as_item\" per-item output" in x for x in checked(fixed)[1])


def test_caps2_core_datetime_and_text_items_of_an_array_list(repo):
    # lane caps2-core (resample's datetime and text columns): DATETIME_NS is the core's 1 << 18 mask word, a case dtype
    # (int64 words) and an import of the table; a TEXT item is admitted in an "[n,...]" ARRAY LIST only
    assert fn.ARRAY_DTYPE_MASK["DATETIME_NS"] == 262144
    assert fn.ARRAY_DTYPE_NAMES["DATETIME_NS"] == "FUNCTION_DTYPE_DATETIME_NS"
    assert fn.CASE_C_TYPES["DATETIME_NS"] == ("int64_t", "%dLL")
    f = list_fn()
    f["arrays"] = [dict(f["arrays"][0], dtypes=["F64", "I64", "DATETIME_NS", "text"], shape="[n,...]")]
    ok, found = checked(f)
    assert ok and found == [], found
    assert fn.FunctionPacking(gen).names["FUNCTION_DTYPE_DATETIME_NS"] == 262144
    assert fn.array_mask(["DATETIME_NS", "text"]) == "FUNCTION_DTYPE_DATETIME_NS | FUNCTION_DTYPE_TEXT"
    bad = good()
    bad["arrays"] = [dict(bad["arrays"][0], dtypes=["text"], shape="[n,...]"), bad["arrays"][1]]
    bad["arrays"][0].pop("cast")
    found = checked(bad)[1]
    assert any("in an array list" in x for x in found), found


def test_core11_none_item_text_and_one_item_itself(repo):
    # lane core-audit3 (core11's keys): a list's none_item_text is emitted once, a text checked as min_text is;
    # one_item_itself is true on a per_item output only
    f = list_fn()
    f["arrays"] = [dict(f["arrays"][0], none_item_text="TypeError: {fn}() item of {name} is None")]
    f["outputs"] = [dict(f["outputs"][0], one_item_itself=True), f["outputs"][1]]
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert sum(".none_item_text = " in x for x in layout) == 1
    assert layout.count("    o0.one_item_itself = True") == 1
    bad = list_fn()
    bad["arrays"] = [dict(bad["arrays"][0], none_item_text="TypeError: {bogus}")]
    bad["outputs"] = [dict(bad["outputs"][0], one_item_itself=1), dict(bad["outputs"][1], one_item_itself=True)]
    found = checked(bad)[1]
    assert any("placeholder {bogus}" in x for x in found), found
    assert sum("one_item_itself takes true, on a per_item output" in x for x in found) == 2, found


def test_core11_digest_outputs(repo):
    # lane core-audit3 (core11's key): a TEXT output's digest lists other outputs (no digest among them); emitted once
    # per name, lay.has_digest once
    f = entry_fn()
    f["outputs"] = f["outputs"] + [{"name": "digest_", "kind": "data", "entry": True, "dtype": "TEXT",
                                    "digest": ["out", "coeffs"]}]
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert layout.count('    o2.digest_of.append(String("out"))') == 1
    assert layout.count("    lay.has_digest = True") == 1
    for digest, dtype in ((["nope"], "TEXT"), (["digest_"], "TEXT"), ([], "TEXT"), (["out"], "F64")):
        g = entry_fn()
        g["outputs"] = g["outputs"] + [{"name": "digest_", "kind": "data", "entry": True, "dtype": dtype,
                                        "digest": digest}]
        assert any("digest lists other visible outputs" in x for x in checked(g)[1]), (digest, dtype)


def test_w2_layout_keys(repo):
    # sizes (f6b SN-SIZE), aux_keys (f2b S-DICT), aux_exact (f2a S-EXACT), dim_select (f3a N7), texts count (f2b SN5),
    # none_flag_word on a function param (f3b SN5), bound "n * k" and bound_plus, count_axis, shape_of, dst_of, sparse
    f = wide()
    f["dims"] = {"b": {"int": 0}, "h": None, "w": None, "m": {"int": 1}}
    f["params"][0] = dict(f["params"][0], none_flag_word=7)
    f["params"][3] = dict(f["params"][3])
    f["texts"] = [{"param": "program", "address": 2, "length": {"int": 4}, "count": {"int": 6}}]
    f["sizes"] = {"address": 7}
    f["dim_select"] = {"m": {"int": 3, "of": ["h", "w"]}}
    f["arrays"] = [dict(f["arrays"][0], sparse={"rule": "kernel"}), f["arrays"][1]]
    f["outputs"] = [{"name": "full", "kind": "array", "dtype": "F64", "shape_of": "x", "pack": {"address": 5}},
                    {"name": "pairs", "kind": "data", "dtype": "F64", "shape": "[b,h]", "pack": {"address": 4},
                     "bound": "b * h", "bound_plus": "w", "count": "result", "count_axis": 1},
                    {"name": "total", "kind": "scalar", "dtype": "F64", "pack": {"address": 6}}]
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    for want in ("    lay.sizes_slot = 7", "    lay.dim_select_slot.append(3)", "    lay.dim_select_first.append(1)",
                 "    lay.dim_select_second.append(2)", "    t0.count_slot = 6", "    a0.sparse = True",
                 "    o0.shape_of = 0", "    o1.bound_mul_dim = 1", "    o1.bound_dim2 = 2", "    o1.count_axis = 1"):
        assert want in layout, want
    assert "    p0.none_flag_word = 7" in fn.params_lines(gen, 0, f, NamedTexts())
    assert fn.manifest_function(gen, f)["arrays"][0]["sparse"] == {"rule": "kernel"}
    for change, want in ((dict(sizes={"int": 7}), "sizes is"), (dict(dim_select={"m": {"int": 3, "of": ["m", "w"]}}),
                                                                "two other symbols"),
                         (dict(aux_keys=[{"address": 9, "keys": {"address": 7}, "length": {"int": 6}}]),
                          "address 9 is no param's"),
                         (dict(arrays=[dict(f["arrays"][0], sparse=True), f["arrays"][1]]), "sparse is")):
        g = dict(f, **change)
        assert any(want in x for x in checked(g)[1]), (change, checked(g)[1])


def test_w2_dst_of_part_of_none_positional_and_notices(repo):
    # audit-p3-f3a S-DST-OF (out= of a function), p3-f3a N3 (part_of), audit-p3-f4 SN-NP (none_positional), audit-p3-f1b
    # ONE LIST 2 (notices on an I64 result word)
    f = good()
    f["params"] = [value(), {"name": "out", "type": "ignored", "value": "array|None", "default": None,
                             "stage": "construct", "doc": "O.", "kind_texts": ["", "", "", "", ""],
                             "dst_of": "per_row"}]
    f["signature"] = ["y_true", "y_pred", "*", "p", "out"]
    ok, found = checked(f)
    assert ok and found == [], found
    assert fn.manifest_function(gen, f)["params"][1]["dst_of"] == "per_row"
    bad = dict(f, params=[value(), dict(f["params"][1], dst_of="curve")])
    assert any("dst_of names an array output" in x for x in checked(bad)[1])
    w = wide()
    w["outputs"] = w["outputs"] + [{"name": "warning", "kind": "scalar", "dtype": "I64", "result": True, "notices": [
        {"bit": 0, "category": "undefined_metric", "text": "R^2 score is not well-defined"}]}]
    w["arrays"] = [w["arrays"][0], dict(w["arrays"][1], optional=True, none_positional=True),
                   {"name": "x_exp", "role": "exponents", "dtypes": ["I32"], "shape": "[b]", "pack": {"address": 7},
                    "part_of": "x", "optional": True}]
    ok, found = checked(w)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, w, ABI, NamedTexts())
    assert "    o3.notice_bits.append(0)" in layout and "    o3.notice_categories.append(3)" in layout
    notice = dict(w, outputs=w["outputs"][:3] + [dict(w["outputs"][3], dtype="F64")])
    assert any("notices is a nonempty list, on an I64" in x for x in checked(notice)[1])


def test_w2_default_python_dict_lending_and_cv_roles(repo):
    # V6 / V3 validation: an optional array with a Python value default; a DICT lent by address (S-DICT); a cv reading
    # with roles (F2a S8); a parametric entry def
    w = wide()
    w["arrays"] = [w["arrays"][0], dict(w["arrays"][1], inplace=None, optional=True, default_python="0.0")]
    w["arrays"][1].pop("inplace")
    opts = {"name": "options", "type": "dict", "value": "dict|None", "default": None, "stage": "construct",
            "doc": "O.", "pack": {"address": 7}, "kind_texts": ["TypeError: o"] * 4 + [""]}
    method = {"name": "method", "type": "cv", "value": "str|estimator", "default": "auto", "stage": "construct",
              "doc": "M.", "pack": {"int": 7}, "roles": ["spec"], "role_text": "ValueError: no",
              "kind_texts": ["", "", "", "", ""]}
    w["params"] = w["params"] + [opts, method]
    w["signature"] = w["signature"] + ["options", "method"]
    # int 7 is the method's here: full's capacity shares spectrum's int 6 (their `when`s on int 3 are complementary,
    # which W2-GEN's word check allows; every other earlier taker of a word is refused, as int 7 twice would be)
    w["outputs"] = [w["outputs"][0], dict(w["outputs"][1], capacity={"int": 6}), w["outputs"][2]]
    ok, found = checked(w)
    assert ok and found == [], found
    assert fn.manifest_function(gen, w)["arrays"][1]["default_python"] == "0.0"
    # "or_number": the array may be one number, so it is of any rank (a "[]" one is a number already)
    del gen._PROBLEMS[:]
    fn.check_function(gen, dict(w, arrays=[w["arrays"][0], dict(w["arrays"][1], or_number=True)]))
    assert any("or_number takes true" in x for x in gen._PROBLEMS), gen._PROBLEMS
    (repo / "core" / "p_entry.mojo").write_text("def p_fn_v1[DEVICE: Bool](operation: Int) -> Int:\n    return 0\n")
    del gen._PROBLEMS[:]
    assert gen.function_ref("core/p_entry.mojo p_fn_v1", "w", "host") is not None and gen._PROBLEMS == []


def test_w2_case_kinds_shapes_texts(repo):
    f = good()
    checked(f)
    (repo / "capi" / "tests" / "function_conformance_w2.json").write_text(json.dumps({"cases": [
        {"function": "metrics.beta", "fixture": "x.py:1",
         "values": [{"key": "names", "kind": "texts", "texts": ["a", "bc"]},
                    {"key": "picks", "kind": "integers", "integers": [0, 5]}],
         "arrays": [{"key": "y_true", "dtype": "TEXT", "rows": 2, "cols": 5, "data": ["a", "bc"]},
                    {"key": "y_pred", "dtype": "C64", "rows": 2, "cols": 0, "data": [1.0, 0.0, 2.0, -1.0],
                     "shape": [2]}],
         "expect": [{"name": "report", "text": "ok", "dtype": "TEXT"}, {"name": "score", "values": [1.0]}]}]}))
    del gen._PROBLEMS[:]
    cases = fn.load_cases(gen, [f])
    assert gen._PROBLEMS == [] and len(cases) == 1, gen._PROBLEMS
    # (lane thin2-core: the C arrays of these forms are built from the case file by capi/tests/function_cases_load.h;
    # here the X record's inline case keeps every form as data)
    ic = fn.inline_case(cases[0][1])
    assert ic["values"][0]["texts"] == ["a", "bc"] and ic["values"][1]["integers"] == [0, 5]
    assert ic["arrays"][1]["shape"] == [2] and ic["expect"][0]["dtype"] == "TEXT" and ic["expect"][0]["text"] == "ok"
    (repo / "capi" / "tests" / "function_conformance_w2.json").write_text(json.dumps({"cases": [
        {"function": "metrics.beta", "fixture": "x", "arrays": [
            {"key": "a", "dtype": "TEXT", "rows": 2, "cols": 3, "data": ["a", "bc"]},
            {"key": "b", "dtype": "C64", "rows": 2, "data": [1.0, 0.0]}],
         "values": [{"key": "t", "kind": "texts", "texts": "ab"}]}]}))
    del gen._PROBLEMS[:]
    fn.load_cases(gen, [f])
    found = list(gen._PROBLEMS)
    assert any("a TEXT array's data are its rows strings" in x for x in found)
    assert any("x 2 (re, im)" in x for x in found) and any("a texts value gives its texts" in x for x in found)


def test_repository_function_schemas_load():
    # the repository's own core/schema/functions/*.json (none before the F lanes merge) and the lanes' cases
    estimators, functions, constants, digest = gen.load_all()
    # (the constants are load_constants' own: test_gen_member_schema.py test_pass3_repository_constants says which)
    assert isinstance(functions, list) and len(constants) == len(gen.load_constants()) and isinstance(digest, int)
    assert fn.cli_problems(functions) == []
    outputs = fn.outputs_of(gen, functions, gen.abi_numbers(), digest, estimators)
    # lane cases-one (2026-12-10): the case file is written from the two conformance documents built in memory; no
    # JSON copy of either is an output
    assert fn.LINE_CASES_OUT in outputs and all(p.suffix != ".json" for p in outputs)
    # lane w1285: one part a unit and the index beside them; a part's name is a unit of the map, the front or the fixtures
    cc = fn.conformance_cases()
    assert fn.LINE_CASES_OUT == cc.CASES
    cases = {p.name: text for p, text in outputs.items() if p.parent == cc.PARTS_DIR}
    units = {u["unit"] for u in json.loads(fn.UNITS_JSON.read_text())["units"]} | {cc.FRONT_PART, cc.SHARED_PART}
    assert {name[:-len(".cases")] for name in cases if name != cc.INDEX_NAME} <= units
    head, parts, runs = cc.index_of(cases[cc.INDEX_NAME])
    # a function's record lies in the part of the unit that serves it
    special = {functions[i]["_path"] for unit, held in fn.function_owners(gen, functions) if unit == "special" for i in held}
    records = {line.split("\t")[3][1:] for line in cases["special.cases"].split("\n") if line.startswith("X\t")}
    assert special and special == records
    # room to grow: no part takes half of what tools/hooks/pre-commit refuses
    assert max(size for _records, size, _sha in parts.values()) < 25 * 1024 * 1024, max(parts, key=lambda p: parts[p][1])
    assert len(runs) >= len(parts) and any(line.startswith("# schema_hash ") for line in head)


# ---- lane wire-gen (wave 1, docs/plans/WIRE_WAVE1_CONTRACT.md G0 / G2 / G3)


def test_wave1_result_class_one_form(repo):
    f = good()
    f["result_object"] = True
    f["result_class"] = {"name": "BetaResult", "doc": "B.", "fields": ["score"],
                         "parts": [{"attribute": "info", "class": "BetaInfo", "fields": {"rows": "per_row"}}],
                         "note": "x"}
    ok, found = checked(f)
    assert ok and found == [], found
    m = fn.manifest_function(gen, f)
    assert m["result_class"]["name"] == "BetaResult" and "note" not in m["result_class"]
    for bad, want in (("BetaResult", "result_class is {"), ({"name": "x y"}, "an identifier"),
                      ({"name": "R", "fields": ["nope"]}, "no visible output"),
                      ({"name": "R", "bogus": 1}, "bogus")):
        f2 = good()
        f2["result_object"] = True
        f2["result_class"] = bad
        assert any(want in x for x in checked(f2)[1]), (bad, checked(f2)[1])
    f3 = good()
    f3["result_class"] = {"name": "R"}
    assert any("give result_object or entry_result" in x for x in checked(f3)[1])


def test_wave1_python_required_and_output_texts(repo):
    f = good()
    f["python_required"] = ["p", "y_true"]
    ok, found = checked(f)
    assert ok and found == [], found
    assert fn.manifest_function(gen, f)["python_required"] == ["p", "y_true"]
    f["python_required"] = ["nope"]
    assert any("python_required lists" in x for x in checked(f)[1])
    for text in ("utf8", "bool", "uint8"):
        g = good()
        g["outputs"] = [dict(g["outputs"][1], dtype="U8", text=text)]
        assert not any("text is" in x for x in checked(g)[1]), text


def test_wave1_inplace_list_and_dotted_name(repo):
    f = list_fn()
    f["arrays"] = [dict(f["arrays"][0], inplace=True)]
    ok, found = checked(f)
    assert ok and found == [], found
    # lane w3-core (2026-12-12): an in-place list may be cast (clip_grad_norm_'s grads from R's doubles), each item
    # written back after the call; never from complex128 (lane w3-audit: no complex write-back)
    f["arrays"] = [dict(f["arrays"][0], cast="F32")]
    assert not any("never cast" in x for x in checked(f)[1]), checked(f)[1]
    f["arrays"] = [dict(f["arrays"][0], cast_from=["F64", "C128"])]
    assert any("an inplace array is never cast from C128" in x for x in checked(f)[1])
    g = good()
    g["name"] = "Holder.seal"
    g["_path"] = "metrics.Holder.seal"
    ok, found = checked(g)
    assert ok and found == [], found
    assert fn.manifest_function(gen, g)["method_of"] == "Holder"


def test_wave1_state_output(repo, monkeypatch):
    monkeypatch.setattr(fn, "_ESTIMATORS", {"KaplanMeierFitter": {"name": "KaplanMeierFitter", "kind": 0,
                                                                  "_family_name": "SURVIVAL"}})
    f = good()
    f["entry_result"] = True
    f["outputs"] = [{"name": "made", "kind": "state", "family": "SURVIVAL", "kind_name": "KaplanMeierFitter",
                     "dtype": "I64", "entry": True}]
    ok, found = checked(f)
    assert ok and found == [], found
    layout = fn.layout_lines(gen, 0, f, ABI, NamedTexts())
    assert '    var o0 = FunctionOutputSpec(String("made"), 3, 3, 1, -1)' in layout
    assert "    o0.state_family = %d" % gen.family_of("SURVIVAL") in layout and "    o0.state_kind = 0" in layout
    out = fn.manifest_output(gen, f, f["outputs"][0])
    assert out["kind"] == "state" and out["kind_name"] == "KaplanMeierFitter" and out["rank"] == 1
    f["outputs"] = [dict(f["outputs"][0], kind_name="Nope")]
    assert any("kind_name 'Nope' is no schema estimator" in x for x in checked(f)[1])


def test_wave1_estimator_and_gpu_cases(repo, monkeypatch):
    monkeypatch.setattr(fn, "_ESTIMATORS", {"Est": {"name": "Est", "params": [{"name": "alpha"}],
                                                    "methods": [{"name": "fit"}, {"name": "predict"}]}})
    f = {"name": "fit_par", "_path": "par.fit_par", "takes_estimator": True,
         "params": [{"name": "estimator", "type": "estimator"}, {"name": "devices", "type": "int_list"}],
         "outputs": [{"name": "y", "kind": "data"}]}
    (repo / "capi" / "tests" / "function_estimator_cases_t.json").write_text(json.dumps({
        "fixtures": {"X": {"dtype": "F32", "rows": 2, "cols": 1, "data": [1.0, 2.0]}},
        "cases": [{"function": "par.fit_par", "column": "gpu", "fixture": "x.py:1",
                   "make": {"estimator": "Est", "construct": [{"param": "alpha", "kind": "float", "value": 0.5}]},
                   "prefit": {"arrays": [{"key": "X", "fixture": "X"}]},
                   "values": [{"key": "devices", "kind": "integers", "integers": [0]}],
                   "arrays": [{"key": "X", "fixture": "X"}],
                   "same_as": {"method": "fit", "arrays": [{"key": "X", "fixture": "X"}]}}]}))
    del gen._PROBLEMS[:]
    cases = fn.load_estimator_cases(gen, [f])
    assert gen._PROBLEMS == [] and len(cases) == 1, gen._PROBLEMS
    c = cases[0][1]
    assert c["estimator_key"] == "estimator" and c["compare"] == "digest" and c["arrays"][0]["data"] == [1.0, 2.0]
    # (lane thin2-core: function_smoke.c reads the resolved case from the X record's "estimator_cases")
    assert c["column"] == "gpu" and c["make"] == {"estimator": "Est", "construct": [
        {"param": "alpha", "kind": "float", "value": 0.5}]} and c["prefit"][0]["key"] == "X"
    (repo / "capi" / "tests" / "function_estimator_cases_t.json").write_text(json.dumps({
        "fixtures": {}, "cases": [{"function": "par.fit_par", "fixture": "x", "make": {"estimator": "Nope"},
                                   "same_as": {"method": "fit"}}]}))
    del gen._PROBLEMS[:]
    assert fn.load_estimator_cases(gen, [f]) == [] and any("no served schema estimator" in x for x in gen._PROBLEMS)
    # a make that omits a REQUIRED constructor parameter is refused (parallel_ensemble.fit_feature_freq's
    # ExperimentalTwoLevelFeatureFreq without sources reached verify as Python's missing-argument TypeError)
    monkeypatch.setattr(fn, "_ESTIMATORS", {"Est": {"name": "Est", "params": [
        {"name": "alpha"}, {"name": "sources", "required": True}], "methods": [{"name": "fit"}]}})
    (repo / "capi" / "tests" / "function_estimator_cases_t.json").write_text(json.dumps({
        "fixtures": {"X": {"dtype": "F32", "rows": 2, "cols": 1, "data": [1.0, 2.0]}},
        "cases": [{"function": "par.fit_par", "column": "gpu", "fixture": "x.py:1",
                   "make": {"estimator": "Est", "construct": [{"param": "alpha", "kind": "float", "value": 0.5}]},
                   "values": [{"key": "devices", "kind": "integers", "integers": [0]}],
                   "arrays": [{"key": "X", "fixture": "X"}],
                   "same_as": {"method": "fit", "arrays": [{"key": "X", "fixture": "X"}]}}]}))
    del gen._PROBLEMS[:]
    assert fn.load_estimator_cases(gen, [f]) == [] and any("required sources" in x for x in gen._PROBLEMS), \
        gen._PROBLEMS
    g = good()
    checked(g)
    (repo / "capi" / "tests" / "function_gpu_cases_t.json").write_text(json.dumps({"cases": [
        {"function": "metrics.beta", "fixture": "x", "values": [{"key": "p", "kind": "float", "number": 1.0}]}]}))
    del gen._PROBLEMS[:]
    cases = fn.load_cases(gen, [g])
    assert gen._PROBLEMS == [] and cases[0][1]["column"] == "gpu"
    assert fn.inline_case(cases[0][1])["column"] == "gpu"


def test_wave1_conformance_verify_form(repo, monkeypatch):
    monkeypatch.setattr(fn, "_ESTIMATORS", {"Session": {"name": "Session", "methods": [{"name": "capture"}]}})
    f = good()
    f["conformance"] = {"verify": {"makes": [{"estimator": "Session", "construct": {"record": True}}],
                                   "calls": [{"on": 0, "method": "capture", "values": [], "as": "prog"}],
                                   "values": [{"key": "p", "ref": "prog"}], "digest": "result"}}
    ok, found = checked(f)
    assert ok and found == [], found
    f["conformance"]["verify"]["values"] = [{"key": "p", "ref": "nope"}]
    f["conformance"]["verify"]["digest"] = "make:3"
    found = checked(f)[1]
    assert any("a reference is" in x for x in found) and any("digest is" in x for x in found)


# ---- lane w1435: THE FUNCTION TABLE'S ORDER IS APPEND-ONLY (fn.function_table_order)
def _ordered(paths, text, tmp_path):
    """(the table's order of functions of PATHS in schema-file order, the rule-zero problems) under an order file TEXT
    (None: no file)."""
    order = tmp_path / fn.FUNCTION_ORDER_NAME
    if text is None:
        order.unlink(missing_ok=True)
    else:
        order.write_text(text)
    del gen._PROBLEMS[:]
    got = fn.function_table_order(gen, [{"_path": p} for p in paths], order)
    return [f["_path"] for f in got], list(gen._PROBLEMS)


def test_a_function_added_goes_to_the_end_of_the_table_and_moves_no_other_index(tmp_path):
    was = ["astro.a", "metrics.m", "stats.s"]
    # no order file (a test's schema directory): schema-file order, as before
    assert _ordered(was, None, tmp_path) == (was, [])
    # the first file (--write-order): the base alone, and no index moves
    first = fn.function_order_text(len(was))
    assert first.splitlines()[-1] == "base 3" and _ordered(was, first, tmp_path) == (was, [])
    # a function added in the FIRST schema file and appended to the order file: every other function keeps its index
    now = ["astro.a", "astro.new", "metrics.m", "stats.s"]
    got, problems = _ordered(now, first + "astro.new\n", tmp_path)
    assert problems == [] and got == was + ["astro.new"] and [got.index(p) for p in was] == [0, 1, 2]
    # then one more, in the middle file: after the first one added, whatever its file
    got, problems = _ordered(["astro.a", "astro.new", "metrics.m", "metrics.z", "stats.s"],
                             first + "astro.new\nmetrics.z\n", tmp_path)
    assert problems == [] and got == was + ["astro.new", "metrics.z"]
    # one of the added ones removed, with its line: the others keep their places
    assert _ordered(["astro.a", "metrics.m", "metrics.z", "stats.s"], first + "metrics.z\n", tmp_path) == (was + ["metrics.z"], [])


def test_an_order_file_that_does_not_describe_the_functions_is_a_rule_zero_problem(tmp_path):
    now = ["astro.a", "astro.new", "metrics.m", "stats.s"]
    first = fn.function_order_text(3)
    for text, why in ((first, "are in no line of it"),                               # added and not appended
                      (first + "astro.new\nastro.new\n", "listed twice"),
                      (first + "astro.new\nastro.gone\n", "no schema function of that path"),
                      ("astro.new\n", "no `base <n>` line"),
                      (fn.function_order_text(2) + "astro.new\n", "are in no line of it")):   # a base that is not the count
        got, problems = _ordered(now, text, tmp_path)
        assert got == now and len(problems) == 1 and why in problems[0], text


def test_a_function_removed_from_the_base_is_said_and_moves_every_later_index_and_key_once(tmp_path):
    """Audit w1444: the base is a count, so one of its functions removed is a rule-zero problem that says what follows;
    with the base lowered, every index after it moves, and with it that function's entry in every key that holds one
    (tools/ops/front_names.py: the index is in the entry). A second generation moves nothing more."""
    import front_names as FN
    from test_front_names import rows_text, table_text
    was = ["astro.a", "astro.b", "metrics.m", "stats.s"]
    now = ["astro.a", "metrics.m", "stats.s"]
    file = fn.function_order_text(4) + "astro.new\n"
    got, problems = _ordered(now + ["astro.new"], file, tmp_path)
    assert len(problems) == 1 and "the indexes after it move, once" in problems[0] and "the base set to 3" in problems[0]
    before, _ = _ordered(was + ["astro.new"], file, tmp_path)
    lowered = fn.function_order_text(3) + "astro.new\n"
    after, problems = _ordered(now + ["astro.new"], lowered, tmp_path)
    assert problems == [] and before == was + ["astro.new"] and after == now + ["astro.new"]
    assert _ordered(now + ["astro.new"], lowered, tmp_path) == (after, [])

    def keys(paths):
        d = FN.read_directory(table_text(paths), rows_text([(0, k) for k in range(len(paths))]))
        return {p: FN.names_digests(d, {p}) for p in paths}
    old, new = keys(before), keys(after)
    assert {p for p in after if new[p] != old[p]} == {"metrics.m", "stats.s", "astro.new"}      # (the one before it stays)


def test_two_lanes_that_append_merge_into_one_order_that_the_file_alone_decides(tmp_path):
    """Audit w1444: git keeps both sides' lines (.gitattributes), in whatever order; the table is the merged file's, whatever
    order the schema files are read in. A name both lanes wrote, and two base lines, are refused in words."""
    first = fn.function_order_text(2)
    of_files = ["a.one", "a.two", "b.new", "z.old"]      # schema-file order: lane 1 added a.two, lane 2 b.new
    for lines in ("a.two\nb.new\n", "b.new\na.two\n"):
        got, problems = _ordered(of_files, first + lines, tmp_path)
        assert problems == [] and got == ["a.one", "z.old"] + lines.split()
        assert _ordered(of_files, first + lines, tmp_path) == (got, [])
    assert "listed twice" in _ordered(of_files, first + "a.two\nb.new\na.two\n", tmp_path)[1][0]
    assert "no schema function of that path" in _ordered(of_files, first + "base 3\na.two\nb.new\n", tmp_path)[1][0]
    kept = (OPS.parents[1] / ".gitattributes").read_text().splitlines()
    for name in (fn.FUNCTION_ORDER_NAME, "table_order.txt"):
        assert "/src/core/schema/%s merge=union" % name in kept


def test_the_checkout_has_its_function_order_file():
    """Until it is there the table is in schema-file order and a function added moves every index after it: run
    `python3 tools/ops/gen_function_schema.py --write-order` once (it writes `base <the count>`: no index moves) and
    commit the file."""
    order = OPS.parents[1] / "src" / "core" / "schema" / fn.FUNCTION_ORDER_NAME
    assert order.is_file(), "run python3 tools/ops/gen_function_schema.py --write-order once and commit %s" % order.name
    base, _names = gen.read_table_order(order)
    assert isinstance(base, int) and base > 1000
