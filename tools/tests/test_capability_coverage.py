# SPDX-License-Identifier: Apache-2.0
"""tools/ops/capability_coverage.py, tools/ops/capability_facts.py and what tools/ops/gen_catalog.py says of a gradient that is not there:
over the three operations of test_gen_catalog.py's tree, with a case planted for each finding of the check. Expected values are worked
out here from the planted words.

    python3 -m pytest -q tools/tests/test_capability_coverage.py

The cases are independent, each in its own directory: pytest-xdist splits them (`-n auto`) when installed.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capability_coverage as V  # noqa: E402
import capability_facts as F  # noqa: E402
import gen_catalog as C  # noqa: E402
import rule_readers  # noqa: E402
import test_gen_catalog as G  # noqa: E402

tree = G.tree  # (the fixture: preprocessing.Scaler and signal.wave have a rule, total has none)
#: what the planner is told nothing of in that tree: Scaler, a class, whose methods take the object's state
STATE = "CAPABILITY UNDECLARED @state"


class Rules(G.Rules):
    shared_numbers = staticmethod(lambda: [])
    class_forms = staticmethod(lambda: {"Scaler.transform": "over"})
    class_reasons = staticmethod(lambda: {"Scaler": "a planted reason"})


def put_table(tree, *rows):
    path = tree / F.TABLE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# path\treason\twhy\n" + "".join("\t".join(r) + "\n" for r in rows))
    # (a copy of signal.wave is counted and nothing states it, in every case here: the one line of the residency's own baseline)
    (tree / V.RESIDENCY_BASELINE).parent.mkdir(parents=True, exist_ok=True)
    (tree / V.RESIDENCY_BASELINE).write_text("RESIDENCY\tsignal.wave\n")


def source(tree, rules=Rules):
    return C.Source(tree, rules, "c1")


def checked(tree, capsys, rules=Rules):
    """(the exit status, the findings) of --check over the tree."""
    code = V.main(["--check"], source(tree, rules), tree)
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].endswith("; %d problems" % (len(lines) - 1))
    return code, lines[:-1]


def entries(tree, rules=Rules):
    return {e["path"]: e for _, e in V.entries_of(C.catalog_files(source(tree, rules))[0])}


# ---- the check, a planted case each

def test_an_operation_without_a_gradient_and_without_a_reason_fails(tree, capsys):
    put_table(tree)
    code, lines = checked(tree, capsys)
    # total sums an array of real numbers: nothing excuses it
    assert (code, lines) == (1, ["CAPABILITY OWED total", STATE])
    put_table(tree, ("total", "decision", "planted"))
    assert checked(tree, capsys)[1] == [STATE]


class Written(Rules):
    """total's rule is written: it serves x."""
    ruled = staticmethod(lambda: {"signal.wave": 1, "Scaler.transform": 2, "total": 3})
    refusal_words = staticmethod(lambda path: ". Its rule serves x")


def test_the_baseline_passes_what_it_names_and_drops_what_is_no_longer_so(tree, capsys):
    put_table(tree)
    assert V.main(["--write-baseline"], source(tree), tree) == 0
    assert V.read_baseline(tree / V.BASELINE) == {("OWED", "total"), ("UNDECLARED", "@state")}
    capsys.readouterr()
    assert checked(tree, capsys) == (0, [])
    assert checked(tree, capsys, Written) == (1, ["CAPABILITY BASELINE OWED\ttotal"])
    assert V.main(["--write-baseline"], source(tree, Written), tree) == 0
    assert V.read_baseline(tree / V.BASELINE) == {("UNDECLARED", "@state")}
    # and it does not come back by itself: the operation that loses its rule again fails
    assert V.main(["--write-baseline"], source(tree), tree) == 0
    capsys.readouterr()
    assert checked(tree, capsys) == (1, ["CAPABILITY OWED total"])


def test_a_line_is_added_only_for_what_the_table_names_as_owed(tree, capsys):
    put_table(tree, ("total", "decision", "planted"))
    assert V.main(["--write-baseline"], source(tree), tree) == 0
    for row, held in ((("tot*", "owed", "a pattern names nothing"), False), (("total", "owed", "it is 1 in every x"), True)):
        put_table(tree, row)
        assert V.main(["--write-baseline"], source(tree), tree) == 0
        assert (("OWED", "total") in V.read_baseline(tree / V.BASELINE)) == held
        capsys.readouterr()
        assert checked(tree, capsys) == ((0, []) if held else (1, ["CAPABILITY OWED total"]))


def test_a_reason_that_speaks_of_nothing_fails(tree, capsys):
    put_table(tree, ("total", "decision", "planted"), ("signal.wave", "draw", "it has a rule"), ("gone.*", "text", "no such module"))
    lines = checked(tree, capsys)[1]
    assert [x for x in lines if " REASON " in x] == ["CAPABILITY REASON gone.*: the catalog has no operation of this name",
                                                     "CAPABILITY REASON signal.wave: it has a gradient"]


def test_a_rule_whose_arguments_nothing_names_fails(tree, capsys):
    class Prose(Written):
        refusal_words = staticmethod(lambda path: ". Its rule serves a matrix" if path == "total" else ". Its rule serves x")
    put_table(tree)
    assert checked(tree, capsys, Prose) == (1, [STATE, "CAPABILITY UNNAMED total"])


def test_a_number_that_two_families_hold_fails(tree, capsys):
    class Twice(Rules):
        shared_numbers = staticmethod(lambda: [(700, 700, ("A of a", "B of b")), (710, 712, ("A of a", "C of c"))])
    put_table(tree, ("total", "decision", "planted"))
    assert checked(tree, capsys, Twice) == (1, [STATE, "CAPABILITY NUMBER 700: held by A of a and B of b",
                                                "CAPABILITY NUMBER 710 to 712: held by A of a and C of c"])


def test_words_that_can_not_be_read_fail(tree, capsys):
    class Unread(Rules):
        @staticmethod
        def refusal_words(path):
            said = ". Its rule serves x" if path == "signal.wave" else ""
            raise rule_readers.Unread("m.rows: a word", {"m.rows": "a word"}, said)
    put_table(tree, ("total", "decision", "planted"))
    lines = [x for x in checked(tree, capsys, Unread)[1] if " UNREAD " in x]
    assert lines == ["CAPABILITY UNREAD m.rows: the words of 2 operations' gradients could not be read (the first, signal.wave: a word)"]
    # and what the other families say of the function is kept
    assert entries(tree, Unread)["signal.wave"]["differentiable_in"] == ["x", "taper"]
    # neither the report nor the baseline is written from it
    for command in ([], ["--write-baseline"]):
        assert V.main(command, source(tree, Unread), tree) == 1
    assert not (tree / (V.REPORT + ".tsv")).exists() and not (tree / V.BASELINE).exists()


def test_a_family_that_can_not_be_asked_ends_the_check_with_its_name(tree, capsys):
    class Lost(Rules):
        @staticmethod
        def ruled():
            raise rule_readers.Unread("m.rows: there is no such file under src")

        @staticmethod
        def shared_numbers():
            raise rule_readers.Unread("n.rows: the family N has no `holds`")

    class NoHolds(Rules):
        shared_numbers = Lost.shared_numbers
    put_table(tree)
    with pytest.raises(C.CatalogError, match="m.rows"):
        source(tree, Lost)
    assert V.main(["--check"], source(tree, NoHolds), tree) == 1
    assert capsys.readouterr().out == "CAPABILITY UNREAD n.rows: the family N has no `holds`\n"


# ---- the entries and the report

def test_the_reasons_and_the_facets_of_the_entries(tree):
    class Plain(Rules):  # no rule at all: Scaler's reason is the table's, its words the core's
        ruled = staticmethod(lambda: {})
    put_table(tree, ("preprocessing.Scaler", "decision", "planted"))
    e = entries(tree, Plain)
    scaler, total = e["preprocessing.Scaler"], e["total"]
    assert (scaler["gradient_reason"], scaler["differentiable_in"]) == ("decision", [])
    assert scaler["restrictions"] == ["Gradient: It runs forward only: a planted reason"]
    assert total["gradient_reason"] == "owed" and "gradient_owed" in total["facets"] and "gradient_owed" not in scaler["facets"]
    # (a test reads the gradient of wave's taper: it has one)
    assert e["signal.wave"]["gradient_reason"] is None and e["signal.wave"]["differentiable_in"] == ["taper"]
    assert all("program_capturable" in x["facets"] for x in e.values())
    assert [p for p in sorted(e) if "optimizer_declared" in e[p]["facets"]] == ["signal.wave", "total"]  # (a class's calls take its state)


def test_what_is_a_derivative_itself_has_one_reason_by_its_name(tree):
    # (one rule for every family: no line of the table, whatever the schema's kinds say; a line that names one comes first)
    assert [F.reason_of_name(p) for p in ("dae.solve_dae_vjp", "pde.heat_backward", "sparse.linalg.operator_args_gradient",
                                          "ndimage.morphological_gradient", "differentiate.check_gradient")] == [
        "second", "second", "second", None, None]
    held = SimpleNamespace(reasons={"m.f_vjp": ("draw", "planted")})
    assert C.Source.gradient_reason(held, False, "integer", "m.g_backward") == "second"
    assert C.Source.gradient_reason(held, False, None, "m.f_vjp") == "draw"
    assert C.Source.gradient_reason(held, True, None, "m.g_backward") is None
    second = [("m", {"kind": "function", "facets": [], "gradient_reason": "second", "differentiable_in": [], "path": "m.g_vjp"})]
    counts = V.counts_of(second)["m"]
    assert (counts["second_order"], counts["none_defined"], counts["owed"]) == (1, 0, 0) and not V.needed(second)


def test_the_report_counts_every_operation_once(tree):
    put_table(tree)
    assert V.main([], source(tree), tree) == 0
    rows = [line.split("\t") for line in (tree / (V.REPORT + ".tsv")).read_text().splitlines()]
    assert rows[0] == ["what", "domain", "name", "value"]
    counts = {(r[1], r[2]): int(r[3]) for r in rows if r[0] == "count"}
    assert {d for d, _ in counts} == {"preprocessing", "signal", "mojolearn"}
    for domain in ("preprocessing", "signal", "mojolearn"):
        assert counts[domain, "operations"] == 1 == sum(
            counts[domain, n] for n in ("differentiable", "rule_unnamed", "none_defined", "second_order", "owed"))
    assert counts["signal", "differentiable"] == counts["mojolearn", "owed"] == counts["preprocessing", "written"] == 1
    assert [r for r in rows if r[0] == "written"] == [["written", "preprocessing", "preprocessing.Scaler", "estimator"]]
    # one of five each: a test states no copy in Scaler's fit, wave has one that nothing states, total's schema names no GPU
    for domain in ("preprocessing", "signal", "mojolearn"):
        assert 1 == sum(counts[domain, n] for n in F.RESIDENCY)
    assert counts["signal", "missing"] == counts["mojolearn", "host_stated"] == counts["signal", "twice_differentiable"] == 1
    assert [r for r in rows if r[0] == "missing"] == [["missing", "signal", "signal.wave", "signal.wave: 1 to the device and 0 from it in "
                                                       "one call (counted by the verify test identity.moved)"]]
    assert [r for r in rows if r[0] == "host_stated"] == [["host_stated", "mojolearn", "total",
                                                           "it runs on the CPU alone (its schema's devices)"]]
    # (what a function's own row declares: signal.wave both words, total the first, a class neither)
    assert [counts[d, "repeatable"] for d in ("signal", "mojolearn", "preprocessing")] == [1, 1, 0]
    assert [counts[d, "elementwise"] for d in ("signal", "mojolearn", "preprocessing")] == [1, 0, 0]
    assert F.function_declares({"repeatable": True, "elementwise": "yes"}) == ("repeatable",) and F.function_declares({}) == ()
    assert [r for r in rows if r[0] == "owed"] == [["owed", "mojolearn", "total", "function"]]
    text = (tree / (V.REPORT + ".md")).read_text()
    assert "| all | 3 | 3 (100%) |" in text and "\n| `mojolearn` | 1 |" in text
    assert V.main([], source(tree), tree) == 0 and (tree / (V.REPORT + ".md")).read_text() == text  # (no date, no commit)


# ---- where the arrays are

def test_the_baseline_of_the_residency_is_written_once_and_only_shrinks(tree, capsys):
    put_table(tree, ("total", "decision", "planted"))
    held = tree / V.RESIDENCY_BASELINE
    held.unlink()
    assert "CAPABILITY RESIDENCY signal.wave" in checked(tree, capsys)[1]  # (a new operation that nothing counts fails)
    assert V.main(["--write-baseline"], source(tree), tree) == 0 and V.read_baseline(held) == {("RESIDENCY", "signal.wave")}
    capsys.readouterr()
    assert checked(tree, capsys) == (0, [])
    held.write_text("RESIDENCY\tm.gone\n")
    assert checked(tree, capsys)[1] == ["CAPABILITY RESIDENCY signal.wave", "CAPABILITY BASELINE RESIDENCY\tm.gone"]
    # a file that is there gains no line, whatever is missing
    assert V.main(["--write-baseline"], source(tree), tree) == 0 and V.read_baseline(held) == set()


def test_what_a_doc_and_a_schema_state_of_the_host():
    x, words = {"dtypes": ["F32"], "optional": False}, {"dtypes": ["TEXT"], "optional": False}
    real, number, text = {"kind": "data", "dtype": "F32"}, {"kind": "scalar", "dtype": "F64"}, {"kind": "data", "dtype": "TEXT"}

    def said(answers, stays=False, state=False, **f):
        return F.function_residency(dict({"arrays": [x], "devices": ["cpu", "gpu"], "doc": "D."}, **f), answers, stays, state)
    assert said([real]) == ("missing", "") and said([real], stays=True)[0] == "written"
    assert F.function_residency({"arrays": [x], "devices": ["gpu"], "doc": ""}, [real], True, on=["hip"])[0] == "resident"
    assert said([number], arrays=[])[0] == said([text], arrays=[])[0] == "inapplicable" and said([real], arrays=[])[0] == "missing"
    # (audit w1302) an order or a count (numbers with no axis) and an object's state are no array either; taken WITH an array they decide nothing
    order, made = {"kind": "data", "dtype": "I64", "shape": "[]"}, {"kind": "state"}
    assert said([order, made], arrays=[])[0] == "inapplicable" and said([order, real], arrays=[])[0] == said([order])[0] == "missing"
    assert said([real], state=True)[0] == said([real], arrays=[words])[0] == said([text])[0] == "host_stated"
    assert said([real], doc="A. The walk runs on the CPU, also in a GPU library. B.") == (
        "host_stated", "The walk runs on the CPU, also in a GPU library.")
    # (lane w1424) the row of an array that every call gives states it as the function's doc does; a test of zero copies goes before both
    row = "Which distribution it is is read on the host."
    f = {"arrays": [x], "devices": ["cpu", "gpu"], "doc": "D."}
    assert F.function_residency(f, [real], False, array_host=row) == ("host_stated", row)
    assert F.function_residency(f, [real], True, array_host=row)[0] == "written"
    for doc in ("Summed in one order, so the same bits come out on the CPU and on every GPU.", "The same bits on the CPU and on every GPU.",
                "On the CPU library the scope keeps nothing."):
        assert F.stated_host(doc) == "", doc
    for doc in ("Computed on the CPU.", "a program that holds an array is evaluated on the library's device, any other on the CPU.",
                "A step that reads A's structure on the host."):
        assert F.stated_host(doc) == doc
    layer = {"offered_methods": [], "methods": [], "devices": ["cpu", "gpu"], "doc": ""}
    assert F.class_residency(layer, False)[0] == "inapplicable" and F.class_residency(layer, True)[0] == "written"
    assert F.class_residency(layer, True, ["metal"])[0] == "resident"
    # an object that one call makes: its own word first, else what the functions of its methods state
    parts = [("", ("missing", "")), ("step", ("written", "")), ("dense", ("host_stated", "Its head is read on the host."))]
    assert F.object_residency(("missing", ""), parts) == ("host_stated", "dense: Its head is read on the host.")
    assert F.object_residency(("written", ""), parts) == ("written", "") and F.object_residency(("missing", ""), parts[:2]) == ("missing", "")
    assert F.object_residency(("missing", ""), [("", ("host_stated", "Made on the host."))])[1] == "Made on the host."
    # a layer runs inside the model that holds it: the optimizer that the model is given later is none of its layers
    made = '{"@new": {"layers": [{"@make": "Conv2d", "kernel_size": 1}, {"@make": "Flatten"}]}}'
    assert F.layers_within([("Sequential", made), ("Sequential.configure", '{"optimizer": {"@make": "SGD"}}'), ("m.f", '{"@make": "X"}')]) == [
        "Conv2d", "Flatten"]


def test_zero_copies_counted_copies_and_host_operations_are_three_words():
    none, one, two = (0, 0, "identity.a"), (0, 1, "identity.b"), (1, 2, "identity.c")
    assert F.transfers_of("written", [none, none]) == {"word": "zero_copy"} and F.transfers_of("resident", [none])["word"] == "zero_copy"
    assert F.transfers_of("host_stated", [none, one]) == {
        "word": "counted", "to_device": 0, "from_device": 1, "test": "identity.b", "some_calls_make_none": True}
    # the most that one call makes; and a count goes before every other word, the class's own included
    assert F.transfers_of("resident", [one, two]) == {
        "word": "counted", "to_device": 1, "from_device": 2, "test": "identity.c", "some_calls_make_none": False}
    assert [F.transfers_of(word, [])["word"] for word in ("host_stated", "inapplicable", "missing")] == ["host", "no_array", "uncounted"]
    # an optional argument's copies stand apart and change no word, the first test of each
    given = [("bounds", 0, 1, "identity.residency.setting.m.f.bounds"), ("args", 0, 2, "identity.d"), ("bounds", 0, 9, "identity.e")]
    assert F.transfers_of("written", [none], given) == {"word": "zero_copy", "arguments": [
        {"argument": "args", "to_device": 0, "from_device": 2, "test": "identity.d"},
        {"argument": "bounds", "to_device": 0, "from_device": 1, "test": "identity.residency.setting.m.f.bounds"}]}
    assert set(F.TRANSFERS) == {"zero_copy", "counted", "host", "no_array", "uncounted"}


def evidence(path, cells, vendor="cuda", code=0):
    path.write_text(json.dumps({"format": V.EVIDENCE, "provenance": {"device_code": code, "vendor": vendor}, "selection": {}, "cells": [
        {"lane": name, "outcome": outcome, "answer": answer} for name, outcome, answer in cells]}))
    return path


def test_a_written_test_is_not_a_passed_one(tree):
    # (identity.moved is the one test that counts copies: Scaler's fit without one, signal.wave with one)
    lanes = tree / "src/core/schema/verify_lanes.d/a.json"
    keys = C.lanes_read(lanes)[3]
    assert set(keys) == {"identity.moved"}
    path = tree / F.PASSED
    path.parent.mkdir(parents=True, exist_ok=True)

    def scaler(rows):
        path.write_text(V.passed_text(rows))
        put_table(tree)
        e = entries(tree)["preprocessing.Scaler"]
        return e["residency"], e["resident_on"], "fits_on_device" in e["facets"]
    assert scaler({}) == ("written", [], False)
    row = {("cuda", "identity.moved"): (keys["identity.moved"], "c" * 40)}
    assert scaler(row) == ("resident", ["nvidia"], True) and F.read_passed(path) == row
    # the text that passed is another one now: written again
    assert scaler({("cuda", "identity.moved"): ("0" * 16, "c" * 40)}) == ("written", [], False)
    path.write_text("cpu\tidentity.moved\tk\tc\n")
    with pytest.raises(C.CatalogError, match="a row is a vendor"):
        source(tree)


def test_the_record_keeps_what_passed_and_drops_what_did_not(tmp_path):
    keys = {"a": "ka", "b": "kb", "c": "kc"}
    held = {("cuda", "a"): ("ka", "1"), ("cuda", "b"): ("kb", "1"), ("cuda", "gone"): ("k", "1"), ("hip", "a"): ("ka", "1"),
            ("cuda", "c"): ("kc", "1")}
    path = evidence(tmp_path / "e.json", [("a", "MATCHED", "CORRECT"), ("b", "MATCHED", "WRONG"), ("x", "MATCHED", "CORRECT")])
    ran = V.outcomes_of(path, "cuda")
    assert ran == {"a": True, "b": False, "x": True}
    # a passed at this commit; b, whose answer is wrong, has no line; c did not run and keeps its own; x counts no copies
    assert V.recorded(held, "cuda", ran, keys, "2") == {("cuda", "a"): ("ka", "2"), ("hip", "a"): ("ka", "1"), ("cuda", "c"): ("kc", "1")}
    for other, words in ((evidence(tmp_path / "cpu.json", [], "cpu", 1), "is not of a GPU"), (evidence(tmp_path / "h.json", [], "hip"), "for hip")):
        with pytest.raises(ValueError, match=words):
            V.outcomes_of(other, "cuda")
    assert V.record("cpu=x", "c" * 40, tmp_path)[0] == V.record("cuda=%s" % path, "short", tmp_path)[0] == 1


def test_a_rule_that_has_a_rule():
    # (function_rules_special.mojo's rows: erf's is exp(-z z); erfcx's has a where, log_ndtr's calls erfcx, which has a row; the
    # comparisons, `where` and `abs` are custom nodes, which the recorded backward refuses)
    twice = rule_readers.twice_differentiable
    assert [twice("special." + n) for n in ("erf", "erfi", "ndtr", "dawsn", "log_ndtr", "erfcx")] == [True, True, True, True, True, False]
    assert not twice("pde.heat") and not twice("special.no_such_function")
    assert rule_readers.recorded("exp") is True and rule_readers.recorded("erf") is False and rule_readers.recorded("hyperu") is None


def test_how_a_rule_is_written():
    # (cluster/rule_rows_cluster.mojo: estimate_bandwidth's rule is its own formula, `stated`; vq.whiten's is written by the family; erf's
    # is a row of function_rules_special.mojo's table of partial derivatives)
    forms = rule_readers.rule_forms()
    assert forms["cluster.estimate_bandwidth"] == rule_readers.DERIVED and forms["cluster.vq.whiten"] == rule_readers.WRITTEN
    assert forms["special.erf"] == rule_readers.TABLE and "special.no_such_function" not in forms
    assert set(forms.values()) <= {rule_readers.DERIVED, rule_readers.TABLE, rule_readers.WRITTEN, rule_readers.FORM_UNREAD}
    counted = {name: counts for name, _, counts in V.COLUMNS}
    entry = {"kind": "function", "path": "cluster.estimate_bandwidth"}
    assert counted["rule_derived"](entry) and not counted["rule_written"](entry)
    assert not counted["rule_derived"](dict(entry, kind="estimator"))


# ---- what decides a reason

def test_the_schemas_kinds_decide():
    real, whole, text = {"kind": "data", "dtype": "F32"}, {"kind": "data", "dtype": "I32"}, {"kind": "data", "dtype": "TEXT"}
    x, codes = {"dtypes": ["F32", "I32"]}, {"dtypes": ["I32"]}
    number, count, seed = ({"name": n, "value": v} for n, v in (("beta", "float|None"), ("M", "int|None"), ("seed", "int|estimator")))
    assert F.reason_of_function([whole, text], [x], []) == "integer" and F.reason_of_function([text], [x], []) == "text"
    assert F.reason_of_function([], [x], []) == "text"  # (it answers nothing: set_config)
    assert F.reason_of_function([real, whole], [x], []) is None
    assert F.reason_of_function([{"kind": "data"}], [x], []) is None  # (an output whose dtype is not stated decides nothing)
    # a window of M points has no real argument; one with a shape has; a seed is none
    assert F.reason_of_function([real], [codes], [count, seed]) == "undefined"
    assert F.reason_of_function([real], [], [count, number]) is None
    assert F.answer_sort({"kind": "scalar", "dtype": "I64", "text": "bool"}) == "integer"
    assert F.answer_sort({"kind": "data", "dtype": "U8", "text": "json"}) == "text"
    assert F.answer_sort({"kind": "data", "dtype": "I64", "kind_name": "Graph"}) == "text"


def test_the_row_that_names_an_operation_comes_before_a_pattern(tmp_path):
    path = tmp_path / "t.tsv"
    path.write_text("# note\nstats.*\ttext\ta\nstats.*.rvs\tdraw\tb\nstats.norm.rvs\towed\tc\nensemble.Forest\tdecision\td\n")
    rows = F.read_table(path)
    assert [F.row_of(rows, p) for p in ("stats.norm.rvs", "stats.beta.rvs", "stats.mean", "fft.fft")] == [
        "stats.norm.rvs", "stats.*.rvs", "stats.*", None]
    assert F.row_of(rows, "ensemble.Forest.from_arrays", "ensemble.Forest") == "ensemble.Forest"
    for line, words in (("a.b\tdecision", "a tab between"), ("a.b\tbecause\tx", "no reason"), ("a.b\t draw\tx", "no reason"),
                        ("stats.*\ttext\tx", "a second row")):
        path.write_text("stats.*\ttext\ta\n" + line + "\n")
        with pytest.raises(F.TableError, match=words):
            F.read_table(path)


# ---- what a class's gradient is read from

def gradient(e, ruled, forms=(), composed=(), read=()):
    source = SimpleNamespace(ruled=dict.fromkeys(ruled, 1), forms=dict(forms), composed=dict(composed), gradients=dict(read),
                             unnamed=C.Source.unnamed)
    return C.Source.class_gradient(source, dict({"methods": [], "attributes": [], "offered_methods": [], "family": "TEST",
                                                 "kind": 0, "role": "transformer"}, **e))


def member(name, inputs=(), arrays=()):
    return {"name": name, "inputs": [{"name": i} for i in inputs],
            "arrays": [dict({"dtypes": ["F32"], "held": False, "optional": False, "variadic": False}, **a) for a in arrays]}


def test_a_layer_that_takes_its_input_as_an_array_is_read():
    # (nn.Conv2d.forward(x): the input is an array of the call, not the X of a matrix)
    forward = member("forward", arrays=[{"name": "x"}, {"name": "mask", "optional": True}, {"name": "ids", "dtypes": ["I64"]}])
    assert gradient({"name": "Conv2d", "methods": [forward]}, ["Conv2d.forward"], {"Conv2d.forward": "net"}) == (["forward.x"], [])


def test_a_layer_that_is_declared_has_the_rule_of_the_model():
    ruled = ["Sequential.forward", "Sequential.loss_and_grads"]
    layer = {"name": "ReLU", "family": C.LAYERS, "kind": 130, "role": "spec"}
    assert gradient(layer, ruled) == (["Sequential.forward.X"], []) and gradient(layer, []) == ([], [])
    assert gradient(dict(layer, name="MSELoss", kind=1024), ruled) == (["Sequential.loss_and_grads.X"], [])
    assert gradient(dict(layer, family="NN_OPTIM"), ruled) == ([], [])


def test_a_rule_through_the_fit_names_the_fit():
    e = {"name": "ETS", "methods": [member("predict"), member("transform", ["X"])], "attributes": [{"name": "coef_"}]}
    assert gradient(e, ["ETS.predict", "ETS.transform", "ETS.coef_"]) == (["fit", "transform.X"], [])
    # the times a forecast is asked at take none
    assert gradient(e, ["ETS.transform"], {"ETS.transform": "prophet"}) == (["fit"], [])
    # a test that reads the fit's y says which of its arrays
    assert gradient(e, ["ETS.predict"], read={"ETS.fit": {"y": True}}) == (["fit.y"], [])
    # a method that is taken apart into its members' and takes nothing is no rule through a fit
    assert gradient(e, [], composed={"ETS": ("predict",)}) == ([], [C.UNNAMED])


def test_a_backward_that_is_refused_by_name_is_no_gradient():
    lane = {"calls": G.SESSION}
    assert C.lane_gradients(lane) == [("signal.wave", "taper")]
    said = {"method": "backward", "refusal": "the function 'signal.wave' has no derivative rule for these arguments"}
    assert C.lane_gradients({"calls": G.SESSION + [said]}) == []


def test_a_call_that_only_a_refused_backward_reaches_is_no_evidence():
    # (one leaf w; f(w) reaches the loss that runs, g(w) the one that is refused in words that do not name g)
    def function(name, answer):
        return {"method": "function", "also": {answer: "field:outputs#0"}, "values": [
            {"key": "function", "text": name}, {"key": "arguments", "text": '{"x": {"@input": 0}}'}, {"key": "inputs", "ref": "$w"}]}

    def total(of, name):
        return {"method": "sum", "values": [{"key": "input", "ref": of}], "as": name}

    def backward(loss, **more):
        return dict({"method": "backward", "values": [{"key": "loss", "ref": loss}]}, **more)
    leaf = {"method": "tensor", "values": [{"key": "requires_grad", "integer": 1}], "as": "$w"}
    calls = [leaf, function("m.f", "$a"), function("m.g", "$b"), total("$a", "$l"), total("$b", "$k"), backward("$l"),
             backward("$k", refusal="Every argument is a whole number"), {"method": "grad", "values": [{"key": "h", "ref": "$w"}]}]
    assert C.lane_gradients({"calls": calls}) == [("m.f", "x")]


def test_one_sentence_for_a_family_and_a_rule_that_serves_nothing():
    listed = rule_readers.served_arguments
    said = ". Its rule serves the rows; gradients are with respect to whichever of X, XA, w and VI it takes"
    assert listed(said, ("X", "Y", "w")) == ("X", "w") and listed(said, ("XA", "XB", "VI")) == ("XA", "VI")
    assert listed(". Its rule serves loc and lb (of 'log': lb)", ("loc", "lb")) == ("loc", "lb")
    assert rule_readers.serves_nothing(". It is itself a gradient, so its rule serves no argument") and not rule_readers.serves_nothing(said)


@pytest.mark.parametrize("path,names,want", [
    ("stats.gamma.expect", ("a", "loc", "scale", "func", "lb", "ub"), ("loc", "scale", "lb", "ub")),
    ("stats.gamma.fit", ("data", "a"), ("data",)),
    ("stats.levy_stable.fit", ("data", "alpha", "beta"), ("data",)),   # (these two served nothing until the densities that
    ("stats.ksone.nnlf", ("theta", "x"), ("x",)),                      # are a sum or an integral had a rule: rules_series_fit.mojo)
    ("stats.nbinom.cdf", ("k", "n", "p", "loc"), ("p",)),        # (n is the shape of an incomplete beta function)
    ("stats.nbinom.mean", ("n", "p", "loc"), ("n", "p", "loc")),
    ("stats.binom.var", ("n", "p", "loc"), ("p",)),              # (the row marks n: a whole number)
    ("stats.poisson_binom.pmf", ("k", "p", "loc"), ("p",)),
    ("stats.levy_stable.pdf", ("x", "alpha", "beta", "loc", "scale"), ("x", "loc", "scale", "alpha", "beta")),
    ("stats.zipf.pmf", ("k", "a", "loc"), ("a",)),
    ("stats.dunnett", ("samples", "control", "alternative"), ("samples", "control")),
    ("stats.distribution_cdf", ("law", "x", "y", "loc", "scale"), ("x", "y", "loc", "scale", "law")),
    ("sparse.hstack", ("blocks", "format"), ("blocks",)),
    ("spatial.distance.cosine", ("u", "v", "w"), ("u", "v")),
    ("spatial.distance.mahalanobis", ("u", "v", "VI"), ("u", "v", "VI")),
    ("optimize.brentq", ("f", "a", "b", "args"), ("args",)),
    ("special.sph_legendre_p", ("n", "m", "theta"), ("theta",)),
    ("mcrisk.gamma", ("flag", "S", "K", "t", "r", "sigma", "q"), ("S", "K", "t", "r", "sigma", "q")),
])
def test_the_registrations_name_what_their_rules_serve(path, names, want):
    assert path in rule_readers.ruled() and rule_readers.served_arguments(rule_readers.refusal_words(path), names) == want


@pytest.mark.parametrize("path", ["stats.hypergeom.pmf", "pde.heat_backward"])
def test_the_registrations_say_where_a_rule_serves_nothing(path):
    assert path in rule_readers.ruled() and rule_readers.serves_nothing(rule_readers.refusal_words(path))


# ---- the library's own sources

def test_a_familys_words_that_ask_its_own_find_are_read():
    # (resample/rules_drawn.mojo: `DrawnRules.find(name)`; one text that did not run lost the words of all)
    assert "the arrays whose rows it answers" in rule_readers.refusal_words("resample.resample")
    assert "rows it answers" not in rule_readers.refusal_words("signal.sosfiltfilt")


def test_the_cores_own_tables_are_read():
    assert rule_readers.class_forms()["Conv2d.forward"] == "net" and rule_readers.class_forms()["Ridge.coef_"] == "fit"
    assert "run" in rule_readers.composed_classes()["Program"] and "predict" in rule_readers.composed_classes()["Pipeline"]
    assert "thresholds" in rule_readers.class_reasons()["RandomForestClassifier"]


def test_the_librarys_table_of_reasons_is_read():
    rows = F.read_table(ROOT / F.TABLE)
    assert rows["stats.*.rvs"][0] == "draw" and {reason for reason, _ in rows.values()} <= set(F.REASONS) | {F.OWED}
    # every operation that the table says is owed says what its derivative is; no star does
    assert all("*" not in name and len(why) > 20 for name, (reason, why) in rows.items() if reason == F.OWED)


def test_what_a_call_declares_is_read_from_its_own_words():
    # (src/autograd/op_declared.mojo op_function_lifetime, run on the words of such a call: a function's carry no mark)
    assert F.node_declares("signal.sosfiltfilt") is True and F.node_declares("KMeans", takes_state=True) is False
