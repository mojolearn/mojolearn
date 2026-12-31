# SPDX-License-Identifier: Apache-2.0
"""tools/ops/capability_coverage.py, tools/ops/capability_facts.py and what tools/ops/gen_catalog.py says of a gradient that is not there:
over the three operations of test_gen_catalog.py's tree, with a case planted for each finding of the check. Expected values are worked
out here from the planted words.

    python3 -m pytest -q tools/tests/test_capability_coverage.py

The cases are independent, each in its own directory: pytest-xdist splits them (`-n auto`) when installed.
"""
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
NODE = "node %d" % F.node_code()


class Rules(G.Rules):
    class_forms = staticmethod(lambda: {"Scaler.transform": "over"})
    class_reasons = staticmethod(lambda: {"Scaler": "a planted reason"})


def put_table(tree, *rows):
    path = tree / F.TABLE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# path\treason\twhy\n" + "".join("\t".join(r) + "\n" for r in rows))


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
    # total sums an array of real numbers: nothing excuses it. Two operations are differentiable and calls of one node
    want = ["CAPABILITY OWED total"] + ([] if F.node_declares() else ["CAPABILITY UNDECLARED %s (2 operations)" % NODE])
    assert (code, lines) == (1, want)
    put_table(tree, ("total", "decision", "planted"))
    assert checked(tree, capsys)[1] == want[1:]


def test_the_baseline_passes_what_it_names_and_only_shrinks(tree, capsys):
    put_table(tree)
    assert V.main(["--write-baseline"], source(tree), tree) == 0
    held = V.read_baseline(tree / V.BASELINE)
    assert held == {("OWED", "total")} | (set() if F.node_declares() else {("UNDECLARED", NODE)})
    capsys.readouterr()
    assert checked(tree, capsys) == (0, [])

    class Written(Rules):  # total's rule is written: its line is no longer so
        ruled = staticmethod(lambda: {"signal.wave": 1, "Scaler.transform": 2, "total": 3})
    assert checked(tree, capsys, Written) == (1, ["CAPABILITY BASELINE OWED\ttotal"])
    assert V.main(["--write-baseline"], source(tree, Written), tree) == 0
    assert ("OWED", "total") not in V.read_baseline(tree / V.BASELINE)
    # and it does not come back: the operation that loses its rule again fails
    assert V.main(["--write-baseline"], source(tree), tree) == 0
    capsys.readouterr()
    assert checked(tree, capsys) == (1, ["CAPABILITY OWED total"])


def test_a_reason_that_speaks_of_nothing_fails(tree, capsys):
    put_table(tree, ("total", "decision", "planted"), ("signal.wave", "draw", "it has a rule"), ("gone.*", "text", "no such module"))
    lines = checked(tree, capsys)[1]
    assert [x for x in lines if " REASON " in x] == ["CAPABILITY REASON gone.*", "CAPABILITY REASON signal.wave"]


def test_words_that_can_not_be_read_fail(tree, capsys):
    class Unread(Rules):
        @staticmethod
        def refusal_words(path):
            unread = rule_readers.Unread("planted: a word")
            unread.said = ". Its rule serves x" if path == "signal.wave" else ""
            raise unread
    put_table(tree, ("total", "decision", "planted"))
    lines = [x for x in checked(tree, capsys, Unread)[1] if " UNREAD " in x]
    assert len(lines) == 1 and "planted: a word" in lines[0]
    # and what the other families say of the function is kept
    assert entries(tree, Unread)["signal.wave"]["differentiable_in"] == ["x", "taper"]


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
    assert {"optimizer_declared" in x["facets"] for x in e.values()} == {F.node_declares()}


def test_the_report_counts_every_operation_once(tree):
    put_table(tree)
    assert V.main([], source(tree), tree) == 0
    rows = [line.split("\t") for line in (tree / (V.REPORT + ".tsv")).read_text().splitlines()]
    assert rows[0] == ["what", "domain", "name", "value"]
    counts = {(r[1], r[2]): int(r[3]) for r in rows if r[0] == "count"}
    assert {d for d, _ in counts} == {"preprocessing", "signal", "mojolearn"}
    for domain in ("preprocessing", "signal", "mojolearn"):
        assert counts[domain, "operations"] == 1 == sum(
            counts[domain, n] for n in ("differentiable", "rule_unnamed", "none_defined", "owed"))
    assert counts["signal", "differentiable"] == counts["mojolearn", "owed"] == counts["preprocessing", "fits_on_device"] == 1
    assert [r for r in rows if r[0] == "owed"] == [["owed", "mojolearn", "total", "function"]]
    text = (tree / (V.REPORT + ".md")).read_text()
    assert "| all | 3 | 3 (100%) |" in text and "\n| `mojolearn` | 1 |" in text
    assert V.main([], source(tree), tree) == 0 and (tree / (V.REPORT + ".md")).read_text() == text  # (no date, no commit)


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
    ("stats.nbinom.cdf", ("k", "n", "p", "loc"), ("p",)),        # (n is the shape of an incomplete beta function)
    ("stats.nbinom.mean", ("n", "p", "loc"), ("n", "p", "loc")),
    ("stats.binom.var", ("n", "p", "loc"), ("p",)),              # (the row marks n: a whole number)
    ("stats.poisson_binom.pmf", ("k", "p", "loc"), ("p",)),
    ("sparse.hstack", ("blocks", "format"), ("blocks",)),
    ("spatial.distance.cosine", ("u", "v", "w"), ("u", "v")),
    ("spatial.distance.mahalanobis", ("u", "v", "VI"), ("u", "v", "VI")),
    ("optimize.brentq", ("f", "a", "b", "args"), ("args",)),
    ("special.sph_legendre_p", ("n", "m", "theta"), ("theta",)),
    ("mcrisk.gamma", ("flag", "S", "K", "t", "r", "sigma", "q"), ("S", "K", "t", "r", "sigma", "q")),
])
def test_the_registrations_name_what_their_rules_serve(path, names, want):
    assert path in rule_readers.ruled() and rule_readers.served_arguments(rule_readers.refusal_words(path), names) == want


@pytest.mark.parametrize("path", ["stats.landau.pdf", "stats.levy_stable.fit", "stats.zipf.pmf", "special.mathieu_a", "pde.heat_backward"])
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
    assert isinstance(F.node_declares(), bool)
