# SPDX-License-Identifier: Apache-2.0
"""tools/ops/rule_readers.py over planted families: NOTHING OF A RULE IS PASSED OVER IN SILENCE. Each case plants the text of a family of
its own in the tree's place, with one thing lost, and asks that the family is named; and a rule's number that two families hold.
(The tree's own rules: tools/tests/test_rule_units.py.)

    python3 -m pytest -q tools/tests/test_rule_readers.py

The cases are independent, each with a package name of its own: pytest-xdist splits them (`-n auto`) when installed.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import rule_readers  # noqa: E402

GOOD = """from planted.numbers import FIRST


struct GoodRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return FIRST if name == "m.f" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= FIRST and rule <= FIRST + 1

    @staticmethod
    def words(name: String) raises -> String:
        return String(". Its rule serves x") if GoodRules.find(name) >= 0 else String("")


def rule_rows_good(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    return rule_rows_of[GoodRules](operation, ask, made)
"""


def renamed(name, **changes):
    """GOOD as the family `name` of the function m.g, with each text of `changes` ({"old": .., "new": ..}) put in."""
    text = GOOD.replace("Good", name.capitalize()).replace("_good", "_" + name).replace('"m.f"', '"m.g"')
    for old, new in changes.get("changes", ()):
        assert old in text, old
        text = text.replace(old, new)
    return text


@pytest.fixture
def plant(tmp_path, monkeypatch):
    """plant({a file's name: its text}): {the file's name: its module}, read in the tree's place. The package has a new name each time,
    for the reader keeps what it has read by a module's name."""
    package = "planted_" + re.sub(r"\W", "_", tmp_path.name)
    # (two constants of the tree that the reader itself asks: read, and kept, before the tree is taken away)
    assert rule_readers.constant("autograd.member_family", "MEMBER_WIDTH") > 0
    rule_readers.constant("core.rule_route", "RULE_OP_WORDS")
    monkeypatch.setattr(rule_readers, "SRC", tmp_path)
    monkeypatch.setattr(rule_readers, "function_units", lambda: {"m.f": "u", "m.g": "u"})
    (tmp_path / package).mkdir()

    def put(files):
        for name, text in dict(files, numbers="comptime FIRST = 700\n").items():
            (tmp_path / package / (name + ".mojo")).write_text(text.replace("planted.", package + "."))
        rows = {name: "%s.%s" % (package, name) for name, text in files.items() if "\ndef rule_rows_" in "\n" + text}
        monkeypatch.setattr(rule_readers, "all_rows", lambda: {"rule_rows_" + name: module for name, module in rows.items()})
        return rows
    return put


def test_a_family_is_read(plant):
    module = plant({"good": GOOD})["good"]
    assert rule_readers.claims(module) == {"m.f": 700}
    assert (rule_readers.refusal_words("m.f"), rule_readers.refusal_words("m.g")) == (". Its rule serves x", "")


def test_words_that_do_not_run_name_their_family_and_take_no_other_with_them(plant):
    lame = renamed("lame", changes=[('String(". Its rule serves x")', "a_word_the_reader_has_not(name)")])
    also = renamed("also")
    rows = plant({"good": GOOD, "lame": lame, "also": also})
    assert rule_readers.refusal_words("m.f") == ". Its rule serves x"  # (the lame family says nothing of m.f)
    with pytest.raises(rule_readers.Unread, match="a_word_the_reader_has_not") as why:
        rule_readers.refusal_words("m.g")
    assert list(why.value.failed) == [rows["lame"]] and rows["lame"] in str(why.value)
    assert why.value.said == ". Its rule serves x"  # (the other family's words are kept)


@pytest.mark.parametrize("text,said", [
    (GOOD.replace("def find(", "def finds("), "no `find`"),
    (GOOD.replace("def words(", "def word("), "no `words`"),
    (GOOD.replace("struct GoodRules(", "struct OtherRules("), "GoodRules, whose struct is not found"),
    (GOOD.replace('FIRST if name == "m.f"', 'FIRST if unknown(name)'), "unknown"),
    (GOOD.replace("FIRST if name", "ABSENT if name"), "ABSENT"),
    ("def rule_rows_good(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:\n    made.text += unknown(ask.name)\n"
     "    return False\n", "unknown"),
], ids=["no find", "no words", "no struct", "a find that does not run", "a constant that is not there", "words alone that do not run"])
def test_a_text_that_is_lost_names_its_family(plant, text, said):
    module = plant({"good": text})["good"]
    with pytest.raises(rule_readers.Unread) as why:
        rule_readers.claims(module)
        rule_readers.refusal_words("m.f")
    assert said in str(why.value) and module in str(why.value)


def test_a_rows_module_that_is_not_there_is_named(plant):
    plant({"good": GOOD})
    with pytest.raises(rule_readers.Unread, match="away.rows: there is no such file"):
        rule_readers.claims("away.rows")


def test_every_family_that_a_rows_function_asks_is_read(plant):
    # (spectral/rule_rows_sparse.mojo asks two, one of another file: that one was passed over, with the rule of operator_apply)
    other = renamed("other", changes=[("serves x", "serves y"), ("\n\n\nstruct", "\n\ncomptime SECOND = FIRST + 50\n\n\nstruct"),
                                      ("return FIRST if", "return SECOND if"),
                                      ("rule >= FIRST and rule <= FIRST + 1", "rule == SECOND")]).split("def rule_rows_")[0]
    both = GOOD.replace("import FIRST\n", "import FIRST\nfrom planted.other import OtherRules\n", 1).replace(
        "    return rule_rows_of[", "    if rule_rows_of[OtherRules](operation, ask, made):\n        return True\n    return rule_rows_of[")
    module = plant({"good": both, "other": other})["good"]
    assert rule_readers.claims(module) == {"m.f": 700, "m.g": 750}
    assert rule_readers.refusal_words("m.g") == ". Its rule serves y" and rule_readers.shared_numbers() == []


def test_rows_that_are_words_alone_are_run(plant):
    alone = ("from core.rule_route import RULE_OP_WORDS\n\n\n"
             "def rule_rows_alone(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:\n"
             '    if operation == RULE_OP_WORDS and ask.name == "m.g":\n        made.text += ". It moves with nothing"\n'
             "    return False\n")
    module = plant({"alone": alone})["alone"]
    assert (rule_readers.refusal_words("m.g"), rule_readers.refusal_words("m.f")) == (". It moves with nothing", "")
    assert rule_readers.claims(module) == {}


def test_a_number_that_two_families_hold_names_both(plant):
    # good holds 700 and 701, twin 701 and 702: 701 is both's. (On 2026-12-31 three lanes took 21880 at once)
    twin = renamed("twin", changes=[("return FIRST if", "return FIRST + 1 if"),
                                    ("rule >= FIRST and rule <= FIRST + 1", "rule == FIRST + 1 or rule == FIRST + 2")])
    rows = plant({"good": GOOD, "twin": twin})
    assert rule_readers.shared_numbers() == [
        (701, 701, ("GoodRules of " + rows["good"], "TwinRules of " + rows["twin"]))]
    assert rule_readers.shared_numbers([rows["good"]]) == []


# ------------------------------------------------------------------------------------------ the tree's own, where a text was once lost
def test_the_operators_family_and_the_rows_of_words_alone_are_read():
    assert {"sparse.linalg.operator_apply", "sparse.linalg.cg"} <= set(rule_readers.claims("spectral.rule_rows_sparse"))
    served = rule_readers.served_arguments(rule_readers.refusal_words("sparse.linalg.operator_apply"), ("operator", "x", "args"))
    assert served == ("x", "args")
    # (solve_bvp was a row of words alone; it has a rule since optimize/rules_bvp.mojo, whose words name what it serves)
    assert "integrate.solve_bvp" in rule_readers.ruled()
    assert "make it one of the parameters p" in rule_readers.refusal_words("integrate.solve_bvp")


@pytest.mark.parametrize("path,names,want", [
    ("sparse.linalg.cg", ("A", "b", "x0", "M", "args"), ("A", "b", "args")),
    ("sparse.linalg.splu_solve", ("L", "U", "perm_r", "perm_c", "rhs"), ("L", "U", "rhs")),
    ("sparse.linalg.expm_multiply", ("A", "B", "start", "t", "u"), ("A", "B", "u")),
    ("sparse.linalg.funm_multiply_krylov", ("f", "A", "b", "t", "args"), ("A", "b")),
    ("sparse.linalg.eigsh", ("A", "k", "M", "args"), ("A", "args")),
    ("sparse.linalg.laplacian_nd_apply", ("x", "grid_shape"), ("x",)),
    ("sparse.linalg.onenormest", ("A", "t"), ("A",)),
    ("ndimage.correlate", ("input", "weights", "origin"), ("input", "weights")),
    ("ndimage.map_coordinates", ("input", "coordinates", "order"), ("input", "coordinates")),
    ("ndimage.gaussian_filter", ("input", "sigma", "order"), ("input", "sigma")),
    ("ndimage.fourier_shift", ("input", "shift"), ("input",)),
    ("optimize.linprog", ("c", "A_ub", "b_ub", "A_eq", "b_eq", "bounds"), ("c", "A_ub", "b_ub", "A_eq", "b_eq")),
    ("optimize.solve_qp", ("P", "q", "A", "l", "u"), ("P", "q", "A", "l", "u")),
    ("optimize.nnls", ("A", "b", "maxiter"), ("A", "b")),
    ("mcrisk.monte_carlo_var", ("weights", "mean", "cov"), ("weights", "mean", "cov")),
    ("signal.system_output", ("U", "T", "X0"), ("U",)),
    ("utils.sparsefuncs.incr_mean_variance_axis", ("X", "axis", "last_mean", "last_var", "last_n", "weights"),
     ("X", "weights", "last_mean", "last_var")),
])
def test_the_refusals_name_what_their_rules_serve(path, names, want):
    # (each read against the rule's body: audit w1244a)
    assert path in rule_readers.ruled() and rule_readers.served_arguments(rule_readers.refusal_words(path), names) == want
