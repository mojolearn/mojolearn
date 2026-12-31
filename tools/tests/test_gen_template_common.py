# SPDX-License-Identifier: Apache-2.0
"""What the language templates share (tools/ops/adapter_templates/: plan.py, names.py, forms_expect.py, unread.py): each shared
piece by hand, over the smallest plan that decides it. No language is rendered, no manifest read.

    python3 -m pytest -q tools/tests/test_gen_template_common.py
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import forms_expect, names, plan, unread  # noqa: E402


def test_a_method_read_a_window_at_a_time():
    split = {"name": "split", "iterated": {"window": "split_window", "total": "count", "chunk": 8}}
    assert plan.iterated(split) == ("split_window", "count", 8)
    assert plan.iterated_of(split, {"split_window": "W", "count": "C"}) == ("W", "C", 8)
    assert plan.iterated_of(split, {"split_window": "W"}) is None
    assert plan.iterated({"iterated": {"window": "w"}}) is None and plan.iterated({}) is None
    assert plan.window_methods([split, {"name": "fit"}]) == {"split_window"}


def test_the_offer_keeps_a_part_or_says_why_not():
    left = []
    estimators = [{"name": "A", "parts": [{"name": "x"}, {"name": "y"}]}, {"name": "B", "parts": []}, {"name": "C", "parts": []}]

    def made(e):
        if e["name"] == "C":
            left.append(("C", None, "its own reason"))
            return None
        return e["name"], plan.offer_parts(e, e["parts"], lambda p: (p["name"] * 2, "no" if p["name"] == "y" else None), left,
                                           "%s (attribute)")
    assert plan.offer(estimators, lambda e: "not B" if e["name"] == "B" else None, made, left) == [("A", ["xx"])]
    assert left == [("A", "y (attribute)", "no"), ("B", None, "not B"), ("C", None, "its own reason")]


def test_one_state_is_the_only_output_and_always_there():
    state = {"kind": "state", "kind_name": "Model", "name": "m"}
    assert plan.one_state({"outputs": [state]}) is state
    assert plan.one_state({"outputs": [state, state]}) is None and plan.one_state({}) is None
    assert plan.one_state({"outputs": [dict(state, conditional=True)]}) is None
    assert plan.one_state({"outputs": [{"kind": "data"}]}) is None


def test_the_texts():
    assert plan.python_text([1]) == "(1,)" and plan.python_text([1, None, "a"]) == "(1, None, 'a')" and plan.python_text([]) == "()"
    assert plan.python_text({"k": [True]}) == "{'k': (True,)}" and plan.python_text("it's") == '"it\'s"'
    # a text's backslashes are the value's own, each once; a line break stays one line
    assert plan.python_text(r"(?u)\b\w\w+\b") == r"'(?u)\b\w\w+\b'" and plan.python_text("a\nb") == r"'a\nb'"
    assert plan.quoted('a"\\\n\t\ré\x01\x7f') == '"a\\"\\\\\\n\\t\\ré\\x01\\x7f"'
    assert plan.quoted("\x01", "\\u{%x}") == '"\\u{1}"'


def test_the_sentences_of_a_doc():
    said = {"device": "on %s.", "numeric_mode": "in %s."}
    owner = {"devices": ["cpu", "gpu"], "modes": []}
    assert plan.column_doc(owner, "device", said) == "on cpu, gpu."
    assert plan.column_doc(owner, "numeric_mode", said) == "" and plan.column_doc(owner, "alpha", said) == ""
    m = {"label_sets": True, "fit_keywords_of": "estimator", "x_rank4": True, "x_table": False}
    sentences = {"fit_keywords_of": "of %s", "x_rank4": "100% images", "x_table": "a table"}
    assert plan.method_notes(m, sentences) == ["100% images", "of estimator"]


def test_a_name_in_a_scope():
    taken = {"a": "the runtime"}

    def refusal(other):
        return names.Refused("taken by " + other)
    assert names.take(taken, "b", "method b", refusal) == "b" and taken["b"] == "method b"
    assert names.take(taken, "a", "method a", refusal, ("b", "a_")) == "a_" and taken["a"] == "the runtime"
    with pytest.raises(names.Refused, match="taken by the runtime"):
        names.take(taken, "a", "another", refusal, ("b",))
    assert not issubclass(names.NameClash, (names.Refused, ValueError))
    assert names.renamed_note("end", "end") == "" and names.renamed_note("end", "end_") == " Its core name is `end`."
    assert names.renamed_note("end", "end_", "A.end") == " Its core name is `A.end`."


def test_the_forms_tests_words():
    expect = [("call f", []), ("array x", ["rank=1", "sum=6"])]
    assert forms_expect.expected(expect, repr, "[%s]", "(%s, [%s])") == "[('call f', []), ('array x', ['rank=1', 'sum=6'])]"
    assert forms_expect.expected(expect[:1], repr, "[%s]", "(%s, [%s])", "(%s, nil)") == "[('call f', nil)]"
    lines = forms_expect.notice("# ", "class")
    assert len(lines) == 5 and all(line.startswith("# ") and len(line) <= 112 for line in lines)
    assert lines[1].startswith("# class per ") and lines[1].endswith(" each") and lines[2].startswith("# called with ")
    assert lines[3].endswith("with their ranks,") and lines[4] == "# shapes and sums, and each value's kind and value."
    assert forms_expect.notice("", "class", "stub_last_call")[3].endswith("in order with their")
    below = forms_expect.notice("", "class", each_below=True)
    assert below[1].endswith("forms_cases),") and below[2].startswith("each called with ")
    written = forms_expect.Written("vars")
    written["functions"]["f"] = 1
    written.start()
    assert written == {"functions": {}, "estimators": {}, "vars": {}}


def test_a_parameter_that_no_body_reads():
    literal = re.compile(r'"(?:\\.|[^"\\])*"')
    assert unread.code_only('f("x"); /* x */ g(y) // x', literal) == 'f("");   g(y) '
    assert unread.code_only('f("{x}")', literal, lambda text: " x " if "{x}" in text else "") == 'f("" x )'
    assert unread.closing("f(a(b), c) d", 1) == 9 and unread.closing("f(a", 1) == -1
    assert unread.pieces("a, b<c, d>,", "<", ">") == ["a", " b<c, d>", ""]
    assert unread.braced(["f() {", "  {}", "} // end"], 0, "{") == ("{\n  {}\n}", 2)

    def functions(lines):
        yield 0, "f", "x, y", lines[1]
    found = unread.unused("def f(x, y)\nreturn xy + y", functions, lambda text: text.split(", "))
    assert found == [(1, "f", "x")]
    assert unread.none_unused("t", "p", "text", []) == "text"
    with pytest.raises(unread.UnusedParameter, match=re.escape("t: p: 1 named parameter(s) the generated body never sends: line 1 f(... x ...). Fix")):
        unread.none_unused("t", "p", "text", found, ". Fix")
