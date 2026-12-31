# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LAW'S ROW AS THE EXPRESSION DIFFERENTIATOR READS IT: the arrays of every distribution's function a row calls, written in from the
laws' tables (`law_named`). A leaf: the laws' own rules read it (metricsfn/rules_laws.mojo, which held it, and its kin in the unit
statfit) and so does the fit by the implicit function theorem (metricsfn/rules_fitted.mojo), which the statistics of samples (unit statfn)
compile without the laws' rules.

CARE: once per row read when a rule is bound. State: none. Unsafe memory operations: none."""
from autograd.function_rules_expr import _is_digit, _is_letter
from autograd.rule_text import rule_array_names, rule_cut, rule_row, rule_slice
from metricsfn.rules_laws_table import LAW_RULES, MASS_RULES


def _arrays_of(law: String, function: String) raises -> String:
    """The arrays of `law`'s `function`, parted by commas: x (a discrete law's k), then its shapes; the shapes alone for its
    mean, variance and entropy."""
    var row = String("")
    var variable = String("x")
    if rule_row(LAW_RULES, law, row) < 0:
        variable = String("k")
        if rule_row(MASS_RULES, law, row) < 0:
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no distribution '" + law + "'")
    var names = rule_array_names(rule_cut(row, ord("|"))[1])
    var text = String("")
    if not (function == "mean" or function == "var" or function == "entropy"):
        text = variable^
    for j in range(len(names)):  # small-loop(the law's shapes: at most four)
        if text.byte_length() > 0:
            text += ","
        text += names[j]
    return text^


def law_named(text: String) raises -> String:
    """`text`, a row or an expression of the laws' tables, with the arrays of every law's function it calls written in:
    `ncf.pdf(X,a,b,c)` is `ncf.pdf[x,dfn,dfd,nc](X,a,b,c)`, as autograd/function_rules_expr.mojo reads a call. Once per row
    read when a rule is bound; a text that calls no law is itself."""
    var view = text.as_bytes()
    var n = len(view)
    var made = String("")
    var start = 0
    var i = 0
    while i < n:  # small-loop(one row's bytes, once per rule bound)
        if _is_digit(Int(view[i])):
            while i < n and (_is_digit(Int(view[i])) or Int(view[i]) == ord(".") or Int(view[i]) == ord("e")):  # small-loop(a number)
                i += 1
            continue
        if not _is_letter(Int(view[i])):
            i += 1
            continue
        var j = i
        var dot = -1
        while j < n and (_is_letter(Int(view[j])) or _is_digit(Int(view[j])) or Int(view[j]) == ord(".")):  # small-loop(a name)
            if Int(view[j]) == ord("."):
                dot = j
            j += 1
        if dot >= 0 and j < n and Int(view[j]) == ord("("):
            made += rule_slice(text, start, j) + "[" + _arrays_of(rule_slice(text, i, dot), rule_slice(text, dot + 1, j)) + "]"
            start = j
        i = j
    if start == 0:
        return text.copy()
    return made + rule_slice(text, start, n)
