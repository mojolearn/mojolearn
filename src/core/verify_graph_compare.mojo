# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The comparison of two verify-graph reports (core/verify_profiles.mojo `verify_graph --expect`), cut out of that
module on 2026-12-16 so that a native check runs it alone (tests/native/verify_graph_compare_check.mojo): this file
reads two JSON texts and nothing else; it runs no lane.

A case a report's column cannot run (status cannot_run: the lane's NOT_ON_COLUMN) is no failure of that report, as in
the verify's own verdict and the program commands, and is left out of the comparison (it has no digest); at least one
case must have run on both sides. Serial by nature: a handful of cases, a few bytes each.
"""
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, json_parse, json_member, json_kind, json_count, json_item, json_string,
)

comptime GRAPH_FORMAT = "mojolearn-graph-verification-core/1"


def _text_list(text: String) -> List[UInt8]:
    var dst = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one report's bytes)
        dst.append(view[i])
    return dst^


def _graph_side(doc: JsonDoc, root: Int, label: String, mut errors: List[String], mut names: List[String]) raises:
    """One report's half of `compare_reports`: its format, identical mode, case coverage and every case passed; its
    case names appended to `names`."""
    var fm = json_member(doc, root, String("format")) if root >= 0 else -1
    if root < 0 or json_kind(doc, root) != JSON_OBJECT or fm < 0 or json_string(doc, fm) != GRAPH_FORMAT:
        errors.append(label + ": schema or coverage differs")
        return
    var backend = json_member(doc, root, String("backend"))
    var mode = json_member(doc, backend, String("numeric_mode")) if backend >= 0 else -1
    if mode < 0 or doc.text[mode] != "1":
        errors.append(label + ": native identical mode is unproven")
    var cases = json_member(doc, root, String("cases"))
    var expected_cases = json_member(doc, root, String("expected_cases"))
    if cases < 0 or expected_cases < 0 or json_count(doc, cases) != json_count(doc, expected_cases):
        errors.append(label + ": missing or unexpected cases")
        return
    for i in range(json_count(doc, expected_cases)):  # small-loop(the report's cases)
        var name = json_string(doc, json_item(doc, expected_cases, i))
        var row = json_member(doc, cases, name)
        var status = json_member(doc, row, String("status")) if row >= 0 else -1
        # a case this library's column cannot run (cannot_run: NOT_ON_COLUMN) is no failure of the report, as in the
        # verify's own verdict and the program commands; the comparison leaves it out (it has no digest to compare)
        if status < 0 or (json_string(doc, status) != "passed" and json_string(doc, status) != "cannot_run"):
            errors.append(label + ": incomplete " + name)
        names.append(name^)


def _graph_case_ran(doc: JsonDoc, cases: Int, name: String) raises -> Bool:
    """True when case `name` of a report ran to its digest (status passed); False for a cannot_run case."""
    var row = json_member(doc, cases, name)
    var status = json_member(doc, row, String("status")) if row >= 0 else -1
    return status >= 0 and json_string(doc, status) == "passed"


def graph_compare(actual_text: String, expected_text: String) raises -> List[String]:
    """`compare_reports(actual, expected)` of the old verify-graph: both of this format, identical mode and the same
    cases, every case passed with its one output digest or cannot run on its column; then the output of every case
    that ran on both sides equal (at least one must). The errors (none: matched)."""
    var errors = List[String]()
    var ad = JsonDoc()
    var ed = JsonDoc()
    var ar = json_parse(ad, _text_list(actual_text))
    var er = -1
    try:
        er = json_parse(ed, _text_list(expected_text))
    except problem:
        errors.append(String("reference could not be read: ") + String(problem))
        return errors^
    var names = List[String]()
    _graph_side(ad, ar, String("actual"), errors, names)
    var ignored = List[String]()
    _graph_side(ed, er, String("expected"), errors, ignored)
    if len(errors) > 0:
        return errors^
    var a_cases = json_member(ad, ar, String("cases"))
    var e_cases = json_member(ed, er, String("cases"))
    var compared = 0
    for i in range(len(names)):  # small-loop(the cases)
        var a_row = json_member(ad, a_cases, names[i])
        var e_row = json_member(ed, e_cases, names[i])
        if e_row < 0:
            errors.append(String("missing or unexpected cases: ") + names[i])
            continue
        if not _graph_case_ran(ad, a_cases, names[i]) or not _graph_case_ran(ed, e_cases, names[i]):
            continue  # cannot_run on a side: nothing to compare
        compared += 1
        var a_digest = json_member(ad, a_row, String("digest"))
        var e_digest = json_member(ed, e_row, String("digest"))
        if a_digest < 0 or e_digest < 0 or json_string(ad, a_digest) != json_string(ed, e_digest):
            errors.append(String("output words differ: ") + names[i])
    if compared == 0 and len(errors) == 0:
        errors.append(String("no case ran on both sides: nothing was compared"))
    return errors^
