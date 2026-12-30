# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TEXT OF A TABLE OF RULES (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"): how a line of a table is found and
cut, and a named value written as JSON. Moved here unchanged from autograd/function_rules_expr.mojo (`rule_cut`,
`rule_slice`, `rule_row`, `rule_array_names`), which imports them back, and out of the maps' rules (`_value_text`, here
`rule_value_text`), so that the engine's modules that read a table of
their own (autograd/member_compose.mojo THE LINE, the member node) compile these few functions and no rule.

CARE: each runs when a rule is bound or a path is first read, over one row's bytes. State: none. Unsafe memory
operations: none."""
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.native_json_value import json_float_text


def rule_cut(text: String, separator: Int) raises -> List[String]:
    """`text` at each `separator` byte; an empty text is one empty part."""
    var parts = List[String]()
    var one = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one row's bytes, once per rule bound)
        if Int(view[i]) == separator:
            parts.append(String(from_utf8=Span(one)))
            one.clear()
        else:
            one.append(view[i])
    parts.append(String(from_utf8=Span(one)))
    return parts^


def rule_slice(text: String, start: Int, end: Int) raises -> String:
    """Bytes [start, end) of a table's text."""
    var one = List[UInt8]()
    var view = text.as_bytes()
    for i in range(start, end):  # small-loop(one name's or number's bytes)
        one.append(view[i])
    return String(from_utf8=Span(one))


def rule_row(table: StaticString, name: String, mut row: String) raises -> Int:
    """The line of `table` whose first column names `name` (a comma parts two names of one function), into `row`; its
    line number, -1 when there is none. Once per function node per session, and once per name an expression calls."""
    var t = table.as_bytes()
    var want = name.as_bytes()
    var at = 0
    var line = 0
    while at < len(t):  # small-loop(the table's lines, once per lookup)
        var hit = False
        var same = True
        var k = 0
        var p = at
        while p < len(t):  # small-loop(one line's names)
            var ch = Int(t[p])
            if ch == ord(",") or ch == ord("|") or ch == ord("\n"):
                if same and k > 0 and k == len(want):
                    hit = True
                same = True
                k = 0
                if ch != ord(","):
                    break
            else:
                if k >= len(want) or t[p] != want[k]:
                    same = False
                k += 1
            p += 1
        var end = p
        while end < len(t) and Int(t[end]) != ord("\n"):  # small-loop(one line's bytes)
            end += 1
        if hit:
            var one = List[UInt8]()
            for i in range(at, end):  # small-loop(one line's bytes)
                one.append(t[i])
            row = String(from_utf8=Span(one))
            return line
        line += 1
        at = end + 1
    return -1


def rule_array_names(column: String) raises -> List[String]:
    """The arrays a row's second column names, without a default (`k:0`) or a shape's mark (`a-`)."""
    var names = List[String]()
    if column.byte_length() == 0:
        return names^
    var parts = rule_cut(column, ord(","))
    for j in range(len(parts)):  # small-loop(one function's arrays: at most five)
        var view = parts[j].as_bytes()
        var end = 0
        while end < len(view) and Int(view[end]) != ord(":") and Int(view[end]) != ord("-"):  # small-loop(one name)
            end += 1
        names.append(rule_slice(parts[j], 0, end))
    return names^


def rule_value_text(v: SchemaValue, mut fine: Bool) -> String:
    """A named value of the node as JSON; `fine` False for one that has no such form here."""
    if v.kind == SCHEMA_VALUE_NONE:
        return String("null")
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("true") if v.integer != 0 else String("false")
    if v.kind == SCHEMA_VALUE_INT:
        return String(v.integer)
    if v.kind == SCHEMA_VALUE_FLOAT:
        if v.number - v.number != 0.0:  # (an infinity or a NaN is no JSON number)
            fine = False
        return json_float_text(v.number)
    if v.kind == SCHEMA_VALUE_TEXT:
        if len(v.texts) == 0:
            return String("\"") + v.text + "\""
        var words = String("[")
        for k in range(len(v.texts)):  # small-loop(a list of names: one an axis)
            words += (String(", \"") if k > 0 else String("\"")) + v.texts[k] + "\""
        return words + "]"
    if (v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY) and v.cols == 0 and v.lent_count == 0:
        var items = String("[")
        for k in range(len(v.numbers)):  # small-loop(a list argument: axes, sizes, orders, labels)
            if k > 0:
                items += ", "
            if len(v.exact) == len(v.numbers):
                items += String(v.exact[k])
            else:
                if v.numbers[k] - v.numbers[k] != 0.0:
                    fine = False
                items += json_float_text(v.numbers[k])
        return items + "]"
    fine = False
    return String("")
