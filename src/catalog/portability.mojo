# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PORTABILITY: the records of portability.tsv that pass a filter over its columns by name. The file's header line says what the
columns are, so a column it gains needs no change here.

A record's cell `any` stands for every value. A transition with no record is unknown, and the answer says so: never yes.

Serial by nature: a file of a few hundred lines a call. No state."""
from std.os.path import exists
from core.numeric_profile_table import np_json_text
from catalog.table import TsvTable, tsv_read

comptime _FILE = "portability.tsv"
#: a cell that stands for every value
comptime _ANY = "any"


def _columns(table: TsvTable) -> String:
    var text = String("")
    for k in range(len(table.names)):  # small-loop(the file's columns)
        if k > 0:
            text += ", "
        text += table.names[k]
    return text^


def where_pairs(text: String, mut names: List[String], mut values: List[String]) raises:
    """The filters of a text "column=value,column=value", added to `names` and `values`."""
    var parts = text.split(",")
    for k in range(len(parts)):  # small-loop(the filters of one call)
        var part = String(String(parts[k]).strip())
        if part.byte_length() == 0:
            continue
        var at = part.find("=")
        if at < 1 or at == part.byte_length() - 1:
            raise Error("ValueError: mojolearn.catalog.portability: where is 'column=value' pairs with commas between, got '" + part
                        + "'")
        names.append(String(String(part[byte=0:at]).strip()))
        values.append(String(String(part[byte=at + 1:part.byte_length()]).strip()))
    _ = text.byte_length()


def catalog_portability(directory: String, names: List[String], values: List[String], as_json: Bool) raises -> String:
    """The records whose column `names[k]` is `values[k]`, or `any`, for every k: the header line and a line each, a tab between the
    cells; or, `as_json`, {"total": n, "records": [{column: cell}]}."""
    var path = directory + "/" + _FILE
    if not exists(path):
        raise Error("RuntimeError: mojolearn.catalog.portability: this catalog has no " + _FILE + ": reinstall the package")
    var known: List[String] = ["what"]
    var table = tsv_read(path, known, headed=True)
    var columns = List[Int]()
    for k in range(len(names)):  # small-loop(the filters of one call)
        var at = table.column(names[k])
        if at < 0:
            raise Error("ValueError: mojolearn.catalog.portability: the records have no column '" + names[k] + "': the columns are "
                        + _columns(table))
        columns.append(at)
    var rows = List[Int]()
    for r in range(table.rows):  # small-loop(the records: a few hundred)
        var passes = True
        for k in range(len(columns)):  # small-loop(the filters of one call)
            if not table.cell_is(r, columns[k], values[k]) and not table.cell_is(r, columns[k], _ANY):
                passes = False
                break
        if passes:
            rows.append(r)
    var text = String("")
    if as_json:
        text = '{"total": ' + String(len(rows)) + ', "records": ['
        for k in range(len(rows)):  # small-loop(the records answered)
            text += ", {" if k > 0 else "{"
            for c in range(len(table.names)):  # small-loop(the columns)
                if c > 0:
                    text += ", "
                text += np_json_text(table.names[c]) + ": " + np_json_text(table.cell(rows[k], c))
            text += "}"
        text += "]"
        if len(rows) == 0:
            text += ', "note": "unknown: no record of such a transition"'
        text += "}"
        return text^
    if len(rows) == 0:
        return String("unknown: no record of such a transition")
    for c in range(len(table.names)):  # small-loop(the columns)
        if c > 0:
            text += "\t"
        text += table.names[c]
    for k in range(len(rows)):  # small-loop(the records answered)
        text += "\n"
        for c in range(len(table.names)):  # small-loop(the columns)
            if c > 0:
                text += "\t"
            text += table.cell(rows[k], c)
    return text^
