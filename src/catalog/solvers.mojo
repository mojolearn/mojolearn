# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SOLVERS: which of the library's optimizers fit a problem that is stated by its properties, the best first, each with its reason, and
of every other one why it does not (lane w1353).

THE RULES ARE A TABLE, two files of the catalog (written from src/core/schema/solver_methods.tsv and solver_properties.tsv):

  solver_properties.tsv   name, kind, meaning. kind: `must`, a method that does not take it can not solve the problem; `structure`, a
                          form that some methods are made for and the others do not use; `wish`, it only ranks
  solver_methods.tsv      path, method (the word of its argument method=, "-" none), needs, takes, best_for (properties, commas
                          between, "-" none), most ("-": nothing bounds it), why. In the order of preference

`most` IS ARITHMETIC, NEVER A JUDGEMENT: 1 for a function of one variable, else the most variables n at which what the method holds or
evaluates at once, which its `why` states, is still at most 2147483647 numbers, the longest array an index here counts: a matrix of n by n
(46340), the 2^n corners of a box (30), a grid of 20^n (7); or that its code takes: 15 n points of n numbers, at most 2^30
(optimize/global_fn_entry.mojo `members * n`: 8460). That a method is slow before then is said by the property many_variables, which ranks
the ones that hold vectors alone.

A METHOD FITS when it takes every `must` that is stated, everything it needs is stated, and the variables are no more than its most. Of
those that fit, one that is best for more of what is stated comes first; equal ones stay in the table's order. So a new method or
property is a row, and no change here.

Serial by nature: some forty rows a call. No state."""
from std.os.path import exists
from core.numeric_profile_table import np_json_text
from catalog.search import _names
from catalog.table import TsvTable, tsv_read

comptime _METHODS = "solver_methods.tsv"
comptime _PROPERTIES = "solver_properties.tsv"
#: a cell that holds nothing
comptime _NONE = "-"


def _table(directory: String, name: String, known: List[String]) raises -> TsvTable:
    var path = directory + "/" + name
    if not exists(path):
        raise Error("RuntimeError: mojolearn.catalog.solvers: this catalog has no " + name + ": reinstall the package")
    return tsv_read(path, known, headed=True)


def _holds(cell: String, word: String) -> Bool:
    """Whether a cell's list names `word`."""
    return ("," + cell + ",").find("," + word + ",") >= 0


def _row_named(properties: TsvTable, name: String) raises -> Int:
    """The row of the property `name`; another name is refused with those there are."""
    var name_at = properties.column("name")
    for r in range(properties.rows):  # small-loop(the properties: about twenty)
        if properties.cell_is(r, name_at, name):
            return r
    raise Error("ValueError: mojolearn.catalog.solvers: no property is named '" + name + "': the properties are "
                + _names(properties, name_at))


def _asked(properties: TsvTable, text: String) raises -> List[Int]:
    """The rows of the properties a comma-separated text names, each once."""
    var rows = List[Int]()
    var parts = text.split(",")
    for k in range(len(parts)):  # small-loop(the properties one call names)
        var name = String(String(parts[k]).strip())
        if name.byte_length() == 0:
            continue
        var r = _row_named(properties, name)
        if r not in rows:
            rows.append(r)
    _ = text.byte_length()
    return rows^


def _called(properties: TsvTable, row: Int) -> String:
    """A property in a reason: its name and, in brackets, what it means."""
    return properties.cell(row, properties.column("name")) + " (" + properties.cell(row, properties.column("meaning")) + ")"


def _reasons(methods: TsvTable, properties: TsvTable, r: Int, asked: List[Int], dimension: Int) raises -> List[String]:
    """Why method `r` does not fit the problem; none where it does."""
    var said = List[String]()
    var name_at = properties.column("name")
    var kind_at = properties.column("kind")
    var takes = methods.cell(r, methods.column("takes"))
    for k in range(len(asked)):  # small-loop(the properties stated)
        if properties.cell_is(asked[k], kind_at, "must") and not _holds(takes, properties.cell(asked[k], name_at)):
            said.append("it does not take " + _called(properties, asked[k]))
    var listed = methods.cell(r, methods.column("needs"))
    var needs = listed.split(",")
    for k in range(len(needs)):  # small-loop(what one method needs)
        var name = String(needs[k])
        if name == _NONE:
            continue
        var row = _row_named(properties, name)
        if row not in asked:
            said.append("it is for a problem with " + _called(properties, row))
    _ = listed.byte_length()  # (the parts above are views of it)
    var most_at = methods.column("most")
    if not methods.cell_is(r, most_at, _NONE):
        var most = methods.number(r, most_at, _METHODS)
        if dimension > most:
            said.append("it is meant for at most " + String(most) + (" variable" if most == 1 else " variables"))
        elif most == 1 and dimension == 0:
            said.append("it is for a function of one variable: say dimension=1")
    return said^


def _texts(words: List[String]) -> String:
    """A JSON list of texts."""
    var text = String("[")
    for k in range(len(words)):  # small-loop(one list's words)
        text += (", " if k > 0 else "") + np_json_text(words[k])
    return text + "]"


def _method_json(methods: TsvTable, r: Int) -> String:
    """The members that name a method: its path and its word, null for none."""
    var text = '{"path": ' + np_json_text(methods.cell(r, methods.column("path"))) + ', "method": '
    if methods.cell_is(r, methods.column("method"), _NONE):
        return text + "null"
    return text + np_json_text(methods.cell(r, methods.column("method")))


def _method_text(methods: TsvTable, r: Int) -> String:
    """A method on a line: its path, and method='...' where it has a word."""
    var text = methods.cell(r, methods.column("path"))
    if methods.cell_is(r, methods.column("method"), _NONE):
        return text^
    return text + " method='" + methods.cell(r, methods.column("method")) + "'"


def catalog_solvers(directory: String, text: String, dimension: Int, limit: Int, as_json: Bool) raises -> String:
    """The first `limit` methods that fit the problem whose properties `text` names (module note), and why each other one does not:
    lines, or, `as_json`, {"problem": {properties, dimension}, "total", "solvers": [{path, method, best_for, why}], "excluded":
    [{path, method, reasons}]}. `dimension`: the count of variables, 0 where it is not said."""
    var property_columns: List[String] = ["name", "kind", "meaning"]
    var method_columns: List[String] = ["path", "method", "needs", "takes", "best_for", "most", "why"]
    var properties = _table(directory, _PROPERTIES, property_columns)
    var methods = _table(directory, _METHODS, method_columns)
    var asked = _asked(properties, text)
    var name_at = properties.column("name")
    var best_at = methods.column("best_for")
    var names = List[String]()
    for k in range(len(asked)):  # small-loop(the properties stated)
        names.append(properties.cell(asked[k], name_at))
    var rows = List[Int]()
    var scores = List[Int]()
    var out_json = String("")
    var out_text = String("")
    var excluded = 0
    for r in range(methods.rows):  # small-loop(the methods: about forty)
        var said = _reasons(methods, properties, r, asked, dimension)
        if len(said) > 0:
            out_json += (", " if excluded > 0 else "") + _method_json(methods, r) + ', "reasons": ' + _texts(said) + "}"
            out_text += "\n" + _method_text(methods, r) + ": " + said[0]
            excluded += 1
            continue
        var best = methods.cell(r, best_at)
        var score = 0
        for k in range(len(names)):  # small-loop(the properties stated)
            score += 1 if _holds(best, names[k]) else 0
        var at = len(rows)
        while at > 0 and scores[at - 1] < score:  # small-loop(the methods that fit)
            at -= 1
        rows.insert(at, r)
        scores.insert(at, score)
    var shown = min(limit, len(rows))
    var why_at = methods.column("why")
    if not as_json:
        var lines = String("")
        for k in range(shown):  # small-loop(the methods answered)
            lines += ("\n" if k > 0 else "") + _method_text(methods, rows[k]) + "\t" + methods.cell(rows[k], why_at)
        if shown == 0:
            lines = String("no method fits the problem as it is stated")
        if excluded > 0:
            lines += "\n\nleft out:" + out_text
        return lines^
    var answer = '{"problem": {"properties": ' + _texts(names) + ', "dimension": ' + (String(dimension) if dimension > 0 else String("null"))
    answer += '}, "total": ' + String(len(rows)) + ', "solvers": ['
    for k in range(shown):  # small-loop(the methods answered)
        var best = methods.cell(rows[k], best_at)
        var matched = List[String]()
        for p in range(len(names)):  # small-loop(the properties stated)
            if _holds(best, names[p]):
                matched.append(names[p].copy())
        answer += (", " if k > 0 else "") + _method_json(methods, rows[k]) + ', "best_for": ' + _texts(matched)
        answer += ', "why": ' + np_json_text(methods.cell(rows[k], why_at)) + "}"
    return answer + '], "excluded": [' + out_json + "]}"
