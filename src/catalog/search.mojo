# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEARCH: the operations of the index that hold the words of a question and pass its filters.

THE SCORE of an operation is the sum, over the question's words, of the best place that holds the word:

    10  the operation's own name (the last part of its path)
     8  another part of its path
     4  its keywords
     1  its summary

A word is a run of letters and digits, letter case apart. An operation that holds none of them is left out. Higher first, equal
ones by path. A question with no word lists every operation that passes the filters, by path.

THE FILTERS ARE NAMES: a facet asked for is looked up in facets.tsv, so one that the catalog gains needs no change here.

Not split over the cores: a question goes once through a few thousand lines of about 200 bytes, too little for tasks to repay their
start; no device: there is nothing here one could hold."""
from core.numeric_profile_table import np_json_text
from catalog.table import TsvTable, text_words, words_scored

comptime SCORE_NAME = 10
comptime SCORE_PATH = 8
comptime SCORE_KEYWORD = 4
comptime SCORE_SUMMARY = 1
#: the facets a set of bits can hold (a bit past it is refused, never lost)
comptime _BITS = 62


struct SearchFilter(Copyable, Movable):
    """What an operation must be: its domain and kind ("": any), the facets it must have (`need`) and must not (`bar`)."""

    var domain: String
    var kind: String
    var need: Int
    var bar: Int

    def __init__(out self):
        self.domain = String("")
        self.kind = String("")
        self.need = 0
        self.bar = 0


def _names(table: TsvTable, column: Int) -> String:
    """A column's values as "a, b, c". Refusals only."""
    var text = String("")
    for r in range(table.rows):  # small-loop(a short file's rows)
        if r > 0:
            text += ", "
        text += table.cell(r, column)
    return text^


def facet_bit(facets: TsvTable, name: String) raises -> Int:
    """The set that holds the facet `name` alone; a name facets.tsv has not is refused with those it has."""
    var name_at = facets.column("name")
    for r in range(facets.rows):  # small-loop(the facets: about fifteen)
        if facets.cell_is(r, name_at, name):
            var bit = facets.number(r, facets.column("bit"), "facets.tsv")
            if bit >= _BITS:
                raise Error("ValueError: mojolearn.catalog: the bit " + String(bit) + " of the facet " + name + " is past "
                            + String(_BITS - 1))
            return 1 << bit
    raise Error("ValueError: mojolearn.catalog.search: no facet is named '" + name + "': the facets are " + _names(facets, name_at))


def facets_asked(facets: TsvTable, text: String) raises -> Int:
    """The set of the facets a comma-separated text names."""
    var need = 0
    var parts = text.split(",")
    for k in range(len(parts)):  # small-loop(the facets one call names)
        var name = String(String(parts[k]).strip())
        if name.byte_length() > 0:
            need |= facet_bit(facets, name)
    _ = text.byte_length()
    return need


def _name_start(table: TsvTable, row: Int, path_at: Int) -> Int:
    """Where the last part of a row's path starts in the file's text."""
    var k = row * len(table.names) + path_at
    var view = table.text.as_bytes()
    var at = table.ends[k]
    while at > table.starts[k] and view[at - 1] != UInt8(ord(".")):  # small-loop(one name's bytes)
        at -= 1
    return at


def _placed(table: TsvTable, rows: List[Int], scores: List[Int], row: Int, score: Int, path_at: Int) -> Int:
    """Where `row` goes among the rows found: after every higher score, and after an equal one whose path is not after its own."""
    var low = 0
    var high = len(rows)
    while low < high:  # small-loop(a bisection)
        var mid = (low + high) // 2
        if scores[mid] > score or (scores[mid] == score and not table.cell_before(row, rows[mid], path_at)):
            low = mid + 1
        else:
            high = mid
    return low


def _domains(index: TsvTable) -> String:
    """The index's domains, each once, in its order. The refusal of an unknown one only."""
    var column = index.column("domain")
    var told = List[String]()
    var text = String("")
    for r in range(index.rows):  # small-loop(the operations, on a refusal)
        var known = False
        for k in range(len(told)):  # small-loop(the domains)
            known = known or index.cell_is(r, column, told[k])
        if not known:
            if len(told) > 0:
                text += ", "
            text += index.cell(r, column)
            told.append(index.cell(r, column))
    return text^


def catalog_search(index: TsvTable, facets: TsvTable, query: String, asked: SearchFilter, limit: Int,
                   as_json: Bool) raises -> String:
    """The first `limit` operations found: a line each, path, kind and summary with a tab between; or, `as_json`, {"total": how many
    were found, "operations": [{path, kind, domain, facets: [names], summary}]}."""
    var wanted = text_words(query)
    if len(wanted) == 0 and String(query.strip()).byte_length() > 0:
        raise Error("ValueError: mojolearn.catalog.search: query '" + query + "' holds no word")
    var path_at = index.column("path")
    var kind_at = index.column("kind")
    var domain_at = index.column("domain")
    var facets_at = index.column("facets")
    var summary_at = index.column("summary")
    var keywords_at = index.column("keywords")
    var columns = len(index.names)
    var any_domain = asked.domain.byte_length() == 0
    var any_kind = asked.kind.byte_length() == 0
    var known_domain = any_domain
    var rows = List[Int]()
    var scores = List[Int]()
    var best = List[Int](length=len(wanted), fill=0)
    for r in range(index.rows):  # small-loop(the operations: a few thousand, once a call; the module note)
        if not any_domain:
            if not index.cell_is(r, domain_at, asked.domain):
                continue
            known_domain = True
        if not any_kind and not index.cell_is(r, kind_at, asked.kind):
            continue
        var bits = index.number(r, facets_at, "index.tsv")
        if (bits & asked.need) != asked.need or (bits & asked.bar) != 0:
            continue
        var score = 0
        if len(wanted) > 0:
            for k in range(len(wanted)):  # small-loop(the question's words)
                best[k] = 0
            var cell = r * columns
            var name = _name_start(index, r, path_at)
            words_scored(index.text, name, index.ends[cell + path_at], wanted, SCORE_NAME, best)
            words_scored(index.text, index.starts[cell + path_at], name, wanted, SCORE_PATH, best)
            words_scored(index.text, index.starts[cell + keywords_at], index.ends[cell + keywords_at], wanted, SCORE_KEYWORD, best)
            words_scored(index.text, index.starts[cell + summary_at], index.ends[cell + summary_at], wanted, SCORE_SUMMARY, best)
            for k in range(len(wanted)):  # small-loop(the question's words)
                score += best[k]
            if score == 0:
                continue
        var at = _placed(index, rows, scores, r, score, path_at)
        rows.insert(at, r)
        scores.insert(at, score)
    if not known_domain:
        raise Error("ValueError: mojolearn.catalog.search: no domain is named '" + asked.domain + "': the domains are "
                    + _domains(index))
    var shown = min(limit, len(rows))
    var text = String("")
    if not as_json:
        for k in range(shown):  # small-loop(the operations answered)
            if k > 0:
                text += "\n"
            text += index.cell(rows[k], path_at) + "\t" + index.cell(rows[k], kind_at) + "\t" + index.cell(rows[k], summary_at)
        if shown == 0:
            text = String("no operation matches")
        return text^
    var name_at = facets.column("name")
    var bit_at = facets.column("bit")
    text = '{"total": ' + String(len(rows)) + ', "operations": ['
    for k in range(shown):  # small-loop(the operations answered)
        var r = rows[k]
        if k > 0:
            text += ", "
        text += '{"path": ' + np_json_text(index.cell(r, path_at)) + ', "kind": ' + np_json_text(index.cell(r, kind_at))
        text += ', "domain": ' + np_json_text(index.cell(r, domain_at)) + ', "facets": ['
        var bits = index.number(r, facets_at, "index.tsv")
        var told = 0
        for f in range(facets.rows):  # small-loop(the facets)
            if (bits >> facets.number(f, bit_at, "facets.tsv")) & 1 == 0:
                continue
            if told > 0:
                text += ", "
            text += np_json_text(facets.cell(f, name_at))
            told += 1
        text += '], "summary": ' + np_json_text(index.cell(r, summary_at)) + "}"
    text += "]}"
    return text^
