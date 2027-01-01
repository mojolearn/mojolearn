# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of the catalog's reader (suite bodies only, `run_checks`; the TestSuite entry is checks/native_tests/
catalog_check.mojo), of what a verify test cannot state: the same questions through the C interface over whole answers are
core/schema/verify_lanes.d/catalog_w1211.json's.

    the file       a header in another order with a column no reader knows; a line that is cut; an offset that is no number
    the order      equal scores by path where the index is not sorted
    the kept index one read a process: a file changed afterwards is not read again, and another directory is not taken for it
    one build      the catalog's words beside a library's: equal, a number in quotes, one that differs, and nothing in common
    the unknown    a transition with no record is said to be unknown
    the extents    an answer's length as a formula of the arguments' (catalog/composition.mojo)

Every expectation is worked by hand from files of a few lines, written into a directory of this process."""
from std.os import mkdir
from std.os.path import isdir
from catalog.composition import _Axes, _any_rank, _extent, _forms
from catalog.describe import catalog_describe, catalog_json
from catalog.installed import catalog_agrees
from catalog.kept import catalog_index_kept, catalog_index_read
from catalog.portability import catalog_portability
from catalog.search import SearchFilter, catalog_search
from catalog.table import text_words, tsv_read
from checks.native_tests.testsuite_cases import require
from core.native_json_value import JsonDoc, json_add_array, json_count, json_item, json_string
from core.verify_scratch import verify_scratch_dir

comptime _FACETS = "bit\tname\tmeaning\n0\tcpu\truns on the CPU\n1\tgpu\truns on a GPU\n"


def _home(which: String) raises -> String:
    var home = verify_scratch_dir() + "/catalog-check-" + which
    if not isdir(home):
        mkdir(home, 0o700)
        mkdir(home + "/shards", 0o700)
    return home^


def _put(path: String, text: String) raises:
    with open(path, "w") as fh:
        fh.write(text)


def _is(got: String, wanted: String, what: String) raises:
    require(got == wanted, what + ": got '" + got + "', wanted '" + wanted + "'")


def _refusal(directory: String) -> String:
    """The words an index is refused in, "" when it is read."""
    try:
        _ = catalog_index_read(directory)
    except problem:
        return String(problem)
    return String("")


def check_file() raises:
    var home = _home("file")
    _put(home + "/facets.tsv", _FACETS)
    # the columns by their names: summary before kind, and one, colour, that no reader asks for
    _put(home + "/index.tsv",
         "path\tsummary\tkind\tdomain\tcolour\tfacets\tshard\toffset\tlength\tkeywords\n"
         "a.f\tAdds.\tfunction\ta\tred\t3\ta.jsonl\t0\t24\tplus\n\n")
    var held = catalog_index_read(home)
    require(held.index.rows == 1, "an empty line is a row")
    _is(catalog_search(held.index, held.facets, "PLUS", SearchFilter(), 20, False), "a.f\tfunction\tAdds.", "the columns by name")
    # one entry, a member a line
    _put(home + "/shards/a.jsonl", '{"path":"a.f","n":[1,2]}\n')
    _is(catalog_describe(held, "a.f", "", False), '{\n  "path": "a.f",\n  "n": [\n    1,\n    2\n  ]\n}', "the entry, indented")
    _put(home + "/index.tsv", "a.f\tfunction\ta\t3\ta.jsonl\t0\n")
    require(_refusal(home).find("line 1 has 6 of the 9 columns") >= 0, "a cut line: " + _refusal(home))
    _put(home + "/index.tsv", "a.f\tfunction\ta\tthree\ta.jsonl\t0\t24\tAdds.\tplus\n")
    var other = catalog_index_read(home)
    var said = String("")
    try:
        _ = catalog_search(other.index, other.facets, "plus", SearchFilter(), 20, False)
    except problem:
        said = String(problem)
    require(said.find("the facets of its row 1 is no count: 'three'") >= 0, "facets that are no number: " + said)


def check_order() raises:
    var home = _home("order")
    _put(home + "/facets.tsv", _FACETS)
    _put(home + "/index.tsv",
         "b.zeta\tfunction\tb\t1\tb.jsonl\t0\t2\tz\tadd\n"
         "a.beta\tfunction\ta\t1\ta.jsonl\t0\t2\ty\tadd\n"
         "a.alpha\tfunction\ta\t1\ta.jsonl\t0\t2\tx\tadd\n"
         "c.add\tfunction\tc\t1\tc.jsonl\t0\t2\tw\tplus\n")
    var held = catalog_index_read(home)
    _is(catalog_search(held.index, held.facets, "add", SearchFilter(), 20, False),
        "c.add\tfunction\tw\na.alpha\tfunction\tx\na.beta\tfunction\ty\nb.zeta\tfunction\tz", "10, then the three 4s by path")
    _is(catalog_search(held.index, held.facets, "subtract", SearchFilter(), 20, False), "no operation matches", "none")
    var words = text_words("  Solve_IVP, solve-ivp 2")
    require(len(words) == 3 and words[0] == "solve" and words[1] == "ivp" and words[2] == "2", "a question's words, each once")


def check_kept() raises:
    var home = _home("kept")
    _put(home + "/facets.tsv", _FACETS)
    _put(home + "/index.tsv", "a.f\tfunction\ta\t1\ta.jsonl\t0\t2\tone\tk\n")
    var first = catalog_index_kept(home)
    _is(first[].directory, home, "the kept index's directory")
    _put(home + "/index.tsv", "a.g\tfunction\ta\t1\ta.jsonl\t0\t2\ttwo\tk\n")
    _is(catalog_index_kept(home)[].index.cell(0, 0), "a.f", "a second question reads no file")
    require(catalog_index_kept(home + "/shards")[].directory != home + "/shards", "another directory's index is not the kept one")


def _agreement(stated: String, library: String, mut differ: String) raises -> Bool:
    var doc = JsonDoc()
    var a = catalog_json(doc, stated, "the catalog's words")
    var b = catalog_json(doc, library, "the library's words")
    var names = json_add_array(doc)
    var agree = catalog_agrees(doc, a, b, names)
    differ = String("")
    for k in range(json_count(doc, names)):  # small-loop(the names that differ)
        differ += json_string(doc, json_item(doc, names, k)) + ";"
    return agree


def check_one_build() raises:
    var differ = String("")
    var library = String('{"version": "1.2", "vendor": "cpu", "words_hash": 77, "open": true}')
    require(_agreement('{"package_version": "1.2", "words_hash": "77", "counts": {}}', library, differ) and differ == "",
            "the same words, one a number in quotes: " + differ)
    require(not _agreement('{"package_version": "1.2", "words_hash": 78}', library, differ), "another hash agrees")
    _is(differ, "words_hash;", "the name of what differs")
    require(not _agreement('{"package_version": "1.3", "open": false}', library, differ), "another version agrees")
    _is(differ, "package_version;open;", "both names, in the report's order")
    require(not _agreement('{"counts": {}}', library, differ) and differ == "", "nothing in common agrees")


def check_unknown() raises:
    var home = _home("unknown")
    _put(home + "/portability.tsv", "what\tto_language\tsupported\nmodel\trust\tyes\n")
    var names: List[String] = ["to_language"]
    var values: List[String] = ["julia"]
    _is(catalog_portability(home, names, values, False), "unknown: no record of such a transition", "no record")
    _is(catalog_portability(home, names, values, True),
        '{"total": 0, "records": [], "note": "unknown: no record of such a transition"}', "no record, as JSON")
    var known: List[String] = ["name"]
    var said = String("")
    try:
        _ = tsv_read(home + "/portability.tsv", known, headed=True)
    except problem:
        said = String(problem)
    require(said.find("has no header line") >= 0, "a file whose first line is no header: " + said)


def _length_of(formula: String, wanted: Int) raises:
    """An answer's extent, with m = 7 and k = 3 bound, as core/function_call.mojo `function_output_shape` sizes it; -1: not known."""
    var axes = _Axes()
    axes.put(String("m"), 7, String("x.0"))
    axes.put(String("k"), 3, String("x.1"))
    var known = True
    var got = _extent(formula, axes, known)
    require((got if known else -1) == wanted, "the extent " + formula + ": " + String(got))


def check_extents() raises:
    _length_of(String("m"), 7)
    _length_of(String("m + 1"), 8)
    _length_of(String("m // 2 + 1"), 4)  # 7 // 2 = 3, and 1
    _length_of(String("m * k"), 21)
    _length_of(String("3"), 3)
    _length_of(String("n"), -1)  # (no array bound n)
    var forms = _forms(String("[n] or [n,k]"))
    require(len(forms) == 2 and len(forms[0]) == 1 and len(forms[1]) == 2 and forms[1][1] == "k", "the two forms of a shape")
    require(_any_rank(_forms(String("[...]"))[0]) and _any_rank(_forms(String("[n,...]"))[0]) and not _any_rank(forms[0]),
            "a shape that leaves its axes open")


def run_checks() raises:
    check_extents()
    check_file()
    check_order()
    check_kept()
    check_one_build()
    check_unknown()
