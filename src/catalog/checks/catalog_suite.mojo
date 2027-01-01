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
    the extents    an answer's length as a formula of the arguments', and a symbol found from one (catalog/composition.mojo)
    the operators  a window's, a pool's and the other lengths that the call's numbers decide (catalog/call_numbers.mojo)
    the rules      the shapes that symbols can not say, and what the operations refuse (catalog/answer_shapes.mojo)
    the steps      what the order, the words and the written numbers of a step decide (catalog/composition.mojo)
    the words      describe's member that says what the words of an entry's shapes mean

Every expectation is worked by hand from files of a few lines, written into a directory of this process."""
from std.os import mkdir
from std.os.path import isdir
from catalog.answer_shapes import answer_shape, reads_names, shape_by_names, shape_text
from catalog.call_numbers import CallNumbers
from catalog.composition import _Axes, _any_rank, _extent, _form_of, _forms, _solved, catalog_validate
from catalog.describe import catalog_describe, catalog_json
from catalog.installed import catalog_agrees
from catalog.kept import catalog_index_kept, catalog_index_read
from catalog.portability import catalog_portability
from catalog.search import SearchFilter, catalog_search
from catalog.shape_expression import SHAPE_NONE, SHAPE_SEVERAL, SHAPE_TUPLE, SHAPE_UNKNOWN, ShapeScope, ShapeValue, shape_expression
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
    # a length of a sum says what its one unknown symbol is; of two unknown ones, or of a product, nothing
    var axes = _Axes()
    require(_solved(String("n + 3"), 8, String("m.0"), axes) and _solved(String("d + n + 3"), 10, String("m.1"), axes), "two sums")
    require(not _solved(String("p + q"), 4, String("z.0"), axes) and not _solved(String("p * q"), 4, String("z.1"), axes), "two unknown symbols")
    require(axes.at(String("n")) == 0 and axes.lengths[0] == 5 and axes.at(String("d")) == 1 and axes.lengths[1] == 2
            and len(axes.names) == 2, "the symbols of a sum: " + String(len(axes.names)))
    # a product of two: 4 * h is 12, so h is 3, and 4 * g can not be 10; c / 2 is 3, so c is 6; what 5 divides is 15 itself
    require(_solved(String("4 * h"), 12, String("w.0"), axes) and not _solved(String("4 * g"), 10, String("w.0"), axes), "a product")
    require(_solved(String("c / 2"), 3, String("w.1"), axes) and _solved(String("multiple:e:5"), 15, String("q.2"), axes), "a quotient")
    require(axes.lengths[axes.at(String("h"))] == 3 and axes.lengths[axes.at(String("c"))] == 6 and axes.lengths[axes.at(String("e"))] == 15,
            "the symbols of a product")


def _numbers_of(values: String) raises -> CallNumbers:
    """What a call gives that has the arguments of the JSON object `values`."""
    var plan = JsonDoc()
    var node = catalog_json(plan, values, "the values")
    var call = CallNumbers()
    for k in range(json_count(plan, node)):  # small-loop(one call's arguments)
        call.take(plan, json_item(plan, node, k), plan.names[node][k])
    return call^


def _extent_by(formula: String, values: String, wanted: String) raises:
    """An extent by an operator, with l = 10, k = 3, c = 6 and h = 4 bound, and the call's `values`; `wanted`: the length, "?" where it is not
    known, or words of the refusal."""
    var axes = _Axes()
    axes.put(String("l"), 10, String("x.2"))
    axes.put(String("k"), 3, String("w.2"))
    axes.put(String("c"), 6, String("x.1"))
    axes.put(String("h"), 4, String("q.1"))
    axes.call = _numbers_of(values)
    var got = String("")
    try:
        var known = True
        var length = _extent(formula, axes, known)
        got = String(length) if known else String("?")
    except problem:
        got = String(problem)
    require(got == wanted or (wanted.byte_length() > 12 and got.find(wanted) >= 0),
            formula + " " + values + ": got " + got + ", wanted " + wanted)


def check_operators() raises:
    # a window of 3 over 10: 8 places; with stride 2 and a pad of 1, (12 - 3) // 2 + 1 = 5; spread to 5 by a dilation of 2, 10 - 5 + 1 = 6
    _extent_by(String("conv:l:k:0:1"), String("{}"), String("8"))
    _extent_by(String("conv:l:k:0:1"), String('{"stride": 2, "padding": [1]}'), String("5"))
    _extent_by(String("conv:l:k:0:1"), String('{"dilation": 2}'), String("6"))
    _extent_by(String("conv:l:k:1:2"), String('{"stride": [1, 3], "padding": "valid"}'), String("3"))  # (7 // 3 + 1)
    _extent_by(String("conv:l:k:0:1"), String('{"padding": "same", "dilation": 3}'), String("10"))
    _extent_by(String("conv:l:k:0:1"), String('{"padding": "same", "stride": 2}'), String("padding='same' needs stride 1"))
    _extent_by(String("conv:l:k:0:1"), String('{"padding": "full"}'), String("'valid' or 'same', got 'full'"))
    _extent_by(String("conv:l:k:0:1"), String('{"dilation": 5}'), String("the dilated kernel, 11 long, is longer than the padded input, 10"))
    _extent_by(String("conv:l:k:0:2"), String('{"stride": [1, 2, 3]}'), String("stride lists 3 numbers, and there are 2 spatial axes"))
    _extent_by(String("conv:l:k:0:1 // 2"), String("{}"), String("4"))
    _extent_by(String("conv:l:p:0:1"), String("{}"), String("?"))
    # the other way: (10 - 1) * 2 - 2 + 3 + 1 = 20
    _extent_by(String("deconv:l:k:0:1"), String('{"stride": 2, "padding": 1, "output_padding": 1}'), String("20"))
    _extent_by(String("deconv:l:k:0:1"), String('{"output_padding": 1}'), String("output_padding must be smaller than stride"))
    # a pool of 3 steps by 3: 10 is 3 windows and a rest, a 4th under ceil_mode; of 2 by 3 with a pad of 1 a 5th would begin at 11, in the
    # right pad: (12 - 2 + 2) // 3 + 1 = 5, and 4 * 3 = 12 is past 10 + 1, so 4
    _extent_by(String("pool:l:0:1"), String('{"kernel_size": 3}'), String("3"))
    _extent_by(String("pool:l:0:1"), String('{"kernel_size": 3, "ceil_mode": true}'), String("4"))
    _extent_by(String("pool:l:0:1"), String('{"kernel_size": 2, "stride": 3, "padding": 1, "ceil_mode": true}'), String("4"))
    _extent_by(String("pool:l:0:1"), String('{"kernel_size": 3, "padding": 2}'), String("at most half of kernel_size, got 2 and 3"))
    _extent_by(String("pool:l:0:1"), String('{"kernel_size": 12}'), String("the window, 12 long, does not fit"))
    _extent_by(String("pool:l:0:1"), String("{}"), String("?"))
    _extent_by(String("adaptive:l:1:2"), String('{"output_size": [4, null]}'), String("10"))
    _extent_by(String("adaptive:l:0:2"), String('{"output_size": [4, null]}'), String("4"))
    _extent_by(String("resize:l:0:1"), String('{"scale_factor": 0.25}'), String("2"))  # (2.5 rounded down)
    _extent_by(String("resize:l:0:1"), String('{"size": 7}'), String("7"))
    _extent_by(String("resize:l:0:1"), String('{"size": 7, "scale_factor": 2}'), String("give exactly one of size or scale_factor"))
    _extent_by(String("multiple:c:3"), String("{}"), String("6"))
    _extent_by(String("multiple:c:4"), String("{}"), String("c, 6 long, must be a multiple of 4, 4"))
    _extent_by(String("c / 2 / 3"), String("{}"), String("1"))
    _extent_by(String("c / 4"), String("{}"), String("6 must be a multiple of 4"))
    _extent_by(String("=size.1 + 1"), String('{"size": [7, 8]}'), String("9"))
    _extent_by(String("=size.0"), String('{"size": 7}'), String("7"))
    _extent_by(String("=size.0"), String("{}"), String("?"))
    # a shape that holds a count: [*c] has any axes, [*m,d] has d last
    var forms = _forms(String("[*c] or [*m,d]"))
    var ahead = 0
    require(_form_of(forms, 3, ahead) == 0 and ahead == 3 and len(forms[1]) == 2, "the axes of a count: " + String(ahead))


def _shaped(rule: String, values: String, a: List[Int], b: List[Int], wanted: String) raises:
    """`_shaped_of`, of tensors of the shapes a and b (an empty one: none)."""
    var given = List[List[Int]]()
    if len(a) > 0:
        given.append(a.copy())
    if len(b) > 0:
        given.append(b.copy())
    _shaped_of(rule, values, given, wanted)


def _shaped_of(rule: String, values: String, given: List[List[Int]], wanted: String) raises:
    """The shape of an answer by `rule` of tensors of the shapes `given`, with the step's `values`; `wanted`: the shape as text, "?" where
    the rule does not say, or words of the refusal."""
    var plan = JsonDoc()
    var node = catalog_json(plan, values, "the values")
    var call = _numbers_of(values)
    var got = String("")
    try:
        var known = True
        var dims = answer_shape(rule, plan, node, given, call, known)
        got = shape_text(dims) if known else String("?")
    except problem:
        got = String(problem)
    require(got == wanted or (wanted.byte_length() > 12 and got.find(wanted) >= 0), rule + " " + values + ": got " + got + ", wanted " + wanted)


def check_rules() raises:
    var none = List[Int]()
    var a: List[Int] = [5, 3]
    var b: List[Int] = [3, 2]
    var row: List[Int] = [3]
    var stack: List[Int] = [4, 1, 5, 3]
    var ones: List[Int] = [1, 3, 1]
    _shaped(String("same"), String("{}"), a, none, String("(5, 3)"))
    _shaped(String("broadcast"), String("{}"), a, row, String("(5, 3)"))
    _shaped(String("broadcast"), String("{}"), a, b, String("do not broadcast"))
    _shaped(String("matmul"), String("{}"), stack, b, String("(4, 1, 5, 2)"))
    _shaped(String("matmul"), String("{}"), a, row, String("(5,)"))  # (a row of numbers is a column on the right)
    _shaped(String("matmul"), String("{}"), row, b, String("(2,)"))
    _shaped(String("matmul"), String('{"transpose_a": true}'), b, b, String("(2, 2)"))
    _shaped(String("matmul"), String("{}"), a, a, String("the first has 3 columns and the second 5 rows"))
    _shaped(String("weighted"), String("{}"), stack, a, String("(4, 1, 5, 5)"))  # (a weight of 5 rows, 3 inputs)
    _shaped(String("weighted"), String("{}"), row, a, String("(1, 5)"))
    _shaped(String("outer"), String("{}"), row, b, String("(3, 6)"))
    _shaped(String("transpose"), String("{}"), stack, none, String("(4, 1, 3, 5)"))
    _shaped(String("transpose"), String('{"a": 0, "b": 2}'), stack, none, String("(5, 1, 4, 3)"))
    _shaped(String("permute"), String('{"dims": [3, 0, 1, 2]}'), stack, none, String("(3, 4, 1, 5)"))
    _shaped(String("permute"), String('{"dims": [0, 0, 1, 2]}'), stack, none, String("dims names axis 0 twice"))
    _shaped(String("reshape"), String('{"shape": [-1, 5]}'), a, none, String("(3, 5)"))
    _shaped(String("reshape"), String('{"shape": [4, 4]}'), a, none, String("has 15 numbers, which (4, 4) does not hold"))
    _shaped(String("unsqueeze"), String('{"dim": -1}'), a, none, String("(5, 3, 1)"))
    _shaped(String("squeeze"), String("{}"), ones, none, String("(3,)"))
    _shaped(String("squeeze"), String('{"dim": 0}'), ones, none, String("(3, 1)"))
    _shaped(String("expand"), String('{"shape": [2, 6, 3, -1]}'), ones, none, String("(2, 6, 3, 1)"))
    _shaped(String("expand"), String('{"shape": [2, 6, 4, 7]}'), ones, none, String("does not expand to"))
    _shaped(String("expand"), String('{"shape": [6, -1, 7]}'), ones, none, String("(6, 3, 7)"))
    _shaped(String("cat"), String("{}"), a, a, String("(10, 3)"))
    _shaped(String("cat"), String("{}"), a, b, String("must agree on every other axis"))
    _shaped(String("stack"), String('{"dim": 2}'), a, a, String("(5, 3, 2)"))
    _shaped(String("reduce"), String("{}"), a, none, String("()"))
    _shaped(String("reduce"), String('{"dim": [0], "keepdim": true}'), a, none, String("(1, 3)"))
    _shaped(String("squeeze"), String('{"dim": [0, 1]}'), ones, none, String("(3, 1)"))  # (an axis asked that is no 1 stays)
    _shaped(String("loss"), String("{}"), a, a, String("(1, 1)"))
    _shaped(String("loss"), String('{"reduction": "none"}'), a, a, String("(5, 3)"))
    _shaped(String("loss"), String("{}"), a, b, String("target must have the input's shape, (5, 3)"))
    _shaped(String("product"), String("{}"), a, a, String("?"))


def check_rules_of_the_call() raises:
    """The rules that read the call's numbers: worked by hand from PyTorch's and NumPy's definitions."""
    var none = List[Int]()
    var a: List[Int] = [5, 3]
    var b: List[Int] = [3, 2]
    var row: List[Int] = [3]
    var stack: List[Int] = [4, 1, 5, 3]
    var ids: List[Int] = [2, 7]
    _shaped(String("reduce_one"), String('{"dim": 0}'), row, none, String("(1,)"))
    _shaped(String("reduce_one"), String('{"axis": 1, "keepdims": true}'), a, none, String("(5, 1)"))
    _shaped(String("alike"), String("{}"), a, a, String("(5, 3)"))
    _shaped(String("alike"), String("{}"), a, b, String("the tensors must have one shape"))
    var one: List[Int] = [1, 1]
    _shaped(String("items"), String("{}"), one, a, String("(5, 3)"))  # (one number beside fifteen)
    _shaped(String("items"), String("{}"), row, a, String("a tensor has 3 numbers where the others have 15"))
    _shaped(String("each_matrix"), String("{}"), stack, none, String("(4, 1)"))
    _shaped(String("along_each"), String('{"n": 8, "axis": 0}'), a, none, String("(8, 3)"))
    _shaped(String("along_each"), String('{"s": [6], "axes": null}'), a, none, String("(5, 6)"))  # (one length: the last axis)
    _shaped(String("along_each"), String('{"s": [6, -1], "axes": [1, 0]}'), a, none, String("(5, 6)"))
    _shaped(String("along_each"), String('{"n": 8, "axis": 0, "pairs": true}'), a, none, String("?"))
    _shaped(String("halved"), String('{"axis": 0}'), a, none, String("(3, 3)"))  # (5 // 2 + 1)
    _shaped(String("halved"), String("{}"), stack, none, String("(4, 1, 5, 2)"))  # (the last axis alone: 3 // 2 + 1)
    _shaped(String("doubled"), String('{"axis": 0}'), a, none, String("(8, 3)"))  # (2 * (5 - 1))
    _shaped(String("doubled"), String('{"axis": 0, "n": 9}'), a, none, String("(9, 3)"))
    _shaped(String("pairs"), String("{}"), a, b, String("(5, 3)"))  # (rows of 5 and of 3)
    _shaped(String("pairs"), String("{}"), a, none, String("(5, 5)"))
    _shaped(String("convolved"), String('{"mode": "full"}'), a, b, String("(7, 4)"))  # (5 + 3 - 1 and 3 + 2 - 1)
    _shaped(String("convolved"), String('{"mode": "same"}'), b, a, String("(3, 2)"))
    _shaped(String("convolved"), String('{"mode": "valid"}'), b, a, String("(3, 2)"))  # (5 - 3 + 1 and 3 - 2 + 1)
    _shaped(String("convolved_axes"), String('{"mode": "full", "axes": [0]}'), a, b, String("axis 1 is not convolved"))
    var flat: List[Int] = [1, 9]
    _shaped(String("convolved"), String('{"mode": "valid"}'), a, flat, String("for mode='valid' one must be at least as long"))
    _shaped(String("convolved_axes"), String('{"mode": "valid"}'), a, flat, String("(5, 7)"))  # (the axis of 1 is stretched; 9 - 3 + 1)
    _shaped(String("convolved"), String('{"mode": "full"}'), a, row, String("the two must have one count of axes"))
    var other: List[Int] = [9, 3]
    _shaped(String("reduce_all"), String('{"axis": 0}'), a, other, String("(3,)"))  # (samples of 5 and of 9)
    _shaped(String("reduce_all"), String('{"axis": 1, "keepdims": true}'), a, row, String("(5, 1)"))  # (row is read as (1, 3))
    _shaped(String("reduce_all"), String('{"axis": null}'), a, b, String("()"))
    _shaped(String("reduce_all"), String('{"axis": 0}'), a, b, String("the shapes (3,) and (2,) do not broadcast"))
    # samples: paired ones stretch on the axis that goes too, matched ones not there; the t tests' have one shape, or one but along the axis
    var tall: List[Int] = [5, 1]
    var tripled: List[Int] = [3, 1]
    _shaped(String("paired"), String('{"axis": 0}'), a, row, String("(3,)"))  # (row is read as (1, 3), stretched to 5 rows)
    _shaped(String("paired"), String('{"axis": 0}'), a, other, String("the shapes (5, 3) and (9, 3) do not broadcast"))
    _shaped(String("paired"), String('{"axis": null}'), a, row, String("one has 3 where another has 15"))
    _shaped(String("paired"), String('{"axis": null}'), a, one, String("one has 1 where another has 15"))
    _shaped(String("paired"), String('{"axis": null, "keepdims": true}'), row, one, String("one has 1 where another has 3"))
    _shaped(String("paired"), String('{"axis": null, "keepdims": true}'), row, tripled, String("(1,)"))  # (the first's count of axes)
    _shaped(String("paired_or_one"), String('{"axis": null}'), a, one, String("()"))
    _shaped(String("paired_or_one"), String('{"axis": null, "keepdims": true}'), row, tripled, String("(1, 1)"))  # (the larger count)
    _shaped(String("paired_or_one"), String('{"axis": null}'), a, row, String("one has 3 where another has 15"))
    _shaped(String("paired"), String('{"axis": 1, "keepdims": true}'), a, none, String("(5, 1)"))
    _shaped(String("matched"), String('{"axis": 0}'), a, tall, String("(3,)"))
    _shaped(String("matched"), String('{"axis": 0}'), a, row, String("and are 5 and 1 long there"))
    _shaped(String("one_shape"), String('{"axis": 1}'), a, a, String("(5,)"))
    _shaped(String("one_shape"), String('{"axis": 1}'), a, tall, String("and are 3 and 1 long there"))
    _shaped(String("but_along"), String('{"axis": 0}'), a, other, String("(3,)"))
    _shaped(String("but_along"), String('{"axis": 0}'), a, tall, String("one shape except along axis, got (5, 3) and (5, 1)"))
    _shaped(String("but_along"), String('{"axis": 0}'), a, row, String("the samples must have one count of axes"))
    _shaped(String("but_along"), String('{"axis": null}'), a, b, String("()"))
    # a law's draws: size, which the parameters broadcast to; without it their broadcast, without the axes of 1 in front
    _shaped(String("drawn"), String('{"size": [7, 5, 3]}'), a, row, String("(7, 5, 3)"))
    _shaped(String("drawn"), String('{"size": 4}'), none, none, String("(4,)"))
    _shaped(String("drawn"), String('{"size": null}'), one, row, String("(3,)"))
    _shaped(String("drawn"), String('{"size": 3}'), a, none, String("size, (3,), does not match"))
    _shaped(String("derivatives"), String('{"diff_n": 1}'), a, row, String("(2, 5, 3)"))
    _shaped(String("derivatives"), String("{}"), row, none, String("(1, 3)"))
    _shaped(String("one_or_alike"), String("{}"), one, a, String("(5, 3)"))
    _shaped(String("one_or_alike"), String("{}"), a, row, String("a tensor has the shape (3,) where another has (5, 3)"))  # (they would broadcast)
    _shaped(String("one_or_alike"), String("{}"), one, none, String("(1, 1)"))
    _shaped(String("along"), String('{"num": 8, "axis": 0}'), a, none, String("(8, 3)"))
    _shaped(String("along"), String('{"m": 7, "n": 3}'), a, none, String("(5, 7)"))  # (n is the input's own length, m the answer's)
    _shaped(String("along"), String('{"axis": 1}'), a, none, String("(5, 3)"))
    _shaped(String("along"), String('{"N": 0}'), a, none, String("N must be at least 1, got 0"))
    _shaped(String("class_loss"), String('{"reduction": "none"}'), stack, none, String("(4, 1, 5)"))
    _shaped(String("sequence_loss"), String('{"reduction": "none"}'), stack, none, String("(1,)"))
    _shaped(String("sequence_loss"), String('{"reduction": "sum"}'), stack, none, String("(1, 1)"))
    _shaped(String("flatten"), String('{"start_dim": 1, "end_dim": 2}'), stack, none, String("(4, 5, 3)"))
    _shaped(String("flatten"), String("{}"), stack, none, String("(60,)"))
    _shaped(String("flatten"), String('{"start_dim": 2, "end_dim": 1}'), stack, none, String("end_dim must not come before start_dim"))
    _shaped(String("pad"), String('{"pad": [1, 2, 0, 4]}'), a, none, String("(9, 6)"))  # (3 + 1 + 2 on the last axis, 5 + 4 before it)
    _shaped(String("pad"), String('{"pad": [1]}'), a, none, String("pad must list pairs of counts"))
    _shaped(String("pad"), String('{"pad": [-2, -1]}'), a, none, String("pad leaves nothing of axis 1"))
    _shaped(String("tile"), String('{"reps": [2]}'), a, none, String("(5, 6)"))
    _shaped(String("tile"), String('{"sizes": [2, 1, 3]}'), a, none, String("(2, 5, 9)"))
    _shaped(String("tile"), String('{"reps": [1, 1, 1, 1, 1]}'), a, none, String("at most 4 axes can be repeated"))
    _shaped(String("topk"), String('{"k": 2}'), a, none, String("(5, 2)"))
    _shaped(String("topk"), String('{"k": 6, "dim": 0}'), a, none, String("k must be from 1 to 5"))
    _shaped(String("index_select"), String('{"dim": 0}'), a, ids, String("(14, 3)"))
    _shaped(String("slice"), String('{"dim": 0, "start": 1, "step": 2}'), a, none, String("(2, 3)"))  # (1 and 3)
    _shaped(String("slice"), String('{"dim": 0, "start": -2, "stop": 9}'), a, none, String("(2, 3)"))
    _shaped(String("slice"), String('{"dim": 0, "start": 4, "stop": 2}'), a, none, String("the slice is empty"))
    _shaped(String("repeat_interleave"), String('{"repeats": 4, "dim": 1}'), a, none, String("(5, 12)"))
    _shaped(String("gather"), String('{"dim": 0}'), b, a, String("must have the input's length"))  # (3 columns beside 2)
    _shaped(String("gather"), String('{"dim": 1}'), a, a, String("(5, 3)"))
    _shaped(String("gather"), String('{"dim": 0}'), a, row, String("the tensors must have one count of axes"))
    _shaped(String("segments"), String('{"num_segments": 2}'), b, row, String("(2, 2)"))
    _shaped(String("segments"), String('{"num_segments": 2}'), a, row, String("one id for each of the 5 rows of data, and holds 3"))
    _shaped(String("embedding"), String("{}"), ids, a, String("(2, 7, 3)"))
    _shaped(String("embedding_bag"), String("{}"), ids, a, String("(2, 3)"))
    _shaped(String("embedding_bag"), String("{}"), row, a, String("an input of one axis needs offsets"))
    _shaped(String("one_hot"), String('{"num_classes": 9}'), ids, none, String("(2, 7, 9)"))
    _shaped(String("full"), String('{"shape": 4}'), none, none, String("(4,)"))
    _shaped(String("full"), String('{"shape": [2, 0]}'), none, none, String("whole numbers of 1 or more"))
    _shaped(String("arange"), String('{"start": 5}'), none, none, String("(5,)"))
    _shaped(String("arange"), String('{"start": 1, "stop": 2, "step": 0.3}'), none, none, String("(4,)"))  # (1, 1.3, 1.6, 1.9)
    _shaped(String("arange"), String('{"start": 3, "stop": 1}'), none, none, String("the range is empty"))
    # einsum: a product, a diagonal's letters, the implicit answer in the letters' order
    _shaped(String("einsum"), String('{"equation": "ij, jk -> ki"}'), a, b, String("(2, 5)"))
    _shaped(String("einsum"), String('{"equation": "ij,jk"}'), a, b, String("(5, 2)"))
    _shaped(String("einsum"), String('{"equation": "ij,ik->jk"}'), a, b, String("the axis 'i' is 5 and 3 long"))
    _shaped(String("einsum"), String('{"equation": "ij->k"}'), a, none, String("the answer's axis 'k' is in no operand's term"))
    _shaped(String("einsum"), String('{"equation": "ijk->i"}'), a, none, String("the term 'ijk' names 3 axes"))
    _shaped(String("einsum"), String('{"equation": "...j->j"}'), a, none, String("?"))
    # Fourier: 8 real numbers have 8 // 2 + 1 = 5 terms, each a pair; back, 2 (5 - 1) = 8
    var real: List[Int] = [4, 8]
    var pairs: List[Int] = [4, 5, 2]
    _shaped(String("rfft"), String('{"dim": -1}'), real, none, String("(4, 5, 2)"))
    _shaped(String("irfft"), String('{"dim": -1}'), pairs, none, String("(4, 8)"))
    _shaped(String("irfft"), String('{"dim": -1, "n": 9}'), pairs, none, String("(4, 9)"))
    _shaped(String("fft"), String('{"dim": 0, "n": 16}'), pairs, none, String("(16, 5, 2)"))
    _shaped(String("rfft"), String('{"s": [6, 8]}'), real, none, String("(6, 5, 2)"))
    _shaped(String("fft"), String("{}"), real, none, String("the input is complex: its last axis, of 2"))
    # index: neighbours stand in their place, others go first
    var seven: List[Int] = [7]
    var three = List[List[Int]]()
    three.append(stack.copy())
    three.append(seven.copy())
    three.append(ids.copy())
    _shaped_of(String("index"), String('{"axes": [1, 2]}'), three, String("(4, 2, 7, 3)"))
    _shaped_of(String("index"), String('{"axes": [0, 2]}'), three, String("(2, 7, 1, 3)"))
    _shaped_of(String("index"), String("{}"), three, String("(2, 7, 5, 3)"))
    _shaped_of(String("index"), String('{"axes": [2, 1]}'), three, String("must be distinct and ascending"))
    # scatter: an index no longer than its source; scatter_add: of the source's shape
    var short: List[Int] = [2, 3]
    var moved = List[List[Int]]()
    moved.append(a.copy())
    moved.append(short.copy())
    moved.append(a.copy())
    _shaped_of(String("scatter"), String('{"dim": 0}'), moved, String("(5, 3)"))
    _shaped_of(String("scatter_add"), String('{"dim": 0}'), moved, String("must have the shape of src"))
    # scatter_nd: 2 rows of 1 position into 5 rows of 3: updates of 2 by 3
    var places: List[Int] = [2, 1]
    var placed = List[List[Int]]()
    placed.append(a.copy())
    placed.append(places.copy())
    placed.append(short.copy())
    _shaped_of(String("scatter_nd"), String("{}"), placed, String("(5, 3)"))
    placed[2] = a.copy()
    _shaped_of(String("scatter_nd"), String("{}"), placed, String("updates must have the shape of indices without its last axis"))


def _named_shape(rule: String, values: String, names: List[String], given: List[List[Int]], wanted: String) raises:
    """`_shaped_of`, of a rule that reads the tensors by their arguments' names."""
    require(reads_names(rule), rule + " reads names")
    var got = String("")
    try:
        var known = True
        var dims = shape_by_names(rule, names, given, _numbers_of(values), known)
        got = shape_text(dims) if known else String("?")
    except problem:
        got = String(problem)
    require(got == wanted or (wanted.byte_length() > 12 and got.find(wanted) >= 0), rule + " " + values + ": got " + got + ", wanted " + wanted)


def _four(a: List[Int], b: List[Int], c: List[Int], d: List[Int]) -> List[List[Int]]:
    """Three shapes, and a fourth where it has an axis."""
    var given = List[List[Int]]()
    given.append(a.copy())
    given.append(b.copy())
    given.append(c.copy())
    if len(d) > 0:
        given.append(d.copy())
    return given^


def check_rules_of_names() raises:
    """attention and projected: what autograd/nn_qkv.mojo, rules_recurrent.mojo and projected_lstm.mojo take and refuse."""
    var none = List[Int]()
    var names: List[String] = ["query", "key", "value"]
    var masked: List[String] = ["query", "key", "value", "attn_mask"]
    var q: List[Int] = [2, 5, 16]
    var k: List[Int] = [2, 7, 16]
    var v: List[Int] = [2, 7, 6]
    var q4: List[Int] = [2, 8, 5, 16]
    var k4: List[Int] = [2, 4, 7, 16]
    var v4: List[Int] = [2, 4, 7, 6]
    var mask: List[Int] = [5, 7]
    var column: List[Int] = [5, 1]
    var heads: List[Int] = [2, 4, 5, 7]
    var rule = String("attention")
    _named_shape(rule, String("{}"), names, _four(q, k, v, none), String("(2, 5, 6)"))
    _named_shape(rule, String("{}"), masked, _four(q, k, v, mask), String("(2, 5, 6)"))
    _named_shape(rule, String("{}"), masked, _four(q, k, v, column), String("(2, 5, 6)"))
    _named_shape(rule, String("{}"), masked, _four(q, k, v, v), String("attn_mask, (2, 7, 6), does not stretch to the scores, (2, 5, 7)"))
    _named_shape(rule, String("{}"), masked, _four(q, k, v, heads), String("does not stretch"))  # (more axes than the scores)
    _named_shape(rule, String("{}"), names, _four(q4, k, v, none), String("query, key and value must have one count of axes"))
    _named_shape(rule, String("{}"), names, _four(q4, k4, v4, none), String("the query has 8 heads and the keys 4"))
    _named_shape(rule, String('{"enable_gqa": true}'), names, _four(q4, k4, v4, none), String("(2, 8, 5, 6)"))
    _named_shape(rule, String('{"enable_gqa": true}'), names, _four(k4, q4, q4, none), String("the heads of the query, 4, must be a multiple"))
    # heads cut from the query's last axis: the answer is as wide as the query, and a mask is 5 by 7, or 2 * 4 of those
    var each: List[Int] = [8, 5, 7]
    _named_shape(rule, String('{"num_heads": 4}'), masked, _four(q, k, v, mask), String("(2, 5, 16)"))
    _named_shape(rule, String('{"num_heads": 4}'), masked, _four(q, k, v, each), String("(2, 5, 16)"))
    _named_shape(rule, String('{"num_heads": 4}'), masked, _four(q, k, v, heads), String("attn_mask must be (5, 7) or (8, 5, 7), and is (2, 4, 5, 7)"))
    _named_shape(rule, String('{"num_heads": 3}'), names, _four(q, k, v, none), String("16 long, must be a multiple of num_heads, 3"))
    # an LSTM of 5 hidden units: weight_hh is 20 by 5, or 20 by 4 where weight_hr, 4 by 5, projects them
    rule = String("projected")
    var x: List[Int] = [9, 2, 3]
    var whole: List[Int] = [20, 5]
    var cut: List[Int] = [20, 4]
    var wr: List[Int] = [4, 5]
    var plain: List[String] = ["input", "weight_ih", "weight_hh"]
    var projected: List[String] = ["input", "weight_ih", "weight_hh", "weight_hr"]
    var wi: List[Int] = [20, 3]
    _named_shape(rule, String("{}"), plain, _four(x, wi, whole, none), String("(9, 2, 5)"))
    _named_shape(rule, String("{}"), plain, _four(x, wi, cut, none), String("weight_hh must be (4 * hidden, hidden), and is (20, 4)"))
    _named_shape(rule, String("{}"), projected, _four(x, wi, cut, wr), String("(9, 2, 4)"))
    _named_shape(rule, String("{}"), projected, _four(x, wi, whole, whole), String("the projection must be smaller than the hidden size"))


def _judged(home: String, composition: String, wanted: List[String]) raises:
    """The report on a composition holds each of `wanted`, blanks and line ends apart."""
    var held = catalog_index_read(home)
    var said = catalog_validate(held, composition, String("")).replace("\n", "").replace(" ", "")
    for k in range(len(wanted)):  # small-loop(a few texts)
        require(said.find(wanted[k].replace(" ", "")) >= 0, composition + ": no " + wanted[k] + " in " + said)


def check_steps_by_what_they_give() raises:
    """What the order, the words and the written numbers of a step decide: the axes of an answer are those of the operation's first array of
    rows, a gradient ends under a reduction that has none, a weight is one row, and no form is chosen for an array written as numbers."""
    var home = _home("steps")
    _put(home + "/facets.tsv", _FACETS)
    var entry = String('{"path":"a.f","kind":"function","parameters":[{"name":"x","kind":"array","required":true,"shape":"[*n,t,h + 1]"},')
    entry += '{"name":"y","kind":"array","required":true,"shape":"[*n * t,h]"},{"name":"w","kind":"array","shape":"[*1,h]"},'
    entry += '{"name":"b","kind":"array","shape":"[h] or [h,k]"},{"name":"reduce","kind":"str|None","default":null}],'
    entry += '"returns":[{"name":"r","kind":"array","shape":"[...,t,h]"},{"name":"s","kind":"array","shape":"[h] or [h,k]"}],'
    entry += '"devices":["cpu","gpu"],"gradients":[{"argument":"x","derivative":true,"unless":{"reduce":["mul","max"]}}],"composable":"node"}'
    _put(home + "/shards/a.jsonl", entry + "\n")
    _put(home + "/index.tsv", "a.f\tfunction\ta\t3\ta.jsonl\t0\t" + String(entry.byte_length()) + "\tAdds.\tplus\n")
    var inputs = String('{"inputs": {"x": {"shape": [2, 3, 5]}, "y": {"shape": [6, 4]}, "w": {"shape": [1, 1, 4]}, "c": {"shape": [4, 1]}, '
                        + '"b": {"shape": [4, 7]}}, "gradient": ["x"], "steps": [{"name": "a", "operation": "a.f", ')
    var fits: List[String] = ['"valid": true', '"name": "a.r", "shape": [2, 3, 4]', '"name": "a.s", "shape": [4, 7]']
    _judged(home, inputs + '"arrays": {"y": "y", "x": "x", "w": "w", "b": "b"}, "values": {"reduce": "add"}}]}', fits)
    var ends: List[String] = ['"valid": false', "no gradient passes x of a.f with reduce 'max'"]
    _judged(home, inputs + '"arrays": {"x": "x", "y": "y", "b": "b"}, "values": {"reduce": "max"}}]}', ends)
    var column: List[String] = ['"valid": false', "the count of the rows of w is 4, and it must be 1"]
    _judged(home, inputs + '"arrays": {"x": "x", "y": "y", "w": "c", "b": "b"}}]}', column)
    var unread: List[String] = ['"valid": true', '"name": "a.r", "shape": [2, 3, 4]', '"name": "a.s", "shape": null']
    _judged(home, inputs + '"arrays": {"x": "x", "y": "y"}, "values": {"b": [1, 2, 3, 4]}}]}', unread)


def _expressed(text: String, values: String, wanted: String) raises:
    """An expression's value as text, where x is (5, 3), v (4, 1, 3), xs a list of (2, 3) and (4, 3), z left out, u not known and the symbol
    n 7; "?" one that is not known, "None" none, or words of its refusal."""
    var scope = ShapeScope()
    var x = ShapeValue(SHAPE_TUPLE)
    x.dims = [5, 3]
    scope.put(String("x"), x)
    var v = ShapeValue(SHAPE_TUPLE)
    v.dims = [4, 1, 3]
    scope.put(String("v"), v)
    var xs = ShapeValue(SHAPE_SEVERAL)
    var one: List[Int] = [2, 3]
    var two: List[Int] = [4, 3]
    xs.several.append(one^)
    xs.several.append(two^)
    scope.put(String("xs"), xs)
    scope.put(String("z"), ShapeValue(SHAPE_NONE))
    scope.put(String("u"), ShapeValue(SHAPE_UNKNOWN))
    scope.symbols.append(String("n"))
    scope.lengths.append(7)
    var got = String("")
    try:
        var value = shape_expression(text, scope, _numbers_of(values))
        got = String(value.number)
        if value.kind == SHAPE_TUPLE:
            got = shape_text(value.dims)
        elif value.kind == SHAPE_NONE:
            got = String("None")
        elif value.kind == SHAPE_UNKNOWN:
            got = String("?")
    except problem:
        got = String(problem)
    require(got == wanted or (wanted.byte_length() > 12 and got.find(wanted) >= 0), text + " " + values + ": got " + got + ", wanted " + wanted)


def check_shape_expressions() raises:
    """Worked by hand, as Python works them out of the shapes as tuples."""
    var no = String("{}")
    var texts: List[String] = ["x", "x[:-1] + [n]", "x[1:] + v[-1:]", "x[-1]", "[n // 2 + 1, n - 2 * 3]", "-(-n // 2)", "-n // 2", "n % 4", "(n - 1) * 2",
                               "[2] * len(v)", "broadcast(x, v, z)", "broadcast(xs)", "broadcasts(xs, x)", "stretches(x[1:], x)", "stretches(x, x[1:])",
                               "joined(xs, 0)", "count(v)", "max(v)", "min(n, 3, 9)", "squeezed(v)", "placed(v, 1, x)", "without(v, -2)", "without(v, None, True)",
                               "along(v, 2, n)", "along(v, None, n)", "x[:9] == x and not z", "len(x) == 2 or u", "u and z is not None", "u or n > 7",
                               "x if z is None else [1]", "[1] if n < 7 else x if n <= 7 else [2]", "[] if z is not None else [n, 1]", "u", "[n, q]", "z", "len(xs)"]
    var wanted: List[String] = ["(5, 3)", "(5, 7)", "(3, 3)", "3", "(4, 1)", "4", "-4", "3", "12",
                                "(2, 2, 2)", "(4, 5, 3)", "the shapes (2, 3) and (4, 3) do not broadcast", "0", "1", "0",
                                "(6, 3)", "12", "4", "3", "(4, 3)", "(4, 5, 3, 3)", "(4, 3)", "(1, 1, 1)",
                                "(4, 1, 7)", "(7,)", "1", "1", "0", "?",
                                "(5, 3)", "(5, 3)", "(7, 1)", "?", "?", "None", "2"]
    for k in range(len(texts)):  # small-loop(some expressions)
        _expressed(texts[k], no, wanted[k])
    _expressed(String("items(x[:1], v[1:2], z)"), no, String("(5,)"))  # (five numbers, and one)
    _expressed(String("items(x[:1], v[:1])"), no, String("one array holds 4 items where another holds 5"))
    _expressed(String("items(v[1:2], [1, 1]) + items([], [])"), no, String("(1,)"))
    _expressed(String("each(x, 2, [1, -1])"), no, String("(11, 5)"))
    _expressed(String("each(x, 1, v)"), no, String("is met with another count of axes"))
    _expressed(String("axes(xs, 0) + [sum(axes(xs, -1))]"), no, String("(2, 4, 6)"))
    _expressed(String("chained(xs) + axes(x, 1)"), no, String("(2, 3, 4, 3, 3)"))
    _expressed(String("xs[0] + xs[-1][1:] + [len(call.seq)]"), String('{"seq": "zyx"}'), String("(2, 3, 3, 3)"))
    _expressed(String("along(v, [0, -1], [8, 2 ** n - 1]) + along(x, [0, 1], 2)"), no, String("(8, 1, 127, 2, 2)"))
    _expressed(String("along(v, [0, 1], [8])"), no, String("1 lengths are given for 2 axes"))
    _expressed(String("[-2 ** 2, 2 ** sum(n)]"), no, String("axis 0 would be -4 long"))
    _expressed(String("xs[2]"), no, String("array 2 is asked of a list of 2"))
    _expressed(String("axes(xs, 2)"), no, String("has the shape (2, 3), and axis 2 of each is asked"))
    _expressed(String("inserted(v, 1, x) + inserted(x, -1, [n])"), no, String("(4, 5, 3, 1, 3, 5, 3, 7)"))
    _expressed(String("inserted(x, 3, [n])"), no, String("axis 3 must be from 0 to 2"))
    _expressed(String("[entries(xs), entries(x), entries(x[1:])]"), no, String("(2, 5, 1)"))
    _expressed(String("points(x, 3) + points(x, 1) + points([6, 1], 1)"), no, String("(5, 5, 3, 6)"))
    _expressed(String("points(x, 2)"), no, String("points of 2 coordinates are given as an array of the shape (5, 3)"))
    _expressed(String("points(xs, 3)"), no, String("a list of 2 arrays is given for points of 3 coordinates"))
    _expressed(String("broadcast(z[1:], x) + [unknown]"), no, String("?"))
    # what the call gives: a number, a list, a word, none; a default is given as any other (`CallNumbers.take`)
    _expressed(String("without(x, call.axis, call.keepdims)"), String('{"axis": 0, "keepdims": true}'), String("(1, 3)"))
    _expressed(String("without(v, call.axis)"), String('{"axis": [0, 2]}'), String("(1,)"))
    _expressed(String("call.size + x[1:] if len(x) == 2 else x"), String('{"size": [6, 2]}'), String("(6, 2, 3)"))
    _expressed(String("[n] if call.reduction == 'none' else []"), String('{"reduction": "none"}'), String("(7,)"))
    _expressed(String("[n] if call.reduction == 'none' else []"), String('{"reduction": "mean"}'), String("()"))
    _expressed(String("[n] if call.reduction is None else []"), no, String("(7,)"))
    _expressed(String("[call.k]"), String('{"k": 2.5}'), String("?"))
    _expressed(String("[] if call.k is not None else x"), String('{"k": 0.5}'), String("()"))  # (given, and no whole number)
    _expressed(String("[len(call.t)] + x"), String('{"t": [0, 0.5, 1]}'), String("(3, 5, 3)"))
    _expressed(String("[len(call.t), len(call.k)]"), String('{"t": 0.5, "k": 3}'), String("(1, 1)"))
    _expressed(String("listed(call.k) + listed(call.size) + listed(call.none)"), String('{"k": 4, "size": [2, 6]}'), String("(4, 2, 6)"))
    _expressed(String("[single(call.t) + 1, single(call.k) + 1, single(call.size) + 1, single(call.w) + 1]"),
               String('{"t": 0.5, "k": 4, "size": [2, 6], "w": "abc"}'), String("(2, 2, 1, 1)"))
    _expressed(String("call.t + x"), String('{"t": [0, 0.5, 1]}'), String("?"))
    # (2 * 2 <= 7 < 3 * 3, 5 * 5 * 9 = 225 = 15 * 15, and one less; six pairs of four rows: 1 + 8 * 6 = 49, (1 + 7) // 2 = 4)
    _expressed(String("[root(n), root(225), root(224), root(1), root(0), (1 + root(1 + 8 * 6)) // 2]"), no, String("(2, 15, 14, 1, 0, 4)"))
    _expressed(String("[root(n - 8)]"), no, String("?"))
    _expressed(String("[1 + max(call.v, 1), max(call.v, -call.v)]"), String('{"v": -4}'), String("(2, 4)"))
    _expressed(String("[1 + max(call.v, 1)]"), String('{"v": 5.5}'), String("?"))
    # (x is (5, 3) and v (4, 1, 3): a list written out, one array that is None left out, and each without an axis)
    _expressed(String("broadcast(without([x, v, call.none], call.axis)) + [len([x, v])]"), String('{"axis": 0}'), String("(5, 3, 2)"))
    _expressed(String("broadcast(without([x, v], call.axis))"), String('{"axis": 1}'), String("(4, 3)"))
    _expressed(String("broadcast(without(xs, 0, True)) + broadcast(without([v[:0]], 0)) + broadcast(without(xs, None))"), no, String("(1, 3)"))
    _expressed(String("[x, 3]"), no, String("?"))
    _expressed(String("x[call.axis]"), String('{"axis": [0, 1]}'), String("?"))
    # a refusal is raised where the answer depends on it, and only there
    _expressed(String("without(x, call.axis)"), String('{"axis": 2}'), String("axis 2 is out of range for an array of 2 axes"))
    _expressed(String("without(x, call.axis) if call.axis < 2 else [0]"), String('{"axis": 2}'), String("(0,)"))
    _expressed(String("[n - 9]"), no, String("axis 0 would be -2 long"))
    _expressed(String("x[2]"), no, String("axis 2 is asked of an array of the shape (5, 3)"))


def check_steps_by_expressions() raises:
    """A step whose entry says an answer's shape by an expression, and of an argument what it must be."""
    var home = _home("expressions")
    _put(home + "/facets.tsv", _FACETS)
    var entry = String('{"path":"a.f","kind":"function","parameters":[{"name":"p","kind":"array","required":true,"shape":"[...,k]"},')
    entry += '{"name":"n","kind":"array","required":true,"shape":"[...]","must":"broadcasts(n, p[:-1])"},'
    entry += '{"name":"size","kind":"list|None","default":null}],"returns":['
    entry += '{"name":"cov","kind":"data","shape":"[...]","rule":"(call.size or broadcast(n, p[:-1])) + [k, k]"}],'
    entry += '"devices":["cpu"],"gradients":[],"composable":"node"}'
    _put(home + "/shards/a.jsonl", entry + "\n")
    _put(home + "/index.tsv", "a.f\tfunction\ta\t1\ta.jsonl\t0\t" + String(entry.byte_length()) + "\tAdds.\tplus\n")
    var inputs = String('{"inputs": {"p": {"shape": [5, 3]}, "n": {"shape": [2, 1]}, "m": {"shape": [4]}}, "steps": [{"name": "a", "operation": "a.f", ')
    var fits: List[String] = ['"valid": true', '"name": "a.cov", "shape": [2, 5, 3, 3]']
    _judged(home, inputs + '"arrays": {"p": "p", "n": "n"}}]}', fits)
    var sized: List[String] = ['"valid": true', '"name": "a.cov", "shape": [6, 3, 3]']
    _judged(home, inputs + '"arrays": {"p": "p"}, "values": {"n": 9, "size": [6]}}]}', sized)  # (an array written as one number)
    var apart: List[String] = ['"valid": false', "n must satisfy broadcasts(n, p[:-1]): the shapes are p (5, 3), n (4,)"]
    _judged(home, inputs + '"arrays": {"p": "p", "n": "m"}}]}', apart)
    # a list of arrays, and a list of one: it is a list all the same
    var lists = _home("lists")
    _put(lists + "/facets.tsv", _FACETS)
    var joins = String('{"path":"a.j","kind":"function","parameters":[{"name":"xs","kind":"arrays","required":true,"shape":"[...]"}],')
    joins += '"returns":[{"name":"r","kind":"array","shape":"[...]","rule":"[len(xs)] + joined(xs, 0)"}],'
    joins += '"devices":["cpu"],"gradients":[],"composable":"node"}'
    _put(lists + "/shards/a.jsonl", joins + "\n")
    _put(lists + "/index.tsv", "a.j\tfunction\ta\t1\ta.jsonl\t0\t" + String(joins.byte_length()) + "\tJoins.\tplus\n")
    var given = String('{"inputs": {"p": {"shape": [5, 3]}, "m": {"shape": [4, 3]}}, "steps": [{"name": "a", "operation": "a.j", "arrays": {"xs": ')
    var both: List[String] = ['"valid": true', '"name": "a.r", "shape": [2, 9, 3]']
    _judged(lists, given + '["p", "m"]}}]}', both)
    var alone: List[String] = ['"valid": true', '"name": "a.r", "shape": [1, 5, 3]']
    _judged(lists, given + '["p"]}}]}', alone)


def check_shape_words() raises:
    """describe says what the words of an entry's shapes mean, and no others."""
    var home = _home("words")
    _put(home + "/facets.tsv", _FACETS)
    _put(home + "/shape_words.tsv", "same\trule\tThe first's.\npool\toperator\tA pool.\nconv\toperator\tA window.\n*\tform\tA count.\n"
         + "x[1:]\texpression\tAs Python.\nlen()\tfunction\tHow many axes.\ncount()\tfunction\tHow many numbers.\n")
    var entry = String('{"path":"a.f","returns":[{"rule":"same"},{"shape":"[n,conv:l:k:0:1]"}],"doc":"a pool: none"}')
    _put(home + "/shards/a.jsonl", entry + "\n")
    _put(home + "/index.tsv", "a.f\tfunction\ta\t3\ta.jsonl\t0\t" + String(entry.byte_length()) + "\tAdds.\tplus\n")
    var held = catalog_index_read(home)
    _is(catalog_describe(held, "a.f", "", True), String(entry[byte=0:entry.byte_length() - 1])
        + ', "shape_words": {"same": "The first\'s.", "conv": "A window."}}', "the words of an entry's shapes")
    var said = String('{"path":"a.f","parameters":[{"must":"len(x) == 2"}],"returns":[{"rule":"x[1:]"}]}')
    _put(home + "/shards/a.jsonl", said + "\n")
    _put(home + "/index.tsv", "a.f\tfunction\ta\t3\ta.jsonl\t0\t" + String(said.byte_length()) + "\tAdds.\tplus\n")
    var again = catalog_index_read(home)
    _is(catalog_describe(again, "a.f", "", True), String(said[byte=0:said.byte_length() - 1])
        + ', "shape_words": {"x[1:]": "As Python.", "len()": "How many axes."}}', "the words of an entry's expressions")


def run_checks() raises:
    check_extents()
    check_operators()
    check_rules()
    check_rules_of_the_call()
    check_rules_of_names()
    check_steps_by_what_they_give()
    check_shape_expressions()
    check_steps_by_expressions()
    check_shape_words()
    check_file()
    check_order()
    check_kept()
    check_one_build()
    check_unknown()
