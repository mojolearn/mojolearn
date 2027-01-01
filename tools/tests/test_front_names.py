# SPDX-License-Identifier: Apache-2.0
"""tools/ops/front_names.py (lane w1435): the function directory keyed, for a verify group, by the names its tests can ask
for. The failure that matters is a key that stays still when what a group reads moved, so each thing the reading rests
on has the case in which it gives the WHOLE modules back: a form this reader does not know, a reader of the table the
proof does not list, a call of a finder with no fact. And the checkout itself is held to the proof: its two modules
read, every path is stated by a schema file, no module reads the table beside the route, every call of a finder whose
argument is no literal has its row in tools/ops/front_names_facts.tsv (a call added without one fails here: read where its
name comes from, then write the row), and the names the derivative rules join are held by their pieces (audit w1444). No
build, no library: the orchestrator runs it with the tool tests."""
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "tools"), str(REPO / "tools" / "ops"), str(Path(__file__).resolve().parent)]
import capi_split as cs  # noqa: E402
import front_names as FN  # noqa: E402
import verify_data as VD  # noqa: E402
from test_release_changed import tree  # noqa: E402,F401  (a fixture)
from test_verify_parts import data  # noqa: E402,F401  (a fixture: the synthetic index)

HEAD = ["# SPDX-License-Identifier: Apache-2.0", FN.GENERATED + " from core/schema/functions/*.json; do not edit."]


def table_text(paths, find="-1"):
    """core/function_schema_table.mojo as tools/ops/gen_function_schema.py `mojo_text` writes its statements."""
    places, at = [], 0
    for p in paths:
        places.append("%06d%03d" % (at, len(p)))
        at += len(p) + 1
    return "\n".join(HEAD + ['"""The index."""', "from core.function_schema_rows import function_schema_row", "",
                             "comptime FUNCTION_SCHEMA_COUNT = %d" % len(paths)]
                     + ["comptime FUNCTION_INDEX_%s = %d" % (re.sub(r"[^A-Z0-9]", "_", p.upper()), i)
                        for i, p in enumerate(paths)]
                     + ["#: the public paths", 'comptime _PATHS: StaticString = "%s"' % "\\n".join(paths),
                        'comptime _PATH_PLACES: StaticString = "%s"' % "".join(places), "", "",
                        "def function_schema_find(name: String) -> Int:", "    return %s" % find, ""])


def rows_text(rows, count=None):
    """The rows' index (`rows_split_text`) for ROWS [(owner, number)] a function."""
    return "\n".join(HEAD + ['"""The rows index."""', "from core.packed_rows import PackedText", "",
                             'comptime _OWNERS: StaticString = "%s"' % "".join("%03d" % o for o, _n in rows),
                             'comptime _ROWS_AT: StaticString = "%s"' % "".join("%04d" % n for _o, n in rows), "", "",
                             "def function_schema_row(index: Int, params: Bool) raises -> PackedText:",
                             "    if index < 0 or index >= %d:" % (len(rows) if count is None else count),
                             '        raise Error("no function")',
                             "    return function_schema_rows_front(index, params)", ""])


THREE = ["a.one", "b.two", "c.three"]
ROWS3 = [(0, 0), (1, 0), (1, 1)]


# ---------------------------------------------------------------------------------------- the two modules, read
def test_an_entry_is_a_functions_own_words_and_the_rest_is_the_modules_code():
    d = FN.read_directory(table_text(THREE), rows_text(ROWS3))
    assert d["paths"] == THREE and d["entries"]["b.two"] == b"1\tB_TWO\tb.two\t001\t0000"
    # a function appended: no entry that was there moves, and neither module's code does
    more = FN.read_directory(table_text(THREE + ["z.last"]), rows_text(ROWS3 + [(2, 0)]))
    assert {p: more["entries"][p] for p in THREE} == d["entries"] and more["skeletons"] == d["skeletons"]
    # one put in before others: the index of each later one moves with it (the index is in the entry)
    mid = FN.read_directory(table_text(["a.one", "aa.new", "b.two", "c.three"]), rows_text([(0, 0), (0, 1), (1, 0), (1, 1)]))
    assert mid["entries"]["a.one"] == d["entries"]["a.one"] and mid["entries"]["b.two"] != d["entries"]["b.two"]
    # its owner or its number among the owner's rows: that entry alone
    owned = FN.read_directory(table_text(THREE), rows_text([(0, 0), (2, 0), (1, 1)]))
    assert [p for p in THREE if owned["entries"][p] != d["entries"][p]] == ["b.two"] and owned["skeletons"] == d["skeletons"]
    # the code of either module is in every group's key
    coded = FN.read_directory(table_text(THREE, find="-2"), rows_text(ROWS3))
    assert coded["entries"] == d["entries"] and coded["skeletons"][FN.DIRECTORY] != d["skeletons"][FN.DIRECTORY]
    assert coded["skeletons"][FN.ROWS] == d["skeletons"][FN.ROWS]
    asked = rows_text(ROWS3).replace("function_schema_rows_front(index", "function_schema_rows_front(index + 0")
    assert FN.read_directory(table_text(THREE), asked)["skeletons"][FN.ROWS] != d["skeletons"][FN.ROWS]


@pytest.mark.parametrize("table, rows, why", [
    (table_text(THREE), rows_text(ROWS3[:2]), "is not of the table's"),
    (table_text(THREE), rows_text(ROWS3, count=4), "is not of the table's"),
    (table_text(["a.one", "b two", "c.three"]), rows_text(ROWS3), "a character"),
    (table_text(["a.one", "a.one", "c.three"]), rows_text(ROWS3), "distinct"),
    (table_text(THREE).replace(FN.GENERATED, "# written by hand"), rows_text(ROWS3), "not the generator's"),
    (table_text(THREE), rows_text(ROWS3).replace(FN.GENERATED, "# written by hand"), "not the generator's"),
    (table_text(THREE).replace("000000005", "000000006"), rows_text(ROWS3), "places"),
    (table_text(THREE).replace("FUNCTION_INDEX_B_TWO = 1", "FUNCTION_INDEX_B_TWO = 2"), rows_text(ROWS3), "in order"),
    (table_text(THREE) + "comptime FUNCTION_SCHEMA_COUNT = 3\n", rows_text(ROWS3), "not one"),
    (table_text(THREE).replace('comptime _PATHS: StaticString = "', 'comptime _PATHS: StaticString = "a" + "'),
     rows_text(ROWS3), "not one"),
])
def test_a_form_this_reader_does_not_know_is_a_doubt(table, rows, why):
    with pytest.raises(FN.Doubt) as said:
        FN.read_directory(table, rows)
    assert why in str(said.value)


def test_a_groups_digest_holds_the_entries_of_its_names_and_no_other():
    d = FN.read_directory(table_text(THREE), rows_text(ROWS3))
    more = FN.read_directory(table_text(THREE + ["z.last"]), rows_text(ROWS3 + [(2, 0)]))
    mine = FN.names_digests(d, {"a.one", "not.there"})
    assert sorted(mine) == sorted([FN.DIRECTORY, FN.ROWS]) and mine == FN.names_digests(more, {"a.one"})
    assert mine != FN.names_digests(d, {"a.one", "b.two"}) and mine != FN.names_digests(d, set())
    # a name asked for that the table does not hold yet is in the key from the day a function takes it
    assert FN.names_digests(d, {"a.one", "z.last"}) != FN.names_digests(more, {"a.one", "z.last"})
    moved = FN.read_directory(table_text(THREE), rows_text([(0, 0), (1, 0), (1, 7)]))
    assert FN.names_digests(moved, {"a.one"}) == mine and FN.names_digests(moved, {"c.three"}) != FN.names_digests(d, {"c.three"})
    # the two modules never share a digest, and neither is the digest of a file read whole
    assert mine[FN.DIRECTORY] != mine[FN.ROWS]


# ---------------------------------------------------------------------------------------- the readers and the finders
ROUTE_TEXT = '''"""The route of a function."""
from core.function_schema_table import (
    FUNCTION_SCHEMA_COUNT, function_schema_path, function_schema_find, function_schema_params, function_schema_layout,
)


def function_count() -> Int:
    """The number of functions."""
    return FUNCTION_SCHEMA_COUNT


def function_find(name: String) raises -> Int:
    var found = function_schema_find(name)  # once per name
    return found
'''
ROOT_TEXT = '''from core.function_route import (
    function_count, function_name, function_find,
)


@export
def mojolearn_function_count() abi("C") -> Int:
    return function_count()
'''
FIND_LINE = "var found = function_schema_find(name)"


def test_the_table_is_read_on_the_listed_lines_of_the_route_and_by_the_roots_two_functions():
    assert FN.file_doubts(FN.ROUTE, ROUTE_TEXT) == ([], [FIND_LINE], [])
    assert FN.file_doubts(FN.ROOT, ROOT_TEXT) == ([], [], [])
    # the count read on another line of the route, or by anybody else
    more = ROUTE_TEXT + "\n\ndef function_pairs() -> Int:\n    return FUNCTION_SCHEMA_COUNT * 2\n"
    assert "not listed" in FN.file_doubts(FN.ROUTE, more)[0][0]
    asks = "from core.function_route import function_count\n\n\ndef rows() -> Int:\n    return function_count()\n"
    assert "the count or a name at an index" in FN.file_doubts("x/asks.mojo", asks)[0][0]
    assert "the count or a name at an index" in FN.file_doubts(FN.ROOT, ROOT_TEXT + "\n\ndef n() -> Int:\n    return function_count()  + 0\n")[0][0]
    renamed = "from core.function_route import function_count as how_many\n"
    assert FN.file_doubts("x/renamed.mojo", renamed)[0]
    handed = "from core.function_route import function_name\n\n\ndef reader():\n    return function_name\n"
    assert FN.file_doubts("x/handed.mojo", handed)[0]
    # the table or the rows' index read beside the route
    beside = "from core.function_schema_table import FUNCTION_SCHEMA_COUNT\n"
    assert "beside the route" in FN.file_doubts("x/beside.mojo", beside)[0][0]
    index = "from core.function_schema_table import FUNCTION_INDEX_A_ONE\n"
    assert FN.file_doubts("x/index.mojo", index)[0]
    rows = "from core.function_schema_rows import function_schema_row\n"
    assert "rows' index" in FN.file_doubts("x/rows.mojo", rows)[0][0]
    # a unit's own rows module is another word, and a module that names none of this is not read at all
    own = "from core.function_schema_rows_linear import function_schema_rows_linear\n"
    assert FN.file_doubts("x/own.mojo", own) == ([], [], []) and FN.file_doubts("x/none.mojo", "def f():\n    pass\n") == ([], [], [])
    # a word in a comment or a docstring reads nothing
    quiet = 'def f():\n    """function_count() and FUNCTION_SCHEMA_COUNT."""\n    pass  # function_name(3)\n'
    assert FN.file_doubts("x/quiet.mojo", quiet) == ([], [], [])


def test_a_finder_called_with_a_literal_gives_its_name_and_any_other_call_needs_a_fact():
    text = ('def f(name: String) raises -> Int:\n'
            '    var a = verify_c_function_find(String("a.one"))\n'
            '    var b = function_find("b.two")\n'
            '    var c = verify_c_function_find(name)\n'
            '    var d = function_find(String("c." + name))\n'
            '    return verify_c_function_find(\n        name)\n')
    doubts, asked, names = FN.file_doubts("x/asks.mojo", text)
    # (the literal a name is put together from is given too: it is a path of the table or it is nothing)
    assert doubts == [] and sorted(names) == ["a.one", "b.two", "c."]
    assert asked == ["var c = verify_c_function_find(name)", 'var d = function_find(String("c." + name))',
                     "return verify_c_function_find("]
    # the finder's own definition asks nothing
    assert FN.file_doubts("core/verify_c.mojo", "def verify_c_function_find(name: String) raises -> Int:\n    return 0\n")[1] == []


def test_a_path_is_found_as_a_word_and_as_a_dotted_part_of_one():
    paths = frozenset(("stats.norm.pdf", "median", "norm", "a.b"))
    text = 'see "stats.norm.pdf", x.median(y), scipy.stats.norm.pdf. and {"api": "a.b"}; normal, medians, a_b'
    assert FN.tokens_in(text, paths) == {"stats.norm.pdf", "median", "norm", "a.b"}
    assert FN.tokens_in("normal medians a_b stats.normal.pdf", paths) == set()


def test_a_find_that_is_put_together_or_called_another_way_is_never_taken_for_a_literal():
    """Audit w1444: each form by which a name could be asked for and no row be owed. A finder's bracket closed behind one
    literal alone gives a name; the find under another name, as a value, by its entry or by its symbol is seen."""
    def read(line, rel="x/asks.mojo", head=""):
        return FN.file_doubts(rel, "%sdef f(name: String) raises -> Int:\n    %s\n" % (head, line))
    # the literal is a piece: `String("stats.") + name` was read as the literal "stats."
    for line in ('return verify_c_function_find(String("stats.") + name)', 'return function_find("stats." + name)',
                 'return function_find(String("a.b") + String(".c"))'):
        assert read(line)[1] == [line], line
    for line in ('return verify_c_function_find(String("a.b"))', 'return function_find( "a.b" )'):
        assert read(line)[1] == [], line
    for line in ("var again = verify_c_function_find", "return asks_by(function_find, name)"):
        assert "another name or hands it on" in read(line)[0][0], line
    renamed = "from core.verify_c import verify_c_function_find as look\n\n\n"
    assert "another name" in read("return look(name)", head=renamed)[0][0]
    assert read("return 0", head="from core.verify_c import verify_c_function_find, verify_c_result_free\n\n\n")[0] == []
    entry = "return column_call2(_entry(VERIFY_C_FUNCTION_FIND), a, b)"
    assert "by its entry" in read(entry)[0][0] and read(entry, rel=FN.ENTRIES)[0] == []
    symbol = 'return library.get_function[Int]("mojolearn_function_find")(a, b)'
    assert read(symbol)[1] == [symbol]
    # two calls of one text are two: the row's count is of the lines that were read
    two = "    var g = function_find(name)\n" * 2
    assert FN.file_doubts("x/two.mojo", "def f(name: String) raises:\n" + two)[1] == ["var g = function_find(name)"] * 2
    # an id that no find gave: arithmetic on one
    for line in ("return verify_c_function_describe(function + 1, devices)", "return function_plan_at(3)[].layout"):
        assert "no plain name" in read(line)[0][0], line
    for line in ("return verify_c_function_reads(-1, name)", "return function_plan_at(plan.function)[].layout",
                 'return verify_c_function_describe(verify_c_function_find("a.b"), devices)'):
        assert read(line)[0] == [], line


def test_the_pieces_of_a_name_hold_every_path_they_can_make():
    """Audit w1444: the derivative rules join names at run time, and the first reading held none of them."""
    paths = frozenset(("stats.norm.pdf", "stats.beta.cdf", "special.erf", "signal.firwin", "signal.firwin2", "ot.plan", "ot.plan_vjp",
                       "nn.conv_forward", "nn.conv_backward", "median"))
    pieces = FN.pieces_of(paths)

    def made(code):
        return FN.joined_names("def f(law: String) -> String:\n    %s\n" % code, pieces)
    assert made('return String("stats.") + law + ".logpdf"') == {"stats.norm.pdf", "stats.beta.cdf"}
    assert made('return "special." + law') == {"special.erf"}
    assert made('return law + ".pdf"') == {"stats.norm.pdf"}                  # (a module's name from the data, an end of the code)
    assert made('return law + "_vjp"') == {"ot.plan", "ot.plan_vjp"}          # the longer path, and the one it is made of
    assert made('return law + "2"') == {"signal.firwin", "signal.firwin2"}
    assert made('return String(law[byte=:law.rfind("_forward")]) + "_backward"') == {"nn.conv_forward", "nn.conv_backward"}
    assert made('return String("signal.fir") + law') == {"signal.firwin", "signal.firwin2"}
    # a refusal's words, another module's beginning, a word that is no piece, a comment and a docstring: nothing
    assert made('return "mojolearn.stats." + law') == set() and made('return "opt." + law') == set()
    assert made('return law  # "stats." + law') == set() and made('"""stats."""\n    return law') == set()
    # a table in a long string is read too, its line ends being no part of a word
    assert made('return """a|b\nspecial.|c"""') == {"special.erf"} and made('return "a\\nspecial.|c"') == {"special.erf"}


def test_a_join_over_a_bare_dot_needs_a_fact_in_a_module_that_makes_nodes_and_nowhere_else():
    joined = 'var path = owner + "." + method'
    body = "def f(owner: String, method: String):\n    %s\n" % joined
    maker = "from autograd.function_node import fn_node_words\n\n\n"
    assert FN.file_doubts("x/makes.mojo", maker + body)[1] == [joined] and FN.file_doubts("x/words.mojo", body)[1] == []
    for line in ('path += "."', 'var path = owner + String("_")', 'return String(call.name[byte=:dot]) + "." + method'):
        assert FN.file_doubts("x/makes.mojo", maker + "def f():\n    %s\n" % line)[1] == [line], line
    place = 'var name = String(call.name[byte=call.name.rfind(".") + 1:])'
    assert FN.file_doubts("x/makes.mojo", maker + "def f():\n    %s\n" % place)[1] == []


def test_the_facts_table_is_rows_of_five_and_a_row_of_another_form_is_a_doubt(tmp_path):
    facts = tmp_path / "facts.tsv"
    facts.write_text("# a note\n\nx/a.mojo\tvar c = f(name)\t2\twhole\tits caller's literal\n"
                     "x/b.mojo\tg(n)\t1\tnames:a.one,b.two\tmade of two\n")
    assert FN.read_facts(facts) == {("x/a.mojo", "var c = f(name)"): (2, "whole"), ("x/b.mojo", "g(n)"): (1, "names:a.one,b.two")}
    for row in ("x/a.mojo\tf(name)\twhole\twhy\n", "x/a.mojo\tf(name)\t1\tsome\twhy\n", "x/a.mojo\tf(name)\t1\twhole\t \n",
                "x/a.mojo\tf(name)\t0\twhole\twhy\n", "x/a.mojo\tf(name)\t1\twhole\twhy\n" * 2):
        facts.write_text(row)
        with pytest.raises(FN.Doubt):
            FN.read_facts(facts)
    with pytest.raises(FN.Doubt):
        FN.read_facts(tmp_path / "none.tsv")


# ---------------------------------------------------------------------------------------- the groups' keys
PATHS = ["KMeans", "svd", "other.fn", "unnamed.fn", "helper.fn"]
HAND = 'def f() raises -> Int:\n    return verify_c_function_find(String("other.fn"))\n'
FACT = "%s\t%s\t1\twhole\tfunction_find's own body\n" % (FN.ROUTE, FIND_LINE)


class Staged:
    """A staged tree of the front's modules and one hand-written module, with the schema files that state PATHS."""

    def __init__(self, tmp_path):
        self.tree, self.src, self.facts = tmp_path / "stage", tmp_path / "schema_src", tmp_path / "facts.tsv"
        self.paths, self.rows, self.more = list(PATHS), [(0, k) for k in range(len(PATHS))], {}
        self.docs = {"svd": "the values; see helper.fn"}
        self.facts.write_text(FACT)
        self.index = VD.index(cs.verify_models())

    def project(self):
        files = dict({FN.DIRECTORY: table_text(self.paths), FN.ROWS: rows_text(self.rows), FN.ROUTE: ROUTE_TEXT,
                      FN.ROOT: ROOT_TEXT, "x/hand.mojo": HAND}, **self.more)
        for rel, text in files.items():
            (self.tree / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / rel).write_text(text)
        functions = self.src / "core" / "schema" / "functions"
        functions.mkdir(parents=True, exist_ok=True)
        for path in self.paths:
            module, _dot, name = path.rpartition(".")
            (functions / (path.replace(".", "_") + ".json")).write_text(json.dumps(
                {"module": module, "functions": [{"name": name, "doc": self.docs.get(path, "")}]}))
        return FN.project(self.tree, {"front": sorted(files), "a": ["x/hand.mojo"]}, self.index, self.src, 1, self.facts)

    def keys(self):
        got, why = self.project()
        assert why == "" and sorted(got) == ["a", "b", "c"], why
        return got

    def moved_by_the_row_of(self, path):
        """The groups whose key moves when PATH's number among its owner's rows does."""
        before, at = self.keys(), self.paths.index(path)
        was = self.rows[at]
        self.rows[at] = (was[0], was[1] + 50)
        after = self.keys()
        self.rows[at] = was
        return {u for u in before if before[u] != after[u]}


def test_a_groups_key_moves_with_the_functions_it_can_ask_for_and_with_no_other(data, tmp_path):  # noqa: F811
    s = Staged(tmp_path)
    # a's tests are named KMeans ..; b's rows hold the text KMeans and one of its tests is compared with c's svd;
    # svd's schema file names helper.fn; the hand-written module asks for other.fn, whoever runs it
    assert s.moved_by_the_row_of("unnamed.fn") == set()
    assert s.moved_by_the_row_of("other.fn") == {"a", "b", "c"}
    assert s.moved_by_the_row_of("KMeans") == {"a", "b"}
    assert s.moved_by_the_row_of("svd") == {"b", "c"}
    assert s.moved_by_the_row_of("helper.fn") == {"b", "c"}
    # a function added at the end, which nobody names: no key moves
    before = s.keys()
    s.paths.append("zz.new")
    s.rows.append((3, 0))
    assert s.keys() == before
    # a function that takes a name one group's data hold (b's test Ridge): that group's key moves
    s.paths.append("Ridge")
    s.rows.append((3, 1))
    after = s.keys()
    assert {u for u in before if before[u] != after[u]} == {"b"}


def test_a_doubt_anywhere_keeps_the_whole_modules_for_every_group(data, tmp_path):  # noqa: F811
    s = Staged(tmp_path)
    line = "return verify_c_function_find(name)"
    s.more["x/asks.mojo"] = "def g(name: String) raises -> Int:\n    %s\n" % line
    got, why = s.project()
    assert got == {} and "no fact" in why and "x/asks.mojo" in why
    s.facts.write_text(FACT + "x/asks.mojo\t%s\t1\twhole\tits caller's literal\n" % line)
    assert s.moved_by_the_row_of("unnamed.fn") == set()
    # the same line a second time was read by nobody
    one = s.more["x/asks.mojo"]
    s.more["x/asks.mojo"] = one + "\n\ndef h(given: String) raises -> Int:\n    var name = String(\"un\") + given\n    %s\n" % line
    got, why = s.project()
    assert got == {} and "oftener than it says" in why
    s.more["x/asks.mojo"] = one
    # a name joined at run time of a literal of any module's code: every path of that piece is in every group's key
    s.more["x/rules.mojo"] = "def path(name: String) -> String:\n    return String(\"unnamed.\") + name\n"
    assert s.moved_by_the_row_of("unnamed.fn") == {"a", "b", "c"}
    del s.more["x/rules.mojo"]
    (s.tree / "x/rules.mojo").unlink()
    assert s.moved_by_the_row_of("unnamed.fn") == set()
    # a call that can put a name together: the names it can make are in every group's key, or no group is keyed by names
    s.facts.write_text(FACT + "x/asks.mojo\t%s\t1\tnames:unnamed.fn\tunnamed. and a word of the request\n" % line)
    assert s.moved_by_the_row_of("unnamed.fn") == {"a", "b", "c"}
    s.facts.write_text(FACT + "x/asks.mojo\t%s\t1\tevery\tany name\n" % line)
    got, why = s.project()
    assert got == {} and "any name" in why
    # a reader of the table the proof does not list; the route's own call without its row; a form that does not read
    s.facts.write_text(FACT)
    s.more = {"x/reads.mojo": "from core.function_schema_table import FUNCTION_SCHEMA_COUNT\n"}
    assert s.project()[0] == {} and "beside the route" in s.project()[1]
    s.more = {}
    s.facts.write_text("# no row\n")
    assert s.project()[0] == {} and "no fact" in s.project()[1]
    s.facts.write_text(FACT)
    s.rows = s.rows[:-1]
    assert s.project()[0] == {} and "is not of the table's" in s.project()[1]
    # a path that no schema file states, and no index at all
    s.rows = [(0, k) for k in range(len(PATHS))]
    s.keys()
    (s.src / "core" / "schema" / "functions" / "unnamed_fn.json").unlink()
    got, why = FN.project(s.tree, {"front": [FN.DIRECTORY, FN.ROWS, FN.ROUTE, FN.ROOT]}, s.index, s.src, 1, s.facts)
    assert got == {} and "in no schema file" in why
    assert FN.project(s.tree, {"front": [FN.DIRECTORY]}, None, s.src, 1, s.facts) == ({}, "no verify index: no test's data read")
    assert "no library's closure" in FN.project(s.tree, {"front": [FN.ROUTE]}, s.index, s.src, 1, s.facts)[1]


# ---------------------------------------------------------------------------------------- the keys of a build, the decision
class Built:
    """The synthetic tree of test_release_changed.py with the directory in the front's closure and in unit c's (the place
    of the evidence unit, which compiles the verify runner), keyed by the real `verify_keys`."""
    FRONT_ROOT, C_ROOT = "capi/mojolearn_core_capi.mojo", "capi/split/unit_c.mojo"

    def __init__(self, files, monkeypatch):
        import test_release_changed as T
        self.files, self.rows, self.route = files, [(0, k) for k in range(len(PATHS))], ROUTE_TEXT
        shared = [FN.DIRECTORY, FN.ROWS, FN.ROUTE]
        monkeypatch.setitem(T.REACH, self.FRONT_ROOT, T.REACH[self.FRONT_ROOT] + shared + ["x/hand.mojo"])
        monkeypatch.setitem(T.REACH, self.C_ROOT, T.REACH[self.C_ROOT] + shared)
        functions = cs.SRC / "core" / "schema" / "functions"
        functions.mkdir(parents=True)
        for path in PATHS:
            module, _dot, name = path.rpartition(".")
            (functions / (path.replace(".", "_") + ".json")).write_text(json.dumps(
                {"module": module, "functions": [{"name": name, "doc": "see helper.fn" if path == "svd" else ""}]}))

    def keys(self):
        import test_verify_parts as P
        self.files.update({FN.DIRECTORY: table_text(PATHS), FN.ROWS: rows_text(self.rows), FN.ROUTE: self.route,
                           "x/hand.mojo": HAND})
        return P.keys_of()

    def row_of(self, path, number):
        self.rows = [(0, k) for k in range(len(PATHS))]
        if path:
            self.rows[PATHS.index(path)] = (0, number)
        return self.keys()


WORDS = ("key", "source_key", "product_key", "front_key", "run_key", "held")


def test_a_builds_keys_hold_the_front_as_each_group_reads_it(data, monkeypatch, capsys):  # noqa: F811
    assert (cs.NAMES_DIRECTORY, cs.NAMES_ROWS) == (FN.DIRECTORY, FN.ROWS)
    b = Built(data, monkeypatch)
    base = b.keys()
    assert "keyed whole" not in capsys.readouterr().err
    # unit c compiles the directory: the two others hold its key as they read it; every unit its own front
    assert sorted(base["a"]["held"]) == sorted(base["b"]["held"]) == ["c"] and base["c"]["held"] == {}
    assert len({base[u]["whole"]["front_key"] for u in "abc"}) == 1 and len({base[u]["front_key"] for u in "abc"}) == 3
    assert all(base[u]["front_key"] != base[u]["whole"]["front_key"] for u in "abc")
    # the row of a function nobody of a and b can ask for: the front's whole closure moves and their keys do not;
    # c's own library compiles the module, whole
    moved = b.row_of("unnamed.fn", 53)
    assert all(moved[u]["whole"] != base[u]["whole"] for u in "abc")
    assert all(moved[u][w] == base[u][w] for u in "ab" for w in WORDS)
    assert moved["c"]["key"] != base["c"]["key"] and moved["c"]["front_key"] == base["c"]["front_key"]
    # the row of one a and b can ask for (a's tests are named KMeans, a row of b's holds the word)
    moved = b.row_of("KMeans", 50)
    assert all(moved[u][w] != base[u][w] for u in "ab" for w in WORDS)
    assert moved["c"]["front_key"] == base["c"]["front_key"]
    # the code of the route, which every find runs: every key
    b.route = ROUTE_TEXT + "\n\ndef other() -> Int:\n    return 0\n"
    moved = b.row_of(None, 0)
    assert all(moved[u][w] != base[u][w] for u in "abc" for w in ("key", "front_key", "run_key", "product_key"))
    b.route = ROUTE_TEXT
    assert b.row_of(None, 0) == base
    # a doubt (a finder called with a name that is no literal, and no fact of it): every key is the one it was before the
    # directory was read by names, and the run says so
    import test_release_changed as T
    monkeypatch.setitem(T.REACH, b.FRONT_ROOT, T.REACH[b.FRONT_ROOT] + ["x/asks.mojo"])
    data["x/asks.mojo"] = "def g(name: String) raises -> Int:\n    return verify_c_function_find(name)\n"
    plain = b.keys()
    assert "the function directory is keyed whole" in capsys.readouterr().err
    for u in "abc":
        assert plain[u]["held"] == {} and plain[u]["front_key"] == plain[u]["whole"]["front_key"]
        assert plain[u]["product_key"] == plain[u]["whole"]["product_key"] and plain[u]["run_key"] == plain[u]["whole"]["run_key"]
    assert len({plain[u]["front_key"] for u in "abc"}) == 1


def test_a_function_added_elsewhere_runs_no_test_that_cannot_ask_for_it(data, tmp_path, monkeypatch):  # noqa: F811
    """tools/release_changed.py A LIBRARY HELD BY ITS KEY FOR A UNIT: the front and unit c (the evidence unit's place)
    compile the directory, so both are other bytes after any function's row moved; every process of a and b opened c."""
    import release_changed as R
    from test_release_changed import BYTES, build, edit_keys
    from test_verify_parts import LANES, decide, ran, record
    b = Built(data, monkeypatch)
    opened = {"a": [(LANES["a"], ["a", "c"])], "b": [(["Pipeline of KMeans"], ["a", "b", "c"]), (["Pipeline", "Ridge"], ["b", "c"])],
              "c": [(LANES["c"], ["c"])]}
    lib0 = build(tmp_path / "lib0", b.keys(), BYTES)
    prior = record(tmp_path / "prior", lib0, opened=opened)
    other = dict(BYTES, c=b"c, with another table")
    # a function nobody of a and b can ask for: their tests keep their verdicts, by the record and without one
    lib1 = build(tmp_path / "lib1", b.row_of("unnamed.fn", 53), other, front=b"the front, with another table")
    plan = decide(lib1, [prior])
    assert ran(plan) == {"c": LANES["c"]} and plan["unchanged"] == ["a", "b"]
    assert ran(decide(lib1, [record(tmp_path / "blind", lib0, opened=None)])) == {"c": LANES["c"]}
    # keys that do not say how a and b read c's library: its bytes decide, and every test of a and b opened it
    old = record(tmp_path / "old", lib0, opened=opened)
    edit_keys(old / "unit-keys.json", lambda d: [row.pop("held") for row in d["units"].values()])
    assert ran(decide(lib1, [old])) == LANES
    # a function a and b can ask for: every test of theirs runs again
    lib2 = build(tmp_path / "lib2", b.row_of("KMeans", 50), other, front=b"the front, with another table")
    assert ran(decide(lib2, [prior])) == LANES
    # c's library moved for another reason too (its own code): no key of it is the prior's
    data["x/c_only.mojo"] += "x"
    lib3 = build(tmp_path / "lib3", b.row_of("unnamed.fn", 53), other, front=b"the front, with another table")
    assert ran(decide(lib3, [prior])) == LANES
    assert R.held_same({}, {}, "a", "c") is False and R.held_same({"units": {"a": {"held": {"c": ""}}}},
                                                                 {"units": {"a": {"held": {"c": ""}}}}, "a", "c") is False


@pytest.mark.parametrize("what", ["the runner", "its flags", "its toolchain", "the directory's code"])
def test_a_library_that_compiles_the_runner_is_held_by_everything_but_the_entries(data, tmp_path, monkeypatch, what):  # noqa: F811
    """Audit w1444 (tools/release_changed.py THE CONDITION, EXACTLY): unit c stands for the evidence unit, whose library
    holds the verify runner. What can change an answer of a and b, whose processes opened it, moves its "held" word for
    them, and they run; an entry neither can ask for moves no word (the test above)."""
    import test_release_changed as T
    from test_verify_parts import LANES, decide, ran, record
    b = Built(data, monkeypatch)
    for root in (b.FRONT_ROOT, b.C_ROOT):    # the runner, in the front's closure and in c's, as in the library
        monkeypatch.setitem(T.REACH, root, T.REACH[root] + ["core/verify_run.mojo"])
    data["core/verify_run.mojo"] = "def judged() -> Int:\n    return 1\n"
    pin = cs.REPO / "pixi.toml"
    pin.parent.mkdir(parents=True, exist_ok=True)
    pin.write_text('[dependencies]\nmojo = "1.2.0"\n')
    opened = {"a": [(LANES["a"], ["a", "c"])], "b": [(LANES["b"], ["b", "c"])], "c": [(LANES["c"], ["c"])]}
    was = b.keys()
    prior = record(tmp_path / "prior", T.build(tmp_path / "lib0", was, T.BYTES), opened=opened)
    if what == "the runner":
        data["core/verify_run.mojo"] = "def judged() -> Int:\n    return 2\n"
    elif what == "its flags":
        monkeypatch.setattr(cs, "target_flags", lambda target, mode: ["-O3", "--target", target, mode, "-D", "MOJOLEARN_X=1"])
    elif what == "its toolchain":
        pin.write_text('[dependencies]\nmojo = "1.3.0"\n')
    else:
        b.route = ROUTE_TEXT + "\n\ndef other() -> Int:\n    return 0\n"
    now = b.keys()
    assert all(was[u]["held"]["c"] and was[u]["held"]["c"] != now[u]["held"]["c"] for u in "ab")
    lib = T.build(tmp_path / "lib1", now, dict(T.BYTES, c=b"c, compiled again"), front=b"the front, compiled again")
    assert ran(decide(lib, [prior])) == LANES
    # its bytes alone, with the front's own the prior's: the word is what would take it, and it is another one
    assert ran(decide(T.build(tmp_path / "lib2", now, dict(T.BYTES, c=b"c, compiled again")), [prior])) == LANES


# ---------------------------------------------------------------------------------------- the checkout
def staged_modules():
    """{staged module: its file} of this checkout's libraries, without a stage: every module under src but the check
    programs and the tests' own, a split form in the place tools/ops/capi_units.json stages it over."""
    src = REPO / "src"
    overlay = (cs.load_map().get("front") or {}).get("overlay") or {}
    sources = set(overlay.values())
    out = {}
    for path in src.rglob("*.mojo"):
        rel = path.relative_to(src).as_posix()
        if rel.startswith("checks/") or "/tests/" in rel or rel in sources:
            continue
        out[rel] = path
    out.update({target: src / source for target, source in overlay.items() if (src / source).is_file()})
    return out


def test_the_evidence_units_library_holds_the_runner_and_its_word_therefore_moves_with_it():
    """The closure the "held" word is made of holds the runner by these imports (audit w1444)."""
    root, evidence = ((REPO / "src" / rel).read_text() for rel in ("capi/split/unit_evidence.mojo", "core/multi_gpu_evidence.mojo"))
    assert re.search(r"^from core\.multi_gpu_evidence import", root, re.M)
    assert re.search(r"^from core\.verify_run import", evidence, re.M)


def test_the_checkouts_directory_reads_and_every_path_has_its_schema_file():
    src = REPO / "src"
    table = (src / FN.DIRECTORY).read_text()
    for rows in (src / "capi/split/front" / FN.ROWS, src / FN.ROWS):     # (the split form and the single library's)
        d = FN.read_directory(table, rows.read_text())
        assert len(d["paths"]) == len(d["entries"]) > 1000
    paths = frozenset(d["paths"])
    stated, named, _classes = FN.schema_files(src, paths)
    assert paths <= set(stated) and set(stated.values()) <= set(named)
    # an entry says everything the two modules hold of a function: its index, its path, its owner and its row number
    first = d["entries"][d["paths"][0]].split(b"\t")
    assert first[0] == b"0" and first[2].decode() == d["paths"][0] and len(first[3]) == 3 and len(first[4]) == 4


def test_the_checkouts_readers_are_the_ones_listed_and_every_finder_call_has_its_fact():
    facts = FN.read_facts()
    assert "every" not in {reach for _times, reach in facts.values()}
    doubts, asked = [], {}
    for rel, path in sorted(staged_modules().items()):
        found = FN.file_doubts(rel, path.read_text(encoding="utf-8", errors="replace"))
        doubts += found[0]
        for line in found[1]:
            asked[(rel, line)] = asked.get((rel, line), 0) + 1
    assert doubts == []
    # a line with no row, or that stands oftener than its row says: read where its words come from, then write its row or
    # raise its count (tools/ops/front_names_facts.tsv)
    assert sorted((at, n) for at, n in asked.items() if n > facts.get(at, (0, ""))[0]) == []
    # a row of a line that is gone is taken out with the line
    assert sorted((at, row[0]) for at, row in facts.items() if row[0] > asked.get(at, 0)) == []
    # every line planted in one of the modules that ask now, or in a rule's, is found missing
    for rel, finder in (("autograd/function_node.mojo", "verify_c_function_find"),
                        ("metricsfn/rules_laws.mojo", "verify_c_function_find"), ("core/verify_run.mojo", "function_find")):
        line = 'return %s(String("stats.") + law)' % finder
        more = staged_modules()[rel].read_text() + "\n\ndef planted(law: String) raises -> Int:\n    %s\n" % line
        assert [at for at in FN.file_doubts(rel, more)[1] if (rel, at) not in facts] == [line], rel
    # the refusal of an unknown name says no count (tools/ops/front_names.py, module note 2)
    route = (REPO / "src" / FN.ROUTE).read_text()
    body = route[route.index("def function_find(name: String)"):route.index("def _plan_build(")]
    assert "FUNCTION_SCHEMA_COUNT" not in body and "no function named '" in body
    # no refusal of the route says the count, that of two libraries of two builds in one process among them
    assert "String(FUNCTION_SCHEMA_COUNT" not in route


def test_the_names_the_checkouts_rules_join_are_held():
    """Audit w1444, on the real rules: the paths that a rule joins at run time are held by the literals of its module. Each
    sample is one path the named line makes; none of them need stand whole in any module."""
    src = REPO / "src"
    paths = FN.read_directory((src / FN.DIRECTORY).read_text(), (src / "capi/split/front" / FN.ROWS).read_text())["paths"]
    pieces = FN.pieces_of(paths)
    for rel, start, end in (
            ("autograd/function_rules_expr.mojo", "stats.", ""), ("autograd/function_rules_expr.mojo", "special.", ""),
            ("autograd/function_rule_state.mojo", "special.", ""), ("metricsfn/rules_laws.mojo", "stats.", ".pdf"),
            ("x_fft/rules_fftpack.mojo", "fft.", ""), ("x_fft/rules_fftpack.mojo", "fftpack.", ""),
            ("mcrisk/rules_options.mojo", "mcrisk.", ""), ("signal/rules_designs.mojo", "signal.", ""),
            ("interpolative/rules_interpolative.mojo", "linalg.interpolative.", ""), ("sampling/rules_sampling.mojo", "stats.sampling.", ""),
            ("autograd/function_rule_companion.mojo", "", "_backward"), ("autograd/member_compose_folds.mojo", "metrics.", "")):
        made = {p for p in paths if p.startswith(start) and p.endswith(end)}
        assert made and made <= FN.joined_names((src / rel).read_text(), pieces), (rel, start, end)
