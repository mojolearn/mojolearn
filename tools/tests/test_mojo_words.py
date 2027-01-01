# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/ops/mojo_words.py (lane w1427, 2027-01-01): a module of `comptime` words is keyed by the names a
library's files import from it. BOTH DIRECTIONS: an edit of a word a library reads moves that library's digest of the
module (a key that stayed would carry a stale library or a stale verdict), and an edit of a word it does not read, or a
word added, moves nothing. No compiler runs: the trees are temp directories laid out as capi_split.stage leaves them.

    python3 -m pytest -q tools/tests/test_mojo_words.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import mojo_words  # noqa: E402

WORDS = 'comptime A = 1\ncomptime B = A + 1  # one more\ncomptime C: Int = 3\n'


def _write(tree: Path, files: dict) -> Path:
    for rel, text in files.items():
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text(text)
    return tree


def test_a_words_module_is_comptime_statements_and_imports_and_nothing_else():
    table = mojo_words.words_table('"""Three words."""\n# a note\n' + WORDS)
    assert table == {"names": {"A": "comptime A = 1", "B": "comptime B = A + 1", "C": "comptime C: Int = 3"},
                     "reads": {"A": [], "B": ["A"], "C": []}}
    # a statement over several lines is one statement, as written; a word reads the words its expression names
    table = mojo_words.words_table("comptime T = (\n    1,\n    2,\n)\ncomptime U = T\n")
    assert table["names"]["T"] == "comptime T = (\n    1,\n    2,\n)" and table["reads"] == {"T": [], "U": ["T"]}
    # imports are statements of the names they give; a word that reads an imported name reads that statement
    table = mojo_words.words_table("from core.more import X, Y as Z\nimport core.far as far, near.by\ncomptime W = X + far.K\n")
    assert set(table["names"]) == {"X", "Z", "far", "near", "W"} and table["reads"]["W"] == ["X", "far"]
    assert table["names"]["Z"] == "from core.more import X, Y as Z"
    # a name inside a string is no name of the statement
    assert mojo_words.words_table('comptime A = 1\ncomptime S = "A"\n')["reads"]["S"] == []


def test_anything_else_is_no_words_module():
    for text in ("comptime A = 1\n\ndef f() -> Int:\n    return A\n",            # a function
                 "comptime A = 1\n\nstruct S:\n    var x: Int\n",               # a type
                 "comptime A = 1\n\n@always_inline\ndef f() -> Int:\n    return 1\n",
                 "comptime A = 1\nif True:\n    pass\n",                         # a statement of another kind, a body
                 "comptime A = 1\ncomptime A = 2\n",                             # a name stated twice
                 "from core.more import A\ncomptime A = 2\n",
                 'comptime A = """one\ntwo"""\n',                                # a string over a line end
                 "comptime A = `b`\n",                                           # a doubt of the code's reader
                 "from core.more import *\n",                                    # a star gives names this reader cannot list
                 "comptime A, B = 1, 2\n",
                 "A = 1\n"):
        assert mojo_words.words_table(text) is None, text
    assert mojo_words.words_table("") == {"names": {}, "reads": {}}               # (an empty file states nothing)


def test_the_digest_holds_the_statements_read_and_no_other():
    table = mojo_words.words_table(WORDS)
    of_a, of_b = mojo_words.words_digest(table, ["A"]), mojo_words.words_digest(table, ["B"])
    assert of_a != of_b and of_a == mojo_words.words_digest(table, ("A", "A"))

    def after(old, new):
        return mojo_words.words_table(WORDS.replace(old, new))
    # a word added, and a word nobody reads changed: neither digest moves
    assert mojo_words.words_digest(mojo_words.words_table(WORDS + "comptime D = 4\n"), ["A"]) == of_a
    assert mojo_words.words_digest(after("C: Int = 3", "C: Int = 30"), ["B"]) == of_b
    # the word read, and a word it reads: the digest moves
    assert mojo_words.words_digest(after("A = 1", "A = 10"), ["A"]) != of_a
    assert mojo_words.words_digest(after("A = 1", "A = 10"), ["B"]) != of_b      # B reads A
    assert mojo_words.words_digest(after("A + 1", "A + 2"), ["B"]) != of_b
    assert mojo_words.words_digest(after("A + 1", "A + 2"), ["A"]) == of_a       # A does not read B
    # a comment and a blank line are no statement's; a name the module does not state has no digest
    assert mojo_words.words_digest(mojo_words.words_table("# first\n\n" + WORDS.replace("# one more", "# two")), ["B"]) == of_b
    assert mojo_words.words_digest(table, ["A", "Z"]) is None
    # and no digest of this form is a whole file's (tools/ops/mojo_code.py's form word is another)
    import mojo_code
    assert mojo_words.WORDS_FORM not in (mojo_code.CODE_FORM, mojo_code.RAW_FORM)


USERS = {
    "core/words.mojo": WORDS,
    "one/a.mojo": "from core.words import A\n\ndef fa() -> Int:\n    return A\n",
    "two/b.mojo": "def fb() -> Int:\n    from core.words import (\n        B,\n    )\n    return B\n",   # in a function
    "three/c.mojo": "import core.words\n\ndef fc() -> Int:\n    return core.words.C\n",
    "four/d.mojo": "from core import words\n\ndef fd() -> Int:\n    return words.C\n",
    "five/e.mojo": "from core import *\n",
    "seven/g.mojo": "from core.words import Z\n",
}
HELD = {"one": ["core/words.mojo", "one/a.mojo"], "two": ["core/words.mojo", "two/b.mojo"],
        "three": ["core/words.mojo", "three/c.mojo"], "four": ["core/words.mojo", "four/d.mojo"],
        "five": ["core/words.mojo", "five/e.mojo"], "seven": ["core/words.mojo", "seven/g.mojo"],
        "both": ["core/words.mojo", "one/a.mojo", "three/c.mojo"], "alone": ["core/words.mojo"]}


def test_a_library_reads_a_words_module_by_the_names_its_files_import(tmp_path):
    tree = _write(tmp_path, USERS)
    got = mojo_words.project(tree, HELD, 1)
    assert set(got) == set(HELD)
    assert set(got["one"]) == set(got["two"]) == {"core/words.mojo"} and got["one"] != got["two"]
    table = mojo_words.words_table(WORDS)
    assert got["one"]["core/words.mojo"] == mojo_words.words_digest(table, ["A"])
    assert got["two"]["core/words.mojo"] == mojo_words.words_digest(table, ["B"])
    # the whole file where a file reaches the module another way (as a module, as a package's name, by a star), where
    # one file of the library does while another imports a name, where a name is asked that it does not state, and
    # where no file of the library imports a name of it (a root)
    assert got["three"] == got["four"] == got["five"] == got["seven"] == got["both"] == got["alone"] == {}

    def edited(text):
        (tree / "core/words.mojo").write_text(text)
        return mojo_words.project(tree, HELD, 1)
    # a word added, a word nobody of `one` or `two` reads changed: nothing moves
    assert edited(WORDS + "comptime D = 4\n") == got
    assert edited(WORDS.replace("C: Int = 3", "C: Int = 30")) == got
    # B changed: the library that reads B; A changed: both (B reads A)
    now = edited(WORDS.replace("A + 1", "A + 2"))
    assert now["one"] == got["one"] and now["two"] != got["two"]
    now = edited(WORDS.replace("A = 1", "A = 10"))
    assert now["one"] != got["one"] and now["two"] != got["two"]
    # a function stated in it: no words module any more, every library keys the whole file
    assert edited(WORDS + "\ndef f() -> Int:\n    return A\n") == {name: {} for name in HELD}


def test_a_name_handed_on_by_a_words_module_is_read_where_it_is_stated(tmp_path):
    tree = _write(tmp_path, {"core/words.mojo": WORDS, "core/facade.mojo": "from core.words import A, C\n",
                             "six/f.mojo": "from core.facade import A\n\ndef ff() -> Int:\n    return A\n"})
    held = {"six": ["core/words.mojo", "core/facade.mojo", "six/f.mojo"]}
    got = mojo_words.project(tree, held, 1)["six"]
    assert set(got) == {"core/words.mojo", "core/facade.mojo"}
    # the facade's digest is the statement A comes through; the module A is stated in is read for every name the
    # facade imports of it (A and C), never fewer than the name that is used
    assert got["core/words.mojo"] == mojo_words.words_digest(mojo_words.words_table(WORDS), ["A", "C"])

    def edited(text):
        (tree / "core/words.mojo").write_text(text)
        return mojo_words.project(tree, held, 1)["six"]
    assert edited(WORDS.replace("A + 1", "A + 2")) == got                                  # B: nobody reads it
    now = edited(WORDS.replace("A = 1", "A = 10"))
    assert now["core/words.mojo"] != got["core/words.mojo"] and now["core/facade.mojo"] == got["core/facade.mojo"]
    (tree / "core/words.mojo").write_text(WORDS)
    (tree / "core/facade.mojo").write_text("from core.other import A, C\n")                # A from another module
    (tree / "core/other.mojo").write_text("comptime A = 1\ncomptime C = 3\n")
    assert mojo_words.project(tree, held, 1)["six"]["core/facade.mojo"] != got["core/facade.mojo"]


def test_a_package_initializer_and_a_file_that_is_not_mojo_are_never_words(tmp_path):
    tree = _write(tmp_path, {"core/__init__.mojo": "comptime A = 1\n", "core/words.txt": "comptime A = 1\n",
                             "one/a.mojo": "from core import A\n"})
    assert mojo_words.project(tree, {"one": ["core/__init__.mojo", "core/words.txt", "one/a.mojo"]}, 1) == {"one": {}}


def test_the_pool_gives_the_answer_of_one_process(tmp_path):
    # more files than POOL_FROM, two workers: the same rows as read here (the words are sent to each worker once)
    files = dict(USERS)
    files.update({"many/m%03d.mojo" % k: "from core.words import %s\n" % "ABC"[k % 3]
                  for k in range(mojo_words.POOL_FROM + 8)})
    tree = _write(tmp_path, files)
    held = {"many": ["core/words.mojo"] + sorted(f for f in files if f.startswith("many/")),
            "one": HELD["one"], "three": HELD["three"]}
    here, pooled = mojo_words.project(tree, held, 1), mojo_words.project(tree, held, 2)
    assert here == pooled and here["three"] == {}
    assert here["many"]["core/words.mojo"] == mojo_words.words_digest(mojo_words.words_table(WORDS), ["A", "B", "C"])


def test_the_demonstrations_topic_is_a_words_module_and_the_front_reads_one_word_of_it():
    # tools/ops/untangle_demo.py HEALTH `abi_word` appends a word to this file: it must be one this key reads by name,
    # and the three files of the front that import it must take names (else the front's key holds the whole file)
    src = ROOT / "src"
    rel = "core/abi/abi_series.mojo"
    text = (src / rel).read_text()
    table = mojo_words.words_table(text)
    assert table is not None
    assert {"MEMBER_SERIES_MAJOR", "MEMBER_FIT_CHECKED", "MEMBER_PREDICT_SPAN"} <= set(table["names"])
    more = mojo_words.words_table(text + "\ncomptime MEMBER_UNTANGLE_DEMO = 1\n")
    assert more is not None and "MEMBER_UNTANGLE_DEMO" in more["names"]
    assert mojo_words.words_digest(more, ["MEMBER_SERIES_MAJOR"]) == mojo_words.words_digest(table, ["MEMBER_SERIES_MAJOR"])
    mojo_words._init_uses([rel])
    for importer in ("capi/mojolearn_core_capi.mojo", "core/member_host_params.mojo", "core/member_meta_archive.mojo"):
        _rel, uses = mojo_words._file_uses((importer, str(src)))
        assert uses == ({rel: ["MEMBER_SERIES_MAJOR"]}, []), importer
