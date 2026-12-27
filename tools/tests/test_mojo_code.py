# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/ops/mojo_code.py (lane w968): the code of a Mojo file is its text without comments, blank
lines, trailing white space and docstrings; every string literal stays byte for byte; any doubt is the whole file.

Each expected text is written out by hand. The second half holds the cases that made the reader of 2026-12-10 wrong
(tools/ops/capi_split.py, the note above `_pin_bytes`) and one case per doubt.

    python3 -m pytest -q tools/tests/test_mojo_code.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mojo_code as mc  # noqa: E402


def same(a: str, b: str) -> bool:
    return mc.code_digest("core/x.mojo", a.encode()) == mc.code_digest("core/x.mojo", b.encode())


# ---- what is left out

def test_comments_blank_lines_and_trailing_space_are_left_out():
    source = ("# a note\n"
              "from core.a import b  # why\n"
              "\n"
              "   \n"
              "def f(x: Int) -> Int:   \n"
              "    # inside\n"
              "    return x + 1\t\n")
    assert mc.code_text(source) == "from core.a import b\ndef f(x: Int) -> Int:\n    return x + 1"


def test_a_docstring_of_a_module_a_def_a_struct_and_a_trait_is_left_out():
    source = ('"""The module."""\n'
              "struct A:\n"
              '    """The struct,\n'
              "    on two lines.  # not a comment\n"
              '    """\n'
              "    var n: Int\n"
              "\n"
              "    def get(\n"
              "        self,\n"
              "    ) -> Int:\n"
              "        r'''raw doc'''\n"
              "        return self.n\n"
              "trait T:\n"
              '    "one line"\n'
              "    def f(self): ...\n")
    assert mc.code_text(source) == ("struct A:\n"
                                    "    var n: Int\n"
                                    "    def get(\n"
                                    "        self,\n"
                                    "    ) -> Int:\n"
                                    "        return self.n\n"
                                    "trait T:\n"
                                    "    def f(self): ...")


def test_a_comment_or_docstring_edit_keeps_the_digest_and_a_code_edit_moves_it():
    base = 'def f():\n    """What it does."""\n    return 1  # one\n'
    assert same(base, 'def f():\n    """What it does, said better."""\n\n    # a new note\n    return 1\n')
    assert same(base, "def f():\n    return 1\n")
    assert not same(base, 'def f():\n    """What it does."""\n    return 2  # one\n')
    assert not same(base, 'def f():\n    """What it does."""\n    return  1\n')  # white space inside a line is kept
    assert not same(base, 'def f():\n  """What it does."""\n  return 1\n')  # the indentation is code


# ---- what is code

def test_a_string_literal_is_kept_byte_for_byte():
    source = ('comptime ORACLE = """line one  \n'
              "# a data line, not a comment\n"
              "\n"
              'last"""  # the fixture\n'
              "var s = 'a # b'   \n")
    assert mc.code_text(source) == ('comptime ORACLE = """line one  \n'
                                    "# a data line, not a comment\n"
                                    "\n"
                                    'last"""\n'
                                    "var s = 'a # b'")
    assert not same(source, source.replace("# a data line", "# another data line"))
    assert not same(source, source.replace("line one  \n", "line one\n"))
    assert not same(source, source.replace("a # b", "a # c"))


def test_a_string_that_is_no_docstring_is_code():
    # not first in its body; under an `if`; a bytes literal; a string with other tokens on its line
    for source, changed in (
            ('def f():\n    var x = 1\n    """kept"""\n', 'def f():\n    var x = 1\n    """other"""\n'),
            ('def f():\n    if True:\n        """kept"""\n', 'def f():\n    if True:\n        """other"""\n'),
            ('def f():\n    b"kept"\n', 'def f():\n    b"other"\n'),
            ('def f():\n    "kept".byte_length()\n', 'def f():\n    "other".byte_length()\n'),
            ('var x = 1\n"""kept"""\n', 'var x = 1\n"""other"""\n'),
            ('def f(): return 1\n"""kept"""\n', 'def f(): return 1\n"""other"""\n'),
            ('def f():\n    return 1\n"""kept"""\n', 'def f():\n    return 1\n"""other"""\n'),
            ('var table = [\n    "kept",\n]\n', 'var table = [\n    "other",\n]\n')):
        assert mc.code_text(source) is not None and "kept" in mc.code_text(source), source
        assert not same(source, changed), source


def test_only_the_first_statement_of_a_body_is_a_docstring():
    source = 'def f():\n    """doc"""\n    """second"""\n'
    assert mc.code_text(source) == 'def f():\n    """second"""'


def test_the_shipped_packages_docstrings_stay_in_the_digest():
    a, b = b'def f():\n    """One."""\n    return 1\n', b'def f():\n    """Two."""\n    return 1\n'
    assert mc.code_digest("core/x.mojo", a) == mc.code_digest("core/x.mojo", b)
    assert mc.code_digest("mojo_api/x.mojo", a) != mc.code_digest("mojo_api/x.mojo", b)
    assert mc.code_digest("mojo_api/x.mojo", a) == mc.code_digest("mojo_api/x.mojo", a + b"# a note\n")


# ---- the cases a quote counter gets wrong

def test_quotes_of_the_other_kind_inside_a_string_do_not_open_one():
    # src/nlme/hd.mojo:184 and checks/native_tests/pretokenize_gpu_identity.mojo:29 by their shape
    source = ('def f():\n'
              '    """the third derivative phi\'\'\' of the link"""\n'
              "    var s = \"three ''' quotes\"\n"
              '    var t = """\n'
              "# data after them\n"
              '"""\n'
              "    return s  # a comment after them\n")
    text = mc.code_text(source)
    assert text == ("def f():\n"
                    "    var s = \"three ''' quotes\"\n"
                    '    var t = """\n'
                    "# data after them\n"
                    '"""\n'
                    "    return s")
    assert not same(source, source.replace("# data after them", "# data changed"))
    assert same(source, source.replace("# a comment after them", "# a comment changed"))


def test_an_escaped_quote_does_not_end_a_string():
    source = 'var s = "a \\" # still the string"  # the comment\nvar t = \'\\\\\'  # one backslash\n'
    assert mc.code_text(source) == 'var s = "a \\" # still the string"\nvar t = \'\\\\\''
    assert not same(source, source.replace("# still the string", "# changed"))


def test_adjacent_and_prefixed_strings():
    source = 'var s = r"a\\d#" "b#"  # c\nvar t = b"#" + rb\'#\' + u"#"\n'
    assert mc.code_text(source) == 'var s = r"a\\d#" "b#"\nvar t = b"#" + rb\'#\' + u"#"'


def test_a_backslash_continuation_keeps_its_next_line():
    assert mc.code_text("var x = 1 + \\\n    2\n") == "var x = 1 + \\\n    2"
    # the blank line after a continuation ends the statement: it is not removed
    assert not same("var x = 1 + \\\n\n2\n", "var x = 1 + \\\n2\n")
    # a backslash with a space or a comment after it continues nothing: it is not read as one that does
    assert not same("var x = 1 + \\ \n", "var x = 1 + \\\n")
    assert mc.code_text("var x = 1 + \\  # no\n") != mc.code_text("var x = 1 + \\\n")


def test_the_indentation_is_code_tabs_included():
    base = "def f(x: Int) -> Int:\n    if x > 0:\n        return 1\n    return 2\n"
    # a statement moved out of its block, and a tab for spaces, are other code
    assert not same(base, "def f(x: Int) -> Int:\n    if x > 0:\n        return 1\n        return 2\n")
    assert not same(base, "def f(x: Int) -> Int:\n    if x > 0:\n\treturn 1\n    return 2\n")
    assert mc.code_text("def f():\n\t\"\"\"doc\"\"\"\n\treturn 1\n") == "def f():\n\treturn 1"


def test_an_escaped_identifier_hides_no_code():
    # read as a comment from its `#`, the two files would have one digest
    assert not same("var `a#b` = 1\n", "var `a#b` = 2\n")
    assert mc.code_text("# `a` in a comment\nvar x = 1\n") == "var x = 1"
    assert mc.code_text('def f():\n    """`a` in a docstring."""\n    return 1\n') == "def f():\n    return 1"


def test_a_comment_a_tool_reads_is_a_comment():
    base = "def f(n: Int):\n    for i in range(n):  # driver-loop: over the layers\n        g(i)\n"
    assert same(base, "# TOMBSTONE: MOJOLEARN_X deleted\n" + base.replace("  # driver-loop: over the layers", ""))


# ---- any doubt is the whole file

def test_every_doubt_is_keyed_by_the_raw_bytes():
    doubts = {
        "a NUL": "var x = 1\0\n",
        "a lone carriage return": "var x = 1  # note\rvar y = 2\n",
        "a form feed": "var x = 1\n\x0c\nvar y = 2\n",
        "a template string": 'var s = t"{d["k"]} # x"\n',
        "a format string": 'var s = f"{x}"\n',
        "letters before a quote": 'var s = xyz"a"\n',
        "a digit before a quote": 'var s = 1"a"\n',
        "a string open at its line's end": 'var s = "abc\nvar t = 1\n',
        "a string open at the file's end": 'var s = """abc\n',
        "a backslash at the file's end": 'var s = "abc\\',
        "a raw string with a backslash before a quote": 'var s = r"a\\"  # c\n',
        "an open bracket": "var s = [1,\n",
        "a closing bracket too many": "var s = 1)\n",
        "a continued last line": "var s = 1 + \\",
        "a caller's place": "def f():\n    debug_assert(True, 'x')\n",
        "a source location": "def f():\n    return __source_location()\n",
        "a call location by its public name": "def f():\n    return call_location()\n",
        "a backtick": "var `a#b` = 1\n",
        "a backtick with a quote in it": "var `a\"b` = 1  # c\nvar s = \"x\"\n",
    }
    for why, source in doubts.items():
        assert mc.code_text(source) is None, why
        # raw: a comment edit moves the digest, as before this reader
        assert not same(source, source + "# a note\n"), why
    assert mc.code_digest("core/x.mojo", b"\xff\xfe") != mc.code_digest("core/x.mojo", b"\xff\xfe# n\n")
    assert mc.code_digest("data/x.txt", b"a # b\n") != mc.code_digest("data/x.txt", b"a\n")  # not a .mojo file


def test_a_raw_digest_and_a_code_digest_are_never_one():
    # the same bytes read both ways: the form word is in the digest
    import hashlib
    data = b"var x = 1"
    assert mc.code_digest("core/x.mojo", data) != mc.code_digest("core/x.txt", data)
    assert mc.code_digest("core/x.mojo", data) != hashlib.sha256(data).hexdigest()


def test_the_trees_own_hub_files_are_read_as_code():
    # over the checkout's own sources (read only): most files are read without doubt (else the code key gains
    # nothing: the count says so), and a comment appended to one that is moves no digest
    files = sorted((ROOT / "src" / "core").glob("member_*.mojo"))
    assert files
    doubted = []
    for path in files:
        data = path.read_bytes()
        if mc.code_text(data.decode("utf-8")) is None:
            doubted.append(path.name)
            continue
        rel = "core/" + path.name
        assert mc.code_digest(rel, data) == mc.code_digest(rel, data + b"\n# a note\n"), path
        assert mc.code_digest(rel, data) != mc.code_digest(rel, data + b"\nvar _added_by_the_test = 1\n"), path
    assert len(doubted) * 4 <= len(files), doubted
