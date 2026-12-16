# SPDX-License-Identifier: Apache-2.0
"""tools/ops/fast_only_lint.py: every import of a file marked fast-only is in a branch no identical build takes, in
another marked file, or in a check program; anything else is refused with its file and line. Small trees given as
{path: text}; nothing is compiled."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ops"))
import fast_only_lint as fl  # noqa: E402

SPDX = "# SPDX-License-Identifier: Apache-2.0\n"
MARK = SPDX + fl.MARKER + "\n"

NUMERICS = SPDX + '''from core.package_profile import identical_mode_enabled


def _checked_numeric_mode() -> Int:
    comptime if identical_mode_enabled():
        return NUMERIC_IDENTICAL
    return NUMERIC_FAST


comptime GLOBAL_NUMERIC_MODE = _checked_numeric_mode()
comptime NUMERIC_FAST = 0
comptime NUMERIC_IDENTICAL = 1
'''
PROFILE = SPDX + '''from std.sys.compile import is_defined


def identical_mode_enabled() -> Bool:
    comptime assert not MODE_FAST_ROWS, "a note"
    return is_defined["MOJOLEARN_NUMERIC_IDENTICAL"]()
'''
POLICY = SPDX + '''from core.package_profile import identical_mode_enabled


def _policy_build() -> Int:
    comptime if identical_mode_enabled():
        comptime if is_defined["MOJOLEARN_MODE_FAST_ROWS"]():
            return POLICY_BUILD_FAST_ROWS
        return POLICY_BUILD_IDENTICAL
    return POLICY_BUILD_LEGACY_FAST


comptime POLICY_BUILD = _policy_build()
comptime FAST_BUILD = POLICY_BUILD != POLICY_BUILD_IDENTICAL
'''
FAST_BODY = MARK + "def go_fast(x: Int) -> Int:\n    return x\n"
GATE = SPDX + '''from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
)

comptime PKG_FAST = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU and not is_defined["MOJOLEARN_PKG_FAST_OFF"]()
) or CF_PKG
comptime PKG_OPEN = TARGET_HAS_APPLE_GPU
'''
#: the test's own rows beside the real base rows: a derived switch and one that is not False in an identical build
TABLE = [r for r in fl.CONDITIONS if r["facts"]] + fl._derived("PKG_FAST PKG_OPEN", "pkg/gate.mojo") \
    + fl._derived("CF_*", "pkg/nvamd.mojo")
NVAMD = SPDX + '''from checks.mode_policy import FAST_BUILD

comptime CF_ALL = FAST_BUILD and (TARGET_HAS_NVIDIA_GPU or TARGET_HAS_AMD_GPU)
comptime CF_PKG = CF_ALL and not is_defined["MOJOLEARN_CF_PKG_OFF"]()
'''


def tree(**more):
    files = {
        "src/checks/numerics.mojo": NUMERICS,
        "src/core/package_profile.mojo": PROFILE,
        "src/checks/mode_policy.mojo": POLICY,
        "src/pkg/gate.mojo": GATE.replace("from checks.numerics import (", "from pkg.nvamd import CF_PKG\nfrom checks.numerics import ("),
        "src/pkg/nvamd.mojo": NVAMD,
        "src/pkg/mod_fast.mojo": FAST_BODY,
    }
    files.update(more)
    return files


def refusals(files, staged=False):
    refuse, _notes, _marked, _read = fl.lint_files(files, staged=staged, table=TABLE)
    return refuse


def user(body, imports="from pkg.gate import PKG_FAST, PKG_OPEN\nfrom checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL\n"):
    return SPDX + imports + body


# ---------------------------------------------------------------- the marker

def test_the_marker_is_the_first_line_after_the_spdx_line_or_line_one_without_one():
    assert fl.marker_state(MARK + "x = 1\n") == ("marked", 2)
    assert fl.marker_state(fl.MARKER + "\ndef f():\n    pass\n") == ("marked", 1)
    assert fl.marker_state(SPDX + "x = 1\n") == ("none", 0)
    assert fl.is_marked(FAST_BODY)


def test_a_marker_at_another_line_or_with_another_text_is_misplaced_and_the_file_is_not_marked():
    late = SPDX + "# a note\n" + fl.MARKER + "\n"
    assert fl.marker_state(late) == ("misplaced", 3)
    other = SPDX + "# fast-only: this file\n"
    assert fl.marker_state(other) == ("misplaced", 2)
    assert not fl.is_marked(late) and not fl.is_marked(other)
    got = refusals(tree(**{"src/pkg/late_fast.mojo": late}))
    assert [(r[0], r[1]) for r in got] == [("src/pkg/late_fast.mojo", 3)]


# ---------------------------------------------------------------- reading

def test_logical_lines_join_brackets_and_drop_comments_and_docstrings():
    text = 'def f(a: Int,\n      b: Int) -> Int:  # note\n    """doc\n    from pkg.mod_fast import x\n    """\n    return (a +\n            b)\n'
    assert fl.logical_lines(text) == [(1, 0, "def f(a: Int, b: Int) -> Int:"), (6, 4, "return (a + b)")]


def test_imports_are_read_at_any_indentation_and_over_several_lines():
    text = "from a.b import (\n    c,\n    d as e,\n)\ndef f():\n    comptime if X:\n        from .g import h\n    import i.j, k\n"
    got = [(line, indent, module, names) for _at, line, indent, module, names in fl.imports_of(fl.logical_lines(text))]
    assert got == [(1, 0, "a.b", ["c", "d"]), (7, 8, ".g", ["h"]), (8, 4, "i.j", []), (8, 4, "k", [])]


def test_the_condition_logic_is_three_valued():
    value = {"A": fl.F, "B": fl.T}
    ev = lambda text: fl.evaluate(text, lambda atom: value.get(atom, fl.U))  # noqa: E731
    assert ev("A") == fl.F and ev("not A") == fl.T and ev("X") == fl.U
    assert ev("A and X") == fl.F and ev("X and A") == fl.F and ev("B and X") == fl.U
    assert ev("A or X") == fl.U and ev("B or X") == fl.T and ev("A or A") == fl.F
    assert ev("(A and X) or A") == fl.F and ev("(X or B) and not A") == fl.T
    assert ev('A and not is_defined["Q_OFF"]()') == fl.F
    assert ev("f(A or B) and B") == fl.U       # a call's parentheses belong to its atom
    assert ev("(A") == fl.U and ev("") == fl.U


def test_a_conditional_expression_binds_looser_than_and_and_or():
    value = {"A": fl.F, "B": fl.T}
    ev = lambda text: fl.evaluate(text, lambda atom: value.get(atom, fl.U))  # noqa: E731
    # it was read as `A and (...)`: False from its first word, whatever the other branch is
    assert ev("A and X if X else B") == fl.U and ev("B if X else X and A") == fl.U
    assert ev("A and X if B else B") == fl.F and ev("A if A else B") == fl.T
    assert ev("A if X else A") == fl.F and ev("(A if X else B) and A") == fl.F
    assert ev("A if X") == fl.U


# ---------------------------------------------------------------- accepted imports

def test_a_function_local_import_under_a_proven_condition_is_accepted():
    body = "def run(x: Int) -> Int:\n    comptime if PKG_FAST:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    assert refusals(tree(**{"src/pkg/user.mojo": user(body)})) == []


def test_a_compound_condition_is_accepted_from_its_atoms():
    body = ("def run(x: Int, metric: Int) -> Int:\n"
            "    comptime if (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_PKG:\n"
            "        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n")
    imports = "from pkg.nvamd import CF_PKG\nfrom checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST\n"
    assert refusals(tree(**{"src/pkg/user.mojo": user(body, imports)})) == []


def test_the_else_of_an_identical_condition_and_an_elif_are_accepted():
    body = ("def run(x: Int) -> Int:\n    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:\n        return x\n    else:\n"
            "        from pkg.mod_fast import go_fast\n        return go_fast(x)\n")
    assert refusals(tree(**{"src/pkg/user.mojo": user(body)})) == []
    body = ("def run(x: Int) -> Int:\n    comptime if PKG_OPEN:\n        return x\n    comptime elif PKG_FAST:\n"
            "        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n")
    assert refusals(tree(**{"src/pkg/user.mojo": user(body)})) == []


def test_an_arm_function_and_a_method_hold_the_import_directly_under_their_own_comptime_if():
    body = ("@always_inline\ndef _go_fast_arm(x: Int) -> Int:\n"
            '    """The arm: the import sits directly under this function\'s `comptime if PKG_FAST`."""\n'
            "    comptime if PKG_FAST:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n\n\n"
            "def run(n: Int) -> Int:\n    var s = 0\n    for i in range(n):\n        if i > 2:\n            s += _go_fast_arm(i)\n    return s\n\n\n"
            "struct Holder:\n    def go(self, x: Int) -> Int:\n        comptime if PKG_FAST:\n            from pkg.mod_fast import go_fast\n"
            "            return go_fast(x)\n        return x\n")
    assert refusals(tree(**{"src/pkg/user.mojo": user(body)})) == []


def test_a_marked_file_imports_a_marked_file_at_module_level():
    second = MARK + "from pkg.mod_fast import go_fast\n\n\ndef twice(x: Int) -> Int:\n    return go_fast(go_fast(x))\n"
    assert refusals(tree(**{"src/pkg/more_fast.mojo": second})) == []


def test_a_check_program_imports_a_marked_file_at_module_level_and_needs_no_marker():
    check = SPDX + "from pkg.mod_fast import go_fast\n\n\ndef main():\n    print(go_fast(1))\n"
    files = tree(**{"src/checks/native_tests/mod_fast_check.mojo": check, "src/pkg/checks/mod_fast_check.mojo": check,
                    "tests/native/mod_fast_check.mojo": check})
    assert refusals(files) == []
    assert fl.is_check_program("src/checks/x.mojo") and fl.is_check_program("src/a/checks/b/c.mojo")
    assert fl.is_check_program("tests/native/x.mojo") and not fl.is_check_program("src/pkg/checks.mojo")
    # in a staged tree every file is compiled into a shipped library: the same import is refused there
    staged = {k[4:]: v for k, v in files.items() if k.startswith("src/")}
    assert sorted(r[0] for r in refusals(staged, staged=True)) == ["checks/native_tests/mod_fast_check.mojo",
                                                                  "pkg/checks/mod_fast_check.mojo"]


# ---------------------------------------------------------------- refused imports

def _one(files):
    got = refusals(files)
    assert len(got) == 1, got
    return got[0]


def test_a_module_level_import_by_an_unmarked_file_is_refused_with_its_line():
    body = SPDX + "from pkg.gate import PKG_FAST\nfrom pkg.mod_fast import go_fast\n"
    rel, line, text = _one(tree(**{"src/pkg/user.mojo": body}))
    assert (rel, line) == ("src/pkg/user.mojo", 3) and "module level" in text
    # also `from pkg import mod_fast` and `import pkg.mod_fast`
    assert _one(tree(**{"src/pkg/user.mojo": SPDX + "from pkg import mod_fast\n"}))[1] == 2
    assert _one(tree(**{"src/pkg/user.mojo": SPDX + "import pkg.mod_fast\n"}))[1] == 2
    assert _one(tree(**{"src/pkg/user.mojo": SPDX + "from .mod_fast import go_fast\n"}))[1] == 2


def test_an_import_under_a_condition_with_no_row_is_refused_and_names_the_condition():
    body = "def run(x: Int) -> Int:\n    comptime if SOME_SWITCH:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    rel, line, text = _one(tree(**{"src/pkg/user.mojo": user(body)}))
    assert line == 6 and "`SOME_SWITCH` has no row in the table" in text


def test_a_condition_that_is_not_false_in_an_identical_build_is_refused():
    # PKG_OPEN has a row, and its definition (TARGET_HAS_APPLE_GPU) does not evaluate False: the proof does not hold
    body = "def run(x: Int) -> Int:\n    comptime if PKG_OPEN:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    text = _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]
    assert "PKG_OPEN" in text and "is not shown False" in text
    # the taken side of a fast condition: `not PKG_FAST` is True in an identical build
    body = "def run(x: Int) -> Int:\n    comptime if not PKG_FAST:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    assert "not shown False" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]
    # the identical arm itself
    body = "def run(x: Int) -> Int:\n    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    assert "not shown False" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]


def test_a_same_named_constant_from_another_file_proves_nothing():
    other = SPDX + "comptime PKG_FAST = True\n"
    body = "def run(x: Int) -> Int:\n    comptime if PKG_FAST:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    files = tree(**{"src/pkg/other.mojo": other, "src/pkg/user.mojo": user(body, "from pkg.other import PKG_FAST\n")})
    assert "is not taken from pkg/gate.mojo" in _one(files)[2]
    # a module that passes the row's name on is followed
    files = tree(**{"src/pkg/pass_on.mojo": SPDX + "from pkg.gate import PKG_FAST\n",
                    "src/pkg/user.mojo": user(body, "from pkg.pass_on import PKG_FAST\n")})
    assert refusals(files) == []


def test_a_base_row_whose_source_line_changed_is_refused():
    body = "def run(x: Int) -> Int:\n    comptime if FAST_BUILD:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    files = tree(**{"src/pkg/user.mojo": user(body, "from checks.mode_policy import FAST_BUILD\n")})
    assert refusals(files) == []
    files["src/checks/mode_policy.mojo"] = POLICY.replace("!= POLICY_BUILD_IDENTICAL", "!= POLICY_BUILD_LEGACY_FAST")
    assert "the proof of its row does not hold" in _one(files)[2]


def test_an_import_nested_deeper_than_the_comptime_if_or_outside_a_function_is_refused():
    body = ("def run(n: Int) -> Int:\n    var s = 0\n    for i in range(n):\n        comptime if PKG_FAST:\n"
            "            from pkg.mod_fast import go_fast\n            s += go_fast(i)\n    return s\n")
    assert "not a `comptime if` branch" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]
    body = ("def run(x: Int, on: Bool) -> Int:\n    comptime if PKG_FAST:\n        if on:\n"
            "            from pkg.mod_fast import go_fast\n            return go_fast(x)\n    return x\n")
    assert "not a `comptime if` branch" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]
    body = "def run(x: Int) -> Int:\n    from pkg.mod_fast import go_fast\n    return go_fast(x)\n"
    assert "under no `comptime if`" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]
    body = "comptime if PKG_FAST:\n    from pkg.mod_fast import go_fast\n"
    assert "outside a function" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]
    # the else of a run-time if is not a comptime chain
    body = ("def run(x: Int, on: Bool) -> Int:\n    if on:\n        return x\n    else:\n"
            "        from pkg.mod_fast import go_fast\n        return go_fast(x)\n")
    assert "not a `comptime if` branch" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]


def test_a_plain_elif_and_else_continue_a_comptime_if_and_a_run_time_chain_does_not():
    # the form the sources use: Mojo continues a `comptime if` with `elif` and `else`
    body = ("def run[OP: Int](x: Int) -> Int:\n    comptime if OP == 1:\n        return x\n"
            "    elif OP == 2 and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:\n"
            "        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    elif PKG_FAST:\n"
            "        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    else:\n        return x\n")
    assert refusals(tree(**{"src/pkg/user.mojo": user(body)})) == []
    live = body.replace("OP == 2 and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL", "OP == 2")
    assert "`OP == 2`" in _one(tree(**{"src/pkg/user.mojo": user(live)}))[2]
    run_time = body.replace("comptime if OP == 1", "if OP == 1").replace("    elif PKG_FAST:\n        from pkg.mod_fast import go_fast\n", "    elif PKG_FAST:\n")
    assert "not a `comptime if` branch" in _one(tree(**{"src/pkg/user.mojo": user(run_time)}))[2]


def test_a_condition_word_the_function_binds_itself_proves_nothing():
    body = "def run[PKG_FAST: Bool](x: Int) -> Int:\n    comptime if PKG_FAST:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    assert "the function binds PKG_FAST itself" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]
    body = "def run(x: Int) -> Int:\n    comptime PKG_FAST = True\n    comptime if PKG_FAST:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    assert "the function binds PKG_FAST itself" in _one(tree(**{"src/pkg/user.mojo": user(body)}))[2]


def test_an_import_on_one_line_after_a_colon_is_refused():
    body = "def run(x: Int) -> Int:\n    comptime if PKG_FAST: from pkg.mod_fast import go_fast\n    return x\n"
    rel, line, text = _one(tree(**{"src/pkg/user.mojo": user(body)}))
    assert (rel, line) == ("src/pkg/user.mojo", 5) and "its own line" in text


def test_a_marked_file_and_the_module_it_was_cut_from_importing_each_other_is_refused():
    parent = user("def run(x: Int) -> Int:\n    comptime if PKG_FAST:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n\n\ndef helper(x: Int) -> Int:\n    return x\n")
    cut = MARK + "from pkg.mod import helper\n\n\ndef go_fast(x: Int) -> Int:\n    return helper(x)\n"
    rel, line, text = _one(tree(**{"src/pkg/mod.mojo": parent, "src/pkg/mod_fast.mojo": cut}))
    assert (rel, line) == ("src/pkg/mod_fast.mojo", 3) and "a cycle" in text
    # importing the parent is no cycle when the parent does not import the marked file (another file does)
    files = tree(**{"src/pkg/mod.mojo": SPDX + "def helper(x: Int) -> Int:\n    return x\n", "src/pkg/mod_fast.mojo": cut,
                    "src/pkg/user.mojo": parent})
    assert refusals(files) == []


# ---------------------------------------------------------------- ways round the lint (audit of 2026-12-16)

GO = "        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"


def test_a_renamed_or_twice_bound_constant_proves_nothing():
    body = "def run(x: Int) -> Int:\n    comptime if PKG_FAST:\n" + GO
    # another constant renamed to the row's name
    files = tree(**{"src/pkg/user.mojo": user(body, "from pkg.gate import PKG_OPEN as PKG_FAST\n")})
    assert "is not taken from pkg/gate.mojo" in _one(files)[2]
    # the row's constant under another name, beside this file's own constant of the row's name
    files = tree(**{"src/pkg/user.mojo": user("comptime PKG_FAST = True\n\n\n" + body, "from pkg.gate import PKG_FAST as Q\n")})
    assert "is not taken from pkg/gate.mojo" in _one(files)[2]
    # one function imports the row's, another file's constant is bound in this one
    two = "def other() -> Bool:\n    from pkg.gate import PKG_FAST\n    return PKG_FAST\n\n\n" + body
    files = tree(**{"src/pkg/other.mojo": SPDX + "comptime PKG_FAST = True\n",
                    "src/pkg/user.mojo": user(two, "from pkg.other import PKG_FAST\n")})
    assert "is not taken from pkg/gate.mojo" in _one(files)[2]


def test_both_names_of_a_comparison_are_the_rows():
    body = "def run(x: Int) -> Int:\n    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST:\n" + GO
    files = tree(**{"src/pkg/other.mojo": SPDX + "comptime NUMERIC_FAST = 1\n",
                    "src/pkg/user.mojo": user(body, "from checks.numerics import GLOBAL_NUMERIC_MODE\nfrom pkg.other import NUMERIC_FAST\n")})
    assert "`NUMERIC_FAST` here is not taken from" in _one(files)[2]


def test_a_changed_body_of_a_mode_function_fails_every_row_on_it():
    body = "def run(x: Int) -> Int:\n    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST:\n" + GO
    files = tree(**{"src/pkg/user.mojo": user(body)})
    assert refusals(files) == []
    # every line of the old proof is still there, and an identical build can return before them
    files["src/checks/numerics.mojo"] = NUMERICS.replace(
        "    comptime if identical_mode_enabled():\n", "    comptime if SOME_DEFINE:\n        return NUMERIC_FAST\n"
        "    comptime if identical_mode_enabled():\n")
    assert files["src/checks/numerics.mojo"] != NUMERICS
    assert "the body of `def _checked_numeric_mode" in _one(files)[2]
    files["src/checks/numerics.mojo"] = NUMERICS
    files["src/core/package_profile.mojo"] = PROFILE.replace("]()\n", "]() and not OTHER\n")
    assert "the body of `def identical_mode_enabled" in _one(files)[2]


def test_names_bound_by_an_outer_function_or_a_plain_assignment_prove_nothing():
    inner = ("def outer[PKG_FAST: Bool](x: Int) -> Int:\n    def inner(x: Int) -> Int:\n        comptime if PKG_FAST:\n"
             "            from pkg.mod_fast import go_fast\n            return go_fast(x)\n        return x\n    return inner(x)\n")
    assert "the function binds PKG_FAST itself" in _one(tree(**{"src/pkg/user.mojo": user(inner)}))[2]
    loop = "def run(x: Int) -> Int:\n    PKG_FAST = True\n    comptime if PKG_FAST:\n" + GO
    assert "the function binds PKG_FAST itself" in _one(tree(**{"src/pkg/user.mojo": user(loop)}))[2]


def test_a_marked_module_used_through_its_package_is_refused():
    for imports, use in (("import pkg\n", "pkg.mod_fast.go_fast(x)"), ("import pkg as p\n", "p.mod_fast.go_fast(x)"),
                         ("from pkg import *\n", "mod_fast.go_fast(x)")):
        body = "def run(x: Int) -> Int:\n    return %s\n" % use
        rel, line, text = _one(tree(**{"src/pkg/user.mojo": user(body, imports)}))
        assert (rel, line) == ("src/pkg/user.mojo", 4) and "through its package" in text, imports
    # a field or a method of the module's name is no use of it
    body = "def run(ops: Ops) -> Int:\n    ops.mod_fast = 1\n    return ops.mod_fast.value\n"
    assert refusals(tree(**{"src/pkg/user.mojo": user(body, "import pkg\n")})) == []


def test_an_import_line_the_lint_cannot_read_is_refused():
    body = SPDX + "from pkg.`mod_fast` import go_fast\n"
    assert "cannot read" in _one(tree(**{"src/pkg/user.mojo": body}))[2]


def test_a_marked_initializer_and_an_export_in_a_marked_file_are_refused():
    got = _one(tree(**{"src/pkg/__init__.mojo": MARK}))
    assert got[0] == "src/pkg/__init__.mojo" and "every import of a module of the package" in got[2]
    got = _one(tree(**{"src/pkg/out_fast.mojo": MARK + '@export("name")\ndef name() -> Int:\n    return 1\n'}))
    assert got[:2] == ("src/pkg/out_fast.mojo", 3) and "`@export`" in got[2]


def test_an_import_after_a_quoted_docstring_mark_is_still_read():
    for before in ('"""A note that quotes \\""" once."""\n', "x = 1  # the mark \"\"\" in a comment\n"):
        got = _one(tree(**{"src/pkg/user.mojo": SPDX + before + "from pkg.mod_fast import go_fast\n"}))
        assert got[1] == 3, before


def test_a_package_initializer_that_passes_a_marked_name_on_is_refused():
    got = _one(tree(**{"src/pkg/__init__.mojo": SPDX + "from .mod_fast import (\n    go_fast as go,\n)\n"}))
    assert got[:2] == ("src/pkg/__init__.mojo", 2) and "module level" in got[2]


def test_a_staged_file_that_cannot_be_read_leaves_nothing_out(tmp_path):
    good = "def run(x: Int) -> Int:\n    comptime if FAST_BUILD:\n" + GO
    _write(tmp_path, _staged_real_table(good))
    (tmp_path / "pkg/broken.mojo").symlink_to(tmp_path / "pkg/absent.mojo")
    skip, problems = fl.key_skip(tmp_path)
    assert skip == frozenset() and "could not be read" in problems[0]


def test_a_file_that_loses_its_marker_is_back_in_the_key(tmp_path):
    good = "def run(x: Int) -> Int:\n    comptime if FAST_BUILD:\n" + GO
    _write(tmp_path, _staged_real_table(good))
    assert fl.key_skip(tmp_path)[0] == frozenset({"pkg/mod_fast.mojo"})
    (tmp_path / "pkg/mod_fast.mojo").write_text(FAST_BODY.replace(fl.MARKER + "\n", ""))
    assert fl.key_skip(tmp_path) == (frozenset(), [])
    (tmp_path / "pkg/mod_fast.mojo").write_text(FAST_BODY.replace(fl.MARKER, fl.MARKER + " "))
    assert fl.key_skip(tmp_path)[0] == frozenset()


# ---------------------------------------------------------------- notes, the key's question, the command

def test_an_unmarked_fast_named_file_is_a_note_only():
    files = tree(**{"src/pkg/fast_shared.mojo": SPDX + "def both() -> Int:\n    return 1\n",
                    "src/pkg/shared_fast.mojo": SPDX + "def both2() -> Int:\n    return 2\n"})
    refuse, notes, marked, _read = fl.lint_files(files, table=TABLE)
    assert refuse == [] and marked == ["src/pkg/mod_fast.mojo"]
    assert [n[0] for n in notes if n[0].startswith("src/")] == ["src/pkg/fast_shared.mojo", "src/pkg/shared_fast.mojo"]


def _write(root, files):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


def _staged_real_table(user_body):
    """A staged tree the real table reads: a switch that is the real FAST_BUILD row."""
    return {"checks/numerics.mojo": NUMERICS, "core/package_profile.mojo": PROFILE, "checks/mode_policy.mojo": POLICY,
            "pkg/mod_fast.mojo": FAST_BODY, "pkg/user.mojo": SPDX + "from checks.mode_policy import FAST_BUILD\n" + user_body}


def test_key_skip_gives_the_marked_files_only_when_the_staged_tree_passes(tmp_path):
    good = "def run(x: Int) -> Int:\n    comptime if FAST_BUILD:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    _write(tmp_path / "a", _staged_real_table(good))
    skip, problems = fl.key_skip(tmp_path / "a")
    assert skip == frozenset({"pkg/mod_fast.mojo"}) and problems == []
    # one live import anywhere in the tree: nothing is left out of any key
    bad = "from pkg.mod_fast import go_fast\n"
    _write(tmp_path / "b", _staged_real_table(bad))
    skip, problems = fl.key_skip(tmp_path / "b")
    assert skip == frozenset() and len(problems) == 1 and problems[0].startswith("pkg/user.mojo:3 ")


def test_the_command_prints_refusals_and_exits_one(tmp_path, capsys):
    good = "def run(x: Int) -> Int:\n    comptime if FAST_BUILD:\n        from pkg.mod_fast import go_fast\n        return go_fast(x)\n    return x\n"
    _write(tmp_path / "a", _staged_real_table(good))
    assert fl.main(["--staged", str(tmp_path / "a")]) == 0
    assert "1 marked, 1 imports of marked files read, 0 refused" in capsys.readouterr().out
    _write(tmp_path / "b", _staged_real_table("from pkg.mod_fast import go_fast\n"))
    assert fl.main(["--staged", str(tmp_path / "b")]) == 1
    out = capsys.readouterr().out
    assert out.startswith("FASTONLY REFUSE pkg/user.mojo:3 ") and "1 refused" in out
    assert fl.main(["--staged", str(tmp_path / "a"), "--conditions"]) == 0
    assert "FAST_BUILD" in capsys.readouterr().out


def test_the_real_tables_base_rows_hold_in_this_checkout():
    """The facts the base rows stand on are lines of this checkout's sources (a changed definition fails here first)."""
    files = fl.checkout_files(fl.REPO)
    lint = fl.Lint(files)
    for row in fl.CONDITIONS:
        if row["facts"]:
            assert lint.holds(row, row["name"])[0], (row["name"], lint.holds(row, row["name"])[1])
