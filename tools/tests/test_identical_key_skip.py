# SPDX-License-Identifier: Apache-2.0
"""An identical library's keys leave out the files marked fast-only, and only then: the mode and the defines say
identical and tools/ops/fast_only_lint.py passes on the staged tree (tools/ops/capi_split.py identical_key_skip). A check
program's key always holds them. Small staged trees; nothing is compiled.

    python3 -m pytest -q tools/tests/test_identical_key_skip.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools"), str(ROOT / "tools" / "ops")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import capi_split as cs  # noqa: E402
import core_reach  # noqa: E402
import fast_only_lint as fl  # noqa: E402

IDENTICAL = ["--target-cpu", "x", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1"]
SPDX = "# SPDX-License-Identifier: Apache-2.0\n"
#: one line of code appended to a file (a comment moves no library key: tools/ops/core_reach.py BY THEIR CODE)
EDIT = "\n\ncomptime moved = 1\n"
FAST = SPDX + fl.MARKER + "\nfrom pkg.only_fast_reaches import k\n\n\ndef go(x: Int) -> Int:\n    return x\n"
ROOTS = [("front", "capi/root.mojo"), ("u", "capi/unit.mojo")]
FILES = {
    "core/package_profile.mojo": SPDX + (
        "from std.sys.compile import is_defined\n\n\ndef identical_mode_enabled() -> Bool:\n"
        '    return is_defined["MOJOLEARN_NUMERIC_IDENTICAL"]()\n'),
    "checks/mode_policy.mojo": SPDX + (
        "from core.package_profile import identical_mode_enabled\n\n\n"
        "def _policy_build() -> Int:\n    comptime if identical_mode_enabled():\n"
        '        comptime if is_defined["MOJOLEARN_MODE_FAST_ROWS"]():\n            return POLICY_BUILD_FAST_ROWS\n'
        "        return POLICY_BUILD_IDENTICAL\n    return POLICY_BUILD_LEGACY_FAST\n\n\ncomptime POLICY_BUILD = _policy_build()\n"
        "comptime FAST_BUILD = POLICY_BUILD != POLICY_BUILD_IDENTICAL\n"),
    "capi/root.mojo": "from pkg.mod import run\n",
    "capi/unit.mojo": "from pkg.mod import run\n",
    "pkg/mod.mojo": SPDX + (
        "from checks.mode_policy import FAST_BUILD\n\n\ndef run(x: Int) -> Int:\n    comptime if FAST_BUILD:\n"
        "        from pkg.mod_fast import go\n        return go(x)\n    return x\n"),
    "pkg/mod_fast.mojo": FAST,
    "pkg/only_fast_reaches.mojo": SPDX + "comptime k = 1\n",
}


def write(root, files=FILES):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return Path(root).resolve()


def keys(tree, mode="identical", flags=IDENTICAL):
    """Every library key of the staged tree: the library build keys, the seam and the verify key's closure digests."""
    skip = cs.identical_key_skip(tree, mode, flags)
    facts, closures, seams = core_reach.tree_facts(tree, ROOTS, b"column", 1, skip=skip)
    assert "pkg/mod_fast.mojo" in closures["u"]     # the closures THE SEAM REACH reads hold every file
    # the verify key's digest as the tool forms it: over the walk that does not follow a skipped file's imports
    order, _missing = cs.closure(tree, "capi/unit.mojo", skip=skip)
    rels = sorted(p.relative_to(tree).as_posix() for p in order)
    return {n: v["key"] for n, v in facts.items()}, seams, cs._closure_digest(tree, "capi/unit.mojo", skip, rels)


def test_a_fast_only_edit_moves_no_identical_key_and_moves_every_fast_key(tmp_path):
    tree = write(tmp_path)
    assert cs.identical_key_skip(tree, "identical", IDENTICAL) == {"pkg/mod_fast.mojo"}
    identical, fast = keys(tree), keys(tree, "fast", [])
    (tree / "pkg/mod_fast.mojo").write_text(FAST + EDIT)
    assert keys(tree) == identical
    now = keys(tree, "fast", [])
    assert now[0]["front"] != fast[0]["front"] and now[0]["u"] != fast[0]["u"]
    assert now[1] != fast[1] and now[2] != fast[2]


def test_the_shared_file_with_the_branch_still_moves_the_identical_keys(tmp_path):
    # an identical build compiles the shared file that holds the branch: its edit moves every identical key
    tree = write(tmp_path)
    first = keys(tree)
    (tree / "pkg/mod.mojo").write_text(FILES["pkg/mod.mojo"] + EDIT)
    now = keys(tree)
    assert now[0]["front"] != first[0]["front"] and now[0]["u"] != first[0]["u"] and now[1] != first[1]
    assert now[2] != first[2]


def test_a_file_reached_only_through_a_marked_file_moves_no_identical_key(tmp_path):
    # (lane w506, 2026-12-18) the walk of an identical key does not follow a marked file's imports (capi_split.closure
    # SKIP): an identical build takes no code from the marked file, so none through it. The file moves every fast key,
    # and it moves the identical keys again as soon as an unmarked file imports it too.
    tree = write(tmp_path)
    rel = "pkg/only_fast_reaches.mojo"
    identical, fast = keys(tree), keys(tree, "fast", [])
    # (lane w1427: the file is a module of words, which a library key reads by the name its importer takes,
    # tools/ops/mojo_words.py: the edit is of that word's value; a word added beside it is the last lines' case)
    (tree / rel).write_text(FILES[rel].replace("k = 1", "k = 2"))
    assert keys(tree) == identical
    now = keys(tree, "fast", [])
    assert now[0]["front"] != fast[0]["front"] and now[0]["u"] != fast[0]["u"] and now[2] != fast[2]
    (tree / "pkg/mod.mojo").write_text("from pkg.only_fast_reaches import k\n" + FILES["pkg/mod.mojo"])
    reached = keys(tree)
    (tree / rel).write_text(FILES[rel].replace("k = 1", "k = 3"))
    after = keys(tree)
    assert after[0]["front"] != reached[0]["front"] and after[0]["u"] != reached[0]["u"] and after[2] != reached[2]
    # a word nobody reads, added to it: no library build key moves (the third reading here, over raw bytes, does)
    (tree / rel).write_text(FILES[rel].replace("k = 1", "k = 3") + EDIT)
    added = keys(tree)
    assert added[0] == after[0] and added[2] != after[2]


def test_a_condition_that_opens_in_an_identical_build_puts_the_marked_file_back(tmp_path):
    # the define list is an identical build's, and the switch's own definition changed
    tree = write(tmp_path)
    assert cs.identical_key_skip(tree, "identical", IDENTICAL)
    for rel, old, new in (("checks/mode_policy.mojo", "!= POLICY_BUILD_IDENTICAL", "!= POLICY_BUILD_LEGACY_FAST"),
                          ("checks/mode_policy.mojo", "        return POLICY_BUILD_IDENTICAL\n", "        return POLICY_BUILD_LEGACY_FAST\n"),
                          ("core/package_profile.mojo", "]()\n", "]() and False\n"),
                          ("pkg/mod.mojo", "comptime if FAST_BUILD:", "comptime if not FAST_BUILD:")):
        assert old in FILES[rel]
        (tree / rel).write_text(FILES[rel].replace(old, new))
        assert cs.identical_key_skip(tree, "identical", IDENTICAL) == frozenset(), rel
        before = keys(tree)
        (tree / "pkg/mod_fast.mojo").write_text(FAST + EDIT)
        now = keys(tree)
        assert now[0]["front"] != before[0]["front"] and now[1] != before[1] and now[2] != before[2], rel
        write(tree)


def test_a_marked_file_that_loses_its_marker_moves_the_identical_keys(tmp_path):
    tree = write(tmp_path)
    marked = keys(tree)
    plain = FAST.replace(fl.MARKER + "\n", "")
    (tree / "pkg/mod_fast.mojo").write_text(plain)
    unmarked = keys(tree)
    assert unmarked[0]["front"] != marked[0]["front"] and unmarked[1] != marked[1] and unmarked[2] != marked[2]
    # and from there every edit of it moves them
    (tree / "pkg/mod_fast.mojo").write_text(plain + EDIT)
    now = keys(tree)
    assert now[0]["front"] != unmarked[0]["front"] and now[1] != unmarked[1] and now[2] != unmarked[2]


def test_nothing_is_left_out_when_the_lint_refuses_one_import(tmp_path, capsys):
    tree = write(tmp_path, {**FILES, "pkg/live.mojo": SPDX + "from pkg.mod_fast import go\n"})
    assert cs.identical_key_skip(tree, "identical", IDENTICAL) == frozenset()
    assert "pkg/live.mojo:2 " in capsys.readouterr().err
    first = keys(tree)
    (tree / "pkg/mod_fast.mojo").write_text(FAST + EDIT)
    assert keys(tree)[0] != first[0]


@pytest.mark.parametrize("flags", [
    [], ["-D", "MOJOLEARN_COLUMN_CPU=1"], ["-D", "MOJOLEARN_NUMERIC_IDENTICAL=0"],
    IDENTICAL + ["-D", "MOJOLEARN_MODE_FAST_ROWS=1"], IDENTICAL + ["-DMOJOLEARN_SOME_ARM"],
    IDENTICAL + ["--define", "MOJOLEARN_MODE_FAST_ROWS=1"], IDENTICAL + ["-D"]])
def test_nothing_is_left_out_unless_the_defines_are_an_identical_builds(tmp_path, flags):
    tree = write(tmp_path)
    assert cs.identical_key_skip(tree, "identical", flags) == frozenset()


def test_the_host_columns_defines_are_an_identical_builds(tmp_path):
    tree = write(tmp_path)
    assert cs.identical_key_skip(tree, "identical", IDENTICAL + ["-D", "MOJOLEARN_COLUMN_CPU=1"])


def test_a_check_programs_key_holds_the_marked_file(tmp_path):
    import native_testsuite_cache as ntc
    repo = write(tmp_path, {"src/" + rel: text for rel, text in FILES.items()})
    check = repo / "src/checks/native_tests/go_check.mojo"
    check.parent.mkdir(parents=True)
    check.write_text("from pkg.mod import run\n")
    files, _unresolved = ntc.Sources(repo, [check]).key_closure(check)
    assert repo / "src/pkg/mod_fast.mojo" in files


def test_this_checkouts_staged_library_passes_the_lint():
    """The staged tree of the shipped libraries, where a module under src/<package>/checks/ is product code (the
    checkout's lint takes it for a check program): a refusal here puts every marked file back into every key."""
    tree = Path(tempfile.mkdtemp(prefix="identical_key_skip_")).resolve()
    try:
        cs.stage(cs.load_map(), tree, unbuilt=core_reach.unbuilt_modules())
        skip, problems = fl.key_skip(tree)
        assert problems == []
        assert "x_decomp/mcd_fast.mojo" in skip
    finally:
        shutil.rmtree(tree, ignore_errors=True)
