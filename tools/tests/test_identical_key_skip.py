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
FAST = SPDX + fl.MARKER + "\nfrom pkg.only_fast_reaches import k\n\n\ndef go(x: Int) -> Int:\n    return x\n"
ROOTS = [("front", "capi/root.mojo"), ("u", "capi/unit.mojo")]
FILES = {
    "checks/mode_policy.mojo": SPDX + (
        "def _policy_build() -> Int:\n    comptime if identical_mode_enabled():\n        return POLICY_BUILD_IDENTICAL\n"
        "    return POLICY_BUILD_LEGACY_FAST\n\n\ncomptime POLICY_BUILD = _policy_build()\n"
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
    return {n: v["key"] for n, v in facts.items()}, seams, cs._closure_digest(tree, "capi/unit.mojo", skip)


def test_a_fast_only_edit_moves_no_identical_key_and_moves_every_fast_key(tmp_path):
    tree = write(tmp_path)
    assert cs.identical_key_skip(tree, "identical", IDENTICAL) == {"pkg/mod_fast.mojo"}
    identical, fast = keys(tree), keys(tree, "fast", [])
    (tree / "pkg/mod_fast.mojo").write_text(FAST + "# another body\n")
    assert keys(tree) == identical
    now = keys(tree, "fast", [])
    assert now[0]["front"] != fast[0]["front"] and now[0]["u"] != fast[0]["u"]
    assert now[1] != fast[1] and now[2] != fast[2]


@pytest.mark.parametrize("rel", ["pkg/mod.mojo", "pkg/only_fast_reaches.mojo"])
def test_any_unmarked_file_still_moves_the_identical_keys(tmp_path, rel):
    # the shared file with the branch, and a file only the marked one reaches (kept: in doubt the key holds it)
    tree = write(tmp_path)
    first = keys(tree)
    (tree / rel).write_text(FILES[rel] + "# moved\n")
    now = keys(tree)
    assert now[0]["front"] != first[0]["front"] and now[0]["u"] != first[0]["u"] and now[1] != first[1]
    assert now[2] != first[2]


def test_nothing_is_left_out_when_the_lint_refuses_one_import(tmp_path, capsys):
    tree = write(tmp_path, {**FILES, "pkg/live.mojo": SPDX + "from pkg.mod_fast import go\n"})
    assert cs.identical_key_skip(tree, "identical", IDENTICAL) == frozenset()
    assert "pkg/live.mojo:2 " in capsys.readouterr().err
    first = keys(tree)
    (tree / "pkg/mod_fast.mojo").write_text(FAST + "# another body\n")
    assert keys(tree)[0] != first[0]


@pytest.mark.parametrize("flags", [
    [], ["-D", "MOJOLEARN_COLUMN_CPU=1"], ["-D", "MOJOLEARN_NUMERIC_IDENTICAL=0"],
    IDENTICAL + ["-D", "MOJOLEARN_MODE_FAST_ROWS=1"], IDENTICAL + ["-DMOJOLEARN_SOME_ARM"]])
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
