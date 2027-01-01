"""Tool tests for tools/ops/core_reach.py (lane w53-core-reach, 2026-12-13): the closures, shortest chains and hub edges
of a staged tree, and THE LIBRARY BUILD KEY that tools/ops/check_tiers.py lib rebuilds by. No compiler runs: the trees
are temp directories laid out as capi_split.stage leaves them."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import core_reach  # noqa: E402

COMMON = b"column"


def _tree(root: Path) -> Path:
    """A stage: the front reaches the door (front only) and the shared table; unit a reaches the table and its own
    rows, which import a narrow core file inside a function; unit b reaches its rows only (through a package)."""
    files = {
        "capi/mojolearn_core_capi.mojo": "from core.door import d\nfrom core.table import t\n",
        "core/__init__.mojo": "",
        "core/door.mojo": "def d() -> Int:\n    return 1\n",
        "core/table.mojo": "from core.leaf import x\n\ndef t() -> Int:\n    return 2\n",
        "core/leaf.mojo": "def x() -> Int:\n    return 3\n",
        "core/narrow.mojo": "def n() -> Int:\n    return 4\n",
        "alpha/__init__.mojo": "from core.leaf import x\n",
        "alpha/rows.mojo": "from core.table import t\n\ndef fa() -> Int:\n    from core.narrow import n\n    return n()\n",
        "beta/__init__.mojo": "",
        "beta/rows.mojo": "def fb() -> Int:\n    return 5\n",
        "capi/split/unit_a.mojo": "from alpha.rows import fa\n",
        "capi/split/unit_b.mojo": "from beta.rows import fb\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root.resolve()


ROOTS = [("front", "capi/mojolearn_core_capi.mojo"), ("a", "capi/split/unit_a.mojo"), ("b", "capi/split/unit_b.mojo")]


def test_the_closure_follows_function_scope_imports_and_package_initializers(tmp_path):
    tree = _tree(tmp_path / "t")
    adj = core_reach.import_graph(tree, [r for _, r in ROOTS], 1)
    order, parent = core_reach.bfs(adj, "capi/split/unit_a.mojo")
    got = set(order)
    assert {"core/narrow.mojo", "alpha/__init__.mojo", "core/__init__.mojo", "core/leaf.mojo"} <= got
    assert "core/door.mojo" not in got and "beta/rows.mojo" not in got
    assert core_reach.chain(parent, "core/narrow.mojo") == ["capi/split/unit_a.mojo", "alpha/rows.mojo",
                                                            "core/narrow.mojo"]
    # the verify key's and the seams' walk (capi_split.closure) reads what the stage compiles (it missed the
    # function-scope import and the initializers before this lane); keys.tsv names any file it still misses
    walked = core_reach.key_walk(tree, ROOTS, 1)
    assert walked["a"] == got
    assert core_reach.import_line(tree, "alpha/rows.mojo", "core/narrow.mojo") == 4
    assert core_reach.import_line(tree, "capi/mojolearn_core_capi.mojo", "core/table.mojo") == 2


def test_a_hub_edge_loses_exactly_what_only_it_reaches():
    adj = {"r": ("a", "b"), "a": ("c", "d"), "b": ("c",), "c": (), "d": ("e",), "e": ()}
    lines = {"r": 1, "a": 10, "b": 10, "c": 100, "d": 1000, "e": 5}
    lost = core_reach.edge_losses(adj, "r", lines, lambda f: f in ("d", "e"))
    assert lost[("r", "a")] == (3, 1015, 2)   # a, d, e; c is still reached through b
    assert lost[("a", "d")] == (2, 1005, 2)
    assert lost[("d", "e")] == (1, 5, 1)
    assert ("a", "c") not in lost and ("b", "c") not in lost   # two ways in: no single import loses c


def test_the_build_key_of_a_library_moves_only_with_its_own_closure(tmp_path):
    tree = _tree(tmp_path / "t")
    k0 = core_reach.keys_from_tree(tree, ROOTS, COMMON, 1)
    assert set(k0) == {"front", "a", "b"}

    def edit(rel, text):
        (tree / rel).write_text(text)
        return {n: v["key"] for n, v in core_reach.keys_from_tree(tree, ROOTS, COMMON, 1).items()}
    base = {n: v["key"] for n, v in k0.items()}
    k1 = edit("core/door.mojo", "def d() -> Int:\n    return 9\n")          # front only
    assert k1["front"] != base["front"] and k1["a"] == base["a"] and k1["b"] == base["b"]
    k2 = edit("core/narrow.mojo", "def n() -> Int:\n    return 9\n")        # unit a only (function-scope import)
    assert k2["a"] != k1["a"] and k2["front"] == k1["front"] and k2["b"] == k1["b"]
    k3 = edit("core/leaf.mojo", "def x() -> Int:\n    return 9\n")          # shared by the front and unit a
    assert k3["front"] != k2["front"] and k3["a"] != k2["a"] and k3["b"] == k2["b"]
    assert core_reach.keys_from_tree(tree, ROOTS, b"other column", 1)["b"]["key"] != k3["b"]


def test_a_file_is_keyed_by_its_code_and_by_its_bytes_when_the_flags_ask(tmp_path):
    tree = _tree(tmp_path / "t")

    def keys(raw=False):
        return {n: v["key"] for n, v in core_reach.keys_from_tree(tree, ROOTS, COMMON, 1, raw=raw).items()}
    code, raw = keys(), keys(raw=True)
    (tree / "core/leaf.mojo").write_text('# a note\ndef x() -> Int:\n    """Three."""\n    return 3  # three\n')
    assert keys() == code                                    # a comment, a docstring, a blank line
    now = keys(raw=True)
    assert now["front"] != raw["front"] and now["a"] != raw["a"] and now["b"] == raw["b"]
    (tree / "core/leaf.mojo").write_text("def x() -> Int:\n    return 30\n")
    now = keys()
    assert now["front"] != code["front"] and now["a"] != code["a"] and now["b"] == code["b"]
    # a file that cannot be read without doubt is keyed by its bytes, comments included
    (tree / "core/leaf.mojo").write_text("def `x`() -> Int:\n    return 3\n")
    doubt = keys()
    (tree / "core/leaf.mojo").write_text("def `x`() -> Int:\n    return 3  # three\n")
    assert keys()["a"] != doubt["a"]


def test_a_words_module_is_keyed_in_each_library_by_the_names_it_reads(tmp_path):
    # lane w1427 (tools/ops/mojo_words.py): the front reads FRONT_WORD (the door), unit a reads A_WORD (its narrow file,
    # imported inside a function) and unit b imports the module itself; the front and unit a both hold the file (a's seam)
    import mojo_words
    tree = _tree(tmp_path / "t")
    words = "comptime FRONT_WORD = 1\ncomptime A_WORD = 2\ncomptime SPARE = 3\n"
    (tree / "core/words.mojo").write_text(words)
    (tree / "core/door.mojo").write_text("from core.words import FRONT_WORD\n\ndef d() -> Int:\n    return FRONT_WORD\n")
    (tree / "core/narrow.mojo").write_text("from core.words import A_WORD\n\ndef n() -> Int:\n    return A_WORD\n")
    (tree / "beta/rows.mojo").write_text("import core.words\n\ndef fb() -> Int:\n    return core.words.SPARE\n")

    def keys(text=words, raw=False):
        (tree / "core/words.mojo").write_text(text)
        return {n: v["key"] for n, v in core_reach.keys_from_tree(tree, ROOTS, COMMON, 1, raw=raw).items()}
    base = keys()
    facts = core_reach.keys_from_tree(tree, ROOTS, COMMON, 1)
    table = mojo_words.words_table(words)
    assert facts["front"]["paths"]["core/words.mojo"] == mojo_words.words_digest(table, ["FRONT_WORD"])
    assert facts["a"]["paths"]["core/words.mojo"] == mojo_words.words_digest(table, ["A_WORD"])
    assert facts["b"]["paths"]["core/words.mojo"] not in (facts["front"]["paths"]["core/words.mojo"],
                                                          facts["a"]["paths"]["core/words.mojo"])   # its whole code
    # a word added, a word nobody but b reads: the library that holds the whole module, and no other
    for text in (words + "comptime MORE = 4\n", words.replace("SPARE = 3", "SPARE = 30")):
        now = keys(text)
        assert now["front"] == base["front"] and now["a"] == base["a"] and now["b"] != base["b"], text
    # the word a library reads: that library (and b, which holds every word); a word of the front's is no code of unit
    # a's though both hold the file
    now = keys(words.replace("FRONT_WORD = 1", "FRONT_WORD = 10"))
    assert now["front"] != base["front"] and now["a"] == base["a"] and now["b"] != base["b"]
    now = keys(words.replace("A_WORD = 2", "A_WORD = 20"))
    assert now["front"] == base["front"] and now["a"] != base["a"] and now["b"] != base["b"]
    # a function stated in it: no module of words any more, every holder reads the whole file
    now = keys(words + "\ndef f() -> Int:\n    return 1\n")
    assert now["front"] != base["front"] and now["a"] != base["a"] and now["b"] != base["b"]
    # and a key over raw bytes reads no module by its names
    raw = keys(raw=True)
    now = keys(words + "comptime MORE = 4\n", raw=True)
    assert now["front"] != raw["front"] and now["a"] != raw["a"] and now["b"] != raw["b"]


def test_the_build_key_schema_says_how_a_words_module_is_read():
    # a key of the reading before (every file whole) is never taken for one of this reading
    assert core_reach.BUILD_KEY_SCHEMA == "mojolearn.library-build-key.v4"


# ---- THE BUDGET (lane w55-layers): the lines each library compiles against the committed baseline


def test_compiled_lines_are_each_librarys_closure_core_and_other(tmp_path):
    tree = _tree(tmp_path / "t")
    got = core_reach.compiled_lines(tree, ROOTS, 1)
    # the front: its root (2), core/__init__ (0), door (2), table (4), leaf (2)
    assert got["front"] == (10, 8, 2)
    # unit a: its root (1), alpha/__init__ (1), alpha/rows (5), then core: __init__ 0, table 4, leaf 2, narrow 2
    assert got["a"] == (15, 8, 7)
    assert got["b"] == (3, 0, 3)   # its root (1), beta/__init__ (0), beta/rows (2)
    # a file that is never counted (a build-written table that happens to be in the tree)
    skipped = core_reach.compiled_lines(tree, ROOTS, 1, skip=["core/table.mojo"])
    assert skipped["a"] == (11, 4, 7) and skipped["front"] == (6, 4, 2) and skipped["b"] == got["b"]


def test_the_budget_fails_on_growth_over_the_margin_and_names_what_can_be_lowered():
    baseline = {"front": (1000, 900, 100), "a": (2000, 1000, 1000), "b": (500, 100, 400), "gone": (10, 5, 5)}
    measured = {"front": (1020, 900, 120),     # +2.0%: within the margin
                "a": (2030, 1021, 1009),       # lines +1.5% within, src/core lines +2.1% over
                "b": (400, 100, 300),          # 20% fewer: a note, no problem
                "new": (50, 10, 40)}           # no row
    problems, notes = core_reach.budget_problems(measured, baseline, 2.0)
    assert problems == [
        "BUDGET a: 1021 src/core lines, the baseline says 1000 (+21, +2.1%; margin 2%)",
        "BUDGET new: 50 lines (10 src/core), and no row in the baseline",
        "BUDGET gone: a baseline row of a library that is no longer built"]
    assert notes == ["b: 400 lines, the baseline says 500 (100 fewer): the baseline can be lowered"]
    assert core_reach.budget_problems({"front": (1021, 900, 121)}, {"front": (1000, 900, 100)}, 2.0)[0] == [
        "BUDGET front: 1021 lines, the baseline says 1000 (+21, +2.1%; margin 2%)"]
    assert core_reach.budget_problems(baseline, baseline, 0.0) == ([], [])


def test_the_budget_file_round_trips_and_the_command_checks_and_writes(tmp_path, monkeypatch, capsys):
    measured = {"front": (10, 8, 2), "a": (15, 8, 7)}
    path = tmp_path / "budget.tsv"
    path.write_text(core_reach.budget_text(measured, 5.0, "a note"))
    assert core_reach.read_budget(path) == (5.0, measured)
    assert path.read_text().splitlines()[-3:] == ["library\tlines\tcore_lines\tother_lines", "front\t10\t8\t2",
                                                  "a\t15\t8\t7"]
    now = dict(measured)
    monkeypatch.setattr(core_reach, "budget_measure", lambda m, workers: dict(now))
    assert core_reach.budget({}, "check", path, 1, None) == 0
    assert "budget holds (2 libraries, 25 lines in all, baseline 25)" in capsys.readouterr().out
    now["a"] = (16, 9, 7)                                   # +6.7% lines, +12.5% src/core lines: over the file's 5%
    assert core_reach.budget({}, "check", path, 1, None) == 1
    out = capsys.readouterr().out
    assert "BUDGET a: 16 lines, the baseline says 15" in out and "BUDGET a: 9 src/core lines" in out
    assert "--budget write" in out
    assert core_reach.budget({}, "check", path, 1, 20.0) == 0    # a margin given on the command line
    capsys.readouterr()
    assert core_reach.budget({}, "write", path, 1, None) == 0     # the growth recorded; the file's margin is kept
    assert core_reach.read_budget(path) == (5.0, now)
    assert core_reach.budget({}, "check", path, 1, None) == 0
    assert core_reach.budget({}, "check", tmp_path / "none.tsv", 1, None) == 1


def test_the_committed_budget_names_the_front_and_every_unit_of_the_map():
    margin, rows = core_reach.read_budget(ROOT / core_reach.BUDGET)
    units = [u["unit"] for u in core_reach.capi_split.load_map()["units"]]
    assert margin == core_reach.BUDGET_MARGIN_PERCENT and list(rows) == ["front"] + units
    for name, (lines, core, other) in rows.items():
        assert lines == core + other and lines > 0, name


def test_the_unbuilt_modules_are_the_gitignored_tables_and_no_split_module():
    unbuilt = core_reach.unbuilt_modules()
    assert "core.archive_unicode_names_generated" in unbuilt and "core.unicode_printable_generated" in unbuilt
    assert not [mod for mod in unbuilt if mod.startswith("core.split_")]


def test_the_build_steps_leave_out_the_selector_and_the_packer_only():
    steps = core_reach.build_steps()
    assert "tools/ops/capi_split.py" in steps and "tools/ops/host_math.py" in steps
    assert not set(core_reach.LIBRARY_FREE_STEPS) & set(steps)
    assert set(steps) | set(core_reach.LIBRARY_FREE_STEPS) == set(core_reach.capi_split.KEY_BUILD)
