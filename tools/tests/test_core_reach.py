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


def test_the_build_steps_leave_out_the_selector_and_the_packer_only():
    steps = core_reach.build_steps()
    assert "tools/ops/capi_split.py" in steps and "tools/ops/host_math.py" in steps
    assert not set(core_reach.LIBRARY_FREE_STEPS) & set(steps)
    assert set(steps) | set(core_reach.LIBRARY_FREE_STEPS) == set(core_reach.capi_split.KEY_BUILD)
