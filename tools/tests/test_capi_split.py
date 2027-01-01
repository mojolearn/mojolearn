# SPDX-License-Identifier: Apache-2.0
"""tools/ops/capi_split.py: the memory admission re-read at every decision, a build of chosen units beside an existing
build (its peaks and manifest rows kept), and THE SEAMS (a stale unit beside a front is refused). Lane fix-round2b and
its audit (2026-12-10). Pure functions only: nothing is staged or compiled."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ops"))
import capi_split as cs  # noqa: E402


def _reader(values):
    """A memory reader answering `values` in turn (the last one again once they run out)."""
    seq = list(values)

    def read():
        return seq.pop(0) if len(seq) > 1 else seq[0]
    return read


def test_gate_a_unit_alone_always_starts_and_rereads_its_base():
    gate = cs.MemoryGate(2.0, read=_reader([-1.0, 40.0]))
    assert gate.base == -3.0  # the launch reading beside other compilers
    assert gate.fits(30.0)  # nothing of ours runs: it starts, whatever the reading
    assert gate.base == 38.0  # and the base is read afresh


def test_gate_rereads_memory_freed_by_other_jobs():
    # launch beside other compilers: 4 GiB for compiles; ours start one at a time until they finish, then several
    gate = cs.MemoryGate(0.0, read=_reader([4.0, 4.0, 60.0]))
    assert gate.fits(10.0)
    gate.start(10.0)
    # the other jobs finished: 60 GiB free now beside our running unit (whose 10 GiB peak is counted again on top)
    assert gate.fits(10.0)


def test_gate_running_units_do_not_halve_the_parallelism():
    # 64 GiB while none of ours ran; our unit holds 9 of its 10 GiB peak, so a fresh reading is 55
    gate = cs.MemoryGate(0.0, read=_reader([64.0, 64.0, 55.0]))
    assert gate.fits(10.0)
    gate.start(10.0)
    assert gate.fits(50.0)  # 10 + 50 <= 64 (base), though 10 + 50 > 55 (fresh)


def test_gate_does_not_trust_a_stale_base_when_other_jobs_grew():
    # 64 GiB while none of ours ran; then another job took 40 GiB: fresh 14 beside our unit (10 GiB peak, 10 held)
    gate = cs.MemoryGate(0.0, read=_reader([64.0, 64.0, 14.0]))
    assert gate.fits(10.0)
    gate.start(10.0)
    assert not gate.fits(20.0)  # the lane's max(base, fresh) admitted it: 10 + 20 <= 64
    gate.finish(10.0)
    assert gate.n == 0 and gate.gib == 0.0


def test_gate_in_a_box_job_stays_within_the_ledger_and_publishes_what_it_runs(tmp_path):
    """Lane w8-boxlock (cpc1, 2026-12-12): a split library reserved the whole budget to run alone; now its entry starts
    at its largest compile and its gate grows it within the budget less every other job's live entries."""
    import os
    gib = 1048576
    home = tmp_path / "box"
    (home / "ledger").mkdir(parents=True)
    (home / "reserve").mkdir()
    me = home / "ledger" / "J-capi-sm_89-identical"
    me.write_text("%d %d\n" % (os.getpid(), 12 * gib))                       # the scheduler's entry: the floor
    (home / "ledger" / "K-build-cpu").write_text("%d %d\n" % (os.getpid(), 30 * gib))  # another job's live entry
    (home / "reserve" / "K-shard-0").write_text("%d %d 1\n" % (os.getpid(), 8 * gib))  # and its reservation
    (home / "ledger" / "Z-dead").write_text("999999999 %d\n" % (90 * gib))     # a dead pid's entry counts nothing
    ledger = cs.BoxLedger.from_env({"SCHED_LEDGER_ENTRY": str(me), "SCHED_BUDGET_KB": str(100 * gib)})
    assert ledger.room_gib() == 62.0                                           # 100 - 30 - 8
    gate = cs.MemoryGate(0.0, read=lambda: 500.0, ledger=ledger)               # free memory is no limit here
    assert gate.admit(14.0)                                                    # alone: always starts
    assert me.read_text().split()[1] == str(14 * gib)                          # published above the floor
    assert gate.admit(40.0)                                                    # 14 + 40 <= 62
    assert not gate.admit(10.0)                                                # 54 + 10 > 62: another job's memory
    assert gate.n == 2 and me.read_text().split() == [str(os.getpid()), str(54 * gib)]
    gate.finish(40.0)
    gate.finish(14.0)
    assert me.read_text().split()[1] == str(12 * gib)                          # never below the admitted estimate
    assert cs.BoxLedger.from_env({}) is None                                   # not a box job's unit: free memory only


def test_kept_peak_lines_keep_the_units_not_rebuilt():
    text = "unit\tseconds\tpeak_gib\test_gib\trc\nfront\t900\t20.00\t18.0\t0\ntrees\t300\t6.00\t5.0\t0\nlm\t200\t4.00\t3.0\t0\n"
    assert cs.kept_peak_lines(text, {"trees": None}) == ["front\t900\t20.00\t18.0\t0", "lm\t200\t4.00\t3.0\t0"]


def _rows():
    return [
        {"unit": "trees", "file": "libmojolearn_unit_trees.so", "front": "libmojolearn_core.so", "sha256": "t1",
         "seam": "s-trees"},
        {"unit": "lm", "file": "libmojolearn_unit_lm.so", "front": "libmojolearn_core.so", "sha256": "l1",
         "seam": "s-lm"},
        {"unit": "trees", "file": "libmojolearn_unit_trees_sm_89_identical.so",
         "front": "libmojolearn_core_sm_89_identical.so", "sha256": "g1"},
    ]


def _shas(table):
    return lambda name: table.get(name)


def test_a_whole_build_replaces_its_front_rows_and_keeps_another_columns():
    kept, problems = cs.judge_kept_rows(_rows(), "libmojolearn_core.so", False, {}, {}, _shas({}))
    assert [r["front"] for r in kept] == ["libmojolearn_core_sm_89_identical.so"] and problems == []


def test_a_one_unit_rebuild_keeps_the_other_units_whose_seams_match():
    shas = _shas({"libmojolearn_unit_lm.so": "l1"})
    kept, problems = cs.judge_kept_rows(_rows(), "libmojolearn_core.so", True, {"trees": None},
                                        {"trees": "s-trees", "lm": "s-lm"}, shas)
    assert problems == []
    assert sorted((r["unit"], r["front"]) for r in kept) == [("lm", "libmojolearn_core.so"),
                                                             ("trees", "libmojolearn_core_sm_89_identical.so")]


def test_a_stale_unit_beside_a_new_front_is_refused():
    shas = _shas({"libmojolearn_unit_trees.so": "t1", "libmojolearn_unit_lm.so": "l1"})
    # the front was rebuilt (--units front): its seam with lm changed, with trees not
    kept, problems = cs.judge_kept_rows(_rows(), "libmojolearn_core.so", True, {"front": None},
                                        {"trees": "s-trees", "lm": "s-lm-2"}, shas)
    assert [r["unit"] for r in kept if r["front"] == "libmojolearn_core.so"] == ["trees"]
    assert len(problems) == 1 and "unit lm: STALE beside the front" in problems[0] and "--units lm" in problems[0]


def test_a_kept_unit_whose_library_is_gone_or_changed_is_refused():
    kept, problems = cs.judge_kept_rows(_rows(), "libmojolearn_core.so", True, {"front": None},
                                        {"trees": "s-trees", "lm": "s-lm"},
                                        _shas({"libmojolearn_unit_trees.so": "other"}))
    assert [r["front"] for r in kept] == ["libmojolearn_core_sm_89_identical.so"]
    assert any("is gone" in p and "unit lm" in p for p in problems)
    assert any("sha256 differs" in p and "unit trees" in p for p in problems)


def test_a_front_without_recorded_seams_refuses_its_kept_units():
    kept, problems = cs.judge_kept_rows(_rows(), "libmojolearn_core.so", True, {"trees": None}, {},
                                        _shas({"libmojolearn_unit_lm.so": "l1"}))
    assert [r["unit"] for r in kept if r["front"] == "libmojolearn_core.so"] == []
    assert len(problems) == 1 and "records no seam" in problems[0]


def test_the_roots_walked_together_are_each_roots_own_walk_whatever_the_worker_count(tmp_path, monkeypatch):
    """2026-12-16: `closures` parses each staged file once for all roots, the frontier across worker processes; each
    root's answer (its files in order, its missing imports) is the one `closure` gives alone, for any worker count, and
    a file that cannot be read raises the same error with the same words."""
    import pytest
    files = {"capi/root.mojo": "from core.a import x\nfrom pkg.m import y\n", "core/__init__.mojo": "",
             "core/a.mojo": "from core.b import z\nfrom nowhere.q import w\n", "core/b.mojo": "",
             "pkg/__init__.mojo": "", "pkg/m.mojo": "def f():\n    from core.b import z\n",
             "unit.mojo": "from pkg.m import y\nfrom core.a import x\n"}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    roots = [("front", "capi/root.mojo"), ("u", "unit.mojo")]
    own = {name: cs.closure(tmp_path, rel) for name, rel in roots}
    assert own["front"][1] == [("core/a.mojo", "nowhere.q")]
    assert cs.closures(tmp_path, roots, 1) == own
    monkeypatch.setattr(cs, "CLOSURE_CHUNK", 1)   # every frontier of two or more files goes to the worker processes
    assert cs.closures(tmp_path, roots, 2) == own and cs.closures(tmp_path, roots, 5) == own
    with pytest.raises(FileNotFoundError) as alone:
        cs.closure(tmp_path, "gone.mojo")
    with pytest.raises(FileNotFoundError) as split:
        cs.closures(tmp_path, roots + [("g", "gone.mojo")], 2)
    assert str(split.value) == str(alone.value)


def test_seam_digests_hash_only_the_code_both_sides_reach(tmp_path, monkeypatch):
    for name, text in (("core/a.mojo", "a"), ("core/b.mojo", "b"), ("x/unit_only.mojo", "u"),
                       ("capi/front_only.mojo", "f")):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    reach = {"front.mojo": ["core/a.mojo", "core/b.mojo", "capi/front_only.mojo"],
             "unit.mojo": ["core/a.mojo", "x/unit_only.mojo"]}
    # (the roots are walked together, capi_split.closures: the stand-in answers that walk)
    # (skip: the fast-only files whose imports the walk does not follow; none in this tree)
    monkeypatch.setattr(cs, "closures", lambda tree, roots, workers, skip=(), both=False: {
        n: ([tree / p for p in reach[r]], []) for n, r in roots})
    roots = [("front", "front.mojo"), ("trees", "unit.mojo")]
    first = cs.seam_digests(tmp_path, roots, 4)
    assert set(first) == {"trees"}
    (tmp_path / "x/unit_only.mojo").write_text("changed")  # the unit's own code: not the seam
    (tmp_path / "capi/front_only.mojo").write_text("changed")  # the front's own code: not the seam
    assert cs.seam_digests(tmp_path, roots, 4) == first
    (tmp_path / "core/a.mojo").write_text("changed")  # code both compile: the seam
    assert cs.seam_digests(tmp_path, roots, 4) != first
    assert cs.seam_digests(tmp_path, [("trees", "unit.mojo")], 4) == {}


def test_the_unit_names_module_holds_the_indexes_and_names_and_no_routing():
    # audit w53-core-reach: the part of the unit map every unit needs, whose bytes a table moved between units leaves
    m = {"units": [{"unit": "alpha", "families": [3], "function_rows": []},
                   {"unit": "beta", "families": [4], "function_rows": []}]}
    text = cs.gen_names(m)
    assert "comptime SPLIT_UNIT_COUNT = 2\ncomptime SPLIT_UNIT_ALPHA = 0\ncomptime SPLIT_UNIT_BETA = 1\n" in text
    assert 'if unit == 1:\n        return "beta"' in text and "split_unit_of_family" not in text
    moved = {"units": [dict(m["units"][0], families=[3, 4]), dict(m["units"][1], families=[])]}
    assert cs.gen_names(moved) == text


def test_the_family_routing_and_the_table_routing_are_two_modules(monkeypatch):
    # lane w55-layers: a table moved between two function units must leave the module the member resolver and the
    # family seams import (in most units) byte for byte, and a family moved must leave the tables module
    tables = {"a/function_rows_one.mojo": ["t_one"], "b/function_rows_two.mojo": ["t_two"]}
    monkeypatch.setattr(cs, "rows_tables", lambda rel: tables[rel])
    monkeypatch.setattr(cs, "routed_families", lambda: ("A (3), B (4)", [3, 4]))
    m = {"front": {"function_rows": []},
         "units": [{"unit": "alpha", "families": [3], "kind_families": [3], "words_families": [],
                    "function_rows": ["a/function_rows_one.mojo"]},
                   {"unit": "beta", "families": [4], "kind_families": [], "words_families": [4],
                    "function_rows": ["b/function_rows_two.mojo"]}]}
    families, table_text = cs.gen_families(m), cs.gen_tables(m)
    assert "def split_unit_of_family(family: Int) -> Int:" in families and "    if family == 4:\n        return 1" in families
    assert 'comptime SPLIT_ROUTED_FAMILIES = "A (3), B (4)"' in families
    assert "def split_unit_kind_family" in families and "def split_unit_words_family" in families
    assert "split_unit_of_table" not in families and "SPLIT_UNIT_" not in families and "t_one" not in families
    assert 'comptime SPLIT_ROUTED_TABLES = "t_one, t_two"' in table_text
    assert '    if table == "t_two":\n        return 1' in table_text
    assert "split_unit_of_family" not in table_text and "SPLIT_UNIT_" not in table_text
    table_moved = {"front": m["front"], "units": [dict(m["units"][0], function_rows=[]),
                                                  dict(m["units"][1], function_rows=list(tables))]}
    assert cs.gen_families(table_moved) == families and cs.gen_tables(table_moved) != table_text
    family_moved = {"front": m["front"], "units": [dict(m["units"][0], families=[3, 4]),
                                                   dict(m["units"][1], families=[], words_families=[])]}
    assert cs.gen_tables(family_moved) == table_text and cs.gen_families(family_moved) != families
    # the one-module map is gone: the staging walk no longer takes it as a module the build writes
    assert not hasattr(cs, "gen_map") and not any(cs.REMOVED_MAP == g or cs.REMOVED_MAP.startswith(g)
                                                  for g in cs.STAGE_GENERATED)


def test_a_caller_that_asks_a_fixed_set_of_families_has_its_own_map(tmp_path, monkeypatch):
    # 2026-12-27: the admission's and the splitters' split forms held the whole family map in twelve libraries that route
    # no state; each has a module over the families it asks, and a family it never asks moves none of its bytes
    import pytest
    for rel, text in {
            "core/member_families.mojo": "".join("comptime MEMBER_FAMILY_%s = %d\n" % (n, i)
                                                 for i, n in enumerate(("A", "B", "C", "D"))),
            "core/seam_family_map.mojo": "from x import MEMBER_FAMILY_D\n\n\n@always_inline\n"
                "def gate(family: Int) -> Int:\n    \"\"\"The map.\"\"\"\n    if family == MEMBER_FAMILY_A:  # not MEMBER_FAMILY_C\n"
                "        return 1\n\n    return 0\n\n\ndef other(family: Int) -> Bool:\n    return family == MEMBER_FAMILY_D\n",
            "f/by_gate.mojo": "def g(family: Int):\n    var unit = split_unit_of_family(family)\n"
                "    var fixed = split_unit_of_family(MEMBER_FAMILY_B)\n",
            "f/by_name.mojo": "def g():\n    var unit = split_unit_of_family(MEMBER_FAMILY_C)\n"}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    monkeypatch.setattr(cs, "SRC", tmp_path)
    monkeypatch.setattr(cs, "SPLIT_FAMILY_LEAVES", {"gate": ("f/by_gate.mojo", "gate"), "name": ("f/by_name.mojo", None),
                                                    "blind": ("f/by_gate.mojo", None)})
    assert cs.leaf_families("gate") == [0, 1] and cs.leaf_families("name") == [2]
    with pytest.raises(SystemExit):
        cs.leaf_families("blind")  # it asks by a variable and names no gate
    m = {"units": [{"unit": "alpha", "families": [0, 3]}, {"unit": "beta", "families": [1, 2]}]}
    text = cs.gen_family_leaf(m, "gate")
    assert "    if family == 0:\n        return 0\n    if family == 1:\n        return 1\n    return -1" in text
    assert "    if family == 2:\n        return 1\n    return -1" in cs.gen_family_leaf(m, "name")
    # a family the caller never asks, given to a unit or moved, leaves its module byte for byte
    assert cs.gen_family_leaf({"units": [{"unit": "alpha", "families": [0]}, {"unit": "beta", "families": [1, 2, 3, 9]}]},
                              "gate") == text
    assert cs.family_leaf_file("gate") == "core/split_unit_map_families_gate.mojo"


def test_the_repositorys_own_family_leaves_answer_as_the_whole_map():
    # over the real unit map: each caller's module names each family it can ask with the unit the whole map gives it
    m = cs.load_map()
    owner = {}
    for i, u in enumerate(m["units"]):
        for f in u["families"]:
            owner.setdefault(f, i)
    for name in cs.SPLIT_FAMILY_LEAVES:
        said = {}
        for line, unit in re.findall(r"    if (family == .*):\n        return (\d+)\n", cs.gen_family_leaf(m, name)):
            for f in re.findall(r"family == (\d+)", line):
                said.setdefault(int(f), int(unit))
        assert said == {f: owner[f] for f in cs.leaf_families(name)}, name
        # the module is one the staging walk takes as build-written, and the form imports it and not the whole map
        module = cs.family_leaf_file(name)[:-5].replace("/", ".")
        assert module.startswith(cs.STAGE_GENERATED)
        text = (cs.SRC / cs.SPLIT_FAMILY_LEAVES[name][0]).read_text()
        assert "from %s import split_unit_of_family\n" % module in text
    assert set(cs.leaf_families("split")) == {cs.member_leaves.family_numbers(cs.SRC / cs.FAMILIES)["SPLIT"]}


def test_a_split_form_on_disk_without_an_overlay_row_is_a_problem(tmp_path):
    # lane w55-layers: a form nobody listed is never staged, and the split build compiles the single form silently
    for rel in ("capi/split/front/core/seam_a.mojo", "capi/split/front/fam/seam_b.mojo", "core/seam_a.mojo"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("")
    m = {"front": {"overlay": {"core/seam_a.mojo": "capi/split/front/core/seam_a.mojo"}}}
    assert cs.unlisted_split_forms(m, tmp_path) == [
        'split form capi/split/front/fam/seam_b.mojo is on disk and has no overlay row: it is never staged over its '
        'single form; add "fam/seam_b.mojo": "capi/split/front/fam/seam_b.mojo" to front.overlay of '
        'tools/ops/capi_units.json']
    m["front"]["overlay"]["fam/seam_b.mojo"] = "capi/split/front/fam/seam_b.mojo"
    assert cs.unlisted_split_forms(m, tmp_path) == []
    # the repository's own map lists every form it has
    assert cs.unlisted_split_forms(cs.load_map(), cs.SRC) == []


def test_the_front_hook_form_does_not_import_the_routing_map():
    # lane w55-layers: the generated dispatch imported SPLIT_UNIT_COUNT from the map and never used it
    hooks = ("from x.hooks import x_hook\n\n\n"
             "def schema_hooks_dispatch(code: Int) raises:\n"
             "    if code == 1:\n        x_hook(e, at, finals, words, validate)\n")
    m = {"units": [{"unit": "alpha", "hook_modules": ["x.hooks"]}]}
    front, units = cs.hook_forms(m, hooks)
    assert "split_unit_map" not in front and "split_unit_hook(0, code, e, at, finals, words, validate)" in front
    assert "x_hook(e[], at, finals[], words[], validate)" in units["alpha"]


def test_a_schema_hook_module_with_no_unit_is_a_problem(tmp_path):
    # lane w814: four hook modules had no unit, so 11 images compiled each of them and what it imports
    (tmp_path / "core").mkdir()
    (tmp_path / cs.HOOKS).write_text("from core.member_schema_types import SchemaEstimator, SchemaValue\n"
                                     "from fam.x_schema import x_hook\nfrom fam.y_schema import y_hook\n")
    m = {"units": [{"unit": "alpha", "hook_modules": ["fam.x_schema"]}, {"unit": "beta"}]}
    found = cs.unlisted_hook_modules(m, tmp_path)
    assert len(found) == 1 and found[0].startswith("schema hook module fam.y_schema has no unit")
    m["units"][1]["hook_modules"] = ["fam.y_schema"]
    assert cs.unlisted_hook_modules(m, tmp_path) == []
    # the repository's own map names a unit for every hook module
    assert cs.unlisted_hook_modules(cs.load_map(), cs.SRC) == []


def test_the_closure_reads_function_scope_imports_and_package_initializers(tmp_path):
    # audit w53-core-reach: the walk of the verify key and the seams read imports at the start of a line only and no
    # package initializer; the compiler (and `stage`) reads both
    files = {"root.mojo": "from pkg.rows import f\n", "pkg/__init__.mojo": "from base.init_only import k\n",
             "pkg/rows.mojo": '"""from ghost import g"""\n\ndef f() -> Int:\n    from base.inner import h\n    return h()\n',
             "base/__init__.mojo": "", "base/inner.mojo": "def h() -> Int:\n    return 1\n",
             "base/init_only.mojo": "comptime k = 2\n", "ghost.mojo": "def g() -> Int:\n    return 3\n"}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    order, missing = cs.closure(tmp_path, "root.mojo")
    got = {p.relative_to(tmp_path).as_posix() for p in order}
    assert got == {"root.mojo", "pkg/__init__.mojo", "pkg/rows.mojo", "base/__init__.mojo", "base/inner.mojo",
                   "base/init_only.mojo"} and missing == []   # a docstring's import is not compiled
    first = cs._closure_digest(tmp_path, "root.mojo")
    (tmp_path / "base/inner.mojo").write_text("def h() -> Int:\n    return 9\n")
    assert cs._closure_digest(tmp_path, "root.mojo") != first   # the function-scope import moves the key


# ---- the verify reuse key's reading of its inputs (audit cicd-eval, 2026-12-10)
def test_the_key_reads_pixi_toml_without_task_tables_only():
    text = (b"[dependencies]\nmojo = \"==1.2\"\n[tasks]\nbuild = \"x\"\n[tasks.t2]\ncmd = \"y\"\n"
            b"[feature.bench.tasks]\nb = \"z\"\n[feature.tasks.dependencies]\nnumpy = \"*\"\n"
            b"[target.linux-64.tasks]\nl = \"w\"\n[pypi-dependencies]\nlief = \"*\"\n")
    kept = cs._pin_bytes("pixi.toml", text)
    for word in (b"mojo", b"numpy", b"lief", b"[feature.tasks.dependencies]"):
        assert word in kept, word   # a feature NAMED tasks keeps its dependencies
    for word in (b"build =", b"cmd =", b"b = ", b"l = "):
        assert word not in kept, word
    assert cs._pin_bytes("pixi.lock", text) == text


def test_the_key_reads_modules_as_raw_bytes(tmp_path):
    # a `#` line inside a data literal that the old comment filter dropped: `'''` inside a closed docstring set it in a
    # `'''` string, so it missed the real `"""` opening, and the data's own `'''` set it back outside a string
    (tmp_path / "m.mojo").write_text('"""phi\'\'\' = 1."""\ncomptime T = """\nx \'\'\'\n# row one\n"""\n')
    first = cs._closure_digest(tmp_path, "m.mojo")
    (tmp_path / "m.mojo").write_text('"""phi\'\'\' = 1."""\ncomptime T = """\nx \'\'\'\n# row two\n"""\n')
    assert cs._closure_digest(tmp_path, "m.mojo") != first


# ---- THE BUILD STEPS ARE KEYED WITHOUT THEIR COMMENTS (2026-12-15): a comment-only edit keeps the key, any code edit
# moves it

def _same(rel, a, b):
    return cs.key_file_bytes(rel, a) == cs.key_file_bytes(rel, b)


def test_a_python_step_is_keyed_without_its_comments_and_blank_lines():
    base = b'"""Doc."""\nimport os\n\nX = 1  # one\n\n\ndef f():\n    # inside\n    return "# kept"\n'
    assert cs.key_file_bytes("t.py", base).startswith(b"mojolearn.key-code.v1 python\n")
    assert _same("t.py", base, base.replace(b"# one", b"# another comment"))
    assert _same("t.py", base, base.replace(b"    # inside\n", b"    # inside\n    # and more\n\n"))
    assert _same("t.py", base, base.replace(b"X = 1  # one", b"X = 1"))
    assert _same("t.py", base, b"\n\n" + base + b"\n# a last comment\n")
    # a one-character code edit, a string's `#`, the docstring, a blank line inside a string: the key moves
    assert not _same("t.py", base, base.replace(b"X = 1", b"X = 2"))
    assert not _same("t.py", base, base.replace(b'"# kept"', b'"# kepT"'))
    assert not _same("t.py", base, base.replace(b"Doc.", b"Doc!"))
    s = b'T = """a\n\n# data\nb"""\n'
    assert not _same("t.py", s, s.replace(b"\n\n# data", b"\n# data"))
    assert not _same("t.py", s, s.replace(b"# data", b"# date"))
    # indentation is code
    assert not _same("t.py", base, base.replace(b'    return "# kept"', b'    if 1:\n        return "# kept"'))
    # the coding line decides how the file is read: kept
    assert not _same("t.py", b"# -*- coding: latin-1 -*-\nX = 1\n", b"# -*- coding: utf-8 -*-\nX = 1\n")
    # a file the tokenizer refuses is keyed raw
    bad = b"def f(:\n    return 1\n"
    assert cs.key_file_bytes("t.py", bad) == bad


def test_a_shell_step_is_keyed_without_its_whole_line_comments_outside_data():
    base = (b"#!/bin/bash\n# a note\nset -u\n\nsplit=0  # inline stays\nn=${#arr[@]}\ngrep -q x <<< \"$s\"\n"
            b"python3 - <<'PY'\n# a body line\n\nprint(1)\nPY\necho \"one\n# inside a string\ntwo\"\n"
            b"cmd a \\\n# after a continuation\n    b\ncat <<-EOF\n\t# tab body\n\tEOF\necho done\n")
    assert cs.key_file_bytes("t.sh", base).startswith(b"mojolearn.key-code.v1 shell\n")
    assert _same("t.sh", base, base.replace(b"# a note\n", b"# another note\n#\n\n   # indented\n"))
    assert _same("t.sh", base, base + b"# a last comment\n\n")
    # a one-character code edit: the key moves
    assert not _same("t.sh", base, base.replace(b"split=0", b"split=1"))
    assert not _same("t.sh", base, base.replace(b"arr[@]", b"arb[@]"))
    # an inline comment is never touched (it can be inside a string)
    assert not _same("t.sh", base, base.replace(b"# inline stays", b"# inline moves"))
    # here-document bodies (<<'PY', <<-EOF), a string across lines and the line after a continuation are data
    for line in (b"# a body line", b"# inside a string", b"# after a continuation", b"\t# tab body"):
        assert not _same("t.sh", base, base.replace(line, line + b"!")), line
    assert not _same("t.sh", base, base.replace(b"'PY'\n# a body line\n\n", b"'PY'\n# a body line\n"))
    # a here-string is no here-document: the comment after it is a comment
    assert _same("t.sh", b"grep x <<< \"$y\"\n# c1\necho z\n", b"grep x <<< \"$y\"\n# c2\necho z\n")
    # what the scan does not read: the whole file raw
    for raw in (b"x=`date`\n# c\n", b"echo \"open\n# c\n", b"cat <<$X\n# c\n$X\n", b"cat <<EOF\n# c\n"):
        assert cs.key_file_bytes("t.sh", raw) == raw, raw


def test_a_command_substitution_inside_double_quotes_is_read_only_while_its_inner_strings_are_plain():
    # the scan reads the inner quotes of "$(...)" as the outer string closing and opening again: exact for plain words
    ok = b'cd "$(dirname "$0")/../.."\n# c\ncase "$(uname -s)/$(uname -m)" in\n*) ;;\nesac\n'
    assert cs.key_file_bytes("t.sh", ok).startswith(b"mojolearn.key-code.v1 shell\n")
    assert _same("t.sh", ok, ok.replace(b"# c\n", b"# d\n\n"))
    # a lone ' inside the inner string (bash is in no quote after the line, the scan would be in one), a comment, a
    # $'...' or a here-document after such a $( on its line: the file is keyed raw, so no line of it is dropped
    for raw in (b'x="$(echo "it\'s")"\ncat <<EOF\n# body\nEOF\n', b'x="$(a)" # c\n# d\n',
                b'x="$(a)"; y=$\'\\n\'\n# d\n', b'x="$(a)"; cat <<E\n# body\nE\n'):
        assert cs.key_file_bytes("t.sh", raw) == raw, raw


def test_every_key_reads_an_unset_compile_jobs_as_the_builds_default(monkeypatch):
    # capi_split.KEY_ENV_DEFAULTS: the library build key, the store key on it and the verify key read unset as "1"
    # (the build's default); any other count is its own value
    monkeypatch.delenv("MOJOLEARN_COMPILE_JOBS", raising=False)
    assert cs.key_env_value("MOJOLEARN_COMPILE_JOBS") == "1"
    monkeypatch.delenv("MOJOLEARN_LINUX_CPU", raising=False)
    assert cs.key_env_value("MOJOLEARN_LINUX_CPU") == "-"
    monkeypatch.setenv("MOJOLEARN_COMPILE_JOBS", "4")
    assert cs.key_env_value("MOJOLEARN_COMPILE_JOBS") == "4"


def test_the_real_build_steps_are_read_without_their_comments():
    for rel, comment, code in (
            ("tools/ops/capi_build.sh", (b"\n# --split [--split-args", b"\n# --SPLIT [--split-args"),
             (b"\nsplit=0\n", b"\nsplit=1\n")),
            ("tools/ops/capi_split.py", (b"# THE BUILD STEPS ARE KEYED WITHOUT THEIR COMMENTS",
                                         b"# the build steps are keyed without their comments"),
             (b"SPLIT_UNIT_SLOTS = 192", b"SPLIT_UNIT_SLOTS = 193"))):
        data = (cs.REPO / rel).read_bytes()
        assert comment[0] in data and data.count(code[0]) == 1, rel
        assert cs.key_file_bytes(rel, data).startswith(b"mojolearn.key-code.v1 "), rel  # read, not keyed raw
        assert _same(rel, data, data.replace(comment[0], comment[1])), rel
        assert _same(rel, data, data + b"\n# a comment at the end\n\n"), rel
        assert not _same(rel, data, data.replace(code[0], code[1])), rel


#: the tables of the laws' groups (core/law_table.mojo; lane w969)
LAW_GROUPS = {"core/law_%s.mojo" % group for group in ("six", "further", "maps_first", "maps_more", "last")}


def test_an_edit_of_a_law_reaches_the_launch_files_that_read_one_and_neither_runner():
    """Audit w956a and lanes w962 and w969 (2026-12-27): the stage kernels stand in a file a group of families, as the host's
    stages do, and a unit's closure is its own files'. The files that launch or run no law, and the runners of unit prep (their
    dispatches are split forms there: the single forms are not followed), reach neither a table of laws, nor a law's rows; nor
    does unit prep hold the integral laws or the further continuous ones since the KS tests' tail is a stage. A kernel file of
    the laws names no table: the units' roots do (the test below)."""
    from pathlib import Path
    src = Path(cs.SRC)

    def reach(rel, skip=()):
        return {p.relative_to(src).as_posix() for p in cs.closure(src, rel, skip=skip)[0]}
    whole = {"core/contin_laws.mojo", "core/special_tails_eval.mojo", "core/law_reads.mojo"}
    table = LAW_GROUPS | {"core/law_maps.mojo", "core/law_gamma.mojo"}
    laws = whole | table | {"core/law_all.mojo", "x_prep/stats_ktests.mojo", "x_prep/stats_rows.mojo",
                            "x_prep/stats_censored.mojo", "x_prep/func_special.mojo"}
    # the family files of each group of op words -> the launch file and the host stage file that alone hold them
    groups = {"x_prep/stats_tests.mojo": ("base", "tests"), "x_prep/units_rows.mojo": ("laws", "rows"),
              "x_prep/units_functions.mojo": ("functions", "functions"), "x_prep/units_censored.mojo": ("censored", "censored"),
              "x_prep/stats_units_fits.mojo": ("fits", "fits"), "x_prep/stats_units_sums.mojo": ("sums", "sums")}
    for side, path in enumerate(("x_prep/launch_%s.mojo", "x_prep/host/stages_%s.mojo")):
        files = {names[side]: reach(path % names[side]) for names in groups.values()}
        # each group holds its own dispatch file and no other group's
        for rel, names in groups.items():
            assert [n for n, held in files.items() if rel in held] == [names[side]], (path, rel)
        # the laws' tables: every one in the host's two files of rows, none in the kernels' (their units' roots name them), nor in
        # the special functions'; and the public tables' two files, which hold every law, in none
        for name in ("laws" if side == 0 else "rows", "censored"):
            assert table <= files[name] if side else not table & files[name], (path, name)
        assert not table & files["functions"], path
        assert not whole & set().union(*files.values()), path
        for name in ("base" if side == 0 else "tests", "fits", "sums"):
            assert not laws & files[name], (path, name)
        # a statistic's file reaches its own group's units
        assert "x_prep/stats_censored.mojo" not in files["laws" if side == 0 else "rows"] | files["functions"], path
        assert not {"x_prep/stats_ktests.mojo", "x_prep/stats_rows.mojo"} & (files["censored"] | files["functions"]), path
    # the k-sample tests' kernels: a file that reads no table, which the laws' does not reach
    ktests = reach("x_prep/launch_ktests.mojo")
    assert "x_prep/stats_ktests.mojo" in ktests and not (table | whole | {"x_prep/stats_rows.mojo"}) & ktests
    assert "x_prep/stats_ktests.mojo" not in reach("x_prep/launch_laws.mojo")
    for name in ("base", "prep", "cells"):
        assert not laws & reach("x_prep/host/stages_%s.mojo" % name), name
    # the KS tests' tail: the one integral law it reads, not the laws' table
    for tail in ("x_prep/launch_ks_tail.mojo", "x_prep/host/stage_ks_tail.mojo"):
        held = reach(tail)
        assert "core/contin_laws_integral.mojo" in held and not (table | whole) & held, tail
    seams = ("x_prep/seam_launch.mojo", "x_prep/host/seam_stages.mojo")
    single = seams + ("x_prep/seam_ks_tail.mojo", "x_prep/host/seam_ks_tail.mojo", "x_prep/seam_score_tail.mojo",
                      "x_prep/host/seam_score_tail.mojo")
    # the scorecard's and the selectors' p-values (lane w969): stages beside the base family's scores, which call the same tails;
    # so unit prep holds no incomplete gamma or beta, and an edit of core/tails_d64.mojo does not rebuild it
    for tail in ("x_prep/launch_score_tail.mojo", "x_prep/host/stage_score_tail.mojo"):
        held = reach(tail)
        assert "core/tails_d64.mojo" in held and not laws & held, tail
    families = laws | set(groups) | {"x_prep/units.mojo", "x_prep/sc_prep.mojo", "x_prep/markers.mojo",
                                     "x_prep/stage_split.mojo", "x_prep/ks_tail.mojo", "core/contin_laws_integral.mojo",
                                     "core/contin_d64.mojo", "core/discrete_d64.mojo", "core/tails_d64.mojo",
                                     "x_prep/stats.mojo", "x_prep/score_tail.mojo"}
    for runner in ("x_prep/device.mojo", "x_prep/host/program.mojo", "x_prep/scorecard_device.mojo",
                   "x_prep/host/scorecard_host.mojo"):
        assert not families & reach(runner, single), runner
    # the split forms name no family either (the KS tail's two ask through the two dispatches); a package's initializer,
    # which the compiler reads with any file of it, holds no import
    init = "x_prep/host/__init__.mojo"
    assert reach(init) == {init}
    for form in single:
        assert not [r for r in reach("capi/split/front/" + form, seams) if r.startswith("x_prep/")
                    and r not in seams + (init,)], form


def test_an_edit_of_a_group_of_laws_rebuilds_the_units_whose_kernels_hold_it():
    """Lane w969 (2026-12-27): each unit of the laws' rows and of the censored fits imports the tables of its own range of
    laws, so an edit of one half of the maps rebuilds two units that launch and two of the host's stages."""
    from pathlib import Path
    src = Path(cs.SRC)
    m = cs.load_map()
    roots = {u["unit"]: u["root"] for u in m["units"] if u["unit"].startswith(("launch", "stage"))}
    # the units as they are built: over the split forms, whose single forms no unit follows
    seams = ("x_prep/seam_launch.mojo", "x_prep/host/seam_stages.mojo")
    held = {unit: {p.relative_to(src).as_posix() for p in cs.closure(src, root, skip=seams)[0]} for unit, root in roots.items()}
    host = {"stagetests", "stagelast"}
    for rel, units in (("six", {"launchrows", "launchcensored"}), ("further", {"launchrows", "launchrowsmore", "launchcensored"}),
                       ("maps_first", {"launchlaws", "launchcensoredmaps"}), ("maps_more", {"launchlawsmore", "launchcensoredmaps"}),
                       ("maps", {"launchlaws", "launchlawsmore", "launchcensoredmaps"}),
                       ("gamma", {"launchlaws", "launchlawsmore", "launchcensoredmaps"}),
                       ("last", {"launchlawslast", "launchcensoredlast"})):
        assert {unit for unit, files in held.items() if "core/law_%s.mojo" % rel in files} == units | host, rel
    for rel in ("core/contin_laws.mojo", "core/special_tails_eval.mojo", "core/law_reads.mojo"):
        assert not [unit for unit, files in held.items() if rel in files], rel


def test_a_tail_unit_holds_its_ranges_laws_and_a_list_of_steps_holds_none():
    """Lane w1434 (2027-01-01): the tail table's three units read their laws through the tables their roots name, so an edit of a
    law's file rebuilds the one that holds its range; pce and sampling write lists of steps that the laws' unit runs, and hold no
    law's body; the laws' codes are words alone, which a key reads by name (tools/ops/mojo_words.py)."""
    from pathlib import Path
    import mojo_words
    src = Path(cs.SRC)
    m = cs.load_map()
    roots = {u["unit"]: u["root"] for u in m["units"]}
    seams = tuple(m["front"]["overlay"])  # (a unit is built over the split forms: no unit follows a single form)

    def groups(unit):
        held = {p.relative_to(src).as_posix() for p in cs.closure(src, roots[unit], skip=seams)[0]}
        assert not {"core/law_all.mojo", "core/law_reads.mojo", "core/contin_laws.mojo", "core/law_moments_all.mojo",
                    "core/dist_law_cells.mojo", "core/stats_dist_eval.mojo"} & held, unit
        assert not LAW_MOMENTS & held, unit
        return LAW_GROUPS & held
    assert groups("tails") == {"core/law_six.mojo", "core/law_further.mojo"}
    assert groups("tailsmore") == {"core/law_maps_first.mojo", "core/law_maps_more.mojo"}
    assert groups("tailslast") == {"core/law_last.mojo"}
    assert groups("pce") == groups("sampling") == set()
    for words in ("core/law_codes.mojo", "core/law_later.mojo"):
        assert mojo_words.words_table((src / words).read_text()) is not None, words


#: the moments of the laws, a file a group (core/law_moments.mojo `LawMoments`; lane w1434)
LAW_MOMENTS = {"core/law_moments_%s.mojo" % group for group in ("further", "maps", "last")}


def test_a_summary_unit_holds_its_ranges_laws_and_moments_and_statfn_none():
    """Lane w1434 (2027-01-01): each of the three units of the summaries reads the laws and the moments of its own range through the
    tables its root names; the fits' search (x_prep/stats_fit_search.mojo) evaluates a law by a stage, so unit statfn, which
    searches with it, compiles no law."""
    from pathlib import Path
    src = Path(cs.SRC)
    m = cs.load_map()
    roots = {u["unit"]: u["root"] for u in m["units"]}
    seams = tuple(m["front"]["overlay"])

    def held(unit):
        return {p.relative_to(src).as_posix() for p in cs.closure(src, roots[unit], skip=seams)[0]}
    every = {"core/law_all.mojo", "core/law_reads.mojo", "core/law_moments_all.mojo", "core/contin_laws.mojo"}
    for unit, groups, moments in (("dists", {"six", "further"}, {"further"}), ("distsmore", {"maps_first", "maps_more"}, {"maps"}),
                                  ("distslast", {"last"}, {"last"}), ("statfn", set(), set())):
        files = held(unit)
        assert not every & files, unit
        assert LAW_GROUPS & files == {"core/law_%s.mojo" % g for g in groups}, unit
        assert LAW_MOMENTS & files == {"core/law_moments_%s.mojo" % g for g in moments}, unit
    assert "x_prep/stats_fit_search.mojo" in held("statfn") and "x_prep/stats_fit_entry.mojo" not in held("statfn")


def test_an_added_law_moves_the_units_that_hold_the_later_laws_alone():
    """Lane w1434 (2027-01-01): an added law raises LAW_COUNT, and with it ST_DIST_COUNT, and adds its name (core/law_codes.mojo
    ADDING A LAW) and its derivatives' row (metricsfn/rules_laws_table.mojo). The units that read one of them are those that hold the last group's laws; every other file asks
    ST_DIST_ROOM, which no law moves. A key reads the codes by name (tools/ops/mojo_words.py), so these are the units it moves,
    beside the front and the verify runner, whose tables name every function."""
    from pathlib import Path
    src = Path(cs.SRC)
    m = cs.load_map()
    seams = tuple(m["front"]["overlay"])
    moving = re.compile(r"\b(?:LAW_COUNT|ST_DIST_COUNT|LATER_LAW_NAMES)\b")
    # (the derivative row of a law: statfit's rules differentiate its methods by it, statfn's the tests that take a law by its name)
    readers = {"core/law_later.mojo", "core/law_last.mojo", "core/law_moments_last.mojo", "metricsfn/rules_laws_table.mojo"}
    for path in src.rglob("*.mojo"):
        text = path.read_text()
        if "core.law_codes import" in text and any(
                moving.search(line.split("#")[0]) for block in re.findall(r"^from core\.law_codes import (\([^)]*\)|.*)", text, re.M)
                for line in block.splitlines()):
            readers.add(path.relative_to(src).as_posix())
    assert "core/law_all.mojo" in readers and "core/law_ranges.mojo" not in readers
    got = {u["unit"] for u in m["units"] if readers & {
        p.relative_to(src).as_posix() for p in cs.closure(src, u["root"], skip=seams)[0]}}
    assert got == {"tailslast", "distslast", "laws", "statfit", "statfn", "stagetests", "stagelast", "launchlawslast",
                   "launchcensoredlast"}


def test_no_file_takes_a_name_of_the_models_leaves_through_the_model():
    """Lane w1434 (2027-01-01): the model's description, schedules and state words stand in leaves of their own; a file that took one
    through autograd/model.mojo, which imports them for itself, would compile the whole fit for a word."""
    from pathlib import Path
    src = Path(cs.SRC)
    leaves = set()
    for leaf in ("model_description", "epoch_schedule", "fit_state_words"):
        leaves |= set(re.findall(r"^(?:def|struct|comptime) (\w+)", (src / "autograd" / (leaf + ".mojo")).read_text(), re.M))
    assert {"parse_model", "epoch_lr", "FIT_STATE_WORDS"} <= leaves
    through = []
    for path in sorted(src.rglob("*.mojo")):
        for block in re.findall(r"^\s*from autograd\.model import (\([^)]*\)|[^\n]*)", path.read_text(), re.M):
            words = {w for line in block.splitlines() for w in re.findall(r"\w+", line.split("#")[0])}
            through += ["%s: %s" % (path.relative_to(src).as_posix(), w) for w in sorted(words & leaves)]
    assert not through, through


def test_every_op_word_of_a_prep_program_has_one_unit_on_each_side():
    """Lane w962: the units' roots store, for each range of core/host_stage_ranges.mojo and core/device_launch_ranges.mojo, what
    the split forms ask them for: every unit the two forms name has a root that calls a `*_stages_put` / `*_launches_put` of a
    file of its own families, and the tails behind the table (the KS tests', the scorecard's) are asked of the unit whose root
    stores them."""
    from pathlib import Path
    src = Path(cs.SRC)
    for form, prefix, tail, put in (
            ("x_prep/host/seam_stages.mojo", "STAGE", "HOST_STAGE_KS_TAIL", "ks_tail_stage_put("),
            ("x_prep/host/seam_stages.mojo", "STAGE", "HOST_STAGE_SCORE_TAILS", "score_tail_stage_put("),
            ("x_prep/seam_launch.mojo", "LAUNCH", "DEVICE_LAUNCH_KS_TAIL", "ks_tail_launch_put("),
            ("x_prep/seam_launch.mojo", "LAUNCH", "DEVICE_LAUNCH_SCORE_TAILS", "score_tail_launches_put(")):
        text = (src / "capi/split/front" / form).read_text()
        asked = re.findall(r"split_unit_seam\(SPLIT_UNIT_(%s\w+)," % prefix, text)
        roots = {p.stem[len("unit_"):] for p in (src / "capi/split").glob("unit_%s*.mojo" % prefix.lower())}
        assert len(asked) == len(set(asked)) and {name.lower() for name in asked} == roots, form
        for name in asked:
            root = (src / "capi/split" / ("unit_%s.mojo" % name.lower())).read_text()
            assert re.search(r"_(?:stages|launches)_put[\[(]", root), name
        holder = re.search(r"%s:\s+_ = split_unit_seam\(SPLIT_UNIT_(\w+)," % tail, text).group(1).lower()
        holders = [r for r in roots if put in (src / "capi/split" / ("unit_%s.mojo" % r)).read_text()]
        assert holders == [holder], form


def test_the_route_refusal_names_every_routed_table_once():
    """Lane w1423: core/function_route_rows.mojo is joined by hand when families merge. Every rows file it imports is asked
    once, routes once, and its tables are named exactly once in the refusal that lists what is routed (a join had named some
    twice or three times and the bandits' never). F6a's rows file is named by its two ABI words instead of a tables word."""
    text = (Path(cs.SRC) / "core/function_route_rows.mojo").read_text()
    head, body = text.split("def function_rows_route(", 1)
    head = "\n".join(line.split("#", 1)[0] for line in head.splitlines())
    dispatch, refusal = body.split("return FunctionRoute.refused(", 1)
    assert refusal.count("FUNCTION_ROUTE_OWN_TABLES") == 1
    refusal = refusal.replace("FUNCTION_ROUTE_OWN_TABLES", "FN_METRICS_ROUTE_TABLES")
    named = re.findall(r"\b(?:FN_\w+_ROUTE_TABLES|CONF_FN_ABI|RS_FN_ABI)\b", refusal)
    imported = set(re.findall(r"\bFN_\w+_ROUTE_TABLES\b", head)) | {"CONF_FN_ABI", "RS_FN_ABI"}
    assert sorted(named) == sorted(imported)
    rows = set(re.findall(r"\bfn_(\w+)_route_serves\b", head))
    assert {"FN_%s_ROUTE_TABLES" % row.upper() for row in rows if row != "f6a"} == imported - {"CONF_FN_ABI", "RS_FN_ABI"}
    pairs = re.findall(r"if fn_(\w+)_route_serves\(table\):[^\n]*\n\s+return fn_(\w+)_route\(table\)", dispatch)
    assert sorted(asked for asked, _ in pairs) == sorted(rows)
    assert all(asked == answered for asked, answered in pairs)


def test_the_library_build_key_moves_with_a_code_edit_of_a_build_step_and_not_with_a_comment(tmp_path, monkeypatch):
    import shutil
    import core_reach
    for rel in cs.KEY_TOOLCHAIN + cs.KEY_BUILD:
        if (cs.REPO / rel).is_file():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cs.REPO / rel, tmp_path / rel)
    monkeypatch.setattr(core_reach, "REPO", tmp_path)
    monkeypatch.setattr(cs, "_cc_identity", lambda: "cc 1")
    flags = ["--target-cpu", "x86-64-v3"]
    base = core_reach.build_common("host", "identical", flags)
    script = tmp_path / "tools/ops/capi_build.sh"
    text = script.read_bytes()
    script.write_bytes(text.replace(b"\n# --split [--split-args", b"\n# --SPLIT [--split-args") + b"\n# more\n")
    assert core_reach.build_common("host", "identical", flags) == base
    script.write_bytes(text.replace(b"\nsplit=0\n", b"\nsplit=1\n"))
    assert core_reach.build_common("host", "identical", flags) != base


def test_the_architecture_is_read_from_both_forms_of_the_amd_triple_and_from_the_ptx_target(tmp_path, monkeypatch):
    # neither platform's host ISA baseline (a disassembler over real code) is under test here
    monkeypatch.setattr(cs.sys, "platform", "none")

    def problems(data, target):
        path = tmp_path / "unit.so"
        path.write_bytes(b"\x00" + data + b"\x00")
        return cs.library_target_problems(path, target), cs.ARCHS_READ[str(path)]
    assert problems(b"amdgpu9.42-amd-amdhsa-unknown-gfx942", "gfx942") == ([], ["gfx942"])  # Mojo 1.2.0
    assert problems(b"amdgcn-amd-amdhsa--gfx942", "gfx942") == ([], ["gfx942"])
    assert problems(b".target sm_80, debug", "sm_80") == ([], ["sm_80"])
    # another architecture's device code is refused, and a refusal text naming one is not device code
    assert problems(b"amdgpu9.0a-amd-amdhsa-unknown-gfx90a", "gfx942")[0]
    assert problems(b"amdgpu9.42-amd-amdhsa-unknown-gfx942", "sm_80")[0]
    assert problems(b"this build serves sm_80, sm_89 and gfx942", "gfx942") == ([], [])


def test_compile_error_lines_name_each_error_once(tmp_path):
    import capi_split
    log = tmp_path / "u.log"
    log.write_text("/a/b/stage/x_decomp/als_run.mojo:227:27: error: invalid call to 'topn_desc'\n  code\n"
                   "/a/b/stage/x_decomp/als_run.mojo:227:27: error: invalid call to 'topn_desc'\n"
                   "max/gpu/host/device_context.mojo:3579:13: note: constraint failed: argument #5\n"
                   "x.mojo:1:1: warning: old\n")
    got = capi_split.compile_error_lines(log)
    assert got == ["x_decomp/als_run.mojo:227:27: error: invalid call to 'topn_desc'",
                   "host/device_context.mojo:3579:13: note: constraint failed: argument #5"]
    (tmp_path / "e.log").write_text("killed\n")
    assert "no error line" in capi_split.compile_error_lines(tmp_path / "e.log")[0]
    assert "could not be read" in capi_split.compile_error_lines(tmp_path / "gone.log")[0]
