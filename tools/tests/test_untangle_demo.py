# SPDX-License-Identifier: Apache-2.0
"""lane w622-untangle-hubs (2026-12-21): tools/ops/untangle_demo.py, the measured demonstration that a routine edit
rebuilds few libraries (AGENTS.md part 5 "Compilation and verification are untangled"), and the leaf rules it relies
on. PINS THE CEILINGS: the libraries each routine edit may rebuild, so a hub that comes back fails here first (lower a
ceiling when the demonstration prints that it is under it; never raise one without the change that needs it). Pure:
the demonstration itself (staged trees, the generators, the keys) is the orchestrator's run
(bash tools/ops/untangle_demo.sh).

    python3 -m pytest -q tools/tests/test_untangle_demo.py
"""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DEMO = _load("untangle_demo")
GEN = _load("gen_member_schema")
SPLIT = _load("capi_split")


def test_the_ceilings_are_pinned():
    # the numbers this lane promises (by its reading of the key code; the demonstration measures them). Before it:
    # param 3 (the same), estimator 21 or more (the 19 libraries of the generated index, the front, the owner, and
    # every unit holding an estimator after it: rows are named by table index; audit w622a), family 29 (all 28 units
    # and the front), notice 16 (core/member_notices.mojo's 15 and the front)
    assert {k: sorted(v) for k, v in DEMO.CEILINGS.items()} == {
        "param": ["evidence", "front", "linear"],
        "estimator": ["evidence", "front", "index", "linear"],
        "family": ["evidence", "front"],
        "family_unit": sorted(DEMO.FAMILY_MAP_LIBRARIES | {"front", "index"}),
        "notice": sorted(DEMO.NOTICE_TEXT_LIBRARIES | {"front"}),
        # lane w1371: a new operation of the resident store; before it all 123 libraries (core/transport_abi.mojo)
        "device_op": ["prep"],
    }
    assert len(DEMO.CEILINGS["param"]) == 3 and len(DEMO.CEILINGS["estimator"]) == 4
    # (2026-12-27: 25 while the admission's and the splitters' split forms held the whole family map; 12 with the
    # resolver, the front and the index unit now)
    assert len(DEMO.CEILINGS["family"]) == 2 and len(DEMO.CEILINGS["family_unit"]) == 14
    # (lane w755: the renderer left decomposition, trees and stats, which wanted a category or one text of it only:
    # core/member_notice_category.mojo; 2026-12-27: it left formats, lmcausal and nnrt with core/member_state_mint.mojo)
    assert len(DEMO.CEILINGS["notice"]) == 5 and not {"decomposition", "trees", "stats", "formats", "lmcausal",
                                                       "nnrt"} & DEMO.CEILINGS["notice"]
    assert set(DEMO.SCENARIOS) == set(DEMO.EDITS) == set(DEMO.CEILINGS)


def test_the_verdict_fails_only_over_the_ceiling():
    ok, line = DEMO.verdict("param", ["front", "linear"])
    assert ok and "under the ceiling" in line and "evidence" in line
    ok, line = DEMO.verdict("param", ["front", "linear", "evidence"])
    assert ok and "under the ceiling" not in line
    ok, line = DEMO.verdict("param", ["front", "linear", "trees"])
    assert not ok and "OVER THE CEILING: trees" in line


def _tree(tmp_path):
    """The files the scenario edits read, copied from the checkout."""
    for rel in (DEMO.SCHEMA_FILE, DEMO.TABLE_ORDER, DEMO.FAMILY_COUNT, DEMO.NOTICE_TEXT, "tools/ops/capi_units.json",
                "src/core/member_families.mojo"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp_path / rel)
    return tmp_path


def test_the_param_edit_adds_one_keyword_parameter_to_one_estimator(tmp_path):
    tree = _tree(tmp_path)
    before = [e for e in json.loads((ROOT / DEMO.SCHEMA_FILE).read_text())["estimators"]]
    DEMO.edit_param(tree)
    after = json.loads((tree / DEMO.SCHEMA_FILE).read_text())["estimators"]
    assert [e["name"] for e in after] == [e["name"] for e in before]
    ridge = [e for e in after if e["name"] == DEMO.ESTIMATOR][0]
    old = [e for e in before if e["name"] == DEMO.ESTIMATOR][0]
    assert [p["name"] for p in ridge["params"]] == [p["name"] for p in old["params"]] + [DEMO.DEMO_PARAM["name"]]
    assert ridge["signature"].index(DEMO.DEMO_PARAM["name"]) > ridge["signature"].index("*")
    assert [e for e in after if e["name"] != DEMO.ESTIMATOR] == [e for e in before if e["name"] != DEMO.ESTIMATOR]


def test_the_estimator_edit_adds_one_internal_estimator_after_ridge(tmp_path):
    tree = _tree(tmp_path)
    DEMO.edit_estimator(tree)
    names = [e["name"] for e in json.loads((tree / DEMO.SCHEMA_FILE).read_text())["estimators"]]
    assert names.count(DEMO.DEMO_ESTIMATOR) == 1 and names.index(DEMO.DEMO_ESTIMATOR) == names.index(DEMO.ESTIMATOR) + 1
    # (audit w622a) and appended to the table's order, so it takes the next index and no other index moves
    base, appended = GEN.read_table_order(tree / DEMO.TABLE_ORDER)
    _base0, appended0 = GEN.read_table_order(ROOT / DEMO.TABLE_ORDER)
    assert base == _base0 and appended == appended0 + [DEMO.DEMO_ESTIMATOR]


def test_the_table_order_is_append_only(monkeypatch):
    # audit w622a: the estimators the order file names go to the END of the table, the rest keep file order, and a
    # base that is not their count (an estimator added in its family's file only) is refused
    est = [{"name": n} for n in ("A", "New", "B", "C")]
    problems = []
    monkeypatch.setattr(GEN, "problem", lambda where, text: problems.append(text))
    monkeypatch.setattr(GEN, "read_table_order", lambda path=None: (3, ["New"]))
    assert [e["name"] for e in GEN.table_order(est)] == ["A", "B", "C", "New"] and not problems
    monkeypatch.setattr(GEN, "read_table_order", lambda path=None: (3, []))
    assert [e["name"] for e in GEN.table_order(est)] == ["A", "New", "B", "C"] and "base is 3" in problems[-1]
    monkeypatch.setattr(GEN, "read_table_order", lambda path=None: (3, ["New", "Gone"]))
    GEN.table_order(est)
    assert "Gone" in problems[-1]
    monkeypatch.setattr(GEN, "read_table_order", lambda path=None: (None, None))
    assert [e["name"] for e in GEN.table_order(est)] == ["A", "New", "B", "C"]


def test_the_checked_in_order_file_reads():
    base, appended = GEN.read_table_order(ROOT / DEMO.TABLE_ORDER)
    assert isinstance(base, int) and base > 0 and len(set(appended)) == len(appended)


def _sources():
    return {str(p.relative_to(ROOT / "src")): p.read_text(errors="replace") for p in (ROOT / "src").rglob("*.mojo")}


def test_the_tangle_does_not_come_back():
    # audit w622a: static pins that fail when a hub returns (the demonstration measures; these read the tree)
    src = _sources()
    # the family record is closed: a family appended to it (instead of a leaf) rebuilds every unit
    record = src["core/member_families.mojo"]
    numbers = [int(n) for name, n in SPLIT.FAMILY_RE.findall(record) if name != "COUNT"]
    assert max(numbers) == 79, "a family number appended to core/member_families.mojo: make it a leaf"
    # the notice record is closed at 31: a code appended to it (instead of a leaf) rebuilds its 15 libraries
    codes = [int(n) for n in re.findall(r"^comptime MEMBER_NOTICE_(?!WORDS\b)\w+ = (\d+)",
                                        src["core/member_notices.mojo"], re.M)]
    assert codes and max(codes) <= 31, "a notice code appended to core/member_notices.mojo: make it a leaf"
    # the count and the index leaves have their only importers
    imp = lambda module: sorted(k for k, t in src.items() if ("from %s import" % module) in t)
    assert all(k.startswith("checks/") for k in imp("core.member_family_count"))
    # (the second since db65b46e49, 2026-12-28: it makes a linear model by its index, a compile-time constant, which is what
    # the leaf is for. The leaf imports nothing and its bytes stay when an estimator is added, and the file is compiled by
    # the meta unit alone, which holds the leaf through the first importer: no library gained it)
    assert imp("core.member_schema_index_names") == ["ensemble/meta_admit_causal.mojo", "ensemble/nested_start_entry.mojo"]
    assert imp("ensemble.nested_start_entry") == ["capi/split/unit_meta.mojo", "core/seam_meta_state.mojo"]
    assert json.loads((OPS / "capi_units.json").read_text())["front"]["overlay"]["core/seam_meta_state.mojo"] == (
        "capi/split/front/core/seam_meta_state.mojo")  # (a split build stages this form over it: no import of the entry)
    assert "import" not in src["core/member_schema_index_names.mojo"].split('"""')[2]
    # every SCHEMA_INDEX_* named in src/ is one the generator writes (INDEX_NAMES)
    written = {"SCHEMA_INDEX_" + GEN.c_name(n) for n in GEN.INDEX_NAMES}
    used = {m for k, t in src.items() if k != "core/member_schema_index_names.mojo"
            for m in re.findall(r"\bSCHEMA_INDEX_[A-Z0-9_]+\b", t)}
    assert used <= written, sorted(used - written)
    # no library source compiles the generated table (SCHEMA_ESTIMATOR_COUNT, SCHEMA_HASH) but the C root and checks
    assert all(k == "capi/mojolearn_core_capi.mojo" or k.startswith("checks/") for k in imp("core.member_schema_table"))


def test_the_family_edit_is_a_leaf_the_readers_find(tmp_path):
    tree = _tree(tmp_path)
    assert "comptime MEMBER_FAMILY_COUNT = %d\n" % DEMO.FAMILY_NUMBER in (ROOT / DEMO.FAMILY_COUNT).read_text()
    DEMO.edit_family(tree)
    record = (ROOT / "src/core/member_families.mojo").read_text()
    assert (tree / "src/core/member_families.mojo").read_text() == record  # the record does not move
    names = {int(n): name for text in SPLIT.family_record_texts(tree / "src")
             for name, n in SPLIT.FAMILY_RE.findall(text) if name != "COUNT"}
    assert names[DEMO.FAMILY_NUMBER] == "UNTANGLE_DEMO"
    assert "MEMBER_FAMILY_%d" % DEMO.FAMILY_NUMBER not in record and DEMO.FAMILY_NUMBER not in {
        int(n) for name, n in SPLIT.FAMILY_RE.findall(record) if name != "COUNT"}
    with pytest.raises(SystemExit):
        DEMO.edit_family(tree)  # a second leaf of that name is refused


def test_the_family_unit_edit_gives_the_number_to_one_unit(tmp_path):
    tree = _tree(tmp_path)
    DEMO.edit_family_unit(tree)
    m = json.loads((tree / "tools/ops/capi_units.json").read_text())
    holders = [u["unit"] for u in m["units"] if DEMO.FAMILY_NUMBER in u.get("families", [])]
    assert holders == [DEMO.FAMILY_UNIT]


def test_the_notice_edit_is_a_leaf_the_renderer_names(tmp_path):
    tree = _tree(tmp_path)
    assert (ROOT / DEMO.NOTICE_TEXT).read_text().count(DEMO.NOTICE_ANCHOR + "\n") == 1
    DEMO.edit_notice(tree)
    assert "from core.member_notice_code_untangle_demo import MEMBER_NOTICE_UNTANGLE_DEMO\n" in (
        tree / DEMO.NOTICE_TEXT).read_text()
    record = (ROOT / "src/core/member_notices.mojo").read_text()
    assert "= %d\n" % DEMO.NOTICE_CODE not in record  # the code is free in the record


def test_the_device_op_edit_is_a_leaf_the_store_alone_names(tmp_path):
    # lane w1371: the number, the count and the shape of a new operation are a leaf, the count leaf and the answering
    # store's schema; core/transport_abi.mojo, which every library compiles, does not move
    tree = tmp_path
    for rel in (DEMO.XP_DEV_COUNT, DEMO.XP_DEV_SCHEMA, "src/core/transport_abi.mojo"):
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tree / rel)
    schema = (ROOT / DEMO.XP_DEV_SCHEMA).read_text()
    assert schema.count(DEMO.XP_DEV_ANCHOR) == 1 and schema.count(DEMO.XP_DEV_END) == 1
    assert "comptime XP_DEV_OPERATION_END = %d\n" % DEMO.XP_DEV_NUMBER in (ROOT / DEMO.XP_DEV_COUNT).read_text()
    DEMO.edit_device_op(tree)
    assert (tree / "src/core/transport_abi.mojo").read_text() == (ROOT / "src/core/transport_abi.mojo").read_text()
    assert "comptime XP_DEV_UNTANGLE_DEMO = %d\n" % DEMO.XP_DEV_NUMBER in (tree / DEMO.XP_DEV_LEAF).read_text()
    assert "comptime XP_DEV_OPERATION_END = %d\n" % (DEMO.XP_DEV_NUMBER + 1) in (tree / DEMO.XP_DEV_COUNT).read_text()
    edited = (tree / DEMO.XP_DEV_SCHEMA).read_text()
    assert "from core.xp_dev_untangle_demo import XP_DEV_UNTANGLE_DEMO\n" in edited
    assert "    if op == XP_DEV_UNTANGLE_DEMO:\n        return (0, 1)\n" + DEMO.XP_DEV_END in edited
    with pytest.raises(SystemExit):
        DEMO.edit_device_op(tree)  # a second leaf of that name is refused


def test_only_a_module_that_renders_notices_imports_the_renderer():
    # lane w755: a category number or a fixed text comes from core/member_notice_category.mojo; an importer of
    # core/member_notice_text.mojo that names none of its functions puts a library behind every new notice code
    # (audit w1141a: member_notice_texts_named and member_notice_words_told render too; member_notice_beside only says
    # whether there is something to render, so it is taken beside a function that does, never alone)
    renders = re.compile(r"member_notice_texts(?:_named)?|member_notices_render(?:_named)?|member_notice_words_told"
                         r"|MemberNoticeTexts")
    taken = re.compile(r"^from core\.member_notice_text import (?:\(([^)]*)\)|([^\n#(]+))", re.M)
    for rel, text in _sources().items():
        for several, one in taken.findall(text):
            names = [n for n in (n.strip() for n in (several or one).split(",")) if n]
            others = [n for n in names if not renders.fullmatch(n)]
            assert not others or (others == ["member_notice_beside"] and len(names) > 1), (
                "%s imports %s from the renderer" % (rel, ", ".join(others)))
    leaf = (ROOT / "src/core/member_notice_category.mojo").read_text()
    assert not re.search(r"^\s*(?:from|import) ", leaf.split('"""')[2], re.M)  # it imports nothing


def test_the_modules_cut_out_of_a_hub_reach_no_hub():
    # lane w755a: each module below was taken out of a hub so that a library can hold it alone; it reaches (function
    # imports and package initializers included: the build key's own walk) none of what it was cut from
    cut = {"core/meta_fitted_copy_late.mojo": ("core/member_meta_archive.mojo", "core/archive_member_entry.mojo",
                                               "core/member_host_door.mojo", "core/meta_fitted_copy.mojo"),
           "core/member_schema_state.mojo": ("core/forest_class_names.mojo", "core/member_forget_point.mojo"),
           "core/member_labels_types.mojo": ("core/member_present.mojo", "core/member_schema_run.mojo"),
           "core/member_forget_point.mojo": ("core/member_host_door.mojo",)}
    for rel, never in cut.items():
        order, _missing = SPLIT.closure(ROOT / "src", rel)
        reached = {p.relative_to(ROOT / "src").as_posix() for p in order}
        assert len(reached) > 1 and not reached & set(never), (rel, sorted(reached & set(never)))
    # the trees library copies a fitted state through the leaf only (the direct walk is the archive's)
    ensemble = (ROOT / "src/ensemble/ensemble_member.mojo").read_text()
    assert "from core.meta_fitted_copy_late import meta_fitted_copy_late" in ensemble
    assert not re.search(r"^\s*from core\.(?:meta_fitted_copy|member_meta_archive|member_state_ops) import", ensemble, re.M)


def test_no_library_takes_a_hub_back_for_one_name():
    # 2026-12-27: the import lines that keep a hub out of a library (the module on the left may import none of the hubs
    # on the right: read directly, since the single forms of the seams reach every family)
    hubs = {
        "core/member_host_make.mojo": ("member_host_door", "member_state_ops", "member_meta_archive"),
        "core/member_host_params.mojo": ("member_host_door", "member_state_ops", "member_meta_archive"),
        "core/member_state_mint.mojo": ("member_host_door", "member_state_ops", "member_meta_archive", "meta_fitted_copy",
                                        "member_notice_text"),
        "core/meta_children.mojo": ("member_host_door", "member_state_ops", "member_meta_archive"),
        "core/gp_kernel_states.mojo": ("member_host_door",),
        "core/member_param_tree.mojo": ("member_host_door",),
        "core/archive_load_state.mojo": ("member_host_door",),
        "core/seam_host_forest.mojo": ("member_host_door",),
        "capi/split/front/core/seam_host_forest.mojo": ("member_host_door",),
        "capi/split/front/core/seam_meta_walk.mojo": ("meta_fitted_copy", "member_meta_archive"),
        "ensemble/host_forest_admit.mojo": ("member_host_door",),
        "tokenizer/corpus_entry.mojo": ("member_host_door",),
        "autograd/import_entry_nn2b2.mojo": ("member_state_ops",),
        "formats/h5ad_entry.mojo": ("member_state_ops",),
        "transformer/causal_blocks_result.mojo": ("member_state_ops",),
        "core/split_unit.mojo": ("member_schema_types",),
        "core/fn_entry_kit.mojo": ("member_schema_types", "member_schema_text"),
        "capi/split/front/core/seam_admit.mojo": ("split_unit_map_families",),
        "capi/split/front/core/seam_split.mojo": ("split_unit_map_families",),
    }
    for rel, never in hubs.items():
        text = (ROOT / "src" / rel).read_text()
        for hub in never:
            assert not re.search(r"^\s*from core\.%s import" % hub, text, re.M), "%s imports core/%s.mojo" % (rel, hub)
    # a mint that is handed no walk still publishes it before a state that holds states enters the table: the single
    # library directly, a split one by opening the meta unit, whose HELLO publishes it
    mint = (ROOT / "src/core/member_state_mint.mojo").read_text()
    assert mint.index("                seam_meta_walk_publish()\n") < mint.index("        handle = member_state_mint(")
    publish = "member_late_publish(META_WALK_COPY_LATE_KEY, meta_walk_copy_v1)\n"
    assert publish in (ROOT / "src/core/seam_meta_walk.mojo").read_text()
    root = (ROOT / "src/capi/split/unit_meta.mojo").read_text()
    hello = root[root.index("    if operation == SPLIT_OP_HELLO:"):root.index("    elif operation == SPLIT_OP_REFUSAL:")]
    assert publish in hello
    assert "split_unit_entry(SPLIT_UNIT_META)" in (
        ROOT / "src/capi/split/front/core/seam_meta_walk.mojo").read_text()


# ---- THE EXAMPLE EDITS of docs/ARCHITECTURE.md (lane w1111)

def test_the_example_edits_are_the_architecture_files_table():
    text = (ROOT / "docs" / "ARCHITECTURE.md").read_text()
    table = text[text.index("| Example edit | Outcome |"):]
    rows = [line.split("|")[1].strip() for line in table.splitlines()[2:] if line.startswith("|")]
    assert rows == [e.words for e in DEMO.HEALTH.values()]
    assert not set(DEMO.HEALTH) & set(DEMO.SCENARIOS)


def _example_tree(tmp_path):
    """The files the example edits read, copied from the checkout."""
    for rel in [DEMO.RIDGE_FILE, DEMO.FFT_FILE, DEMO.FAST_FILE, DEMO.FIXTURE_FILE, DEMO.LAW_CASES, DEMO.LAW_CODES,
                DEMO.LAW_BODY, DEMO.LAW_RULES, DEMO.LAW_NAMES, DEMO.LAW_MOMENTS, *{row[0] for row in DEMO.LAW_LISTS}, DEMO.TEST_FILE, DEMO.TEMPLATES_FILE, DEMO.SCHEMA_FILE,
                DEMO.ABI_TOPIC, DEMO.BODY_FILE, DEMO.READS_FILE, DEMO.GUARD_FILE, DEMO.HOST_DOOR_FILE,
                "tools/ops/adapter_templates/__init__.py"] + [rel % DEMO.LAW for rel in DEMO.LAW_SCHEMAS]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp_path / rel)
    return tmp_path


def _changed(tree):
    """The files of TREE that are not the checkout's."""
    out = []
    for p in sorted(q for q in tree.rglob("*") if q.is_file()):
        rel = p.relative_to(tree).as_posix()
        if not (ROOT / rel).is_file() or (ROOT / rel).read_bytes() != p.read_bytes():
            out.append(rel)
    return out


@pytest.mark.parametrize("name, files", [
    ("ridge", [DEMO.RIDGE_FILE]),
    ("schema", [DEMO.SCHEMA_FILE]),
    ("fft_rule", [DEMO.FFT_FILE]),
    ("fast_kernel", [DEMO.FAST_FILE]),
    ("abi_word", [DEMO.ABI_TOPIC]),
    ("device_body", [DEMO.BODY_FILE]),
    ("reads_row", [DEMO.READS_FILE]),
    ("guard", [DEMO.GUARD_FILE]),
    ("door_body", [DEMO.HOST_DOOR_FILE]),
    ("fixture", [DEMO.FIXTURE_FILE]),
    ("verify_test", [DEMO.NEW_TEST_FILE]),
    ("distribution", [DEMO.LAW_CODES, DEMO.LAW_BODY, DEMO.LAW_RULES, DEMO.NEW_LAW_CASES, DEMO.LAW_NAMES, DEMO.LAW_MOMENTS]
     + sorted({row[0] for row in DEMO.LAW_LISTS}) + [rel % DEMO.NEW_LAW for rel in DEMO.LAW_SCHEMAS]),
    ("language", [DEMO.TEMPLATE_FILE, DEMO.TEMPLATES_FILE, "untangledemo/package.txt"])])
def test_an_example_edit_changes_its_own_files_only(tmp_path, name, files):
    # each edit still finds its place in this checkout (an anchor that moved fails here, before the merge check)
    tree = _example_tree(tmp_path)
    DEMO.HEALTH[name].make(tree)
    assert _changed(tree) == sorted(files)
    for rel in files:
        if rel.endswith(".json"):
            json.loads((tree / rel).read_text())


def test_the_edited_files_are_code_the_keys_read_and_the_fast_one_is_marked():
    # an edit of a comment would move no key and show nothing (lane w1119: the FFT rule's line is found by the comment at its
    # end, so what is compared is the line's code)
    for rel, old, new in ((DEMO.RIDGE_FILE, DEMO.RIDGE_OLD, DEMO.RIDGE_NEW), (DEMO.FFT_FILE, DEMO.FFT_OLD, DEMO.FFT_NEW),
                          (DEMO.FAST_FILE, DEMO.FAST_OLD, DEMO.FAST_NEW)):
        line = [x for x in (ROOT / rel).read_text().splitlines(True) if old in x]
        assert len(line) == 1, rel
        assert line[0].split("#")[0].strip() != line[0].replace(old, new).split("#")[0].strip(), rel
    import fast_only_lint
    assert fast_only_lint.MARKER in (ROOT / DEMO.FAST_FILE).read_text().splitlines()[:4]
    # the added test and the added distribution are new names, the fixture one that tests do read
    assert not (ROOT / DEMO.NEW_TEST_FILE).exists() and not (ROOT / (DEMO.LAW_SCHEMAS[0] % DEMO.NEW_LAW)).exists()
    VD = _load("verify_data")
    index = VD.index()
    names = [raw.split(b"\n", 1)[0].decode() for raw in index["fixtures"]]
    assert names.index(DEMO.FIXTURE) in index["named"] if VD.fixture_reads(index) else False


def _facts(build, groups, reaches=None, runs=None, reads=None, tests=None, named=None, readers=()):
    return {"recorded": len(tests or {}), "build": build, "groups": groups, "reaches": reaches or {}, "runs": runs or {}, "reads": reads or {},
            "tests": tests or {}, "named": named or {t: [t.split(":")[0]] for t in tests or {}}, "readers": list(readers)}


def test_the_counts_separate_what_is_related_to_the_edit():
    tests = {"linear: Ridge": "1", "meta: Pipeline": "2", "meta: of Ridge": "3", "trees: Forest": "4", "signal: SHT": "5"}
    named = {"linear: Ridge": ["linear"], "meta: Pipeline": ["meta"], "meta: of Ridge": ["meta", "linear"],
             "trees: Forest": ["trees"], "signal: SHT": ["signal"]}
    clean = _facts({"front": "f", "linear": "l", "meta": "m", "trees": "t"},
                   {"linear": "1", "meta": "2", "trees": "3", "signal": "4"},
                   reaches={"meta": ["linear"]}, reads={"trees": ["shared"], "signal": [DEMO.FIXTURE]},
                   tests=tests, named=named, readers=["signal: SHT"])
    after = _facts({"front": "f", "linear": "L", "meta": "m", "trees": "T"},
                   {"linear": "x", "meta": "x", "trees": "x", "signal": "4"}, reaches={"meta": ["linear"]},
                   tests=dict(tests, **{"linear: Ridge": "x", "meta: of Ridge": "x", "trees: Forest": "x"}), named=named)
    got = DEMO.health_of("ridge", clean, after)
    assert got == {"libraries": ["linear", "trees"], "libraries_unrelated": ["trees"],
                   "groups": ["linear", "meta", "trees"], "groups_unrelated": ["trees"],
                   "tests": ["linear: Ridge", "meta: of Ridge", "trees: Forest"], "tests_unrelated": ["trees: Forest"]}
    assert ("2 libraries rebuilt, 1 unrelated: trees; 3 verify groups invalidated, 1 unrelated: trees; 3 verify tests run "
            "again, 1 unrelated") in DEMO.health_line("ridge", got)
    # a fixture's change: a group that reads it is related, no library is; and a test that reads it
    after = _facts(clean["build"], dict(clean["groups"], signal="y", trees="y"),
                   tests=dict(tests, **{"signal: SHT": "y", "trees: Forest": "y"}), named=named)
    got = DEMO.health_of("fixture", clean, after)
    assert got["libraries"] == [] and got["groups"] == ["signal", "trees"] and got["groups_unrelated"] == ["trees"]
    assert got["tests"] == ["signal: SHT", "trees: Forest"] and got["tests_unrelated"] == ["trees: Forest"]


def test_an_edit_of_the_call_core_is_related_to_every_group():
    # lane w1427: the host door runs every test and the resident store carries any test's device arrays, so every group's
    # key must hold them: the groups and tests such an edit moves are its own, never "unrelated"
    tests = {"linear: Ridge": "1", "trees: Forest": "2"}
    clean = _facts({"front": "f", "prep": "p", "linear": "l"}, {"linear": "1", "trees": "2"}, tests=tests)
    moved_tests = {t: "x" for t in tests}
    for name, library in (("door_body", "front"), ("device_body", "prep")):
        assert DEMO.HEALTH[name].every_group
        after = _facts(dict(clean["build"], **{library: "moved"}), {"linear": "x", "trees": "x"}, tests=moved_tests)
        got = DEMO.health_of(name, clean, after)
        assert got["libraries"] == [library] and got["libraries_unrelated"] == []
        assert got["groups"] == ["linear", "trees"] and got["groups_unrelated"] == []
        assert got["tests"] == sorted(tests) and got["tests_unrelated"] == []
    # every other edit is some family's: a group that is not of it and names nothing of it is unrelated
    assert [n for n, e in DEMO.HEALTH.items() if e.every_group] == ["device_body", "door_body"]
    after = _facts(dict(clean["build"], linear="moved"), {"linear": "x", "trees": "x"}, tests=moved_tests)
    got = DEMO.health_of("ridge", clean, after)
    assert got["groups_unrelated"] == ["trees"] and got["tests_unrelated"] == ["trees: Forest"]


def test_a_word_nobody_reads_must_move_nothing_and_the_readers_of_any_law_are_of_the_laws():
    # lane w1427: HEALTH abi_word appends a word to a module of words, which a key reads by the names a library's files
    # import (tools/ops/mojo_words.py): it must move nothing, and whatever it does move is unrelated
    example = DEMO.HEALTH["abi_word"]
    assert example.libraries == () and example.groups == () and not example.every_group
    assert not any(example.related(u) for u in ("front", "nnmodels", "series", "meta"))
    import mojo_words
    text = (ROOT / DEMO.ABI_TOPIC).read_text()
    before, after = mojo_words.words_table(text), mojo_words.words_table(text + DEMO.ABI_WORD)
    assert before is not None and after is not None
    assert set(after["names"]) - set(before["names"]) == {"MEMBER_UNTANGLE_DEMO"}
    for name in before["names"]:
        assert mojo_words.words_digest(after, [name]) == mojo_words.words_digest(before, [name]), name
    # the two units that take ANY law by its code are of the laws (by the importers of core/law_codes.mojo); the unit
    # that compiles the verify runner, and with it the table of every function, is not
    assert DEMO._of_the_laws("pce") and DEMO._of_the_laws("sampling") and DEMO._of_the_laws("distsmore")
    assert not DEMO._of_the_laws("evidence") and not DEMO._of_the_laws("linear")
    src = ROOT / "src"
    assert "law_code, law_row, law_shape_count" in (src / "pce/pulls.mojo").read_text()
    assert "from core.dist_law_words import" in (src / "sampling/density.mojo").read_text()
    assert "from core.law_codes import" in (src / "core/dist_law_words.mojo").read_text()


def test_a_tests_key_holds_the_libraries_its_last_run_opened_and_without_a_record_every_one_it_could():
    # (lane w1114) the key a column decides a test by, from sources (tools/release_changed.py THE TESTS OF A CHANGED UNIT)
    rows = {u: {"product_key": "p" + u, "front_key": "f", "run_key": "r" + u, "seam_reach": reach}
            for u, reach in (("meta", ["linear", "trees"]), ("linear", []), ("trees", []))}

    def moved(change, opened, unit="meta", part="d"):
        after = {u: dict(row) for u, row in rows.items()}
        change(after)
        return DEMO.test_key(rows, unit, "d", opened) != DEMO.test_key(after, unit, part, opened)
    assert moved(lambda r: r["linear"].update(product_key="x"), None) and moved(
        lambda r: r["linear"].update(product_key="x"), ["linear", "meta"])
    assert not moved(lambda r: r["linear"].update(product_key="x"), ["meta"])
    assert moved(lambda r: r["linear"].update(product_key="x"), ["meta", "a unit there is not"])   # (no record then)
    for opened in (None, [], ["trees"]):
        assert moved(lambda r: r["meta"].update(product_key="x"), opened)                 # its own library
        assert moved(lambda r: r["meta"].update(front_key="x"), opened)                   # what runs and judges it
        assert moved(lambda r: None, opened, part="its row, a fixture, a reference")      # its own data
        assert not moved(lambda r: None, opened)


def test_a_count_over_its_record_fails_and_one_under_it_is_said():
    counts = {n: dict.fromkeys(DEMO.HEALTH_COUNTS, 2) for n in DEMO.HEALTH}
    recorded = {n: dict(c) for n, c in counts.items()}
    assert DEMO.health_problems(counts, recorded) == ([], [])
    counts["ridge"]["libraries_unrelated"] = 3
    counts["fixture"]["groups"] = 1
    del recorded["language"]
    recorded["gone"] = dict(counts["ridge"])
    problems, notes = DEMO.health_problems(counts, recorded)
    assert problems == ["HEALTH ridge: 3 libraries unrelated, the record says 2"]   # a grown count, and nothing else
    assert [n.split(":")[0] for n in notes] == ["fixture", "language", "gone"] and notes[0].startswith("fixture: 1 groups")
    # a record written before the tests were counted: its counts are held to, and the missing ones said
    recorded = {n: {w: 2 for w in DEMO.HEALTH_COUNTS[:4]} for n in counts}
    problems, notes = DEMO.health_problems(counts, recorded)
    assert problems == ["HEALTH ridge: 3 libraries unrelated, the record says 2"]
    assert "ridge: no count of tests, tests_unrelated in %s: run --health write" % DEMO.HEALTH_FILE in notes


def test_the_tests_are_no_number_until_a_column_has_said_what_they_opened(tmp_path):
    # audit w1114a: with no such record every test of a moved group counts, which is no measurement of tests
    got = dict.fromkeys(DEMO.HEALTH_COUNTS, ["a", "b"])
    counts = {n: DEMO.health_counts(got, 0) for n in DEMO.HEALTH}
    assert counts["ridge"] == {"libraries": 2, "libraries_unrelated": 2, "groups": 2, "groups_unrelated": 2, "tests": None,
                               "tests_unrelated": None}
    text, record = DEMO.health_text(counts, 0, 16737), tmp_path / "health.tsv"
    record.write_text(text)
    assert "# tests: NOT MEASURED: " in text and "\nridge\t2\t2\t2\t2\t-\t-\t" in text and "16737" not in text
    assert DEMO.read_health(record) == counts and DEMO.health_problems(counts, DEMO.read_health(record)) == ([], [])
    assert "NOT MEASURED" in DEMO.health_line("ridge", got, 0) and "2 verify tests" not in DEMO.health_line("ridge", got, 0)
    # the first measured numbers are over nothing, and are asked for; then they are held to
    now = {n: DEMO.health_counts(got, 5) for n in DEMO.HEALTH}
    problems, notes = DEMO.health_problems(now, DEMO.read_health(record))
    assert problems == [] and "ridge: 2 tests, the record has no number: run --health write" in notes
    record.write_text(DEMO.health_text(now, 5, 7))
    assert "# tests: 5 of the 7 verify tests have a record" in record.read_text() and DEMO.read_health(record) == now


def test_a_count_of_every_group_there_is_is_no_ceiling_that_a_new_group_raises(tmp_path):
    # lane w1427: by its key alone an edit of a family's library moves every verify group (untangle_demo.py WHAT THE
    # GROUPS' COUNT IS), so its count was the number of groups and a family added with a verify table raised it over its
    # row. The record says the word; a number against the word, and the word against a number, are still said
    got = {"libraries": ["linear"], "libraries_unrelated": [], "groups": ["a", "b", "c"], "groups_unrelated": ["b", "c"],
           "tests": [], "tests_unrelated": []}
    assert DEMO.health_counts(got, 1, 3) == {"libraries": 1, "libraries_unrelated": 0, "groups": "all",
                                             "groups_unrelated": "all-1", "tests": 0, "tests_unrelated": 0}
    assert DEMO.health_counts(got, 1, 4)["groups"] == 3 and DEMO.health_counts(got, 1)["groups_unrelated"] == 2
    core = DEMO.health_counts(dict(got, groups_unrelated=[]), 1, 3)      # (an edit of the call core: none is unrelated)
    assert core["groups"] == "all" and core["groups_unrelated"] == 0
    counts = {n: DEMO.health_counts(got, 1, 3) for n in DEMO.HEALTH}
    record = tmp_path / "health.tsv"
    record.write_text(DEMO.health_text(counts, 1, 9))
    assert "\nridge\t1\t0\tall\tall-1\t0\t0\t" in record.read_text()
    assert DEMO.read_health(record) == counts and DEMO.health_problems(counts, DEMO.read_health(record)) == ([], [])
    # a group added, which the edit moves as it moves every other: still every group, and nothing is said
    more = dict(got, groups=["a", "b", "c", "d"], groups_unrelated=["b", "c", "d"])
    grown = dict(counts, ridge=DEMO.health_counts(more, 1, 4))
    assert grown["ridge"]["groups"] == "all" and DEMO.health_problems(grown, DEMO.read_health(record)) == ([], [])
    # every group where the record has a number: a growth, said until the record is written again
    numbers = dict(counts, ridge=DEMO.health_counts(got, 1))
    record.write_text(DEMO.health_text(numbers, 1, 9))
    assert DEMO.read_health(record)["ridge"]["groups"] == 3
    assert DEMO.health_problems(counts, DEMO.read_health(record)) == (
        ["HEALTH ridge: all groups, the record says 3", "HEALTH ridge: all-1 groups unrelated, the record says 2"], [])
    # a number where the record says every group: a key was cut, and the record can be lowered
    record.write_text(DEMO.health_text(counts, 1, 9))
    assert DEMO.health_problems(numbers, DEMO.read_health(record)) == (
        [], ["ridge: 3 groups, the record says all: it can be lowered",
             "ridge: 2 groups unrelated, the record says all-1: it can be lowered"])


#: a clean copy's facts with everything in it that the example edits must move
CLEAN = _facts({u: u for u in ("front", "linear", "signal", "tailslast", "distslast", "laws", "statfit", "prep", "prepfn",
                               "prepsel", "kernel")},
               {u: u for u in ("linear", "nnsession", "tailslast", "distslast", "statfit", "signal", "trees")},
               reads={"signal": [DEMO.FIXTURE, "shared"], "trees": ["shared"]},
               tests={u + ": t": u for u in ("linear", "nnsession", "tailslast", "distslast", "statfit", "signal", "trees")},
               readers=["signal: t"])


def _as_it_must(name, libraries=(), groups=()):
    """The facts of one example edit that moves what it must (DEMO.HEALTH; the fixture's readers), and LIBRARIES, GROUPS,
    with each group's one test."""
    e = DEMO.HEALTH[name]
    groups = {*e.groups, *groups, *(["signal"] if name == "fixture" else [])}
    return dict(CLEAN, build={u: k + "!" * (u in {*e.libraries, *libraries}) for u, k in CLEAN["build"].items()},
                groups={u: k + "!" * (u in groups) for u, k in CLEAN["groups"].items()},
                tests={t: k + "!" * (k in groups) for t, k in CLEAN["tests"].items()})


def test_an_edit_that_leaves_a_key_still_which_it_must_move_is_said():
    # audit w1111a: the direction that lets stale evidence through: Ridge's edit does rebuild Ridge's unit and rerun its
    # tests, a changed fixture reruns every group that reads it, a rule's edit reruns the sessions that differentiate by it
    assert all(DEMO.health_missed(n, CLEAN, _as_it_must(n)) == [] for n in DEMO.HEALTH)
    # test by test (lane w1114): a group whose key moved while none of its tests' did, and a reader of the fixture that stays
    for n, said in (("ridge", ["HEALTH ridge: KEY MISSES: every test of the group linear keeps its key"]),
                    ("fixture", ["HEALTH fixture: KEY MISSES: the test signal: t keeps its key",
                                 "HEALTH fixture: KEY MISSES: every test of the group signal keeps its key"])):
        assert DEMO.health_missed(n, CLEAN, dict(_as_it_must(n), tests=CLEAN["tests"])) == said
    without = dict(CLEAN, tests={}, named={}, readers=[])      # (the libraries and groups alone, below)
    assert {n: DEMO.health_missed(n, without, without) for n in DEMO.HEALTH} == {
        "ridge": ["HEALTH ridge: KEY MISSES: the library linear keeps its key",
                  "HEALTH ridge: KEY MISSES: the group linear keeps its key"],
        "schema": ["HEALTH schema: KEY MISSES: the library front keeps its key",
                   "HEALTH schema: KEY MISSES: the library linear keeps its key",
                   "HEALTH schema: KEY MISSES: the group linear keeps its key"],
        "distribution": ["HEALTH distribution: KEY MISSES: the library %s keeps its key" % u
                         for u in ("front", "tailslast", "distslast", "laws", "statfit")]
        + ["HEALTH distribution: KEY MISSES: the group %s keeps its key" % u for u in ("tailslast", "distslast", "statfit")],
        "fft_rule": ["HEALTH fft_rule: KEY MISSES: the library signal keeps its key",
                     "HEALTH fft_rule: KEY MISSES: the group nnsession keeps its key",
                     "HEALTH fft_rule: KEY MISSES: the group signal keeps its key"],
        "verify_test": ["HEALTH verify_test: KEY MISSES: the group linear keeps its key"],
        "fixture": ["HEALTH fixture: KEY MISSES: the group signal keeps its key"],
        "fast_kernel": [], "language": [],
        # (the edits of the switch, lane w1185; lane w1427: a word nobody reads yet must move nothing)
        "abi_word": [],
        "device_body": ["HEALTH device_body: KEY MISSES: the library prep keeps its key"],
        "reads_row": ["HEALTH reads_row: KEY MISSES: the library kernel keeps its key"],
        "guard": ["HEALTH guard: KEY MISSES: the library %s keeps its key" % u for u in ("prep", "prepfn", "prepsel")],
        "door_body": ["HEALTH door_body: KEY MISSES: the library front keeps its key"]}
    # a unit that is no longer there moves nothing, and a fixture nobody reads shows nothing: both are said
    gone = dict(CLEAN, build={u: k for u, k in CLEAN["build"].items() if u != "signal"})
    assert "HEALTH fft_rule: KEY MISSES: the library signal keeps its key" in DEMO.health_missed("fft_rule", gone, gone)
    assert "no verify test names" in DEMO.health_missed("fixture", dict(CLEAN, reads={}), CLEAN)[0]


def test_the_edited_files_are_in_the_closures_of_the_units_they_must_move():
    # the same direction read from the import lines: the file each edit changes is compiled by the unit named (the build
    # key's own walk), and a `fast`-only file is left out of the identical keys alone
    import capi_split   # (the module by its own name, as the tools import it: its workers are sent functions by that name,
    #                      and SPLIT, loaded under no name, is another object)
    src = ROOT / "src"
    later = ("tailslast", "distslast", "laws", "statfit")
    roots = [(u, "capi/split/unit_%s.mojo" % u) for u in ("linear", "signal", *later)]
    reached = {name: {p.relative_to(src).as_posix() for p in order}
               for name, (order, _missing) in capi_split.closures(src, roots, 2).items()}
    for unit, rel in (("linear", DEMO.RIDGE_FILE), ("linear", DEMO.FAST_FILE), ("signal", DEMO.FFT_FILE)):
        assert rel[len("src/"):] in reached[unit], (unit, rel)
    # lane w1119: what every library with a derivative rule or a tape compiles imports neither family's rule
    for engine in ("function_rules_expr", "function_rule_steps", "function_rule_state", "spectral_api", "import_api"):
        text = (src / "autograd" / (engine + ".mojo")).read_text()
        for rel in (DEMO.LAW_RULES, DEMO.FFT_FILE):
            assert "\nfrom %s import" % rel[len("src/"):-len(".mojo")].replace("/", ".") not in text, (engine, rel)
    # THE ADDED LAW (lane w1434): its name, its code and its body stand where the units of the last group's laws read them, and its
    # schema rows go where those laws' are (ksone's, a law of that group)
    for unit in later:
        for rel in (DEMO.LAW_NAMES, DEMO.LAW_CODES, DEMO.LAW_BODY):
            assert rel[len("src/"):] in reached[unit], (unit, rel)
    for unit in ("tailslast", "distslast", "statfit"):
        rows = "core/function_schema_rows_%s.mojo" % unit
        assert rows in reached[unit] and "ksone" in (src / rows).read_text(), unit
    assert SPLIT.identical_key_skip(src, "fast", []) == frozenset()   # a fast library's key holds it: its edit rebuilds that
    # and an edit of each is another code digest (tools/ops/mojo_code.py), so the key that holds the file moves
    import mojo_code
    for rel, old, new in ((DEMO.RIDGE_FILE, DEMO.RIDGE_OLD, DEMO.RIDGE_NEW), (DEMO.FFT_FILE, DEMO.FFT_OLD, DEMO.FFT_NEW),
                          (DEMO.FAST_FILE, DEMO.FAST_OLD, DEMO.FAST_NEW)):
        text = (ROOT / rel).read_text()
        assert mojo_code.code_digest(rel, text.encode()) != mojo_code.code_digest(rel, text.replace(old, new).encode()), rel
    # every group whose tests name the changed fixture, from the committed tables
    VD = _load("verify_data")
    index = VD.index()
    which = [raw.split(b"\n", 1)[0].decode() for raw in index["fixtures"]].index(DEMO.FIXTURE)
    readers = {u for u, read in VD.fixture_reads(index).items() if which in read}
    before = {u: VD.unit_slice(index, u) for u in index["tables"]}
    index["fixtures"][which] += b"0"
    assert readers and {u for u in index["tables"] if VD.unit_slice(index, u) != before[u]} == readers


def test_the_record_round_trips_and_the_command_writes_and_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MOJOLEARN_UNTANGLE_TREE", str(tmp_path / "kept" / "tree"))
    answers = {"now": {n: _as_it_must(n) for n in DEMO.HEALTH}, "state": "s1", "measured": 0}

    def measure(names, target, mode, base, copies):
        answers["measured"] += 1
        return CLEAN, {n: answers["now"][n] for n in names}
    monkeypatch.setattr(DEMO, "measure", measure)
    monkeypatch.setattr(DEMO, "state_of", lambda repo: answers["state"])
    record = tmp_path / "health.tsv"
    run = lambda what, *more: DEMO.main(["--health", what, "--record", str(record), "--copies", "1", *more])

    def said():
        return [x for x in capsys.readouterr().out.splitlines() if x.startswith("HEALTH ")]
    # a tree that never had a record says so and is not red; one whose history holds a record that is gone is
    assert run("check") == 0 and "untangle_demo: no record: run `bash tools/ops/untangle_demo.sh --health write`" in (
        capsys.readouterr().out)
    monkeypatch.setattr(DEMO, "had_record", lambda path: True)
    assert run("check") == 1 and len(said()) == 1 and answers["measured"] == 0
    assert run("write") == 0
    zero = dict.fromkeys(DEMO.HEALTH_COUNTS, 0)
    assert DEMO.read_health(record) == {
        "ridge": dict(zero, libraries=1, groups=1, tests=1),
        "schema": dict(zero, libraries=2, libraries_unrelated=1, groups=1, tests=1),
        "distribution": dict(zero, libraries=5, groups=3, tests=3),
        # (lane w1119: the rule is compiled by its family's unit alone, and the sessions that differentiate by it run again)
        "fft_rule": dict(zero, libraries=1, groups=2, groups_unrelated=1, tests=2, tests_unrelated=1),
        "verify_test": dict(zero, groups=1, tests=1),
        "fixture": dict(zero, groups=1, tests=1), "fast_kernel": zero, "language": zero,
        # (the edits of the switch, lane w1185: each rebuilds the libraries it must and no other; a word of a topic
        # that nobody reads yet, none: lane w1427)
        "abi_word": zero, "device_body": dict(zero, libraries=1), "reads_row": dict(zero, libraries=1),
        "guard": dict(zero, libraries=3), "door_body": dict(zero, libraries=1)}
    # the tree of the last run answers from its counts, against the record as it is now; another tree is measured
    assert run("check") == 0 and answers["measured"] == 1
    whole = record.read_text()
    record.write_text(whole.replace("ridge\t1\t", "ridge\t0\t"))
    capsys.readouterr()
    assert run("check") == 1 and said() == ["HEALTH ridge: 1 libraries, the record says 0"] and answers["measured"] == 1
    record.write_text(whole)
    answers["state"] = "s2"
    assert run("check") == 0 and answers["measured"] == 2
    capsys.readouterr()
    grown = _as_it_must("ridge", libraries=["front"], groups=["trees"])
    answers.update(state="s3", now=dict(answers["now"], ridge=dict(grown, chains={
        "front": ["x/a.mojo", "b.mojo:1 -> x/a.mojo", "c"]})))
    assert run("check") == 1
    assert said() == ["HEALTH ridge: 2 libraries, the record says 1", "HEALTH ridge: 1 libraries unrelated, the record says 0",
                      "HEALTH ridge: 2 groups, the record says 1", "HEALTH ridge: 1 groups unrelated, the record says 0",
                      "HEALTH ridge: 2 tests, the record says 1", "HEALTH ridge: 1 tests unrelated, the record says 0"]
    # a key that stays still is red though every count is under its row, is no last run to answer from, and writes nothing
    answers.update(state="s4", now=dict(answers["now"], ridge=_as_it_must("ridge"),
                                        fixture=dict(_as_it_must("fixture"), groups=CLEAN["groups"])))
    for what in ("check", "check", "write"):
        n = answers["measured"]
        assert run(what) == 1 and said() == ["HEALTH fixture: KEY MISSES: the group signal keeps its key"]
        assert answers["measured"] == n + 1 and record.read_text() == whole
    # an edit that can no longer be made is red, and writes no record over the old one
    answers["now"] = dict(answers["now"], ridge="EDIT OR GENERATOR FAILED: gone")
    assert run("write") == 1 and record.read_text() == whole
    assert "HEALTH ridge: EDIT OR GENERATOR FAILED: gone" in capsys.readouterr().out


def test_the_chain_names_the_import_that_crosses():
    assert DEMO.crossing(["capi/u.mojo", "glm/m.mojo", "x_linear/d.mojo", "x_linear/r.mojo"]) == (
        "glm/m.mojo", "x_linear/d.mojo")
    assert DEMO.crossing(["core/a.mojo", "core/b.mojo", "core/c.mojo"]) == ("core/b.mojo", "core/c.mojo")
    import core_reach
    adj = {"capi/u.mojo": ("glm/m.mojo",), "glm/m.mojo": ("x_linear/r.mojo",), "x_linear/r.mojo": ()}
    before = {"linear": {"capi/u.mojo": "1", "glm/m.mojo": "1", "x_linear/r.mojo": "1"}}
    after = {"linear": dict(before["linear"], **{"x_linear/r.mojo": "2"})}
    got = DEMO.chain_rows(core_reach, ROOT / "nowhere", adj, {"linear": "capi/u.mojo"}, before, after)
    assert got == {"linear": ["x_linear/r.mojo", "glm/m.mojo:0 -> x_linear/r.mojo",
                              "capi/u.mojo > glm/m.mojo > x_linear/r.mojo"]}
    assert DEMO.chain_rows(core_reach, ROOT / "nowhere", adj, {"linear": "capi/u.mojo"}, before, before) == {}


def test_a_groups_key_moves_with_its_own_key_and_with_a_library_its_lanes_run_in():
    row = {"key": "k", "seam_reach": ["linalg"]}
    key = DEMO.group_key(row, {"linalg": "a", "trees": "t"})
    assert key == DEMO.group_key(row, {"linalg": "a", "trees": "T"})
    assert key != DEMO.group_key(row, {"linalg": "b", "trees": "t"}) and key != DEMO.group_key(dict(row, key="K"), {"linalg": "a"})


def test_a_scratch_copy_holds_the_checkouts_edits_and_comes_back(tmp_path):
    def git(tree, *words):
        subprocess.run(["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t", *words], check=True,
                       stdout=subprocess.DEVNULL)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    git(src, "init", "-q")
    for name in ("kept", "edited", "removed"):
        (src / name).write_text(name)
    git(src, "add", "-A")
    git(src, "commit", "-q", "-m", "one")
    subprocess.run(["git", "clone", "-q", str(src), str(dst)], check=True)
    (src / "edited").write_text("edited again")
    (src / "removed").unlink()
    (src / "new").mkdir()
    (src / "new" / "file").write_text("new")
    assert DEMO.carry(src, dst) == ["edited", "new/file", "removed"]
    DEMO.keep_state(dst)
    held = {p.relative_to(dst).as_posix(): p.read_text() for p in dst.rglob("*") if p.is_file() and ".git" not in p.parts}
    assert held == {"kept": "kept", "edited": "edited again", "new/file": "new"}
    (dst / "kept").write_text("a scenario's edit")
    (dst / "new" / "file").unlink()
    (dst / "added").write_text("a scenario's file")
    DEMO.back(dst)
    assert held == {p.relative_to(dst).as_posix(): p.read_text() for p in dst.rglob("*")
                    if p.is_file() and ".git" not in p.parts}


def test_the_kept_copy_follows_the_checkout_and_the_state_names_what_the_keys_read(tmp_path, monkeypatch):
    # audit w1111a: one copy kept between runs, moved to the commit; a run stopped in an edit leaves nothing in the next
    def git(*words):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *words], check=True,
                       stdout=subprocess.DEVNULL)
    repo, tree = tmp_path / "repo", tmp_path / "kept" / "tree"
    (repo / "src").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "src" / "a.mojo").write_text("one\n")
    (repo / "docs" / "x.md").write_text("one\n")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    monkeypatch.setattr(DEMO, "REPO", repo)
    monkeypatch.setattr(DEMO.VUD, "REPO", repo)
    built = []
    monkeypatch.setattr(DEMO.VUD, "build_sources", lambda dst: built.append(dst))
    monkeypatch.setenv("MOJOLEARN_UNTANGLE_TREE", str(tree))
    with DEMO.held(DEMO.kept_tree()) as kept:
        DEMO.bring(kept)
    assert (tree / "src" / "a.mojo").read_text() == "one\n" and built == [tree.resolve()]
    inode = (tree / "docs" / "x.md").stat().st_ino
    (tree / "src" / "a.mojo").write_text("an edit that was never undone\n")
    (tree / "src" / "left.mojo").write_text("left\n")
    DEMO.keep_state(tree)
    first = DEMO.state_of(repo)
    (repo / "src" / "a.mojo").write_text("two\n")
    edited = DEMO.state_of(repo)
    git("commit", "-q", "-a", "-m", "two")
    DEMO.bring(tree)
    assert (tree / "src" / "a.mojo").read_text() == "two\n" and not (tree / "src" / "left.mojo").exists()
    assert (tree / "docs" / "x.md").stat().st_ino == inode   # (a file that did not change was not written again)
    # the state: an edit, a new file and a removed one of the sources each make another; a document makes none
    committed = DEMO.state_of(repo)
    assert len({first, edited, committed}) == 3
    (repo / "docs" / "x.md").write_text("two\n")
    assert DEMO.state_of(repo) == committed
    (repo / "src" / "new.mojo").write_text("new\n")
    added = DEMO.state_of(repo)
    (repo / "src" / "new.mojo").unlink()
    (repo / "src" / "a.mojo").unlink()
    assert len({committed, added, DEMO.state_of(repo)}) == 3
    # a broken copy is made again
    shutil.rmtree(tree)
    git("checkout", "-q", "--", ".")
    DEMO.bring(tree)
    assert (tree / "src" / "a.mojo").read_text() == "two\n"


def test_a_kept_digest_is_the_real_readers_of_the_same_bytes_and_name(tmp_path, monkeypatch):
    import core_reach
    real, asked = core_reach.code_items, []

    def counted(items, workers):
        asked.append([name for name, _path in items])
        return real(items, workers)
    record = tmp_path / "digests.json"
    files = [("core/a.mojo", "var a = 1\n"), ("core/b.mojo", "var b = 2  # why\n"), ("mojo_api/b.mojo", "var b = 2  # why\n")]

    def read():
        for name, text in files:
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)
        items = [(name, tmp_path / name) for name, _text in files]
        monkeypatch.setattr(core_reach, "code_items", counted)
        write = DEMO.remember_digests(core_reach, record)
        del asked[:]
        got = core_reach.code_items(items, 1)
        monkeypatch.setattr(core_reach, "code_items", real)
        assert got == real(items, 1)   # name for name, in order, the real reader's
        write()
        return asked[0] if asked else []
    assert read() == [name for name, _text in files]
    assert read() == []
    files[1] = ("core/b.mojo", "var b = 3  # why\n")
    assert read() == ["core/b.mojo"] and read() == []
    # another reader's record is not read
    doc = json.loads(record.read_text())
    record.write_text(json.dumps(dict(doc, reader="another", digests={k: "0" * 64 for k in doc["digests"]})))
    assert read() == [name for name, _text in files]


def test_the_health_check_is_a_merge_check():
    script = (OPS / "merge_checks.sh").read_text()
    assert " health " in re.search(r"^names=\(([^)]*)\)$", script, re.M).group(1)
    assert "        health) echo tools/ops/untangle_demo.py ;;\n" in script
    assert "        health) python3 tools/ops/untangle_demo.py --health check --copies 1 ;;\n" in script
    assert "        health) count=$(grep -c '^HEALTH ' \"$log\") ;;\n" in script


def test_the_one_leaves_reader_finds_every_leaf_and_refuses_a_reused_number(tmp_path):
    # audit w622a: tools/ops/member_leaves.py, the one reader the five tools share
    leaves = _load("member_leaves")
    core = tmp_path / "core"
    core.mkdir()
    (core / "member_families.mojo").write_text("comptime MEMBER_FAMILY_A = 0\ncomptime MEMBER_FAMILY_B = 1\n")
    (core / "member_family_count.mojo").write_text("comptime MEMBER_FAMILY_COUNT = 3\n")
    (core / "member_family_c.mojo").write_text('comptime MEMBER_FAMILY_C = 2\ncomptime MEMBER_FAMILY_C_NAME = "C"\n')
    record = core / "member_families.mojo"
    assert leaves.family_numbers(record) == {"A": 0, "B": 1, "C": 2}
    assert leaves.family_texts(record)[0] == record.read_text() and len(leaves.family_texts(record)) == 3
    assert leaves.family_leaf_rels(core) == ["core/member_family_c.mojo", "core/member_family_count.mojo"]
    (core / "member_family_d.mojo").write_text("comptime MEMBER_FAMILY_D = 1\n")
    with pytest.raises(leaves.LeafError):
        leaves.family_numbers(record)
    (core / "member_notice_code_x.mojo").write_text("comptime MEMBER_NOTICE_X = 32\n")
    assert [p.name for p in leaves.notice_leaf_paths(core)] == ["member_notice_code_x.mojo"]


def test_the_owners_byte_names_each_familys_unit():
    units = [{"unit": "a", "families": [2]}, {"unit": "b", "families": []}, {"unit": "c", "families": [0, 4]}]
    estimators = [{"_family": 1}, {"_family": 5}]
    assert GEN.family_owner_bytes(estimators, units) == "2.0.2."
    # (audit w622a) a family two units name is the FIRST one's, as the split family map's if-chain answers
    assert GEN.family_owner_bytes([], [{"unit": "a", "families": [1]}, {"unit": "b", "families": [1]}]) == ".0"
    with pytest.raises(GEN.SchemaError):
        GEN.family_owner_bytes([{"_family": 1000}], units)


def test_a_notice_leaf_is_in_the_header_and_a_reused_number_is_refused(tmp_path, monkeypatch):
    core = tmp_path / "core"
    core.mkdir()
    (core / "member_notices.mojo").write_text("comptime MEMBER_NOTICE_WORDS = 3\ncomptime MEMBER_NOTICE_FOREST = 1\n")
    (core / "member_notice_category.mojo").write_text("comptime MEMBER_NOTICE_CATEGORY_USER = 0\n")
    (core / "member_notice_code_demo.mojo").write_text("comptime MEMBER_NOTICE_DEMO = 2\n")
    monkeypatch.setattr(GEN, "SRC", tmp_path)
    monkeypatch.setattr(GEN, "NOTICES", core / "member_notices.mojo")
    monkeypatch.setattr(GEN, "NOTICE_CATEGORY", core / "member_notice_category.mojo")
    lines = GEN.notice_lines()
    assert "#define MOJOLEARN_NOTICE_DEMO 2" in lines and "#define MOJOLEARN_NOTICE_FOREST 1" in lines
    (core / "member_notice_code_again.mojo").write_text("comptime MEMBER_NOTICE_AGAIN = 1\n")
    with pytest.raises(GEN.SchemaError):
        GEN.notice_lines()


def test_the_index_unit_is_mapped_and_the_directory_overlay_staged():
    m = json.loads((OPS / "capi_units.json").read_text())
    index = [u for u in m["units"] if u["unit"] == "index"]
    assert len(index) == 1 and not index[0]["families"] and (ROOT / "src" / index[0]["root"]).is_file()
    assert m["front"]["overlay"]["core/member_schema_directory_source.mojo"] == (
        "capi/split/front/core/member_schema_directory_source.mojo")
    # the generated directory is imported by the index unit's root, the single form of its source, the front's own
    # table (core/member_schema_table.mojo, generated: no unit compiles it) and one check; every other reader imports
    # the source (whose split form asks the index unit)
    importers = sorted(str(p.relative_to(ROOT / "src")) for p in (ROOT / "src").rglob("*.mojo")
                       if "from core.member_schema_directory import" in p.read_text(errors="replace"))
    assert importers == ["capi/split/unit_index.mojo", "checks/native_tests/packed_rows_check.mojo",
                         "core/member_schema_directory_source.mojo", "core/member_schema_table.mojo"]
