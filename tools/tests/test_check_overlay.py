"""Tool tests for THE UNIT FRONT FOR CHECKS (lane w44-unit-checks, 2026-12-13): tools/ops/check_overlay.py and the fault
runner's use of it (tools/ops/native_fault_runner.py). No compiler runs: the trees are temp directories."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_overlay  # noqa: E402
import native_fault_runner  # noqa: E402


def _tree(root: Path) -> Path:
    """A check tree: a front root reaching the split runtime, unit a's root reaching alpha/, unit b's beta/."""
    files = {
        "capi/mojolearn_core_capi.mojo": "from core.member_route_resolve import route\n",
        "core/__init__.mojo": "",
        "core/member_route_resolve.mojo": "from core.split_unit import split_unit_entry\n",
        "core/split_unit.mojo": "def split_unit_entry(unit: Int) -> Int:\n    return unit\n",
        "alpha/__init__.mojo": "",
        "alpha/rows.mojo": "def fa() -> Int:\n    return 1\n",
        "beta/__init__.mojo": "",
        "beta/rows.mojo": "def fb() -> Int:\n    return 2\n",
        "capi/split/unit_a.mojo": "from alpha.rows import fa\n",
        "capi/split/unit_b.mojo": "from beta.rows import fb\n",
        "checks/native_tests/plain_check.mojo": "from alpha.rows import fa\n",
        "checks/native_tests/route_check.mojo": "from core.member_route_resolve import route\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_a_check_opens_the_units_only_when_its_closure_reaches_the_split_runtime(tmp_path):
    tree = _tree(tmp_path / "tree").resolve()
    plain, route = (tree / "checks/native_tests" / n for n in ("plain_check.mojo", "route_check.mojo"))
    reach = check_overlay.closures(tree, [plain, route])
    assert check_overlay.reaches_units(tree, reach[route]) and not check_overlay.reaches_units(tree, reach[plain])
    # a check's path in the checkout, repository- or src-relative, maps into the tree
    assert check_overlay.tree_path(tree, "src/checks/native_tests/plain_check.mojo") == plain
    assert check_overlay.tree_path(tree, ROOT / "src/core/x.mojo") == tree / "core/x.mojo"


def test_the_libraries_a_patch_reaches_are_the_ones_whose_closure_holds_its_files(tmp_path):
    tree = _tree(tmp_path / "tree").resolve()
    m = {"units": [{"unit": "a", "root": "capi/split/unit_a.mojo"}, {"unit": "b", "root": "capi/split/unit_b.mojo"},
                   {"unit": "c", "root": "capi/split/unit_c.mojo"}]}   # c: no root written yet, never built
    assert check_overlay.holders(tree, ["alpha/rows.mojo"], m) == ["a"]
    assert check_overlay.holders(tree, ["core/split_unit.mojo"], m) == ["front"]
    assert check_overlay.holders(tree, ["alpha/rows.mojo", "beta/rows.mojo"], m) == ["a", "b"]
    assert check_overlay.holders(tree, ["checks/native_tests/plain_check.mojo"], m) == []
    patch = ("diff --git a/alpha/rows.mojo b/alpha/rows.mojo\n--- a/alpha/rows.mojo\n+++ b/alpha/rows.mojo\n"
             "@@ -1 +1 @@\n-    return 1\n+    return 2\n--- a/beta/rows.mojo\n+++ b/beta/rows.mojo\n")
    assert check_overlay.patched_files(patch) == ["alpha/rows.mojo", "beta/rows.mojo"]


def test_the_run_directory_names_the_program_as_the_front_beside_the_units(tmp_path):
    prog = tmp_path / "group_trees"
    prog.write_bytes(b"program")
    lib = tmp_path / "lib"
    run = check_overlay.run_dir(prog, tmp_path / "run", lib, "libmojolearn_core_sm_89_identical.so", ["trees", "meta"])
    assert run == tmp_path / "run/libmojolearn_core_sm_89_identical.so" and os.access(run, os.X_OK)
    assert os.stat(run).st_ino == os.stat(prog).st_ino
    for u in ("trees", "meta"):
        link = tmp_path / f"run/libmojolearn_unit_{u}_sm_89_identical.so"
        assert link.is_symlink() and Path(os.readlink(link)) == lib.resolve() / link.name
    # the owned host math a unit loads from beside itself ($ORIGIN / @loader_path: the run directory), linked too
    helper = tmp_path / "run" / ("libMojolearnMath.dylib" if sys.platform == "darwin" else "libMojolearnMath.so")
    assert check_overlay.HELPERS == (helper.name,)
    assert helper.is_symlink() and Path(os.readlink(helper)) == lib.resolve() / helper.name
    # made again in place (a program rebuilt into the same tree)
    prog.unlink()
    prog.write_bytes(b"rebuilt")
    assert check_overlay.run_dir(prog, tmp_path / "run", lib, "libmojolearn_core_sm_89_identical.so", ["trees"]
                                 ).read_bytes() == b"rebuilt"
    with pytest.raises(ValueError):
        check_overlay.run_dir(prog, tmp_path / "run", lib, "group_trees", ["trees"])


def test_a_sabotaged_row_rebuilds_only_its_libraries_beside_links_to_the_built_ones(tmp_path):
    base, scratch = tmp_path / "lib", tmp_path / "scratch"
    base.mkdir()
    for name in ("libmojolearn_core.so", "libmojolearn_unit_trees.so", "libmojolearn_unit_meta.so",
                 "libMojolearnMath.so", "units.json", "peaks.tsv"):
        (base / name).write_text(name)
    native_fault_runner.scratch_library(base, scratch, ["trees"], "libmojolearn_core.so")
    assert not (scratch / "libmojolearn_unit_trees.so").exists()            # the build writes it from the patch
    assert os.stat(scratch / "libmojolearn_unit_meta.so").st_ino == os.stat(base / "libmojolearn_unit_meta.so").st_ino
    assert os.stat(scratch / "libmojolearn_core.so").st_ino == os.stat(base / "libmojolearn_core.so").st_ino
    for manifest in ("units.json", "peaks.tsv"):                             # rewritten by the build: copies
        assert os.stat(scratch / manifest).st_ino != os.stat(base / manifest).st_ino
        assert (scratch / manifest).read_text() == manifest
    native_fault_runner.scratch_library(base, tmp_path / "s2", ["front"], "libmojolearn_core.so")
    assert not (tmp_path / "s2/libmojolearn_core.so").exists() and (tmp_path / "s2/libmojolearn_unit_trees.so").exists()

def test_a_define_arm_builds_the_clean_driver_whole_core_with_the_define(tmp_path):
    # lane w50-tools: the form of a define arm. Lane w1084c took the arms out of the low-bit kernels: gemm_int15_tuned_check's
    # are six patches on the device column, each a file, and none is a define left in a kernel
    rows = native_fault_runner.native_rows(ROOT / "tools/identity_lanes/int15.checks")
    tuned = [(p, cols) for d, p, _n, cols in rows if d == "gemm/checks/gemm_int15_tuned_check.mojo"]
    assert len(tuned) == 6 and all(cols == ("gpu",) and p.startswith("gemm/checks/sabotage/") and p.endswith(".patch")
                                   and (ROOT / "src" / p).is_file() for p, cols in tuned), tuned
    arm = tmp_path / "arm.checks"
    arm.write_text("gemm/checks/gemm_int15_tuned_check.mojo\t-D MOJOLEARN_HOST_SABOTAGE=1\t# column: gpu\n")
    assert [(p, cols) for _d, p, _n, cols in native_fault_runner.native_rows(arm)] == [("-D MOJOLEARN_HOST_SABOTAGE=1", ("gpu",))]
    bad = tmp_path / "bad.checks"
    bad.write_text("gemm/checks/gemm_int15_tuned_check.mojo\t-D lowercase; rm -rf /\n")
    with pytest.raises(native_fault_runner.Fail, match="a define arm is"):
        native_fault_runner.native_rows(bad)
    w = object.__new__(native_fault_runner.Worker)
    w.dir, w.clean, calls = tmp_path, {"d.mojo": ("PASS", "exit 0")}, []

    def driver(drv, log, why, lib_dir=None, staged=False, define=""):
        calls.append((drv, define))
        return ("FAIL", "exit 1") if define else ("PASS", "exit 0")
    w.driver = driver
    w.sh = lambda *a, **k: pytest.fail("a define arm applies no patch")
    assert w.row("d.mojo", "-D MOJOLEARN_HOST_SABOTAGE=1", 7) == ("CAUGHT", "exit 1")
    assert calls == [("d.mojo", "-D MOJOLEARN_HOST_SABOTAGE=1")]


def test_a_row_of_code_behind_a_define_builds_the_driver_with_it_clean_and_patched(tmp_path):
    # lane w1176a: the graph optimizer's arms change statements only a build with its defines reaches
    built = "-D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_DEFAULT_PASSES=1"
    rows = native_fault_runner.native_rows(ROOT / "tools/identity_lanes/native_faults.checks")
    mine = [p for d, p, _n, _cols in rows if d == "checks/native_tests/autograd_chain_fusion.mojo" and " " in p]
    # (lane w1200 made the run's own merge of repeated operations an experiment with a define of its own, one arm)
    once = [p for p in mine if p.endswith(".patch -D MOJOLEARN_GRAPH_RUN_DUPLICATES=1")]
    assert len(once) == 1 and len(mine) == 6 and all(
        p.startswith("autograd/sabotage/w1176") and (p in once or p.endswith(".patch " + built)) for p in mine), mine
    bad = tmp_path / "bad.checks"
    for third in ("-D lowercase; rm -rf /", "x.patch"):
        bad.write_text("checks/native_tests/autograd_chain_fusion.mojo\t"
                       "autograd/sabotage/w1176_chain_drops_a_step.patch\t%s\n" % third)
        with pytest.raises(native_fault_runner.Fail, match="a third column is the defines"):
            native_fault_runner.native_rows(bad)
    w = object.__new__(native_fault_runner.Worker)
    w.dir, w.clean, calls = tmp_path, {"d.mojo": ("PASS", "exit 0")}, []

    def driver(drv, log, why, lib_dir=None, staged=False, define=""):
        calls.append((why, staged, define))
        return ("FAIL", "exit 1") if why.startswith("sabotaged") else ("PASS", "exit 0")
    w.driver = driver
    w.apply = lambda patch, log: calls.append(patch) or 0
    w.reverse = lambda patch, log: calls.append("-" + patch)
    w.staged = lambda log: pytest.fail("a driver built with defines is built against src/")
    assert w.row("d.mojo", "a.patch " + built, 7) == ("CAUGHT", "exit 1")
    assert calls == [("clean " + built, False, built), "a.patch", ("sabotaged by a.patch", False, built), "-a.patch"]


def test_the_fault_runner_takes_the_checks_flags_and_library_names(monkeypatch):
    # audit w46-build: one definition (tools/ops/native_testsuite.sh `flags` / `lib`), the column's C library's flags
    for k in ("NC_DEFINES", "NC_TARGET", "NC_LIB_TARGET", "MOJOLEARN_LIB_NAME", "MOJOLEARN_LIB_DIR"):
        monkeypatch.delenv(k, raising=False)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    gpu = "metal" if sys.platform == "darwin" else "sm_89"
    assert native_fault_runner.library_names("cpu") == ("host", "libmojolearn_core" + ext)
    assert native_fault_runner.library_names("gpu") == (gpu, f"libmojolearn_core_{gpu}_identical" + ext)
    import subprocess
    lib = subprocess.run(["bash", "tools/ops/capi_build.sh", "--target", "host", "--mode", "identical",
                          "--print-flags"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split()
    flags = native_fault_runner.native_flags("cpu").split()
    assert "-j" not in flags and sorted(flags) == sorted(lib)       # the library's words, nothing more or less
    if sys.platform != "darwin":
        dev = native_fault_runner.native_flags("gpu")
        assert "--target-accelerator sm_89" in dev and "-D MOJOLEARN_RESIDENT_UPLOAD_COUNT=1" in dev
    # a driver the native checks keep whole-core on its column (a reader of the resident upload counters on the GPU)
    w = native_fault_runner.Worker.__new__(native_fault_runner.Worker)
    w.whole_core, w.column = False, "gpu"
    assert w.whole("checks/native_tests/resident_second_call.mojo")
    w.column = "cpu"
    assert not w.whole("checks/native_tests/resident_second_call.mojo")
    # a sabotage of the front's files alone rebuilds nothing (the driver compiles the front code itself)
    text = (ROOT / "tools/ops/native_fault_runner.py").read_text()
    assert 'if rebuilt == ["front"] and not linked:' in text and "--workers {len(rebuilt)}" in text


def test_the_handoff_counts_are_read_in_the_unit_front():
    # lane w80-handoff-count: the device hand-off's counts are kept in every build (the units included) in the
    # process-wide slot, so w25_pipeline asserts them in the unit front and the check tree writes no form word (lane
    # w72-w25's checks/native_tests/check_form.mojo, which only let it print NOT ASSERTED there, is removed)
    assert not hasattr(check_overlay, "write_check_form")
    assert not (ROOT / "src/checks/native_tests/check_form.mojo").exists()
    counts = (ROOT / "src/core/resident_upload_count.mojo").read_text()

    def body(text, name):
        return text.split("\ndef " + name, 1)[1].split("\ndef ", 1)[0]
    # counted in every build, not under the define: a slot here, a crossing in the record of the device's holder (lane w1073)
    slot, crossing = body(counts, "handoff_slot_note("), body(counts, "handoff_crossing_note(")
    assert "comptime if" not in slot and "fetch_add" in slot
    assert "comptime if" not in crossing and "device_work_count_add[RUC_HANDOFF]()" in crossing
    lock = (ROOT / "src/core/device_work_lock.mojo").read_text()
    assert "comptime if" not in body(lock, "device_work_count_add[") and "is_defined" not in body(lock, "_count_add[")
    assert "_count_add[which](" in body(lock, "device_work_count_add[") and "fetch_add" in body(lock, "_count_add[")
    w25 = (ROOT / "src/checks/native_tests/w25_pipeline.mojo").read_text()
    assert "handoff_crossings()" in w25 and "handoff_slots()" in w25 and "resident_upload_copies" not in w25


def test_the_library_build_is_not_edited_by_the_check_tree():
    # capi_split.py is in the library's build key (capi_split.KEY_BUILD): the check tree calls its stage, it adds nothing
    text = (ROOT / "tools/ops/check_overlay.py").read_text()
    assert "capi_split.stage(" in text
    import capi_split
    assert "tools/ops/capi_split.py" in capi_split.KEY_BUILD and "tools/ops/check_overlay.py" not in capi_split.KEY_BUILD


def test_a_library_whose_unit_keys_are_not_this_checkouts_is_refused(tmp_path, monkeypatch):
    # lane w48-finish (w46-build doubt 1): the units a front program opens must be this checkout's. The tiers' store
    # record (build-keys.json) and capi_build's record (<front stem>.unit-keys.json, an experiment arm's flags included)
    # are both read; no record, another target, or a moved key is a refusal with the units named
    import json
    lib = tmp_path / "lib"
    lib.mkdir()
    now = {"front": "k0", "trees": "k1", "linear": "k2"}
    front = "libmojolearn_core.so"
    assert "no unit keys recorded" in check_overlay.library_keys_problem(lib, front, "host", "identical", now)
    (lib / "libmojolearn_core.unit-keys.json").write_text(json.dumps(
        {"target": "host", "mode": "identical", "units": {u: {"key": k, "modules": []} for u, k in now.items()}}))
    assert check_overlay.library_keys_problem(lib, front, "host", "identical", now) == ""
    assert "no unit keys recorded for sm_89" in check_overlay.library_keys_problem(lib, front, "sm_89", "identical", now)
    # the tiers' record is read first: an arm whose trees unit moved is refused by name
    (lib / "build-keys.json").write_text(json.dumps({"target": "host", "mode": "identical",
                                                     "units": dict(now, trees="armed")}))
    why = check_overlay.library_keys_problem(lib, front, "host", "identical", now)
    assert "build-keys.json" in why and "1 of 3 unit keys differ" in why and "trees" in why
    # the verdict is computed once per library state and kept; a rewritten record is checked again
    calls = []
    real = check_overlay.library_keys_problem
    monkeypatch.setattr(check_overlay, "library_keys_problem", lambda *a: calls.append(1) or real(*a))
    keys = tmp_path / "unit-keys.json"
    keys.write_text(json.dumps(now))
    cache = tmp_path / "bin/.libkeys.json"
    assert "trees" in check_overlay.library_keys_verdict(lib, front, "host", "identical", cache, str(keys))
    assert "trees" in check_overlay.library_keys_verdict(lib, front, "host", "identical", cache, str(keys))
    assert len(calls) == 1
    (lib / "build-keys.json").write_text(json.dumps({"target": "host", "mode": "identical", "units": now}) + "\n")
    assert check_overlay.library_keys_verdict(lib, front, "host", "identical", cache, str(keys)) == ""
    assert len(calls) == 2
    assert check_overlay.main(["libkeys", "--lib-dir", str(lib), "--front", front, "--target", "host",
                               "--cache", str(cache), "--keys", str(keys)]) == 0


def test_the_kept_verdict_is_per_library_directory_and_per_checkout(tmp_path, monkeypatch):
    # lane w50-tools: the cache named only the records' base names, size and mtime: a second directory with equal
    # records, or new sources with the same library, got the first answer
    import json
    import os
    now = {"front": "k0", "trees": "k1"}
    front = "libmojolearn_core.so"
    good, stale = tmp_path / "good", tmp_path / "stale"
    for d, units in ((good, now), (stale, dict(now, trees="k9"))):  # equal sizes
        d.mkdir()
        (d / "build-keys.json").write_text(json.dumps({"target": "host", "mode": "identical", "units": units}))
    os.utime(stale / "build-keys.json", ns=(os.stat(good / "build-keys.json").st_mtime_ns,) * 2)
    assert (good / "build-keys.json").stat().st_size == (stale / "build-keys.json").stat().st_size
    keys = tmp_path / "unit-keys.json"
    keys.write_text(json.dumps(now))
    cache = tmp_path / "bin/.libkeys.json"
    assert check_overlay.library_keys_verdict(good, front, "host", "identical", cache, str(keys)) == ""
    assert "trees" in check_overlay.library_keys_verdict(stale, front, "host", "identical", cache, str(keys))
    # other sources (another keys file): asked again, not the kept answer
    keys.write_text(json.dumps(dict(now, trees="new")))
    assert "trees" in check_overlay.library_keys_verdict(good, front, "host", "identical", cache, str(keys))


def test_a_linked_check_is_key_checked_against_the_library_it_loads():
    # lane w50-tools (w48-finish doubt 2): a linked check loads the job's library at run time; a stale one is NOT RUN
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    run = text[text.index("\nrun)"):]
    linked = run[run.index("A LINKED CHECK"):run.index("timeout -k 30")]
    assert 'testsuite-linked-$column.txt' in linked and "check_overlay.py libkeys" in linked
    assert '--front "${LNK_LIB##*/}"' in linked and "NOT RUN" in linked
    one = text[text.index("\none)"):text.index("\nrun)")]
    linked_one = one[one.index("is_linked"):one.index("THE UNIT FRONT FOR CHECKS")]
    assert linked_one.index("check_overlay.py libkeys") < linked_one.index('pixi run "$work/$name"')


def test_the_run_leaves_a_front_program_not_run_when_its_units_are_not_this_checkouts():
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    run = text[text.index("\nrun)"):]
    assert run.index("check_overlay.py libkeys") < run.index("timeout -k 30")
    assert "are not this checkout's" in run
    one = text[text.index("\none)"):text.index("\nrun)")]
    assert "check_overlay.py libkeys" in one
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    assert 'NC_TS_UNIT_KEYS="$([ -s "$EV/unit-keys.json" ]' in job
