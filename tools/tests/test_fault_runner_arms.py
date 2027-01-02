"""Tool tests for the one fault runner (lane w520-c1, 2026-12-20: C5 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md):
tools/ops/native_fault_runner.py reads the verify-lane arm table beside the .checks listings and gives both kinds one
verdict; tools/sabotage_patches_apply_check.py requires a define row for every `mojo run` sabotage task of pixi.toml.
No compiler, library or verify runs: the tables are temp files and a temp git repository."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(ROOT / "tools"))

import native_fault_runner as NFR  # noqa: E402
import sabotage_patches_apply_check as SPA  # noqa: E402


def test_the_arm_table_rows_are_read_by_column_and_mapped_to_verify_lanes(tmp_path):
    table = tmp_path / "arms.tsv"
    table.write_text("# a comment\n"
                     "a1\tx/sabotage/a1.patch\tcapi\tcpu+gpu\tcore:KMeans\twhy\n"
                     "a2\tx/sabotage/a2.patch\tcapi\tgpu\told-lane\twhy\n"
                     "a3\tx/sabotage/a3.patch\tcapi\tcpu\tunmapped\twhy\n")
    mapping = {"old-lane": ["estimator:PCA", "function:wilcoxon"]}
    work, none = NFR.lane_arms(table, "cpu", mapping=mapping)
    assert work == [("a1", "x/sabotage/a1.patch", ["KMeans"])] and none == [("a3", "x/sabotage/a3.patch")]
    work, none = NFR.lane_arms(table, "gpu", mapping=mapping)
    assert [w[0] for w in work] == ["a1", "a2"] and work[1][2] == ["estimator:PCA", "function:wilcoxon"]
    assert none == []
    assert NFR.lane_arms(table, "gpu", "a2", mapping)[0] == [("a2", "x/sabotage/a2.patch",
                                                             ["estimator:PCA", "function:wilcoxon"])]
    assert NFR.map_core_names("ESTIMATOR KMeans; FUNCTION wilcoxon, some prose here, -") == ["KMeans", "wilcoxon"]


def test_armed_is_one_definition_over_the_arm_table():
    """(audit w644a) THE ONE DEFINITION OF ARMED: a coverage_sabotage.tsv arm's tests, named or through the old-lane map
    (lane w1084c: every verify arm is a row of that one table)."""
    table = ("# c\n"
             "a1\tx/sabotage/a1.patch\tcapi\tcpu\tcore:KMeans,old\twhy\n"
             "a2\tx/sabotage/a2.patch\tcapi\tgpu\tcore:signal.detrend\twhy\n")
    assert NFR.armed_tests(table, {"old": ["PCA"], "other": ["KNN"]}) == {"KMeans", "PCA", "signal.detrend"}


def test_the_cpu_legs_faulted_library_is_named_arms_and_each_must_move(tmp_path, monkeypatch, capsys):
    """(lane w1085) tools/runpod_cpu_leg.sh --sabotage-build builds one library from the patches of named arms: the names
    resolve on the CPU column, no two of its patches change one file, and an arm whose lane kept its digest fails."""
    leg = (ROOT / "tools/runpod_cpu_leg.sh").read_text()
    names = leg.split('\nSAB_ARMS="', 1)[1].split('"', 1)[0].replace("\\\n", "").split(",")
    arms = NFR.named_arms(names, "cpu")
    assert [a[0] for a in arms] == names and len(set(names)) == len(names)
    changed = [line[6:] for _a, patch, _l in arms for line in (ROOT / "src" / patch).read_text().splitlines()
               if line.startswith("+++ b/")]
    assert len(changed) == len(set(changed)) >= len(arms)
    with pytest.raises(NFR.Fail, match="no-such-arm"):
        NFR.named_arms([names[0], "no-such-arm"], "cpu")
    clean = {"A": ("MATCHED", "d1", ""), "B": ("MATCHED", "d2", "")}
    faulted = {"A": ("DIFFERS", "x1", ""), "B": ("MATCHED", "d2", "")}
    monkeypatch.setattr(NFR, "library_names", lambda column: ("host", "libmojolearn_core.so"))
    monkeypatch.setattr(NFR.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(NFR, "document_cells", lambda doc: clean if Path(doc).name == "clean.json" else faulted)
    two = [("a", "a.patch", ["A"]), ("b", "b.patch", ["A", "B"])]
    assert NFR.judge_library(two[:1], "cpu", tmp_path, tmp_path, tmp_path) == 0
    assert NFR.judge_library(two, "cpu", tmp_path, tmp_path, tmp_path) == 1
    printed = capsys.readouterr().out
    assert "FAULT NOT-SEEN A,B b.patch (b: kept the clean digest: B;" in printed and "RESULT: FAIL (1 of 2" in printed
    monkeypatch.setattr(NFR, "document_cells", lambda doc: clean if Path(doc).name == "clean.json" else None)
    assert NFR.judge_library(two[:1], "cpu", tmp_path, tmp_path, tmp_path) == 1
    assert "FAULT BROKEN-ARM" in capsys.readouterr().out


def test_one_helper_makes_every_patched_tree():
    """(lane w1085) the column's poison arm and the CPU leg's faulted library take their patched tree from
    tools/ops/patched_tree.sh; neither applies a patch itself."""
    for name in ("tools/ops/core_verify_column.sh", "tools/runpod_cpu_leg.sh"):
        code = [ln for ln in (ROOT / name).read_text().splitlines() if not ln.lstrip().startswith("#")]
        assert any("tools/ops/patched_tree.sh" in ln for ln in code), name
        assert any("patched_tree_make " in ln for ln in code), name
        assert not any("git apply" in ln for ln in code), name


def test_a_verify_lane_arm_takes_the_one_verdict(tmp_path):
    w = object.__new__(NFR.Worker)
    w.dir, w.k = tmp_path, 0
    applied = []
    w.apply = lambda patch, log: applied.append(patch) or 0
    w.reverse = lambda patch, log: applied.append("-" + patch)
    clean = {"A": ("MATCHED", "d1"), "B": ("MATCHED", "d2")}
    w.lane_digests = lambda lanes, log, tag: {"A": ("DIFFERS", "x1"), "B": ("REFUSED", None)}
    assert w.arm("arm1", "p.patch", ["A", "B"], clean) == ("CAUGHT", "every lane moved")
    assert applied == ["p.patch", "-p.patch"]
    w.lane_digests = lambda lanes, log, tag: {"A": ("DIFFERS", "x1"), "B": ("MATCHED", "d2")}
    assert w.arm("arm1", "p.patch", ["A", "B"], clean)[0] == "NOT-SEEN"
    # lane w654b: a lane judged WRONG under its clean digest is caught (its stated values did not hold)
    w.lane_digests = lambda lanes, log, tag: {"A": ("DIFFERS", "x1", ""), "B": ("MATCHED", "d2", "WRONG")}
    assert w.arm("arm1", "p.patch", ["A", "B"], clean) == ("CAUGHT", "every lane moved")
    w.lane_digests = lambda lanes, log, tag: {"A": ("DIFFERS", "x1", ""), "B": ("MATCHED", "d2", "CORRECT")}
    assert w.arm("arm1", "p.patch", ["A", "B"], clean)[0] == "NOT-SEEN"
    # ... but not when the clean build's answer was already WRONG (nothing the patch did)
    clean_wrong = {"A": ("MATCHED", "d1", ""), "B": ("MATCHED", "d2", "WRONG")}
    w.lane_digests = lambda lanes, log, tag: {"A": ("DIFFERS", "x1", ""), "B": ("MATCHED", "d2", "WRONG")}
    assert w.arm("arm1", "p.patch", ["A", "B"], clean_wrong)[0] == "NOT-SEEN"
    # ... nor a refusal the clean build already gave (a lane refused on every build moves nothing)
    clean_refused = {"A": ("MATCHED", "d1"), "B": ("REFUSED", None)}
    w.lane_digests = lambda lanes, log, tag: {"A": ("DIFFERS", "x1"), "B": ("REFUSED", None)}
    assert w.arm("arm1", "p.patch", ["A", "B"], clean_refused)[0] == "NOT-SEEN"
    w.lane_digests = lambda lanes, log, tag: None
    assert w.arm("arm1", "p.patch", ["A", "B"], clean)[0] == "BROKEN-ARM"
    w.apply = lambda patch, log: 1
    assert w.arm("arm1", "p.patch", ["A"], clean)[0] == "NOAPPLY"
    assert NFR.VERDICT == {"FAIL": "CAUGHT", "PASS": "NOT-SEEN", "BROKEN": "BROKEN-ARM"}


def test_the_default_listings_hold_both_kinds_and_no_other_fault_runner_exists():
    assert NFR.ARM_TABLE == ROOT / "tools/identity_lanes/coverage_sabotage.tsv" and NFR.ARM_TABLE.is_file()
    assert not (ROOT / "tools/ops/core_fault_runner.py").exists()
    assert not (ROOT / "tools/ops/gpu_fault_gate.py").exists()
    lib = (ROOT / "tools/ops/box_job_lib.sh").read_text()
    assert "fault_gate" not in lib and "fault_gate" not in (ROOT / "tools/ops/paper_compare_job.sh").read_text()


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_a_pixi_define_sabotage_task_needs_its_define_row(tmp_path):
    repo = tmp_path / "r"
    (repo / "tools/identity_lanes").mkdir(parents=True)
    (repo / "pixi.toml").write_text(
        '[tasks]\n'
        'check-a-sabotage = "mojo run -j 1 -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_A_SABOTAGE=1 -I src -I . '
        'src/fam/checks/a_check.mojo"\n'
        'check-b-sabotage = "mojo run -j 1 -D MOJOLEARN_B_SABOTAGE=1 -D MOJOLEARN_COLUMN_CPU=1 -I src -I . '
        'src/fam/checks/b_check.mojo"\n'
        'check-c-sabotage = "bash tools/' 'c_arm.sh"\n')  # (split: no such script exists; check_imports_defined)
    (repo / "tools/identity_lanes/fam.checks").write_text(
        "# rows\nfam/checks/a_check.mojo\t-D MOJOLEARN_A_SABOTAGE=1\t# column: gpu\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "t")
    paths = ["tools/identity_lanes/fam.checks"]
    rows = SPA.define_rows(repo, "HEAD", paths)
    assert rows == {("fam/checks/a_check.mojo", "MOJOLEARN_A_SABOTAGE=1")}
    assert SPA.unlisted_define_tasks(repo, "HEAD", rows) == [
        "NOROW check-b-sabotage fam/checks/b_check.mojo -D MOJOLEARN_B_SABOTAGE=1"]


@pytest.mark.parametrize("listing", sorted((ROOT / "tools/identity_lanes").glob("*.checks")), ids=lambda p: p.name)
def test_every_listing_parses(listing):
    assert NFR.native_rows(listing) is not None


def _index_bytes(names):
    """A verify index of NAMES in tools/ops/verify_data.py's format (only the entries `index_of` reads)."""
    import verify_data as VD
    n = len(names)
    entries = [("schema", "0"), ("layout", "0"), ("lanes", str(n)), ("estimators", "0"), ("names", "\n".join(names)),
               ("tables", "u"), ("library", ""), ("places", VD.place_word(0, 0) * n), ("references", "-" * (64 * n)),
               ("families", "000" * n), ("owners", "00000" * n), ("quick", "0" * n), ("table_sha", "")]
    return VD.encode("index", "index", entries)


def _lanename_repo(tmp_path, map_rows, arm_rows):
    repo = tmp_path / "r"
    for path in (SPA.RUNNER, SPA.VERIFY_DATA):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text((ROOT / path).read_text())
    (repo / SPA.VERIFY_INDEX).parent.mkdir(parents=True)
    (repo / SPA.VERIFY_INDEX).write_bytes(_index_bytes(["KMeans", "identity.a.x", "identity.a.y"]))
    (repo / SPA.LANE_MAP).parent.mkdir(parents=True, exist_ok=True)
    (repo / SPA.LANE_MAP).write_text("old_file\told_lane\tchecks\tcore_lane\tstatus\tnote\n" + map_rows)
    (repo / SPA.ARM_TABLE).write_text("# arms\n" + arm_rows)
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "t")
    return repo


def test_lanename_refuses_every_name_that_is_no_verify_test(tmp_path):
    """lane w598 (2026-12-21): a brace list, a `.suffix` shorthand and a misspelt core: word are no verify test; the
    check names the map row, the arm and its row, and the unknown name; an arm with no test is counted, not failed."""
    repo = _lanename_repo(
        tmp_path,
        "f\told1\tc\tidentity.a.x, identity.a.y\tNEW\tn\n"
        "f\told2\tc\tidentity.a.{x,y}\tNEW\tn\n"
        "f\told3\tc\tidentity.a.x; .y\tEXISTING\tn\n"
        "f\told4\tc\t-\tPROPERTY\tn\n",
        "a1\tp1.patch\tcapi\tcpu\tcore:KMeans\twhy\n"
        "a2\tp2.patch\tcapi\tcpu\told1\twhy\n"
        "a3\tp3.patch\tcapi\tgpu\told2\twhy\n"
        "a4\tp4.patch\tcapi\tcpu\tcore:identity.a.z,old1\twhy\n"
        "a5\tp5.patch\tcapi\tcpu\told4\twhy\n")
    problems, counts = SPA.lane_name_problems(repo, "HEAD")
    tsv, arms = SPA.LANE_MAP, SPA.ARM_TABLE
    assert f"LANENAME {tsv}:3 old2: identity.a.{{x is no verify test" in problems
    assert f"LANENAME {tsv}:3 old2: y}} is no verify test" in problems
    assert f"LANENAME {tsv}:4 old3: .y is no verify test" in problems
    assert f"LANENAME a3 {arms}:4 reaches identity.a.{{x through {tsv}:3 (old2), which is no verify test" in problems
    assert f"LANENAME a4 {arms}:5 names core:identity.a.z, which is no verify test" in problems
    assert len(problems) == 6  # the map's three names, a3's two, a4's one; nothing for a1, a2 and a5
    assert counts == {"arms": 5, "real": 3, "none": 1, "unknown": 2}


def test_lanename_passes_full_names_and_counts_no_lane_arms(tmp_path):
    repo = _lanename_repo(
        tmp_path,
        "f\told1\tc\tFUNCTION identity.a.x; ESTIMATOR KMeans, prose with spaces\tNEW\tn\n"
        "f\told4\tc\t-\tPROPERTY\tn\n",
        "a1\tp1.patch\tcapi\tcpu+gpu\tcore:identity.a.y,old1\twhy\n"
        "a5\tp5.patch\tcapi\tcpu\told4\twhy\n")
    assert SPA.lane_name_problems(repo, "HEAD") == ([], {"arms": 2, "real": 1, "none": 1, "unknown": 0})


def test_lanename_takes_a_function_the_schema_declares_at_the_top_level_or_in_a_module(tmp_path):
    """lane w818: a function test is named by its path, which is its name alone where the module is "" (get_config was
    read as ".get_config", so an arm naming it was refused)."""
    repo = _lanename_repo(
        tmp_path, "",
        "a1\tp1.patch\tcapi\tcpu\tcore:get_config\twhy\n"
        "a2\tp2.patch\tcapi\tcpu\tcore:base.clone\twhy\n"
        "a3\tp3.patch\tcapi\tcpu\tcore:.get_config\twhy\n"
        "a4\tp4.patch\tcapi\tcpu\tcore:clone\twhy\n")
    functions = repo / "src/core/schema/functions"
    functions.mkdir(parents=True)
    (functions / "config.json").write_text('{"module": "", "functions": [{"name": "get_config"}]}')
    (functions / "base.json").write_text('{"module": "base", "functions": [{"name": "clone"}]}')
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "functions")
    problems, counts = SPA.lane_name_problems(repo, "HEAD")
    assert problems == [
        f"LANENAME a3 {SPA.ARM_TABLE}:4 names core:.get_config, which is no verify test",
        f"LANENAME a4 {SPA.ARM_TABLE}:5 names core:clone, which is no verify test"]
    assert counts == {"arms": 4, "real": 2, "none": 0, "unknown": 2}


def test_lanename_refuses_a_commit_without_the_verify_index(tmp_path):
    repo = _lanename_repo(tmp_path, "", "")
    _git(repo, "rm", "-q", SPA.VERIFY_INDEX)
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "no index")
    assert SPA.lane_name_problems(repo, "HEAD")[0] == [f"LANENAME ERROR HEAD has no {SPA.VERIFY_INDEX}"]


def test_the_repository_arms_name_only_verify_tests():
    """The committed tables against the committed verify index: no unknown name (lane w598 rewrote 147 map rows)."""
    problems, counts = SPA.lane_name_problems(ROOT, "HEAD")
    assert problems == [] and counts["unknown"] == 0 and counts["real"] > 0
