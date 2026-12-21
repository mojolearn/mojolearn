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
