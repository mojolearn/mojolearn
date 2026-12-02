# SPDX-License-Identifier: Apache-2.0
"""tools/coverage_four.py: the four coverage properties of every public name (lane cov-audit-all, 2026-12-01).
Source reading only; nothing of the product is imported or built.

The live tree must pass --check (every gap listed in tools/identity_lanes/coverage_four_owed.tsv, no stale row), the
committed table must be what the tool writes, and the rules must classify the cases they were written for."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("coverage_four", ROOT / "tools/coverage_four.py")
cf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cf)


def _rows():
    return {row["name"]: row for row in cf.build()}


def test_live_tree_passes_check(capsys):
    assert cf.main(["--check"]) == 0, capsys.readouterr().out[-2000:]


def test_committed_table_is_current(tmp_path):
    out = tmp_path / "table.tsv"
    assert cf.main(["--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == cf.OUT.read_text(encoding="utf-8"), (
        "docs/plans/COVERAGE_FOUR_2026-12-01.tsv is stale: rerun python3 tools/coverage_four.py")


def test_every_property_cell_has_a_state():
    for row in _rows().values():
        for p in cf.PROPERTIES:
            assert row[p] == "had" or row[p].split(":", 1)[0] in ("had", "gap", "cannot", "n/a"), (row["name"], p)


def test_fitted_classes_and_functions_have_a_digest():
    rows = _rows()
    # the three fitted classes of existing families that had no digest_ before this lane
    for name in ("mojolearn.KaplanMeierFitter", "mojolearn.CoxPHFitter", "mojolearn.NonlinearMixedEffects"):
        assert rows[name]["digest"] == "had:digest_", rows[name]
    assert rows["mojolearn.Ridge"]["digest"] == "had:digest_"
    # a public function's result is digested by mojolearn.digest
    assert rows["mojolearn.metrics.accuracy_score"]["digest"] == "had:mojolearn.digest(result)"


def test_constants_and_modules_are_not_counted():
    rows = _rows()
    assert rows["mojolearn.lowbit.FORMATS"]["fault"].startswith("n/a:a constant")


def test_reexports_and_aliases_share_their_lanes():
    rows = _rows()
    # mojolearn.linalg.expm is mojolearn.pharmacometrics.expm; lowbit.materialize is lowbit.unpack
    assert rows["mojolearn.linalg.expm"]["lanes"].startswith("had:")
    assert rows["mojolearn.lowbit.materialize"]["lanes"].startswith("had:")


def test_census_overcredit_is_dropped():
    # sequence-projected-lstm (an ops-session LSTM lane) is credited by the census with constructors of every family;
    # its own source never names them, so it gives them no lane and no arm
    row = _rows()["mojolearn.KaplanMeierFitter"]
    assert "sequence-projected-lstm" not in row["lanes"]


def test_removed_census_names_have_no_row():
    rows = _rows()
    assert "mojolearn.SmallMLPTrainer" not in rows
    # the census was regenerated after wave D (51a37a5ce7) and no longer names it; a census name the package
    # dropped is listed in STALE and never given a row
    assert not set(cf.STALE) & set(rows)


def test_unlisted_gap_and_stale_owed_row_fail(tmp_path):
    rows = cf.build()
    owed = tmp_path / "owed.tsv"
    owed.write_text("mojolearn.Ridge\tfault\tnot a gap\n", encoding="utf-8")
    open_gaps, stale = cf.apply_owed([dict(r) for r in rows], owed)
    assert ("mojolearn.Ridge", "fault") in stale
    assert open_gaps, "with an empty owed list the new families' known gaps are open"


def test_one_body_finds_restated_kernels_and_not_the_fixed_soft_pass():
    hits = cf.mirrored_bodies()
    # the HDBSCAN soft pass's host column calls the kernels' bodies (lane cov-audit-all, 2026-12-01)
    assert not [h for h in hits if h[0] == "hdbscan/host/hdbscan_host_oracle.mojo"
                and h[1].startswith(("soft_", "dist_membership", "exemplar_min_dist"))]
    # every listed restatement was converted (one-body-2, ce1d0a95da: 16 -> 0 rows)
    assert hits == []


def test_one_body_still_finds_a_restated_kernel(tmp_path, monkeypatch):
    # the detector on a small tree: a host file naming a device kernel in a comment and never in code is a hit; one
    # that calls it, or names it under the independent-oracle marker, is not
    (tmp_path / "fam" / "host").mkdir(parents=True)
    (tmp_path / "fam" / "device.mojo").write_text("def scale_kernel(x):\n    pass\ndef shift_kernel(x):\n    pass\n"
                                                   "def other_kernel(x):\n    pass\n")
    (tmp_path / "fam" / "host" / "oracle.mojo").write_text(
        "# scale_kernel\nvar y = x * 2\nvar z = shift_kernel(x)\n" + cf.INDEPENDENT_ORACLE + " other_kernel\n")
    monkeypatch.setattr(cf, "ROOT", tmp_path)
    assert cf.mirrored_bodies(["fam/device.mojo", "fam/host/oracle.mojo"]) == [
        ("fam/host/oracle.mojo", "scale_kernel", "fam/device.mojo")]
