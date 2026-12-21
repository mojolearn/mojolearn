# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE RECORD of tools/ops/verdict_table.py (was tools/release_evidence_set.py; lane w520-c1, 2026-12-20) over the
CORE RECORDS (sub-lane R3, 2026-12-08): every column's core verify evidence
document, the admission of tools/ops/core_verify_admit.py and the ledger of tools/release_core_columns.py, and nothing
of the old gates. No network, no box, no library: the documents are written here in the core's formats and admitted
by the real admission code."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "ops"))
import release_core_columns as CC  # noqa: E402
import verdict_table as E  # noqa: E402  (THE RELEASE RECORD)
import core_verify_admit as A  # noqa: E402

COMMIT = "a" * 40
COLUMNS = tuple(CC.RT.release_columns())   # the CPU columns (x86-64 Linux, Arm macOS: lane w525) and one per vendor
#: (audit w525a) the machine each CPU column's document says (core_verify_merge.py "machine"; admit refuses another)
MACHINES = {"cpu": {"system": "Linux", "arch": "x86_64"}, "cpu-arm64-macos": {"system": "Darwin", "arch": "arm64"}}
LANES = ("estimator:KMeans", "estimator:PCA", "function:wilcoxon")


def put(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc, indent=1, sort_keys=True))
    return path


def digest(lane):
    return hashlib.sha256(lane.encode()).hexdigest()


def evidence(version, column, outcome="MATCHED", exit_code=0, lanes=LANES, quick=False, digests=None):
    """One column's evidence document in the core verify's format (mojolearn.core-verify-evidence.v1)."""
    cells = [dict(kind=1, lane=lane, outcome=outcome, digest=(digests or {}).get(lane, digest(lane)),
                  reference="" if outcome == "OWED" else digest(lane), ns=1000 + i)
             for i, lane in enumerate(lanes)]
    cpu = CC.RT.is_cpu_column(column)
    doc = {"format": CC.EVIDENCE_FORMAT,
           "provenance": dict(version=version, numeric_mode="identical", device_code=1 if cpu else 3,
                              vendor="cpu" if cpu else CC.COLUMNS[column][3], schema_hash=815358638501866117),
           "selection": dict(quick=quick), "cells": cells, "counts": {outcome.lower(): len(cells)},
           "verdict": "VERIFIED" if exit_code == 0 else "NO REFERENCE" if exit_code == 5 else "MISMATCH",
           "exit": exit_code}
    if column in MACHINES:
        doc["machine"] = dict(MACHINES[column])
    return doc


def make_release(tmp, version="0.9.2", commit=COMMIT, staged=False, docs=None):
    """A fake freeze directory holding the core records of a release that passed its one verification."""
    rel = tmp / ("ev-" + version) / commit[:12]
    reports = {}
    for c in COLUMNS:
        reports[c] = put(rel / "reports" / ("%s.json" % c), (docs or {}).get(c) or evidence(version, c))
    admit = rel / "admit.json"
    put(admit, A.admit(version, {c: str(p) for c, p in reports.items()}))
    ledger = put(rel / "ledger.json", CC.ledger(version, reports, admit, required=COLUMNS))
    refs = put(rel / "record-references.json", dict(lanes={lane: digest(lane) for lane in LANES},
                                                    recorded=dict(column="cpu identical", commit=commit[:10],
                                                                  lanes=len(LANES))))
    wheels = {}
    for name in ("mojolearn_core-%s-py3-none-manylinux_2_28_x86_64.whl" % version,
                 "mojolearn-%s-py3-none-macosx_14_0_arm64.whl" % version):
        wheels[name] = put(tmp / "wheels" / version / name, "wheel bytes " + name)
    put(rel / "audit.json", dict(version=version, passed=True))
    stage = None
    if staged:
        stage = rel / "record-staged"
        put(stage / "release-provenance.json", dict(schema="mojolearn.release-provenance.v1", version=version,
                                                    source_commit=commit))
    steps = {s: dict(status="done", line="done " + s, at="t") for s in ("build-linux", "candidate", "admit")}
    steps["publish"] = dict(status="owed", line="not yet", at="t")
    return E.Context(version=version, commit=commit, tooling_commit=commit, date="2026-12-08", rel=rel,
                     columns=reports, admit=admit, ledger=ledger, references=refs,
                     references_ref=commit + ":src/core/verify_references.json", staged=stage,
                     published=sorted(wheels), wheels=wheels, steps=steps, audit=rel / "audit.json",
                     sums=rel / "SHA256SUMS", logs=[rel / "logs"], box_tags=["capi-gate-nv-1"])


def files_of(root):
    d = Path(root) / E.EVIDENCE_DIR
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())


# ---------------------------------------------------------------- what the set holds
def test_the_set_holds_the_core_records_and_nothing_of_the_old_gates(tmp_path):
    root = tmp_path / "repo"
    ctx = make_release(tmp_path)
    manifest = E.write_set(ctx, root)
    names = files_of(root)
    for c in COLUMNS:
        assert "core-verify/%s.json.gz" % c in names
    for name in ("core-verify/admit.json", "core-verify/ledger.json", "core-verify/references.json", "steps.json",
                 "audit.json", "manifest.json", "README.md"):
        assert name in names, name
    assert not any(n.startswith(("gates/", "identity/", "checks/", "compile/", "ptx-proof/")) for n in names)
    assert not any(d.startswith(("gates/", "identity/")) for d, _, _, _ in E.ITEMS)
    assert manifest["columns"] == list(COLUMNS)
    assert E.audit(root / E.EVIDENCE_DIR) == []


def test_a_column_document_is_kept_byte_for_byte_and_matches_the_admission(tmp_path):
    root = tmp_path / "repo"
    ctx = make_release(tmp_path)
    manifest = E.write_set(ctx, root)
    admitted = json.loads((root / E.EVIDENCE_DIR / "core-verify" / "admit.json").read_text())
    for c in COLUMNS:
        data = gzip.decompress((root / E.EVIDENCE_DIR / "core-verify" / ("%s.json.gz" % c)).read_bytes())
        assert data == Path(ctx.columns[c]).read_bytes()
        item = next(i for i in manifest["items"] if i["path"] == "core-verify/%s.json.gz" % c)
        assert item["source_sha256"] == hashlib.sha256(data).hexdigest() == admitted["columns"][c]["sha256"]
    # the same documents give the same set bytes (gzip mtime 0)
    again = E.write_set(make_release(tmp_path), tmp_path / "repo2")
    first = {i["path"]: i["sha256"] for i in manifest["items"] if i["path"].endswith(".gz")}
    assert first == {i["path"]: i["sha256"] for i in again["items"] if i["path"].endswith(".gz")}


def test_the_references_summary_and_the_steps(tmp_path):
    root = tmp_path / "repo"
    E.write_set(make_release(tmp_path), root)
    refs = json.loads((root / E.EVIDENCE_DIR / "core-verify" / "references.json").read_text())
    assert refs["lanes"] == 3 and refs["lanes_by_kind"] == {"estimator": 2, "function": 1}
    assert refs["references"]["ref"] == COMMIT + ":src/core/verify_references.json"
    steps = json.loads((root / E.EVIDENCE_DIR / "steps.json").read_text())["steps"]
    assert sorted(steps) == ["admit", "build-linux", "candidate"]       # an owed step is not recorded as done


# ---------------------------------------------------------------- fail closed over the core records
def test_a_missing_column_fails_by_name_and_leaves_the_previous_set(tmp_path):
    root = tmp_path / "repo"
    E.write_set(make_release(tmp_path, "0.9.1"), root)
    before = files_of(root)
    ctx = make_release(tmp_path, "0.9.2", commit="b" * 40)
    Path(ctx.columns["hip"]).unlink()
    with pytest.raises(E.EvidenceError) as err:
        E.write_set(ctx, root)
    assert "core-verify/hip.json.gz" in str(err.value) and "core-verify/hip" in str(err.value)
    assert files_of(root) == before


def test_the_cpu_column_is_required(tmp_path):
    ctx = make_release(tmp_path)
    ctx.columns = {c: p for c, p in ctx.columns.items() if c != "cpu"}
    with pytest.raises(E.EvidenceError, match="the CPU column is required"):
        E.write_set(ctx, tmp_path / "repo")


def test_a_column_that_did_not_verify_is_not_recorded(tmp_path):
    docs = {"cuda": evidence("0.9.2", "cuda", outcome="DIFFERS", exit_code=1)}
    ctx = make_release(tmp_path, docs=docs)
    with pytest.raises(E.EvidenceError, match="core-verify/cuda: cuda column: verdict MISMATCH"):
        E.write_set(ctx, tmp_path / "repo")


def test_a_column_with_owed_lanes_is_not_recorded_until_its_references_are(tmp_path):
    docs = {"cpu": evidence("0.9.2", "cpu", outcome="OWED", exit_code=5)}
    ctx = make_release(tmp_path, docs=docs)
    with pytest.raises(E.EvidenceError, match="OWED, no recorded reference yet"):
        E.write_set(ctx, tmp_path / "repo")


def test_a_document_changed_after_its_admission_fails(tmp_path):
    ctx = make_release(tmp_path)
    doc = json.loads(Path(ctx.columns["metal"]).read_text())
    doc["cells"][0]["ns"] += 1
    put(ctx.columns["metal"], doc)
    with pytest.raises(E.EvidenceError, match="the metal column's document .* is not the bytes it admitted"):
        E.write_set(ctx, tmp_path / "repo")


def test_columns_that_disagree_are_not_recorded(tmp_path):
    docs = {"hip": evidence("0.9.2", "hip", digests={"estimator:PCA": "f" * 64})}
    ctx = make_release(tmp_path, docs=docs)
    assert json.loads(Path(ctx.admit).read_text())["verdict"] == "NOT ADMITTED"
    with pytest.raises(E.EvidenceError, match="core-verify/admit: .*NOT ADMITTED"):
        E.write_set(ctx, tmp_path / "repo")


def test_a_partial_run_is_not_a_column(tmp_path):
    docs = {"hip": evidence("0.9.2", "hip", quick=True)}
    with pytest.raises(E.EvidenceError, match="a partial run"):
        E.write_set(make_release(tmp_path, docs=docs), tmp_path / "repo")


def test_a_document_of_another_version_is_stale(tmp_path):
    ctx = make_release(tmp_path, "0.9.2")
    put(ctx.columns["cuda"], evidence("0.9.1", "cuda"))
    with pytest.raises(E.EvidenceError) as err:
        E.write_set(ctx, tmp_path / "repo")
    assert "version 0.9.1, not 0.9.2" in str(err.value) and "is stale" in str(err.value)


def test_nothing_is_taken_from_the_previous_set(tmp_path):
    root = tmp_path / "repo"
    E.write_set(make_release(tmp_path), root)
    ctx = make_release(tmp_path, "0.9.3", commit="b" * 40)
    ctx.audit = root / E.EVIDENCE_DIR / "audit.json"
    with pytest.raises(E.EvidenceError, match="nothing is carried over|stale"):
        E.write_set(ctx, root)


# ---------------------------------------------------------------- the set as a whole
def test_the_set_is_written_once_and_replaces_the_previous_one_completely(tmp_path):
    root = tmp_path / "repo"
    E.write_set(make_release(tmp_path, "0.9.1"), root)
    put(root / E.EVIDENCE_DIR / "planted-stale.json", "{}")            # anything left from before
    manifest = E.write_set(make_release(tmp_path, "0.9.2", commit="b" * 40), root)
    assert "planted-stale.json" not in files_of(root)
    assert manifest["release"]["version"] == "0.9.2"
    assert json.loads((root / E.EVIDENCE_DIR / "manifest.json").read_text())["release"]["source_commit"] == "b" * 40
    assert not list((root / E.EVIDENCE_DIR).parent.glob(".release_evidence.new-*"))
    assert E.EVIDENCE_DIR == "docs/tests/latest/release"   # the one home (lane w520-c1)


def test_optional_items_are_listed_as_absent(tmp_path):
    ctx = make_release(tmp_path)
    Path(ctx.audit).unlink()
    manifest = E.write_set(ctx, tmp_path / "repo")
    absent = {a["path"] for a in manifest["absent_optional"]}
    assert {"audit.json", "SHA256SUMS", "publish/published-check.json", "core-verify/admitted.json"} <= absent
    assert not any(a.startswith("file-admission-") for a in absent)   # nothing was staged


def test_staged_items_enter_when_a_record_step_stages_them(tmp_path):
    root = tmp_path / "repo"
    ctx = make_release(tmp_path, staged=True)
    E.write_set(ctx, root)
    assert json.loads((root / E.EVIDENCE_DIR / "release-provenance.json").read_text())["version"] == "0.9.2"


def test_git_keeps_one_set_per_tag_and_reads_the_history(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout
    run("init", "-q")
    run("config", "user.email", "fixture@example.invalid")
    run("config", "user.name", "Fixture")
    first = make_release(tmp_path, "0.9.1", staged=True)
    E.write_set(first, root)
    put(root / E.EVIDENCE_DIR / "only-in-0.9.1.json", "{}")
    run("add", "-A", "--", E.EVIDENCE_DIR)
    run("commit", "-qm", "0.9.1")
    run("tag", "v0.9.1")
    E.write_set(make_release(tmp_path, "0.9.2", commit="b" * 40, staged=True), root)
    run("add", "-A", "--", E.EVIDENCE_DIR)
    run("commit", "-qm", "0.9.2")
    assert E.EVIDENCE_DIR + "/only-in-0.9.1.json" not in run("ls-files", E.EVIDENCE_DIR).split()
    assert json.loads(run("show", "v0.9.1:%s/manifest.json" % E.EVIDENCE_DIR))["release"]["version"] == "0.9.1"
    assert [v for v, _ in E.provenance_history(root, "HEAD")] == ["0.9.2", "0.9.1"]


def test_the_former_home_is_read_through_git(tmp_path):
    # (audit w520-c1a) the sets written before lane w520-c1 lived at FORMER_DIR; their provenance is still read
    root = tmp_path / "repo"
    root.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout
    run("init", "-q")
    run("config", "user.email", "fixture@example.invalid")
    run("config", "user.name", "Fixture")
    old = root / E.FORMER_DIR / "release-provenance.json"
    put(old, dict(schema="mojolearn.release-provenance.v1", version="0.9.0", source_commit="c" * 40))
    run("add", "-A")
    run("commit", "-qm", "0.9.0")
    run("rm", "-q", "-r", E.FORMER_DIR)
    run("commit", "-qm", "moved")
    E.write_set(make_release(tmp_path, "0.9.2", commit="b" * 40, staged=True), root)
    run("add", "-A", "--", E.EVIDENCE_DIR)
    run("commit", "-qm", "0.9.2")
    assert [v for v, _ in E.provenance_history(root, "HEAD")] == ["0.9.2", "0.9.0"]


def test_size_caps(tmp_path, monkeypatch):
    ctx = make_release(tmp_path)
    put(ctx.audit, dict(version="0.9.2", pad="x" * (E.FILE_CAP + 10)))
    with pytest.raises(E.EvidenceError, match="audit.json is .* over the .*cap per file"):
        E.write_set(ctx, tmp_path / "repo")
    monkeypatch.setattr(E, "TOTAL_CAP", 500)
    with pytest.raises(E.EvidenceError, match="over the 500-byte cap"):
        E.write_set(make_release(tmp_path), tmp_path / "repo2")


SECRETS = dict(token="ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4", key="AKIAABCDEFGHIJKLMNOP",
               url="https://acct.r2.cloudflarestorage.com/b/k.tgz?X-Amz-Algorithm=AWS4&X-Amz-Signature=deadbeef01",
               ip="10.1.2.3", email="someone.private@example.org", pw='"api_key": "s3cr3tvalue123"')


def test_scrubbing_keeps_every_secret_out_of_the_set(tmp_path):
    root = tmp_path / "repo"
    ctx = make_release(tmp_path)
    put(ctx.audit, dict(version="0.9.2", passed=True, notes=SECRETS, loopback="127.0.0.1:8080"))
    ctx.steps["candidate"]["line"] = "done see " + SECRETS["url"] + " by " + SECRETS["email"]
    manifest = E.write_set(ctx, root)
    d = root / E.EVIDENCE_DIR
    blob = "".join((d / f).read_text(errors="replace") for f in files_of(root) if not f.endswith(".gz"))
    for value in ("A1b2C3d4E5f6G7h8", "AKIAABCDEFGHIJKLMNOP", "X-Amz-Signature=deadbeef01", "10.1.2.3",
                  "someone.private@example.org", "s3cr3tvalue123"):
        assert value not in blob, value
    assert "127.0.0.1:8080" in blob
    item = next(i for i in manifest["items"] if i["path"] == "audit.json")
    assert item["redactions"] >= 5 and item["source_sha256"] != item["sha256"]
    assert E.audit(d) == []


def test_a_secret_in_a_verbatim_item_fails_instead_of_editing_it(tmp_path):
    ctx = make_release(tmp_path)
    doc = json.loads(Path(ctx.columns["cpu"]).read_text())
    doc["provenance"]["host"] = SECRETS["email"]
    docs = {"cpu": doc}
    ctx = make_release(tmp_path, docs=docs)
    with pytest.raises(E.EvidenceError, match="core-verify/cpu.json.gz holds email; a verbatim item is never edited"):
        E.write_set(ctx, tmp_path / "repo")


def test_manifest_hashes_and_the_audit_catch_a_changed_file(tmp_path):
    root = tmp_path / "repo"
    ctx = make_release(tmp_path)
    manifest = E.write_set(ctx, root)
    d = root / E.EVIDENCE_DIR
    for item in manifest["items"]:
        assert E.sha256_file(d / item["path"]) == item["sha256"] and item["producer"]
    assert {w["file"] for w in manifest["wheels"]} == set(ctx.wheels)
    assert any(r.get("r2_tag") == "capi-gate-nv-1" for r in manifest["references"])
    assert any(r["what"] == "core verify references" for r in manifest["references"])
    assert not any(str(r.get("path", "")).startswith(str(Path.home())) for r in manifest["references"])
    (d / "steps.json").write_text("{}")
    assert any("steps.json does not match" in p for p in E.audit(d))


def test_the_audit_reads_a_gzipped_document_back(tmp_path):
    root = tmp_path / "repo"
    E.write_set(make_release(tmp_path), root)
    d = root / E.EVIDENCE_DIR
    manifest = json.loads((d / "manifest.json").read_text())
    other = gzip.compress(b'{"format": "something else"}\n', mtime=0)
    (d / "core-verify" / "hip.json.gz").write_bytes(other)
    for item in manifest["items"]:
        if item["path"] == "core-verify/hip.json.gz":
            item["sha256"] = hashlib.sha256(other).hexdigest()     # a forger who rewrote the hash but not the source
    (d / "manifest.json").write_text(json.dumps(manifest))
    assert any("hip.json.gz does not hold the bytes its manifest names" in p for p in E.audit(d))
