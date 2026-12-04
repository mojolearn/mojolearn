# SPDX-License-Identifier: Apache-2.0
"""tools/release_evidence_set.py: the one committed release evidence set (no network, no box)."""
import json
import re
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_evidence_set as E  # noqa: E402
import release_reuse  # noqa: E402

COMMIT = "a" * 40
PLATFORMS = ["linux", "nvidia", "amd", "linux-meta", "macos"]


def put(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return path


def make_release(tmp, version="0.9.1", commit=COMMIT, single=False):
    """A fake freeze directory holding every item a default-mode release produces."""
    rel = tmp / ("ev-" + version) / commit[:12]
    staged = rel / "record-staged"
    wheels = {}
    for p in PLATFORMS:
        put(staged / ("alpha-manifest-%s.json" % p), dict(version=version, files={"w-%s.whl" % p: "0" * 64}))
        put(staged / ("file-admission-%s.json" % p), dict(passed=True))
        wheels[p] = put(tmp / "wheels" / version / ("mojolearn_%s-%s-py3-none-any.whl" % (p.replace("-", "_"), version)),
                        "wheel bytes " + p + version)
    put(staged / "release-provenance.json", dict(schema="mojolearn.release-provenance.v1", version=version,
                                                 source_commit=commit))
    put(staged / "binding-identities.json", dict(bindings={}))
    put(rel / "identity-at-freeze" / "report.json", dict(schema="mojolearn.identity-at-freeze.v1", adopted=True))
    for v in ("nvidia", "amd"):
        put(rel / "gates" / v / "gate-smoke.json", dict(version=version, vendor=v, source_commit=commit, verdict="PASS",
                                                        counts={"PASSED": 5, "FAILED": 0},
                                                        measure={"expected": 5, "planned_whole_plan": 5, "failed": []}))
        put(rel / "gates" / v / ("runtime-%s" % v) / "runtime-report.json", dict(status="passed"))
        put(rel / "gates" / v / "job" / "box-facts.txt",
            "nproc=48\ncpu_model=Some CPU\nmem_total_kb=1000\nkernel=6.8\ngpu=Some GPU, 48 GB, 1.0\n")
        put(rel / "gates" / v / "job" / "busy-cores.tsv", "1\t40\t48\n2\t46\t48\n")
    put(rel / "gate-apple" / "adapters" / "adapter-smoke.json", dict(status="PASSED"))
    put(rel / "rehearsal.log", "PASS docs-facts (3s)\nFAIL x (2s, exit 1) log y\n# REHEARSAL PASSED\n")
    put(rel / "cross-compile.json", dict(schema="mojolearn.release-cross-compile.v1", commit=commit, verdict="PASS"))
    put(rel / "reuse" / "plan.json", dict(commit=commit, rows=[dict(key="k", decision="BUILD", reason="changed")],
                                          previous=dict(version="0.9.0")))
    put(rel / "testpypi-rehearsal" / "rehearsal.json", dict(version=version, commit=commit, problems=[]))
    put(rel / "published-check" / "published-report.json", dict(version=version, ok=True))
    table = put(rel / "table.json", dict(cells={"knn/base": {"fit": dict(ref="abc", cols={"nvidia": 1, "amd": 2}),
                                                             "x": dict(ref="n/a:none", cols={})}}))
    steps = {s: dict(done=True, commit=commit, at="t", result="PASS " + s) for s in
             ("rehearsal", "finish-line", "publish-macos")}
    return E.Context(version=version, commit=commit, tooling_commit=commit, date="2026-11-06", rel=rel, staged=staged,
                     published=list(PLATFORMS), wheels=wheels, single=single,
                     gate_dirs={v: rel / "gates" / v for v in ("nvidia", "amd")}, steps=steps, adapters=True,
                     table=table, table_ref=commit + ":table.json", box_tags=["rel-gate-nv-1"])


def files_of(root):
    d = Path(root) / E.EVIDENCE_DIR
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())


def test_the_set_is_written_once_and_replaces_the_previous_one_completely(tmp_path):
    root = tmp_path / "repo"
    first = make_release(tmp_path, "0.9.1")
    put(first.rel / "gates" / "nvidia" / "autograd-smoke.json", dict(version="0.9.1"))   # optional, only in 0.9.1
    E.write_set(first, root)
    assert "gates/nvidia/autograd-smoke.json" in files_of(root)
    put(root / E.EVIDENCE_DIR / "planted-stale.json", "{}")            # anything left from before
    second = make_release(tmp_path, "0.9.2", commit="b" * 40)
    manifest = E.write_set(second, root)
    names = files_of(root)
    assert "planted-stale.json" not in names and "gates/nvidia/autograd-smoke.json" not in names
    assert manifest["release"]["version"] == "0.9.2"
    on_disk = json.loads((root / E.EVIDENCE_DIR / "manifest.json").read_text())
    assert on_disk["release"]["source_commit"] == "b" * 40
    assert json.loads((root / E.EVIDENCE_DIR / "release-provenance.json").read_text())["version"] == "0.9.2"
    assert not list((root / "bench" / "results").glob(".release_evidence.new-*"))


def test_git_add_of_the_directory_drops_the_old_sets_files(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout
    run("init", "-q")
    run("config", "user.email", "fixture@example.invalid")
    run("config", "user.name", "Fixture")
    first = make_release(tmp_path, "0.9.1")
    put(first.rel / "gates" / "amd" / "autograd-smoke.json", dict(version="0.9.1"))
    E.write_set(first, root)
    run("add", "-A", "--", E.EVIDENCE_DIR)
    run("commit", "-qm", "0.9.1")
    run("tag", "v0.9.1")
    E.write_set(make_release(tmp_path, "0.9.2", commit="b" * 40), root)
    run("add", "-A", "--", E.EVIDENCE_DIR)
    run("commit", "-qm", "0.9.2")
    tracked = run("ls-files", E.EVIDENCE_DIR).split()
    assert E.EVIDENCE_DIR + "/gates/amd/autograd-smoke.json" not in tracked
    old = json.loads(run("show", "v0.9.1:%s/manifest.json" % E.EVIDENCE_DIR))
    assert old["release"]["version"] == "0.9.1"
    assert [v for v, _ in E.provenance_history(root, "HEAD")] == ["0.9.2", "0.9.1"]


def test_a_missing_required_item_fails_by_name_and_leaves_the_previous_set(tmp_path):
    root = tmp_path / "repo"
    E.write_set(make_release(tmp_path, "0.9.1"), root)
    before = files_of(root)
    ctx = make_release(tmp_path, "0.9.2", commit="b" * 40)
    (ctx.rel / "gates" / "amd" / "gate-smoke.json").unlink()
    (ctx.rel / "testpypi-rehearsal" / "rehearsal.json").unlink()
    with pytest.raises(E.EvidenceError) as err:
        E.write_set(ctx, root)
    assert "gates/amd/gate-smoke.json" in str(err.value) and "publish/testpypi-rehearsal.json" in str(err.value)
    assert files_of(root) == before
    assert json.loads((root / E.EVIDENCE_DIR / "manifest.json").read_text())["release"]["version"] == "0.9.1"


def test_optional_items_are_listed_as_absent_not_required():
    rows = {d: req for d, _, req, _, _ in E.expand(E.Context(version="1", commit=COMMIT, tooling_commit=COMMIT,
                                                            date="d", rel=Path("/r"), staged=Path("/s"),
                                                            published=PLATFORMS))}
    assert rows["gates/nvidia/gate-smoke.json"] is True and rows["gates/nvidia/autograd-smoke.json"] is False
    assert rows["gates/nvidia/shardcheck.json"] if "gates/nvidia/shardcheck.json" in rows else True
    assert "gates/cpu/checks.json" not in rows                    # the CPU column is the one-round mode only
    single = {d: req for d, _, req, _, _ in E.expand(E.Context(version="1", commit=COMMIT, tooling_commit=COMMIT,
                                                              date="d", rel=Path("/r"), staged=Path("/s"),
                                                              published=PLATFORMS, single=True))}
    for name in ("gates/nvidia/shardcheck.json", "gates/amd/measuresmoke.json", "gates/cpu/checks.json",
                 "identity/admitted.json", "gates/amd/check-units.json"):
        assert single[name] is True, name
    assert single["gates/nvidia/gate-smoke.json"] is False


def test_a_stale_report_from_another_release_fails(tmp_path):
    ctx = make_release(tmp_path, "0.9.2", commit="b" * 40)
    put(ctx.rel / "gates" / "nvidia" / "gate-smoke.json", dict(version="0.9.1", verdict="PASS"))
    with pytest.raises(E.EvidenceError, match="gates/nvidia/gate-smoke.json.*stale"):
        E.write_set(ctx, tmp_path / "repo")


def test_nothing_is_taken_from_the_previous_set(tmp_path):
    root = tmp_path / "repo"
    E.write_set(make_release(tmp_path, "0.9.1"), root)
    ctx = make_release(tmp_path, "0.9.2", commit="b" * 40)
    ctx.gate_dirs["nvidia"] = root / E.EVIDENCE_DIR / "gates" / "nvidia"
    with pytest.raises(E.EvidenceError, match="nothing is carried over|stale"):
        E.write_set(ctx, root)


def test_size_caps(tmp_path, monkeypatch):
    ctx = make_release(tmp_path, "0.9.1")
    put(ctx.rel / "gates" / "nvidia" / "gate-smoke.json", dict(version="0.9.1", pad="x" * (E.FILE_CAP + 10)))
    with pytest.raises(E.EvidenceError, match="gates/nvidia/gate-smoke.json is .* over the .*cap per file"):
        E.write_set(ctx, tmp_path / "repo")
    monkeypatch.setattr(E, "TOTAL_CAP", 500)
    with pytest.raises(E.EvidenceError, match="over the 500-byte cap"):
        E.write_set(make_release(tmp_path, "0.9.1"), tmp_path / "repo2")


SECRETS = dict(token="ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4", key="AKIAABCDEFGHIJKLMNOP",
               url="https://acct.r2.cloudflarestorage.com/b/k.tgz?X-Amz-Algorithm=AWS4&X-Amz-Signature=deadbeef01",
               ip="10.1.2.3", ip2="47.47.180.32", email="someone.private@example.org",
               pw='"api_key": "s3cr3tvalue123"', bearer="Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345")


def test_scrubbing_keeps_every_secret_out_of_the_set(tmp_path):
    root = tmp_path / "repo"
    ctx = make_release(tmp_path, "0.9.1")
    put(ctx.rel / "gates" / "nvidia" / "gate-smoke.json", dict(version="0.9.1", verdict="PASS", notes=SECRETS,
                                                               loopback="127.0.0.1:8080", version_like="0.8.65"))
    ctx.steps["finish-line"]["result"] = "PASS see " + SECRETS["url"] + " by " + SECRETS["email"]
    manifest = E.write_set(ctx, root)
    blob = "".join((root / E.EVIDENCE_DIR / f).read_text(errors="replace") for f in files_of(root))
    for value in ("A1b2C3d4E5f6G7h8", "AKIAABCDEFGHIJKLMNOP", "X-Amz-Signature=deadbeef01", "10.1.2.3",
                  "47.47.180.32", "someone.private@example.org", "s3cr3tvalue123", "abcdefghijklmnopqrstuvwxyz012345"):
        assert value not in blob, value
    assert "127.0.0.1:8080" in blob and "0.8.65" in blob
    item = next(i for i in manifest["items"] if i["path"] == "gates/nvidia/gate-smoke.json")
    assert item["redactions"] >= 7 and item["source_sha256"] != item["sha256"]
    assert E.audit(root / E.EVIDENCE_DIR) == []


def test_a_secret_in_a_verbatim_item_fails_instead_of_editing_it(tmp_path):
    ctx = make_release(tmp_path, "0.9.1")
    put(ctx.staged / "binding-identities.json", dict(bindings={}, note="pushed by " + SECRETS["email"]))
    with pytest.raises(E.EvidenceError, match="binding-identities.json holds email; a verbatim item is never edited"):
        E.write_set(ctx, tmp_path / "repo")


def test_manifest_hashes_match_and_name_producer_and_wheel_bytes(tmp_path):
    root = tmp_path / "repo"
    ctx = make_release(tmp_path, "0.9.1")
    manifest = E.write_set(ctx, root)
    d = root / E.EVIDENCE_DIR
    assert E.audit(d) == []
    for item in manifest["items"]:
        assert E.sha256_file(d / item["path"]) == item["sha256"]
        assert item["producer"]
    gate = next(i for i in manifest["items"] if i["path"] == "gates/amd/gate-smoke.json")
    assert sorted(a["platform"] for a in gate["against"]) == ["amd", "linux"]
    assert gate["against"][0]["sha256"] == E.sha256_file(ctx.wheels[gate["against"][0]["platform"]])
    assert {w["platform"] for w in manifest["wheels"]} == set(PLATFORMS)
    facts = json.loads((d / "gates/nvidia/box-facts.json").read_text())
    assert facts["cores"] == 48 and facts["busy_cores"] == dict(samples=2, median=46, max=46, of=48)
    summary = json.loads((d / "identity/table-summary.json").read_text())
    assert summary["parts"] == 1 and summary["parts_equal_on_every_column"] == 1
    assert any(r.get("r2_tag") == "rel-gate-nv-1" for r in manifest["references"])
    assert any(r["what"] == "reuse plan" for r in manifest["references"])
    assert not any(str(r.get("path", "")).startswith(str(Path.home())) for r in manifest["references"])
    # a tampered file is caught by the audit
    (d / "steps.json").write_text("{}")
    assert any("steps.json does not match" in p for p in E.audit(d))


def test_previous_release_reads_the_one_set(tmp_path):
    root = tmp_path / "repo"
    assert release_reuse.previous_release(root) is None
    put(root / E.LEGACY_DIR / "2026-11-04_pypi_0865" / "alpha-manifest-linux.json", dict(version="0.8.65"))
    assert release_reuse.previous_release(root) is None           # the dated records are not read any more
    put(root / E.EVIDENCE_DIR / "release-provenance.json", dict(version="0.8.66"))
    put(root / E.EVIDENCE_DIR / "alpha-manifest-linux.json",
        dict(version="0.8.66", files={"mojolearn_core-0.8.66-x.whl": "1" * 64},
             qualification_reuse=dict(source_commit=COMMIT)))
    put(root / E.EVIDENCE_DIR / "binding-identities.json", {})
    prev = release_reuse.previous_release(root)
    assert prev["version"] == "0.8.66" and prev["source_commit"] == COMMIT
    assert prev["record_dir"] == str(root / E.EVIDENCE_DIR)
    assert prev["identities"] == str(root / E.EVIDENCE_DIR / "binding-identities.json")
    assert prev["linux"] == dict(wheel="mojolearn_core-0.8.66-x.whl", sha256="1" * 64)


def test_history_reads_removed_dated_records_through_git(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout
    run("init", "-q")
    run("config", "user.email", "fixture@example.invalid")
    run("config", "user.name", "Fixture")
    prov = lambda v: dict(schema="mojolearn.release-provenance.v1", version=v, source_commit=COMMIT)
    put(root / E.LEGACY_DIR / "2026-11-01_pypi_0864" / "release-provenance.json", prov("0.8.64"))
    put(root / E.LEGACY_DIR / "2026-11-04_pypi_0865" / "release-provenance.json", prov("0.8.65"))
    run("add", "-A")
    run("commit", "-qm", "dated records")
    run("mv", E.LEGACY_DIR + "/2026-11-04_pypi_0865", E.EVIDENCE_DIR)
    run("rm", "-rq", E.LEGACY_DIR)
    run("commit", "-qm", "one set")
    assert not (root / E.LEGACY_DIR).exists()
    assert sorted(v for v, _ in E.provenance_history(root, "HEAD")) == ["0.8.64", "0.8.65"]


def test_the_coverage_evidence_reads_the_set_through_git(tmp_path):
    import release_coverage_source_evidence as C
    root = tmp_path / "repo"
    root.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout
    run("init", "-q")
    run("config", "user.email", "fixture@example.invalid")
    run("config", "user.name", "Fixture")
    put(root / E.EVIDENCE_DIR / "release-provenance.json",
        dict(schema="mojolearn.release-provenance.v1", version="0.9.0", source_commit="1" * 40))
    run("add", "-A")
    run("commit", "-qm", "0.9.0")
    put(root / E.EVIDENCE_DIR / "release-provenance.json",
        dict(schema="mojolearn.release-provenance.v1", version="0.9.1", source_commit="2" * 40))
    run("commit", "-qam", "0.9.1")
    assert C.published_base(root, "HEAD", "0.9.2") == ("0.9.1", "2" * 40)
    assert C.published_base(root, "HEAD", "0.9.1") == ("0.9.0", "1" * 40)      # from the set's git history


def identity_column(out, column, label, wheels, lanes, seconds, start, end):
    """A fake tools/identity_wheel_record.py output for one column: its record file and provenance next to it."""
    rec = out / label / "w0"
    cells = {"%s/base" % lane: dict(timing=dict(total_seconds=seconds, stages={})) for lane in lanes}
    put(rec / ("%s.lanes-1.identical.json" % label),
        dict(commit=COMMIT, vendor=label, platform="Linux-x86_64", cells=cells, complete=True,
             timing_env=dict(started_utc=start, cpu_model="Some CPU")))
    put(rec / ("%s.lanes-1.provenance.txt" % label), "commit=%s\nlabel=%s\ndate=%s\n" % (COMMIT, label, end))
    return dict(label=label, owed=len(lanes), reused=7, rc=0,
                chunks=[dict(worker=0, device=0, lanes=len(lanes), rc=0, records=[])])


def identity_fixture(ctx):
    """The five identity columns, the gate checks and the admission of a single release (fixture)."""
    rel = ctx.rel
    wheel_lines = ["%s %s" % (Path(w).name, E.sha256_file(w)) for w in ctx.wheels.values()]
    for vendor, columns in (("nvidia", (("nvidia", "nvidia-l40s"), ("ptx", "nvidia-ptx-l40s-sm80"))),
                            ("amd", (("amd", "amd-mi325x"),))):
        out = rel / "gates" / vendor / "identity"
        doc = dict(schema="mojolearn.identity-wheels.v1", ok=True, wheels=wheel_lines, columns={
            c: identity_column(out, c, label, wheel_lines, ["knn", "pca"], 30.0, "2026-11-06T10:00:00Z",
                               "2026-11-06T10:05:00Z") for c, label in columns})
        put(out / "identity-wheels.json", doc)
        put(rel / "gates" / vendor / "units" / "check-units.json", dict(ok=True))
        put(rel / "gates" / vendor / "shardcheck" / "shardcheck.json",
            dict(schema="mojolearn.logical-shard-identity.v1", vendor=vendor, counts=[1, 2],
                 lanes={"knn": dict(verdict="MATCH"), "pca": dict(verdict="MATCH")}, ok=True))
        put(rel / "gates" / vendor / "measuresmoke" / "measuresmoke.json",
            dict(vendor=vendor, ok=True, plan_count=5, counts=dict(PASS=4, UNSUPPORTED=1, FAIL=0)))
    apple = rel / "identity-wheels" / "apple"
    put(apple / "identity-wheels.json", dict(ok=True, wheels=wheel_lines[-1:], columns={
        "apple": identity_column(apple, "apple", "apple-m2pro", wheel_lines, ["knn"], 12.5, "2026-11-06T09:00:00Z",
                                 "2026-11-06T09:01:00Z")}))
    for i in range(2):
        shard = rel / "identity-wheels" / "cpu" / "artifacts" / ("cpu-wheel-identity-%d" % i)
        put(shard / "identity-wheels.json", dict(ok=True, wheels=wheel_lines[:1], columns={
            "cpu": identity_column(shard, "cpu", "cpu", wheel_lines, ["knn%d" % i], 100.0, "2026-11-06T08:0%d:00Z" % i,
                                   "2026-11-06T08:3%d:00Z" % i)}))
    put(rel / "identity-wheels" / "cpu" / "artifacts" / "cpu-wheel-checks" / "checks.json", dict(ok=True))
    ctx.identity_admitted = dict(source_commit=COMMIT, commit="c" * 40, table_sha256="d" * 64)
    return ctx


def test_summary_md_is_written_from_a_fixture_evidence_dir(tmp_path):
    ctx = identity_fixture(make_release(tmp_path, "0.9.3", single=True))
    root = tmp_path / "repo"
    manifest = E.write_set(ctx, root)
    d = root / E.EVIDENCE_DIR
    text = (d / "SUMMARY.md").read_text()
    lines = text.splitlines()
    assert len(lines) <= E.SUMMARY_MAX_LINES
    assert "SUMMARY.md" in {i["path"] for i in manifest["items"]} and E.audit(d) == []
    assert "SUMMARY.md" in (d / "README.md").read_text()
    assert lines[0] == "# Mojolearn 0.9.3: release evidence summary"
    assert "`v0.9.3`" in text and COMMIT in text and "2026-11-06" in text
    # the five columns, each with its label, lanes run / reused, lane seconds, start and end
    for title, label in (("NVIDIA native", "nvidia-l40s"), ("NVIDIA PTX", "nvidia-ptx-l40s-sm80"), ("AMD", "amd-mi325x"),
                         ("Apple", "apple-m2pro"), ("CPU", "cpu")):
        row = next(x for x in lines if x.startswith("| %s | `%s` |" % (title, label)))
        assert row.endswith("| ok |"), row
    nv = next(x for x in lines if x.startswith("| NVIDIA native |"))
    assert "Some GPU, 48 GB, 1.0" in nv and "2 / 7" in nv and "1m 00s" in nv
    assert "2026-11-06T10:00:00Z | 2026-11-06T10:05:00Z" in nv
    cpu = next(x for x in lines if x.startswith("| CPU |"))
    assert "2 / 14" in cpu and "3m 20s" in cpu and "2026-11-06T08:00:00Z | 2026-11-06T08:31:00Z" in cpu
    # the exact wheel bytes each column recorded from, and the published wheels with their sha256
    for w in ctx.wheels.values():
        assert E.sha256_file(w) in text and Path(w).name in text
    assert "Parts that differ between columns: **0**" in text and "Admission problems" not in text
    assert "`" + "d" * 64 + "`" in text and "c" * 40 in text
    assert "nvidia multi-GPU check: **PASS**, 2 of 2 lanes MATCH" in text
    assert "amd measurement smoke: **PASS**, 4 passed, 1 unsupported, 0 failed of 5 recipes" in text
    assert 'pip install "mojolearn[verify]==0.9.3"' in text and "python -m mojolearn verify" in text
    assert "rel-gate-nv-1" in text and "python3 tools/box_persist.py fetch --tag rel-gate-nv-1" in text
    assert "[`identity/table-summary.json`](identity/table-summary.json)" in text
    assert "{" not in text.split("## Check it")[0].split("## Identity columns")[1]    # links, never pasted JSON


def test_summary_md_reports_a_coverage_gap_apart_from_agreement(tmp_path):
    ctx = make_release(tmp_path, "0.9.4")
    ctx.table.write_text(json.dumps(dict(cells={"knn/base": {"fit": dict(ref="a", cols={"nvidia": 1, "amd": 2}),
                                                             "predict": dict(ref="b", cols={"nvidia": 1})}})))
    E.write_set(ctx, tmp_path / "repo")
    text = (tmp_path / "repo" / E.EVIDENCE_DIR / "SUMMARY.md").read_text()
    assert "Parts that differ between columns: **0** of 2 (1 equal on every column)" in text
    assert "Coverage: 1 part(s) are not run on every column" in text and "**no**" not in text
    assert "recorded no identity column on its wheels" in text


def bincache_rows(rows):
    return "".join("2026-11-07T20:00:00Z\tbindings/merged_build.sh\tmiss+built-cached\t%s\t%s\tpython/mojolearn/%s=%s\n"
                   % ("k" * 64, sec, so, "e" * 64) for so, sec in rows)


def test_summary_md_says_where_the_time_went(tmp_path):
    ctx = make_release(tmp_path, "0.8.66", single=False)
    prev_commit = "f" * 40
    put(ctx.rel / "reuse" / "plan.json", dict(commit=COMMIT, rows=[], previous=dict(version="0.8.65",
                                                                                    source_commit=prev_commit)))
    # this release's step records (end stamp + seconds): rehearsal, then cross-compile, then linux-builds on the
    # path; macos-build ran beside them and ended last
    ctx.steps = {
        "rehearsal": dict(done=True, commit=COMMIT, at="2026-11-07T17:58:40Z", seconds=10.0, result="PASS"),
        "cross-compile": dict(done=True, commit=COMMIT, at="2026-11-07T18:33:59Z", seconds=2128.3, result="PASS"),
        "linux-builds": dict(done=True, commit=COMMIT, at="2026-11-07T19:37:45Z", seconds=3826.7, result="PASS"),
        "macos-build": dict(done=True, commit=COMMIT, at="2026-11-07T20:22:55Z", seconds=8582.3, result="PASS"),
        "freeze-version": dict(done=True, commit=COMMIT, at="2026-11-07T17:58:29Z", seconds=0.0, result="x"),
        "finish-line": dict(done=True, commit=COMMIT, at="t", result="PASS finish-line"),
    }
    put(ctx.rel / "macos-bincache" / "provenance" / "provenance.tsv", bincache_rows([
        ("host/_mojolearn_native_classical_host.so", 8163.0), ("host/_mojolearn_native_tokenizer_host.so", 8119.0),
        ("host/_mojolearn_native_x_host.so", 2539.7), ("identical/_mojolearn_native.so", 1.0)]))
    put(ctx.rel / "legs" / "cuda-sm_80" / "GHA" / "shards" / "0" / "bincache" / "provenance.tsv", bincache_rows([
        ("host/_mojolearn_native_tokenizer_host.so", 1504.3)]))
    put(ctx.rel / "legs" / "cuda-sm_80" / "wall.txt", "wall_seconds=2553 run=1 conclusion=success\n")
    prev = tmp_path / "0.8.65"
    put(prev / "state.json", dict(steps={"linux-builds": dict(seconds=3000.0), "cross-compile": dict(seconds=None)}))
    put(prev / prev_commit[:12] / "macos-bincache" / "provenance" / "provenance.tsv", bincache_rows([
        ("host/_mojolearn_native_tokenizer_host.so", 4282.3), ("host/_mojolearn_native_tokenizer_host.so", 108.4),
        ("host/_mojolearn_native_host.so", 4213.6)]))
    put(prev / prev_commit[:12] / "legs" / "cuda-sm_80" / "wall.txt", "wall_seconds=2712\n")
    root = tmp_path / "repo"
    E.write_set(ctx, root)
    d = root / E.EVIDENCE_DIR
    text = (d / "SUMMARY.md").read_text()
    assert len(text.splitlines()) <= E.SUMMARY_MAX_LINES == 220
    section = text.split("## Where the time went")[1].split("## Full logs")[0]
    lines = section.splitlines()
    # every step with seconds, longest first, with the previous release's seconds and the change
    rows = [x for x in lines if x.startswith("| ") and not x.startswith(("| step", "| where"))
            and "`" not in x]
    assert [x.split(" | ")[0][2:] for x in rows] == ["macos-build", "linux-builds", "cross-compile", "rehearsal",
                                                     "freeze-version"]
    assert "| linux-builds | 3826.7 | 3000.0 | +826.7 (+28%) |" in lines
    assert "| cross-compile | 2128.3 | - | - |" in lines
    # the slowest build groups, with the previous release's longest build of the same binding
    assert "| macOS | `_mojolearn_native_classical_host.so` | 8163.0 | new | - |" in lines
    assert "| macOS | `_mojolearn_native_tokenizer_host.so` | 8119.0 | 4282.3 | +3836.7 (+90%) |" in lines
    assert "| cuda-sm_80 | `_mojolearn_native_tokenizer_host.so` | 1504.3 | new | - |" in lines
    assert "Linux leg wall seconds: cuda-sm_80 2553 (0.8.65 2712)" in section
    # the longest path: rehearsal -> cross-compile -> linux-builds; macos-build overlaps and is the last to end
    path = [x for x in lines if x.startswith("- ") and " to 2026-" in x]
    assert [x.split(":")[0][2:] for x in path] == ["rehearsal", "macos-build"]
    assert "- macos-build: 2026-11-07T17:59:52Z to 2026-11-07T20:22:55Z, 2h 23m 02s, after 1m 13s idle" in lines
    without_macos = {k: v for k, v in ctx.steps.items() if k != "macos-build"}
    assert [c[0] for c in E.critical_path(without_macos)] == ["rehearsal", "cross-compile", "linux-builds"]
    assert json.loads((d / "steps.json").read_text())["steps"]["linux-builds"]["seconds"] == 3826.7


def test_summary_md_lists_the_slowest_identity_lanes(tmp_path):
    out = tmp_path / "ident"
    identity_column(out, "amd", "amd-mi325x", [], ["knn", "pca", "svm", "gp", "rf", "lr"], 10.0, "2026-11-06T10:00:00Z",
                    "2026-11-06T10:05:00Z")
    rec = next(out.rglob("*.identical.json"))
    doc = json.loads(rec.read_text())
    doc["cells"]["gp/base"]["timing"]["total_seconds"] = 400.0
    doc["cells"]["svm/other"] = dict(timing=dict(total_seconds=95.0))
    rec.write_text(json.dumps(doc))
    facts = E.column_record_facts([out], "amd-mi325x")
    assert facts["lane_top"][:2] == [("gp", 400.0), ("svm", 105.0)] and len(facts["lane_top"]) == 5
    assert facts["lane_seconds"] == 545.0


# ---------------------------------------------------------------- the published check: index lag is never recorded
def test_an_index_lag_published_report_is_refused_and_says_so(tmp_path):
    # 0.8.66 run v (2026-11-08): PyPI had not listed the macOS file, pip resolved nothing, the report FAILED
    root = tmp_path / "repo"
    E.write_set(make_release(tmp_path, "0.9.1"), root)
    before = files_of(root)
    ctx = make_release(tmp_path, "0.9.2", commit="b" * 40)
    put(ctx.rel / "published-check" / "published-report.json", dict(
        version="0.9.2", status="failed", exit_code=1, mismatch=[], failure="index-lag",
        failure_why="the index did not list mojolearn-0.9.2-py3-none-macosx_26_0_arm64.whl after 900s (46 polls)"))
    with pytest.raises(E.EvidenceError, match="publish/published-check.json is an INDEX LAG failure, not a hash "
                                              "mismatch.*not recorded.*published again"):
        E.write_set(ctx, root)
    assert files_of(root) == before


def test_one_published_item_replaces_the_per_vendor_ones(tmp_path):
    ctx = make_release(tmp_path, "0.9.3")
    dests = [row[0] for row in E.expand(ctx)]
    assert "publish/published-check.json" in dests and not any(
        d.startswith("publish/published-") and d != "publish/published-check.json" for d in dests)


def test_a_hash_mismatch_is_recorded_and_the_summary_names_it_apart_from_index_lag(tmp_path):
    root = tmp_path / "repo"
    ctx = make_release(tmp_path, "0.9.3")
    put(ctx.rel / "published-check" / "published-report.json", dict(
        version="0.9.3", status="failed", exit_code=1, failure="hash-mismatch",
        failure_why="w.whl published %s, candidate %s" % ("a" * 64, "b" * 64),
        mismatch=[dict(file="w.whl", published_sha256="a" * 64, candidate_sha256="b" * 64)]))
    E.write_set(ctx, root)
    text = (root / E.EVIDENCE_DIR / "SUMMARY.md").read_text()
    assert "## Published checks" in text
    assert "published-check: **FAIL: HASH MISMATCH**" in text and "a" * 64 in text and "INDEX LAG" not in text


def test_summary_reads_device_driver_box_and_times_from_the_records_run_block(tmp_path):
    # lane post-record-device-time: where a record carries `run`, the identity table reads the machine, driver,
    # box, start/end and record seconds from it, ahead of the gate's box-facts and the provenance date
    ctx = identity_fixture(make_release(tmp_path, "0.9.4", single=True))
    out = ctx.rel / "gates" / "nvidia" / "identity"
    for label, model in (("nvidia-l40s", "NVIDIA L40S"), ("nvidia-ptx-l40s-sm80", "NVIDIA L40S")):
        f = out / label / "w0" / ("%s.lanes-1.identical.json" % label)
        doc = json.loads(f.read_text())
        doc["run"] = dict(schema=1, device=dict(kind="gpu", backend="cuda", model=model, count_used=1, unit="devices"),
                          driver=dict(nvidia_driver="550.54.15", cuda="12.4", glibc="2.39"), mojo="Mojo 26.1.0",
                          started_utc="2026-11-06T09:58:00Z", finished_utc="2026-11-06T10:07:00Z",
                          seconds_total=540.0, seconds_per_lane={"knn": 30.0, "pca": 30.0},
                          wheels=None, box=dict(provider="runpod", id="pod123", source="IDENTITY_RECORD_BOX"),
                          unavailable={})
        put(f, doc)
    root = tmp_path / "repo"
    E.write_set(ctx, root)
    lines = (root / E.EVIDENCE_DIR / "SUMMARY.md").read_text().splitlines()
    assert any(x.startswith("| column | label | machine | driver | box |") for x in lines)
    nv = next(x for x in lines if x.startswith("| NVIDIA native |"))
    assert "| NVIDIA L40S |" in nv and "Some GPU" not in nv                    # the record, not box-facts
    assert "cuda 12.4, glibc 2.39, nvidia_driver 550.54.15" in nv and "runpod:pod123" in nv
    assert "9m 00s" in nv                                                     # record seconds
    assert "2026-11-06T09:58:00Z | 2026-11-06T10:07:00Z" in nv                 # run start / end, not provenance
    assert nv.endswith("| ok |")
    # one SUMMARY.md: the human summary, with the soft failures as its section, listed once in the manifest
    manifest = json.loads((root / E.EVIDENCE_DIR / "manifest.json").read_text())
    assert [i["path"] for i in manifest["items"]].count("SUMMARY.md") == 1
    assert "## Soft failures (fix lanes owed)" in lines and E.audit(root / E.EVIDENCE_DIR) == []


VERDICT = re.compile(r"\*\*(yes|no|FAIL[^*]*|FAILED|PASS)\*\*", re.I)


def _verdict_lines_without_numbers(text):
    """Lines that state a bold verdict but give no count to back it: the wording a reader cannot check."""
    return [ln for ln in text.splitlines() if VERDICT.search(ln) and not re.search(r"\d", VERDICT.sub("", ln))]


@pytest.mark.parametrize("release", ["0.9.3", "0.9.4"])
def test_every_verdict_in_the_summary_states_its_numbers(tmp_path, release):
    # A bare yes/no/FAIL reads as a verdict on the whole release; every one must carry the counts it stands on,
    # and agreement is never a yes/no: it is the count of parts that differ.
    ctx = make_release(tmp_path, release)
    if release == "0.9.4":
        ctx.table.write_text(json.dumps(dict(cells={"knn/base": {"fit": dict(ref="a", cols={"nvidia": 1, "amd": 2}),
                                                                 "predict": dict(ref="b", cols={"nvidia": 1})}})))
    E.write_set(ctx, tmp_path / "repo")
    text = (tmp_path / "repo" / E.EVIDENCE_DIR / "SUMMARY.md").read_text()
    assert _verdict_lines_without_numbers(text) == []
    assert "agree: **" not in text
