# SPDX-License-Identifier: Apache-2.0
"""INCREMENTAL COMPILATION AND TESTING OF A ROUND (lane w679, 2026-12-23; Andrew, forwarding an analysis of round six:
"Separate the cost of genuinely changed code from unnecessary repeated work. Do not weaken verification or reuse stale
evidence. Report the expected and actual time by stage."). Runs on macOS: no compiler, no box, no R2; every decision is
traced through the code that makes it (tools/ops/check_tiers.py, unit_store.py, verdict_table.py, compile_sched.py,
capi_smoke.sh)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools"), str(ROOT / "tools" / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import built_bytes  # noqa: E402
import capi_split  # noqa: E402
import check_tiers as CT  # noqa: E402
import compile_sched as CS  # noqa: E402
import native_testsuite_cache as ntc  # noqa: E402
import native_testsuite_groups as ntg  # noqa: E402
import unit_store as us  # noqa: E402
import verdict_table as VT  # noqa: E402


def _text(rel: str) -> str:
    return (ROOT / rel).read_text()


def _digest(word: str) -> str:
    return built_bytes.DIGEST_FORM + ":" + hashlib.sha256(word.encode()).hexdigest()


def _record(**libs) -> dict:
    return {"schema": built_bytes.RECORD_SCHEMA, "target": "host", "mode": "identical",
            "front": "libmojolearn_core.so", "libraries": {n: _digest(v) for n, v in libs.items()},
            "helpers": {"libMojolearnMath.so": "h1", "libmojolearn_select.so": "h2"}}


# ---- item 1: "rebuilt" is decided against the evidence's bytes, never against what a new box had to place ----------

def test_every_library_fetched_with_the_evidences_code_puts_no_case_in_scope():
    # round 6: a new box fetched all 30 libraries (plan "all" against its empty store) and the scope read "all"
    reach = {"alpha": [], "beta": ["alpha"], "gamma": []}
    now = _record(front="F", alpha="A", beta="B", gamma="G")
    assert CT.evidence_scope(now, _record(front="F", alpha="A", beta="B", gamma="G"), reach) == (
        "none", "every library's code is the code the evidence ran on")
    # the box's own plan said "all" (empty store): that word is what it placed, not what changed
    assert CT.changed_scope("all", reach) == "all"


def test_one_changed_unit_scopes_its_cases_and_its_callers_and_the_front_or_a_helper_scopes_every_case():
    reach = {"alpha": [], "beta": ["alpha"], "gamma": []}
    evidence = _record(front="F", alpha="A", beta="B", gamma="G")
    scope, why = CT.evidence_scope(_record(front="F", alpha="A2", beta="B", gamma="G"), evidence, reach)
    assert scope == "alpha,beta" and why.endswith("alpha")           # beta's lanes reach alpha (THE SEAM REACH)
    assert CT.evidence_scope(_record(front="F2", alpha="A", beta="B", gamma="G"), evidence, reach)[0] == "all"
    other_helper = dict(_record(front="F", alpha="A", beta="B", gamma="G"), helpers={"libMojolearnMath.so": "h9",
                                                                                   "libmojolearn_select.so": "h2"})
    assert CT.evidence_scope(other_helper, evidence, reach)[0] == "all"
    # no evidence record, no digest, another column: every case (nothing is known to be unchanged)
    assert CT.evidence_scope(_record(front="F"), None, reach)[0] == "all"
    assert CT.evidence_scope(None, evidence, reach)[0] == "all"
    no_digest = _record(front="F", alpha="A", beta="B", gamma="G")
    no_digest["libraries"]["gamma"] = built_bytes.NO_DIGEST
    assert CT.evidence_scope(no_digest, evidence, reach)[0] == "gamma"
    assert CT.evidence_scope(dict(evidence, mode="fast"), evidence, reach)[0] == "all"


def test_the_evidences_library_bytes_are_written_only_with_a_passed_whole_replay(tmp_path):
    rec = _record(front="F", alpha="A")
    passed = {("adapter", "c"): {"verdict": "passed", "ran_sha": "a" * 40}}
    assert not VT.write_library_bytes(tmp_path, {}, rec, {})                 # the C runner did not run
    assert not VT.write_library_bytes(tmp_path, {("adapter", "c"): {"verdict": "failed"}}, rec, {})
    assert not VT.write_library_bytes(tmp_path, passed, None, {})            # no record of the bytes
    assert VT.read_library_bytes(tmp_path) is None
    assert VT.write_library_bytes(tmp_path, passed, rec, {("adapter", "c"): "b" * 64})
    doc = VT.read_library_bytes(tmp_path / VT.LIBRARY_BYTES)
    assert doc["record"] == rec and doc["row_bytes"] == "b" * 64 and doc["ran_sha"] == "a" * 40
    # the update writes it from the record the job's bytes keys were made of (a CPU column's only)
    src = _text("tools/ops/verdict_table.py")
    assert "write_library_bytes(table, new, bytes_record, bytes_now, repo)" in src
    assert 'bytes_record=record if a.column == "cpu" else None' in src
    # the repository copy carries it only beside the adapter c row it belongs to
    assert 'lib_bytes["row_bytes"] == crow.get(BYTES_FIELD)' in src and "dest / LIBRARY_BYTES" in src


def test_the_box_job_decides_the_case_scope_against_the_tables_library_bytes():
    job = _text("tools/ops/cpu_box_checks_job.sh")
    assert '--reference "$TABLE/library-bytes.json" --system-out "$RES/store-keys/host-identical.json"' in job
    tiers = _text("tools/ops/check_tiers.py")
    assert "scope, why = evidence_scope(bytes_now, doc[\"record\"] if doc else None, reach," in tiers
    assert 'pins=(VT.toolchain_pin(repo), (doc or {}).get("toolchain")))' in tiers
    assert "(placed: {plan}; compiled here: " in tiers and "rebuilt: {plan}" not in tiers
    # the C runner's own files and records against the same reference (cases --reference, audit w679a)
    assert '--units "${9:-none}" --out-dir "$5" --reference "${11}"; then cases=$5' in job
    assert '"${SCHED_UNIT_JOBS:-1}" "$TABLE/library-bytes.json") ;;' in job


# ---- audit w679a: every dependency of a carried or narrowed result is in its key; each planted change reruns ------

def test_a_toolchain_pin_other_than_the_evidences_puts_every_case_in_scope(tmp_path):
    # the Mojo runtime the units load is in no library's bytes: same unit bytes, another pixi.lock, every case
    reach = {"alpha": [], "beta": ["alpha"]}
    rec = _record(front="F", alpha="A", beta="B")
    pin = {"pixi.toml": "1", "pixi.lock": "2"}
    assert CT.evidence_scope(rec, rec, reach, pins=(pin, dict(pin)))[0] == "none"
    scope, why = CT.evidence_scope(rec, rec, reach, pins=(pin, dict(pin, **{"pixi.lock": "3"})))
    assert scope == "all" and "toolchain pin" in why
    assert CT.evidence_scope(rec, rec, reach, pins=(pin, None))[0] == "all"      # a record with no pin
    # the record carries the pin of the checkout the replay ran in
    passed = {("adapter", "c"): {"verdict": "passed", "ran_sha": "a" * 40}}
    assert VT.write_library_bytes(tmp_path, passed, rec, {}, ROOT)
    doc = VT.read_library_bytes(tmp_path)
    assert doc["toolchain"] == VT.toolchain_pin(ROOT)
    assert doc["toolchain"]["pixi.lock"] == hashlib.sha256((ROOT / "pixi.lock").read_bytes()).hexdigest()


def test_a_changed_library_with_no_seam_reach_puts_every_case_in_scope():
    evidence = _record(front="F", alpha="A", beta="B")
    for reach in (None, {}):
        scope, why = CT.evidence_scope(_record(front="F", alpha="A2", beta="B"), evidence, reach)
        assert scope == "all" and "seam reach is not known" in why


def test_the_cases_of_a_unit_that_runs_other_units_by_a_value_are_kept_when_any_library_changed():
    # a Bagging case names only its meta-estimator; its default tree runs through the member door
    keep = CT.c_keep("trees", set())
    assert keep("E", frozenset({"BaggingClassifier"}), frozenset({"meta"}), "line")
    assert keep("X", frozenset({"adapters.single_cell.run"}), frozenset({"formats"}), "line2")
    assert not keep("E", frozenset({"Ridge"}), frozenset({"linear"}), "line3")
    assert not CT.c_keep("none", set())("E", frozenset({"BaggingClassifier"}), frozenset({"meta"}), "line")
    assert {"meta", "recipe", "formats"} <= set(CT.WRAPPING_UNITS)
    units = {u["unit"] for u in capi_split.load_map()["units"]}
    assert set(CT.WRAPPING_UNITS) <= units                          # real unit names


def test_an_oracle_the_c_runner_opens_is_in_the_adapter_c_key_and_selects_it():
    data = CT.c_runner_data(ROOT)
    # read from the runner's own sources (smoke_p3lm1.h opens tokenizer_lm1/ranks.tsv, the block parts blocks/*.oracle)
    assert "src/checks/oracle_fixtures/tokenizer_lm1/" in data and "src/checks/oracle_fixtures/blocks/" in data
    ranks = "src/checks/oracle_fixtures/tokenizer_lm1/ranks.tsv"
    assert (ROOT / ranks).is_file()
    assert VT.adapter_reads("c", ranks, data) and not VT.adapter_reads("c", ranks)
    # the planted change: the oracle's blob moves, the `adapter c` key moves, so the row runs
    blobs = {"src/capi/tests/capi_smoke.c": "b1", ranks: "r1"}
    k1 = VT.adapter_key(blobs, "c", "lib", data=data)
    assert VT.adapter_key(dict(blobs, **{ranks: "r2"}), "c", "lib", data=data) != k1
    assert "runner_data = CT.c_runner_data(repo)" in _text("tools/ops/verdict_table.py")
    assert "c" in CT.select_adapters([ranks], [], ROOT)
    # a fixture no part of the runner names selects no replay
    assert CT.select_adapters(["src/checks/oracle_fixtures/zz_never_named/x.json"], [], ROOT) == {}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_c_runners_own_files_are_read_against_the_evidences_replay_too(tmp_path):
    repo = tmp_path / "r"
    (repo / "src" / "capi" / "tests").mkdir(parents=True)
    import conformance_cases as cc
    (repo / CT.CASES_FILE).write_text("# conformance cases\n" + "".join(f"# count {k} 0\n" for k in cc.KINDS))
    (repo / "src" / "capi" / "tests" / "smoke_x.h").write_text("/* 1 */\n")
    (repo / "other.txt").write_text("1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "evidence")
    ran = _git(repo, "rev-parse", "HEAD")
    (repo / "src" / "capi" / "tests" / "smoke_x.h").write_text("/* 2 */\n")    # the runner, after the evidence
    _git(repo, "commit", "-q", "-am", "runner")
    since = _git(repo, "rev-parse", "HEAD")
    (repo / "other.txt").write_text("2\n")
    _git(repo, "commit", "-q", "-am", "other")
    sha = _git(repo, "rev-parse", "HEAD")
    ref = tmp_path / "library-bytes.json"
    passed = {("adapter", "c"): {"verdict": "passed", "ran_sha": ran}}
    assert VT.write_library_bytes(tmp_path, passed, _record(front="F"), {})
    base = ["--repo", str(repo), "cases", "--sha", sha, "--since", since, "--tier", "affected", "--adapters", "c",
            "--units", "none"]
    # against <since> alone the runner looks unchanged: a scoped replay
    assert CT.main(base + ["--out-dir", str(tmp_path / "a")]) == 0
    assert (tmp_path / "a" / "scope.tsv").read_text().startswith("c\t0 of 0 records")
    # with the evidence's replay as the reference, the runner's edit since then replays every case
    assert CT.main(base + ["--out-dir", str(tmp_path / "b"), "--reference", str(ref)]) == 0
    assert (tmp_path / "b" / "scope.tsv").read_text() == "c\tall\n"
    # a replay commit not in this history: every case
    bad = json.loads(ref.read_text())
    bad["ran_sha"] = "f" * 40
    ref.write_text(json.dumps(bad))
    assert CT.main(base + ["--out-dir", str(tmp_path / "c"), "--reference", str(ref)]) == 0
    assert (tmp_path / "c" / "scope.tsv").read_text() == "c\tall\n"


# ---- item 2: the library step's minutes when every library is fetched ---------------------------------------------

def test_the_key_record_is_written_from_the_keys_steps_verify_keys_without_a_second_staging(tmp_path, monkeypatch):
    import test_unit_store as TUS
    keys = TUS._keys()
    out = tmp_path / "a"
    rc, _build, _hooks = TUS._assemble(out, [us.DirStore(tmp_path / "store")], keys)
    assert rc == 0

    def refused(*_a, **_k):
        raise AssertionError("capi_split.py keys ran: a second staging and walk")
    monkeypatch.setattr(us.subprocess, "run", refused)
    units = {"alpha": {"key": "1" * 64, "modules": 3}, "beta": {"key": "2" * 64, "modules": 4}}
    assert us.write_unit_keys(out, keys, ROOT, {}, units=units) == 0
    stem = us.front_file(TUS.TARGET, TUS.MODE).split(".")[0]
    doc = json.loads((out / f"{stem}.unit-keys.json").read_text())
    assert doc["schema"] == capi_split.KEYS_FORMAT and doc["form"] == "split"
    assert {u: v["key"] for u, v in doc["units"].items()} == {"alpha": "1" * 64, "beta": "2" * 64}
    for u, row in doc["units"].items():
        assert row["library_sha256"] == hashlib.sha256((out / row["file"]).read_bytes()).hexdigest()
    assert units["alpha"] == {"key": "1" * 64, "modules": 3}     # the caller's facts are not changed (a copy)


def test_the_library_facts_carry_the_verify_keys_and_lib_hands_them_to_the_key_record(tmp_path):
    facts = tmp_path / "facts.json"
    build, seams = {"front": "a" * 64, "alpha": "b" * 64}, {"alpha": "s"}
    verify = {"alpha": {"key": "1" * 64, "reaches": []}}
    CT.write_lib_facts(facts, "host", "identical", build, seams, ROOT, verify=verify)
    assert CT.read_lib_facts(str(facts), "host", "identical", ROOT) == (build, seams)   # unchanged reader
    assert CT.read_lib_verify(str(facts)) == verify
    CT.write_lib_facts(facts, "host", "identical", build, seams, ROOT)
    assert CT.read_lib_verify(str(facts)) is None                  # none: the key record stages its own, as before
    tiers, vt = _text("tools/ops/check_tiers.py"), _text("tools/ops/verdict_table.py")
    assert "unit_store.write_unit_keys(d, k, r, e, units=verify)" in tiers
    assert 'CT.write_lib_facts(lib_facts_out, "host", "identical", build, seams, repo, verify=facts)' in vt
    # every sub-step is timed in the log (the 630 s the summary line did not name)
    assert "check_tiers lib: TIMES facts " in tiers and "key record %.0f s" in _text("tools/ops/unit_store.py")


class _Run:
    """subprocess.run of finish_directory: each C compile writes its -o file; the audit and the columns pass."""

    def __init__(self, selector=b"SELECTOR"):
        self.calls, self.selector = [], selector

    def __call__(self, cmd, cwd=None, env=None, stdout=None, **_k):
        self.calls.append(list(cmd))
        if "-o" in cmd:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(self.selector if "-shared" in cmd or "-dynamiclib" in cmd
                                                       else b"PROGRAM")
        if "audit" in cmd and stdout is not None:
            stdout.write("{}\n")
        return subprocess.CompletedProcess(cmd, 0)


def test_the_selectors_audit_runs_once_per_bytes_and_the_c_compiles_run_side_by_side(tmp_path, monkeypatch):
    import host_math
    monkeypatch.setattr(host_math, "staged", lambda t, m: False)
    run = _Run()
    monkeypatch.setattr(us.subprocess, "run", run)
    audits = lambda: sum(1 for c in run.calls if "audit" in c)   # noqa: E731
    assert us.finish_directory(tmp_path, "host", "identical", ROOT, {}) == 0
    assert audits() == 1 and (tmp_path / "logs" / "select-audit-passed.txt").is_file()
    # no file named libmojolearn_select.* beside the libraries is added (built_bytes HELPER_PREFIXES would count it)
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("libmojolearn_select.")) == sorted([
        "libmojolearn_select.hostmath.json", "libmojolearn_select." + ("dylib" if sys.platform == "darwin" else "so")])
    assert us.finish_directory(tmp_path, "host", "identical", ROOT, {}) == 0
    assert audits() == 1                                            # the same bytes: not audited again
    run.selector = b"OTHER SELECTOR"
    assert us.finish_directory(tmp_path, "host", "identical", ROOT, {}) == 0
    assert audits() == 2                                            # other bytes: audited
    src = _text("tools/ops/unit_store.py")
    assert "concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs))" in src


# ---- item 3 and 9: the fast programs by their keys -----------------------------------------------------------------

def test_the_fast_programs_are_taken_and_put_by_their_keys_through_r2():
    fast = _text("tools/ops/fast_checks_build.sh")
    assert 'NC_TS_URLS="${NC_TS_URLS-}"' in fast and 'NC_TS_UPLOADS="${NC_TS_UPLOADS-}"' in fast
    assert "NC_TS_URLS= \\" not in fast                            # was: blanked, every program box-only
    job = _text("tools/ops/cpu_box_checks_job.sh")
    unit = job[job.index("\n        fastchecks-*)\n"):job.index("\n        build-cpu)\n")]
    assert 'NC_TS_UPLOADS="$RES/ts-uploads"' in unit
    reached, why = CT.fast_reach(ROOT, ["x"], "", "HEAD")
    assert reached and "taken by its key where a store holds it" in why


# ---- item 4: a program keeps its members (so its key) when another family changes ---------------------------------

def test_the_programs_of_an_unchanged_unit_keep_their_members_when_another_units_selection_changes():
    rows = [(("b1", "b2"), 400.0, 1e6), (("b3",), 100.0, 1e6), (("a1", "a2", "a3"), 600.0, 1e6)]
    rec = ntg.FrontRecord(rows)

    def fresh(ms):
        return [[m] for m in sorted(ms)]
    # unit b's checks are all selected again: its recorded dealing is kept (same members, same generated driver)
    kept = ntg.dealing_holds(["b1", "b2", "b3"], rec, 300.0, fresh)
    assert sorted(map(tuple, kept)) == [("b1", "b2"), ("b3",)]
    # unit a changed and only a1 is selected now: b's programs are dealt by their own record, whatever a does
    rows2 = rows + [(("a1",), 200.0, 1e6)]
    assert sorted(map(tuple, ntg.dealing_holds(["b1", "b2", "b3"], ntg.FrontRecord(rows2), 300.0, fresh))) == \
        [("b1", "b2"), ("b3",)]


# ---- item 5: a fixture-only or verify-table change compiles no product library ------------------------------------

FIXTURE_CHANGE = ["python_capi/mojolearn_capi/models/verify_index.rows",
                  "python_capi/mojolearn_capi/models/verify_table_cluster.rows",
                  "src/core/verify_references/cluster.json"]


def test_a_fixture_or_verify_table_change_rebuilds_no_library_unit():
    # the library's inputs: its Mojo sources, its schema and header, its build steps (check_tiers.library_changed)
    assert CT.library_changed(FIXTURE_CHANGE) == []
    # no build-written source is made from them (native_testsuite_cache.generated_inputs: the generators' inputs)
    generated = ntc.generated_inputs()
    assert not [p for p in FIXTURE_CHANGE for ins in generated.values() for i in ins if i and CT._under(p, [i, i.rstrip("/") + "/"])]
    # no build key reads them: the toolchain pin, the build steps (capi_split.KEY_BUILD) and LIBRARY_BUILD
    keyed = capi_split.KEY_TOOLCHAIN + capi_split.KEY_BUILD + CT.LIBRARY_BUILD
    assert not [p for p in FIXTURE_CHANGE if CT._under(p, keyed)]
    # so no unit is reached, whatever its staged closure (a closure holds staged Mojo files only)
    closures = {"front": {"core/verify_data.mojo", "core/verify_run.mojo"}, "cluster": {"cluster/kmeans.mojo"}}
    units, _why = CT.changed_units(FIXTURE_CHANGE, closures, generated, keyed)
    assert units == []
    # and no fast program compiles for it (none of its build inputs moved)
    assert not [p for p in FIXTURE_CHANGE if CT._under(p, CT.FAST_BUILD_INPUTS)]
    # the C runner replays for it only through its verify part, which the verify keys hold (capi_split.verify_keys:
    # the unit's table, its slice of the index, its references and the fixtures); the verify data are read at run time
    verify_data = _text("src/core/verify_data.mojo")
    assert 'comptime VERIFY_INDEX_FILE = "verify_index.rows"' in verify_data
    assert not [p for p in (ROOT / "src" / "core").glob("verify_table_*.mojo")]
    # (lane w1114: the one body of that part is verify_data.unit_part, which the release's decision reads too)
    assert "VD.unit_part(index, name, verify_models()" in _text("tools/ops/capi_split.py")
    data_src = _text("tools/ops/verify_data.py")
    part = data_src[data_src.index("def unit_part("):data_src.index("def is_shared(")]
    for word in ('h.update(b"refs\\0"', 'h.update(b"table\\0" + body)', 'h.update(b"index\\0"', 'h.update(b"fixtures\\0"',
                 "unit_slice(ix, unit)", 'ix["every"] = fixtures_sha(ix)'):
        assert word in part, word


def test_each_run_row_names_its_cause_and_each_carried_row_its_key(tmp_path):
    keys = {("native", "a_check"): "k1", ("native", "b_check"): "k2", ("native", "c_check"): "k3",
            ("adapter", "c"): "k4"}
    rows = {("native", "a_check"): {"kind": "native", "name": "a_check", "verdict": "passed", "key": "k1",
                                    "ran_sha": "1" * 40, "ran_date": "", "job": "", "seconds": "3", "log": "",
                                    "detail": ""},
            ("native", "b_check"): {"kind": "native", "name": "b_check", "verdict": "passed", "key": "old",
                                    "ran_sha": "2" * 40, "ran_date": "", "job": "", "seconds": "3", "log": "",
                                    "detail": ""},
            ("adapter", "c"): {"kind": "adapter", "name": "c", "verdict": "failed", "key": "k4", "ran_sha": "3" * 40,
                               "ran_date": "", "job": "", "seconds": "9", "log": "", "detail": ""}}
    (tmp_path / "logs" / "native").mkdir(parents=True)
    (tmp_path / "logs" / "native" / "a_check.txt").write_text("check: a_check\n")
    run, carried, counts = VT.plan(keys, rows, tmp_path)
    causes = {(k, n): why for k, n, why in counts["causes"]}
    assert [r["name"] for r in carried] == ["a_check"]
    assert causes[("native", "b_check")] == "stale: its key moved since its last run at 2222222222"
    assert causes[("native", "c_check")] == "missing: no recorded run"
    assert causes[("adapter", "c")].startswith("failed before: a failed row always runs again")
    out = tmp_path / "plan"
    VT.write_table(tmp_path, rows, sha="9" * 40, job="t")
    (tmp_path / "keys.tsv").write_text("# %s sha %s tier main\n" % (VT.KEYS_FORMAT, "9" * 40)
                                       + "".join(f"{k}\t{n}\t{v}\t-\n" for (k, n), v in keys.items()))
    assert VT.main(["plan", "--keys", str(tmp_path / "keys.tsv"), "--table", str(tmp_path), "--out", str(out),
                    "--adapters", "all", "--cores", "2"]) == 0
    assert "native\tb_check\tstale: its key moved since its last run at 2222222222\n" in (out / "run.tsv").read_text()


# ---- items 6 and 7: the C replay's parts side by side, a crash's lines at once -------------------------------------

def test_the_parts_the_program_lists_are_exactly_the_blocks_of_the_whole_run():
    src = _text("src/capi/tests/capi_smoke.c")
    main = src[src.index("int main(int argc, char **argv) {"):]
    parts = set(re.findall(r'"([a-z0-9_]+)"', main[main.index("static const char *const PARTS[] = {"):
                                                    main.index("};", main.index("PARTS[] = {"))]))
    blocks = set(re.findall(r'strcmp\(part, "([a-z0-9_]+)"\)', main))
    assert parts == blocks
    # the listing leaves out only p3sv_audit, which the whole run runs inside p3surv, and verify_units, some of the lanes
    # `verify` runs (audit w984a: tools/ops/capi_smoke.sh starts it itself); `est` alone is every estimator
    assert 'if (strcmp(PARTS[p], "p3sv_audit") && strcmp(PARTS[p], "verify_units")) printf("%s\\n", PARTS[p]);' in main
    assert 'if (part && !strcmp(part, "verify_units")) smoke_verify_units();' in main
    assert 'if (part && !strcmp(part, "est") && argc > 2) smoke_only = argv[2];' in main
    assert 'if (part && !strcmp(part, "p3sv_audit")) p3sv_audit();' in main
    each = _text("tools/ops/capi_smoke_each.sh")
    assert '"$bin" --parts' in each and "wave2=" not in each       # one list: the program's (core_asks was lost)


def _fake_repo(tmp_path: Path) -> Path:
    """A tree holding tools/ops/capi_smoke.sh, a stand-in library and a `cc` that writes stand-in programs."""
    repo = tmp_path / "repo"
    (repo / "tools" / "ops").mkdir(parents=True)
    shutil.copy(ROOT / "tools" / "ops" / "capi_smoke.sh", repo / "tools" / "ops" / "capi_smoke.sh")
    (repo / "build" / "capi").mkdir(parents=True)
    ext = "dylib" if sys.platform == "darwin" else "so"
    (repo / "build" / "capi" / f"libmojolearn_core.{ext}").write_bytes(b"lib")
    estimator = ("#!/bin/sh\ncase \"$1\" in\n"
                 "--parts) printf 'alpha\\nbravo\\ncharlie\\n' ;;\n"
                 "alpha) echo \"part alpha in $MOJOLEARN_CASE_DIR\"; [ -d \"$TMPDIR\" ] && echo 'alpha tmp ok' ;;\n"
                 "bravo) echo 'bravo case 7 starts'; echo 'bravo last line'; exit 139 ;;\n"
                 "charlie) echo 'capi_smoke: member cases: 2 replayed, 0 of another column skipped'; "
                 "echo 'CONFORMANCE replayed 2 failed 0' ;;\n"
                 "'') echo 'the whole run'; echo 'capi_smoke: PASS' ;;\nesac\n")
    function = "#!/bin/sh\necho 'function_smoke: replayed 3 generated cases'\necho 'CONFORMANCE replayed 3 failed 0'\n"
    (tmp_path / "estimator.sh").write_text(estimator)
    (tmp_path / "function.sh").write_text(function)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cc = bin_dir / "cc"
    cc.write_text("#!/bin/sh\nout=''; src=''\nwhile [ $# -gt 0 ]; do case \"$1\" in -o) out=$2; shift ;; "
                  "*capi_smoke.c) src=e ;; *function_smoke.c) src=f ;; esac; shift; done\n"
                  "if [ \"$src\" = e ]; then cp '%s' \"$out\"; else cp '%s' \"$out\"; fi\nchmod +x \"$out\"\n"
                  % (tmp_path / "estimator.sh", tmp_path / "function.sh"))
    cc.chmod(0o755)
    return repo


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("xargs") is None, reason="needs bash and xargs")
def test_the_parts_run_side_by_side_and_a_crashed_part_names_itself_at_once(tmp_path):
    repo = _fake_repo(tmp_path)
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", CAPI_SMOKE_JOBS="3")
    env.pop("MOJOLEARN_CASE_DIR", None)
    done = subprocess.run(["bash", "tools/ops/capi_smoke.sh"], cwd=repo, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 139, done.stderr            # the crash's status (128 + SIGSEGV), as the one process gave
    err, out = done.stderr, done.stdout
    assert "CAPI_SMOKE_STOP: part bravo exited 139: its last 30 lines before it stopped" in err
    assert "CAPI_SMOKE_STOP: [bravo] bravo last line" in err
    assert "CAPI_SMOKE_STOP: the parts that stopped: bravo" in err
    # every part's whole output, in the parts' order, then the function smoke's (the counts the summary reads)
    assert out.index("capi_smoke: part alpha exited 0") < out.index("capi_smoke: part bravo exited 139") \
        < out.index("capi_smoke: part charlie exited 0") < out.index("function_smoke: replayed 3 generated cases")
    assert "alpha tmp ok" in out and "/part_alpha" in out             # its own case directory and TMPDIR
    assert out.count("CONFORMANCE replayed") == 2 and "the whole run" not in out


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("xargs") is None, reason="needs bash and xargs")
def test_each_verify_unit_runs_in_a_process_of_its_own_beside_the_parts(tmp_path):
    """audit w984a: MOJOLEARN_VERIFY_EACH's units, each `capi_smoke verify_units` with that unit as the scope under the
    caller's strict word; on Linux the libraries it opened stand in the log; a failing unit fails the smoke."""
    repo = _fake_repo(tmp_path)
    for name in ("opened_lib.sh", "verify_times.py"):
        (repo / "tools" / "ops" / name).write_text(
            _text("tools/ops/" + name) if name.endswith(".sh") else "import sys\nprint('LINES', len(sys.argv) - 2)\n")
    program = tmp_path / "estimator.sh"
    program.write_text("#!/bin/sh\ncase \"$1\" in\n--parts) printf 'alpha\\n' ;;\nalpha) echo 'part alpha' ;;\n"
                       "verify_units) echo \"unit $MOJOLEARN_VERIFY_UNITS strict $MOJOLEARN_VERIFY_STRICT\"\n"
                       "  echo '{}' > \"$CAPI_SMOKE_VERIFY_OUT\"\n"
                       "  [ -z \"$LD_DEBUG_OUTPUT\" ] || printf '%s\\n' \"  9:\ttransferring control: $0\" "
                       "\"  9:\tfile=/l/libmojolearn_core.so [0]\" \"  9:\tfile=/l/libmojolearn_unit_$MOJOLEARN_VERIFY_UNITS.so [0]\""
                       " > \"$LD_DEBUG_OUTPUT.9\"\n  [ \"$MOJOLEARN_VERIFY_UNITS\" != bad ] ;;\nesac\n")

    def run(units, *args):
        env = dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", MOJOLEARN_VERIFY_EACH=units,
                   MOJOLEARN_VERIFY_UNITS="none", MOJOLEARN_VERIFY_STRICT="1")
        for name in ("CAPI_SMOKE_JOBS", "MOJOLEARN_CASE_DIR"):
            env.pop(name, None)
        return subprocess.run(["bash", "tools/ops/capi_smoke.sh", *args], cwd=repo, env=env, capture_output=True,
                              text=True, timeout=120)
    done = run("linear,trees")
    assert done.returncode == 0, done.stderr
    assert "part alpha" in done.stdout and "unit linear strict 1" in done.stdout and "unit trees strict 1" in done.stdout
    assert "LINES 2" in done.stdout
    said = {ln for ln in done.stdout.splitlines() if ln.startswith("capi_smoke: verify unit ")}
    if sys.platform.startswith("linux"):
        assert said == {f"capi_smoke: verify unit {u} opened front,{u}" for u in ("linear", "trees")}
        assert dict(VT._C_UNIT_OPENED.findall(done.stdout)) == {u: f"front,{u}" for u in ("linear", "trees")}
    else:
        assert said == set()                                 # no trace, no record: the row goes by its key
    assert not list(repo.glob("build/capi/capi_smoke_parts_*/*.trace.*"))
    assert run("linear,bad").returncode != 0
    ext = "dylib" if sys.platform == "darwin" else "so"
    (repo / "build" / "capi" / f"libmojolearn_core_sm_80_fast.{ext}").write_bytes(b"lib")
    assert run("linear", "--target", "sm_80", "--mode", "fast").returncode == 2


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_gpu_column_runs_the_one_process_whatever_the_jobs(tmp_path):
    # audit w679a: one device, its memory unreserved: parts side by side only on the host column
    repo = _fake_repo(tmp_path)
    ext = "dylib" if sys.platform == "darwin" else "so"
    (repo / "build" / "capi" / f"libmojolearn_core_sm_80_fast.{ext}").write_bytes(b"lib")
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", CAPI_SMOKE_JOBS="3")
    env.pop("MOJOLEARN_CASE_DIR", None)
    done = subprocess.run(["bash", "tools/ops/capi_smoke.sh", "--target", "sm_80", "--mode", "fast"], cwd=repo, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "the whole run" in done.stdout and "capi_smoke: part " not in done.stdout
    assert "capi_smoke: target sm_80: the one process" in done.stderr
    adapters = _text("tools/ops/adapter_tests_job.sh")
    assert '[ "$LIB_NAME" = mojolearn_core ] || smoke_jobs=1' in adapters
    assert '[ "$LIB_NAME" = mojolearn_core ] || CAPI_SMOKE_JOBS=1' in adapters


def test_no_two_parts_or_programs_share_a_fixed_cache_path():
    # audit w679a: p3lm1's corpus cache was build/capi/lm1-cache, the cache_dir of the function smoke's
    # lm_corpus.prepare case too; the two programs now run at once, so the part takes its own case directory
    lm1 = _text("src/capi/tests/smoke_p3lm1.h")
    assert 'const char *case_dir = getenv("MOJOLEARN_CASE_DIR");' in lm1
    assert 'int n = snprintf(cache, sizeof cache, "%s/lm1-cache", case_dir);' in lm1
    assert '"build/capi/lm1-cache"' in _text("src/capi/tests/function_conformance_lm1.json")   # the function smoke's
    # every part's case directory and TMPDIR are its own
    smoke = _text("tools/ops/capi_smoke.sh")
    assert 'MOJOLEARN_CASE_DIR="$CAPI_SMOKE_PART_CASES/part_$p"' in smoke and 'TMPDIR="$d.tmp"' in smoke


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_without_jobs_the_one_process_runs_as_before(tmp_path):
    repo = _fake_repo(tmp_path)
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    env.pop("CAPI_SMOKE_JOBS", None)
    env.pop("MOJOLEARN_CASE_DIR", None)
    done = subprocess.run(["bash", "tools/ops/capi_smoke.sh"], cwd=repo, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr
    assert "the whole run" in done.stdout and "capi_smoke: part " not in done.stdout


def test_the_box_job_deals_the_replay_cores_and_forwards_its_stop_lines():
    job = _text("tools/ops/cpu_box_checks_job.sh")
    assert 'lines+=("adapters	adapters	$AD_PEAK	each=$CORES")' in job
    assert 'CAPI_SMOKE_JOBS="${10}"' in job
    assert '"$VERIFY_STRICT" "$CASE_UNITS" "${SCHED_UNIT_JOBS:-1}" "$TABLE/library-bytes.json") ;;' in job
    tick = job[job.index("sched_on_tick() {"):job.index("sched_pending_note() {")]
    assert "    capi_stop_tick\n" in tick
    assert "grep -a '^CAPI_SMOKE_STOP: ' \"$log\"" in job and 'say "C REPLAY ${l}"' in job
    assert '[ "$name" != adapters ] || capi_stop_tick end' in job
    assert 'export CAPI_SMOKE_JOBS=${CAPI_SMOKE_JOBS:-$smoke_jobs}' in _text("tools/ops/adapter_tests_job.sh")


# ---- item 8: the plan before a box is rented, and the same table with the actual ends -----------------------------

def test_decide_fetches_only_what_the_change_does_not_reach_and_r2_still_holds():
    names = ["front", "alpha", "beta", "gamma"]
    recorded = {"front": "kf", "alpha": "ka", "beta": "kb"}
    rows = {n: (act, why) for n, act, why in us.decide(names, {"alpha"}, "1 changed file", recorded,
                                                       {"kf", "ka"}, "a" * 40)}
    assert rows["front"][0] == "fetch" and "R2 holds the store key it had there (kf)" in rows["front"][1]
    assert rows["alpha"] == ("compile", "the change since aaaaaaaaaa reaches it (1 changed file)")
    assert rows["beta"][0] == "compile" and "R2 lacks the store key it had there (kb)" in rows["beta"][1]
    assert rows["gamma"] == ("compile", "the last job (aaaaaaaaaa) had no such library")
    assert all(a == "compile" for _n, a, _w in us.decide(names, set(), "", None, {"kf"}, ""))
    assert {a for _n, a, _w in us.decide(names, set(), "", recorded, None, "a" * 40)} == {"compile"}


def test_explain_prints_each_library_the_tests_and_the_stages_and_simulates_only_the_compiles(tmp_path, capsys):
    umap = tmp_path / "units.json"
    umap.write_text(json.dumps({"units": [{"unit": "alpha"}, {"unit": "beta"}]}))
    decide = tmp_path / "decide.tsv"
    decide.write_text("front\tfetch\tR2 holds it\nalpha\tcompile\tthe change reaches it\nbeta\tfetch\tR2 holds it\n")
    ev = tmp_path / "ev"
    ev.mkdir()
    (ev / "run.tsv").write_text("native\tx_check\tstale: its key moved since its last run at 1111111111\n")
    (ev / "carried.txt").write_text("CARRIED native y_check passed at 2222222222\n"
                                    "CARRIED native z_check passed at 2222222222\n"
                                    "CARRIED adapter c passed at 2222222222 by the built library's bytes (its key moved)\n")
    reached = tmp_path / "reached.txt"
    reached.write_text("z_check\n")
    rc = CS.main(["plan", "--explain", "--cores", "4", "--build", "host:identical:0", "--units-map", str(umap),
                  "--decide", f"host:identical:{decide}", "--only", "--toolchain", "t", "--staging-s", "60",
                  "--tests-s", "120", "--evidence-dir", str(ev), "--reached", str(reached), "--reached-why", "w"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "EXPLAIN library host identical alpha: compile: the change reaches it" in out
    assert "EXPLAIN library host identical beta: fetch: R2 holds it" in out
    assert "EXPLAIN libraries host identical: 1 to compile, 2 to fetch" in out
    assert "PLAN host identical (priority 0): 1 libraries" in out           # only the compile is simulated
    assert "EXPLAIN tests run: 1 native rows, stale" in out and "EXPLAIN tests run: 1 native rows, reached (z_check)" in out
    assert "EXPLAIN tests carried: 1 native rows by its key" in out          # z_check left the carried rows
    assert "EXPLAIN tests carried: 1 adapter rows by the built library's bytes" in out
    assert "| host identical | lib-cpu |" in out and "| tests (checks, adapters, verify smoke) |" in out
    assert re.search(r"EXPLAIN wall: about \d+ min on 4 cores", out)
    # lane w976: the two checks that run are in no recorded program: 2 x 90 s of compile on 4 cores, once; the reached
    # one adds its run alone (120 / 4) to the 120 s of the evidence plan
    assert "PLAN 2 native checks are in no planned and no recorded program: 90 s of compile each, 45 s over 4 cores" in out
    assert "EXPLAIN tests: 1 rows the change reaches add about 30 s on 4 cores" in out
    assert "+ compiles never recorded 45 s + tests' runs 150 s) x 1.5" in out


def test_explain_never_gives_an_optimistic_wall_without_its_words(tmp_path, capsys):
    # audit w679a: round 6's results hold no store keys, no table and no compile records
    umap = tmp_path / "units.json"
    umap.write_text(json.dumps({"units": [{"unit": "alpha"}]}))
    rc = CS.main(["plan", "--explain", "--cores", "4", "--build", "host:identical:0", "--units-map", str(umap),
                  "--only", "--toolchain", "t", "--tests-s", "0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "EXPLAIN libraries host identical: no decide file: every library counted as compiled (an upper bound)" in out
    assert "EXPLAIN tests: NOT ESTIMATED: no evidence plan of the last job" in out
    assert "A LOWER BOUND: it leaves out the tests" in out
    # the decide file's verdicts are said to be a prediction
    decide = tmp_path / "decide.tsv"
    decide.write_text("front\tfetch\tR2 holds it\nalpha\tfetch\tR2 holds it\n")
    ev = tmp_path / "ev"
    ev.mkdir()
    (ev / "run.tsv").write_text("")
    (ev / "carried.txt").write_text("CARRIED adapter c passed at 2222222222\nCARRIED verify-smoke cpu passed at 2222222222\n")
    rows = tmp_path / "rows.tsv"
    rows.write_text("adapter\tc\nverify-smoke\tcpu\n")
    rc = CS.main(["plan", "--explain", "--cores", "4", "--build", "host:identical:0", "--units-map", str(umap),
                  "--decide", f"host:identical:{decide}", "--only", "--toolchain", "t", "--tests-s", "60",
                  "--evidence-dir", str(ev), "--reached-rows", str(rows), "--reached-why", "w"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "A PREDICTION from the change since the last job and R2's listing" in out
    # the C replay and the verify smoke the change reaches run (they left the carried rows), the stage priced as a replay
    assert "EXPLAIN tests run: 1 adapter rows, reached (c)" in out
    assert "EXPLAIN tests run: 1 verify-smoke rows, reached (cpu)" in out
    assert "EXPLAIN tests carried" not in out
    assert "the tests' stage at least %d s" % CS.REPLAY_S in out
    script = _text("tools/ops/round_explain.sh")
    assert "$REACHED $REACHED_ROWS" in script and "printf 'verify-smoke\\tcpu\\n'" in script
    assert 'f=$(record_of compile_history.tsv)' in script and '"$RESTORE"/*/final/"$1"' in script


def test_the_stages_table_sets_the_actual_end_beside_the_expected_one(tmp_path):
    plan = ["PLAN host identical (priority 0): 3 libraries, 900 compiler seconds recorded, longest a 600 s; done at "
            "about 10 min", "PLAN checks host (priority 1): 4 check programs, 400 compiler seconds recorded, longest "
            "p 200 s; done at about 12 min", "PLAN host identical (priority 0): 3 libraries, 900 compiler seconds "
            "recorded, longest a 600 s; done at about 11 min"]
    stages = CS.expected_stages(plan, ["EVIDENCE seconds 600", "EVIDENCE seconds 300"])
    assert stages == [("host identical", "lib-cpu", 660.0), ("checks host", "build-cpu", 720.0),
                      # (after the check programs too: `EVIDENCE seconds` holds no compile, lane w976)
                      ("tests (checks, adapters, verify smoke)", "shard-*,link-cpu,adapters", 1020.0)]
    rc = tmp_path / "rc"
    rc.mkdir()
    start = 1_000_000.0
    for name, end in (("lib-cpu", 700), ("build-cpu", 800), ("shard-0", 900), ("shard-1", 1500), ("adapters", 1200)):
        (rc / name).write_text("0\n")
        os.utime(rc / name, (start + end, start + end))
    table = CS.stages_text(stages, rc, start, plan_at=60)
    assert table[2] == "| host identical | lib-cpu | 12 | 12 |"
    assert table[3] == "| checks host | build-cpu | 13 | 13 |"
    assert table[4] == "| tests (checks, adapters, verify smoke) | shard-*,link-cpu,adapters | 18 | 25 |"
    job = _text("tools/ops/cpu_box_checks_job.sh")
    assert 'compile_sched.py" stages --plan "$RES/logs/plan.log" --plan "$RES/logs/plan-programs.log"' in job
    assert "## stages: expected and actual end, minutes after the job's start" in job


def test_the_laptop_script_runs_the_explain_with_every_input():
    script = _text("tools/ops/round_explain.sh")
    assert script.startswith("#!/bin/sh\n")
    for word in ("tools/ops/unit_store.py decide", '--record "$LAST/store-keys/$t-$m.json"',
                 "tools/ops/verdict_table.py plan --keys \"$LAST/verdict-table/keys.tsv\"",
                 "tools/ops/check_tiers.py select --sha \"$SHA\" --since \"$LAST_SHA\" --tier affected",
                 "tools/ops/compile_sched.py plan --explain --cores \"$CORES\""):
        assert word in script, word
