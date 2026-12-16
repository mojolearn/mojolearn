# SPDX-License-Identifier: Apache-2.0
"""THE FAST TIER (2026-12-16): which device checks are built for `fast` (tools/ops/check_tiers.py fast_checks), what their
keys hold, the rows a build leaves, the gates over them (tools/ops/verdict_table.py) and the jobs that build and run them.
No compiler, no box: small trees in tmp.

    python3 -m pytest -q tools/tests/test_fast_tier.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools"), str(ROOT / "tools" / "ops")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fast_only_lint as fol  # noqa: E402
import native_checks_report as ncr  # noqa: E402
import verdict_table as VT  # noqa: E402

CT = VT.CT
SHA = "abcdef0123" + "4" * 30
SPDX = "# SPDX-License-Identifier: Apache-2.0\n"
GPU, BOTH, CPU = (SPDX + "# native-check: %s\n" % c for c in ("gpu", "cpu gpu", "cpu"))
SAYS = "# fast-check: compile only: its words must be the host column's\n"
T = "src/checks/native_tests/"
TREE = {
    "src/checks/__init__.mojo": "", T + "__init__.mojo": "", "src/pkg/__init__.mojo": "", "src/mojo_api/__init__.mojo": "",
    # a file that defines the mode: every check reaches it, and it is no fast code
    "src/checks/mode_policy.mojo": SPDX + "comptime FAST_BUILD = 1\n\n\ndef f():\n    comptime if FAST_BUILD:\n        pass\n",
    "src/pkg/fast_only.mojo": SPDX + fol.MARKER + "\ndef go() -> Int:\n    return 1\n",
    "src/pkg/gate.mojo": "from checks.mode_policy import FAST_BUILD\n\n\ndef g() -> Int:\n    comptime if FAST_BUILD:\n"
                         "        from pkg.fast_only import go\n        return go()\n    return 0\n",
    "src/pkg/branch.mojo": "def b(x: Int) -> Int:\n    comptime if (\n        GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL\n"
                           "    ):\n        return 1\n    return 2\n",
    "src/pkg/plain.mojo": "from checks.mode_policy import FAST_BUILD\n\n\n# comptime if FAST_BUILD: a comment\ndef p() -> Int:\n"
                          "    return 3\n",
    "src/checks/ident_suite.mojo": "def run_checks():\n    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL\n",
    T + "c_fast.mojo": GPU + "from pkg.gate import g\n",
    T + "c_branch.mojo": BOTH + "from pkg.branch import b\n",
    T + "c_plain.mojo": GPU + "from pkg.plain import p\n",
    T + "c_cpu.mojo": CPU + "from pkg.gate import g\n",
    T + "c_compile.mojo": GPU + SAYS + "from pkg.gate import g\n",
    T + "c_own.mojo": GPU + "from pkg.gate import g\n\n\ndef test_a():\n"
                            "    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and X, \"why\"\n",
    T + "c_suite.mojo": GPU + "from pkg.gate import g\nfrom checks.ident_suite import run_checks\n",
    "tests/native/c_link.mojo": GPU + "from mojo_api import api\n",
}


def write(root, files=TREE):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return Path(root).resolve()


# ---------------------------------------------------------------- the selection

def test_the_checks_are_those_whose_imports_reach_fast_only_code(tmp_path):
    got = CT.fast_checks(write(tmp_path))
    assert got == {
        "c_fast": ("run", "pkg/fast_only.mojo is fast-only"),
        "c_branch": ("run", "pkg/branch.mojo branches on GLOBAL_NUMERIC_MODE"),
        "c_compile": ("compile", "its words must be the host column's"),
        "c_own": ("identical", "c_own.mojo:7 asserts the identical mode"),
        "c_suite": ("identical", "ident_suite.mojo:2 asserts the identical mode"),
    }                           # not c_plain (no fast-only reach), c_cpu (no device column), c_link (compiles no core)
    assert CT.fast_names(got, "run") == ["c_branch", "c_fast"]
    assert CT.fast_names(got, "run", "compile") == ["c_branch", "c_compile", "c_fast"]


def test_a_check_joins_and_leaves_with_what_it_imports(tmp_path):
    repo = write(tmp_path)
    (repo / "src/pkg/plain.mojo").write_text("from pkg.branch import b\n")
    assert CT.fast_checks(repo)["c_plain"][0] == "run"
    (repo / T / "c_fast.mojo").write_text(GPU + "from checks.mode_policy import FAST_BUILD\n")
    assert "c_fast" not in CT.fast_checks(repo)


def test_a_declared_line_of_another_form_is_refused_by_name(tmp_path):
    repo = write(tmp_path)
    for line in ("# fast-check: compile only\n", "# fast-check: no\n"):
        (repo / T / "c_fast.mojo").write_text(GPU + line + "from pkg.gate import g\n")
        with pytest.raises(ValueError, match="c_fast: .*compile only: <reason>"):
            CT.fast_checks(repo)


def test_a_tree_with_no_mode_policy_has_no_fast_tier(tmp_path):
    assert CT.fast_checks(tmp_path) == {}


def test_the_command_writes_the_lists_and_says_the_cost(tmp_path, capsys):
    repo = write(tmp_path / "r")
    assert CT.main(["--repo", str(repo), "fast", "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out/fast-compile.txt").read_text().split() == ["c_branch", "c_compile", "c_fast"]
    assert (tmp_path / "out/fast-run.txt").read_text().split() == ["c_branch", "c_fast"]
    assert "c_own\tidentical\t" in (tmp_path / "out/fast.tsv").read_text()
    said = capsys.readouterr().out
    assert said.startswith("FAST TIER: 5 device checks reach fast-only code: 2 compiled and run") and "core minutes" in said


def test_every_declared_line_of_this_checkout_has_its_form_and_a_device_column():
    for name, (rel, cols) in ncr.testsuite_paths(ROOT).items():
        lines = [ln for ln in (ROOT / rel).read_text(errors="replace").splitlines() if ln.startswith(CT.FAST_LINE_HEAD)]
        assert all(CT._FAST_LINE.match(ln) for ln in lines), rel
        assert not lines or (len(lines) == 1 and cols[ncr.COLUMNS.index("gpu")]), rel


# ---------------------------------------------------------------- the keys

FLAGS = {"sm_89": ["-j", "1", "--target-accelerator", "sm_89"], "gfx942": ["-j", "1", "--target-accelerator", "gfx942"]}
ENV = {"PATH": os.environ.get("PATH", "")}


def _keys(repo, names=("c_branch", "c_compile", "c_fast", "c_link")):
    rows = VT.fast_compile_rows(repo, list(names), FLAGS, None, ENV)
    assert {k for k, *_ in rows} == {VT.FAST_COMPILE}
    return {name: key for _k, name, key, _note in rows}


def test_a_fast_row_moves_with_the_fast_only_files_its_program_compiles_and_with_nothing_else(tmp_path):
    repo = write(tmp_path)
    mojo = repo / ".pixi/envs/default/bin/mojo"
    mojo.parent.mkdir(parents=True)
    mojo.write_text("#!/bin/sh\necho 'Mojo 1.2.0 (test)'\n")
    mojo.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    first = _keys(repo)
    assert first["sm_89/c_link"] == VT.NO_KEY and len(set(first.values())) == 7      # six keys, one per check and target
    assert _keys(repo) == first

    def moved():
        now = _keys(repo)
        return sorted(n for n in now if now[n] != first[n])
    (repo / "src/pkg/fast_only.mojo").write_text(TREE["src/pkg/fast_only.mojo"] + "# moved\n")
    assert moved() == ["gfx942/c_compile", "gfx942/c_fast", "sm_89/c_compile", "sm_89/c_fast"]
    write(repo)
    (repo / "src/pkg/plain.mojo").write_text("# moved\n")
    assert moved() == []
    # the flags are the target's: another flag of one target moves that target's rows only
    other = VT.fast_compile_rows(repo, ["c_fast"], {**FLAGS, "sm_89": FLAGS["sm_89"] + ["-D", "X"]}, None, ENV)
    assert [name for _k, name, key, _n in other if key != first[name]] == ["sm_89/c_fast"]


def test_the_keys_step_refuses_fast_checks_without_every_targets_flags(tmp_path, capsys):
    (tmp_path / "names").write_text("c_fast\n")
    assert VT.main(["--repo", str(tmp_path), "keys", "--sha", SHA, "--fast-names", str(tmp_path / "names"),
                    "--fast-flags", "sm_89=-j 1", "--out", str(tmp_path / "keys.tsv")]) == 2
    assert "no --fast-flags of gfx942" in capsys.readouterr().out and not (tmp_path / "keys.tsv").exists()


def test_a_fast_column_is_the_targets_fast_library():
    assert VT.column_build("sm_89_fast") == ("sm_89", "fast") and VT.column_build("gfx942") == ("gfx942", "identical")
    assert VT.DEVICE_COLUMN.fullmatch("metal_fast") and not VT.DEVICE_COLUMN.fullmatch("fast")
    assert VT.column_table("gfx942_fast") == "verdicts-gfx942_fast.tsv"


# ---------------------------------------------------------------- the plan and the rows

def _row(kind, name, key="K", verdict="passed", **more):
    return dict(dict(kind=kind, name=name, verdict=verdict, key=key, ran_sha=SHA, ran_date="2026-12-16", job="j",
                     seconds="", log="", detail=""), **more)


F = VT.FAST_COMPILE
KEYS = {(F, "sm_89/a"): "K", (F, "sm_89/b"): "K", (F, "gfx942/a"): "K", (F, "gfx942/b"): VT.NO_KEY}


def test_an_unchanged_fast_compile_is_carried_and_a_failed_or_moved_one_runs(tmp_path, capsys):
    VT.write_table(tmp_path / "t", {(F, "sm_89/a"): _row(F, "sm_89/a"), (F, "sm_89/b"): _row(F, "sm_89/b", key="old",
                                                                                           seconds="600"),
                                    (F, "gfx942/a"): _row(F, "gfx942/a", verdict="failed")}, sha=SHA)
    VT.write_keys(tmp_path / "keys.tsv", SHA, "main", [(k, n, key, "") for (k, n), key in KEYS.items()])
    assert VT.main(["plan", "--keys", str(tmp_path / "keys.tsv"), "--table", str(tmp_path / "t"), "--out",
                    str(tmp_path / "ev"), "--adapters", "", "--cores", "4"]) == 0
    assert (tmp_path / "ev/run-fast.txt").read_text().split() == ["gfx942/a", "gfx942/b", "sm_89/b"]
    assert "CARRIED fast-compile sm_89/a" in (tmp_path / "ev/carried.txt").read_text()
    said = capsys.readouterr().out
    # 600 s recorded, and the default twice (a failed row with no seconds, one never timed)
    minutes = round((600 + 2 * VT.DEFAULT_SECONDS[F]) / 60)
    assert f"EVIDENCE fast tier: 3 of 4 fast compiles to make (sm_89 1, gfx942 2), about {minutes} core minutes" in said


def test_the_rows_are_what_the_fast_build_left(tmp_path):
    keys = {(F, f"sm_89/{n}"): "K" for n in ("made", "broke", "none", "oom")}
    logs, results = tmp_path / "run/fast-sm_89/logs", tmp_path / "run/fast-sm_89/results"
    logs.mkdir(parents=True)
    results.mkdir()
    (logs / "testsuite-built-gpu.txt").write_text("made build-ts-group-trees 40\nstray build-ts-stray 1\n")
    (logs / "build-ts-group-trees.log").write_text("ok\n")
    (logs / "build-ts-broke.log").write_text("x.mojo:1:1: error: no\n")
    (results / "broke.txt").write_text("check: broke\nrc: 1\nseconds: 7\n" + ncr._ERROR_HEADER + "x.mojo:1:1: error: no\n")
    (results / "oom.txt").write_text("check: oom\nrc: 137\nseconds: 7\n" + ncr._ERROR_HEADER
                                     + "OUT OF MEMORY: error: the compile was killed (rc 137)\n")
    table = tmp_path / "t"
    VT.write_table(table, {(F, "sm_89/none"): _row(F, "sm_89/none", key="old")}, sha=SHA)
    assert VT.update(table, keys, tmp_path / "run", SHA, "job1")[0] == 2
    rows = VT.read_table(table)[1]
    made, broke = rows[(F, "sm_89/made")], rows[(F, "sm_89/broke")]
    assert (made["verdict"], made["seconds"], made["log"]) == ("passed", "40", "logs/fast-compile/sm_89/build-ts-group-trees.log")
    assert (table / made["log"]).is_file() and "not run here" in made["detail"]
    assert broke["verdict"] == "failed" and "error: no" in broke["detail"]
    assert rows[(F, "sm_89/none")]["key"] == "old"                         # not compiled: its row stays as it was
    assert (F, "sm_89/oom") not in rows and (F, "sm_89/stray") not in rows  # the machine's stop is no verdict


# ---------------------------------------------------------------- the gates

CHECKS = {"a": ("run", "w"), "b": ("compile", "w"), "c": ("identical", "w")}


def test_the_release_gate_wants_every_fast_compile_of_both_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(CT, "fast_checks", lambda repo, tree=None: CHECKS)
    monkeypatch.setattr(CT, "undiscovered", lambda repo: [])
    monkeypatch.setattr(VT, "forms_gate", lambda repo, sha: [])
    dest = tmp_path / VT.LATEST
    rows = {(F, f"{t}/{n}"): _row(F, f"{t}/{n}") for t in CT.FAST_TARGETS for n in ("a", "b")}

    def gate():
        return [p for p in VT.release_gate(tmp_path, SHA, ())[1] if p.startswith(F)]
    VT.write_table(dest, rows, sha=SHA)
    assert gate() == []
    rows.pop((F, "gfx942/b"))
    rows[(F, "sm_89/a")]["verdict"] = "failed"
    VT.write_table(dest, rows, sha=SHA)
    assert [p.split(":")[0] for p in gate()] == [f"{F} sm_89/a", f"{F} gfx942/b"]

    def broken(repo, tree=None):
        raise ValueError("no list")
    monkeypatch.setattr(CT, "fast_checks", broken)
    assert gate() == [f"{F}: the checks of the fast tier could not be read in the checkout: no list"]


def test_the_publish_gate_wants_the_fast_checks_run_on_both_gpus(tmp_path):
    dest = tmp_path / VT.LATEST

    def table(column, sha=SHA, verdict="passed", name="a"):
        VT.write_table(dest, {("native", name): _row("native", name, verdict=verdict)}, VT.column_table(column), sha=sha,
                       column=column, gpu="g", driver="d")
    gate = lambda cols=("cpu", "cuda", "ptx", "hip"): VT.release_fast_gate(tmp_path, SHA, cols, CHECKS)  # noqa: E731
    assert [p.split(":")[0] for p in gate()] == ["device sm_89_fast", "device gfx942_fast"]
    assert "gate-nvidia" in gate()[0] and "gate-amd" in gate()[1]
    assert gate(("cpu", "metal")) == []                 # no GPU vendor of the tier named
    table("sm_89_fast")
    table("gfx942_fast", sha="0" * 40)
    assert [p.split(":")[0] for p in gate()] == ["device gfx942_fast"]
    table("gfx942_fast", verdict="failed")
    assert gate() == ["native a on gfx942_fast: failed (abcdef0123)"]
    table("gfx942_fast", name="z")
    assert gate() == ["native a on gfx942_fast: no verdict in verdicts-gfx942_fast.tsv"]
    table("gfx942_fast")
    assert gate() == [] and VT.release_fast_gate(tmp_path, SHA, ("cuda",), {}) == []


def test_a_fast_table_never_stands_for_a_device_columns_release_checks(tmp_path):
    (tmp_path / "tests/native").mkdir(parents=True)
    (tmp_path / "tests/native/rm.mojo").write_text(SPDX + "# native-check: cpu gpu release\n")
    VT.write_table(tmp_path / VT.LATEST, {("native", "rm"): _row("native", "rm")}, VT.column_table("sm_89_fast"), sha=SHA,
                   column="sm_89_fast", gpu="g", driver="d")
    assert VT.release_device_gate(tmp_path, SHA, ("cuda",))[0].startswith("device sm_*: no device table")


# ---------------------------------------------------------------- the jobs

def _text(rel):
    return (ROOT / rel).read_text()


def test_the_cpu_box_compiles_both_targets_and_runs_nothing_of_them():
    job = _text("tools/ops/cpu_box_checks_job.sh")
    assert 'FAST_TARGETS="%s"' % " ".join(CT.FAST_TARGETS) in job
    unit = job[job.index("\n        fast-*)\n"):job.index("\n        link-cpu)\n")]
    assert "NC_MODE=fast" in unit and "native_testsuite.sh build gpu" in unit and "NC_LINK_BUILD_LIB=0" in unit
    assert 'IN_FILTER_FILE="$RES/plan/$name.txt"' in unit and "native_testsuite.sh run" not in job
    # the units are the build lock's (they compile), and start after the box's own check programs
    assert "build-fast	$(peak_of build-fast" in job and ')	lock"); done' in job
    done = job[job.index("sched_on_done() {"):job.index("\n}\n", job.index("sched_on_done() {"))]
    assert 'QUEUE+=("${FAST_LINES[@]}")' in done
    # a selection that failed is red, never a job without the rows
    assert 'if [ -n "$FAST_RED" ]; then\n    TOTAL=$(( TOTAL + 1 )); FAILED=$(( FAILED + 1 ))' in job


def test_the_gpu_gate_runs_them_over_the_candidates_fast_library():
    gate = _text("tools/ops/capi_gpu_gate_job.sh")
    assert 'NC_MODE=fast NC_LIB_TARGET="$ftarget"' in gate and "tools/ops/native_checks_gpu_job.sh" in gate
    assert 'NC_TS_LIB_COMMIT="$CAPI_FAST_CHECKS" NC_LINK_BUILD_LIB=0 MOJOLEARN_LIB_DIR="$RES.work/fast-lib"' in gate
    assert gate.index("release_core_columns.py\" unpack") < gate.index('rm -f "$RES"/dist/*.whl')
    device = _text("tools/ops/native_checks_gpu_job.sh")
    assert "COLUMN=${COLUMN}_fast" in device and 'only=(--filter-file "$RES/tiers/fast-run.txt")' in device


def test_the_runner_takes_a_candidates_library_only_at_its_own_unchanged_commit(tmp_path):
    text = _text("tools/ops/native_testsuite.sh")
    body = text[text.index("\ncandidate_lib() {"):text.index("\n}\n", text.index("\ncandidate_lib() {")) + 3]
    (tmp_path / "tools/ops").mkdir(parents=True)
    (tmp_path / "tools/ops/tree_commit.sh").write_text(_text("tools/ops/tree_commit.sh"))
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "t"]):
        subprocess.run(git + args, check=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

    def taken(commit):
        script = "set -u\n%s\ncandidate_lib && echo TAKEN || echo REFUSED\n" % body
        return subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True,
                              env=dict(os.environ, NC_TS_LIB_COMMIT=commit)).stdout.strip()
    assert taken(head) == "TAKEN" and taken("0" * 40) == "REFUSED" and taken("") == "REFUSED"
    (tmp_path / ".git/devpod_synced").write_text(f"commit={head}\nbase={head}\nworktree_dirty=1\n")
    assert taken(head) == "REFUSED"                     # changes over the commit: not the candidate's tree


def test_the_built_list_names_each_checks_compile(tmp_path):
    text = _text("tools/ops/native_testsuite.sh")
    start = text.index("    while read -r x _; do [ ! -x \"$bindir/ts/$x\" ]")
    end = text.index("testsuite-built-$column.txt\"\n", start) + len("testsuite-built-$column.txt\"\n")
    (tmp_path / "bin/ts").mkdir(parents=True)
    (tmp_path / "gen").mkdir()
    (tmp_path / "out/logs").mkdir(parents=True)
    for n in ("a", "b", "c", "s"):
        (tmp_path / "bin/ts" / n).write_text("")
        (tmp_path / "bin/ts" / n).chmod(0o755)
    (tmp_path / "list").write_text("".join(f"{n} p\n" for n in ("a", "b", "c", "d", "s")))
    (tmp_path / "gen/plan.txt").write_text("group g1 a b\ngroup g2 c d\nsingle s reason\n")
    # g1 compiled; g2 failed, its members alone: c compiled, d did not; s reused from the cache
    (tmp_path / "out/logs/testsuite-units-gpu.txt").write_text(
        "testsuite build group g1 rc=0 101s peak 5 MB\ntestsuite build group g2 rc=1 50s\ntestsuite build single c rc=0 30s\n"
        "testsuite build single d rc=1 9s\ntestsuite build single s reused abcd from local 0s\n")
    script = f'set -u\nbindir={tmp_path}/bin; gen={tmp_path}/gen; out={tmp_path}/out; list={tmp_path}/list; column=gpu\n' \
        + text[start:end]
    subprocess.run(["bash", "-c", script], check=True)
    assert (tmp_path / "out/logs/testsuite-built-gpu.txt").read_text().splitlines() == [
        "a build-ts-group-g1 51", "b build-ts-group-g1 51", "c build-ts-c 30", "s build-ts-s 0"]


def test_the_release_gate_step_writes_the_fast_table_of_the_frozen_commit_only(tmp_path, monkeypatch):
    import release_capi as RC
    monkeypatch.setattr(RC.VT.CT, "fast_checks", lambda repo, tree=None: CHECKS)
    wrote = []
    monkeypatch.setattr(RC.VT, "write_latest", lambda repo, run, device_only=False: wrote.append((run, device_only)) or (0, "ok"))
    monkeypatch.setattr(RC.VT, "release_fast_gate", lambda *a: [] if wrote else ["owed"])
    release = RC.Release.__new__(RC.Release)
    release.commit = SHA
    with pytest.raises(RC.Failed, match="did not run the fast checks"):
        release.write_fast("amd", "tag-1", tmp_path)
    keys = tmp_path / "box-out" / RC.FAST_DIR / "verdict-table/keys.tsv"
    VT.write_keys(keys, "0" * 40, "main", [], column="gfx942_fast")
    with pytest.raises(RC.Failed, match="not the frozen"):
        release.write_fast("amd", "tag-1", tmp_path)
    VT.write_keys(keys, SHA, "main", [], column="gfx942_fast")
    assert release.fast_owed("amd") == ["owed"]
    release.write_fast("amd", "tag-1", tmp_path)
    assert wrote == [(keys.parent.parent, True)]
    assert json.dumps(RC.LINKED_WORD, sort_keys=True) == '{"amd": "hip", "nvidia": "cuda"}'
