# SPDX-License-Identifier: Apache-2.0
"""THE FAST CHECKS (2026-12-16): the few device checks that cover the code only a `fast` build compiles
(tools/ops/check_tiers.py fast_checks, fast_cover), the gate over them (tools/ops/verdict_table.py release_fast_gate) and the
jobs that build the fast libraries, compile the checks' programs and run them. No compiler, no box: small trees in tmp.

    python3 -m pytest -q tools/tests/test_fast_tier.py
"""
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
BRANCH = "def b(x: Int) -> Int:\n    comptime if (\n        GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL\n    ):\n        return 1\n    return 2\n"
TREE = {
    "src/checks/__init__.mojo": "", T + "__init__.mojo": "", "src/mojo_api/__init__.mojo": "",
    # a file that defines the mode: every check reaches it, and it is no fast code
    "src/checks/mode_policy.mojo": SPDX + "comptime FAST_BUILD = 1\n\n\ndef f():\n    comptime if FAST_BUILD:\n        pass\n",
    "src/alpha/only.mojo": SPDX + fol.MARKER + "\ndef go() -> Int:\n    return 1\n",
    "src/alpha/gate.mojo": "from checks.mode_policy import FAST_BUILD\n\n\ndef g() -> Int:\n    comptime if FAST_BUILD:\n"
                           "        from alpha.only import go\n        return go()\n    return 0\n",
    "src/beta/branch.mojo": BRANCH,
    "src/beta/plain.mojo": "from alpha.gate import g\nfrom beta.branch import b\nfrom delta.far import b as d\n\n\n"
                           "# comptime if FAST_BUILD: a comment\ndef p() -> Int:\n    return 3\n",
    "src/delta/far.mojo": BRANCH,
    "src/gamma/alone.mojo": BRANCH,
    "src/gamma/quiet.mojo": "def q() -> Int:\n    return 3\n",
    "src/checks/ident_suite.mojo": "def run_checks():\n    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL\n",
    "src/checks/alpha_suite.mojo": "from alpha.gate import g\n\n\ndef run_checks():\n    pass\n",
    T + "c_alpha.mojo": GPU + "from checks.alpha_suite import run_checks\n",
    T + "c_beta.mojo": BOTH + "from beta.plain import p\n",
    T + "c_two.mojo": GPU + "from alpha.gate import g\nfrom beta.branch import b\n",
    T + "c_quiet.mojo": GPU + "from gamma.quiet import q\n",
    T + "c_cpu.mojo": CPU + "from alpha.gate import g\n",
    T + "c_says.mojo": GPU + SAYS + "from alpha.gate import g\n",
    T + "c_own.mojo": GPU + "from alpha.gate import g\n\n\ndef test_a():\n"
                            "    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and X, \"why\"\n",
    T + "c_suite.mojo": GPU + "from alpha.gate import g\nfrom checks.ident_suite import run_checks\n",
    "tests/native/c_link.mojo": GPU + "from mojo_api import api\n",
}


def write(root, files=TREE):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return Path(root).resolve()


# ---------------------------------------------------------------- the files and the checks

def test_the_fast_files_and_the_checks_that_reach_them_near_or_distant(tmp_path):
    tier = CT.fast_checks(write(tmp_path))
    assert tier.files == {"alpha/only.mojo": "fast-only", "alpha/gate.mojo": "branches on FAST_BUILD",
                          "beta/branch.mojo": "branches on GLOBAL_NUMERIC_MODE",
                          "delta/far.mojo": "branches on GLOBAL_NUMERIC_MODE",
                          "gamma/alone.mojo": "branches on GLOBAL_NUMERIC_MODE"}
    assert tier.reach == {
        # through the check module it imports: near, the file's own family
        "c_alpha": {"alpha/gate.mojo": True, "alpha/only.mojo": True},
        "c_beta": {"alpha/gate.mojo": False, "alpha/only.mojo": False, "beta/branch.mojo": True, "delta/far.mojo": False},
        "c_two": {"alpha/gate.mojo": True, "alpha/only.mojo": True, "beta/branch.mojo": True},
    }       # not c_quiet (reaches none), c_cpu (no device column), c_link (compiles no core)
    assert tier.identical == {"c_says": "its words must be the host column's",
                              "c_own": "c_own.mojo:7 asserts the identical mode",
                              "c_suite": "checks/ident_suite.mojo:2 asserts the identical mode"}
    # a distant check stands for a file only when no check is near it
    assert tier.holds["c_beta"] == {"beta/branch.mojo", "delta/far.mojo"}
    assert set(tier.files) - tier.covered == {"gamma/alone.mojo"}


def test_a_declared_line_of_another_form_is_refused_by_name(tmp_path):
    repo = write(tmp_path)
    for line in ("# fast-check: compile only\n", "# fast-check: no\n"):
        (repo / T / "c_two.mojo").write_text(GPU + line + "from alpha.gate import g\n")
        with pytest.raises(ValueError, match="c_two: .*compile only: <reason>"):
            CT.fast_checks(repo)


def test_a_tree_with_no_mode_policy_has_no_fast_checks(tmp_path):
    tier = CT.fast_checks(tmp_path)
    assert (tier.files, tier.reach, tier.covered) == ({}, {}, frozenset()) and CT.fast_cover(tier, {}) == {}


def test_every_declared_line_of_this_checkout_has_its_form_and_a_device_column():
    for name, (rel, cols) in ncr.testsuite_paths(ROOT).items():
        lines = [ln for ln in (ROOT / rel).read_text(errors="replace").splitlines() if ln.startswith(CT.FAST_LINE_HEAD)]
        assert all(CT._FAST_LINE.match(ln) for ln in lines), rel
        assert not lines or (len(lines) == 1 and cols[ncr.COLUMNS.index("gpu")]), rel


# ---------------------------------------------------------------- the cover

def _tier(**reach):
    """A FastTier of checks that are near every file given (one letter a file)."""
    files = {f: "fast-only" for got in reach.values() for f in got}
    return CT.FastTier(files, {n: dict.fromkeys(got, True) for n, got in reach.items()}, {})


def test_the_cover_takes_the_widest_check_then_the_cheapest_and_holds_every_file():
    tier = _tier(wide="abc", dear="de", cheap="de", one="a")
    assert CT.fast_cover(tier, {"wide": 50, "dear": 9, "cheap": 2, "one": 1}) == {"wide": ["a", "b", "c"], "cheap": ["d", "e"]}
    # with no recorded seconds a check counts the default, so a recorded one is taken before it
    assert list(CT.fast_cover(tier, {"dear": 9})) == ["wide", "dear"]


def test_a_check_whose_files_the_later_ones_hold_is_dropped():
    tier = _tier(middle="bcef", left="abc", right="def")
    cover = CT.fast_cover(tier, {"middle": 5, "left": 5, "right": 5})
    assert cover == {"left": ["a", "b", "c"], "right": ["d", "e", "f"]}
    assert CT.fast_gaps(tier, cover) == [] and CT.fast_gaps(tier, ["middle"]) == ["a", "d"]


def test_the_command_writes_the_cover_and_names_what_nothing_reaches(tmp_path, capsys):
    repo, out = write(tmp_path / "r"), tmp_path / "out"
    assert CT.main(["--repo", str(repo), "fast", "--out", str(out)]) == 0
    assert (out / "fast-run.txt").read_text().split() == ["c_beta", "c_two"]
    rows = [ln.split("\t") for ln in (out / "fast-cover.tsv").read_text().splitlines()]
    assert {r[0]: (r[2], r[3]) for r in rows} == {
        "alpha/gate.mojo": ("c_two", "near"), "alpha/only.mojo": ("c_two", "near"), "beta/branch.mojo": ("c_two", "near"),
        "delta/far.mojo": ("c_beta", "distant"), "gamma/alone.mojo": ("-", "-")}
    assert [ln.split("\t")[0] for ln in (out / "fast-identical.tsv").read_text().splitlines()] == ["c_own", "c_says", "c_suite"]
    said = capsys.readouterr().out
    assert said.startswith("FAST CHECKS: 2 to run (the cover) of 3 device checks") and "4 of 5 fast files covered" in said
    assert "COVER c_beta: delta/far.mojo (distant)" in said and "UNREACHED gamma/alone.mojo" in said
    assert CT.main(["--repo", str(repo), "fast", "--all", "--out", str(out)]) == 0
    assert (out / "fast-run.txt").read_text().split() == ["c_alpha", "c_beta", "c_two"]


def _row(name, verdict="passed", seconds=""):
    return dict(kind="native", name=name, verdict=verdict, key="K", ran_sha=SHA, ran_date="2026-12-16", job="j",
                seconds=seconds, log="", detail="")


def test_the_seconds_are_the_nearest_columns_last_passed_run(tmp_path):
    dest = tmp_path / VT.LATEST

    def table(column, **secs):
        VT.write_table(dest, {("native", n): _row(n, seconds=s) for n, s in secs.items()}, VT.column_table(column), sha=SHA)
    table("cpu", a="90", b="7", c="")
    table("sm_89", a="30")
    table("sm_80_fast", a="3")
    assert CT.recorded_seconds(tmp_path) == {"a": 3.0, "b": 7.0, "c": 0.5}


# ---------------------------------------------------------------- the gate

def test_a_fast_column_is_the_targets_fast_library():
    assert VT.column_build("sm_80_fast") == ("sm_80", "fast") and VT.column_build("gfx942") == ("gfx942", "identical")
    assert VT.DEVICE_COLUMN.fullmatch("metal_fast") and not VT.DEVICE_COLUMN.fullmatch("fast")
    assert VT.column_table("gfx942_fast") == "verdicts-gfx942_fast.tsv"


def test_the_publish_gate_wants_the_fast_files_covered_on_both_gpus_by_any_checks(tmp_path):
    dest, tier = tmp_path / VT.LATEST, _tier(wide="ab", left="a", right="b")

    def table(column, *names, sha=SHA, verdict="passed"):
        VT.write_table(dest, {("native", n): _row(n, verdict) for n in names}, VT.column_table(column), sha=sha,
                       column=column, gpu="g", driver="d")
    gate = lambda cols=("cpu", "cuda", "hip"): VT.release_fast_gate(tmp_path, SHA, cols, tier)  # noqa: E731
    assert [p.split(":")[0] for p in gate()] == ["device sm_80_fast", "device gfx942_fast"]
    assert "gate-nvidia" in gate()[0] and "gate-amd" in gate()[1]
    assert gate(("cpu", "metal")) == []                 # neither GPU vendor named
    table("sm_80_fast", "wide")
    table("gfx942_fast", "wide", sha="0" * 40)          # another commit's
    assert [p.split(":")[0] for p in gate()] == ["device gfx942_fast"]
    table("gfx942_fast", "left", "right")               # other checks, the same files
    assert gate() == []
    table("gfx942_fast", "left")
    assert [p.split(":")[0] for p in gate()] == ["fast file b on gfx942_fast"]
    table("gfx942_fast", "wide", verdict="failed")
    assert [p.split(":")[0] for p in gate()] == ["native wide on gfx942_fast", "fast file a on gfx942_fast",
                                                "fast file b on gfx942_fast"]
    assert VT.release_fast_gate(tmp_path, SHA, ("hip",), CT.FastTier({}, {}, {})) == []


def test_a_fast_table_never_stands_for_a_device_columns_release_checks(tmp_path):
    (tmp_path / "tests/native").mkdir(parents=True)
    (tmp_path / "tests/native/rm.mojo").write_text(SPDX + "# native-check: cpu gpu release\n")
    VT.write_table(tmp_path / VT.LATEST, {("native", "rm"): _row("rm")}, VT.column_table("sm_80_fast"), sha=SHA,
                   column="sm_80_fast", gpu="g", driver="d")
    assert VT.release_device_gate(tmp_path, SHA, ("cuda",))[0].startswith("device sm_*: no device table")


# ---------------------------------------------------------------- the jobs

def _text(rel):
    return (ROOT / rel).read_text()


def test_the_main_tier_builds_the_changed_units_of_both_fast_libraries():
    job = _text("tools/ops/cpu_box_checks_job.sh")
    # (lane w503: any tier with CPU_CHECK_FAST_PASS=1 too, for the pre-freeze GPU pass)
    # (lane w590: the compile tier builds them too, beside the host library; audit w590a: stopped when it is red,
    # stop_fast_units, never queued after it, which put their longest unit after its on a green job)
    assert ('if { [ "$TIER" = main ] || [ "$TIER" = compile ] || { [ "$FAST_PASS" = 1 ] && [ "$TIER" != suite ]; }; } '
            '&& [ -n "$MOJOLEARN_UNIT_STORE" ]; then') in job
    assert "AFTER_LIB" not in job and "fastlib-*|fastchecks-*) IFS=$'\\t' read -r u _" in job
    # (lane w645: `check --targets` limits a job to some libraries: each fast target is asked of want_target)
    assert '    for t in %s; do want_target "$t" && FAST_LIBS+=("$t"); done' % " ".join(CT.FAST_TARGETS) in job
    unit = job[job.index("\n        fastlib-*)\n"):job.index("\n        fastchecks-*)\n")]
    assert 'unit_store.py build --target "$0" --mode fast --out-dir "$1" --no-generate' in unit
    # the fast checks' programs are compiled here by the release build's own script (lane w503), never a second copy
    assert "fast-compile" not in job and "NC_MODE" not in job and "bash tools/ops/fast_checks_build.sh" in job
    assert 'for t in %s; do want_target "$t" && FAST_PROGS+=("$t"); done' % " ".join(CT.FAST_TARGETS) in job


def test_the_release_build_compiles_the_programs_and_the_gate_only_places_them():
    build, gate = _text("tools/ops/capi_release_build_job.sh"), _text("tools/ops/capi_gpu_gate_job.sh")
    unit = build[build.index("\nrun_fast_checks() {"):build.index("\nrun_unit() {")]
    # (lane w503: the compile and the pack are tools/ops/fast_checks_build.sh, the CPU tiers' own)
    script = _text("tools/ops/fast_checks_build.sh")
    assert "bash tools/ops/fast_checks_build.sh" in unit
    assert "NC_MODE=fast" in script and "native_testsuite.sh build gpu" in script and "commit fast-run.txt ts tsg" in script
    assert 'case "$FAST_RESULT" in red:*) [ "$RESULT" = green ]' in build
    assert "fast-checks-$1.tar.gz" in gate and "FAST-SHA256SUMS" in gate
    assert 'NC_PROGRAMS="$RES.work/fast-bin" NC_FAST_LIST="$RES.work/fast-bin/fast-run.txt"' in gate
    assert 'NC_TS_LIB_COMMIT="$CAPI_FAST_CHECKS" NC_LINK_BUILD_LIB=0 MOJOLEARN_LIB_DIR="$RES.work/fast-lib"' in gate
    assert gate.index("release_core_columns.py\" unpack") < gate.index('rm -f "$RES"/dist/*.whl')
    device = _text("tools/ops/native_checks_gpu_job.sh")
    assert "COLUMN=${COLUMN}_fast" in device and 'native_testsuite.sh place gpu "$BIN_DIR"' in device


def test_nvidias_fast_checks_are_of_the_sm_80_library_on_every_card():
    # (2026-12-16) the release ships no sm_89 fast library (tools/ops/capi_wheel.py MODES_OF): the build compiles the
    # programs for sm_80 and gfx942, and the gate runs them beside the one *_fast library of its CAPI_COLUMNS, never
    # beside the target of the identical library it expects to be chosen (sm_89 on the L40S)
    build, gate = _text("tools/ops/capi_release_build_job.sh"), _text("tools/ops/capi_gpu_gate_job.sh")
    # (lane w521, 2026-12-20: the targets that have a fast library come from the one target list, FAST_TARGETS)
    assert 'case ",$FAST_TARGETS," in *",$t,"*) case "$MODES" in *fast*) FAST_CHECKS+=("$t") ;; esac ;; esac' in build
    assert 'T_MODES=$(python3 "$TOOLS/tools/ops/release_targets.py" modes "$t")' in build  # (w521: the one list)
    assert "ftarget=$(printf '%s\\n' \"${CS[@]}\" | sed -n 's/^mojolearn_core_\\(.*\\)_fast$/\\1/p')" in gate
    # (lane w507) the one place the gate reads a target out of CAPI_EXPECT_AUTO is the DEVICE checks' (`dtarget`: they
    # run beside this GPU's identical library); the fast checks' target is never taken from it
    from_expected = [ln.strip() for ln in gate.splitlines() if "CAPI_EXPECT_AUTO:-}\" | sed" in ln]
    assert from_expected and all(ln.startswith("dtarget=") and "_identical$" in ln for ln in from_expected)
    import release_capi as RC
    for vendor, target in (("nvidia", "sm_80"), ("amd", "gfx942")):
        fast = [c for c in RC.GATE_COLUMNS[vendor] if c.endswith("_fast")]
        assert fast == ["mojolearn_core_%s_fast" % target] and target in CT.FAST_TARGETS


def test_programs_built_elsewhere_get_their_run_directories_beside_this_machines_library(tmp_path):
    bindir, lib = tmp_path / "bin", tmp_path / "lib"
    (bindir / "ts").mkdir(parents=True)
    (bindir / "tsg").mkdir()
    lib.mkdir()
    front = "libmojolearn_core_sm_80_fast." + ("dylib" if sys.platform == "darwin" else "so")
    (lib / front).write_text("the library")
    (bindir / "tsg/group_k").write_text("a program")
    (bindir / "tsg/group_plain").write_text("opens no unit")
    for name, program in (("a", f"tsu/group_k/{front}"), ("b", f"tsu/group_k/{front}"), ("c", "tsg/group_plain")):
        (bindir / "ts" / name).write_text('#!/bin/sh\nexec "$(cd "$(dirname "$0")/.." && pwd)/%s" "$@"\n' % program)
    (bindir / "ts/own").write_text("\x7fELF")
    env = dict(os.environ, NC_MODE="fast", NC_LIB_TARGET="sm_80", MOJOLEARN_LIB_DIR=str(lib))
    env.pop("MOJOLEARN_LIB_NAME", None)

    def place():
        return subprocess.run(["bash", "tools/ops/native_testsuite.sh", "place", "gpu", str(bindir)], cwd=ROOT, env=env,
                              capture_output=True, text=True)
    res = place()
    assert res.returncode == 0 and "1 programs beside " + front in res.stdout, res.stdout + res.stderr
    run = bindir / "tsu/group_k"
    assert (run / front).read_text() == "a program"
    units = [p for p in run.iterdir() if p.name.startswith("libmojolearn_unit_") and "_sm_80_fast" in p.name]
    assert units and all(os.readlink(p) == str(lib.resolve() / p.name) for p in units)
    assert not (bindir / "tsu/group_plain").exists()
    (lib / front).unlink()
    assert place().returncode == 2                      # no library to run beside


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


# ---------------------------------------------------------------- the release tool

def _release(tmp_path):
    import release_capi as RC
    release = RC.Release.__new__(RC.Release)
    release.state, release.dir = {"commit": SHA}, tmp_path / "release"   # (`commit` and `rel` are read from these)
    return RC, release


def test_the_programs_go_from_the_build_to_the_candidate_checked(tmp_path):
    RC, release = _release(tmp_path)
    with pytest.raises(RC.Owed):
        release.fast_assets()
    with pytest.raises(RC.Failed, match="left no fast check programs"):
        release.release_fast("cpc1-1", tmp_path / "fetched")
    made = tmp_path / "fetched/box-out" / RC.FAST_DIR
    made.mkdir(parents=True)
    names = ["fast-checks-%s.tar.gz" % t for t in CT.FAST_TARGETS]
    for name in names:
        (made / name).write_text(name)
    (made / RC.FAST_SUMS).write_text("".join("%s  %s\n" % (RC.sha256(made / n), n) for n in names))
    assert "2 archives" in release.release_fast("cpc1-1", tmp_path / "fetched")
    assert [p.name for p in release.fast_assets()] == names + [RC.FAST_SUMS]
    (release.rel / RC.FAST_DIR / names[0]).write_text("other bytes")
    with pytest.raises(RC.Failed, match="does not match"):
        release.fast_assets()
    (made / RC.FAST_SUMS).write_text("%s  %s\n" % (RC.sha256(made / names[0]), names[0]))     # one target only
    with pytest.raises(RC.Failed, match="names"):
        release.release_fast("cpc1-1", tmp_path / "fetched")


def test_the_gate_step_writes_the_fast_table_of_the_frozen_commit_only(tmp_path, monkeypatch):
    RC, release = _release(tmp_path)
    # (lane w505) the gate counts only a fast table its own write made (fast_table_problems): the table is written into
    # a checkout of the test, never the real one, and its bytes are recorded in the release's state
    repo = tmp_path / "repo"
    monkeypatch.setattr(RC.Release, "repo", property(lambda self: repo))
    release.state_path = tmp_path / "release" / "capi-state.json"
    monkeypatch.setattr(RC.VT.CT, "fast_checks", lambda repo, tree=None: _tier(a="x"))
    wrote = []

    def write_latest(repo_, run, device_only=False):
        wrote.append((run, device_only))
        table = repo_ / RC.LATEST_DIR / RC.VT.column_table("gfx942_fast")
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text("the gate's table\n")
        return 0, "ok"
    monkeypatch.setattr(RC.VT, "write_latest", write_latest)
    monkeypatch.setattr(RC.VT, "release_fast_gate", lambda *a: [] if wrote else ["owed"])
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
    assert release.fast_owed("amd") == []
    # a table of the same commit that this gate did not write (a pre-freeze pass's `fast_pass.sh read`) is not its own
    (repo / RC.LATEST_DIR / RC.VT.column_table("gfx942_fast")).write_text("a pass's table\n")
    assert "was not written by this freeze's gate-amd" in release.fast_owed("amd")[0]
