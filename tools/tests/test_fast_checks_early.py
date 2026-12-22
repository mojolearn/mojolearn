# SPDX-License-Identifier: Apache-2.0
"""THE FAST CHECKS' PROGRAMS EARLY (lane w503, 2026-12-18): compiled by the CPU check tiers before a freeze
(tools/ops/cpu_box_checks_job.sh, tools/ops/fast_checks_build.sh), kept per commit by key (tools/ops/fast_check_sets.py)
and taken by the release's Linux build of the same commit; whether a change reaches them (tools/ops/check_tiers.py fast
--sha --since); THE PRE-FREEZE GPU PASS (tools/ops/fast_pass.sh) and what its rows feed (the gate's `reused` count).
No compiler, no box: small trees in tmp, the scripts' refusals run up to their first refusal, the rest read as text.

    python3 -m pytest -q tools/tests/test_fast_checks_early.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# (tools/tests: the small tree of THE FAST CHECKS, test_fast_tier.TREE, is that file's)
for _p in (str(ROOT / "tools"), str(ROOT / "tools" / "ops"), str(ROOT / "tools" / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_tiers as CT  # noqa: E402
import fast_check_sets as FS  # noqa: E402
import native_testsuite_cache as ntc  # noqa: E402

SHA = "abcdef0123" + "4" * 30
FLAGS = ["-j", "1", "-D", "MOJOLEARN_NUMERIC_FAST=1", "--target-accelerator", "nvidia:80"]
TOOLCHAIN = {"compiler_sha256": "c" * 64, "version": "Mojo 1.2.0 (test)", "os": {"id": "ubuntu"}}
GIT_ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")


def _text(rel):
    return (ROOT / rel).read_text()


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
                           *args], check=True, capture_output=True, text=True, env=GIT_ENV).stdout.strip()


#: the program inputs of the fake checks (native_testsuite_cache.check_fields stands in: no compiler, no tree)
PROGRAMS = {"c_a": {"source": {"src/a.mojo": "1"}}, "c_b": {"source": {"src/b.mojo": "2"}}}


@pytest.fixture
def compiler(monkeypatch):
    """A checkout's compiler as the program cache keys it, and each check's program inputs (check_fields), without a
    compiler or a tree. The fake asserts the call the set key makes: column gpu, the library placeholder, the front
    form; it keys the MOJO_ environment as the real one does (ts_build_env)."""
    # (lane w506) fast_check_sets imports the program cache by name when it keys a set: that name is this file's module
    # for the test, whatever another test file left in sys.modules (in the whole suite on the laptop another module
    # object stood there, the fakes below were on this one, and the key said "the checkout has no compiler")
    monkeypatch.setitem(sys.modules, "native_testsuite_cache", ntc)
    monkeypatch.setattr(ntc, "toolchain_fields", lambda repo, flags: dict(TOOLCHAIN))
    progs ={n: dict(v) for n, v in PROGRAMS.items()}

    def fields(repo, column, names, flags, timeout="900", environ=None, library=None, units=None, check_tree=None,
               workers=None):
        assert column == "gpu" and library == FS.NO_LIBRARY and units == FS.NO_LIBRARY
        assert environ["NC_TS_FORM"] == "front"
        env = ntc.ts_build_env(environ)
        return [(n, dict(progs[n], args=list(flags), build_env=env)) for n in names if n in progs]
    monkeypatch.setattr(ntc, "check_fields", fields)
    return progs


# ---------------------------------------------------------------- the key

def test_the_set_key_is_the_programs_content_never_the_commit(tmp_path, compiler):
    """Audit w503a: keyed by commit, a re-freeze that changed no program input compiled every program again. The key
    holds each cover check's program inputs and the machinery that compiles them; no commit."""
    (tmp_path / "tools/ops").mkdir(parents=True)
    (tmp_path / "tools/ops/native_testsuite.sh").write_text("# the build\n")

    def key(target="sm_80", names=("c_a", "c_b"), flags=FLAGS, env=None):
        return ntc.key_of(FS.key_fields(tmp_path, target, list(names), list(flags), env or {}))
    base = key()
    assert base == key()                                            # the same inputs key the same
    assert "sha" not in FS.key_fields(tmp_path, "sm_80", ["c_a"], FLAGS, {})   # no commit in it
    assert len({base, key(target="gfx942"), key(names=("c_a",)), key(names=("c_b", "c_a")),
                key(flags=FLAGS[:-2]), key(env={"MOJO_X": "1"})}) == 6     # each input moves it
    assert key(env={"MOJOLEARN_ALLOC_CORES": "14", "PATH": "/x", "NC_TS_FORM": "core"}) == base   # job variables do not
    compiler["c_a"] = {"source": {"src/a.mojo": "changed"}}                # a program input of one check
    assert key() != base
    compiler["c_a"] = dict(PROGRAMS["c_a"])
    assert key() == base
    (tmp_path / "tools/ops/native_testsuite.sh").write_text("# the build, changed\n")   # the machinery
    assert key() != base
    # (the compiler moves every check's row: native_testsuite_cache.key_context's `toolchain`, in the real check_fields)


@pytest.mark.parametrize("target,names,flags,env,said", [
    ("sm_89", ["c_a"], FLAGS, {}, "one of sm_80, gfx942"),
    ("sm_80", [], FLAGS, {}, "names no check"),
    ("sm_80", ["c_a"], [], {}, "no compile flags"),
    ("sm_80", ["c_a"], FLAGS, {"MOJOLEARN_SABOTAGE_X": "1"}, "a fault build keeps no set"),
    ("sm_80", ["c_a", "c_zz"], FLAGS, {}, "no program key for c_zz"),
])
def test_no_key_is_made_for_a_set_that_must_not_be_shared(tmp_path, compiler, target, names, flags, env, said):
    with pytest.raises(ValueError, match=said):
        FS.key_fields(tmp_path, target, names, flags, env)


def test_a_checkout_without_a_compiler_keys_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ntc, "toolchain_fields", lambda repo, flags: None)
    (tmp_path / "run.txt").write_text("c_a\n")
    rc = FS.main(["--repo", str(tmp_path), "key", "--target", "sm_80", "--list", str(tmp_path / "run.txt"),
                  "--flags", " ".join(FLAGS)])
    assert rc == 2 and "no key: the checkout has no compiler" in capsys.readouterr().err


# ---------------------------------------------------------------- the store

def _pack(path: Path, sha: str = SHA, commit: bool = True) -> Path:
    """A packed set as fast_checks_build.sh writes it: commit, fast-run.txt, ts/<program> (executable)."""
    import io
    import tarfile
    with tarfile.open(path, "w:gz") as t:
        members = [("fast-run.txt", b"c_a\n", 0o644), ("ts/c_a", b"\x7fELF program bytes", 0o755)]
        if commit:
            members.insert(0, ("commit", (sha + "\n").encode(), 0o644))
        for name, data, mode in members:
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            t.addfile(info, io.BytesIO(data))
    return path


def _members(path: Path) -> dict:
    import tarfile
    with tarfile.open(path, "r:gz") as t:
        return {m.name: (t.extractfile(m).read(), m.mode) for m in t.getmembers() if m.isreg()}


def test_a_stored_set_is_taken_whole_and_stamped_for_the_commit_it_is_taken_for(tmp_path):
    store, src = tmp_path / "sets", _pack(tmp_path / "fast-checks-sm_80.tar.gz")
    k = "ab" + "0" * 62
    assert FS.get(store, k, SHA, tmp_path / "out.tgz") == (False, f"no set of key {k[:12]} in {store}")
    assert FS.put(store, k, SHA, src, job="cpc1-0001")[0]
    assert FS.put(store, k, SHA, src)[1].endswith("is stored already: kept")
    taken, why = FS.get(store, k, SHA, tmp_path / "out.tgz")
    assert taken and why.startswith("put by cpc1-0001") and (tmp_path / "out.tgz").read_bytes() == src.read_bytes()
    # the same program inputs at another commit (a re-freeze): taken, its `commit` member that commit, every program
    # the same bytes and mode (audit w503a; the gates compare the member with the commit they gate)
    other = "1" * 40
    taken, why = FS.get(store, k, other, tmp_path / "other.tgz")
    assert taken and f"packed at {SHA[:12]}, the same program inputs, stamped for {other[:12]}" in why
    got, was = _members(tmp_path / "other.tgz"), _members(src)
    assert got["commit"][0] == (other + "\n").encode()
    assert {n: v for n, v in got.items() if n != "commit"} == {n: v for n, v in was.items() if n != "commit"}
    assert FS.entry(store, k).exists()                                  # the stored set is unchanged
    taken, _ = FS.get(store, k, "abc", tmp_path / "bad.tgz")
    assert not taken and not (tmp_path / "bad.tgz").exists()


def test_a_set_whose_record_names_another_key_or_no_commit_is_never_taken(tmp_path):
    store = tmp_path / "sets"
    k = "ef" + "2" * 62
    FS.put(store, k, SHA, _pack(tmp_path / "nocommit.tgz", commit=False))
    taken, why = FS.get(store, k, "1" * 40, tmp_path / "out.tgz")
    assert not taken and "could not be stamped" in why and not (tmp_path / "out.tgz").exists()
    meta = FS.entry(store, k) / FS.META_NAME
    meta.write_text(meta.read_text().replace(k, "ff" + "3" * 62))
    taken, why = FS.get(store, k, SHA, tmp_path / "out.tgz")
    assert not taken and "was removed: its record names key" in why and not FS.entry(store, k).exists()


def test_a_damaged_set_is_removed_never_taken(tmp_path):
    store, src = tmp_path / "sets", tmp_path / "p.tgz"
    src.write_bytes(b"programs")
    k = "cd" + "1" * 62
    FS.put(store, k, SHA, src)
    (FS.entry(store, k) / FS.SET_NAME).write_bytes(b"programz")
    taken, why = FS.get(store, k, SHA, tmp_path / "out.tgz")
    assert not taken and why.endswith("its bytes are not the sha256 stored with it")
    assert not FS.entry(store, k).exists() and not (tmp_path / "out.tgz").exists()


# ---------------------------------------------------------------- the reach (affected and main)

def test_the_change_reaches_the_fast_programs_through_a_closure_or_a_build_input(tmp_path):
    import test_fast_tier as TFT
    repo = TFT.write(tmp_path / "r")
    (repo / "tools/ops").mkdir(parents=True)
    (repo / "tools/ops/native_testsuite.sh").write_text("# the build\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    cover = ["c_beta", "c_two"]

    def change(rel, text):
        (repo / rel).write_text(text)
        _git(repo, "commit", "-q", "-am", rel)
        return _git(repo, "rev-parse", "HEAD")
    # (lane w679: no <since> is reached, and each program is still taken by its key where a store holds it)
    reached, why = CT.fast_reach(repo, cover, "", base)
    assert reached and why.startswith("no <since> (no release run recorded on this box, none given)")
    assert "only the programs whose key no store holds compile" in why
    quiet = change("src/gamma/quiet.mojo", "def q() -> Int:\n    return 4\n")     # only c_quiet, no cover check
    reached, why = CT.fast_reach(repo, cover, base, quiet)
    assert not reached and why.startswith("none of the 2 fast checks reaches a file changed since")
    branch = change("src/beta/branch.mojo", TFT.BRANCH + "\n")
    reached, why = CT.fast_reach(repo, cover, quiet, branch)
    assert reached and "imports" in why and "beta/branch.mojo" in why
    tool = change("tools/ops/native_testsuite.sh", "# the build, changed\n")
    assert CT.fast_reach(repo, cover, branch, tool) == (
        True, "a build input of every fast program changed (tools/ops/native_testsuite.sh)")
    out = tmp_path / "out"
    assert CT.main(["--repo", str(repo), "fast", "--out", str(out), "--sha", tool, "--since", branch]) == 0
    assert (out / "fast-reach.txt").read_text().startswith("reached: yes\nwhy: a build input of every fast program")
    assert CT.main(["--repo", str(repo), "fast", "--out", str(out), "--sha", quiet, "--since", base]) == 0
    assert (out / "fast-reach.txt").read_text().startswith("reached: no\n")


def test_the_fast_build_inputs_hold_the_library_build_and_the_program_machinery():
    for rel in CT.LIBRARY_BUILD + ("tools/ops/native_testsuite.sh", "tools/ops/native_testsuite_groups.py",
                                   "tools/ops/check_overlay.py", "tools/ops/fast_checks_build.sh"):
        assert rel in CT.FAST_BUILD_INPUTS
        assert (ROOT / rel).exists(), rel


# ---------------------------------------------------------------- the build script's refusals (run up to them)

def _build(tmp_path, target="sm_80", **env):
    r = subprocess.run(["bash", str(ROOT / "tools/ops/fast_checks_build.sh"), target], cwd=tmp_path, capture_output=True,
                       text=True, env=dict(os.environ, **env), timeout=60)
    return r.returncode, r.stdout + r.stderr


def test_the_fast_build_refuses_what_it_cannot_key_or_pack(tmp_path):
    rc, out = _build(tmp_path, target="sm_89")
    assert rc == 2 and "usage: fast_checks_build.sh sm_80|gfx942" in out
    rc, out = _build(tmp_path, FC_SHA="abc")
    assert rc == 2 and "REFUSED: FC_SHA is the worktree's 40-hex commit, not 'abc'" in out
    rc, out = _build(tmp_path, FC_SHA=SHA)
    assert rc == 2 and f"not FC_SHA {SHA}: a set is packed and stamped for the commit of the tree it is keyed in" in out
    (tmp_path / "x").write_text("x\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "x")
    head = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "run.txt").write_text("")
    rc, out = _build(tmp_path, FC_SHA=head, FC_LIST=str(tmp_path / "run.txt"))
    assert rc == 2 and "names no check (an empty filter file would build every check of the column)" in out
    (tmp_path / "run.txt").write_text("c_a\n")
    rc, out = _build(tmp_path, FC_SHA=head, FC_LIST=str(tmp_path / "run.txt"))
    assert rc == 2 and "REFUSED: no FC_OUT" in out
    rc, out = _build(tmp_path, FC_SHA=head, FC_LIST=str(tmp_path / "run.txt"), FC_OUT=str(tmp_path / "o"))
    assert rc == 2 and "REFUSED: no FC_LIB_DIR" in out


def test_the_fast_build_takes_a_stored_set_before_it_compiles_and_stores_what_it_packed():
    s = _text("tools/ops/fast_checks_build.sh")
    get, compile_, pack, put = (s.index("fast_check_sets.py get"), s.index("native_testsuite.sh build gpu"),
                                s.index('tar -C "$BIN" -czf "$PACK.part" commit fast-run.txt ts tsg'),
                                s.index("fast_check_sets.py put"))
    assert get < compile_ < pack < put
    assert 'NC_MODE=fast NC_LIB_TARGET="$t" bash tools/ops/native_testsuite.sh flags gpu' in s      # the build's flags
    assert "NC_MODE=fast NC_LIB_TARGET=\"$t\" NC_TS_PREPARED=1 NC_TS_FORM=front NC_TS_LIB_LATER=1" in s
    assert 'echo "fast checks with no program for $t: $lost"' in s                 # the line the summaries read
    assert 'echo "fast check $c ($t): ${e:-no compile error recorded' in s
    # the key is the content's (no --sha), the take stamps the commit (--sha), a stale program is never counted
    key = s[s.index("fast_check_sets.py key"):]
    assert "--sha" not in key[:key.index("\n")] and 'get --store "$SETS" --key "$key" --sha "$SHA"' in s
    assert s.index('rm -rf "$BIN/ts" "$BIN/tsg"') < compile_
    assert "grep -m 1 -E ':[0-9]+:[0-9]+: error:'" in s and "set -u -o pipefail" in s


# ---------------------------------------------------------------- the jobs

def test_the_cpu_tiers_compile_the_fast_programs_before_a_freeze():
    job = _text("tools/ops/cpu_box_checks_job.sh")
    assert 'case "$TIER" in release) fast_want=all ;; affected|main) fast_want=reach ;; esac' in job
    assert '[ "$FAST_PASS" != 1 ] || [ "$TIER" = suite ] || fast_want=all' in job
    assert '--sha $SHA${SINCE:+ --since $SINCE}' in job and "grep -qx 'reached: yes'" in job
    assert 'QUEUE+=("fastchecks-$t	fastchecks	$(peak_of fastchecks $(( 24 * GIB )))	lock	jobs=0")' in job
    unit = job[job.index("\n        fastchecks-*)\n"):job.index("\n        build-cpu)\n")]
    assert "bash tools/ops/fast_checks_build.sh" in unit and 'FC_SETS="${FC_SETS-$BASE/fast-check-sets}"' in unit
    assert 'NC_TS_CACHE="$TSC"' in unit
    # a program that does not compile is a red compile row naming it; a selection that failed is red too
    summary = job[job.index("# THE FAST CHECKS' PROGRAMS (QUEUE note): one compile unit per target"):]
    assert "FAILED=$(( FAILED + 1 )); CF=$(( CF + 1 ))" in summary and "'^fast checks with no program'" in summary
    assert 'FIRST+=("- fast check programs: $FAST_RED")' in summary
    assert "sha256sum $(ls fast-checks-*.tar.gz fast-lib-*.tar.gz 2> /dev/null) > FAST-SHA256SUMS" in summary
    assert "'fast-checks/*.tar.gz'" in summary
    assert 'fastchecks-*) class=fastchecks' in job


def test_a_fast_pass_job_packs_this_boxs_library_bytes_for_the_pass():
    """Audit w503a: the pass ran beside a library the GPU box assembled from the unit store (the AMD droplet's OS keys
    every unit as a miss and links its own), while the gate carries its rows by library BUILD keys onto the wheel's
    bytes. Now the CPU job packs its own directory (the CPU library, then the target's fast library from the store)."""
    job = _text("tools/ops/cpu_box_checks_job.sh")
    part = job[job.index("# ---- THE PRE-FREEZE GPU PASS's LIBRARIES"):job.index('kill "$SAMPLER"')]
    assert job.index("\nsched_loop\n") < job.index("# ---- THE PRE-FREEZE GPU PASS's LIBRARIES")
    assert 'if [ "$FAST_PASS" = 1 ] && [ "$TIER" != suite ] && [ ${#FAST_PROGS[@]} -gt 0 ]; then' in part
    assert part.index('cp -a "$LINK_LIB_DIR" "$d"') < part.index(
        'python3 tools/ops/unit_store.py build --target "$t" --mode fast --out-dir "$d" --no-generate')
    assert '"libmojolearn_core_${t}_fast.so" libmojolearn_core.so' in part
    assert 'out="$RES/fast-checks/fast-lib-$t.tar.gz"' in part
    assert 'if wait "${fl_pids[$i]}"; then FASTLIB_PACKED+=("$t")' in part   # side by side, each status read
    summary = job[job.index("# THE PRE-FREEZE GPU PASS's LIBRARIES (after sched_loop)"):]
    assert 'FIRST+=("- fast pass library $l")' in summary and "CF=$(( CF + 1 ))" in summary


def test_the_release_build_takes_the_release_tiers_set_of_its_commit():
    build = _text("tools/ops/capi_release_build_job.sh")
    unit = build[build.index("\nrun_fast_checks() {"):build.index("\nrun_unit() {")]
    assert "bash tools/ops/fast_checks_build.sh" in unit and 'FC_SETS="${FC_SETS-$BASE/fast-check-sets}"' in unit
    assert 'FC_LIB_DIR="$WT/$(lib_dir "$t" fast)"' in unit
    assert "native_testsuite.sh build gpu" not in unit                  # removed: the inline copy of the compile
    assert 'grep -q "FAST CHECKS $t: reused"' in build and "reused for:${reused:- none (compiled here)}" in build
    # the CPU tiers store under the same directory the build reads ($CPU_CHECKS_HOME is BASE in both)
    assert "BASE=${CPU_CHECKS_HOME:-/root/cpu-checks}" in build and "BASE=${CPU_CHECKS_HOME:-/root/cpu-checks}" in \
        _text("tools/ops/cpu_box_checks_job.sh")


def test_cpu_central_names_the_fast_pass_for_a_tier_only():
    s = _text("tools/cpu_central.sh")
    body = s[s.index("            --fast-pass)\n"):]
    body = body[:body.index(";;")]
    # (lane w590: the compile tier compiles the library units only, so it refuses the pass too)
    assert ('[ "$tier" != suite ] && [ "$tier" != compile ] || die "--fast-pass is for a tier (affected, main or '
            'release)"') in body
    assert 'jenv+=(--env "CPU_CHECK_FAST_PASS=1")' in body


# ---------------------------------------------------------------- the pre-freeze GPU pass

def test_the_pass_is_the_orchestrators(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "MOJOLEARN_ORCHESTRATOR"}
    r = subprocess.run(["bash", str(ROOT / "tools/ops/fast_pass.sh"), "submit", "nvidia", SHA, "--cpu-job", "cpc1-0001"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 1 and "the pre-freeze GPU pass is the orchestrator's: MOJOLEARN_ORCHESTRATOR=1" in r.stderr


def test_the_pass_runs_the_gates_fast_part_alone_over_the_cpu_jobs_programs():
    s = _text("tools/ops/fast_pass.sh")
    # the programs: the CPU job's own pack, checked against its digests and its commit before anything is staged
    assert "fast-checks/FAST-SHA256SUMS" in s and 'shasum -a 256 "$pack"' in s and 'tar -xzOf "$pack" commit' in s
    assert s.index('[ "$got" = "$commit" ]') < s.index("nvidia_central.sh\" sync")
    # exactly the gate's fast part: native_checks_gpu_job.sh in the fast mode over those programs, nothing compiled,
    # beside the CPU job's packed library directory, checked and staged; never a library built on the GPU box
    for word in ("NC_MODE=fast", '"NC_PROGRAMS=$stage/bin"', '"NC_FAST_LIST=$stage/bin/fast-run.txt"',
                 '"NC_EXPECT_COMMIT=$commit"', "NC_LINK_BUILD_LIB=0", '"MOJOLEARN_LIB_DIR=$stage/lib"',
                 '"NC_TS_LIB_COMMIT=$commit"', "tools/ops/native_checks_gpu_job.sh"):
        assert word in s, word
    assert "NC_LINK_BUILD_LIB=1" not in s
    lib = s.index('libpack="$(dirname "$sums")/fast-lib-$target.tar.gz"')
    assert lib < s.index('[ "$lhave" = "$lwant" ]') < s.index("tar -C '$stage/lib' -xzf -") < s.index("run_env=(")
    # never the release's verification
    for word in ("core_verify", "admit", "capi_gpu_gate_job", "install_checks", "CAPI_"):
        assert word not in s.split("set -u", 1)[1], word
    # its rows reach the Mac's copy and the repository through the device column's evidence writer
    assert 'nvidia_central.sh" evidence --run "$run"' in s
    assert "fast-pass)" in _text("tools/nvidia_central.sh") and "fast-pass)" in _text("tools/do_amd_steward.sh")


def test_a_fast_jobs_table_seed_is_its_fast_column():
    s = _text("tools/nvidia_central.sh")
    seed = s[s.index("dcol=$(printf '%s\\n' $jobenv | sed -n 's/^NC_LIB_TARGET=//p'"):s.index("seedsrc=$NVC_HOME/tables/$dcol")]
    assert "sed -n 's/^NC_MODE=//p'" in seed and "dcol=${dcol}_fast" in seed
    # a gate job gets the pass's rows too: the Mac's copy of sm_80_fast as NC_FAST_TABLE_SEED, merged in the fast mode
    gate = s[s.index('*" CAPI_FAST_CHECKS="*)'):]
    gate = gate[:gate.index("esac")]
    # (lane w506: NVC_FAST_SEED names another table, the kept rows of an earlier gate; the Mac's copy otherwise)
    assert "fsrc=${NVC_FAST_SEED:-$NVC_HOME/tables/sm_80_fast}" in gate
    assert 'jobenv="$jobenv NC_FAST_TABLE_SEED=$fseed/table"' in gate
    device = _text("tools/ops/native_checks_gpu_job.sh")
    assert ('if [ "${NC_MODE:-identical}" = fast ] && [ -n "${NC_FAST_TABLE_SEED:-}" ]' in device
            and '--from "$NC_FAST_TABLE_SEED" --column "$COLUMN"' in device)


def test_placed_programs_never_get_a_library_assembled_on_the_gpu_box():
    # (audit w503a removed the NC_LINK_BUILD_LIB=1 assembly lane w503 had added to `place`: the pass, like the gate,
    # places its programs beside a library directory it staged)
    s = _text("tools/ops/native_testsuite.sh")
    place = s[s.index("\nplace)\n"):s.index("\nlink)\n")]
    assert "NC_LINK_BUILD_LIB" not in place and "link_prepare" not in place
    device = _text("tools/ops/native_checks_gpu_job.sh")
    assert 'native_testsuite.sh place gpu "$BIN_DIR" > "$RES/logs/build-gpu.log"' in device
    assert "NC_LINK_BUILD_LIB=0 MOJOLEARN_LIB_DIR=\"$RES.work/fast-lib\"" in _text("tools/ops/capi_gpu_gate_job.sh")


def _seed_column(jobenv: str) -> str:
    """The device column whose Mac table tools/nvidia_central.sh central_submit stages for a native_checks_gpu_job.sh
    job of JOBENV: its own two lines, run."""
    s = _text("tools/nvidia_central.sh")
    snippet = s[s.index("dcol=$(printf '%s\\n' $jobenv | sed -n 's/^NC_LIB_TARGET=//p'"):s.index("seedsrc=$NVC_HOME/tables/$dcol")]
    r = subprocess.run(["bash", "-c", 'jobenv="$1"\n' + snippet + '\necho "$dcol"', "_", jobenv], capture_output=True,
                       text=True, timeout=60, check=True)
    return r.stdout.strip()


@pytest.mark.parametrize("jobenv,column", [
    ("NC_LIB_TARGET=sm_80 NC_MODE=fast", "sm_80_fast"),          # fast job: the fast table (the 0.9.1 bug: sm_80)
    ("NC_MODE=fast NC_LIB_TARGET=gfx942", "gfx942_fast"),
    ("NC_LIB_TARGET=sm_80", "sm_80"),                             # identical job: never a fast table
    ("NC_LIB_TARGET=sm_89 NC_MODE=identical", "sm_89"),
    ("NC_MODE=fast NC_LIB_TARGET=sm_80 NC_MODE=identical", "sm_80"),   # the last word decides, as the job reads it
    ("", "sm_89"),
])
def test_a_jobs_table_seed_is_the_column_of_its_mode_in_both_directions(jobenv, column):
    assert _seed_column(jobenv) == column


def test_a_table_of_the_other_mode_never_seeds_a_column(tmp_path):
    """Whatever is staged, the device job merges with --column of its own column (native_checks_gpu_job.sh), and the
    merge refuses a table of another column: an identical row never seeds a fast table, nor a fast row an identical
    one."""
    import verdict_table as VT
    ident, fast = tmp_path / "sm_80", tmp_path / "sm_80_fast"
    VT.write_table(ident, {}, sha=SHA, job="nvc-a-20261218T000000Z-aaaaaa", column="sm_80", gpu="NVIDIA_L40S", driver="1")
    VT.write_table(fast, {}, sha=SHA, job="nvc-a-20261218T000000Z-aaaaaa", column="sm_80_fast", gpu="NVIDIA_L40S",
                   driver="1")
    n, _, why = VT.merge(tmp_path / "pod-fast", ident, column="sm_80_fast")
    assert n == 0 and "is of column sm_80, not sm_80_fast" in why
    n, _, why = VT.merge(tmp_path / "pod-ident", fast, column="sm_80")
    assert n == 0 and "is of column sm_80_fast, not sm_80" in why
    assert VT.merge(tmp_path / "pod-fast2", fast, column="sm_80_fast")[2] == ""
    device = _text("tools/ops/native_checks_gpu_job.sh")
    assert device.count('--column "$COLUMN"') >= 3      # the repository copy, NC_TABLE_SEED and NC_FAST_TABLE_SEED


def test_the_gates_reused_count_is_fed_by_carried_rows():
    # the plan writes a carried row's result marked `reused:`; the summary's third line counts them
    import native_checks_report as ncr
    text, _bad = ncr.summarize([dict(task="a", rc=0, reused="abc 2026-12-18", seconds=1, maxrss_kb=None, cases=1,
                                     failed_cases=0, skipped=0, error="", first_error="", not_asserted="")], ["a"])
    assert text.splitlines()[2].endswith("reused: 1")
