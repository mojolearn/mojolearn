# SPDX-License-Identifier: Apache-2.0
"""tools/ops/apple_release_build.sh, the Apple libraries of a commit on this Mac (lane w504, 2026-12-18). No compiler,
no GPU and no pixi: the tool runs against a small git repository holding a copy of it and stub tools (unit_store.py
prints its summary line, core_verify_column.sh writes a reuse plan that takes every unit when it is given a prior,
release_changed.py lists and stores records, mac_slot.py runs its command), with a stub pixi. What is checked is the
tool's own work: the clean worktree of the commit, the order (host identical, metal identical, the Mac GPU check, metal
fast), one compiler worker, the store across commits, the counts it prints, and its refusals (each by its message)."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "ops" / "apple_release_build.sh"

UNIT_STORE = r'''
import os, sys
a = sys.argv[1:]
t, m, out = a[a.index("--target") + 1], a[a.index("--mode") + 1], a[a.index("--out-dir") + 1]
log = os.path.join(os.environ["STUB_LOG"])
with open(log, "a") as fh:
    fh.write("build %s %s split-args=%s store=%s integ=%s\n" % (t, m, a[a.index("--split-args") + 1],
             os.environ.get("MOJOLEARN_UNIT_STORE"), os.environ.get("MOJOLEARN_INTEG_BUILD")))
with open(log + ".env", "a") as fh:
    fh.write("cwd=%s stage=%s shell=%s\n" % (os.getcwd(), os.environ.get("MOJOLEARN_STAGE_HOME"), ",".join(
             k for k in ("MACOSX_DEPLOYMENT_TARGET", "SDKROOT", "TOOLCHAINS", "LIBRARY_PATH", "COMPILER_PATH")
             if k in os.environ)))
os.makedirs(out, exist_ok=True)
name = "libmojolearn_core.dylib" if t == "host" else "libmojolearn_core_%s_%s.dylib" % (t, m)
open(os.path.join(out, name), "w").write("lib")
if t == "host" and not os.environ.get("STUB_NO_SELECT"):
    open(os.path.join(out, "mojolearn_select"), "w").write("sel")
if os.environ.get("STUB_KILL") == "%s %s" % (t, m):
    # the tool is stopped while this build runs (its pid is the lock's)
    import signal
    os.kill(int(open(os.path.join(os.environ["APPLE_RELEASE_LOCK"], "pid")).read()), signal.SIGTERM)
fetched = int(os.environ.get("STUB_FETCHED", "0"))
if os.environ.get("STUB_FAIL") == "%s %s" % (t, m):
    print("unit_store: %s %s: fetched 0, the build of every library failed (rc 1)" % (t, m))
    sys.exit(1)
print("unit_store: %s %s: libraries 27: fetched %d (1.0 MB, 0 s), built %d (9 s), put: none (0 s); keys 1 s; total 9 s"
      % (t, m, fetched, 27 - fetched))
'''

COLUMN = r'''#!/usr/bin/env bash
out=${@: -1}
mkdir -p "$out"
echo "column $*" >> "$STUB_LOG"
if [[ " $* " == *" --reuse-unchanged "* ]]; then
    echo '{"unchanged": ["a", "b"], "changed": [], "lanes_unchanged": 5, "lanes_changed": 0}' > "$out/reuse-plan.json"
else
    echo '{"unchanged": [], "changed": ["a", "b"], "lanes_unchanged": 0, "lanes_changed": 5}' > "$out/reuse-plan.json"
fi
echo "column rc=${STUB_COLUMN_RC:-0}" > "$out/SUMMARY.txt"
exit "${STUB_COLUMN_RC:-0}"
'''

COLUMN_RECORDS = r'''
import os, sys
a = sys.argv[1:]
records = os.environ["STUB_RECORDS"]
assert "CORE_RECORDS_R2" not in os.environ   # no R2 map on this Mac
if a[0] == "priors":
    found = sorted(os.listdir(records)) if os.path.isdir(records) else []
    for f in found:
        print(os.path.join(records, f))
    print("column_records: metal column priors %d (box %d, R2 0, tree 0)" % (len(found), len(found)), file=sys.stderr)
elif a[0] == "store":
    assert a[a.index("--rc") + 1] == "0"     # only a green check is stored
    os.makedirs(records, exist_ok=True)
    n = len(os.listdir(records))
    open(os.path.join(records, "metal-%d.record.json.gz" % n), "w").write(a[1])
'''

MAC_SLOT = r'''
import os, sys
a = sys.argv[1:]
os.execvp(a[a.index("--") + 1], a[a.index("--") + 1:])
'''

PIXI = r'''#!/usr/bin/env bash
case "$1" in
    install) mkdir -p .pixi/envs/default/bin .pixi/envs/default/lib
             ln -sf "$STUB_PYTHON" .pixi/envs/default/bin/python3 ;;
    run) shift; exec "$@" ;;
esac
'''


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def world(tmp_path):
    # the tool refuses anything under /tmp (wiped on reboot), where pytest puts tmp_path on Linux: there the test works
    # in a directory under the home directory instead, removed after
    base = tmp_path
    if str(tmp_path.resolve()).startswith(("/tmp/", "/private/tmp/")):
        base = Path(tempfile.mkdtemp(prefix="apple-release-build-test-", dir=Path.home()))
    try:
        yield _world(base)
    finally:
        if base != tmp_path:
            shutil.rmtree(base, ignore_errors=True)


def _world(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tools" / "ops").mkdir(parents=True)
    (repo / "tools" / "ops" / "apple_release_build.sh").write_text(TOOL.read_text())
    (repo / "tools" / "ops" / "unit_store.py").write_text(UNIT_STORE)
    (repo / "tools" / "ops" / "core_verify_column.sh").write_text(COLUMN)
    (repo / "tools" / "column_records.py").write_text(COLUMN_RECORDS)
    (repo / "tools" / "mac_slot.py").write_text(MAC_SLOT)
    (repo / ".gitignore").write_text("stale-*\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "one")
    first = git(repo, "rev-parse", "HEAD")
    (repo / "src.txt").write_text("a library source edit\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "two")
    second = git(repo, "rev-parse", "HEAD")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pixi").write_text(PIXI)
    (bin_dir / "pixi").chmod(0o755)
    os.symlink(sys.executable, bin_dir / "python3")
    env = dict(os.environ, PATH="%s:%s" % (bin_dir, os.environ.get("PATH", "")), APPLE_RELEASE_BUILD_ANY_OS="1",
               APPLE_RELEASE_TREE=str(tmp_path / "wt" / "apple-release"), APPLE_UNIT_STORE=str(tmp_path / "store"),
               APPLE_STAGE_HOME=str(tmp_path / "stage"), APPLE_RELEASE_LOCK=str(tmp_path / "lock"),
               APPLE_BUILD_PIXI=str(bin_dir / "pixi"), STUB_PYTHON=sys.executable, STUB_LOG=str(tmp_path / "calls.log"), STUB_RECORDS=str(tmp_path / "records"))
    env["CORE_RECORDS_R2"] = "/a/map/the/caller/had"   # the tool unsets it for the Mac check (no R2 map here)
    return dict(repo=repo, first=first, second=second, env=env, tmp=tmp_path)


def run(world, commit, out, **extra):
    env = dict(world["env"], **extra)
    return subprocess.run(["bash", str(world["repo"] / "tools" / "ops" / "apple_release_build.sh"), commit, str(out)],
                          env=env, capture_output=True, text=True, timeout=120)


def calls(world):
    return (world["tmp"] / "calls.log").read_text().splitlines()


def test_a_first_build_compiles_everything_checks_every_unit_and_a_second_commit_reuses(world):
    out1 = world["tmp"] / "evidence" / "one"
    r = run(world, world["first"], out1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "mojolearn_core_metal_identical: units: 0 reused, 27 compiled" in r.stdout
    assert "mojolearn_core: units: 0 reused, 27 compiled" in r.stdout
    assert "mojolearn_core_metal_fast: units: 0 reused, 27 compiled" in r.stdout
    assert "verify metal: 0 taken, 2 run (lanes 0 taken, 5 run)" in r.stdout
    log = calls(world)
    # the order: host identical FIRST (2026-12-20: a metal library loads the CPU library from its own directory for
    # every device='cpu' lane of the check, so it must be there before the check), metal identical, the check, metal
    # fast; one heavy job at a time; one compiler worker; the one store
    assert [ln.split()[0:3] for ln in log] == [["build", "host", "identical"], ["build", "metal", "identical"],
                                               ["column", "--target", "metal"], ["build", "metal", "fast"]]
    assert all("split-args=--slot --workers 1 store=%s integ=1" % world["env"]["APPLE_UNIT_STORE"] in ln
               for ln in log if ln.startswith("build"))
    assert "--allow-owed" in log[2] and "--reuse-unchanged" not in log[2]
    tree = Path(world["env"]["APPLE_RELEASE_TREE"])
    assert git(tree, "rev-parse", "HEAD") == world["first"] and (tree / ".apple-release-build-tree").is_file()
    assert (out1 / "status").read_text().startswith("done ")
    assert (out1 / "macos-libs.txt").read_text().strip() == str((out1 / "libs").resolve())
    assert not (Path(world["env"]["APPLE_RELEASE_LOCK"])).exists()     # the lock is released
    # the next commit: the same tree moved to it, the store's units reused, the check takes what its record covers
    (tree / "left-over.txt").write_text("untracked")
    (tree / "stale-generated.mojo").write_text("an ignored file of the first commit")   # (audit w504a: clean -x)
    out2 = world["tmp"] / "evidence" / "two"
    r = run(world, world["second"], out2, STUB_FETCHED="26")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "mojolearn_core_metal_identical: units: 26 reused, 1 compiled" in r.stdout
    assert "verify metal: 2 taken, 0 run (lanes 5 taken, 0 run)" in r.stdout
    assert git(tree, "rev-parse", "HEAD") == world["second"] and not (tree / "left-over.txt").exists()
    assert not (tree / "stale-generated.mojo").exists() and (tree / ".pixi").is_dir()
    assert "--reuse-unchanged" in calls(world)[6]   # host, metal, then the check
    assert "priors 1 (box 1, R2 0, tree 0)" in (out2 / "builds.txt").read_text()


def run_only(world, only, commit, out, **extra):
    return subprocess.run(["bash", str(world["repo"] / "tools" / "ops" / "apple_release_build.sh"), "--only", only, commit,
                           str(out)], env=dict(world["env"], **extra), capture_output=True, text=True, timeout=120)


def test_the_development_build_is_the_releases_own_host_step(world):
    # lane w976: at 93047bca7d the laptop compiled the same 79 host libraries twice (the development command in another
    # tree, with no store). `--only host:identical` is the release's host step: the same tree, store, flags and staging
    # directory, whatever the caller's shell holds, so every library's key is the one the release asks for
    out = world["tmp"] / "evidence" / "development"
    r = run_only(world, "host:identical", world["first"], out, SDKROOT="/another/sdk", MACOSX_DEPLOYMENT_TARGET="26.0",
                 LIBRARY_PATH="/x")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [ln.split()[0:3] for ln in calls(world)] == [["build", "host", "identical"]]     # no check, no metal library
    assert (out / "status").read_text().startswith("built host:identical of ") and not (out / "macos-libs.txt").exists()
    store = Path(world["env"]["APPLE_UNIT_STORE"])
    assert (store / "last-host-identical.sha").read_text().strip() == world["first"]
    assert not (store / "last-metal-identical.sha").exists()
    r = run(world, world["first"], world["tmp"] / "evidence" / "release", STUB_FETCHED="27")
    assert r.returncode == 0 and "mojolearn_core: units: 27 reused, 0 compiled" in r.stdout
    built = [ln for ln in calls(world) if ln.startswith("build host identical ")]
    assert len(built) == 2 and built[0] == built[1]
    env = (world["tmp"] / "calls.log.env").read_text().splitlines()
    tree = Path(world["env"]["APPLE_RELEASE_TREE"]).resolve()
    assert set(env) == {"cwd=%s stage=%s shell=" % (tree, world["env"]["APPLE_STAGE_HOME"])}
    # two libraries of the three, in the build's own order; anything else is refused before a tree is touched
    r = run_only(world, "metal:identical,host:identical", world["first"], world["tmp"] / "evidence" / "two")
    assert r.returncode == 0 and [ln.split()[1] for ln in calls(world)][-2:] == ["host", "metal"]
    r = run_only(world, "host:fast", world["first"], world["tmp"] / "evidence" / "bad")
    assert r.returncode == 2 and "host:fast: not a library of this build" in r.stderr


def test_a_round_of_a_committed_tree_builds_by_the_same_command():
    text = (REPO / "tools" / "ops" / "local_round.sh").read_text()
    call = 'bash tools/ops/apple_release_build.sh --only host:identical HEAD "$D/apple"'
    assert call in text and 'ln -s apple/libs "$D/out"' in text
    assert text.index("write_build_sources.sh local_round") < text.index("STORED=0") < text.index(call)
    # an uncommitted tree is built where it stands with the same store, staging directory and unset shell variables
    assert 'if [ "$CLEAN" = 1 ]; then\n    ' + call in text
    assert 'elif [ "$STORED" = 1 ]; then' in text and 'store_tool build --out-dir "$D/out" --no-generate' in text
    release = (REPO / "tools" / "ops" / "apple_release_build.sh").read_text()
    # both unset them before their first command that reads them (macOS's git is an xcrun shim: it fails on a bad SDKROOT)
    drop = "unset MACOSX_DEPLOYMENT_TARGET SDKROOT TOOLCHAINS LIBRARY_PATH COMPILER_PATH\n"
    for script in (text, release):
        lines = [ln for ln in script.splitlines(keepends=True) if ln.strip() and not ln.startswith("#")]
        at = next(i for i, ln in enumerate(lines) if ln.strip() == drop.strip())
        assert script.count(drop) == 1 and at <= 2, lines[:at + 1]
    for words in ("mojolearn-evidence/apple-stage", "mojolearn-evidence/unit-store-apple"):
        assert words in text and words in release
    # a directory named by hand (--from), and every machine that is no Mac, takes from a round's directory as before
    assert '[ "$(uname -s)" = Darwin ] && [ -z "$GIVEN" ]' in text and '--reuse-from "$FROM"' in text


def test_the_release_leaves_the_mac_check_to_smoke_macos(world):
    # (audit w505a) tools/release_capi.py build-macos sets APPLE_RELEASE_CHECK=0: the libraries are built and done,
    # and no column runs here (the release's one Metal verify is smoke-macos's, over the shipped bytes)
    out = world["tmp"] / "evidence" / "release"
    r = run(world, world["first"], out, APPLE_RELEASE_CHECK="0", STUB_COLUMN_RC="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [ln.split()[0:3] for ln in calls(world)] == [["build", "host", "identical"], ["build", "metal", "identical"],
                                                        ["build", "metal", "fast"]]
    assert "verify metal: not run here (APPLE_RELEASE_CHECK=0" in (out / "builds.txt").read_text()
    assert (out / "status").read_text().startswith("done ") and not (out / "pre-gate").exists()


def test_a_red_check_is_red_after_the_libraries_are_built(world):
    out = world["tmp"] / "evidence" / "red"
    r = run(world, world["first"], out, STUB_COLUMN_RC="1")
    assert r.returncode == 1
    assert "the Mac GPU check is red (rc 1)" in r.stdout
    assert (out / "status").read_text().startswith("FAILED: the Mac GPU check")
    assert [ln.split()[1] for ln in calls(world) if ln.startswith("build")] == ["host", "metal", "metal"]
    # (audit w504a) a red check stores no record: the next run takes nothing from it
    assert not (world["tmp"] / "records").exists() and not (out / "macos-libs.txt").exists()


def test_an_interrupted_build_is_never_done_and_releases_the_lock(world):
    # (audit w504a) the tool stopped (TERM) while metal fast builds: status says so, the lock goes, nothing says done
    out = world["tmp"] / "evidence" / "stopped"
    r = run(world, world["first"], out, STUB_KILL="metal fast")
    assert r.returncode == 143, r.stdout + r.stderr
    assert (out / "status").read_text().startswith("FAILED: interrupted during the metal fast build")
    assert not (out / "macos-libs.txt").exists() and not Path(world["env"]["APPLE_RELEASE_LOCK"]).exists()
    assert Path(world["env"]["APPLE_UNIT_STORE"]).is_dir()      # the store is never deleted
    # the rerun of the same commit completes
    assert run(world, world["first"], out).returncode == 0 and (out / "status").read_text().startswith("done ")


def test_a_missing_library_fails_instead_of_done(world):
    out = world["tmp"] / "evidence" / "missing"
    r = run(world, world["first"], out, STUB_NO_SELECT="1")
    assert r.returncode == 1 and "lacks mojolearn_select" in r.stderr
    assert (out / "status").read_text().startswith("FAILED: ") and not (out / "macos-libs.txt").exists()


def test_a_failed_build_stops_with_its_rc(world):
    out = world["tmp"] / "evidence" / "fail"
    r = run(world, world["first"], out, STUB_FAIL="host identical")
    assert r.returncode == 1 and "host identical rc=1" in r.stderr
    assert "mojolearn_core: units: not counted" in (out / "builds.txt").read_text()
    assert (out / "status").read_text().startswith("FAILED: host identical rc=1")


@pytest.mark.parametrize("out", ["/tmp/apple-build-test-out", "/private/tmp/apple-build-test-out"])
def test_an_out_dir_under_tmp_is_refused(world, out):
    r = run(world, world["first"], out)
    assert r.returncode == 2 and "is under /tmp: it is wiped on reboot" in r.stderr


def test_refusals_name_their_reason(world):
    r = run(world, "0" * 40, world["tmp"] / "o1")
    assert r.returncode == 2 and "no commit %s" % ("0" * 40) in r.stderr
    foreign = world["tmp"] / "someone-elses-tree"
    foreign.mkdir()
    r = run(world, world["first"], world["tmp"] / "o2", APPLE_RELEASE_TREE=str(foreign))
    assert r.returncode == 2 and "is not this tool's tree" in r.stderr
    lock = Path(world["env"]["APPLE_RELEASE_LOCK"])
    lock.mkdir()
    (lock / "pid").write_text("%d\n" % os.getpid())          # a live holder
    r = run(world, world["first"], world["tmp"] / "o3")
    assert r.returncode == 3 and "one heavy job at a time" in r.stderr
    (lock / "pid").write_text("999999999\n")                  # a dead holder: taken over
    assert run(world, world["first"], world["tmp"] / "o4").returncode == 0
    r = subprocess.run(["bash", str(world["repo"] / "tools" / "ops" / "apple_release_build.sh"), world["first"]],
                       env=world["env"], capture_output=True, text=True)
    assert r.returncode == 2 and "usage:" in r.stderr


@pytest.mark.skipif(sys.platform != "darwin", reason="the start of the machine is read on macOS only")
def test_a_lock_a_crash_left_is_taken_over_and_never_one_a_build_holds(world):
    # lane w943a: the lock is older than any Mac now running, and its process number is a live process
    lock = Path(world["env"]["APPLE_RELEASE_LOCK"])

    def left(pid):
        lock.mkdir()
        (lock / "pid").write_text("%d\n" % pid)
        os.utime(lock, (1000, 1000))
    other = subprocess.Popen(["sleep", "120"])
    owner = subprocess.Popen(["sh", "-c", "sleep 120; :", "tools/ops/apple_release_build.sh"])
    try:
        left(owner.pid)                       # the clock was set while a build runs: it still holds the lock
        r = run(world, world["first"], world["tmp"] / "held")
        assert r.returncode == 3 and "one heavy job at a time" in r.stderr and lock.exists()
        shutil.rmtree(lock)
        left(other.pid)                       # another program has the crashed build's number
        r = run(world, world["first"], world["tmp"] / "taken")
        assert r.returncode == 0 and "is another program now): taken over" in r.stdout
    finally:
        for p in (other, owner):
            p.kill()
            p.wait()


def test_off_macos_it_refuses_without_the_test_switch(world):
    if sys.platform == "darwin":
        pytest.skip("this Mac is macOS")
    env = dict(world["env"])
    env.pop("APPLE_RELEASE_BUILD_ANY_OS")
    r = subprocess.run(["bash", str(world["repo"] / "tools" / "ops" / "apple_release_build.sh"), world["first"],
                        str(world["tmp"] / "o")], env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "no Apple machine is ever rented" in r.stderr
