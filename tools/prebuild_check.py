#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""PRE-BUILD CHECKS: the minutes-long checks a measurement build runs before it dispatches its 45-minute GitHub build.

    python3 tools/prebuild_check.py --commit <sha> [--only audits] [--work DIR]

the old graph's `tools/release.py candidate` ran it first and refused to dispatch the build when it failed (`--no-prebuild-check`
skipped it; `pixi run release candidate` does not run it: run it by hand). Builds were lost on 2026-11-15 to defects these catch:
  audits      (The old Python package's pack audits, the staged wheel's NumPy / platform-math / payload refusals of
              bindings/linux/pack_wheel.py, bindings/portable_math/wheel.py and tools/wheel_api_audit.py, left with that
              package, old-python-core r3, 2026-12-08; held at 59f6732427.)
              The commit's tools/mojo_lastuse_audit.py and tools/identity_math_lint.py (raw stdlib math where
              IDENTICAL must call the exact seams) over every .mojo blob of the commit (a local freed at its
              last named use while an untracked address still reads it; tools/mojo_lastuse_allow.txt). Seconds.
              Then the commit's tools/metal_float64_lint.py (Float64 in code a device kernel reaches: Metal has none;
              tools/metal_float64_lint_allow.txt). Seconds.
              Then the commit's tools/host_launch_audit.py (HOSTGUARD: a device launch the host column compiles,
              outside a comptime branch that excludes it; tools/host_launch_allow.txt) and tools/f32_cancel_lint.py
              (CANCEL32: a float32 difference of two large quantities of one transform, closed form or pair of
              running sums; tools/f32_cancel_allow.txt). Seconds.
              (CLASSREAD, tools/class_value_read_audit.py, and NATIVECALL, tools/native_caller_audit.py, audited the old
              package's Python doors; both tools were deleted with that subject by lane old-python-tools and their
              calls here by lane old-python-release, 2026-12-08; both are at 78147d0095. PUBLISH,
              tools/entry_publish_audit.py, ADDRLAST, tools/admitted_addr_audit.py, and GILREGION,
              tools/gil_region_check.py, audited the old package's binding images and doors; deleted with them,
              old-python-core r3, held at 59f6732427.)
              Then the commit's tools/python_free_dirs.sh over the commit (no Mojo kernel, RUN module or non-boundary
              binding imports Python), as the pre-push hook runs it, so a commit pushed past the hook cannot build.
              Then the commit's tools/block_tables_check.py over the commit's blobs (every table that lists
              Sequential layer codes or names agrees for every code; lane layer-tables). Seconds.
              Then the commit's tools/sabotage_patches_apply_check.py (every */sabotage/*.patch applies to the commit
              with git apply --check, no fuzz, and is named by an arm of the coverage_sabotage.tsv table or a .checks line; the
              experiments/removed/ permanent record excluded; lane patch-recut).
              Seconds.
  host-parse  REMOVED 2026-11-26 (lane build-reuse-1). It dispatched native-checks.yml suite=host-parse (every
              release host group and, from 2026-11-18, every identical device group with the sm_89 flags, parsed with
              --emit llvm --no-optimization) and the candidate WAITED for it before dispatching the build: 1341 s of
              the 0.8.67.dev0+acdf0ad30312 build (2026-11-26), and 23 more free runners the legs then queued behind.
              The legs compile those very groups (the same tools/merged_bindings.py plan, the same host and sm_89
              flags, optimised), so a group that does not parse fails its shard job, which names it; a commit with no
              earlier compile is checked by that compile. A group placed from the binding cache is one whose key (its
              closure, toolchain, flags and target) an earlier green compile produced. `--only host-parse` is refused.
              (native-checks.yml, which kept suite=host-parse, is retired too: lane w13-ci, 2026-12-12.)
  probe       REMOVED 2026-12-08 (old-python-core r3): it re-packed an earlier old-package core wheel with the
              commit's Python files and smoked it; the old package is gone. `--only probe` is refused.

The parts run in their own processes, each with its own log under the work dir (default
<candidate work dir>/prebuild when the old graph ran it, else ~/mojolearn-evidence/release-candidates/prebuild/<sha12>),
and each prints one line: `PREBUILD <part> PASS|FAIL (<s>s) log <path>`. The exit status is non-zero when any part
failed. A pass is recorded in <work>/PASS.json, which a resumed candidate reuses for the same sha and parts.
"""
import argparse
import concurrent.futures
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = Path(os.environ.get("MOJOLEARN_EVIDENCE_ROOT", os.path.expanduser("~/mojolearn-evidence")))
PARTS = ("audits",)
#: parts that no longer exist, with the reason a refusal names
REMOVED_PARTS = {"host-parse": "removed 2026-11-26: the build's legs compile every host and device group it parsed "
                               "(tools/prebuild_check.py docstring)",
                 "probe": "removed 2026-12-08 (old-python-core r3): it re-packed an old Python package wheel, which "
                          "is gone"}
#: the parts of the source tree the audits read: the commit's own audit tools (each reads the commit's blobs itself)
EXPORT_PATHS = ("tools",)


def sh(*args, cwd=ROOT, check=True, **kw):
    p = subprocess.run(list(args), cwd=str(cwd), capture_output=True, text=True, **kw)
    if check and p.returncode != 0:
        raise SystemExit(f"prebuild: {' '.join(map(str, args[:4]))} failed: {(p.stderr or p.stdout).strip()[-400:]}")
    return p.stdout.strip()


# ------------------------------------------------------------------ the commit's tree and its wheel entries
def export_tree(commit, dest, repo=ROOT):
    """The paths the audits read, exported from COMMIT into DEST (git archive; no worktree, no checkout): EXPORT_PATHS."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    def extract(paths):
        listed = [p for p in paths if sh("git", "ls-tree", "--name-only", commit, "--", p, cwd=repo, check=False)]
        if not listed:
            return
        data = subprocess.run(["git", "archive", "--format=tar", commit, "--", *listed], cwd=str(repo),
                              capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(dest, filter="data")

    extract(EXPORT_PATHS)
    return dest


def run_audits(tree, commit, workdir, git_root=ROOT):
    """The `audits` part (in its own process). Returns the exit code; prints each audit's lines."""
    lastuse = lastuse_audit(tree, commit, git_root)
    pyfree = python_free_audit(tree, commit, git_root)
    mathlint = math_lint_audit(tree, commit, git_root)
    f64lint = metal_float64_audit(tree, commit, git_root)
    hostguard = _child_tool(tree, commit, git_root, "tools/host_launch_audit.py", "HOSTGUARD")
    cancel32 = _child_tool(tree, commit, git_root, "tools/f32_cancel_lint.py", "CANCEL32")
    tables = block_tables_audit(tree, commit, git_root)
    sabpatch = sabotage_patches_audit(tree, commit, git_root)
    return 1 if (lastuse or pyfree or mathlint or f64lint or hostguard or cancel32 or tables or sabpatch) else 0


def _child_tool(tree, commit, git_root, rel, tag):
    """The COMMIT's REL (an audit taking --commit/--root and printing its TAG lines) in a child process: it splits its
    files across a process pool. Returns its exit code (0 when the commit predates the tool).
    HOSTGUARD (lane scanners, 2026-12-04): the mamba host rounds 2-3 and the bayes/survival checks put a GPU launch
    in the host column behind a runtime `if` or an early `return`. CANCEL32 (same lane): the astro ECEF difference
    and the mcrisk in-the-money price lost their digits in float32. PUBLISH (lane PYFIX-E, 2026-12-05): two host
    images published the GaussianMixture member table and the process that loaded both aborted."""
    tool = Path(tree) / rel
    if not tool.is_file():
        print(f"{tag} SKIP {commit[:12]} has no {rel}")
        return 0
    return subprocess.call([sys.executable, str(tool), "--commit", commit, "--root", str(git_root)])


def sabotage_patches_audit(tree, commit, git_root=ROOT):
    """The COMMIT's tools/sabotage_patches_apply_check.py (lane patch-recut, 2026-11-23: 89 of 503 sabotage patches no
    longer applied cleanly, so their arms could not show their verify lanes fail): every */sabotage/*.patch applies to
    the commit's tree, no fuzz; the experiments/removed/ permanent record is excluded. Prints its SABPATCH lines;
    returns its exit code (0 when the commit predates the check)."""
    tool = Path(tree) / "tools/sabotage_patches_apply_check.py"
    if not tool.is_file():
        print(f"SABPATCH SKIP {commit[:12]} has no tools/sabotage_patches_apply_check.py")
        return 0
    p = subprocess.run([sys.executable, str(tool), "--commit", commit, "--root", str(git_root)],
                       capture_output=True, text=True)
    lines = (p.stdout + p.stderr).splitlines()
    for line in lines[:80]:
        print(line if line.startswith("SABPATCH") else f"SABPATCH {line}")
    if len(lines) > 80:
        print(f"SABPATCH ... {len(lines) - 80} more lines; last: {lines[-1]}")
    return p.returncode


def block_tables_audit(tree, commit, git_root=ROOT):
    """The COMMIT's tools/block_tables_check.py over the commit's blobs (lane layer-tables, 2026-11-23: a literal code
    list in load_state_dict left out layer codes 42 to 46): every table that lists Sequential layer codes or names
    agrees for every code. Prints its DISAGREE lines and one BLOCKTABLES line; returns its exit code (0 when the
    commit predates the check)."""
    tool = Path(tree) / "tools/block_tables_check.py"
    if not tool.is_file():
        print(f"BLOCKTABLES SKIP {commit[:12]} has no tools/block_tables_check.py")
        return 0
    p = subprocess.run([sys.executable, str(tool), "--tree", commit, "--root", str(git_root)],
                       capture_output=True, text=True)
    lines = (p.stdout + p.stderr).splitlines()
    for line in [l for l in lines if l.startswith("DISAGREE")][:60]:
        print(f"BLOCKTABLES {line}")
    print(f"BLOCKTABLES {'PASS' if p.returncode == 0 else 'FAIL'} tools/block_tables_check.py {commit[:12]} "
          f"rc={p.returncode} {lines[-1] if lines else ''}")
    return p.returncode


def math_lint_audit(tree, commit, git_root=ROOT):
    """The COMMIT's tools/identity_math_lint.py over the commit's .mojo blobs (fb13-identity-audit, 2026-11-17): raw
    stdlib math where IDENTICAL must call the checks/numerics.mojo seams, before any compile. Prints its MATHLINT
    lines; returns its exit code (0 when the commit predates the lint)."""
    tool = Path(tree) / "tools/identity_math_lint.py"
    if not tool.is_file():
        print(f"MATHLINT SKIP {commit[:12]} has no tools/identity_math_lint.py")
        return 0
    # a child process: the lint splits its files across a process pool
    return subprocess.call([sys.executable, str(tool), "--commit", commit, "--root", str(git_root)])


def metal_float64_audit(tree, commit, git_root=ROOT):
    """The COMMIT's tools/metal_float64_lint.py over the commit's .mojo blobs (lane mac-speed-1, 2026-11-27): Float64
    in code a device kernel reaches, which Metal cannot compile (0.9.0's Apple build died at the release on
    autograd/nn_conv_ops.mojo up_candidates). Prints its F64LINT lines; returns its exit code (0 when the commit
    predates the lint)."""
    tool = Path(tree) / "tools/metal_float64_lint.py"
    if not tool.is_file():
        print(f"F64LINT SKIP {commit[:12]} has no tools/metal_float64_lint.py")
        return 0
    # a child process: the lint splits its files across a process pool
    return subprocess.call([sys.executable, str(tool), "--commit", commit, "--root", str(git_root)])


def python_free_audit(tree, commit, git_root=ROOT):
    """The COMMIT's tools/python_free_dirs.sh over the commit's tree (fb4-census, 2026-11-17): the no-Python-import
    check for Mojo files the pre-push hook runs, here too, so a commit that bypassed the hook cannot build. Prints one
    PYFREE line (the refused files when it fails); returns its exit code (0 when the commit predates the script)."""
    tool = Path(tree) / "tools/python_free_dirs.sh"
    if not tool.is_file():
        print(f"PYFREE SKIP {commit[:12]} has no tools/python_free_dirs.sh")
        return 0
    p = subprocess.run(["bash", str(tool), commit], cwd=git_root, capture_output=True, text=True)
    for line in (p.stdout + p.stderr).splitlines()[:60]:
        print(f"PYFREE {line}")
    print(f"PYFREE {'PASS' if p.returncode == 0 else 'FAIL'} tools/python_free_dirs.sh {commit[:12]} rc={p.returncode}")
    return p.returncode




def lastuse_audit(tree, commit, git_root=ROOT):
    """The COMMIT's tools/mojo_lastuse_audit.py over the commit's .mojo blobs (2026-11-16: a list freed at its last
    named use while an untracked address still read it crashed four test files and five native check suites).
    Prints its LASTUSE lines; returns its exit code (0 when the commit predates the audit)."""
    tool = Path(tree) / "tools/mojo_lastuse_audit.py"
    if not tool.is_file():
        print(f"LASTUSE SKIP {commit[:12]} has no tools/mojo_lastuse_audit.py")
        return 0
    # a child process: the audit splits its files across a process pool, whose workers import it by path
    return subprocess.call([sys.executable, str(tool), "--commit", commit, "--root", str(git_root)])


# ------------------------------------------------------------------ driver
def resolve_commit(commit):
    full = sh("git", "rev-parse", "--verify", f"{commit}^{{commit}}", check=False)
    if not re.fullmatch(r"[0-9a-f]{40}", full):
        raise SystemExit(f"prebuild: {commit} is not a commit here; git fetch origin first")
    return full


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", required=True, help="the commit to check (any spelling git resolves)")
    ap.add_argument("--only", default="", help=f"comma list of parts ({', '.join(PARTS)}); default audits")
    ap.add_argument("--work", default="", help="logs and staging (default "
                    "~/mojolearn-evidence/release-candidates/prebuild/<sha12>)")
    ap.add_argument("--reuse-pass", action="store_true", help="skip when <work>/PASS.json records these parts for "
                    "this sha (a resumed candidate)")
    # the child processes, one per part
    ap.add_argument("--part", default="", help=argparse.SUPPRESS)
    ap.add_argument("--tree", default="", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def child(a):
    work = Path(a.work)
    if a.part == "audits":
        return run_audits(a.tree, a.commit, work)
    raise SystemExit(f"prebuild: unknown part {a.part}")


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else list(argv))
    if a.part:
        return child(a)
    commit = resolve_commit(a.commit)
    parts = [p for p in (a.only or "audits").split(",") if p]
    gone = [f"{p}: {REMOVED_PARTS[p]}" for p in parts if p in REMOVED_PARTS]
    if gone:
        raise SystemExit("prebuild: " + "; ".join(gone))
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        raise SystemExit(f"prebuild: unknown part(s) {unknown}; the parts are {', '.join(PARTS)}")
    work = Path(a.work).expanduser() if a.work else EVIDENCE / "release-candidates" / "prebuild" / commit[:12]
    work.mkdir(parents=True, exist_ok=True)
    passed = work / "PASS.json"
    if a.reuse_pass and passed.is_file():
        rec = json.loads(passed.read_text())
        if rec.get("commit") == commit and set(parts) <= set(rec.get("parts") or ()):
            print(f"PREBUILD reused {passed} ({', '.join(rec['parts'])} passed at {commit[:12]})")
            return 0
    passed.unlink(missing_ok=True)
    tree = work / "tree"
    if "audits" in parts:
        export_tree(commit, tree)
    print(f"# prebuild checks of {commit[:12]}: {', '.join(parts)}; logs in {work}", flush=True)

    def run(part):
        argv = [sys.executable, str(Path(__file__).resolve()), "--part", part, "--commit", commit,
                "--work", str(work), "--tree", str(tree)]
        log = work / f"{part}.log"
        t0 = time.monotonic()
        with open(log, "w") as fh:
            rc = subprocess.call(argv, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
        return part, rc, time.monotonic() - t0, log

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(parts)) as pool:
        for done in concurrent.futures.as_completed([pool.submit(run, p) for p in parts]):
            part, rc, seconds, log = done.result()
            if rc == 0:
                print(f"PREBUILD {part} PASS ({seconds:.0f}s) log {log}", flush=True)
                continue
            failed.append(part)
            print(f"PREBUILD {part} FAIL ({seconds:.0f}s, exit {rc}) log {log}", flush=True)
            for line in log.read_text(errors="replace").splitlines()[-12:]:
                print(f"    {line[:300]}", flush=True)
    if not failed:
        # the export is kept for a failure's diagnosis only
        shutil.rmtree(tree, ignore_errors=True)
        passed.write_text(json.dumps(dict(commit=commit, parts=parts, made=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                          time.gmtime())), indent=2))
    print(f"# PREBUILD {'PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
