#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start .github/workflows/verify-smoke.yml on the RELEASE's packed core wheel. (2026-12-14: adapter-tests.yml, every
language adapter's end-to-end suite over the uploaded C library, is deleted with its archive upload: each language
adapter's test is its forms test over the stub library, tools/ops/adapter_forms.sh.)

    dispatch(wheel_dir, commit=<frozen sha>, release=<version>)   tools/release_capi.py build-linux, and nothing else
    smoke_verdict(release, commit, token, repo)                    tools/release_capi.py audit: that run's verdict
    python3 tools/ops/verify_smoke_dispatch.py --workflow fast-trial --wheel-dir ... [--families 0xfffffff]
        [--exact-families MASK] [--shards N]     (the per-estimator fast trial, .github/workflows/fast-trial.yml)
    python3 tools/ops/verify_smoke_dispatch.py --workflow cpu-coverage --wheel-dir ... [--shards 4]
        (the CPU coverage smoke of every public class: fast-trial.yml with mode=coverage)

RELEASE-ONLY (lane w13-ci, 2026-12-12; Andrew: "yes retire if that is what you think is best"): verify-smoke.yml
runs once per release, on its frozen sha, dispatched by the release tool's build-linux step
(tools/release_capi.py Release.dispatch_release_workflows); every per-change check is the box's `affected` tier. So
dispatch() refuses without a release version and a full 40-hex commit, and the command line no longer dispatches them
(before, every measurement build and any hand call did). The fast trial and the CPU coverage smoke are unchanged.

The wheels are packed off GitHub (tools/release_capi.py build-linux on the CPU box), so the core wheel goes to R2
(credentials stay on this Mac) and the workflow gets a presigned GET, its name and its sha256. --ref is the pushed
branch whose workflow file and smoke script run (default: this checkout's branch); the source tested is the release's
commit. Prints `VERIFY-SMOKE dispatched ...` with the token its run-name carries. THE RELEASE STOPS ON IT (lane w483:
it had reported only, and its red was passed over): tools/release_capi.py's audit step reads that one run by the token
(smoke_verdict) and is owed while it runs and failed, naming the smoke's failed steps, when it is red; nothing reruns it.
(lane verify-in-core, 2026-12-08: the census skip rule and --census / --no-census went with the frames census,
tools/ops/python_frames_census.py, which ran the old package's verify fixtures.)

THE BUILD'S C LIBRARY (lane verify-in-core round 3, sub-lane S3): the smoke's core verify runs on the INSTALLED wheel's
library, so the wheel's library is checked here before anything is uploaded (core_lib_members). Where
it comes from: the measurement build's core wheel itself (tools/release_capi.py candidate packs
it on the CPU box, tools/ops/capi_release_build_job.sh -> tools/ops/capi_wheel.py pack): its mojolearn/lib/ holds
libmojolearn_core.so exactly as built, with its runtime closure (libKGENCompilerRTShared, libAsyncRTMojoBindings, the
archive codecs) and RUNPATH $ORIGIN, so the directory loads as it is. --core-lib-dir DIR takes them from a directory
instead (tools/ops/capi_build.sh's build/capi with the runtime libraries copied beside it). A wheel or directory with no
libmojolearn_core.so or no runtime library is REFUSED IN WORDS before anything is uploaded or dispatched: a run whose
core-verify step must be red is never started. The wheel dir is either layout: the C library's measurement build
(~/mojolearn-evidence/measurement-builds/<c12>/<c12>/dist/linux, commit from capi-state.json) or the old candidate's
<work dir>/<commit12>/linux/final (commit from candidate.json).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
# the wheel layout's one source: where the libraries sit in the wheel, the core library names, the runtime roots
from capi_wheel import LIBDIR, LIB_RE, RUNTIME_ROOTS, UNIT_RE  # noqa: E402

#: the CPU column's library (the Linux runner's smoke loads it; capi_build.sh's host name)
CORE_LIB = "libmojolearn_core.so"
WORKFLOW = "verify-smoke.yml"
FAST_TRIAL_WORKFLOW = "fast-trial.yml"
#: the CPU coverage smoke's matrix runners: about 250 public classes, one process each, on 4-core runners
COVERAGE_SHARDS = 4


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def core_wheel(wheel_dir):
    found = sorted(Path(wheel_dir).glob("mojolearn_core-*.whl"))
    if len(found) != 1:
        raise SystemExit(f"verify smoke: expected one mojolearn_core-*.whl in {wheel_dir}, found {len(found)}")
    return found[0]


def current_branch():
    return subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def source_commit(wheel_dir):
    """The wheel's source commit: candidate.json beside the wheels (the old candidate's linux/final), else the
    `commit` of the C library's measurement build (capi-state.json, two levels above <c12>/dist/linux)."""
    wheel_dir = Path(wheel_dir)
    cand = wheel_dir / "candidate.json"
    if cand.is_file():
        return json.loads(cand.read_text())["source_commit"]
    for up in list(wheel_dir.parents)[:3]:
        state = up / "capi-state.json"
        if state.is_file() and json.loads(state.read_text()).get("commit"):
            return json.loads(state.read_text())["commit"]
    raise SystemExit(f"verify smoke: no candidate.json in {wheel_dir} and no capi-state.json above it: pass --commit")


def _shared_library(name):
    """A shared library's file name (lib*.so, lib*.so.N...)."""
    return name.startswith("lib") and (name.endswith(".so") or ".so." in name)


def core_lib_members(wheel=None, lib_dir=None):
    """{file name: bytes} of the CPU column's library and its runtime libraries: the core wheel's mojolearn/lib/ (every
    shared library there: the core or the split front with its family units, its runtime closure, the library choice),
    or DIR's shared libraries without the GPU columns' (libmojolearn_core_<target>_<mode> and their units). Refused in
    words when the core library or a runtime root is missing: the installed smoke's core verify would be red."""
    found = {}
    if lib_dir:
        where = Path(lib_dir)
        if not where.is_dir():
            raise SystemExit(f"verify smoke: --core-lib-dir {where} is not a directory")
        for p in sorted(where.iterdir()):
            lm, um = LIB_RE.match(p.name), UNIT_RE.match(p.name)
            # (lane reuse-probe: a GPU column's family units, libmojolearn_unit_<unit>_<target>_<mode>.so, are left out
            # like its front; the CPU column's units, libmojolearn_unit_<unit>.so, go with their front)
            gpu = bool(lm and lm.group(1)) or bool(um and um.group(2) != ".so")
            if p.is_file() and _shared_library(p.name) and not gpu:
                found[p.name] = p.read_bytes()
        where = str(where)
    else:
        prefix = LIBDIR + "/"
        with zipfile.ZipFile(wheel) as z:
            for info in z.infolist():
                name = info.filename[len(prefix):] if info.filename.startswith(prefix) else ""
                if name and "/" not in name and _shared_library(name):
                    found[name] = z.read(info)
        where = f"{Path(wheel).name}:{prefix}"
    if CORE_LIB not in found:
        raise SystemExit(f"verify smoke: {where} holds no {CORE_LIB} (the build's CPU column): the installed smoke's "
                         "core-verify step would be red, so nothing is dispatched. Build the C library "
                         "(tools/release_capi.py candidate packs it into the core wheel) or pass --core-lib-dir")
    missing = [r for r in RUNTIME_ROOTS if r + ".so" not in found]
    if missing:
        raise SystemExit(f"verify smoke: {where} holds {CORE_LIB} but not its Mojo runtime ({', '.join(missing)}.so): "
                         "the core library would not load on the runner, so nothing is dispatched")
    return found


def upload_file(path, key, days):
    """PUT a file to R2 at KEY (credentials stay on this Mac); returns a presigned GET valid for DAYS. The one
    upload path of every workflow that tests a packed measurement build (verify-smoke.yml, fast-trial.yml): the
    wheel and the C library archive."""
    sys.path.insert(0, str(ROOT / "tools"))
    import bincache
    import box_persist
    creds = box_persist.load_creds()
    status = bincache.http_put(bincache.presign("PUT", key, 3600, creds), str(path))
    if status not in (200, 201):
        raise SystemExit(f"verify smoke: R2 upload of {Path(path).name} failed (HTTP {status})")
    return bincache.presign("GET", key, int(days * 86400), creds)


#: the wheel's upload (fast-trial.yml's dispatch calls it by this name)
upload_wheel = upload_file


def fast_trial_argv(ref, commit, wheel_name, url, digest, token, families, exact="", shards=1, tests_from="source",
                    mode="trial"):
    """The `gh workflow run fast-trial.yml` command (inputs as verify-smoke.yml's, plus the trial's). `mode` is sent
    only when it is not the default, so a --ref whose workflow predates the input still takes a trial."""
    return (["gh", "workflow", "run", FAST_TRIAL_WORKFLOW, "--ref", ref, "-f", f"ref={commit}",
             "-f", f"wheel_url={url}", "-f", f"wheel_name={wheel_name}", "-f", f"wheel_sha256={digest}",
             "-f", f"families={families}", "-f", f"exact_families={exact}", "-f", f"shards={int(shards)}",
             "-f", f"tests_from={tests_from}", "-f", f"token={token}"]
            + ([] if mode == "trial" else ["-f", f"mode={mode}"]))


def dispatch_fast_trial(wheel_dir, ref="", commit="", families="0xfffffff", exact="", shards=1, dry=False, days=2,
                        tests_from="source", mode="trial"):
    """Dispatch .github/workflows/fast-trial.yml on the core wheel (same upload and key as the smoke). mode="coverage"
    is the CPU coverage smoke (every public class and method, identical; artifact cpu-coverage-<commit>)."""
    label = "CPU-COVERAGE" if mode == "coverage" else "FAST-TRIAL"
    run_label = "cpu-coverage" if mode == "coverage" else "fast-trial"
    wheel = core_wheel(wheel_dir)
    if not commit:
        commit = source_commit(wheel_dir)
    ref = ref or current_branch()
    digest = sha256(wheel)
    token = hashlib.sha256(f"{run_label} {commit} {time.time()}".encode()).hexdigest()[:12]
    key = f"verify-smoke/{commit[:12]}/{wheel.name}"
    if dry:
        print(f"{label} would upload " + wheel.name + " to R2 " + key + " and run: "
              + " ".join(fast_trial_argv(ref, commit, wheel.name, "<presigned>", digest, token, families, exact,
                                         shards, tests_from, mode)))
        return token
    url = upload_wheel(wheel, key, days)
    p = subprocess.run(fast_trial_argv(ref, commit, wheel.name, url, digest, token, families, exact, shards,
                                       tests_from, mode),
                       cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{run_label}: gh workflow run failed: {(p.stderr or p.stdout).strip()[-400:]}")
    print(f"{label} dispatched {FAST_TRIAL_WORKFLOW} (mode {mode}) on --ref {ref} for {commit[:12]} ({wheel.name}) "
          f"families {families} exact {exact or '-'} shards {shards}; run-name '{run_label} {commit} {families} {exact} "
          f"{token}'; artifact {run_label}-{commit}; find it: gh run list --workflow {FAST_TRIAL_WORKFLOW} -L 5")
    return token


def verify_smoke_argv(ref, commit, release, wheel_name, url, digest, token, python=None):
    """The `gh workflow run verify-smoke.yml` command: the release sha and version, the wheel. (lane reuse-probe,
    2026-12-11: the C library archive's inputs core_lib_url / core_lib_sha256 are gone from the workflow: its core
    verify runs on the INSTALLED wheel's library.)"""
    argv = ["gh", "workflow", "run", WORKFLOW, "--ref", ref, "-f", f"ref={commit}", "-f", f"release={release}",
            "-f", f"wheel_url={url}", "-f", f"wheel_name={wheel_name}", "-f", f"wheel_sha256={digest}",
            "-f", f"token={token}"]
    if python:   # the workflow's own input (default: the release CPU column's)
        argv += ["-f", f"python={python}"]
    return argv


#: a release version (tools/release_capi.py VERSION_RE) and a full commit: the two release-only workflows refuse others
RELEASE_RE = re.compile(r"^\d+\.\d+\.\d+((a|b|rc)\d+)?$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def release_inputs(commit, release):
    """Refuse in words, before anything is uploaded, a dispatch that is not a release's: no version, or a commit that is
    not a full sha (the module note RELEASE-ONLY)."""
    if not RELEASE_RE.match(release or ""):
        raise SystemExit(f"verify smoke: verify-smoke.yml is release-only: dispatch() needs the "
                         f"release version (got {release!r}); tools/release_capi.py build-linux dispatches it")
    if not COMMIT_RE.match(commit or ""):
        raise SystemExit(f"verify smoke: the release's frozen commit must be a full 40-hex sha (got {commit!r})")


def dispatch(wheel_dir, ref="", commit="", dry=False, days=2, python=None, core_lib_dir=None, release=""):
    """Upload the core wheel (refused in words when its C library is missing: the module note), dispatch the verify
    smoke; returns the token its run-name carries. Release-only: `release` (the version) and `commit` (the frozen sha)
    are required (release_inputs). (2026-12-14: the C library archive and the dispatch of adapter-tests.yml are
    deleted with that workflow: each language adapter's test is its forms test over the stub library,
    tools/ops/adapter_forms.sh, and the cases are replayed over the library by the C program and the Mojo adapter on
    the CPU box.)"""
    release_inputs(commit, release)
    wheel = core_wheel(wheel_dir)
    ref = ref or current_branch()
    # the library first: a refusal here dispatches nothing and uploads nothing
    members = core_lib_members(wheel=None if core_lib_dir else wheel, lib_dir=core_lib_dir)
    token = hashlib.sha256(f"{commit} {time.time()}".encode()).hexdigest()[:12]
    key = f"verify-smoke/{commit[:12]}/{wheel.name}"
    digest = sha256(wheel)
    libs = ", ".join(sorted(members))
    if dry:
        print(f"VERIFY-SMOKE would upload {wheel.name} to R2 {key} and run: "
              + " ".join(verify_smoke_argv(ref, commit, release, wheel.name, "<presigned>", digest, token, python)))
        return token
    url = upload_file(wheel, key, days)
    p = subprocess.run(verify_smoke_argv(ref, commit, release, wheel.name, url, digest, token, python),
                       cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"verify smoke: gh workflow run failed: {(p.stderr or p.stdout).strip()[-400:]}")
    print(f"VERIFY-SMOKE dispatched {WORKFLOW} on --ref {ref} for release {release} {commit[:12]} ({wheel.name}; its C "
          f"library: {libs}); run-name '{run_name(release, commit, token)}'; find it: gh run list "
          f"--workflow {WORKFLOW} -L 5")
    return token


def run_name(release, commit, token):
    """The run-name of the dispatched run (.github/workflows/verify-smoke.yml `run-name`): how the release finds it."""
    return f"verify-smoke {release} {commit} {token}"


#: the smoke's verdict line (tools/ops/wheel_verify_smoke.sh writes it to SUMMARY.txt; the workflow's smoke step
#: prints it, so a red run's failed-step log names the smoke's own failed steps)
OVERALL_RE = re.compile(r"overall rc=(\d+)(?: failed:([^\r\n]*))?")
#: the runs searched for the token (newest first; the release reads its run within days of the dispatch)
RUNS_SEARCHED = 200


def _gh(argv):
    """stdout of one `gh` command, or SystemExit naming it."""
    p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"verify smoke: {' '.join(argv[:4])} failed: {(p.stderr or p.stdout).strip()[-400:]}")
    return p.stdout


def smoke_verdict(release, commit, token, repo, gh=_gh):
    """THE RELEASE'S GATE ON THE SMOKE (lane w483; tools/release_capi.py step audit): the ONE dispatched run of the
    frozen commit, found by its run-name token, read and never rerun. Returns (state, line): "green" (concluded
    success), "running" (not completed yet), "missing" (no run carries the name) or "red" (any other conclusion; the
    line names the run's failed GitHub steps and, from their log, the smoke's own failed steps: SUMMARY.txt's
    `overall rc=1 failed: ...`). `gh` (argv -> stdout) is the one seam the tests replace."""
    title = run_name(release, commit, token)
    runs = json.loads(gh(["gh", "run", "list", "--repo", repo, "--workflow", WORKFLOW, "--limit", str(RUNS_SEARCHED),
                          "--json", "databaseId,displayTitle,status,conclusion,url,attempt"]) or "[]")
    mine = [r for r in runs if r.get("displayTitle") == title]
    if not mine:
        return "missing", f"no {WORKFLOW} run is named '{title}' (of the last {RUNS_SEARCHED})"
    if len(mine) > 1:
        return "red", (f"{len(mine)} {WORKFLOW} runs are named '{title}' (runs "
                       + ", ".join(str(r.get("databaseId")) for r in mine) + "): the release dispatches one; a second "
                       "under the same token was dispatched by hand, and the release cannot tell which one judges")
    run = mine[0]
    where = f"{WORKFLOW} run {run.get('databaseId')} ({run.get('url', '')})"
    if run.get("status") != "completed":
        # queued, waiting, requested, pending, in_progress: no verdict yet (a rerun attempt in flight reads so too)
        return "running", f"{where} is {run.get('status')}"
    if run.get("conclusion") == "success":
        # (audit w483a) a RERUN under the same token (GitHub's "Re-run jobs": the same run, a later attempt) is read
        # as the run's latest attempt, so a red smoke rerun to green would pass. A red is never made green by
        # running the same code again (AGENTS.md part 4): any earlier attempt that concluded red keeps it red. An
        # earlier attempt that was cancelled gave no verdict and does not count.
        attempt = int(run.get("attempt") or 1)
        earlier = []
        for k in range(1, attempt):
            seen = json.loads(gh(["gh", "run", "view", str(run["databaseId"]), "--repo", repo, "--attempt", str(k),
                                  "--json", "conclusion"]) or "{}")
            if seen.get("conclusion") not in ("success", "cancelled"):
                earlier.append(f"attempt {k} concluded {seen.get('conclusion') or 'nothing'}")
        if earlier:
            return "red", (f"{where} concluded success only on its rerun attempt {attempt}: " + "; ".join(earlier)
                           + " (a red smoke is not made green by rerunning the same commit; the fix is a new freeze)")
        return "green", f"{where} concluded success" + (f" (attempt {attempt})" if attempt > 1 else "")
    view = json.loads(gh(["gh", "run", "view", str(run["databaseId"]), "--repo", repo, "--json", "jobs"]) or "{}")
    failed = [f"{j.get('name')}: {s.get('name')}" for j in view.get("jobs") or []
              for s in j.get("steps") or [] if s.get("conclusion") == "failure"]
    try:
        log = gh(["gh", "run", "view", str(run["databaseId"]), "--repo", repo, "--log-failed"])
    except SystemExit as e:   # (a run's logs expire; its steps above still name what failed)
        log = ""
        failed.append(f"(its failed-step log could not be read: {e})")
    smoke = [m.group(2).strip() for m in OVERALL_RE.finditer(log) if m.group(1) != "0" and m.group(2)]
    return "red", (f"{where} concluded {run.get('conclusion')}; failed steps: {'; '.join(failed) or 'none named'}"
                   + (f"; the smoke's failed steps: {smoke[-1]}" if smoke else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wheel-dir", required=True, help="the measurement build's Linux wheels: <c12>/dist/linux of "
                    "tools/release_capi.py candidate (or the old candidate's <commit12>/linux/final)")
    ap.add_argument("--ref", default="", help="pushed branch holding the workflow (default: this checkout's branch)")
    ap.add_argument("--commit", default="", help="the wheel's source commit (default: candidate.json)")
    ap.add_argument("--dry-run", action="store_true")
    # (verify-smoke, the default before, its --python and --core-lib-dir: the two release-only workflows are dispatched
    # by tools/release_capi.py build-linux alone, the module note RELEASE-ONLY; lane w13-ci, 2026-12-12)
    ap.add_argument("--workflow", choices=("fast-trial", "cpu-coverage"), required=True,
                    help="fast-trial: the per-estimator fast trial (.github/workflows/fast-trial.yml) on the wheel; "
                         "cpu-coverage: the CPU coverage smoke of every public class (fast-trial.yml mode=coverage)")
    ap.add_argument("--families", default="0xfffffff", help="fast-trial: trial mask of door families")
    ap.add_argument("--exact-families", default="", help="fast-trial: a second trial with exactly this set")
    ap.add_argument("--shards", type=int, default=None,
                    help="fast-trial / cpu-coverage: matrix runners (default 1 for the trial, COVERAGE_SHARDS for coverage)")
    ap.add_argument("--tests-from", choices=("source", "tooling"), default="source",
                    help="fast-trial: run the wheel commit's test file (source) or --ref's copy (tooling)")
    a = ap.parse_args(argv)
    if a.workflow == "fast-trial":
        dispatch_fast_trial(a.wheel_dir, a.ref, a.commit, a.families, a.exact_families, a.shards or 1, a.dry_run,
                            tests_from=a.tests_from)
        return 0
    dispatch_fast_trial(a.wheel_dir, a.ref, a.commit, shards=a.shards or COVERAGE_SHARDS, dry=a.dry_run,
                        mode="coverage")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
