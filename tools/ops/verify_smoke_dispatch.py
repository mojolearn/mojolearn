#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start .github/workflows/verify-smoke.yml on the RELEASE's packed core wheel (and, on the same uploaded C library,
.github/workflows/adapter-tests.yml: every language adapter's own tests, one per runner; lane cicd-eval).

    dispatch(wheel_dir, commit=<frozen sha>, release=<version>)   tools/release_capi.py build-linux, and nothing else
    python3 tools/ops/verify_smoke_dispatch.py --workflow fast-trial --wheel-dir ... [--families 0xfffffff]
        [--exact-families MASK] [--shards N]     (the per-estimator fast trial, .github/workflows/fast-trial.yml)
    python3 tools/ops/verify_smoke_dispatch.py --workflow cpu-coverage --wheel-dir ... [--shards 4]
        (the CPU coverage smoke of every public class: fast-trial.yml with mode=coverage)

RELEASE-ONLY (lane w13-ci, 2026-12-12; Andrew: "yes retire if that is what you think is best"): verify-smoke.yml and
adapter-tests.yml run once per release, on its frozen sha, dispatched by the release tool's build-linux step
(tools/release_capi.py Release.dispatch_release_workflows); every per-change check is the box's `affected` tier. So
dispatch() refuses without a release version and a full 40-hex commit, and the command line no longer dispatches them
(before, every measurement build and any hand call did). The fast trial and the CPU coverage smoke are unchanged.

The wheels are packed off GitHub (tools/release_capi.py build-linux on the CPU box), so the core wheel goes to R2
(credentials stay on this Mac) and the workflow gets a presigned GET, its name and its sha256. --ref is the pushed
branch whose workflow file and smoke script run (default: this checkout's branch); the source tested is the release's
commit. The smoke reports and gates nothing. Prints `VERIFY-SMOKE dispatched ...` with the token its run-name carries.
(lane verify-in-core, 2026-12-08: the census skip rule and --census / --no-census went with the frames census,
tools/ops/python_frames_census.py, which ran the old package's verify fixtures.)

THE BUILD'S C LIBRARY (lane verify-in-core round 3, sub-lane S3). adapter-tests.yml runs every language adapter's tests
over the build's CPU column, so the dispatch also uploads a .tar.gz of that library with its Mojo runtime libraries
(and, for the split library, its family units: every shared library of the core wheel's mojolearn/lib/), the same
presigned-R2 way as the wheel, and passes core_lib_url / core_lib_sha256 to that workflow. (lane reuse-probe,
2026-12-11: verify-smoke.yml no longer takes it: the smoke's core verify runs on the INSTALLED wheel's library.) Where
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
import concurrent.futures
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
# the wheel layout's one source: where the libraries sit in the wheel, the core library names, the runtime roots
from capi_wheel import LIBDIR, LIB_RE, RUNTIME_ROOTS, UNIT_RE  # noqa: E402

#: the CPU column's library (the Linux runner's smoke loads it; capi_build.sh's host name)
CORE_LIB = "libmojolearn_core.so"
#: the archive's one directory: adapter-tests.yml finds libmojolearn_core.so in it (verify-smoke.yml no longer takes
#: the archive: audit reuse-probe, 2026-12-11)
ARCHIVE_DIR = "core-lib"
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
    words when the core library or a runtime root is missing: the adapter tests would be red."""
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
                         "core-verify step and the adapter tests would be red, so nothing is dispatched. Build the C library "
                         "(tools/release_capi.py candidate packs it into the core wheel) or pass --core-lib-dir")
    missing = [r for r in RUNTIME_ROOTS if r + ".so" not in found]
    if missing:
        raise SystemExit(f"verify smoke: {where} holds {CORE_LIB} but not its Mojo runtime ({', '.join(missing)}.so): "
                         "the core library would not load on the runner, so nothing is dispatched")
    return found


def core_lib_archive(members, path):
    """Write `members` as a deterministic .tar.gz (sorted, mtime 0, owner 0, mode 0755, one directory ARCHIVE_DIR):
    the same library bytes give the same archive and the same sha256. Serial by nature: one archive stream."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(members):
            info = tarfile.TarInfo(f"{ARCHIVE_DIR}/{name}")
            info.size, info.mtime, info.mode = len(members[name]), 0, 0o755
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(members[name]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
        gz.write(raw.getvalue())
    return path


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
    verify runs on the INSTALLED wheel's library; the archive is still made and uploaded for adapter-tests.yml.)"""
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
        raise SystemExit(f"verify smoke: verify-smoke.yml and adapter-tests.yml are release-only: dispatch() needs the "
                         f"release version (got {release!r}); tools/release_capi.py build-linux dispatches them")
    if not COMMIT_RE.match(commit or ""):
        raise SystemExit(f"verify smoke: the release's frozen commit must be a full 40-hex sha (got {commit!r})")


def dispatch(wheel_dir, ref="", commit="", dry=False, days=2, python=None, core_lib_dir=None, release=""):
    """Upload the core wheel and the build's C library archive (refused in words when the library is missing: the
    module note), dispatch the workflows; returns the token their run-names carry. Release-only: `release` (the version)
    and `commit` (the frozen sha) are required (release_inputs). PARALLEL PLAN: the two sha256s and the two uploads are
    independent units, run at once (two threads: there are two files)."""
    release_inputs(commit, release)
    wheel = core_wheel(wheel_dir)
    ref = ref or current_branch()
    # the library first: a refusal here dispatches nothing and uploads nothing
    members = core_lib_members(wheel=None if core_lib_dir else wheel, lib_dir=core_lib_dir)
    archive = core_lib_archive(members, Path(wheel_dir).parent / "verify-smoke" / f"core-lib-{commit[:12]}.tar.gz")
    token = hashlib.sha256(f"{commit} {time.time()}".encode()).hexdigest()[:12]
    key = f"verify-smoke/{commit[:12]}/{wheel.name}"
    lib_key = f"verify-smoke/{commit[:12]}/{archive.name}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        digest, lib_digest = pool.map(sha256, (wheel, archive))
    libs = ", ".join(sorted(members))
    if dry:
        print(f"VERIFY-SMOKE would upload {wheel.name} to R2 {key} and {archive.name} ({libs}) to R2 {lib_key} and run: "
              + " ".join(verify_smoke_argv(ref, commit, release, wheel.name, "<presigned>", digest, token, python)))
        return token
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        url, lib_url = pool.map(lambda item: upload_file(item[0], item[1], days), ((wheel, key), (archive, lib_key)))
    p = subprocess.run(verify_smoke_argv(ref, commit, release, wheel.name, url, digest, token, python),
                       cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"verify smoke: gh workflow run failed: {(p.stderr or p.stdout).strip()[-400:]}")
    print(f"VERIFY-SMOKE dispatched {WORKFLOW} on --ref {ref} for release {release} {commit[:12]} ({wheel.name}; C "
          f"library {archive.name}: {libs}); run-name 'verify-smoke {release} {commit} {token}'; find it: gh run list "
          f"--workflow {WORKFLOW} -L 5")
    # THE ADAPTERS' OWN TESTS on the same uploaded C library (lane cicd-eval, 2026-12-10: no gate ran them): one more
    # dispatch, .github/workflows/adapter-tests.yml, one adapter per runner. It reports; a failed dispatch (a --ref
    # older than the workflow) is said and does not fail the verify smoke's dispatch
    q = subprocess.run(adapter_tests_argv(ref, commit, release, lib_url, lib_digest, token), cwd=ROOT,
                       capture_output=True, text=True)
    if q.returncode != 0:
        print(f"ADAPTER-TESTS not dispatched ({ADAPTER_WORKFLOW} on --ref {ref}): {(q.stderr or q.stdout).strip()[-300:]}")
    else:
        print(f"ADAPTER-TESTS dispatched {ADAPTER_WORKFLOW} on --ref {ref} for release {release} {commit[:12]}; run-name "
              f"'adapter-tests {release} {commit} {token}'; find it: gh run list --workflow {ADAPTER_WORKFLOW} -L 5")
    return token


ADAPTER_WORKFLOW = "adapter-tests.yml"


def adapter_tests_argv(ref, commit, release, lib_url, lib_digest, token):
    """The `gh workflow run adapter-tests.yml` command over the verify smoke's uploaded C library archive: the release
    sha and version."""
    return ["gh", "workflow", "run", ADAPTER_WORKFLOW, "--ref", ref, "-f", f"ref={commit}", "-f", f"release={release}",
            "-f", f"core_lib_url={lib_url}", "-f", f"core_lib_sha256={lib_digest}", "-f", f"token={token}"]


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
