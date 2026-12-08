#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start .github/workflows/verify-smoke.yml on one measurement build's packed core wheel.

    python3 tools/ops/verify_smoke_dispatch.py --wheel-dir <work dir>/<commit12>/linux/final [--ref BRANCH] [--dry-run]
    python3 tools/ops/verify_smoke_dispatch.py --workflow fast-trial --wheel-dir ... [--families 0xfffffff]
        [--exact-families MASK] [--shards N]     (the per-estimator fast trial, .github/workflows/fast-trial.yml)
    python3 tools/ops/verify_smoke_dispatch.py --workflow cpu-coverage --wheel-dir ... [--shards 4]
        (the CPU coverage smoke of every public class: fast-trial.yml with mode=coverage)

The wheels are packed on this Mac (tools/release.py candidate, linux-pack); release-linux-build.yml uploads no wheel.
So the core wheel goes to R2 (credentials stay on this Mac) and the workflow gets a presigned GET, its name and its sha256. --ref is the pushed branch whose
workflow file and smoke script run (default: this checkout's branch); the source tested is the wheel's commit
(candidate.json source_commit). tools/release_candidate.py calls dispatch() after the pack, fail soft: the smoke
reports and gates nothing. Prints `VERIFY-SMOKE dispatched ...` with the token its run-name carries.
(lane verify-in-core, 2026-12-08: the census skip rule and --census / --no-census went with the frames census,
tools/ops/python_frames_census.py, which ran the old package's verify fixtures.)
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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


def upload_wheel(wheel, key, days):
    """PUT the wheel to R2 at KEY (credentials stay on this Mac); returns a presigned GET valid for DAYS. The one
    upload path of every workflow that tests a packed measurement wheel (verify-smoke.yml, fast-trial.yml)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import bincache
    import box_persist
    creds = box_persist.load_creds()
    status = bincache.http_put(bincache.presign("PUT", key, 3600, creds), str(wheel))
    if status not in (200, 201):
        raise SystemExit(f"verify smoke: R2 upload of {wheel.name} failed (HTTP {status})")
    return bincache.presign("GET", key, int(days * 86400), creds)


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
        commit = json.loads((Path(wheel_dir) / "candidate.json").read_text())["source_commit"]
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


def dispatch(wheel_dir, ref="", commit="", dry=False, days=2, python=None):
    """Upload the core wheel, dispatch the workflow; returns the token its run-name carries."""
    wheel = core_wheel(wheel_dir)
    if not commit:
        commit = json.loads((Path(wheel_dir) / "candidate.json").read_text())["source_commit"]
    ref = ref or current_branch()
    digest = sha256(wheel)
    token = hashlib.sha256(f"{commit} {time.time()}".encode()).hexdigest()[:12]
    key = f"verify-smoke/{commit[:12]}/{wheel.name}"
    if dry:
        print(f"VERIFY-SMOKE would upload {wheel.name} to R2 {key} and run: gh workflow run {WORKFLOW} --ref {ref} "
              f"-f ref={commit} -f wheel_url=<presigned> -f wheel_name={wheel.name} -f wheel_sha256={digest} "
              f"-f token={token}")
        return token
    url = upload_wheel(wheel, key, days)
    argv = ["gh", "workflow", "run", WORKFLOW, "--ref", ref, "-f", f"ref={commit}", "-f", f"wheel_url={url}",
            "-f", f"wheel_name={wheel.name}", "-f", f"wheel_sha256={digest}", "-f", f"token={token}"]
    if python:   # the workflow's own input (default: the release CPU column's)
        argv += ["-f", f"python={python}"]
    p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"verify smoke: gh workflow run failed: {(p.stderr or p.stdout).strip()[-400:]}")
    print(f"VERIFY-SMOKE dispatched {WORKFLOW} on --ref {ref} for {commit[:12]} ({wheel.name}); run-name "
          f"'verify-smoke {commit} {token}'; find it: gh run list --workflow {WORKFLOW} -L 5")
    return token


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wheel-dir", required=True, help="<work dir>/<commit12>/linux/final of a measurement build")
    ap.add_argument("--ref", default="", help="pushed branch holding the workflow (default: this checkout's branch)")
    ap.add_argument("--commit", default="", help="the wheel's source commit (default: candidate.json)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workflow", choices=("verify-smoke", "fast-trial", "cpu-coverage"), default="verify-smoke",
                    help="fast-trial: the per-estimator fast trial (.github/workflows/fast-trial.yml) on the same wheel; "
                         "cpu-coverage: the CPU coverage smoke of every public class (fast-trial.yml mode=coverage)")
    ap.add_argument("--families", default="0xfffffff", help="fast-trial: trial mask of door families")
    ap.add_argument("--exact-families", default="", help="fast-trial: a second trial with exactly this set")
    ap.add_argument("--shards", type=int, default=None,
                    help="fast-trial / cpu-coverage: matrix runners (default 1 for the trial, COVERAGE_SHARDS for coverage)")
    ap.add_argument("--python", default=None, help="verify-smoke only: the Python version to install the wheel under (e.g. 3.10)")
    ap.add_argument("--tests-from", choices=("source", "tooling"), default="source",
                    help="fast-trial: run the wheel commit's test file (source) or --ref's copy (tooling)")
    a = ap.parse_args(argv)
    if a.workflow == "fast-trial":
        dispatch_fast_trial(a.wheel_dir, a.ref, a.commit, a.families, a.exact_families, a.shards or 1, a.dry_run,
                            tests_from=a.tests_from)
        return 0
    if a.workflow == "cpu-coverage":
        dispatch_fast_trial(a.wheel_dir, a.ref, a.commit, shards=a.shards or COVERAGE_SHARDS, dry=a.dry_run,
                            mode="coverage")
        return 0
    dispatch(a.wheel_dir, a.ref, a.commit, a.dry_run, python=a.python)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
