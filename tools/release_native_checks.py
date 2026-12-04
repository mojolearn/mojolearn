#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""THE FULL NATIVE CHECKS WITH EVERY INTEGRATION BUILD (Andrew, 2026-12-04; lane ci-native-checks).

The native Mojo checks (.github/workflows/native-checks.yml, suite=checks, the CPU column) run on GitHub's free
runners for the exact commit of every integration build (each `tools/release.py candidate` of an A set) and of the
release's freeze build, never per lane. From 2026-11-26 only host-parse ran in CI, and 97 failing checks (more than
ten of them product bugs) went unseen until someone ran the suite by hand.

The release step `native-checks` (tools/release.py) calls run(): it needs only freeze-commit, so it is dispatched at
the start of the build, beside the Linux legs, and waits for its run while they compile. It downloads the run's
SUMMARY.md (artifact native-checks-summary, written by tools/ops/native_checks_report.py summarize) and says
"native checks P/N" with the failing names. A release REFUSES to publish on any failing or missing check (every
publish and the TestPyPI rehearsal need the step); a measurement build reports and does not refuse.

THE RUN ID is recorded in the build's state.json (`native_checks`) the moment the run is found, so a resumed build
waits for the same run. A build with no recorded run first looks on GitHub for a run of the same commit (title
`native-checks <sha40> checks cpu *`, the workflow's run-name) that finished with a SUMMARY (conclusion success or
failure) or is still running, and reuses it; only then does it dispatch. `--redo native-checks` dispatches anew.

The GPU column (tools/ops/native_checks_gpu_job.sh, NVIDIA only: the script reads nvidia-smi and the device column's
programs are built for the pod's GPU) is the release step `native-checks-gpu`: one persisted job submitted to the
NVIDIA pod gate-boxes holds, in the gate lane's tree synced to the frozen source. It is OWED evidence: the step
submits and returns (a controller never waits on a long box job), the result is read with
`tools/box_persist.py fetch --tag <tag>` and `tools/ops/native_checks_report.py report <dir>`. There is no AMD
column: the GPU job has no ROCm path.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

WORKFLOW = "native-checks.yml"
#: the ref whose workflow file runs (workflow_dispatch needs it on a pushed branch; the workflow checks out the
#: commit under test itself and its step bodies from its own commit, so main runs any older ref)
WORKFLOW_REF = os.environ.get("MOJOLEARN_NATIVE_CHECKS_WORKFLOW_REF", "main")
SUITE = "checks"
COLUMN = "cpu"
FILTER = "*"
ARTIFACT = "native-checks-summary"
#: a run that went this long is given up on (the plan, build and up to 20 shards: about an hour on a free runner)
TIMEOUT_MIN = 300
POLL_SECONDS = 60
#: a completed run with these conclusions carries a SUMMARY (failure: some check failed); any other conclusion
#: (cancelled, timed_out, startup_failure) is not reused
REUSABLE_CONCLUSIONS = ("success", "failure")
FIND_TRIES = 24
FIND_PAUSE = 5

_COUNTS = re.compile(r"^checks:\s*(\d+)\s+passed:\s*(\d+)\s+failed:\s*(\d+)\s+missing:\s*(\d+)", re.M)
_ROW = re.compile(r"^\|\s*([^|\s]+)\s*\|\s*([^|]*?)\s*\|")


def title(commit):
    """The workflow's run-name for this commit's CPU checks: native-checks <ref> <suite> <column> <filter>."""
    return f"native-checks {commit} {SUITE} {COLUMN} {FILTER}"


def dispatch_argv(commit, wf_ref=None):
    return ["workflow", "run", WORKFLOW, "--ref", wf_ref or WORKFLOW_REF, "-f", f"ref={commit}",
            "-f", f"suite={SUITE}", "-f", f"column={COLUMN}", "-f", f"filter={FILTER}"]


LIST_ARGV = ["run", "list", "--workflow", WORKFLOW, "--event", "workflow_dispatch", "--limit", "50",
             "--json", "databaseId,displayTitle,status,conclusion,createdAt,url"]


def pick_run(rows, commit, after=None):
    """The newest run of this commit's CPU checks that is still running or finished with a SUMMARY, else None.
    AFTER (an ISO time): only runs created at or after it (the run a dispatch just made)."""
    want = title(commit)
    found = [r for r in rows or [] if (r.get("displayTitle") or "").strip() == want
             and (after is None or (r.get("createdAt") or "") >= after)
             and (r.get("status") != "completed" or r.get("conclusion") in REUSABLE_CONCLUSIONS)]
    found.sort(key=lambda r: (r.get("createdAt") or "", int(r.get("databaseId") or 0)), reverse=True)
    return found[0] if found else None


def parse_summary(text):
    """SUMMARY.md (tools/ops/native_checks_report.py summarize) as {total, passed, failed, missing, failing}:
    failing lists every check whose rc is not 0 (MISSING included), in the summary's order."""
    m = _COUNTS.search(text or "")
    if not m:
        raise ValueError("SUMMARY.md has no `checks: N  passed: P  failed: F  missing: M` line")
    total, passed, failed, missing = (int(x) for x in m.groups())
    failing = []
    for line in text.splitlines():
        row = _ROW.match(line)
        if not row or row.group(1) in ("check", "---"):
            continue
        name, rc = row.group(1), row.group(2)
        if set(name) <= set("-:") or rc == "0":
            continue
        failing.append(name)
    if len(failing) != failed + missing:
        raise ValueError(f"SUMMARY.md lists {len(failing)} failing rows, its counts say {failed} failed and "
                         f"{missing} missing")
    return dict(total=total, passed=passed, failed=failed, missing=missing, failing=failing)


def ok(result):
    return bool(result) and result.get("total", 0) > 0 and not result.get("failing") and \
        result.get("passed") == result.get("total")


def verdict_line(result, limit=40):
    """`native checks P/N` plus the failing names (the first LIMIT, then how many more)."""
    if not result or "total" not in result:
        return "native checks: NO SUMMARY" + (f" ({result.get('error')})" if result and result.get("error") else "")
    line = f"native checks {result['passed']}/{result['total']}"
    names = result.get("failing") or []
    if names:
        more = len(names) - limit
        line += f"; {result['failed']} failed, {result['missing']} missing: " + ", ".join(names[:limit]) + \
            (f" (+{more} more)" if more > 0 else "")
    return line


def default_gh(args):
    """(rc, stdout, stderr) of one `gh` call (reads are retried by _read; a dispatch is never repeated)."""
    p = subprocess.run(["gh", *[str(a) for a in args]], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def _read(gh, args, sleep, say, tries=6):
    """A read-only gh call, retried with back-off while it fails for a retryable reason."""
    import release_github_build as rgb
    pause = 30
    for attempt in range(tries):
        rc, out, err = gh(args)
        if rc == 0:
            return out
        if attempt == tries - 1 or not rgb.gh_retryable(err or out):
            raise RuntimeError(f"gh {' '.join(args[:2])} exited {rc}: {(err or out).strip()[-300:]}")
        say(f"  native checks: gh {' '.join(args[:2])} retryable failure, again in {pause} s")
        sleep(pause)
        pause = min(pause * 2, 600)


def find_after_dispatch(gh, commit, after, sleep, say):
    for _ in range(FIND_TRIES):
        run = pick_run(json.loads(_read(gh, LIST_ARGV, sleep, say) or "[]"), commit, after=after)
        if run:
            return run
        sleep(FIND_PAUSE)
    raise RuntimeError(f"the dispatched {WORKFLOW} run ({title(commit)}) never appeared in gh run list")


def wait(gh, run_id, sleep, say, timeout_min=TIMEOUT_MIN, poll=POLL_SECONDS, clock=time.time):
    deadline = clock() + timeout_min * 60
    last = None
    while True:
        view = json.loads(_read(gh, ["run", "view", str(run_id), "--json", "status,conclusion,url"], sleep, say)
                          or "{}")
        state = (view.get("status"), view.get("conclusion"))
        if state != last:
            say(f"  native checks run {run_id}: {view.get('status')} {view.get('conclusion') or ''}".rstrip())
            last = state
        if view.get("status") == "completed":
            return view
        if clock() > deadline:
            raise RuntimeError(f"native checks run {run_id} did not finish in {timeout_min} min ({view.get('url')})")
        sleep(poll)


def download_summary(gh, run_id, out, sleep, say):
    """The run's SUMMARY.md text, downloaded into OUT (kept as evidence)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "SUMMARY.md"
    if target.exists():
        target.unlink()
    _read(gh, ["run", "download", str(run_id), "-n", ARTIFACT, "-D", str(out)], sleep, say, tries=3)
    if not target.is_file():
        raise RuntimeError(f"run {run_id}'s {ARTIFACT} artifact has no SUMMARY.md")
    return target.read_text(errors="replace")


def run(commit, out, gh=default_gh, say=print, sleep=time.sleep, recorded=None, reuse=True, on_run=None,
        now=None, timeout_min=TIMEOUT_MIN, poll=POLL_SECONDS):
    """Dispatch (or reuse) this commit's CPU native checks, wait, download SUMMARY.md and parse it.

    RECORDED: the build state's `native_checks` record; its run is reused when it is this commit's. REUSE False
    (--redo native-checks) dispatches a new run. ON_RUN(record) is called once the run is known, so the caller
    records the run id before waiting. Returns {commit, run_id, url, conclusion, reused, summary, total, passed,
    failed, missing, failing}; raises RuntimeError when no SUMMARY could be had."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise ValueError("native checks: the commit must be the full 40-hex sha")
    now = now or (lambda shift=0: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + shift)))
    rec = None
    how = "dispatched"
    if reuse and recorded and recorded.get("commit") == commit and recorded.get("run_id"):
        rec = dict(run_id=str(recorded["run_id"]), url=recorded.get("url", ""))
        how = "recorded"
    if rec is None and reuse:
        found = pick_run(json.loads(_read(gh, LIST_ARGV, sleep, say) or "[]"), commit)
        if found:
            rec = dict(run_id=str(found["databaseId"]), url=found.get("url", ""))
            how = "found on GitHub"
    if rec is None:
        started = now(-120)   # two minutes of slack for the clock difference between this Mac and GitHub
        rc, out_text, err = gh(dispatch_argv(commit))
        if rc != 0:
            raise RuntimeError(f"gh workflow run {WORKFLOW} exited {rc}: {(err or out_text).strip()[-300:]}")
        found = find_after_dispatch(gh, commit, started, sleep, say)
        rec = dict(run_id=str(found["databaseId"]), url=found.get("url", ""))
    rec.update(commit=commit, how=how)
    say(f"  native checks: run {rec['run_id']} ({how}) {rec['url']}")
    if on_run:
        on_run(dict(rec))
    view = wait(gh, rec["run_id"], sleep, say, timeout_min=timeout_min, poll=poll)
    rec.update(conclusion=view.get("conclusion"), url=view.get("url") or rec["url"])
    text = download_summary(gh, rec["run_id"], out, sleep, say)
    rec.update(parse_summary(text), summary=str(Path(out) / "SUMMARY.md"))
    return rec


# ---------------------------------------------------------------- the GPU column (owed, on the release's NVIDIA pod)
GPU_JOB = "tools/ops/native_checks_gpu_job.sh"
#: nvidia_central.sh submit --cap (minutes; the wrapper's maximum): the device column's group compiles and checks
GPU_CAP_MIN = 240


def gpu_submit_argv(nvc, lane, commit):
    """`nvidia_central.sh submit` of the GPU column in LANE's tree (/root/mojolearn-<lane>, synced to COMMIT)."""
    return ["bash", nvc, "submit", lane, "--cap", str(GPU_CAP_MIN), "--note", f"native-checks-gpu-{commit[:12]}",
            "--env", f"NC_TREE=/root/mojolearn-{lane}", "--env", f"NC_EXPECT_COMMIT={commit}", GPU_JOB]


_JOB_ID = re.compile(r"^(nvc\d+-\d+)\s*$", re.M)
_TAG = re.compile(r"fetch --tag ([A-Za-z0-9._-]+)")


def parse_gpu_submit(text):
    """{job, tag} from the submit's output (the job id on stdout, the persistence tag on stderr); missing parts None."""
    job = _JOB_ID.findall(text or "")
    tag = _TAG.search(text or "")
    return dict(job=job[-1] if job else None, tag=tag.group(1) if tag else None)
