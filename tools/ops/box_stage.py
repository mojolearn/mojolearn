#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tools/ops/box_stage.py -- copy a measurement's inputs (wheels, the stored board, data plans) to a box through the
vendor wrapper's own channel and check every file's sha256 there. tools/ops/measure_candidate.py stages with it.

The code is the staging half of the old release gate job's Mac side (its Runner.stage, carried over unchanged with its
parallel plan and timeouts, lane verify-in-core round 3, sub-lane T3, 2026-12-08); the gate job itself, which ran the
old package's installed checks, is deleted: the release runs the core verify's columns.

A plan is duck-typed (measure_candidate.StagePlan): sync() (argv or None), prepare(), uploads() ([(local, remote,
executable)]), upload(remote), verify(remotes, executables), box_sh(command), indir.

PARALLEL PLAN: the local sha256s run on STAGE_STREAMS threads (one per file at most); the copies that are not already
on the box at their sha256 go in STAGE_STREAMS parallel streams, as many as the laptop-to-pod link carries.
"""
import datetime as dt
import hashlib
import math
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: per vendor: the wrapper whose channel (`sh <lane>` / `ssh`) carries the copies
VENDORS = {
    "nvidia": dict(wrapper="tools/nvidia_central.sh"),
    "amd": dict(wrapper="tools/do_amd_steward.sh"),
}
#: what the laptop-to-pod link carries in all, MB/s, and what one `ssh cat >` stream carries alone (2026-11-18, lane
#: fx-pod-job2: one stream 1.3 MB/s; 10 streams moved 26 wheels of 54-64 MB in about 570 s = 2.6 MB/s in all, so each
#: stream got 0.26 MB/s and the 27th file hit its 569 s timeout, stage-ab4-try1.log). More streams than the link
#: carries only share it; MOJOLEARN_STAGE_LINK_MBPS / MOJOLEARN_STAGE_STREAM_MBPS override the measured figures.
STAGE_LINK_MBPS = float(os.environ.get("MOJOLEARN_STAGE_LINK_MBPS") or 2.6)
STAGE_STREAM_MBPS = float(os.environ.get("MOJOLEARN_STAGE_STREAM_MBPS") or 1.3)
#: parallel copy streams of Runner.stage: as many as the link carries (link / one stream, rounded up), never more
#: than the laptop's cores, at most one per file (MOJOLEARN_STAGE_STREAMS overrides)
STAGE_STREAMS = int(os.environ.get("MOJOLEARN_STAGE_STREAMS")
                    or min(os.cpu_count() or 4, max(1, math.ceil(STAGE_LINK_MBPS / STAGE_STREAM_MBPS))))
#: a copy's timeout: a fixed start-up allowance plus SLACK times its size over its share of the link
STAGE_COPY_BASE_S = 300
STAGE_COPY_SLACK = 3.0


def stage_copy_timeout(size, streams, link_mbps=None):
    """Seconds one file of SIZE bytes may take while STREAMS copies share the link: 300 s plus 3x its size over its
    share (link / streams, never above one stream's rate)."""
    link = link_mbps or STAGE_LINK_MBPS
    share = min(STAGE_STREAM_MBPS, link / max(1, streams)) * 1e6
    return int(STAGE_COPY_BASE_S + STAGE_COPY_SLACK * size / share)


def say(msg):
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')} box-stage] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Runner:
    def __init__(self, args=None, run=subprocess.run):
        self.a, self.run = args, run

    def call(self, argv, stdin=None, timeout=900, capture=True):
        return self.run([str(c) for c in argv], cwd=str(ROOT), stdin=stdin, timeout=timeout,
                        capture_output=capture, text=stdin is None)

    def must(self, argv, what, stdin=None, timeout=900):
        got = self.call(argv, stdin=stdin, timeout=timeout)
        if got.returncode != 0:
            tail = ((got.stdout or "") + (got.stderr or ""))[-600:] if stdin is None else ""
            raise SystemExit(f"box-stage: {what} failed (rc {got.returncode}) {tail}")
        return got

    def stage(self, plan):
        if plan.sync():
            say("$ " + " ".join(plan.sync()))
            self.must(plan.sync(), "the lane sync", timeout=3600)
        got = self.must(plan.prepare(), f"preparing {plan.indir}")
        if "READY" not in (got.stdout or ""):
            raise SystemExit(f"box-stage: could not prepare {plan.indir}")
        # PARALLEL STAGING (lane fx-pod-job, 2026-11-18): a 53-64 MB wheel took 33-56 s through one `ssh cat >`
        # (about 1.3 MB/s, one stream), and the files went one after the other: 6.3 min for three arms, about 57 min
        # for 42. Now (1) a file already on the box at its sha256 is not sent again (the base wheels per candidate
        # dir, the 44 MB stored board on every stage), and (2) the rest go in STAGE_STREAMS parallel streams. The
        # sha256 check of every file on the box after the copies is unchanged. The candidate wheels are not kept in
        # R2 (the build collector drops them), so the pod cannot pull them from there.
        items = list(plan.uploads())
        for local, _, _ in items:
            if not Path(local).is_file():
                raise SystemExit(f"box-stage: no file {local}")
        workers = max(1, min(len(items), STAGE_STREAMS))
        with ThreadPoolExecutor(workers) as ex:
            sums = list(ex.map(lambda it: sha256(it[0]), items))
        want = {remote: s for (_, remote, _), s in zip(items, sums)}
        executables = [remote for _, remote, executable in items if executable]
        have = self.box_sums(plan, list(want)) if want else {}
        todo = [(local, remote) for local, remote, _ in items if have.get(remote) != want[remote]]
        for local, remote, _ in items:
            if have.get(remote) == want[remote]:
                say(f"on the box already at its sha256: {remote}")

        streams = max(1, min(len(todo), STAGE_STREAMS))

        def copy(job):
            local, remote = job
            size = Path(local).stat().st_size
            limit = stage_copy_timeout(size, streams)
            say(f"copying {Path(local).name} ({size} bytes, timeout {limit} s, {streams} stream(s)) to {remote}")
            with open(local, "rb") as fh:
                self.must(plan.upload(remote), f"the copy of {local}", stdin=fh, timeout=limit)

        if todo:
            with ThreadPoolExecutor(streams) as ex:
                list(ex.map(copy, todo))      # list(): a failed copy's SystemExit is raised here
        got = self.must(plan.verify(list(want), executables), "the sha256 check on the box")
        have = {}
        for line in (got.stdout or "").splitlines():
            parts = line.split()
            if len(parts) == 2:
                have[parts[1]] = parts[0]
        bad = [r for r, s in want.items() if have.get(r) != s]
        if bad:
            raise SystemExit(f"box-stage: sha256 differs on the box for {bad}")
        say(f"{len(want)} input(s) on the box, sha256 verified")

    def box_sums(self, plan, remotes):
        """{remote: sha256} of the REMOTES already on the box (a missing file is left out; never fails the stage)."""
        cmd = "sha256sum " + " ".join(shlex.quote(r) for r in remotes) + " 2> /dev/null; true"
        got = self.call(plan.box_sh(cmd), timeout=900)
        have = {}
        for line in (got.stdout or "").splitlines() if got.returncode == 0 else []:
            parts = line.split()
            if len(parts) == 2:
                have[parts[1]] = parts[0]
        return have
