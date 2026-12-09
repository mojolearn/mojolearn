#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE FAULT ARMS OF THE CORE VERIFY (lane verify-in-core round 2, 2026-12-08; Andrew: "audit to make sure every
exposed api has verifier, cpu, gpu paths, fault injections"; "DO NOT USE OLD PYTHON ONLY CODE").

tools/identity_lanes/coverage_sabotage.tsv holds the release's fault-injection arms (arm, patch, bindings, side, lanes,
why): each patch changes one arithmetic step, and the arm is CAUGHT when every lane it names MOVES. Those lanes were
the old Python harness's (deleted with it); tools/identity_lanes/old_to_core_lanes.tsv (the lane's map: old_file,
old_lane, checks, core_lane, status, note) names each one's core verify lane; an arm may also name a core lane
itself as `core:<lane>` (lane fault-arms, 2026-12-09: the arms recut after the old doors were deleted). This runs every arm against THE CORE
VERIFY: a scratch worktree at HEAD, the patch applied, the column's C library built (tools/ops/capi_build.sh), and the
arm's core lanes run (`python -m mojolearn_capi verify --lanes ... --json-out`); CAUGHT when every lane's digest
differs from the clean build's (or the lane is REFUSED under the patch), NOT-SEEN when one keeps its clean digest.
The clean build runs once first and its digests are the comparison (references are not needed).

    python3 tools/ops/core_fault_runner.py [--target host|sm_80|sm_89|gfx942|metal] [--arms TEXT] [--jobs N]
                                           [--build-gib G] [--out DIR]

An arm whose old lanes map to no core lane (status PROPERTY / UNSERVED / NOLANE in the map) is NO-LANE: a finding, the
arm needs a core lane. --side picks arms by the tsv's side (cpu arms on the host target, gpu arms on a GPU target).

Parallel plan: one worker per --build-gib of the host's available memory (a core library build's measured peak;
default 48 GiB, the build that filled the laptop's swap at 73 GB is the whole second-batch library), capped by the
host's cores; each worker owns its worktree and builds one arm after another; rows sorted by patch path so a worker's
consecutive builds share most compiled units. Prints `CORE-FAULT <verdict> <arm> <lanes>` per arm and
`RESULT: PASS|FAIL (<caught> of <arms> caught, <no-lane> without a core lane)`; exit 0 only when every arm with a core
lane is CAUGHT.
"""
import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ROOT / "tools" / "identity_lanes" / "coverage_sabotage.tsv"
LANE_MAP = ROOT / "tools" / "identity_lanes" / "old_to_core_lanes.tsv"
_GIT = threading.Lock()


#: lane fault-arms (2026-12-09): an arm's lanes column may name a core verify lane itself, `core:<lane>` (the recut
#: arms of docs/plans/FAULT_ARMS_OWED_2026-12-08.md, whose old lanes are gone); every other name is an old lane read
#: through the map
CORE_PREFIX = "core:"


def map_core_names(text):
    """The core lane names of one map cell. lane fault-arms (2026-12-09): the map's writers separate names with `,` or
    `;` and prefix a group with the word ESTIMATOR or FUNCTION (206 rows); the old split on `,` alone kept those as
    one bogus name that no lane has (an arm naming them read NOT-SEEN for a lane that exists). A piece that is still
    prose after the prefix word (it has a space) names no lane and is dropped: an old lane left with none is NO-LANE,
    a failure the runner prints."""
    out = []
    for piece in text.replace(";", ",").split(","):
        name = piece.strip()
        for word in ("ESTIMATOR ", "FUNCTION "):
            if name.startswith(word):
                name = name[len(word):].strip()
        if name and name != "-" and " " not in name:
            out.append(name)
    return out


def lane_map():
    """{old lane: [core lanes]} from the map (a row's core_lane may name several: `map_core_names`)."""
    out = {}
    if not LANE_MAP.is_file():
        return out
    for line in LANE_MAP.read_text().splitlines():
        cols = line.split("\t")
        if len(cols) < 5 or cols[0] == "old_file" or cols[4] not in ("EXISTING", "NEW"):
            continue
        core = map_core_names(cols[3])
        if core:
            out.setdefault(cols[1], []).extend(core)
    return out


def core_lanes_of(old, mapping):
    """The core lanes an arm's lanes column names: `core:<lane>` as written, an old lane through the map."""
    return sorted({c for o in old for c in ([o[len(CORE_PREFIX):]] if o.startswith(CORE_PREFIX)
                                             else mapping.get(o, []))})


def arms(text_filter, side):
    """[(arm, patch, side, old lanes)] of the tsv, filtered."""
    rows = []
    for line in ARMS.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 5:
            continue
        arm, patch, _bindings, arm_side, lanes = cols[:5]
        if text_filter and text_filter not in arm and text_filter not in patch:
            continue
        if side not in arm_side.split("+"):
            continue
        rows.append((arm, patch, arm_side, [x for x in lanes.split(",") if x]))
    return rows


def mem_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    except (ValueError, OSError):
        return 0.0


def cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class Worker:
    def __init__(self, k, out, head, target):
        self.k, self.target, self.head = k, target, head
        self.dir = Path(out) / f"worker-{k}"
        self.tree = self.dir / "tree"
        self.prefix = ["pixi", "run", "--manifest-path", str(ROOT / "pixi.toml")]

    def sh(self, command, log):
        with open(log, "a") as fh:
            fh.write(f"\n$ {command}\n")
            fh.flush()
            return subprocess.run(self.prefix + ["bash", "-c", f"cd {shlex.quote(str(self.tree))} && {command}"],
                                  cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode

    def prepare(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        with _GIT:
            rc = subprocess.run(["git", "worktree", "add", "--detach", "--force", str(self.tree), self.head],
                                cwd=ROOT, capture_output=True).returncode
        if rc:
            raise RuntimeError(f"worker {self.k}: git worktree add failed")

    def remove(self):
        with _GIT:
            subprocess.run(["git", "worktree", "remove", "--force", str(self.tree)], cwd=ROOT, capture_output=True)

    def digests(self, lanes, log, tag):
        """{lane: (outcome, digest)} of the core verify over `lanes` on this tree's built library, or None."""
        name = "mojolearn_core" if self.target == "host" else f"mojolearn_core_{self.target}_identical"
        if self.sh(f"bash tools/ops/capi_build.sh --target {self.target} --mode identical", log):
            return None
        doc = self.dir / f"{tag}.json"
        self.sh(f"env PYTHONPATH=python_capi MOJOLEARN_LIB_DIR=build/capi MOJOLEARN_LIB_NAME={name} "
                f"python3 -m mojolearn_capi verify --lanes {shlex.quote(','.join(lanes))} "
                f"--json-out {shlex.quote(str(doc))}", log)
        if not doc.is_file():
            return None
        cells = json.loads(doc.read_text()).get("cells") or []
        return {c.get("lane"): (str(c.get("outcome", "")).upper(), c.get("digest")) for c in cells}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", default="host", choices=("host", "metal", "sm_80", "sm_89", "gfx942"))
    ap.add_argument("--arms", default="", help="only arms whose name or patch contains this")
    ap.add_argument("--jobs", type=int, default=0, help="workers (default: memory / --build-gib, capped by cores)")
    ap.add_argument("--build-gib", type=float, default=float(os.environ.get("CORE_BUILD_GIB", "48")))
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    side = "cpu" if a.target == "host" else "gpu"
    mapping = lane_map()
    rows = arms(a.arms, side)
    work, no_lane = [], []
    for arm, patch, _s, old in rows:
        core = core_lanes_of(old, mapping)
        (work if core else no_lane).append((arm, patch, core))
    out = Path(a.out or Path.home() / "mojolearn-evidence" / "core-faults" / time.strftime("%Y%m%dT%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    for arm, patch, _c in no_lane:
        print(f"CORE-FAULT NO-LANE {arm} {patch}", flush=True)
    if not work:
        print(f"RESULT: FAIL (0 of 0 caught, {len(no_lane)} without a core lane)")
        return 1
    work.sort(key=lambda r: r[1])
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    jobs = a.jobs or max(1, min(cores(), int(mem_gib() // max(a.build_gib, 1.0))))
    jobs = min(jobs, len(work))
    print(f"core faults: {len(work)} {side} arm(s) at {head[:10]} on {a.target}, {jobs} worker(s) "
          f"({a.build_gib:g} GiB a build), {len(no_lane)} without a core lane, out={out}", flush=True)
    all_lanes = sorted({c for _a, _p, core in work for c in core})
    clean_w = Worker("clean", out, head, a.target)
    clean_w.prepare()
    try:
        clean = clean_w.digests(all_lanes, clean_w.dir / "clean.log", "clean")
    finally:
        clean_w.remove()
    if clean is None:
        print("RESULT: FAIL (the clean build or its verify did not run; see worker-clean/clean.log)")
        return 1
    q = queue.Queue()
    for r in work:
        q.put(r)
    verdicts = {}

    def run_worker(k):
        w = Worker(k, out, head, a.target)
        w.prepare()
        try:
            while True:  # driver-loop: over the queue's arms
                try:
                    arm, patch, core = q.get_nowait()
                except queue.Empty:
                    return
                log = w.dir / f"{arm}.log"
                # the patch and its paths are import-root-relative: applied with --directory=src (2026-12-09)
                p = shlex.quote("src/" + patch)
                if w.sh(f"git apply --directory=src --check {p} && git apply --directory=src {p}", log):
                    verdict = "NOAPPLY"
                else:
                    try:
                        got = w.digests(core, log, arm)
                    finally:
                        if w.sh(f"git apply --directory=src -R {p} && git diff --quiet", log):
                            raise RuntimeError(f"{patch} did not reverse; see {log}")
                    if got is None:
                        verdict = "BROKEN-ARM"
                    else:
                        seen = [l for l in core if got.get(l, ("", None))[0] == "REFUSED"
                                or got.get(l, ("", None))[1] != clean.get(l, ("", None))[1]]
                        verdict = "CAUGHT" if len(seen) == len(core) else "NOT-SEEN"
                verdicts[arm] = verdict
                print(f"CORE-FAULT {verdict} {arm} {','.join(core)} ({log})", flush=True)
        finally:
            w.remove()

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for f in [pool.submit(run_worker, k) for k in range(jobs)]:
            f.result()
    caught = sum(1 for v in verdicts.values() if v == "CAUGHT")
    ok = caught == len(work) and not no_lane
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({caught} of {len(work)} caught, {len(no_lane)} without a core lane)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
