#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""tools/ops/wheel_units_load.py LIB_DIR [--front NAME]...: open EVERY family unit of an INSTALLED split wheel (the smoke's `units-load`
step, tools/ops/wheel_verify_smoke.sh; audit reuse-probe, 2026-12-11).

Why: the split front opens a unit only at its first use (core/split_unit.mojo), and the installed core verify opens
only the units that carry lanes, so a unit with no lanes that is missing, truncated, built without its entry or unable
to resolve its libraries from the installed directory would pass the install, the imports and every verify step and
fail at a user's first call of its family. Here, for every front installed in LIB_DIR (libmojolearn_core<suffix>):
  - every unit units.json names has its file with that front's suffix installed beside it (the wheel audit's rule,
    tools/ops/capi_wheel.py audit_set, checked again on the installed tree), and
  - every installed unit file is opened the way the front opens it: in a fresh process the front is loaded first
    (ctypes, as the adapters load it), then the unit with RTLD_NOW | RTLD_LOCAL from the installed directory, and its
    one entry `mjunit_<unit>_v1` must resolve.
--front NAME (repeatable; mojolearn_core, mojolearn_core_sm_89_identical, ...) checks only those fronts (a machine
without the GPU opens only the CPU front's units; tools/ops/capi_wheel.py smoke passes the columns it smokes).
A front with no unit and no units.json is the single library: reported, not a failure (the wheel audit refuses a
platform that mixes the two forms).

PARALLEL PLAN: one process per (front, unit), as many at once as the cores (os.cpu_count; each is a dlopen of one
library, tens of MB at most). Exit 0 only when every expected unit is installed and every installed unit opened.
Prints one line per unit and a `UNITS-LOAD` summary line. Standard library only (runs under the venv's `python -I`)."""
import concurrent.futures
import json
import os
import re
import subprocess
import sys

#: the core library names and the unit names (tools/ops/capi_wheel.py LIB_RE / UNIT_RE; kept equal by hand: this
#: script runs from the installed venv with `python -I`, where tools/ops is not importable)
LIB_RE = re.compile(r"^libmojolearn_core((?:_(?:metal|sm_[0-9]+|gfx[0-9a-f]+)_(?:identical|fast))?\.(?:so|dylib))$")
UNIT_RE = re.compile(r"^libmojolearn_unit_([a-z]+)((?:_(?:metal|sm_[0-9]+|gfx[0-9a-f]+)_(?:identical|fast))?\.(?:so|dylib))$")

#: the child: load the front, then the unit as the front opens it, then its entry
CHILD = (
    "import ctypes, os, sys\n"
    "ctypes.CDLL(sys.argv[1])\n"
    "h = ctypes.CDLL(sys.argv[2], mode=os.RTLD_NOW | os.RTLD_LOCAL)\n"
    "getattr(h, sys.argv[3])\n"
)


def plan(lib, only=None):
    """([(front path, unit path, entry name)], [problem]) for LIB_DIR; ONLY: the front names (no lib, no extension)
    to check, None for every installed front."""
    names = sorted(os.listdir(lib))
    every_front = {LIB_RE.match(n).group(1): n for n in names if LIB_RE.match(n)}
    fronts = dict(every_front)
    if only is not None:
        # a front's name: the file name without "lib" and its extension (libmojolearn_core_sm_89_identical.so ->
        # mojolearn_core_sm_89_identical)
        by_name = {n[3:].rsplit(".", 1)[0]: s for s, n in every_front.items()}
        missing = sorted(f for f in only if f not in by_name)
        if missing:
            return [], ["the fronts asked for are not installed: %s" % ", ".join(missing)]
        fronts = {by_name[f]: every_front[by_name[f]] for f in only}
    installed = {}
    for n in names:
        m = UNIT_RE.match(n)
        if m:
            installed.setdefault(m.group(2), {})[m.group(1)] = n
    listed = set()
    doc = os.path.join(lib, "units.json")
    problems = []
    if os.path.isfile(doc):
        try:
            with open(doc) as f:
                listed = {r["unit"] for r in json.load(f).get("units", [])}
        except (ValueError, KeyError, TypeError) as e:
            problems.append("units.json cannot be read: %s" % e)
    elif installed:
        problems.append("units are installed but no units.json")
    if not fronts:
        problems.append("no libmojolearn_core library installed in %s" % lib)
    # every unit any front carries or units.json names: each front holds them all (one map, tools/ops/capi_units.json)
    expected = set(listed)
    for units in installed.values():
        expected |= set(units)
    jobs = []
    for suffix, front in sorted(fronts.items()):
        mine = installed.get(suffix, {})
        lacking = sorted(expected - set(mine))
        if lacking:
            problems.append("%s: units not installed beside it: %s" % (front, ", ".join(lacking)))
        for unit, n in sorted(mine.items()):
            jobs.append((os.path.join(lib, front), os.path.join(lib, n), "mjunit_%s_v1" % unit))
    for suffix in sorted(set(installed) - set(every_front)):
        problems.append("units %s installed without their front libmojolearn_core%s"
                        % (", ".join(sorted(installed[suffix])), suffix))
    return jobs, problems


def open_one(job):
    front, unit, entry = job
    env = {k: v for k, v in os.environ.items()
           if k not in ("MOJOLEARN_LIB_DIR", "MOJOLEARN_LIB_NAME", "MOJOLEARN_RUNTIME_LIB_DIR", "PYTHONPATH")}
    p = subprocess.run([sys.executable, "-I", "-c", CHILD, front, unit, entry], capture_output=True, text=True,
                       env=env, timeout=600)
    detail = (p.stderr or p.stdout).strip().splitlines()
    return job, p.returncode, (detail[-1][:300] if detail else "")


def main(argv):
    # [--front NAME]... : only those installed fronts (libmojolearn_core<suffix> without lib/extension, e.g.
    # mojolearn_core or mojolearn_core_sm_89_identical): a machine without a GPU opens only the CPU front's units
    args, fronts = [], []
    it = iter(argv[1:])
    for a in it:
        if a == "--front":
            fronts.append(next(it, ""))
        else:
            args.append(a)
    if len(args) != 1 or not os.path.isdir(args[0]):
        print("usage: wheel_units_load.py LIB_DIR [--front NAME]... (LIB_DIR: the installed mojolearn/lib)",
              file=sys.stderr)
        return 2
    jobs, problems = plan(args[0], set(fronts) or None)
    for p in problems:
        print("MISSING " + p)
    if not jobs and not problems:
        print("UNITS-LOAD rc=0 no units installed (the single library)")
        return 0
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, os.cpu_count() or 1)) as pool:
        for (front, unit, entry), rc, detail in pool.map(open_one, jobs):
            ok = rc == 0
            failed += not ok
            print("%s %s (front %s)%s" % ("opened" if ok else "FAILED", os.path.basename(unit), os.path.basename(front),
                                          "" if ok else ": rc=%d %s" % (rc, detail)))
    rc = 1 if (failed or problems) else 0
    print("UNITS-LOAD rc=%d opened %d of %d units; %d problems" % (rc, len(jobs) - failed, len(jobs), len(problems)))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
