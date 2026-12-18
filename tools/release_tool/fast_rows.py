#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE FAST ROWS OF A GPU GATE, KEPT PER CHECK (lane w506, 2026-12-18; tools/release_capi.py gate, read_gate).

Why. At 0.9.1 the NVIDIA gate of 52e3809cde passed 30 of 31 fast checks. The fix touched one check program. The tool
could only run the whole gate again at the next freeze: a fast table was kept only when every row passed, so one red row
threw the 30 green ones away. Andrew: "we need to verify 1 of 31 fast checks? for nvidia? i just don't understand."

What this does. Every gate job that ran its fast part leaves, in its results, the table of that run
(fast-checks/verdict-table/: one row per check with its verdict, its key and its log). `keep` copies that directory
into the release's carry/ directory, green job or red, and records it in the release's state under `fastrows:<vendor>`
with:
    key       `rows_key`: what every row of it ran beside, by content: the vendor's fast library set and the CPU
              library set as the Linux wheels ship them (the front, every unit, every other file of mojolearn/lib/ of
              every wheel: sha256 each, tools/release_capi.py library_set_key), the runner files (FAST_RUNNER), the
              version and the vendor
    gpu       the GPU model and driver of the job's box (its box.txt)
    table     the kept directory and its sha256 (every file's path and bytes)
    commit, tag, passed, rows
`seed` offers that directory to the next gate job of the SAME VERSION as the table its fast part starts from, only when
`rows_key` is equal now (the same shipped bytes, the same runner), the kept directory still hashes to what was kept and
the rows ran on the vendor's gate GPU model (tools/release_capi.py carried: one rule for every carried part).

What is then carried is decided inside the job, row by row, by the rule the evidence table already has
(tools/ops/verdict_table.py plan): a row is carried only when it PASSED and its own key is unchanged: the check program's
inputs (its source closure, generated files, run-time data), the flags, the toolchain, the libraries' build keys, the
GPU model and the driver. A row that failed, timed out or was not asserted runs. A check whose program changed runs.
The job starts from no other table: not the box's own (a pre-freeze pass on the box ran beside other bytes) and not the
repository's copy (tools/ops/capi_gpu_gate_job.sh: NC_TABLE_HOME, NC_FROM_REPO=0).

So a carried row is bound to: the shipped library bytes (rows_key), the program's inputs and the toolchain (its row
key), the runner (rows_key), the GPU model (carried) and driver (its row key), and the kept evidence's hash (carried;
again at admit and publish: tools/release_capi.py carried_problems re-hashes state["carried"]). Never across versions,
never under --redo of the gate or --record-all. When any of it cannot be shown, no seed is staged and every fast check
runs.

The rows of a pre-freeze fast pass (tools/ops/fast_pass.sh) are NOT offered to a gate: the pass runs beside the check
job's library directory, which is never the bytes a wheel ships. The pass finds a failure before the freeze; it proves
nothing at the gate.

Pure functions over the Release object's own methods (library_set_key, carried, kept_sha); file copies only. No key
hashes this file: it runs nothing on a box.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

#: the name of a vendor's kept rows in the release's state["carry"] and state["carried"]
NAME = "fastrows:%s"
#: where a gate job's results hold its fast part's table (tools/ops/native_checks_gpu_job.sh: verdict-table/table/)
RUN_TABLE = "fast-checks/verdict-table"


def _module(release):
    """tools/release_capi.py as the Release object's own module (it may be running as __main__: never a second copy)."""
    return sys.modules[type(release).__module__] if type(release).__module__ in sys.modules else __import__("release_capi")


def rows_key(release, vendor):
    """THE KEY of the fast rows of VENDOR's gate (module note): sha256 over the fast library set's key and the CPU
    library set's key (both by the shipped bytes), with the vendor. "" before the Linux wheels exist."""
    RC = _module(release)
    fast = release.library_set_key("linux", RC.GATE_COLUMNS[vendor][-1], RC.FAST_RUNNER, vendor=vendor,
                                   part="fast-rows")
    host = release.library_set_key("linux", RC.COLUMNS["cpu"][1], (), part="fast-rows-host")
    if not fast or not host:
        return ""
    key = hashlib.sha256(json.dumps({"fast": fast, "host": host, "vendor": vendor}, sort_keys=True).encode()).hexdigest()
    # what the key was made of (tools/release_capi.py library_set_key keeps each set's), for the reason a later freeze
    # gives when it cannot offer these rows (inputs_changed)
    known = release.__dict__.setdefault("_key_inputs", {})
    a, b = known.get(fast), known.get(host)
    if a and b:
        known[key] = dict(libraries=dict(b["libraries"], **a["libraries"]), runner_files=a["runner_files"],
                          harness=a["harness"], version=a["version"],
                          manifests=hashlib.sha256((a["manifests"] + b["manifests"]).encode()).hexdigest())
    return key


def run_table(dest):
    """The directory of a fetched gate job's fast table (its verdict-table/, holding table/verdicts.tsv), or None."""
    found = sorted(p for p in Path(dest).rglob("verdicts.tsv")
                   if p.parent.name == "table" and p.parent.parent.name == "verdict-table"
                   and p.parent.parent.parent.name == "fast-checks")
    return found[-1].parent.parent if found else None


def counts(release, table_dir):
    """(rows passed, rows) of a kept directory's table/verdicts.tsv (native rows)."""
    RC = _module(release)
    _head, rows = RC.VT.read_table(Path(table_dir) / "table")
    native = [row for (kind, _name), row in rows.items() if kind == "native"]
    return sum(1 for row in native if row.get("verdict") == "passed"), len(native)


def keep(release, vendor, dest, key, tag, gpu):
    """The fast rows of the fetched gate job DEST kept under KEY (the key the job was submitted with), whatever the
    job's verdict; a line for the step, "" when the job left no table or KEY is empty. Each freeze's rows get their own
    directory (carry/fastrows-<vendor>-<commit12>-<key16>), so the rows an earlier freeze kept, which this freeze may
    have carried, are never overwritten: admit and publish hash them again."""
    src = run_table(dest)
    if src is None or not key:
        return ""
    name = NAME % vendor
    dst = release.dir / "carry" / ("fastrows-%s-%s-%s" % (vendor, (release.commit or "unfrozen")[:12], key[:16]))
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    passed, rows = counts(release, dst)
    RC = _module(release)
    entry = dict(key=key, version=release.version, commit=release.commit, at=RC.now(), tag=tag, gpu=gpu, table=str(dst),
                 table_sha256=release.kept_sha(dst), passed=passed, rows=rows)
    if rows_key(release, vendor) == key:   # (computed again here: it also keeps what the key is made of)
        entry["inputs"] = release.__dict__.get("_key_inputs", {}).get(key)
    release.state.setdefault("carry", {})[name] = entry
    release.save()
    return "%d of %d fast rows passed and are kept for the next gate of %s (%s)" % (passed, rows, release.version, dst)


def seed(release, vendor, step):
    """(the kept directory to stage as the gate job's starting table, why) or (None, why every fast check runs)."""
    key = rows_key(release, vendor)
    entry, why = release.carried(NAME % vendor, key, step)
    if not entry:
        return None, "every fast check runs: %s" % why
    if not (Path(entry["table"]) / "table" / "verdicts.tsv").is_file():
        return None, "every fast check runs: the kept rows hold no table (%s)" % entry["table"]
    return Path(entry["table"]), "the %d rows that passed at the freeze %s (%s) are offered; a row is carried only at " \
        "its own unchanged key" % (entry.get("passed") or 0, str(entry.get("commit"))[:12], entry.get("tag") or "-")


def carried_info(entry):
    """What a freeze records of the rows it offered (state["carried"]): where they came from and the kept bytes."""
    return {k: entry.get(k) for k in ("key", "commit", "tag", "gpu", "at", "table", "table_sha256", "passed", "rows")}
