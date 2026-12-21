#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHERE A RELEASE STANDS, AND WHAT THE REST WILL COST (lane w506, 2026-12-18).

    pixi run release 0.9.2 --status     one screen: every device and part, its state, counts, what was carried and
                                        from which freeze, why something is not reused, elapsed time, machines up
    pixi run release 0.9.2 --plan       (tools/release_capi.py) ends with THE COST lines of this file: what will run,
                                        on which machine, about how long, what overlaps

Why. During 0.9.1 Andrew asked "where do we stand on verify? is that done? we can reuse? what happened?" and was told
"verification outstanding" while thousands of checks had passed. The tool printed one long sentence per step and one
word, "owed", for five different things.

It only READS: the release's state file (~/mojolearn-evidence/release/<version>/capi-state.json), the reports and
kept evidence beside it, the box tools' own state files, and this tool's record of how long steps took. It starts no
job, asks no provider and writes nothing but that record (`note_timing`, called by the release when a step ends). So
it is right when read in the middle of a run: it says what the state file says now, and a step that is running on a
box is RUNNING until a release run reads its job.

THE STATES (one word per part)
    PASSED      ran in this freeze and is green
    CARRIED     not run in this freeze: a green result of an earlier freeze of this version stands for it, because
                everything it ran over is unchanged (the detail says from which freeze, job and GPU)
    RUNNING     submitted or started, not read green yet (a box job, a GitHub workflow, the Mac build)
    WAITING     needs a step before it that is not done
    NEEDS YOU   stopped for a person: something to record, commit, bring up or decide (the detail says what)
    FAILED      red, with its KIND
    NOT ASKED   an optional step this run did not ask for (--fast-pass, --publish, --crates)
    NOT STARTED nothing has happened yet (the detail says whether it will run or be carried, and why)
    NOT RUN     a part of a GPU job that stopped at another part before reaching this one

THE KINDS of a failure (tools/release_capi.py Failed.kind; read from the words when the step gave none)
    product         what ships misbehaves: a verify column differs, an installed wheel or a linked program is red
    test            a check is red: its first line says whether the check or the code is wrong
    compilation     something did not compile or link
    infrastructure  a machine, a network or GitHub did not do its part. The inputs are unchanged: `--retry <step>`
                    runs the step again with everything else carried. Never a reason to re-freeze
    dependency      a tool this machine lacks or that is too old (Command Line Tools, brew, cargo, python3-venv)
    pending         not a failure: the step waits (RUNNING, WAITING or NEEDS YOU)

Parallel plan: nothing here is heavy; the reports of the columns are read side by side on a thread pool.
"""

import concurrent.futures
import datetime as dt
import json
import os
import re
import statistics
from pathlib import Path

KINDS = ("product", "test", "compilation", "infrastructure", "dependency", "pending")

#: words of a failure line that name its kind, first match wins (a step that knows its kind sets Failed.kind)
KIND_WORDS = (
    ("infrastructure", r"not acquired by Runner|could not be read|could not fetch|HTTP \d|\bssh\b|R2 tag|timed out|"
                       r"was not pushed|was not submitted|not submitted|printed no job id|no new job|stopped without "
                       r"a status|the downloads|did not download|GitHub promotion failed|could not be made at"),
    ("dependency", r"Command Line Tools|no cargo|not on PATH|has no venv module|missing tools/|brew on PATH|"
                   r"immutable releases|the preflight"),
    ("compilation", r"did not compile|compile row|verdict compile|did not build|fast check programs|"
                    r"capi_build|capi_split|the Apple build"),
    ("test", r"fast checks|fast pass|native check|forms tests|forms rows|deliberate-mistake|release run .* does not pass"),
    ("product", r"column|verify|smoke|install|linked|ledger|admit|audit|toolbox|published check"),
)
#: words of an owed line that say the step is running somewhere, or waits for another step; else it needs a person
RUNNING_WORDS = r"still running|submitted|is running|not concluded|rerun the release to read|dispatched|started in " \
                r"the background|is not listed yet|no final results|is (queued|in_progress|pending|waiting)"
WAITING_WORDS = r"has not passed|not built yet|not staged|not sealed|not frozen|not made yet|not fetched yet|" \
                r"are not known|not green yet|has not dispatched|is not there yet"

#: the machine each step's work runs on (for THE COST), and the steps that overlap (tools/release_capi.py PARALLEL PLAN)
MACHINE = {
    "freeze-version": "this Mac", "freeze-changelog": "this Mac", "fast-pass": "the NVIDIA pod and the AMD droplet",
    "freeze-commit": "the CPU box (the release run)", "build-linux": "the CPU box", "build-macos": "this Mac",
    "stage-linux": "this Mac (uploads to GitHub)", "gate-nvidia": "the NVIDIA pod", "gate-amd": "the AMD droplet",
    "audit": "this Mac, and GitHub (the verify smoke)", "candidate": "this Mac (uploads to GitHub)",
    "toolbox": "GitHub's runners", "cpu-runners": "a free GitHub Apple Arm runner (the Arm CPU column)",
    "smoke-macos": "this Mac", "admit": "this Mac", "publish": "GitHub's runners",
    "published": "GitHub's runners", "crates": "this Mac", "record": "this Mac",
}
#: (audit w525a) the Arm CPU column (cpu-runners) starts when candidate seals the macOS package and runs beside the GPU
#: gates still on their boxes, the toolbox and this Mac's Apple column; only admit and publish wait for it
OVERLAP = (("build-linux", "build-macos"), ("gate-nvidia", "gate-amd", "build-macos"),
           ("cpu-runners", "gate-nvidia", "gate-amd", "toolbox", "smoke-macos"))
#: seconds measured at the 0.9.1 release, used until this tool has its own record of a step (`estimates`): the Mac
#: build with every unit compiled (apple/builds.txt: 2,463 + 1,820 + 2,630 s) and the Linux build with none
#: compiled (11 min 52 s)
MEASURED_091 = {"build-macos": (6913, "0.9.1, every unit compiled; with the store only changed units compile"),
                "build-linux": (712, "0.9.1, no unit compiled")}
TIMINGS = "timings.tsv"


def kind_of(status, line, kind=""):
    """The KIND of a step's record: its own when it gave one, `pending` for an owed step, else read from the words."""
    if kind in KINDS:
        return kind
    if status != "failed":
        return "pending"
    for name, words in KIND_WORDS:
        if re.search(words, line or ""):
            return name
    return "product"


def state_of(record, asked=True):
    """(STATE, kind) of a step's record (a dict of the state file's "steps", or None)."""
    if not record:
        return ("NOT STARTED" if asked else "NOT ASKED"), "pending"
    status, line = record.get("status"), record.get("line") or ""
    if status == "done":
        return ("NOT ASKED" if line.startswith("skipped") else "PASSED"), ""
    if status == "failed":
        return "FAILED", kind_of(status, line, record.get("kind") or "")
    if re.search(RUNNING_WORDS, line):
        return "RUNNING", "pending"
    if re.search(WAITING_WORDS, line):
        return "WAITING", "pending"
    return "NEEDS YOU", "pending"


def _when(text):
    try:
        return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def span(seconds):
    """A duration in plain words: 45 s, 12 min, 1 h 50 min."""
    seconds = int(seconds)
    if seconds < 90:
        return "%d s" % seconds
    if seconds < 5400:
        return "%d min" % round(seconds / 60)
    return "%d h %02d min" % (seconds // 3600, (seconds % 3600) // 60)


def elapsed(record, now=None):
    """How long a step has taken: from when it first started in this freeze (`began`) to its last mark (a finished
    step) or to NOW (a running one); "" when not known."""
    began, at = _when((record or {}).get("began")), _when((record or {}).get("at"))
    if not began:
        return ""
    end = at if (record or {}).get("status") == "done" else (now or dt.datetime.now(dt.timezone.utc))
    return span(max(0, (end - began).total_seconds())) if end else ""


# ---------------------------------------------------------------- how long steps took (the record)
def note_timing(evidence, version, commit, step, record):
    """One line of this tool's record of step durations (<evidence>/release/timings.tsv: UTC end, version, commit12,
    step, seconds), written when a step ends green. Never raises: a record that cannot be written costs an estimate."""
    began, at = _when((record or {}).get("began")), _when((record or {}).get("at"))
    if not began or not at or (record or {}).get("line", "").startswith(("skipped", "carried, no box job")):
        return
    try:
        path = Path(evidence) / "release" / TIMINGS
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fh.write("%s\t%s\t%s\t%s\t%d\n" % (record["at"], version, (commit or "-")[:12], step,
                                             max(0, (at - began).total_seconds())))
    except OSError:
        pass


def estimates(evidence, last=5):
    """{step: (seconds, words)}: the median of the last LAST recorded durations of each step, else the 0.9.1 number."""
    seen = {}
    try:
        for ln in (Path(evidence) / "release" / TIMINGS).read_text().splitlines():
            cells = ln.split("\t")
            if len(cells) == 5 and cells[4].isdigit():
                seen.setdefault(cells[3], []).append(int(cells[4]))
    except OSError:
        pass
    out = {s: (v[0], v[1]) for s, v in MEASURED_091.items()}
    for step, values in seen.items():
        tail = values[-last:]
        out[step] = (int(statistics.median(tail)), "median of the last %d recorded" % len(tail))
    return out


# ---------------------------------------------------------------- the machines
def _env_file(path):
    found = {}
    try:
        for ln in Path(path).read_text().splitlines():
            m = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", ln.strip())
            if m:
                found[m.group(1)] = m.group(2).strip("'\"").replace("\\ ", " ")
    except OSError:
        pass
    return found


def machines(evidence):
    """The rented machines the box tools' own state files say are up (tools/nvidia_central.sh and tools/cpu_central.sh:
    <evidence>/devpods/<key>/state.env; tools/do_amd_steward.sh: <evidence>/do-amd-steward/state.env). A record, not a
    live question to the provider: `tools/nvidia_central.sh status`, `tools/cpu_central.sh status` and
    `tools/do_amd_steward.sh status` ask."""
    evidence = Path(evidence)
    lines = []
    root = Path(os.environ.get("MOJOLEARN_DEVPOD_STATE", str(evidence / "devpods")))
    for f in sorted(root.glob("*/state.env")) if root.is_dir() else []:
        env = _env_file(f)
        lines.append("%s: up and billing (%s, $%s an hour, id %s)" % (
            f.parent.name, env.get("GPU") or env.get("PROVIDER") or "?", env.get("COST_HR", "?"),
            env.get("POD_ID") or "?"))
    amd = Path(os.environ.get("MOJOLEARN_STEWARD_DO_STATE", str(evidence / "do-amd-steward"))) / "state.env"
    if amd.is_file():
        env = _env_file(amd)
        lines.append("the AMD droplet: up and billing (%s, $%s an hour, since %s)" % (
            env.get("SIZE", "?"), env.get("PRICE", "?"), env.get("CREATED", "?")))
    return lines or ["none is up, by the box tools' own records"]


def rebuilt_alarms(evidence):
    """The `differ` lines of the unit stores' REBUILT.tsv on this Mac (tools/ops/unit_store.py THE ALARM): a library
    built again for a stored key that came out as other bytes."""
    out = []
    for f in sorted(Path(evidence).glob("unit-store*/REBUILT.tsv")):
        try:
            rows = [ln.split("\t") for ln in f.read_text().splitlines()]
        except OSError:
            continue
        differ = [r for r in rows if len(r) >= 10 and r[5] == "differ"]
        if rows:
            out.append("%s: %d libraries built again for a stored key, %d came out as other bytes%s" % (
                f.parent.name, len(rows), len(differ),
                (" (last: %s %s %s, %s of %s bytes, on %s)" % (differ[-1][2], differ[-1][3], differ[-1][4],
                                                             differ[-1][6], differ[-1][7], differ[-1][9]))
                if differ else ""))
    return out


# ---------------------------------------------------------------- the rows
def _cells(path):
    try:
        return len(json.loads(Path(path).read_text()).get("cells") or [])
    except (OSError, ValueError, AttributeError):
        return None


def _from(entry):
    return "from the freeze at %s (job %s, %s)" % (str((entry or {}).get("commit"))[:12], (entry or {}).get("tag") or "-",
                                                 " ".join(str((entry or {}).get("gpu") or "this Mac").split())[:60])


def gate_rows(release, vendor, plan=None):
    """The rows of one GPU gate: each `identical` column, the installed smoke, the linked languages, the fast checks.
    PLAN: tools/release_capi.py gate_plan(vendor) when the gate has not been submitted (what will run and why)."""
    from . import fast_rows as FR
    RC = FR._module(release)
    step = "gate-" + vendor
    device = vendor.upper()
    record = (release.state.get("steps") or {}).get(step) or {}
    state, kind = state_of(record)
    carried = release.state.get("carried") or {}
    carry = release.state.get("carry") or {}
    parts = record.get("parts")
    tag = record.get("tag") or ""
    rows = []
    cols = [c for c, (src, _lib) in RC.COLUMNS.items() if src == step]

    said = record.get("line") or ""

    def part_state(ran, was_carried, green_now, words):
        """The state of one part of the gate: carried; green in this freeze's job; RUNNING with it; in a red job, FAILED
        when the job's result names this part (WORDS), else NOT RUN (the job stopped at another part before it)."""
        if was_carried:
            return "CARRIED"
        if state == "PASSED" or green_now:
            return "PASSED"
        if state == "FAILED" and ran:
            return "FAILED" if re.search(words, said) else "NOT RUN"
        return state

    for c in cols:
        entry = carry.get("column:" + c) or {}
        was_carried = c in carried or (parts is not None and c not in (parts.get("columns") or []))
        green_now = entry.get("tag") == tag and bool(tag)
        n = _cells(release.rel / "reports" / ("%s.json" % c))
        detail = ""
        if was_carried:
            detail = _from(carried.get(c) or entry)
        elif green_now or state == "PASSED":
            detail = "ran in this freeze (job %s)" % (tag or "-")
        elif plan:
            _key, e, why = plan["columns"][c]
            detail = ("will be carried: " if e else "will run: ") + why
        elif state == "FAILED":
            detail = "not green in job %s" % (tag or "-")
        s = part_state(True, was_carried, green_now, r"\b%s\b" % c)
        rows.append((device, "identical verify, %s" % c, s, (("%d tests; " % n) if n else "") + detail))

    def simple(name, label, asked_key, words):
        entry = carry.get("%s:%s" % (name, vendor)) or {}
        ran = parts is None or bool(parts.get(asked_key))
        was_carried = parts is not None and not parts.get(asked_key) and state != "NOT STARTED"
        green_now = bool(tag) and entry.get("tag") == tag
        detail = _from(carried.get("%s:%s" % (name, vendor)) or entry) if was_carried else (
            "ran in this freeze (job %s)" % tag if green_now or state == "PASSED" else "")
        if not detail and plan:
            if name == "smoke":
                detail = ("will be carried: " if plan["smoke"][1] else "will run: ") + plan["smoke"][2]
            else:
                detail = ("will run: " + "; ".join(plan[asked_key][:2])) if plan[asked_key] else \
                    "in the evidence table for this commit"
        rows.append((device, label, part_state(ran, was_carried, green_now, words), detail))

    simple("smoke", "installed wheel smoke", "smoke", "the installed smoke|the downloads")
    simple("linked", "linked languages (go, rust, cpp, mojo)", "linked", "the linked languages")
    # the fast checks: the kept rows of this freeze's job, and what it was offered
    mine = carry.get(FR.NAME % vendor) or {}
    offered = carried.get(FR.NAME % vendor) or (parts or {}).get("fast_seed") or {}
    fast_ran = parts is None or bool(parts.get("fast"))
    detail = ""
    fast_state = part_state(fast_ran, parts is not None and not parts.get("fast") and state != "NOT STARTED", False,
                            "the fast checks")
    if mine.get("commit") == release.commit and mine.get("rows"):
        detail = "%d of %d passed" % (mine.get("passed") or 0, mine["rows"])
        if mine.get("passed") == mine["rows"] and state != "RUNNING":
            fast_state = "PASSED"
        elif state == "FAILED":
            fast_state = "FAILED"
            detail += "; the %d that passed are kept and are not run again while their inputs are unchanged" % (
                mine.get("passed") or 0)
    if offered:
        detail += ("; " if detail else "") + "offered the %s rows that passed %s: each is carried only at its own " \
            "unchanged key, the others run" % (offered.get("passed", "?"), _from(offered))
    elif fast_state == "CARRIED":
        detail = "the whole table " + _from(carried.get("fast:" + vendor) or carry.get("fast:" + vendor))
    elif not detail and plan and plan.get("fast"):
        detail = "will run: " + "; ".join(plan["fast"][:2])
    rows.append((device, "fast checks", fast_state, detail))
    # (lane w507) THE DEVICE COLUMN'S CHECKS: the device table the publish gate needs, written by this gate's own job
    # (capi_gpu_gate_job.sh CAPI_DEVICE_CHECKS), shown from the start
    if parts is not None and not parts.get("devices") and state != "NOT STARTED":
        dev_state, dev_detail = "PASSED", "the device table of this commit is in the evidence table"
    else:
        dev_state = part_state(parts is None or bool(parts.get("devices")), False, False, "the device column's checks")
        dev_detail = ("will run: " + "; ".join(plan["devices"][:2])) if plan and plan.get("devices") else (
            "in the evidence table for this commit" if plan else "")
    rows.append((device, "device column's checks (device table)", dev_state, dev_detail))
    return rows, state, kind, record


def rows(release):
    """[(device, part, STATE, detail)] of the whole release, in the order the work happens."""
    from . import fast_rows as FR
    RC = FR._module(release)
    steps = release.state.get("steps") or {}
    asked_publish = bool(getattr(release.args, "publish", None))
    out = []

    def one(device, part, step, asked=True, extra=""):
        record = steps.get(step) or {}
        state, kind = state_of(record, asked)
        if state == "NOT STARTED" and not release.commit and step not in RC.PRE_FREEZE:
            state = "WAITING"
        line = (record.get("line") or "")
        detail = ("[%s] " % kind if state == "FAILED" else "") + line[:150] + ("..." if len(line) > 150 else "")
        took = elapsed(record)
        out.append((device, part, state, "; ".join(x for x in (extra, detail, ("took " if state == "PASSED" else "for ")
                                                               + took if took else "") if x)))
    one("CPU", "checks before the freeze (the release run)", "freeze-commit")
    if steps.get("fast-pass") or getattr(release.args, "fast_pass", False):
        one("GPUs", "fast checks before the freeze (finds, does not count)", "fast-pass",
            asked=bool(getattr(release.args, "fast_pass", False)))
    n = _cells(release.rel / "reports" / "cpu.json")
    one("CPU", "Linux build, packages, identical verify cpu (the CPU library on %s)" % (
        RC.CW.RT.column_machine("cpu")), "build-linux", extra=("%d tests" % n) if n else "")
    one("CPU", "the GPUs' inputs staged", "stage-linux")
    for vendor in RC.GATE_COLUMNS:
        plan = None
        if release.commit and not (steps.get("gate-" + vendor) or {}).get("tag") \
                and (steps.get("stage-linux") or {}).get("status") == "done":
            try:
                plan = release.gate_plan(vendor)
            except Exception as e:   # noqa: BLE001  (a status never fails: it says what it could not read)
                out.append((vendor.upper(), "the plan", "NOT STARTED", "could not be read: %s" % str(e)[:120]))
        got, state, kind, record = gate_rows(release, vendor, plan)
        out += got
        if state in ("FAILED", "NEEDS YOU", "WAITING"):
            line = record.get("line") or ""
            out.append((vendor.upper(), "the gate step", state, ("[%s] " % kind if state == "FAILED" else "")
                        + line[:170] + ("..." if len(line) > 170 else "")))
    one("APPLE", "build (this Mac)", "build-macos")
    n = _cells(release.rel / "reports" / "metal.json")
    metal = (release.state.get("carried") or {}).get("metal")
    one("APPLE", "identical verify metal, wheel smoke, brew", "smoke-macos",
        extra="; ".join(x for x in (("%d tests" % n) if n else "", ("metal CARRIED " + _from(metal)) if metal else "") if x))
    one("GITHUB", "wheels audit and the verify smoke", "audit")
    one("GITHUB", "candidate sealed", "candidate")
    one("GITHUB", "MATLAB toolbox", "toolbox")
    # (lane w525) the CPU columns on GitHub's free runners (cpu-arm64-macos), each with its count and whether carried
    for c in (c for c, (src, _lib) in RC.COLUMNS.items() if src == "cpu-runners"):
        n = _cells(release.rel / "reports" / ("%s.json" % c))
        took = (release.state.get("carried") or {}).get(c)
        one("GITHUB", "identical verify %s (the CPU library on %s, a free GitHub runner)" % (
            c, RC.CW.RT.column_machine(c)), "cpu-runners",
            extra="; ".join(x for x in (("%d tests" % n) if n else "", ("%s CARRIED " % c + _from(took)) if took else "")
                            if x))
    one("ALL", "one verification across %s" % ", ".join(RC.COLUMNS), "admit")
    one("PUBLISH", "PyPI", "publish", asked=asked_publish)
    one("PUBLISH", "check of the published packages", "published", asked=asked_publish)
    one("PUBLISH", "crates.io", "crates", asked=bool(getattr(release.args, "crates", False)))
    one("PUBLISH", "evidence, tags, main", "record", asked=asked_publish)
    return out


def upload_lines(state, now=None):
    """The uploads in flight (tools/release_tool/candidate.py upload_assets): the files this Mac is sending, one at a
    time (state["upload"]: megabytes sent of all, the speed so far, about how long is left), and the files a GitHub
    runner is sending from R2 or from another release (state["uploads"]). [] when nothing is being sent."""
    out = []
    up = state.get("upload") or {}
    if up.get("tag"):
        total, done = int(up.get("bytes") or 0), int(up.get("bytes_done") or 0)
        seconds = int(up.get("seconds") or 0)
        speed = (done / seconds) if seconds > 0 and done > 0 else 0
        left = ("about %s left" % span((total - done) / speed)) if speed else "no speed yet (the first file is going)"
        out.append("uploading %s from this Mac: %d of %d MB (file %d of %d: %s), %s, %s" % (
            up["tag"], done // 1000000, total // 1000000, int(up.get("files_done") or 0) + 1,
            int(up.get("files") or 0), up.get("file", "?"),
            ("%.1f MB/s" % (speed / 1e6)) if speed else "-", left))
    for tag, rec in sorted((state.get("uploads") or {}).items()):
        out.append("uploading %s on a GitHub runner: %d files, %s MB, sent off this Mac (run-name token %s, since %s)"
                   % (tag, len(rec.get("names") or []), rec.get("megabytes", "?"), rec.get("token", "?"),
                      rec.get("at", "?")))
    return out


def lines(release):
    """The status screen."""
    from . import fast_rows as FR
    RC = FR._module(release)
    state = release.state
    freezes = state.get("freezes") or []
    out = ["Mojolearn %s: %s" % (release.version, ("frozen at %s, freeze number %d of this version" % (
        release.commit[:12], len(freezes) + 1)) if release.commit else "not frozen yet")]
    checks = state.get("checks_commit")
    if release.commit and checks and checks != release.commit:
        out.append("the shipped bytes are those built from %s; the checks, gate scripts and evidence table are of %s "
                   "(--retool, %d time(s))" % (release.commit[:12], checks[:12], len(state.get("retools") or [])))
    manifest = (state.get("freeze_manifest") or {}).get("sha256")
    if manifest:
        out.append("the freeze as bytes: manifest %s (%d files a user receives)" % (
            manifest[:12], len((state.get("freeze_manifest") or {}).get("files") or {})))
    out += upload_lines(state)
    # THE SEAL AND THE CHANNELS (channels.py): once sealed, verification is over and only channels are left
    seal = state.get("seal") or {}
    if seal.get("sha256"):
        out.append("sealed at %s: %s (seal %s); every channel publishes from it, and nothing is verified again" % (
            seal.get("at", "?"), seal.get("candidate", "?"), seal["sha256"][:12]))
    ready = state.get("readiness") or {}
    if ready:
        out.append("readiness of every channel at %s: %s (READINESS.md in the release's directory)" % (
            ready.get("at", "?"), "every row green" if not ready.get("red") else "%d row(s) RED" % ready["red"]))
    for channel, why in sorted((state.get("held") or {}).items()):
        out.append("held back: %s (%s): no step publishes it; the other channels go" % (channel, why))
    try:
        table = rows(release)
    except Exception as e:   # noqa: BLE001
        return out + ["the state could not be read: %s" % e]
    counts = {}
    for _d, _p, s, _x in table:
        counts[s] = counts.get(s, 0) + 1
    order = ("PASSED", "CARRIED", "RUNNING", "WAITING", "NEEDS YOU", "FAILED", "NOT RUN", "NOT STARTED", "NOT ASKED")
    out.append("parts: " + ", ".join("%d %s" % (counts[s], s) for s in order if counts.get(s)))
    out.append("")
    w1 = max(len(r[0]) for r in table)
    w2 = max(len(r[1]) for r in table)
    for device, part, s, detail in table:
        out.append("%-*s  %-*s  %-11s %s" % (w1, device, w2, part, s, detail))
    out.append("")
    first = next(((d, p, s, x) for d, p, s, x in table if s in ("FAILED", "NEEDS YOU")), None) or \
        next(((d, p, s, x) for d, p, s, x in table if s == "RUNNING"), None)
    if first:
        out.append("NOW: %s, %s: %s. %s" % (first[0], first[1], first[2], {
            "FAILED": "Fix it; an [infrastructure] failure is retried with `--retry <step>` and nothing is re-frozen.",
            "NEEDS YOU": "See its detail above.",
            "RUNNING": "Run the release again to read it."}[first[2]]))
    elif all(s in ("PASSED", "CARRIED", "NOT ASKED") for _d, _p, s, _x in table):
        out.append("NOW: everything asked for has passed.")
    else:
        out.append("NOW: run the release again: the next step is ready.")
    out.append("")
    out.append("MACHINES (the box tools' own records; not a live question to the provider):")
    out += ["  " + m for m in machines(RC.EVIDENCE)]
    alarms = rebuilt_alarms(RC.EVIDENCE)
    if alarms:
        out.append("REBUILT LIBRARIES (tools/ops/unit_store.py THE ALARM):")
        out += ["  " + a for a in alarms]
    if freezes:
        out.append("EARLIER FREEZES of %s: %s" % (release.version, ", ".join(str(f.get("commit"))[:12] for f in freezes)))
    return out


def overlapped_wall(total):
    """The wall time of the steps of TOTAL {step: seconds}, overlaps counted once. Steps of one OVERLAP group run at
    the same time, so a group costs its longest member. A step that is in two groups (the Mac build runs beside the
    Linux build and then beside the gates) runs across both: the groups it joins cost the longer of that step and
    the sum of what the groups' other members cost one after the other. Every step in no group adds its own time."""
    groups = [[s for s in group if s in total] for group in OVERLAP]
    groups = [g for g in groups if g]
    wall, counted = 0, set()
    while groups:
        # one chain of groups joined by a shared step
        chain, rest = [groups[0]], groups[1:]
        grew = True
        while grew:
            grew = False
            for g in list(rest):
                if set(g) & set().union(*chain):
                    chain.append(g)
                    rest.remove(g)
                    grew = True
        groups = rest
        shared = {s for s in set().union(*chain) if sum(1 for g in chain if s in g) > 1}
        apart = sum(max((total[s] for s in g if s not in shared), default=0) for g in chain)
        wall += max(max((total[s] for s in shared), default=0), apart)
        counted.update(set().union(*chain))
    return wall + sum(v for s, v in total.items() if s not in counted)


def cost_lines(release):
    """THE COST of what is left (for --plan): each step that is not done, the machine it runs on, about how long (this
    tool's record, else the 0.9.1 number, else "no record yet"), and what overlaps. A carried part costs nothing: the
    lines of THE CARRY above say which parts those are and why the others run."""
    from . import fast_rows as FR
    RC = FR._module(release)
    steps = release.state.get("steps") or {}
    est = estimates(RC.EVIDENCE)
    left = [s for s in RC.STEPS if (steps.get(s) or {}).get("status") != "done"]
    out = ["", "THE COST of what is left (a carried part costs nothing; times are of earlier runs, not promises):"]
    total = {}
    for s in left:
        seconds, words = est.get(s, (None, "no record yet: the first run writes it"))
        out.append("  %-17s %-42s %s" % (s, MACHINE.get(s, "?"), ("about %s (%s)" % (span(seconds), words))
                                         if seconds is not None else words))
        if seconds is not None:
            total[s] = seconds
    if total:
        wall = overlapped_wall(total)
        out.append("  wall time of the steps with a record, overlaps counted once: about %s" % span(wall))
    out.append("  overlaps: " + "; ".join(" with ".join(g) for g in OVERLAP))
    out.append("  rented while they run: the CPU box (freeze-commit, build-linux), the NVIDIA pod and the AMD droplet "
               "(the gates; fast-pass when asked). Never an Apple machine: the Mac steps run on this Mac, and the Arm "
               "CPU column (cpu-runners) on GitHub's free standard macOS runner, which nobody rents.")
    return out
