#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE COMPILATION BOARD: what each library of the split C library costs to compile, per build (lane w57-board,
2026-12-13; the reviewer's priority 1: "measure compilation per library as a permanent board").

    compile_board.py board --log LOG [--log LOG ...] [--build DIR] [--job DIR] [--reach DIR] [--sha SHA]
                           [--host TEXT] [--stage lib-cpu] [--stage-end-s N] --out DIR [--latest]
    compile_board.py incremental [--board TSV] [--column "host identical"]
                           (--keys-base JSON --keys-head JSON | --base SHA --head SHA) [--workers N] [--budget-gib G]
    compile_board.py simulate --log LOG [--column "host identical"] [--workers N[,N...]] [--budget-gib G]

NO SECOND MEASUREMENT. The board measures nothing itself. It reads what a finished library build already left:
  * the build's log (a box job's logs/lib-cpu.log, the laptop's build-host.log / build-metal.log): capi_split's header
    line, one line per library (`capi_split: <unit> rc= <s>s peak= GiB (est ) user= sys= real= wait= bytes=`), its
    order line and its `wall=` line (tools/ops/compile_sched.py writes and reads these lines; a log written before
    the user/sys/wait fields existed gives the seconds and the peak, and the board shows "-" for the rest);
  * --build DIR, the directory the libraries were built into: a library's bytes when the line does not carry them,
    and, for the LAST build of the logs, the compiler's user and system seconds from logs/<unit>.log when the line
    does not carry them and that log is this compile's (same peak, real seconds within the line's);
  * --job DIR, a box job's results: busy_cores.txt (the job's busy cores every 60 s), time/<stage>.txt (the stage's
    wall, user and system seconds and peak, /usr/bin/time -v), command.log (the stage's wait for memory or the build
    lock, when the kept part of the log still holds its start line), notes.txt and SUMMARY.md (the box, the commit);
  * the lines each library compiles: --reach DIR/units.tsv (tools/ops/core_reach.py --out DIR) or --reach FILE (a
    checkout's committed tools/ops/core_reach_budget.tsv: the box jobs pass the one of the source they built), else
    the budget baseline of the checkout this tool is in (tracked lines).

`board` writes DIR/compile_board.tsv and DIR/compile_board.md: per library its wall seconds, peak memory, compiler
CPU seconds and utilisation (CPU over the compiler's real seconds), the seconds it waited for its turn, memory or a
worker, the seconds it waited for a compile slot (the laptop's build lock: the call's seconds less the compiler's
real seconds), its bytes, the lines it compiles and seconds per thousand lines; and per build the clean total (the sum
of the libraries' seconds: what one worker pays), the build's wall and its parts, the critical path, the tail (how
long only the last library still compiled) and the busy cores over time. One board holds every build of the logs it
was given (one per column: "host identical", "metal identical", ...).

WHERE THE BOARD LIVES. Every board is stored with its build's results (a box job writes <results>/compile-board/,
which goes to R2 and ~/mojolearn-evidence with the rest; tools/ops/cpu_box_checks_job.sh calls this tool when its
library stage ends). `--latest` also overwrites docs/build/latest/compile_board.{tsv,md}: ONE fixed path, never a
dated or sha-named file, written only by this tool. It is NOT test evidence in the sense of AGENTS.md "Test evidence
in the repository" (docs/tests/latest/ holds verdicts, one row per check, written only when every row passed, and no
row here is a verdict: a slow library is not a failing one), so it does not go there; it follows that section's FORM
(fixed path, overwritten in place, the tool is the only writer, history outside the repository) beside the other
build notes in docs/build/. A board is a record of a build that ran anyway: nothing is compiled to refresh it.
SECONDS ARE ONE MACHINE'S: the board names its host, and seconds of two boards from different hosts are not compared
(AGENTS.md "Times are compared only on the same box"); `incremental` prices a change in the seconds of the board it
is given, on that board's host.

`incremental`: the libraries a change invalidates and what rebuilding them costs. A library is invalidated when its
LIBRARY BUILD KEY differs between the two sides (tools/ops/core_reach.py library_build_keys: the key
tools/ops/check_tiers.py lib rebuilds by). The keys come from two JSON files (--keys-base / --keys-head: what
`core_reach.py --build-keys` writes, or a library store's build-keys.json record, whose "build" object is read), or
are computed for two commits (--base / --head): each commit's tools/, src/, packaging/, adapters/select and the pixi
pin are extracted with `git archive` into a temporary directory and THAT commit's own capi_split.stage and
core_reach.keys_from_tree compute its keys, the two commits side by side. Computed keys leave out the modules a build
writes and git never holds (core_reach.unbuilt_modules: no generator is run), the same on both sides, so they are
compared with each other and never with a store's record; a change that moves only a build-written table is not seen
by --base/--head (use the two stores' records for that). The cost is read from the board: each invalidated library's
seconds, their sum (one worker), the longest (all side by side) and the simulated wall at the board's workers and
memory (tools/ops/compile_sched.py simulate).

`simulate` (the reviewer's priority 5): a build's recorded seconds and peaks replayed by compile_sched.simulate under
the duration order capi_split now uses, the memory order it documented before, and the shortest-first order (the worst
the old thread race could produce), for each worker count: the wall, the tail and the idle worker seconds.

PARALLEL PLAN: `board` and `simulate` read a few small text files and a 26-row table (serial by nature: under a
second; --build stats one file per library); `incremental --base/--head` computes the two commits' keys in two
processes side by side, each of which stages and walks with core_reach's own pools on every core. Stdlib only.
The orchestrator runs this tool (lanes run nothing).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compile_sched  # noqa: E402  (the build's log lines and the simulation: one source)

LATEST_DIR = "docs/build/latest"
BOARD_TSV = "compile_board.tsv"
BOARD_MD = "compile_board.md"
BUDGET = "tools/ops/core_reach_budget.tsv"
COLUMNS = ("column", "library", "rc", "wall_s", "share", "peak_gib", "est_gib", "user_s", "sys_s", "cpu_s",
           "utilisation", "wait_s", "lock_s", "bytes", "lines", "core_lines", "s_per_kline")
#: a unit log is taken for a line's compile when its peak is the line's (the line prints one decimal) and its real
#: seconds are within the line's seconds (the line's include a compile slot's wait; one second of rounding)
LOG_PEAK_TOLERANCE_GIB = 0.06
#: and when it is not newer than the column's library by more than this (the compiler writes the library, then exits
#: and /usr/bin/time ends the log; the build's later passes only make the library newer). Another column's compile
#: of the unit ends its log after the rest of this column's build, the next build's staging and that compile itself
LOG_AFTER_LIBRARY_S = 15.0


# ---------------------------------------------------------------- reading what a build left

def read_lines(path):
    """{library: (lines, src/core lines or -1)} of a core_reach table: units.tsv (`library files lines core_files
    core_lines ...`) or the budget baseline (`library lines core_lines other_lines`); {} when the file is not one."""
    out, header = {}, None
    if not path or not Path(path).is_file():
        return out
    for raw in Path(path).read_text(errors="replace").splitlines():
        if raw.startswith("#") or not raw.strip():
            continue
        cols = raw.split("\t")
        if header is None:
            header = cols
            if "library" not in header or "lines" not in header:
                return {}
            continue
        try:
            core = int(cols[header.index("core_lines")]) if "core_lines" in header else -1
            out[cols[header.index("library")]] = (int(cols[header.index("lines")]), core)
        except (ValueError, IndexError):
            continue
    return out


def library_file(build_dir, target, mode, unit):
    """The library of `unit` in a build directory (tools/ops/capi_split.py `build`'s names), or None."""
    stem = "libmojolearn_core" if unit == "front" else "libmojolearn_unit_" + unit
    stem += "" if target == "host" else "_%s_%s" % (target, mode)
    for ext in (".so", ".dylib"):
        path = Path(build_dir) / (stem + ext)
        if path.is_file():
            return path
    return None


_TIME_V = {"user_s": re.compile(r"User time \(seconds\): ([0-9.]+)"),
           "sys_s": re.compile(r"System time \(seconds\): ([0-9.]+)"),
           "percent": re.compile(r"Percent of CPU this job got: ([0-9.]+)%"),
           "max_rss_kb": re.compile(r"Maximum resident set size \(kbytes\): (\d+)")}
_ELAPSED = re.compile(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)")


def parse_time_v(text):
    """A /usr/bin/time -v report (a box job's time/<stage>.txt): {"elapsed_s", "user_s", "sys_s", "percent",
    "max_rss_kb"}, a field it does not hold left out."""
    out = {}
    for key, pattern in _TIME_V.items():
        got = pattern.search(text)
        if got:
            out[key] = float(got.group(1))
    got = _ELAPSED.search(text)
    if got:
        seconds = 0.0
        for part in got.group(1).split(":"):
            seconds = seconds * 60.0 + float(part)
        out["elapsed_s"] = seconds
    return out


def read_job(job_dir, stage):
    """What a box job's results say about its library stage: {"busy": [busy cores every 60 s], "time": parse_time_v of
    time/<stage>.txt, "waited_s" (the stage's wait for memory or the build lock, -1 when command.log's kept part does
    not hold its start line), "host", "cores" (-1 unknown), "sha"}."""
    job = Path(job_dir)
    out = {"busy": [], "time": {}, "waited_s": -1, "host": "", "cores": -1, "sha": ""}
    busy = job / "busy_cores.txt"
    if busy.is_file():
        for raw in busy.read_text(errors="replace").split():
            try:
                out["busy"].append(float(raw))
            except ValueError:
                continue
    timed = job / "time" / (stage + ".txt")
    if timed.is_file():
        out["time"] = parse_time_v(timed.read_text(errors="replace"))
    command = job / "command.log"
    if command.is_file():
        got = re.search(r"\] start %s \(.*?waited (\d+) s" % re.escape(stage), command.read_text(errors="replace"))
        if got:
            out["waited_s"] = int(got.group(1))
    for name in ("notes.txt", "native/notes.txt"):
        notes = job / name
        if notes.is_file():
            got = re.search(r"^box: ([^,]+), (\d+) cores, (\d+) GiB", notes.read_text(errors="replace"), re.M)
            if got:
                out["host"] = "%s, %s cores, %s GiB" % got.groups()
                out["cores"] = int(got.group(2))
                break
    summary = job / "SUMMARY.md"
    if summary.is_file():
        got = re.search(r"^- source ([0-9a-f]{7,40})", summary.read_text(errors="replace"), re.M)
        if got:
            out["sha"] = got.group(1)
    return out


# ---------------------------------------------------------------- the rows and the build's figures

def unit_rows(build, lines, build_dir=None, unit_logs=False):
    """One row per library of a parsed build (compile_sched.parse_log), COLUMNS' keys; -1 for what is not known.
    `unit_logs`: fill a missing user/sys/real from <build_dir>/logs/<unit>.log when that log is this compile's."""
    total = float(sum(u["seconds"] for u in build["units"])) or 1.0
    rows = []
    for u in build["units"]:
        user, sys_s, real = u["user_s"], u["sys_s"], u["real_s"]
        if unit_logs and build_dir and user < 0:
            log = Path(build_dir) / "logs" / (u["unit"] + ".log")
            built = library_file(build_dir, build["target"], build["mode"], u["unit"])
            # another column built into this directory later writes the same logs/<unit>.log: a log newer than this
            # column's library is that other compile's (host formats and metal formats of 684438c419: both 22 s, both
            # 0.9 GiB, so the peak and the seconds alone would have taken one for the other)
            stale = built is not None and log.is_file() and (
                log.stat().st_mtime > built.stat().st_mtime + LOG_AFTER_LIBRARY_S)
            if log.is_file() and not stale:
                used = compile_sched.usage(log.read_text(errors="replace"))
                same_peak = u["peak_gib"] >= 0 and abs(used["peak_gib"] - u["peak_gib"]) <= LOG_PEAK_TOLERANCE_GIB
                if used["user_s"] >= 0 and same_peak and 0 <= used["real_s"] <= u["seconds"] + 1:
                    user, sys_s, real = used["user_s"], used["sys_s"], used["real_s"]
        cpu = user + sys_s if user >= 0 and sys_s >= 0 else -1.0
        over = real if real > 0 else float(u["seconds"])
        size = u["bytes"]
        if size < 0 and build_dir and u["rc"] == 0:
            path = library_file(build_dir, build["target"], build["mode"], u["unit"])
            size = path.stat().st_size if path is not None else -1
        n_lines, n_core = lines.get(u["unit"], (-1, -1))
        rows.append({
            "column": "%s %s" % (build["target"], build["mode"]), "library": u["unit"], "rc": u["rc"],
            "wall_s": u["seconds"], "share": u["seconds"] / total, "peak_gib": u["peak_gib"], "est_gib": u["est_gib"],
            "user_s": user, "sys_s": sys_s, "cpu_s": cpu,
            "utilisation": cpu / over if cpu >= 0 and over > 0 else -1.0,
            "wait_s": u["wait_s"], "lock_s": max(0.0, u["seconds"] - real) if real >= 0 else -1.0,
            "bytes": int(size), "lines": n_lines, "core_lines": n_core,
            "s_per_kline": u["seconds"] * 1000.0 / n_lines if n_lines > 0 else -1.0,
        })
    return rows


def ends_of(build, rows):
    """({library: the second within the compiles at which it ended}, the basis in words), or ({}, why not). Known
    from each library's recorded wait; else, when the build had as many workers as libraries and their peaks fitted
    its memory together, every library started at once; else, with one worker, one after another in the log's order."""
    if rows and all(r["wait_s"] >= 0 for r in rows):
        return {r["library"]: r["wait_s"] + r["wall_s"] for r in rows}, "each library's recorded wait"
    peaks = sum(max(0.0, r["peak_gib"]) for r in rows)
    if rows and build["workers"] >= len(rows) and build["gib"] >= peaks:
        return ({r["library"]: float(r["wall_s"]) for r in rows},
                "no wait recorded; %d workers for %d libraries and %.0f GiB of peaks within %d GiB: all started together"
                % (build["workers"], len(rows), peaks, build["gib"]))
    if rows and build["workers"] == 1:
        out, at = {}, 0.0
        for r in rows:  # the log's order is the order the libraries ended
            at += r["wall_s"]
            out[r["library"]] = at
        return out, "no wait recorded; one worker: one library after another, in the log's order"
    return {}, "no wait recorded and fewer workers than libraries: the starts are not known"


def build_figures(build, rows, job=None, stage_end_s=-1):
    """The figures of one build beyond its rows: {"column", "status", "libraries", "clean_total_s", "wall_s" and
    "wall_from", "prepare_s", "compile_s", "finish_s", "cpu_s" and "cpu_from", "utilisation", "last", "last_end_s",
    "next", "tail_s", "ends_basis", "critical_path", "stage" (the job's stage: elapsed, user, sys, percent, waited),
    "running" (libraries compiling every 60 s, [] when the starts are not known), "busy", "busy_window" ((first, last)
    sample of the stage within the job's busy series, or None)}."""
    job = job or {}
    clean = float(sum(r["wall_s"] for r in rows))
    wall = build["wall"]
    stage = dict(job.get("time", {}), waited_s=job.get("waited_s", -1))
    fig = {"column": "%s %s" % (build["target"], build["mode"]), "status": build["status"] or "unfinished",
           "libraries": len(rows), "clean_total_s": clean, "workers": build["workers"], "cores": build["cores"],
           "gib": build["gib"], "peaks": build["peaks"], "order": build["order"], "order_by": build["order_by"],
           "prepare_s": wall.get("prepare", -1.0), "compile_s": wall.get("compile", -1.0),
           "finish_s": wall.get("finish", -1.0), "stage": stage, "busy": job.get("busy", []), "busy_window": None}
    if wall.get("wall", -1.0) >= 0:
        fig["wall_s"], fig["wall_from"] = wall["wall"], "the build's wall= line"
    elif "elapsed_s" in stage:
        fig["wall_s"], fig["wall_from"] = stage["elapsed_s"], "the job stage's /usr/bin/time (staging and checks included)"
    elif build["workers"] == 1:
        fig["wall_s"], fig["wall_from"] = clean, "one worker: the sum of the libraries (staging and checks not recorded)"
    else:
        fig["wall_s"], fig["wall_from"] = -1.0, "not recorded"
    known = [r["cpu_s"] for r in rows if r["cpu_s"] >= 0]
    if known and len(known) == len(rows):
        fig["cpu_s"], fig["cpu_from"] = float(sum(known)), "the libraries' compilers (user + system)"
        fig["utilisation"] = fig["cpu_s"] / clean if clean > 0 else -1.0
    elif "user_s" in stage:
        fig["cpu_s"] = stage["user_s"] + stage.get("sys_s", 0.0)
        fig["cpu_from"] = "the job stage's /usr/bin/time (staging, audits and checks included)"
        fig["utilisation"] = fig["cpu_s"] / clean if clean > 0 else -1.0
    else:
        fig["cpu_s"], fig["cpu_from"], fig["utilisation"] = -1.0, "not recorded", -1.0
    ends, basis = ends_of(build, rows)
    fig["ends_basis"] = basis
    fig["last"], fig["last_end_s"], fig["next"], fig["tail_s"], fig["running"] = "", -1.0, "", -1.0, []
    longest = max(rows, key=lambda r: (r["wall_s"], r["library"])) if rows else None
    if ends:
        ranked = sorted(ends, key=lambda n: (ends[n], n))
        fig["last"], fig["last_end_s"] = ranked[-1], ends[ranked[-1]]
        by_name = {r["library"]: r for r in rows}
        if build["workers"] != 1 and len(ranked) > 1:
            fig["next"], fig["tail_s"] = ranked[-2], ends[ranked[-1]] - ends[ranked[-2]]
        starts = {n: ends[n] - by_name[n]["wall_s"] for n in ends}
        fig["running"] = compile_sched.running_series(starts, ends, 60.0)
        last = by_name[ranked[-1]]
        parts = []
        if fig["prepare_s"] >= 0:
            parts.append("prepare %d s" % fig["prepare_s"])
        parts.append("%s (started at %d s, compiled %d s)" % (last["library"], starts[ranked[-1]], last["wall_s"]))
        if fig["finish_s"] >= 0:
            parts.append("seams, record and checks %d s" % fig["finish_s"])
        fig["critical_path"] = " > ".join(parts)
    elif longest is not None:
        fig["critical_path"] = "at least %s (%d s, the longest library); the starts are not known" % (
            longest["library"], longest["wall_s"])
    else:
        fig["critical_path"] = "no library line"
    elapsed = stage.get("elapsed_s", -1.0)
    if stage_end_s >= 0 and elapsed >= 0 and fig["busy"]:
        first = max(0, int((stage_end_s - elapsed) // 60))
        last_sample = min(len(fig["busy"]) - 1, int(stage_end_s // 60))
        if last_sample >= first:
            fig["busy_window"] = (first, last_sample)
    return fig


# ---------------------------------------------------------------- the two files

def _n(value, form="%d"):
    return "-" if value is None or value < 0 else form % value


def board_tsv(meta, builds):
    """compile_board.tsv: `# key<TAB>value` lines of the board (sha, host, logs, lines source), then per build
    `# build<TAB><column><TAB>key<TAB>value` lines and, under one header, a row per library, the longest first."""
    out = ["# THE COMPILATION BOARD (tools/ops/compile_board.py). One row per library of each build; -1: not recorded.",
           "# Seconds are this host's; they are not compared with another host's board."]
    out += ["# %s\t%s" % (key, meta[key]) for key in ("sha", "host", "logs", "lines_from") if meta.get(key)]
    for fig, _rows in builds:
        for key in ("status", "libraries", "workers", "cores", "gib", "peaks", "clean_total_s", "wall_s", "wall_from",
                    "prepare_s", "compile_s", "finish_s", "cpu_s", "cpu_from", "utilisation", "last", "last_end_s",
                    "next", "tail_s", "ends_basis", "critical_path", "order_by"):
            value = fig.get(key, "")
            out.append("# build\t%s\t%s\t%s" % (fig["column"], key, ("%.3f" % value) if isinstance(value, float) else value))
        if fig["order"]:
            out.append("# build\t%s\torder\t%s" % (fig["column"], " ".join(fig["order"])))
        for key in ("elapsed_s", "user_s", "sys_s", "percent", "max_rss_kb", "waited_s"):
            if key in fig["stage"] and fig["stage"][key] >= 0:
                value = float(fig["stage"][key])
                out.append("# build\t%s\tstage_%s\t%s" % (fig["column"], key,
                                                         ("%d" % value) if value.is_integer() else ("%g" % value)))
        if fig["running"]:
            out.append("# build\t%s\trunning_every_60s\t%s" % (fig["column"], " ".join(str(v) for v in fig["running"])))
        if fig["busy"]:
            out.append("# build\t%s\tjob_busy_cores_every_60s\t%s" % (fig["column"], " ".join("%g" % v for v in fig["busy"])))
        if fig["busy_window"]:
            out.append("# build\t%s\tstage_busy_samples\t%d %d" % ((fig["column"],) + fig["busy_window"]))
    out.append("\t".join(COLUMNS))
    for _fig, rows in builds:
        for r in sorted(rows, key=lambda r: (-r["wall_s"], r["library"])):
            cells = []
            for key in COLUMNS:
                value = r[key]
                cells.append(("%.3f" % value) if isinstance(value, float) else str(value))
            out.append("\t".join(cells))
    return "\n".join(out) + "\n"


def _busy_lines(busy, cores, window):
    out = []
    for at in range(0, len(busy), 10):
        out.append("    minute %3d: %s" % (at, " ".join("%4.1f" % v for v in busy[at:at + 10])))
    mean = sum(busy) / len(busy)
    line = "- busy cores of the whole job, every 60 s%s: mean %.1f, max %.1f, %d samples" % (
        " (of %d)" % cores if cores > 0 else "", mean, max(busy), len(busy))
    if window:
        part = busy[window[0]:window[1] + 1]
        line += "; the library stage is samples %d to %d: mean %.1f, min %.1f" % (
            window[0], window[1], sum(part) / len(part), min(part))
        if cores > 0:
            line += ", %d of %d under half the cores" % (len([v for v in part if v < cores / 2.0]), len(part))
    return [line] + out


def board_md(meta, builds):
    """compile_board.md: the short reading of the same figures."""
    out = ["# Compilation board", "",
           "What each library of the split C library costs to compile. Written by `tools/ops/compile_board.py` from a "
           "finished build's own log; overwritten by the next board. Seconds are this host's and are not compared with "
           "another host's.", ""]
    for key, label in (("sha", "source"), ("host", "host"), ("logs", "read from"), ("lines_from", "lines from")):
        if meta.get(key):
            out.append("- %s: %s" % (label, meta[key]))
    for fig, rows in builds:
        out += ["", "## %s: %d libraries, %s" % (fig["column"], fig["libraries"], fig["status"]), ""]
        out.append("- clean total (the sum of the libraries' seconds; what one worker pays): %s s" % _n(fig["clean_total_s"]))
        parts = ""
        if fig["prepare_s"] >= 0:
            parts = " (prepare %d s, compiles %d s, seams, record and checks %d s)" % (
                fig["prepare_s"], fig["compile_s"], fig["finish_s"])
        out.append("- build wall: %s s%s; from %s" % (_n(fig["wall_s"]), parts, fig["wall_from"]))
        out.append("- up to %s compiles at once, %s cores allowed, %s GiB for compiles, peaks %s"
                   % (_n(fig["workers"]), _n(fig["cores"]), fig["gib"], fig["peaks"]))
        out.append("- compiler CPU: %s s, %s of the libraries' seconds; from %s"
                   % (_n(fig["cpu_s"]), _n(fig["utilisation"] * 100.0 if fig["utilisation"] >= 0 else -1, "%.0f%%"),
                      fig["cpu_from"]))
        stage = fig["stage"]
        if "elapsed_s" in stage:
            out.append("- the job's stage: %d s wall, %s s user, %s s system, %s; waited %s s for memory or the build lock"
                       % (stage["elapsed_s"], _n(stage.get("user_s", -1)), _n(stage.get("sys_s", -1)),
                          _n(stage.get("percent", -1), "%d%% of one core"), _n(stage.get("waited_s", -1))))
        out.append("- critical path: %s" % fig["critical_path"])
        if fig["tail_s"] >= 0:
            out.append("- tail: only %s still compiled for the last %d s (the library before it, %s, ended then); "
                       "basis: %s" % (fig["last"], fig["tail_s"], fig["next"], fig["ends_basis"]))
        else:
            out.append("- tail: not applicable or not known (%s)" % fig["ends_basis"])
        if fig["order"]:
            out.append("- start order (%s): %s" % (fig["order_by"], " ".join(fig["order"])))
        if fig["running"]:
            out.append("- libraries compiling, every 60 s: %s" % " ".join(str(v) for v in fig["running"]))
        if fig["busy"]:
            out += _busy_lines(fig["busy"], fig["cores"], fig["busy_window"])
        out += ["", "| library | rc | wall s | share | peak GiB | cpu s | util | wait s | lock s | MiB | lines | s/kline |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (-r["wall_s"], r["library"])):
            out.append("| %s | %d | %d | %.1f%% | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["library"], r["rc"], r["wall_s"], r["share"] * 100.0, _n(r["peak_gib"], "%.1f"), _n(r["cpu_s"]),
                _n(r["utilisation"] * 100.0 if r["utilisation"] >= 0 else -1, "%.0f%%"), _n(r["wait_s"]),
                _n(r["lock_s"]), _n(r["bytes"] / 1048576.0 if r["bytes"] >= 0 else -1, "%.1f"), _n(r["lines"]),
                _n(r["s_per_kline"], "%.2f")))
    out += ["", "wall s: the compile call's seconds (with a compile slot's wait on the laptop). cpu s: the compiler's "
            "user + system seconds; util: cpu over the compiler's real seconds (one compiler thread: 100% is one busy "
            "core). wait s: before its start (its turn, its memory, a worker). lock s: the wait for a compile slot. "
            "\"-\": this build did not record it."]
    return "\n".join(out) + "\n"


def read_board(path):
    """A compile_board.tsv back: ({column: {library: row dict of floats/strings}}, {column: {key: text}} of its
    `# build` lines)."""
    rows, figures, header = {}, {}, None
    for raw in Path(path).read_text(errors="replace").splitlines():
        cols = raw.split("\t")
        if raw.startswith("# build\t") and len(cols) >= 4:
            figures.setdefault(cols[1], {})[cols[2]] = cols[3]
            continue
        if raw.startswith("#") or not raw.strip():
            continue
        if header is None:
            header = cols
            continue
        if len(cols) != len(header):
            continue
        row = dict(zip(header, cols))
        rows.setdefault(row["column"], {})[row["library"]] = row
    return rows, figures


def cmd_board(a):
    logs = [Path(p) for p in a.log]
    builds = []
    for log in logs:
        if not log.is_file():
            print("compile_board: no log at %s" % log)
            return 2
        builds += compile_sched.parse_log(log.read_text(errors="replace"))
    builds = [b for b in builds if b["units"]]
    if not builds:
        print("compile_board: no split build in %s (no `capi_split: <unit> rc=` line: nothing was compiled); no board "
              "written" % ", ".join(str(p) for p in logs))
        return 0
    # --reach: a core_reach.py --out directory (its units.tsv) or one such table (a checkout's budget baseline)
    lines_path = str(REPO / BUDGET)
    if a.reach:
        lines_path = str(Path(a.reach) / "units.tsv") if Path(a.reach).is_dir() else a.reach
    lines = read_lines(lines_path)
    job = read_job(a.job, a.stage) if a.job else {}
    meta = {"sha": a.sha or job.get("sha", ""), "host": a.host or job.get("host", ""),
            "logs": ", ".join(p.name for p in logs),
            "lines_from": ("%s (tools/ops/core_reach.py)" % lines_path) if lines else ""}
    out_builds = []
    for i, build in enumerate(builds):
        rows = unit_rows(build, lines, a.build or None, unit_logs=(i == len(builds) - 1))
        # the job's figures describe its one library stage: they go with a single build, never smeared over several
        fig = build_figures(build, rows, job if len(builds) == 1 else None, a.stage_end_s)
        out_builds.append((fig, rows))
    targets = [Path(a.out)] + ([Path(a.latest_dir) if a.latest_dir else REPO / LATEST_DIR] if a.latest or a.latest_dir else [])
    for target in targets:
        target.mkdir(parents=True, exist_ok=True)
        (target / BOARD_TSV).write_text(board_tsv(meta, out_builds))
        (target / BOARD_MD).write_text(board_md(meta, out_builds))
    for fig, _rows in out_builds:
        print("compile_board: %s: %d libraries, clean total %d s, wall %s s, tail %s s (%s)"
              % (fig["column"], fig["libraries"], fig["clean_total_s"], _n(fig["wall_s"]), _n(fig["tail_s"]),
                 fig["last"] or "last library not known"))
    print("compile_board: written to %s" % ", ".join(str(t) for t in targets))
    return 0


# ---------------------------------------------------------------- the incremental view

def read_keys(path):
    """{library: build key} of a `core_reach.py --build-keys` file, or of a library store's build-keys.json record
    (its "build" object)."""
    doc = json.loads(Path(path).read_text())
    if isinstance(doc.get("build"), dict):
        doc = doc["build"]
    return {str(k): str(v) for k, v in doc.items() if isinstance(v, str)}


def invalidated(base, head):
    """(libraries whose key differs or that are new at head, libraries only at base), each sorted, the front first."""
    moved = sorted(n for n in head if base.get(n) != head[n])
    moved = (["front"] if "front" in moved else []) + [n for n in moved if n != "front"]
    return moved, sorted(n for n in base if n not in head)


def cost(moved, board_rows, workers, budget_gib):
    """What rebuilding `moved` costs by a board's rows ({library: row}): {"known" [(library, seconds)], "unpriced"
    [libraries the board has no row for], "sum_s" (one worker), "longest_s" (all side by side), "wall_s" and "tail_s"
    (compile_sched.simulate at `workers` and `budget_gib`, the duration order), "clean_total_s" (the board's)}."""
    known = [(n, float(board_rows[n]["wall_s"])) for n in moved if n in board_rows]
    units = {n: (s, max(0.0, float(board_rows[n]["peak_gib"]))) for n, s in known}
    need = {n: units[n][1] for n in units}
    sim = compile_sched.simulate(units, compile_sched.order(list(units), need, {n: units[n][0] for n in units}),
                                 max(1, workers), budget_gib)
    return {"known": known, "unpriced": [n for n in moved if n not in board_rows],
            "sum_s": sum(s for _n2, s in known), "longest_s": max([s for _n2, s in known], default=0.0),
            "wall_s": sim["wall_s"], "tail_s": sim["tail_s"],
            "clean_total_s": sum(float(r["wall_s"]) for r in board_rows.values())}


#: run by THAT commit's interpreter path set: its own capi_split and core_reach stage its tree and key it (module note)
_KEYS_OF_A_TREE = r"""
import json, shutil, sys, tempfile
from pathlib import Path
root = sys.argv[1]
sys.path.insert(0, root + "/tools")
sys.path.insert(0, root + "/tools/ops")
import capi_split, core_reach
m = capi_split.load_map()
tree = Path(tempfile.mkdtemp(prefix="compile_board_keys_")).resolve()
try:
    roots = capi_split.stage(m, tree, unbuilt=core_reach.unbuilt_modules())
    # a commit older than the fast-only rule has no identical_key_skip and takes no `skip`
    rule = getattr(capi_split, "identical_key_skip", None)
    left = {"skip": rule(tree, sys.argv[3], capi_split.target_flags(sys.argv[2], sys.argv[3]))} if rule else {}
    keys = core_reach.keys_from_tree(tree, roots, core_reach.build_common(sys.argv[2], sys.argv[3]),
                                     capi_split.fanout.cores_allowed(), **left)
finally:
    shutil.rmtree(tree, ignore_errors=True)
Path(sys.argv[4]).write_text(json.dumps({k: v["key"] for k, v in keys.items()}, indent=1, sort_keys=True) + "\n")
"""
ARCHIVE_PATHS = ("src", "tools", "packaging", "adapters/select", "pixi.toml", "pixi.lock")


def keys_of_commit(repo, sha, target, mode, work):
    """{library: build key of tracked source} of commit `sha` (module note `incremental`): extracted with git archive
    into `work`/<sha>, keyed by that commit's own tools. Raises RuntimeError with the failing step's last lines."""
    dest = Path(work) / sha
    dest.mkdir(parents=True)
    paths = [p for p in ARCHIVE_PATHS
             if subprocess.run(["git", "-C", str(repo), "cat-file", "-e", "%s:%s" % (sha, p)],
                               capture_output=True).returncode == 0]
    archive = subprocess.Popen(["git", "-C", str(repo), "archive", sha, "--"] + paths, stdout=subprocess.PIPE)
    untar = subprocess.run(["tar", "-x", "-C", str(dest)], stdin=archive.stdout, capture_output=True, text=True)
    archive.stdout.close()
    if archive.wait() != 0 or untar.returncode != 0:
        raise RuntimeError("git archive %s failed: %s" % (sha, untar.stderr.strip()[-400:]))
    out = Path(work) / (sha + ".keys.json")
    run = subprocess.run([sys.executable, "-c", _KEYS_OF_A_TREE, str(dest), target, mode, str(out)],
                         capture_output=True, text=True, cwd=str(dest))
    if run.returncode != 0 or not out.is_file():
        raise RuntimeError("the build keys of %s could not be computed by its own tools (a commit before "
                           "core_reach.keys_from_tree / capi_split.stage(unbuilt=), or a tree that does not stage):\n%s"
                           % (sha, "\n".join((run.stderr or run.stdout).strip().splitlines()[-8:])))
    return read_keys(out)


def cmd_incremental(a):
    board_path = Path(a.board) if a.board else REPO / LATEST_DIR / BOARD_TSV
    if not board_path.is_file():
        print("compile_board: no board at %s (write one: compile_board.py board ... --latest)" % board_path)
        return 2
    rows, figures = read_board(board_path)
    column = a.column or (sorted(rows)[0] if len(rows) == 1 else "host identical")
    if column not in rows:
        print("compile_board: the board has no build of column %r (it has: %s)" % (column, ", ".join(sorted(rows))))
        return 2
    if a.keys_base and a.keys_head:
        base, head, how = read_keys(a.keys_base), read_keys(a.keys_head), "the two key files"
    elif a.base and a.head:
        target, _space, mode = column.partition(" ")
        work = Path(tempfile.mkdtemp(prefix="compile_board_inc_"))
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:  # two commits, two processes
                jobs = [pool.submit(keys_of_commit, REPO, sha, target, mode or "identical", work)
                        for sha in (a.base, a.head)]
                base, head = jobs[0].result(), jobs[1].result()
        except RuntimeError as problem:
            print("compile_board: %s" % problem)
            return 2
        finally:
            shutil.rmtree(work, ignore_errors=True)
        how = "the build keys of tracked source at %s and %s (build-written tables left out on both sides)" % (a.base, a.head)
    else:
        print("compile_board: give --keys-base and --keys-head, or --base and --head")
        return 2
    moved, gone = invalidated(base, head)
    fig = figures.get(column, {})
    workers = a.workers or int(float(fig.get("workers", "1") or 1))
    workers = workers if workers > 0 else 1
    budget = a.budget_gib if a.budget_gib is not None else float(fig.get("gib", "0") or 0)
    if budget <= 0:
        budget = float("inf")
    got = cost(moved, rows[column], workers, budget)
    print("compile_board incremental: %s; column %s; board %s" % (how, column, board_path))
    print("invalidated: %d of %d libraries%s" % (len(moved), len(head), ": " + " ".join(moved) if moved else ""))
    if gone:
        print("no longer built at head: %s" % " ".join(gone))
    for name, seconds in sorted(got["known"], key=lambda kv: (-kv[1], kv[0])):
        print("  %-14s %6d s" % (name, seconds))
    if got["unpriced"]:
        print("  not on the board (no seconds; new libraries): %s" % " ".join(got["unpriced"]))
    share = 100.0 * got["sum_s"] / got["clean_total_s"] if got["clean_total_s"] > 0 else 0.0
    print("cost by the board's seconds: %d s for one worker (%.0f%% of the clean total %d s); %d s when all compile "
          "side by side (the longest); %d s simulated at %d workers within %s GiB (tail %d s)"
          % (got["sum_s"], share, got["clean_total_s"], got["longest_s"], got["wall_s"], workers,
             "any" if budget == float("inf") else "%g" % budget, got["tail_s"]))
    return 0


# ---------------------------------------------------------------- the simulation of the order

def orders(units):
    """{name of the order: the sequence} over {unit: (seconds, peak GiB)}: the duration order capi_split uses, the
    memory order it documented before, and shortest first (the worst the old thread race could produce)."""
    need = {n: units[n][1] for n in units}
    took = {n: units[n][0] for n in units}
    return {"duration": compile_sched.order(list(units), need, took),
            "memory": compile_sched.order(list(units), need, {}),
            "shortest-first": sorted(units, key=lambda n: (took[n], n))}


def simulation_lines(units, worker_counts, budget_gib):
    """The table of `simulate`: per worker count and order, the wall, the tail and the idle worker seconds."""
    out = ["workers  order            wall_s  tail_s  idle_worker_s  last"]
    for workers in worker_counts:
        for name, sequence in orders(units).items():
            sim = compile_sched.simulate(units, sequence, workers, budget_gib)
            out.append("%7d  %-15s %7d %7d %14d  %s" % (workers, name, sim["wall_s"], sim["tail_s"],
                                                       sim["idle_worker_s"], sim["last"]))
    return out


def cmd_simulate(a):
    builds = [b for b in compile_sched.parse_log(Path(a.log).read_text(errors="replace")) if b["units"]]
    if a.column:
        builds = [b for b in builds if "%s %s" % (b["target"], b["mode"]) == a.column]
    if not builds:
        print("compile_board: no split build%s in %s" % (" of column %r" % a.column if a.column else "", a.log))
        return 2
    build = builds[-1]
    # a library's duration is the figure the build's order ranks it by (compile_sched.compiler_seconds, one compiler
    # thread as every build runs: the compiler's own seconds when the line carries them, never a compile slot's wait;
    # else the line's seconds); its memory is its measured peak
    units = {u["unit"]: (compile_sched.compiler_seconds(u["seconds"], u["real_s"], u["user_s"], u["sys_s"])[0],
                         max(0.0, u["peak_gib"]))
             for u in build["units"] if u["rc"] == 0}
    budget = a.budget_gib if a.budget_gib is not None else float(build["gib"])
    note = ""
    if budget <= 0:
        budget, note = float("inf"), " (the build's own reading was %d GiB: no memory limit simulated)" % build["gib"]
    counts = [int(w) for w in a.workers.split(",") if w] if a.workers else sorted(
        {1, 2, 4, 8, 16, len(units), max(1, build["workers"])})
    print("compile_board simulate: %s %s, %d libraries, %d s in all, the longest %d s; memory for compiles %s GiB%s"
          % (build["target"], build["mode"], len(units), sum(s for s, _g in units.values()),
             max([s for s, _g in units.values()], default=0), "any" if budget == float("inf") else "%g" % budget, note))
    for line in simulation_lines(units, counts, budget):
        print(line)
    print("tail_s: how long only the last library still compiles. idle_worker_s: worker seconds with nothing to "
          "compile. When the wall equals the longest library, no order can shorten it: only a shorter library can.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board", help="write the board of a finished build from its log")
    b.add_argument("--log", action="append", required=True, help="a build log with capi_split's lines (repeatable)")
    b.add_argument("--build", default="", help="the directory the libraries were built into (bytes, unit logs)")
    b.add_argument("--job", default="", help="a box job's results directory (busy_cores.txt, time/, command.log)")
    b.add_argument("--stage", default="lib-cpu", help="the job's library stage (time/<stage>.txt)")
    b.add_argument("--stage-end-s", type=int, default=-1,
                   help="seconds from the job's start to the stage's end (places the stage in the busy series)")
    b.add_argument("--reach", default="", help="a core_reach.py --out directory (its units.tsv) or one such table; "
                   "default this checkout's budget baseline (%s)" % BUDGET)
    b.add_argument("--sha", default="")
    b.add_argument("--host", default="")
    b.add_argument("--out", required=True, help="the directory compile_board.tsv and compile_board.md are written to")
    b.add_argument("--latest", action="store_true", help="also overwrite %s/ in this checkout" % LATEST_DIR)
    b.add_argument("--latest-dir", default="", help="the fixed directory to overwrite instead of %s" % LATEST_DIR)
    i = sub.add_parser("incremental", help="the libraries a change invalidates and their seconds on the board")
    i.add_argument("--board", default="", help="a compile_board.tsv (default %s/%s)" % (LATEST_DIR, BOARD_TSV))
    i.add_argument("--column", default="", help='the build of the board, e.g. "host identical"')
    i.add_argument("--keys-base", default="")
    i.add_argument("--keys-head", default="")
    i.add_argument("--base", default="", help="a commit (with --head): keys of tracked source computed for both")
    i.add_argument("--head", default="")
    i.add_argument("--workers", type=int, default=0, help="0: the board's")
    i.add_argument("--budget-gib", type=float, default=None, help="default: the board's")
    s = sub.add_parser("simulate", help="a build's seconds and peaks replayed under each start order")
    s.add_argument("--log", required=True)
    s.add_argument("--column", default="")
    s.add_argument("--workers", default="", help="comma list; default 1,2,4,8,16, the libraries and the build's own")
    s.add_argument("--budget-gib", type=float, default=None, help="default: the build's own reading")
    a = ap.parse_args(argv)
    return {"board": cmd_board, "incremental": cmd_incremental, "simulate": cmd_simulate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
