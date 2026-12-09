#!/usr/bin/env python3
"""Fan-out compile check of the C library: every error of every module in one round.

Why. `tools/ops/capi_build.sh` compiles ONE root (capi/mojolearn_core_capi.mojo), and the compiler stops at the first
stage that has an error (parsing, then types, then the lifetime pass, then code generation). One error in one module
therefore hides every later-stage error of every other module, and a build round of about twenty minutes reports one
stage's worth (2026-12-08: round 1 gave 23 parsing and type errors, round 2 the 11 lifetime errors that had been there
all along). This tool compiles the modules the root reaches as SEPARATE roots, side by side, so a module's errors are
hidden only by errors in its own imports.

What it does.
  1. writes the generated sources and stages the closure exactly as capi_build.sh does (one staged tree, read by all);
  2. walks the import graph from the root and takes as units the modules within --depth imports of it (default 2:
     the root's own imports and theirs; the dispatch tables sit at depth 1, the family modules at depth 2), smallest
     closure first, without the hubs (a module that reaches more than --hub-fraction of the whole closure costs as
     much as the full build's front end and hides errors the same way);
  3. compiles each unit as its own shared library at -O0 with one compiler thread, --workers at a time;
  4. writes one log per unit, then `errors.txt` (each distinct error once, with the units that reported it),
     `units.tsv` (unit, exit code, seconds, error count) and `summary.json`; prints one summary line.

It is a compile check only. An -O0 image is never loaded, run or kept (AGENTS.md "Compiles"), and a clean fan-out is
not the build: errors that exist only in the whole library (the export table, a symbol defined twice) still need
capi_build.sh, which stays the last step.

Parallel plan (AGENTS.md hard rules). The units are independent; the worker count is the cores this process may use
(its affinity, minus --reserve-cores for builds already running on the host) bounded by the memory available divided
by --unit-gib (the measured peak of one unit at -O0: 3.8 GiB on 2026-12-08). Beside a running full build, pass
--reserve-cores and --reserve-gib (about 100 GiB for each build: it grows late). The compiler
is serial inside, so one unit is one busy core.

Usage (on the Linux box, in the checkout, inside the pixi environment):
  python3 tools/ops/capi_fanout_check.py --target host --out box-out/fanout-<sha>
  python3 tools/ops/capi_fanout_check.py --target sm_89 --depth 3 --reserve-cores 3 --out ...
  python3 tools/ops/capi_fanout_check.py --list            # the units, nothing compiled
"""
import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_MODULE = "capi/mojolearn_core_capi.mojo"
IMPORT = re.compile(r"^(?:from\s+(\.*[\w.]*)\s+import\s+(.+)|import\s+([\w.]+))")
ERROR = re.compile(r"^(?P<file>[^\s:][^:]*\.mojo):(?P<line>\d+):(?P<col>\d+): error: (?P<text>.*)$")


def module_file(tree, dotted):
    """The staged file of a dotted module name, or None (a std or generated-elsewhere module)."""
    rel = dotted.replace(".", "/")
    for cand in (tree / (rel + ".mojo"), tree / rel / "__init__.mojo"):
        if cand.is_file():
            return cand
    return None


def imports_of(tree, path):
    """The staged files `path` imports at module scope (continuation lines of a parenthesised import included)."""
    found = []
    package = path.parent
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        m = IMPORT.match(line)
        if not m:
            continue
        if m.group(3):
            hit = module_file(tree, m.group(3))
            if hit:
                found.append(hit)
            continue
        source, names = m.group(1), m.group(2)
        if "(" in names and ")" not in names:
            while i < len(lines) and ")" not in lines[i - 1]:
                names += " " + lines[i]
                i += 1
        dots = len(source) - len(source.lstrip("."))
        rest = source.lstrip(".")
        if dots:
            base = package
            for _ in range(dots - 1):
                base = base.parent
            prefix = ".".join(base.relative_to(tree).parts)
            source = (prefix + "." + rest).strip(".") if rest else prefix
        hit = module_file(tree, source) if source else None
        if hit:
            found.append(hit)
        # `from a.b import c` where c is itself a module
        for name in re.split(r"[,\s()]+", names.split("#")[0]):
            if name and name != "as" and name.isidentifier():
                sub = module_file(tree, (source + "." + name).strip("."))
                if sub:
                    found.append(sub)
    return found


def units_to_depth(tree, root, depth, hub_fraction):
    """(units, closure size, hubs left out): the modules within `depth` imports of the root, the root left out,
    SMALLEST CLOSURE FIRST, without the hubs. A hub is a module whose own closure is more than `hub_fraction` of the
    root's (the resolver, the function route, the state operations: on 2026-12-08 each took as long as the whole
    library's front end and reported nothing its rows files had not). An error inside a hub's own body is found by
    the full build, which stays the last step."""
    graph = {}

    def edges(path):
        if path not in graph:
            graph[path] = imports_of(tree, path)
        return graph[path]

    def closure_of(start):
        seen = {start: 0}
        order = [start]
        at = 0
        while at < len(order):
            here = order[at]
            at += 1
            for nxt in edges(here):
                if nxt not in seen:
                    seen[nxt] = seen[here] + 1
                    order.append(nxt)
        return seen, order

    seen, order = closure_of(root)
    sized = []
    hubs = []
    for p in order:
        if 0 < seen[p] <= depth:
            size = len(closure_of(p)[1])
            if size > hub_fraction * len(order):
                hubs.append(p)
            else:
                sized.append((size, p))
    sized.sort(key=lambda pair: (pair[0], pair[1].as_posix()))
    return [p for _, p in sized], len(order), hubs


def cores_allowed():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def mem_available_gib():
    """Memory this process may still use: the cgroup's limit less its use on a rented pod (the allocation, not the
    host's visible memory: AGENTS.md part 1), else the host's MemAvailable."""
    host = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().split("\n"):
            if line.startswith("MemAvailable:"):
                host = int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    for limit, used in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            cap = Path(limit).read_text().strip()
            if cap != "max" and int(cap) < (1 << 60):
                left = (int(cap) - int(Path(used).read_text().strip())) / float(1 << 30)
                return min(host, left) if host > 0 else left
        except (OSError, ValueError):
            pass
    return host


def compile_unit(tree, unit, flags, out_dir, timeout):
    """One unit: (relative name, exit code, seconds, error lines). The image is deleted at once."""
    rel = unit.relative_to(tree).as_posix()
    tag = rel[:-5].replace("/", "__")
    log = out_dir / "units" / (tag + ".log")
    image = out_dir / "images" / (tag + ".so")
    cmd = ["mojo", "build", "-O0", "-j", "1", "--emit", "shared-lib"] + flags + ["-I", ".", "-o", str(image), rel]
    started = time.time()
    with open(log, "wb") as sink:
        try:
            rc = subprocess.run(cmd, cwd=tree, stdout=sink, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    seconds = int(time.time() - started)
    try:
        image.unlink()
    except OSError:
        pass
    errors = []
    with open(log, "r", encoding="utf-8", errors="replace") as text:
        for line in text:
            m = ERROR.match(line.rstrip("\n"))
            if m:
                file = m.group("file")
                if file.startswith(str(tree)):
                    file = file[len(str(tree)):]
                errors.append((file.lstrip("./"), int(m.group("line")), int(m.group("col")), m.group("text")))
    return rel, rc, seconds, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", default="host", help="host, sm_80, sm_89, gfx942 or metal (capi_build.sh's targets)")
    ap.add_argument("--mode", default="identical")
    ap.add_argument("--depth", type=int, default=2, help="units are the modules within this many imports of the root")
    ap.add_argument("--workers", type=int, default=0, help="0: from the cores and the memory available")
    ap.add_argument("--reserve-cores", type=int, default=0, help="cores other builds on this host are using")
    ap.add_argument("--reserve-gib", type=float, default=0.0,
                    help="memory other builds on this host will still grow by (about 100 for each full build running)")
    ap.add_argument("--unit-gib", type=float, default=4.0, help="measured peak memory of one unit")
    ap.add_argument("--timeout", type=int, default=5400, help="seconds for one unit")
    ap.add_argument("--hub-fraction", type=float, default=0.5,
                    help="leave out a unit whose closure is more than this fraction of the root's (1: keep all)")
    ap.add_argument("--only", default="", help="regular expression: only the units whose path matches")
    ap.add_argument("--out", default="", help="results directory (default build/capi_fanout/<target>)")
    ap.add_argument("--list", action="store_true", help="print the units and stop")
    args = ap.parse_args()

    repo = Path(".").resolve()
    src = repo / "src"  # the Mojo import root (2026-12-09): ROOT_MODULE and the staged tree are relative to it
    if not (src / ROOT_MODULE).is_file():
        sys.exit("capi_fanout_check: run it in the checkout (no %s here)" % ROOT_MODULE)
    out_dir = Path(args.out or ("build/capi_fanout/" + args.target)).resolve()

    flags = subprocess.run(["bash", "tools/ops/capi_build.sh", "--target", args.target, "--mode", args.mode,
                            "--print-flags"], check=True, capture_output=True, text=True).stdout.split()
    # the generated sources capi_build.sh writes before it stages (serial by nature: two small files, seconds)
    subprocess.run(["sh", "src/tokenizer/tools/gen_unicode_table.sh"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "tools/ops/embed_model_catalog.py"], check=True, stdout=subprocess.DEVNULL)
    # the AnnData / MuData tables the planner embeds (gitignored; lane extras-into-core, audit 2026-12-09)
    subprocess.run([sys.executable, "tools/ops/embed_framework_tables.py"], check=True, stdout=subprocess.DEVNULL)

    sys.path.insert(0, str(repo / "packaging" / "native"))
    import stage  # noqa: E402  (the same staging as capi_build.sh)

    tree = Path(tempfile.mkdtemp(prefix="capi_fanout_"))
    try:
        paths = stage.sources(src, [ROOT_MODULE], adapter_tops=set(stage.ADAPTER_TOPS) - {"capi"}, also=(repo,))
        for p in paths:
            rel = stage.rel_of(p, (src, repo))
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, tree / rel)
        units, closure, hubs = units_to_depth(tree, tree / ROOT_MODULE, args.depth, args.hub_fraction)
        if args.only:
            keep = re.compile(args.only)
            units = [u for u in units if keep.search(u.relative_to(tree).as_posix())]
        if args.list:
            for u in units:
                print(u.relative_to(tree).as_posix())
            print("capi_fanout_check: %d units at depth <= %d of a closure of %d modules (%d files staged); %d hubs "
                  "left out: %s" % (len(units), args.depth, closure, len(paths), len(hubs),
                                    " ".join(h.relative_to(tree).as_posix() for h in hubs)))
            return 0

        cores = max(1, cores_allowed() - args.reserve_cores)
        # --reserve-gib: what builds already running on this host will still GROW by (a full build of the library
        # peaks above 90 GiB and is at a few GiB for its first twenty minutes: on 2026-12-08 a fan-out sized from
        # the memory free at its start pushed the pod to its limit and one of three builds was OOM-killed)
        left = mem_available_gib() - args.reserve_gib
        by_memory = max(1, int(left / args.unit_gib)) if mem_available_gib() > 0 else cores
        workers = args.workers or max(1, min(cores, by_memory, len(units)))
        (out_dir / "units").mkdir(parents=True, exist_ok=True)
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        print("capi_fanout_check: %s %s, %d units (depth <= %d, closure %d modules, %d hubs left out), %d workers (%d cores allowed, "
              "%d reserved, %.0f GiB available at %.0f GiB a unit) -> %s"
              % (args.target, args.mode, len(units), args.depth, closure, len(hubs), workers, cores_allowed(),
                 args.reserve_cores, mem_available_gib(), args.unit_gib, out_dir), flush=True)

        started = time.time()
        rows = []
        where = {}  # error -> the units that reported it
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(compile_unit, tree, u, flags, out_dir, args.timeout) for u in units]
            for done in concurrent.futures.as_completed(jobs):
                rel, rc, seconds, errors = done.result()
                rows.append((rel, rc, seconds, len(errors)))
                for e in errors:
                    where.setdefault(e, []).append(rel)
                with open(out_dir / "progress.txt", "a") as progress:
                    progress.write("%s rc=%d secs=%d errors=%d\n" % (rel, rc, seconds, len(errors)))
    finally:
        shutil.rmtree(tree, ignore_errors=True)

    rows.sort()
    with open(out_dir / "units.tsv", "w") as table:
        table.write("unit\trc\tseconds\terrors\n")
        for row in rows:
            table.write("%s\t%d\t%d\t%d\n" % row)
    ordered = sorted(where)
    with open(out_dir / "errors.txt", "w") as report:
        for file, line, col, text in ordered:
            seen_in = sorted(where[(file, line, col, text)])
            report.write("%s:%d:%d: error: %s\n    reported by %d unit(s), first %s\n"
                         % (file, line, col, text, len(seen_in), seen_in[0]))
    failed = [r for r in rows if r[1] != 0]
    silent = [r[0] for r in failed if r[3] == 0]  # failed with no located error: read its log (crash, timeout, memory)
    summary = {
        "target": args.target, "mode": args.mode, "depth": args.depth, "units": len(rows), "closure": closure,
        "workers": workers, "seconds": int(time.time() - started), "clean_units": len(rows) - len(failed),
        "failed_units": len(failed), "distinct_errors": len(ordered),
        "files_with_errors": len({e[0] for e in ordered}), "failed_without_located_error": silent,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("FANOUT target=%s units=%d clean=%d failed=%d distinct_errors=%d files_with_errors=%d "
          "failed_without_located_error=%d workers=%d secs=%d -> %s/errors.txt"
          % (args.target, len(rows), len(rows) - len(failed), len(failed), len(ordered),
             summary["files_with_errors"], len(silent), workers, summary["seconds"], out_dir))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
