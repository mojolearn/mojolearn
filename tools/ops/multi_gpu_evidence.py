# SPDX-License-Identifier: Apache-2.0
"""THE MULTI-GPU EVIDENCE OF COMPOSED MODELS (lane mgpu-evidence, 2026-12-08; Andrew: "i want verifier to be public ONLY
ONLY the multi gpu should be internal"). An INTERNAL evidence test in the form of tools/ops/custom_model_evidence.py:
ad hoc and run by hand; not part of `python -m mojolearn verify`, the release gate, merge_checks, the push hooks or CI.
Every check is the core's (core/multi_gpu_evidence.mojo, reached through the library's one internal symbol
`mojolearn_verify_multi_gpu`, which has no schema row and no adapter): this tool only probes the host, starts the
entry, runs the existing native-faults runner and stores the record. An evidence test (verification/EVIDENCE.md;
front door `tools/ops/evidence.py run multi-gpu`): the stamp, the host, GPU and library probes, run_cmd and the
record layout and one-copy write are tools/ops/evidence_record.py's (one implementation).

    python3 tools/ops/multi_gpu_evidence.py run --device cpu|metal|sm_80|sm_89|gfx942 --out <dir>
            [--devices N] [--processes P] [--faults] [--write <record_dir>]
        runs the core entry's parts against the column's identical library (MOJOLEARN_LIB_DIR, default build/capi):
        DEVICES (every lane on N .. 1 devices, a checkpoint restored on another count), PROCESSES (P workers joined to a
        Coordinator against one process: on every column as P + 1 separate OS processes, unit processes_os, one GPU
        per worker when the host shows P GPUs, else all on GPU 0, recorded as the placement; on the CPU column also
        the in-process loopback form, unit processes), OPTIMIZER (step_all_reduce on device-resident parameters against host
        parameters, once per optimizer device count 1 .. N) and PROFILES (DistributedProgram / PartitionedProgram as
        their existing lanes check them); with --faults (the CPU column only: it rebuilds once per patch) the dist
        lanes' sabotage patches through `tools/ops/native_fault_runner.py --rows dist_`. N: the GPUs the host
        shows (nvidia-smi -L, rocm-smi), 1 on cpu and metal, or --devices. Writes <dir>/units/*.json (the core's
        documents), <dir>/logs/ and the record <record_dir>/<device>/ (default
        verification/records/multi_gpu_composed/latest/<device>/, overwritten: ONE copy per column): record.json
        (commit, library version / SHA-256 / ABI / schema hash, date, host, CPU, GPU models and driver, GPU count, the
        parts run with their verdicts) and cases.jsonl (one line per case: part, case, digest, verdict, why). rc 0 when
        every case is MATCH or SKIPPED, 1 otherwise, 2 on a missing library or a refused argument.

    python3 tools/ops/multi_gpu_evidence.py entry --library <lib> --rtdir <dir> --out <file> --devices N
            --processes P --parts M [--mode '<role words>']
        one unit, or one role of the OS-process form (coordinator / worker / compare: the mode words of
        core/multi_gpu_evidence.mojo THE OS-PROCESS FORM): opens the library and calls the entry (the `run` command
        starts one process per unit and per role).

PARALLEL PLAN (AGENTS.md hard rules): the unit is one part (or the optimizer part at one device count, or the faults
runner), each its own process: independent. Units that use more than one GPU (DEVICES with N > 1, OPTIMIZER at a
count > 1) run alone, one after another, after the others; every other unit runs side by side, workers = min(the
cores this process may use, the units), capped by MOJOLEARN_TEST_WORKERS. Inside a unit the core runs its lanes on the
calling thread (core/multi_gpu_evidence.mojo PARALLEL PLAN: the core verify's rule for lanes that make other states);
the PROCESSES unit runs P + 1 concurrent host tasks. The OS-process unit (processes_os) needs every GPU and runs
ALONE on a GPU column: per joined case P + 1 concurrent processes (the Coordinator and one worker per GPU), the cases
one after another, then one compare process; on the CPU column it runs beside the others (P + 1 processes that mostly
wait on sockets). The tool only starts these processes, chooses the port once per case, bounds the wait (--timeout),
stops the rest at the first failure and reaps every child.
"""
import argparse
import concurrent.futures
import ctypes
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_record as er  # noqa: E402  the stamp, the probes, run_cmd, the record: one implementation

ROOT = er.ROOT
RECORD = ROOT / "verification/records/multi_gpu_composed/latest"
MODE = "identical"
TOOL = "tools/ops/multi_gpu_evidence.py"
SYMBOL = "mojolearn_verify_multi_gpu"
PART_DEVICES, PART_PROCESSES, PART_OPTIMIZER, PART_PROFILES = 1, 2, 4, 8
FAULT_ROWS = "dist_"
#: the joined lanes of the OS-process form: core/multi_gpu_evidence.mojo `_joined_lanes()` (two). The core's compare
#: reads every lane of that list, so a case this tool did not start is REFUSED there ("no readable document"), never
#: silently missing.
JOINED_CASES = 2


def cmd_entry(args):
    """One unit: the library opened as evidence_record.open_library opens it (the Mojo runtime libraries first), then
    its internal symbol."""
    lib = er.open_library(args.library, args.rtdir)
    fn = getattr(lib, SYMBOL)
    fn.argtypes = (ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_char_p)
    fn.restype = ctypes.c_int64
    rc = fn(args.out.encode(), args.devices, args.processes, args.parts, args.mode.encode() if args.mode else None)
    if rc != 0:
        lib.mojolearn_core_last_error.argtypes = (ctypes.c_void_p, ctypes.c_int64)
        lib.mojolearn_core_last_error.restype = ctypes.c_int64
        buf = ctypes.create_string_buffer(8192)
        lib.mojolearn_core_last_error(buf, 8192)
        print("multi_gpu_evidence: the entry refused: %s" % buf.value.decode("utf-8", "replace"))
        return 2
    return 0


def units_of(device, n, processes, faults):
    """[(name, parts, optimizer device count or None, exclusive, kind)]. `processes` (the loopback form, one process)
    runs on the CPU column only: on a GPU column the core SKIPs it (two in-process workers wait on each other under the
    device-work lock); `processes_os` (the OS-process form) runs on every column, alone on a GPU column (it needs every
    GPU)."""
    out = [("devices", PART_DEVICES, None, n > 1, "entry"),
           ("processes_os", PART_PROCESSES, None, device != "cpu", "joined"),
           ("profiles", PART_PROFILES, None, False, "entry")]
    if device == "cpu":
        out.append(("processes", PART_PROCESSES, None, False, "entry"))
    for k in range(1, n + 1):
        out.append(("optimizer_%d" % k, PART_OPTIMIZER, k, k > 1, "entry"))
    if faults:
        out.append(("faults", 0, None, False, "faults"))
    return out


def entry_argv(ctx, doc, devices, parts, mode=""):
    """The argv of one `entry` process (this file, the library, the core entry's arguments, the mode words)."""
    argv = [sys.executable, str(Path(__file__).resolve()), "entry", "--library", str(ctx.library),
            "--rtdir", str(ctx.rtdir), "--out", str(doc), "--devices", str(devices),
            "--processes", str(ctx.processes), "--parts", str(parts)]
    if mode:
        argv += ["--mode", mode]
    return argv


def free_port():
    """A loopback port free now, chosen ONCE per joined case (the Coordinator binds it with SO_REUSEADDR; the
    workers' join retries its connect every 2 s up to its connect timeout, core/multi_gpu_evidence.mojo
    _JOINED_TIMEOUT)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def placement(device, gpus, processes):
    """(the worker devices, the record's word): one GPU per worker when the host shows P GPUs of the column, else
    every worker on GPU 0 (said in the record); device 0 on the CPU column."""
    if device == "cpu":
        return [0] * processes, "cpu"
    if gpus >= processes:
        return list(range(processes)), "one-gpu-per-worker"
    return [0] * processes, "shared-gpu-0-of-%d" % gpus


def joined_group(ctx, which, doc, devices, log, env):
    """One joined case as P + 1 OS processes: the Coordinator on a free port, then the P workers. Waits for all
    within ctx.timeout; at the first process that fails (rc != 0: the core wrote its document, then refused) or at the
    deadline every other process is killed; every child is reaped in all cases (no orphan left listening). The rc of
    each process, the Coordinator's first."""
    port = free_port()
    modes = ["coordinator case=%d port=%d workers=%d" % (which, port, ctx.processes)]
    modes += ["worker case=%d port=%d worker=%d workers=%d device=%d" % (which, port, i, ctx.processes, devices[i])
              for i in range(ctx.processes)]
    procs, rcs = [], [None] * len(modes)
    with open(log, "a") as f:
        try:
            for mode in modes:
                argv = entry_argv(ctx, doc, 1, PART_PROCESSES, mode)
                f.write("$ %s\n" % " ".join(argv))
                f.flush()
                procs.append(subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)))
            deadline = time.time() + ctx.timeout
            while any(rc is None for rc in rcs):
                for i, p in enumerate(procs):
                    if rcs[i] is None:
                        rcs[i] = p.poll()
                if any(rc not in (None, 0) for rc in rcs):
                    f.write("\n(a process failed: stopping the rest of case %d)\n" % which)
                    break
                if time.time() > deadline:
                    f.write("\n(timed out after %s s: stopping case %d)\n" % (ctx.timeout, which))
                    break
                time.sleep(0.2)
        finally:
            for i, p in enumerate(procs):
                if p.poll() is None:
                    p.kill()
                rcs[i] = p.wait()
    return rcs


def joined_unit(name, ctx, log, env, t0):
    """The OS-process form (core/multi_gpu_evidence.mojo THE OS-PROCESS FORM): for each joined case one group of
    processes (`joined_group`), the cases one after another (each needs every worker GPU); then one `compare` process,
    where the core runs the one-process lane, reads every role's document and makes the verdicts."""
    doc = ctx.out / "units" / ("%s.json" % name)
    devices, where = placement(ctx.device, ctx.gpus, ctx.processes)
    groups = [joined_group(ctx, which, doc, devices, log, env) for which in range(JOINED_CASES)]
    rc = er.run_cmd(entry_argv(ctx, doc, 1, PART_PROCESSES, "compare workers=%d placement=%s" % (ctx.processes, where)),
                    log, env, timeout=ctx.timeout)
    status = json.loads(doc.read_text()).get("status") if doc.is_file() else None
    return dict(unit=name, rc=rc, seconds=round(time.time() - t0, 1), doc=str(doc), status=status,
                placement=where, worker_devices=devices, group_rcs=groups)


def one_unit(unit, ctx):
    name, parts, opt_devices, _exclusive, kind = unit
    t0 = time.time()
    log = ctx.out / "logs" / ("%s.log" % name)
    env = dict(os.environ)
    if kind == "joined":
        return joined_unit(name, ctx, log, env, t0)
    if kind == "faults":
        # (lane verify-in-core, 2026-12-08: tools/algos_lane_check.py --native-faults is deleted; its native-fault
        # part is tools/ops/native_fault_runner.py, the same rows, flags and verdicts)
        # --whole-core (lane w44-unit-checks): the runner's front form runs a driver beside the CPU column's built split
        # library, and this job builds and holds the GPU column's only (MOJOLEARN_LIB_DIR): the dist rows keep the
        # form they had, every driver against src/
        argv = [sys.executable, str(ROOT / "tools/ops/native_fault_runner.py"), "--rows", FAULT_ROWS,
                "--column", "cpu", "--whole-core", "--out", str(ctx.out / "faults")]
        rc = er.run_cmd(argv, log, env, timeout=ctx.timeout)
        return dict(unit=name, rc=rc, seconds=round(time.time() - t0, 1), doc=None,
                    verdict="MATCH" if rc == 0 else "DIFFER",
                    why="" if rc == 0 else "a dist fault was not caught or the runner failed: logs/faults.log")
    doc = ctx.out / "units" / ("%s.json" % name)
    if opt_devices is not None:
        env["MOJOLEARN_OPTIMIZER_DEVICE_COUNT"] = str(opt_devices)
    rc = er.run_cmd(entry_argv(ctx, doc, opt_devices or ctx.n, parts), log, env, timeout=ctx.timeout)
    status = None
    if doc.is_file():
        status = json.loads(doc.read_text()).get("status")
    return dict(unit=name, rc=rc, seconds=round(time.time() - t0, 1), doc=str(doc), status=status)


def case_lines(unit_result, device):
    """The record's lines of one unit: one per case of the core's document (its digest: the one-device / one-process /
    host digest), or the unit's own line (faults; a unit that wrote no document)."""
    doc = unit_result.get("doc")
    if not doc or not Path(doc).is_file():
        return [dict(part=unit_result["unit"], case=unit_result["unit"], digest=None,
                     verdict=unit_result.get("verdict") or "REFUSED",
                     why=unit_result.get("why") or "no document written (rc %s; logs/%s.log)" % (
                         unit_result["rc"], unit_result["unit"]), device=device)]
    out = []
    for c in json.loads(Path(doc).read_text()).get("cases", []):
        digest = None
        for r in c.get("runs", []):
            if r.get("devices") == 1:
                digest = r.get("digest")
        if digest is None and isinstance(c.get("one_process"), dict):
            digest = c["one_process"].get("digest")
        if digest is None and isinstance(c.get("host"), dict):
            digest = c["host"].get("digest")
        line = dict(part=c.get("part"), case=c.get("case"), unit=unit_result["unit"], digest=digest,
                    verdict=c.get("verdict"), why=c.get("why", ""), device=device)
        if c.get("form"):
            line["form"] = c["form"]
        if unit_result.get("placement"):
            line["placement"] = unit_result["placement"]
        if c.get("optimizer_devices") is not None:
            line["optimizer_devices"] = c["optimizer_devices"]
        out.append(line)
    return out


def cmd_run(args):
    if args.device not in er.DEVICES:
        print("multi_gpu_evidence: --device is one of %s" % (er.DEVICES,))
        return 2
    if args.faults and args.device != "cpu":
        print("multi_gpu_evidence: --faults runs on the CPU column only (it rebuilds once per patch)")
        return 2
    out = Path(args.out).resolve()
    _libdir, rtdir, _libname, library = er.column_library(args.device, MODE)
    if not library.is_file():
        print("multi_gpu_evidence: " + er.missing_library(library, args.device, MODE))
        return 2
    for d in (out / "logs", out / "units"):
        d.mkdir(parents=True, exist_ok=True)
    for stale in (out / "units").glob("*.json"):  # an earlier run's documents never stand in for this run's
        stale.unlink()
    gpus = max(1, er.gpu_probe(args.device)["count"])  # 1 on cpu / metal or when no probe answers
    n = args.devices or gpus
    ctx = types.SimpleNamespace(out=out, library=library, rtdir=rtdir, n=n, processes=args.processes,
                                timeout=args.timeout, device=args.device, gpus=gpus)
    units = units_of(args.device, n, args.processes, args.faults)
    shared = [u for u in units if not u[3]]
    alone = [u for u in units if u[3]]
    workers, cores = er.workers(len(shared))
    started = er.now()
    print("multi_gpu_evidence: %s, %d GPU(s) shown, devices %d, processes %d, %d unit(s) (%d alone), %d worker(s) of "
          "%d core(s), library %s" % (args.device, gpus, n, args.processes, len(units), len(alone), workers, cores,
                                      library.name), flush=True)
    results = {}

    def done(r):
        results[r["unit"]] = r
        print("multi_gpu_evidence: %-14s rc=%s %6.1fs %s" % (r["unit"], r["rc"], r["seconds"],
                                                              r.get("status") or r.get("verdict") or ""), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(one_unit, u, ctx) for u in shared]):
            done(fut.result())
    for u in alone:  # each uses more than one GPU: one at a time
        done(one_unit(u, ctx))
    lines = []
    for u in units:
        lines.extend(case_lines(results[u[0]], args.device))
    failed = [ln for ln in lines if ln["verdict"] not in ("MATCH", "SKIPPED")]
    record = dict(
        er.stamp("%s run" % TOOL, args.device, MODE, library, rtdir, started),
        devices=n, processes=args.processes, workers=workers,
        units={k: {kk: vv for kk, vv in v.items() if kk != "doc"} for k, v in results.items()},
        cases=len(lines), failed=len(failed), status="PASS" if not failed else "FAIL")
    # ONE copy per column: the previous record of this column is replaced whole (evidence_record.write_record)
    target = er.write_record(Path(args.write) / args.device, record, lines)
    (target / "units").mkdir(parents=True, exist_ok=True)
    for f in sorted((out / "units").glob("*.json")):  # the units' documents and every role's (OS-process form)
        shutil.copy(f, target / "units" / f.name)
    for ln in failed[:40]:
        print("multi_gpu_evidence: %s %s %s: %s" % (ln["verdict"], ln["part"], ln["case"], (ln["why"] or "")[:200]))
    print("multi_gpu_evidence: SUMMARY device=%s devices=%d cases=%d failed=%d record=%s" % (
        args.device, n, len(lines), len(failed), target))
    return 1 if failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="every part on this host's column; the record of the core's verdicts")
    p.add_argument("--device", required=True, choices=er.DEVICES)
    p.add_argument("--out", required=True)
    p.add_argument("--devices", type=int, default=0, help="device counts N .. 1 (default: the GPUs the host shows)")
    p.add_argument("--processes", type=int, default=2, help="workers joined to the Coordinator (default 2)")
    p.add_argument("--faults", action="store_true", help="also the dist sabotage patches (CPU column; rebuilds)")
    p.add_argument("--timeout", type=int, default=3600, help="seconds a unit may take (default 3600)")
    p.add_argument("--write", default=str(RECORD), help="the record directory (default: the repo's one copy)")
    p.set_defaults(fn=cmd_run)
    q = sub.add_parser("entry", help="one unit: call the core entry (started by run)")
    q.add_argument("--library", required=True)
    q.add_argument("--rtdir", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--devices", type=int, required=True)
    q.add_argument("--processes", type=int, required=True)
    q.add_argument("--parts", type=int, required=True)
    q.add_argument("--mode", default="", help="one role of the OS-process form (coordinator / worker / compare words)")
    q.set_defaults(fn=cmd_entry)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
