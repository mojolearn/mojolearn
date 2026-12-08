# SPDX-License-Identifier: Apache-2.0
"""THE MULTI-GPU EVIDENCE OF COMPOSED MODELS (lane mgpu-evidence, 2026-12-08; Andrew: "i want verifier to be public ONLY
ONLY the multi gpu should be internal"). An INTERNAL evidence test in the form of tools/ops/custom_model_evidence.py:
ad hoc and run by hand; not part of `python -m mojolearn verify`, the release gate, merge_checks, the push hooks or CI.
Every check is the core's (core/multi_gpu_evidence.mojo, reached through the library's one internal symbol
`mojolearn_verify_multi_gpu`, which has no schema row and no adapter): this tool only probes the host, starts the
entry, runs the existing native-faults runner and stores the record. Its helpers (the library and box probes, run_cmd,
the library name) are tools/ops/xlang_identity.py's, as custom_model_evidence.py's are (one implementation).

    python3 tools/ops/multi_gpu_evidence.py run --device cpu|metal|sm_80|sm_89|gfx942 --out <dir>
            [--devices N] [--processes P] [--faults] [--write <record_dir>]
        runs the core entry's parts against the column's identical library (MOJOLEARN_LIB_DIR, default build/capi):
        DEVICES (every lane on N .. 1 devices, a checkpoint restored on another count), PROCESSES (P workers joined to a
        Coordinator against one process), OPTIMIZER (step_all_reduce on device-resident parameters against host
        parameters, once per optimizer device count 1 .. N) and PROFILES (DistributedProgram / PartitionedProgram as
        their existing lanes check them); with --faults (the CPU column only: it rebuilds once per patch) the dist
        lanes' sabotage patches through `tools/algos_lane_check.py --native-faults --rows dist_`. N: the GPUs the host
        shows (nvidia-smi -L, rocm-smi), 1 on cpu and metal, or --devices. Writes <dir>/units/*.json (the core's
        documents), <dir>/logs/ and the record <record_dir>/<device>/ (default
        verification/records/multi_gpu_composed/latest/<device>/, overwritten: ONE copy per column): record.json
        (commit, library version / SHA-256 / ABI / schema hash, date, host, CPU, GPU models and driver, GPU count, the
        parts run with their verdicts) and cases.jsonl (one line per case: part, case, digest, verdict, why). rc 0 when
        every case is MATCH or SKIPPED, 1 otherwise, 2 on a missing library or a refused argument.

    python3 tools/ops/multi_gpu_evidence.py entry --library <lib> --rtdir <dir> --out <file> --devices N
            --processes P --parts M
        one unit: opens the library and calls the entry (the `run` command starts one process per unit).

PARALLEL PLAN (AGENTS.md hard rules): the unit is one part (or the optimizer part at one device count, or the faults
runner), each its own process: independent. Units that use more than one GPU (DEVICES with N > 1, OPTIMIZER at a
count > 1) run alone, one after another, after the others; every other unit runs side by side, workers = min(the
cores this process may use, the units), capped by MOJOLEARN_TEST_WORKERS. Inside a unit the core runs its lanes on the
calling thread (core/multi_gpu_evidence.mojo PARALLEL PLAN: the core verify's rule for lanes that make other states);
the PROCESSES unit runs P + 1 concurrent host tasks.
"""
import argparse
import concurrent.futures
import ctypes
import datetime
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xlang_identity as xl  # noqa: E402  the box probe, the library probe, run_cmd, lib_name: one implementation

ROOT = xl.ROOT
RECORD = ROOT / "verification/records/multi_gpu_composed/latest"
MODE = "identical"
TOOL = "tools/ops/multi_gpu_evidence.py"
SYMBOL = "mojolearn_verify_multi_gpu"
PART_DEVICES, PART_PROCESSES, PART_OPTIMIZER, PART_PROFILES = 1, 2, 4, 8
FAULT_ROWS = "dist_"


def gpu_count(device):
    """The GPUs this host shows for the column (1 on cpu / metal; 1 when no probe answers)."""
    if device in ("sm_80", "sm_89") and shutil.which("nvidia-smi"):
        p = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
        return max(1, sum(1 for ln in p.stdout.splitlines() if ln.startswith("GPU ")))
    if device == "gfx942" and shutil.which("rocm-smi"):
        p = subprocess.run(["rocm-smi", "--showid"], capture_output=True, text=True, timeout=60)
        ids = {ln.split("]")[0] for ln in p.stdout.splitlines() if ln.startswith("GPU[")}
        return max(1, len(ids))
    return 1


def cmd_entry(args):
    """One unit: the Mojo runtime libraries opened first (as python_capi and xlang_identity.library_info do), then the
    core library, then its internal symbol."""
    mode = getattr(os, "RTLD_NOW", 2) | getattr(os, "RTLD_LOCAL", 0)
    for rt in ("libKGENCompilerRTShared", "libAsyncRTMojoBindings"):
        p = Path(args.rtdir) / ("%s.%s" % (rt, xl.EXT))
        if p.is_file():
            ctypes.CDLL(str(p), mode=mode)
    lib = ctypes.CDLL(args.library, mode=mode)
    fn = getattr(lib, SYMBOL)
    fn.argtypes = (ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64)
    fn.restype = ctypes.c_int64
    rc = fn(args.out.encode(), args.devices, args.processes, args.parts)
    if rc != 0:
        lib.mojolearn_core_last_error.argtypes = (ctypes.c_void_p, ctypes.c_int64)
        lib.mojolearn_core_last_error.restype = ctypes.c_int64
        buf = ctypes.create_string_buffer(8192)
        lib.mojolearn_core_last_error(buf, 8192)
        print("multi_gpu_evidence: the entry refused: %s" % buf.value.decode("utf-8", "replace"))
        return 2
    return 0


def units_of(device, n, processes, faults):
    """[(name, parts, optimizer device count or None, exclusive, kind)]."""
    out = [("devices", PART_DEVICES, None, n > 1, "entry"),
           ("processes", PART_PROCESSES, None, False, "entry"),
           ("profiles", PART_PROFILES, None, False, "entry")]
    for k in range(1, n + 1):
        out.append(("optimizer_%d" % k, PART_OPTIMIZER, k, k > 1, "entry"))
    if faults:
        out.append(("faults", 0, None, False, "faults"))
    return out


def one_unit(unit, ctx):
    name, parts, opt_devices, _exclusive, kind = unit
    t0 = time.time()
    log = ctx.out / "logs" / ("%s.log" % name)
    env = dict(os.environ)
    if kind == "faults":
        argv = [sys.executable, str(ROOT / "tools/algos_lane_check.py"), "--native-faults", "--rows", FAULT_ROWS,
                "--column", "cpu", "--out", str(ctx.out / "faults")]
        rc = xl.run_cmd(argv, log, env, timeout=ctx.timeout)
        return dict(unit=name, rc=rc, seconds=round(time.time() - t0, 1), doc=None,
                    verdict="MATCH" if rc == 0 else "DIFFER",
                    why="" if rc == 0 else "a dist fault was not caught or the runner failed: logs/faults.log")
    doc = ctx.out / "units" / ("%s.json" % name)
    if opt_devices is not None:
        env["MOJOLEARN_OPTIMIZER_DEVICE_COUNT"] = str(opt_devices)
    argv = [sys.executable, str(Path(__file__).resolve()), "entry", "--library", str(ctx.library),
            "--rtdir", str(ctx.rtdir), "--out", str(doc), "--devices", str(opt_devices or ctx.n),
            "--processes", str(ctx.processes), "--parts", str(parts)]
    rc = xl.run_cmd(argv, log, env, timeout=ctx.timeout)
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
        if c.get("optimizer_devices") is not None:
            line["optimizer_devices"] = c["optimizer_devices"]
        out.append(line)
    return out


def cmd_run(args):
    if args.device not in xl.DEVICES:
        print("multi_gpu_evidence: --device is one of %s" % (xl.DEVICES,))
        return 2
    if args.faults and args.device != "cpu":
        print("multi_gpu_evidence: --faults runs on the CPU column only (it rebuilds once per patch)")
        return 2
    out = Path(args.out).resolve()
    libdir = Path(os.environ.get("MOJOLEARN_LIB_DIR") or ROOT / "build/capi").resolve()
    rtdir = Path(os.environ.get("MOJOLEARN_RUNTIME_LIB_DIR") or ROOT / ".pixi/envs/default/lib").resolve()
    library = libdir / ("lib%s.%s" % (xl.lib_name(args.device, MODE), xl.EXT))
    if not library.is_file():
        print("multi_gpu_evidence: %s is missing: tools/ops/capi_build.sh --target %s --mode %s builds it" % (
            library, "host" if args.device == "cpu" else args.device, MODE))
        return 2
    for d in (out / "logs", out / "units"):
        d.mkdir(parents=True, exist_ok=True)
    gpus = gpu_count(args.device)
    n = args.devices or gpus
    ctx = types.SimpleNamespace(out=out, library=library, rtdir=rtdir, n=n, processes=args.processes,
                                timeout=args.timeout)
    units = units_of(args.device, n, args.processes, args.faults)
    shared = [u for u in units if not u[3]]
    alone = [u for u in units if u[3]]
    cores = xl.usable_cores()
    workers = max(1, min(cores, len(shared)))
    if os.environ.get("MOJOLEARN_TEST_WORKERS"):
        workers = max(1, min(workers, int(os.environ["MOJOLEARN_TEST_WORKERS"])))
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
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
    probe = types.SimpleNamespace(library=library, rtdir=rtdir)
    record = dict(
        tool="%s run" % TOOL, argv=sys.argv, started=started,
        date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        commit=xl.git("rev-parse", "HEAD"), dirty=bool(subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True,
            text=True).stdout.strip()),
        device=args.device, mode=MODE, host=socket.gethostname(), os=platform.platform(), cpu=xl.cpu_model(),
        gpu=xl.gpu_model(args.device), gpu_count=gpus, devices=n, processes=args.processes, cores=cores,
        workers=workers, library=xl.library_info(probe),
        units={k: {kk: vv for kk, vv in v.items() if kk != "doc"} for k, v in results.items()},
        cases=len(lines), failed=len(failed), status="PASS" if not failed else "FAIL")
    target = Path(args.write) / args.device
    if target.exists():
        shutil.rmtree(target)  # ONE copy per column: the previous record is replaced whole
    (target / "units").mkdir(parents=True)
    (target / "record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    with open(target / "cases.jsonl", "w") as f:
        for ln in lines:
            f.write(json.dumps(ln, sort_keys=True) + "\n")
    for r in results.values():
        if r.get("doc") and Path(r["doc"]).is_file():
            shutil.copy(r["doc"], target / "units" / Path(r["doc"]).name)
    for ln in failed[:40]:
        print("multi_gpu_evidence: %s %s %s: %s" % (ln["verdict"], ln["part"], ln["case"], (ln["why"] or "")[:200]))
    print("multi_gpu_evidence: SUMMARY device=%s devices=%d cases=%d failed=%d record=%s" % (
        args.device, n, len(lines), len(failed), target))
    return 1 if failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="every part on this host's column; the record of the core's verdicts")
    p.add_argument("--device", required=True, choices=xl.DEVICES)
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
    q.set_defaults(fn=cmd_entry)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
