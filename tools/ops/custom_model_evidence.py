# SPDX-License-Identifier: Apache-2.0
"""THE CUSTOM-MODEL EVIDENCE (lane custom-evidence; Andrew, 2026-12-07: the paper's custom-model records regenerated
from the core, through the C interface, and kept in the repository with the commit they ran on). Ad hoc and run by
hand: it is not part of `python -m mojolearn verify`, the release gate, merge_checks, the push hooks or CI, and
changes none of them. What the record is and how to regenerate it: verification/records/custom_models/latest/README.md.
Its form is tools/ops/xlang_identity.py's, whose box probe, library probe and compare it imports (one implementation).

    python3 tools/ops/custom_model_evidence.py run --device cpu|metal|sm_80|sm_89|gfx942 --out <dir> [--peer <dir>]
        runs every case of tests/custom_models/cases.json against the column's core library (MOJOLEARN_LIB_DIR,
        default build/capi; lib<mojolearn_core | mojolearn_core_<device>_identical>) through the Python-over-C adapter
        (python_capi/mojolearn_capi), one process per case (tests/custom_models/run_cases.py; case (c)'s Sequential is
        trained from its recipe by the core's runner, verify_recipe, which also saves it: lane recipe-core), and writes
        <dir>/rows.jsonl (one row per case and output: the core's digest, or the core's verdict) and <dir>/box.json
        (the commit, the library's file, SHA-256, ABI version and schema hash, the committed models' SHA-256, the host,
        OS, CPU, GPU and driver). The models the cases save, with the sidecars the core wrote beside them, stay in
        <dir>/raw/models/ (never committed). --peer <dir> is another machine's run directory: its saved Program and
        Sequential checkpoint are verified here by the core's verify_model against the sidecars that machine wrote
        (the peer_* cases; without --peer they are recorded as skipped). Complete logs: <dir>/logs/. stdout: one line
        per case and one summary line. rc 0 when every case ran or was skipped, 1 when one failed, 2 on a refused
        argument or a missing library.

    python3 tools/ops/custom_model_evidence.py compare <dir> [<dir> ...] [--write <record_dir>]
        joins the runs of any number of machines into ONE record directory, overwritten by each comparison (default
        verification/records/custom_models/latest; its README.md is kept): table.md (one row per case and output, one
        column per device, MATCH or DIFFER; a verdict row shows the core's verdict), table.json (the digests, the
        commit, the library version and the date) and each run's rows.jsonl and box.json. rc 1 when an output has two
        digests among its ok cells, fewer than two ok cells, a verdict that is not MATCH, a missing or failed cell, or a
        run whose case failed; rc 0 otherwise.

PARALLEL PLAN (AGENTS.md hard rules): the unit is a CASE (its own process: one library load, a few small calls, its
digests); the cases are independent and run side by side, workers = min(the cores this process may use, the cases),
capped by MOJOLEARN_TEST_WORKERS when it is set (the laptop sets 4). On a GPU column the cases' device work meets at
the core's device lock, their host work stays parallel. Each case takes seconds (light fixtures: a few hundred rows,
32 x 32 images, 16 tokens).
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import platform
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xlang_identity as xl  # noqa: E402  the box probe, the library probe and the compare: one implementation

ROOT = xl.ROOT
BASE = ROOT / "tests/custom_models"
CASES = BASE / "cases.json"
RUNNER = BASE / "run_cases.py"
RECORD = ROOT / "verification/records/custom_models/latest"
ADAPTER = "python-capi"
MODE = "identical"
VERDICT_KINDS = ("verdict", "own_verdict")
TOOL = "tools/ops/custom_model_evidence.py"


def load_cases(path=CASES):
    return json.loads(Path(path).read_text())


def outputs_of(spec, peer=None):
    """[(case, output, kind)] of the cases; the peer cases' only when `peer` is True (None: every case)."""
    out = []
    for c in spec["cases"]:
        if peer is not None and bool(c.get("peer")) != peer:
            continue
        for o in c["outputs"]:
            out.append((c["id"], o["name"], o["kind"]))
    return out


def verdict_pairs(spec):
    return {(cid, name) for cid, name, kind in outputs_of(spec) if kind in VERDICT_KINDS}


def committed_files(spec):
    """{path: SHA-256} of the files the cases read: the arrays and the imported models (provenance in box.json)."""
    files = {a["file"] for a in spec["arrays"].values()} | {c["model"] for c in spec["cases"] if c["kind"] == "onnx"}
    out = {}
    for f in sorted(files):
        p = ROOT / f
        out[f] = xl.sha256_file(p) if p.is_file() else None
    return out


def one_case(env, case, out, peer, timeout):
    """Runs one case in its own process: (summary, its rows)."""
    t0 = time.time()
    log = out / "logs" / ("%s.log" % case["id"])
    argv = [sys.executable, RUNNER, CASES, out / "raw", case["id"]] + ([peer / "raw" / "models"] if peer else [])
    rc = xl.run_cmd(argv, log, env, timeout=timeout)
    raw = out / "raw"
    status_file = raw / ("%s.status" % case["id"])
    text = status_file.read_text(errors="replace").strip() if status_file.is_file() else None
    rows = []
    for o in case["outputs"]:
        row = dict(case=case["id"], output=o["name"], language=ADAPTER, mode=MODE, dtype=o["kind"], status=None,
                   value=None, sha256=None)
        value_file = raw / ("%s.%s.value" % (case["id"], o["name"]))
        if text is None:
            row["status"] = "failed: no status written (runner rc %s; logs/%s.log)" % (rc, case["id"])
        elif text.startswith("skipped"):
            row["status"] = text
        elif text != "ok":
            row["status"] = "failed: " + " ".join(text.split())[:400]
        elif not value_file.is_file():
            row["status"] = "failed: no value written"
        else:
            row["value"] = row["sha256"] = value_file.read_text().strip()
            row["status"] = "ok"
        rows.append(row)
    ok = sum(1 for r in rows if r["status"] == "ok")
    skipped = text is not None and text.startswith("skipped")
    state = "skipped" if skipped else ("ran" if ok == len(rows) and rc == 0 else "run_failed")
    return dict(case=case["id"], state=state, rc=rc, ok=ok, cells=len(rows), why=text if state != "ran" else "",
                seconds=round(time.time() - t0, 1)), rows


def cmd_run(args):
    if args.device not in xl.DEVICES:
        print("custom_model_evidence: --device is one of %s" % (xl.DEVICES,))
        return 2
    out = Path(args.out).resolve()
    peer = Path(args.peer).resolve() if args.peer else None
    if peer is not None and not (peer / "raw" / "models").is_dir():
        print("custom_model_evidence: --peer %s has no raw/models/ directory (a run directory of this tool)" % peer)
        return 2
    libdir = Path(os.environ.get("MOJOLEARN_LIB_DIR") or ROOT / "build/capi").resolve()
    rtdir = Path(os.environ.get("MOJOLEARN_RUNTIME_LIB_DIR") or ROOT / ".pixi/envs/default/lib").resolve()
    libname = xl.lib_name(args.device, MODE)
    library = libdir / ("lib%s.%s" % (libname, xl.EXT))
    if not library.is_file():
        print("custom_model_evidence: %s is missing: tools/ops/capi_build.sh --target %s --mode %s builds it" % (
            library, "host" if args.device == "cpu" else args.device, MODE))
        return 2
    for d in (out / "logs", out / "raw" / "models"):
        d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    path = str(ROOT / "python_capi") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(MOJOLEARN_CAPI_DIR=str(ROOT / "capi"), MOJOLEARN_LIB_DIR=str(libdir),
               MOJOLEARN_RUNTIME_LIB_DIR=str(rtdir), MOJOLEARN_LIB_NAME=libname, PYTHONPATH=path)
    if xl.run_cmd([sys.executable, "-c", "import numpy"], out / "logs" / "numpy.log", env) != 0:
        print("custom_model_evidence: numpy is not importable by %s (the runner needs it)" % sys.executable)
        return 2
    spec = load_cases()
    cases = spec["cases"]
    cores = xl.usable_cores()
    workers = min(cores, len(cases))
    if os.environ.get("MOJOLEARN_TEST_WORKERS"):
        workers = max(1, min(workers, int(os.environ["MOJOLEARN_TEST_WORKERS"])))
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    print("custom_model_evidence: %s %s, %d case(s), %d worker(s) of %d core(s), library %s%s" % (
        args.device, MODE, len(cases), workers, cores, library.name, ", peer %s" % peer if peer else ""), flush=True)
    summaries, rows = {}, {}
    # the peer cases read another machine's files only; the rest are independent: all side by side
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one_case, env, c, out, peer, args.timeout): c["id"] for c in cases}
        for fut in concurrent.futures.as_completed(futures):
            summary, case_rows = fut.result()
            summaries[summary["case"]], rows[summary["case"]] = summary, case_rows
            print("custom_model_evidence: %-24s %-10s %d/%d ok %6.1fs %s" % (
                summary["case"], summary["state"], summary["ok"], summary["cells"], summary["seconds"],
                summary["why"][:160]), flush=True)
    host = socket.gethostname()
    with open(out / "rows.jsonl", "w") as f:
        for c in cases:
            for row in rows[c["id"]]:
                f.write(json.dumps(dict(row, host=host, device=args.device), sort_keys=True) + "\n")
    failed = [c["id"] for c in cases if summaries[c["id"]]["state"] == "run_failed"]
    probe = types.SimpleNamespace(library=library, rtdir=rtdir)
    peer_box = {}
    if peer is not None and (peer / "box.json").is_file():
        pb = json.loads((peer / "box.json").read_text())
        peer_box = {k: pb.get(k) for k in ("host", "device", "commit", "gpu")}
    box = dict(
        tool="%s run" % TOOL, argv=sys.argv, started=started,
        finished=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        commit=xl.git("rev-parse", "HEAD"), dirty=bool(subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True,
            text=True).stdout.strip()),
        device=args.device, mode=MODE, langs=[ADAPTER], host=host, os=platform.platform(), cpu=xl.cpu_model(),
        gpu=xl.gpu_model(args.device), cores=cores, workers=workers, library=xl.library_info(probe),
        cases_sha256=xl.sha256_file(CASES), files=committed_files(spec),
        peer=dict(peer_box, dir=str(peer)) if peer else None,
        toolchains={ADAPTER: xl.first_line([sys.executable, "--version"])},
        cases={cid: s for cid, s in summaries.items()},
        # one adapter, recorded as xlang_identity's compare reads a language's state (a failed case fails it)
        languages={ADAPTER: dict(state="run_failed" if failed else "ran", why=", ".join(failed), rc=1 if failed else 0,
                                 ok=sum(s["ok"] for s in summaries.values()),
                                 cells=sum(s["cells"] for s in summaries.values()),
                                 seconds=round(sum(s["seconds"] for s in summaries.values()), 1),
                                 loads=str(library.resolve()))})
    (out / "box.json").write_text(json.dumps(box, indent=2, sort_keys=True) + "\n")
    skipped = [c["id"] for c in cases if summaries[c["id"]]["state"] == "skipped"]
    print("custom_model_evidence: SUMMARY device=%s ran=%d skipped=%d failed=%d (%s) rows=%s" % (
        args.device, len(cases) - len(skipped) - len(failed), len(skipped), len(failed), ",".join(failed) or "-",
        out / "rows.jsonl"))
    return 1 if failed else 0


def expected_pairs(spec, run_dirs):
    """[(case, output, kind)] every run must give: the cases' own outputs, and the peer cases' when some run verified
    a peer (a run with no peer records them as skipped)."""
    out = outputs_of(spec, peer=False)
    peers = outputs_of(spec, peer=True)
    seen = set()
    for d in run_dirs:
        p = Path(d) / "rows.jsonl"
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("status") == "ok":
                        seen.add((row["case"], row["output"]))
    return out + [p for p in peers if (p[0], p[1]) in seen]


def cmd_compare(args):
    spec = load_cases()
    rc, problems = xl.compare(args.dirs, args.write, expected=expected_pairs(spec, args.dirs),
                              verdicts=verdict_pairs(spec), by_device=True, show="verdict",
                              title="Custom-model identity table", tool="%s compare" % TOOL)
    for p in problems[:50]:
        print("custom_model_evidence: %s" % p)
    if len(problems) > 50:
        print("custom_model_evidence: ... %d more in %s/table.json" % (len(problems) - 50, args.write))
    print("custom_model_evidence: COMPARE runs=%d problems=%d table=%s" % (len(args.dirs), len(problems),
                                                                           Path(args.write) / "table.md"))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run every case on one column's core library; the core's digests and verdicts")
    p.add_argument("--device", required=True, choices=xl.DEVICES)
    p.add_argument("--out", required=True)
    p.add_argument("--peer", default=None, help="another machine's run directory: verify its saved models here")
    p.add_argument("--timeout", type=int, default=1800, help="seconds a case may take (default 1800)")
    p.set_defaults(fn=cmd_run)
    q = sub.add_parser("compare", help="join runs into the one record; rc 1 on a difference or a missing cell")
    q.add_argument("dirs", nargs="+")
    q.add_argument("--write", default=str(RECORD), help="the record directory, overwritten (default: the repo's one "
                                                        "copy, verification/records/custom_models/latest)")
    q.set_defaults(fn=cmd_compare)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
