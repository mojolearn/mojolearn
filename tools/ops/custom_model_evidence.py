# SPDX-License-Identifier: Apache-2.0
"""THE CUSTOM-MODEL EVIDENCE (lane custom-evidence; Andrew, 2026-12-07: the paper's custom-model records regenerated
from the core, through the C interface, and kept in the repository with the commit they ran on; lane custom-evidence2,
2026-12-08: the record is held sentence by sentence against the paper's section 6.2 and Appendix C.4, with the six
REAL pretrained models). Ad hoc and run by hand: it is not part of `python -m mojolearn verify`, the release gate,
merge_checks, the push hooks or CI, and changes none of them. What the record is and how to regenerate it:
verification/records/custom_models/latest/README.md. An evidence test (verification/EVIDENCE.md; front door
`tools/ops/evidence.py run custom-models`): the stamp, the host and library probes and the one-copy record are
tools/ops/evidence_record.py's (one implementation), the compare this file's own (`compare`).

TWO TIERS (tests/custom_models/cases.json "tier"): "smoke", the committed tiny models with the pretrained networks'
operators and the trained custom models (seconds; a pre-check), and "pretrained", the six networks of Appendix C.4
(MNIST-12, MobileNet V3 Small, ResNet-18, ResNet-50, SmolLM2-135M, SqueezeNet 1.1). No pretrained file is uploaded
anywhere or committed: each is FETCHED from its own published location by the pinned URL and SHA-256 of the cases
file's "pretrained" table into --models-dir (default $XDG_CACHE_HOME or ~/.cache, /mojolearn-evidence/custom_models),
a checksum that differs is refused in words, and the file the product imports (ONNX, opset 13 or later: the only
format import_model takes) is prepared from it once by tests/custom_models/export_pretrained.py (the ONNX zoo files
converted to opset 13; the PyTorch ones exported with torch.onnx.export) and checked against its own pinned SHA-256.

    python3 tools/ops/custom_model_evidence.py pin [--model <id>[,<id>]] [--models-dir <dir>] [--repin]
        fetches each pretrained model's published files, prints url / bytes / SHA-256, prepares the imported file,
        and writes every value still null (the REQUIRED ones) into tests/custom_models/cases.json for the orchestrator
        to commit. A value already pinned that the fetch does not reproduce is refused in words (--repin replaces the
        PREPARED file's values only, when the exporter's version changed on purpose; a source checksum is never
        replaced). Needs onnx, torch, torchvision and transformers in the evidence's environment (never the product's).

    python3 tools/ops/custom_model_evidence.py fetch [--model ...] [--models-dir <dir>]
        the same fetch and preparation on a machine that runs the evidence: every pin is required (a null one is
        refused: run `pin` first), every checksum must be the pinned one; <models-dir>/<id>.prepared.json records
        what was prepared (url, bytes, SHA-256 of each source file; the prepared file's SHA-256, opset, operators and
        the exporter's package versions).

    python3 tools/ops/custom_model_evidence.py run --device cpu|metal|sm_80|sm_89|gfx942 --out <dir> [--peer <dir>]
                                                   [--tier smoke|pretrained|all] [--models-dir <dir>]
        runs the tier's cases (default all) against the column's core library (MOJOLEARN_LIB_DIR, default build/capi;
        lib<mojolearn_core | mojolearn_core_<device>_identical>) through the Python-over-C adapter
        (python_capi/mojolearn_capi), one process per case (tests/custom_models/run_cases.py; case (c)'s Sequential is
        trained from its recipe by the core's runner, verify_recipe, which also saves it: lane recipe-core), and writes
        <dir>/rows.jsonl (one row per case and output: the core's digest, or the core's verdict) and <dir>/box.json
        (the stamp: commit, library file, SHA-256, ABI version and schema hash, host, OS, CPU and its architecture,
        the column label (cpu-aarch64 / cpu-x86_64 on the CPU), GPU and driver; the committed inputs' and models'
        SHA-256; each pretrained model's provenance). A pretrained case runs only when its pins are filled and its
        prepared file in --models-dir has the pinned SHA-256 (else rc 2, in words). The models the cases save, with
        the sidecars the core wrote beside them, stay in <dir>/raw/models/ (never committed). --peer <dir> is ANOTHER
        COLUMN's run directory (any pair: save on A, reload on B; copy A's whole run directory to B): its saved
        programs and checkpoint are verified here by the core's verify_model against the sidecars A wrote, and each
        peer row names the saving column (A's) and the reloading column (this run's), with both output digests.
        Complete logs: <dir>/logs/. rc 0 when every case ran or was skipped, 1 when one failed, 2 on a refusal.

    python3 tools/ops/custom_model_evidence.py compare <dir> [<dir> ...] [--write <record_dir>]
        joins the runs of any number of machines into ONE record directory, overwritten by each comparison (default
        verification/records/custom_models/latest; its README.md is kept): table.md / table.json (one row per case
        and output, one column per device column, MATCH or DIFFER; a verdict row shows the core's verdict), each run's
        rows.jsonl and box.json, and the section record (evidence_record.write_record: record.json, cases.jsonl, and
        claims.md): one row per sentence of section 6.2 (the claim, the cases that back it, the columns present,
        MATCH / DIFFER / NOT RUN) and one row per model as Appendix C.4 lists them (source, SHA-256, operators, the
        digest per column). rc 1 when an output has two digests among its ok cells, fewer than two ok cells, a verdict
        that is not MATCH, a missing or failed cell, or a run whose case failed; rc 0 otherwise.

PARALLEL PLAN (AGENTS.md hard rules): the unit is a CASE (its own process: one library load, its model, its digests)
in `run`, and a MODEL in `pin` / `fetch` (its downloads and its export). The units are independent and run side by
side: workers = min(the cores this process may use, the units), capped by MOJOLEARN_TEST_WORKERS when it is set (the
laptop sets 4), and held within the host's memory: each unit takes its "mem_mb" (the pretrained table's, from the
0.8.54 record's measured device memory with headroom; a smoke case 500) from a budget of 80 percent of the host's
memory, and waits while the budget is spent. On a GPU column the cases' device work meets at the core's device lock
and their host work stays parallel; none of the six needs a whole GPU (the largest, SmolLM2-135M, took 2.5 GB), and a
model marked "alone": true in the table would run by itself after the others. The SHA-256 checks of the prepared files
run side by side too.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import shutil
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_record as er  # noqa: E402  the stamp, the probes, the one-copy record: one implementation

ROOT = er.ROOT
BASE = ROOT / "tests/custom_models"
CASES = BASE / "cases.json"
RUNNER = BASE / "run_cases.py"
EXPORTER = BASE / "export_pretrained.py"
RECORD = ROOT / "verification/records/custom_models/latest"
MODELS_DIR = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mojolearn-evidence" / "custom_models"
ADAPTER = "python-capi"
MODE = "identical"
VERDICT_KINDS = ("verdict", "own_verdict")
TIERS = ("smoke", "pretrained")
TOOL = "tools/ops/custom_model_evidence.py"
SMOKE_MEM_MB = 500
CLAIMS_MD = "claims.md"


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


def committed_files(spec, cases):
    """{path: SHA-256} of the committed files the cases read: the arrays and the committed models (provenance in
    box.json; the pretrained files' provenance is `pretrained_provenance`)."""
    files = {a["file"] for a in spec["arrays"].values()} | {c["model"] for c in cases if c["kind"] == "onnx"}
    out = {}
    for f in sorted(files):
        p = ROOT / f
        out[f] = er.sha256_file(p) if p.is_file() else None
    return out


# ---- the memory budget of the parallel plan


class Budget:
    """MB of host memory the side-by-side units may hold at once: a unit takes its mem_mb (never more than the whole
    budget, so a large unit runs alone rather than never) and gives it back when its process ends."""

    def __init__(self, total_mb):
        self.total = max(1, int(total_mb))
        self.free = self.total
        self.cv = threading.Condition()

    def take(self, mb):
        mb = max(1, min(int(mb), self.total))
        with self.cv:
            while self.free < mb:
                self.cv.wait()
            self.free -= mb
        return mb

    def give(self, mb):
        with self.cv:
            self.free += mb
            self.cv.notify_all()


def host_budget():
    total = er.memory_mb()
    return Budget(total * 0.8 if total else 1 << 30)


def mem_of(spec, case):
    if case["kind"] == "pretrained":
        return spec["pretrained"][case["model"]].get("mem_mb") or SMOKE_MEM_MB
    return SMOKE_MEM_MB


def alone(spec, case):
    return case["kind"] == "pretrained" and bool(spec["pretrained"][case["model"]].get("alone"))


def parallel(units, fn, budget, mem, solo=lambda u: False, workers=None):
    """fn(unit) for every unit side by side within `budget` (mem(unit) MB each), then the `solo` ones one at a time;
    yields (unit, result) as each finishes."""
    shared = [u for u in units if not solo(u)]
    n = workers or er.workers(max(1, len(shared)))[0]

    def held(u):
        mb = budget.take(mem(u))
        try:
            return fn(u)
        finally:
            budget.give(mb)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        futures = {pool.submit(held, u): u for u in shared}
        for fut in concurrent.futures.as_completed(futures):
            yield futures[fut], fut.result()
    for u in units:
        if solo(u):
            yield u, fn(u)


# ---- the pretrained files: pin, fetch, check


def required_missing(entry):
    """The REQUIRED values still null in one pretrained entry (pin fills them)."""
    out = ["%s %s" % (f["name"], k) for f in entry["files"] for k in ("sha256", "bytes") if f.get(k) is None]
    out += ["prepared %s" % k for k in ("sha256", "bytes", "ops") if entry["prepared"].get(k) is None]
    return out


def download(url, dst, log):
    """Fetches url into dst (through dst.part); (SHA-256, bytes). The one network call of the tool."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    h, n = hashlib.sha256(), 0
    req = urllib.request.Request(url, headers={"User-Agent": "mojolearn-evidence"})
    with urllib.request.urlopen(req, timeout=600) as r, open(part, "wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            h.update(block)
            n += len(block)
            f.write(block)
    part.replace(dst)
    with open(log, "a") as f:
        f.write("fetched %s -> %s (%d bytes, sha256 %s)\n" % (url, dst, n, h.hexdigest()))
    return h.hexdigest(), n


def obtain(spec, mid, models_dir, pinning, repin=False):
    """Fetches and prepares one pretrained model: (updates for its entry, problems). `pinning`: null values are filled
    (updates); otherwise a null value is a problem. A pinned value that differs is always a problem, except the
    prepared file's under `repin`."""
    entry = spec["pretrained"][mid]
    models_dir = Path(models_dir)
    log = models_dir / "logs" / ("%s.log" % mid)
    log.parent.mkdir(parents=True, exist_ok=True)
    sources = models_dir / "sources" / mid
    problems, files = [], []
    if not pinning:
        missing = required_missing(entry)
        if missing:
            return None, ["%s: REQUIRED and not pinned: %s (run `%s pin --model %s`; pin on first fetch)" % (
                mid, ", ".join(missing), TOOL, mid)]
    for f in entry["files"]:
        dst = sources / f["name"]
        try:
            sha, n = download(f["url"], dst, log)
        except OSError as e:
            problems.append("%s: could not fetch %s: %s" % (mid, f["url"], e))
            continue
        print("custom_model_evidence: %s %s %d bytes sha256 %s" % (mid, f["url"], n, sha), flush=True)
        if f.get("sha256_prefix") and not sha.startswith(f["sha256_prefix"]):
            problems.append("%s: %s has SHA-256 %s, which does not start with the %s its published name carries: "
                            "refused" % (mid, f["name"], sha, f["sha256_prefix"]))
        if f.get("sha256") is not None and f["sha256"] != sha:
            problems.append("%s: %s has SHA-256 %s, not the pinned %s: refused (the published file changed or the "
                            "fetch was altered)" % (mid, f["name"], sha, f["sha256"]))
        if f.get("bytes") is not None and f["bytes"] != n:
            problems.append("%s: %s has %d bytes, not the pinned %d: refused" % (mid, f["name"], n, f["bytes"]))
        files.append(dict(f, sha256=sha, bytes=n))
    if problems:
        return None, problems
    out = models_dir / entry["prepared"]["file"]
    rc = er.run_cmd([sys.executable, EXPORTER, CASES, mid, sources, out], log, dict(os.environ))
    lines = [ln for ln in log.read_text(errors="replace").splitlines() if ln.startswith("{")]
    if rc != 0 or not lines:
        return None, ["%s: preparing failed (rc %s; %s): %s" % (mid, rc, log, entry["prepare"]["how"])]
    got = json.loads(lines[-1])
    pinned = entry["prepared"]
    for k in ("sha256", "bytes"):
        if pinned.get(k) is not None and pinned[k] != got[k] and not repin:
            problems.append("%s: the prepared %s has %s %s, not the pinned %s: refused (exporter versions here %s; "
                            "pinned with %s; the same model on two machines must be the same file)" % (
                                mid, pinned["file"], k, got[k], pinned[k], got["versions"], pinned.get("versions")))
    if problems:
        return None, problems
    prepared = dict(pinned, **{k: got[k] for k in ("sha256", "bytes", "opset", "ops", "versions")})
    record = dict(id=mid, name=entry["name"], route=entry["route"], source=entry["source"],
                  files=[{k: f.get(k) for k in ("name", "url", "sha256", "bytes")} for f in files],
                  prepared=prepared, prepare=entry["prepare"]["how"], date=er.now())
    (models_dir / ("%s.prepared.json" % mid)).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return dict(files=files, prepared=prepared), []


def pick_models(spec, arg):
    ids = list(spec["pretrained"]) if not arg else [m for m in arg.split(",") if m]
    bad = [m for m in ids if m not in spec["pretrained"]]
    return ids, bad


def fetch_all(args, pinning):
    spec = load_cases()
    ids, bad = pick_models(spec, args.model)
    if bad:
        print("custom_model_evidence: no pretrained model %s (the table has %s)" % (bad, list(spec["pretrained"])))
        return 2
    models_dir = Path(args.models_dir).expanduser().resolve()
    budget = host_budget()
    problems, updates = [], {}
    for mid, (upd, probs) in parallel(ids, lambda m: obtain(spec, m, models_dir, pinning, getattr(args, "repin", False)),
                                      budget, lambda m: spec["pretrained"][m].get("mem_mb") or SMOKE_MEM_MB):
        problems += probs
        if upd is not None:
            updates[mid] = upd
    for p in problems:
        print("custom_model_evidence: %s" % p)
    if pinning and updates:
        # one writer, after every model: the pins go into the cases file for the orchestrator to commit
        spec = load_cases()
        for mid, upd in updates.items():
            entry = spec["pretrained"][mid]
            entry["files"] = [dict(f, sha256=u["sha256"], bytes=u["bytes"]) for f, u in zip(entry["files"],
                                                                                             upd["files"])]
            entry["prepared"] = upd["prepared"]
        CASES.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
        print("custom_model_evidence: pinned %s into %s (commit it)" % (", ".join(sorted(updates)), CASES))
    print("custom_model_evidence: %s models=%d ok=%d problems=%d dir=%s" % (
        "PIN" if pinning else "FETCH", len(ids), len(updates), len(problems), models_dir))
    return 1 if problems else 0


def cmd_pin(args):
    return fetch_all(args, True)


def cmd_fetch(args):
    return fetch_all(args, False)


def check_prepared(spec, cases, models_dir):
    """The refusals of a run's pretrained cases: a REQUIRED pin still null, a prepared file absent or not the pinned
    bytes. The SHA-256 checks run side by side."""
    mids = sorted({c["model"] for c in cases if c["kind"] == "pretrained"})
    problems = []
    for mid in mids:
        missing = required_missing(spec["pretrained"][mid])
        if missing:
            problems.append("%s: REQUIRED and not pinned: %s (pin on first fetch: `%s pin --model %s`)" % (
                mid, ", ".join(missing), TOOL, mid))
    if problems:
        return problems

    def check(mid):
        p = spec["pretrained"][mid]["prepared"]
        path = Path(models_dir) / p["file"]
        if not path.is_file():
            return "%s: %s is not in %s (run `%s fetch --models-dir %s`)" % (mid, p["file"], models_dir, TOOL,
                                                                             models_dir)
        sha = er.sha256_file(path)
        if sha != p["sha256"]:
            return "%s: %s has SHA-256 %s, not the pinned %s: refused (fetch again)" % (mid, path, sha, p["sha256"])
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=er.workers(max(1, len(mids)))[0]) as pool:
        problems += [p for p in pool.map(check, mids) if p]
    return problems


def pretrained_provenance(spec, cases, models_dir):
    """{model id: name, route, source, files (url, SHA-256, bytes), prepared file (SHA-256, bytes, opset, operators,
    exporter versions), the input array} of the run's pretrained cases: what the record's Appendix C.4 table shows."""
    out = {}
    for c in cases:
        if c["kind"] != "pretrained":
            continue
        e = spec["pretrained"][c["model"]]
        out[c["model"]] = dict(name=e["name"], route=e["route"], source=e["source"], prepare=e["prepare"]["how"],
                               files=[{k: f.get(k) for k in ("name", "url", "sha256", "bytes")} for f in e["files"]],
                               prepared={k: e["prepared"].get(k) for k in ("sha256", "bytes", "opset", "ops",
                                                                           "versions")},
                               input=e["input"], input_shape=e["input_shape"], models_dir=str(models_dir))
    return out


# ---- run


def one_case(env, case, out, peer, timeout):
    """Runs one case in its own process: (summary, its rows)."""
    t0 = time.time()
    log = out / "logs" / ("%s.log" % case["id"])
    argv = [sys.executable, RUNNER, CASES, out / "raw", case["id"]] + ([peer / "raw" / "models"] if peer else [])
    rc = er.run_cmd(argv, log, env, timeout=timeout)
    raw = out / "raw"
    status_file = raw / ("%s.status" % case["id"])
    text = status_file.read_text(errors="replace").strip() if status_file.is_file() else None
    peer_file = raw / ("%s.peer.json" % case["id"])
    detail = json.loads(peer_file.read_text()) if peer_file.is_file() else {}
    rows = []
    for o in case["outputs"]:
        row = dict(case=case["id"], output=o["name"], language=ADAPTER, mode=MODE, dtype=o["kind"],
                   tier=case.get("tier"), status=None, value=None, sha256=None)
        row.update(detail)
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
    if args.device not in er.DEVICES:
        print("custom_model_evidence: --device is one of %s" % (er.DEVICES,))
        return 2
    out = Path(args.out).resolve()
    peer = Path(args.peer).resolve() if args.peer else None
    if peer is not None and not (peer / "raw" / "models").is_dir():
        print("custom_model_evidence: --peer %s has no raw/models/ directory (a run directory of this tool)" % peer)
        return 2
    libdir, rtdir, libname, library = er.column_library(args.device, MODE)
    if not library.is_file():
        print("custom_model_evidence: " + er.missing_library(library, args.device, MODE))
        return 2
    spec = load_cases()
    tiers = TIERS if args.tier == "all" else (args.tier,)
    cases = [c for c in spec["cases"] if c.get("tier", "smoke") in tiers]
    models_dir = Path(args.models_dir).expanduser().resolve()
    refusals = check_prepared(spec, cases, models_dir)
    if refusals:
        for p in refusals:
            print("custom_model_evidence: %s" % p)
        print("custom_model_evidence: refused: %d pretrained model(s) not ready (--tier smoke runs the rest)" %
              len(refusals))
        return 2
    for d in (out / "logs", out / "raw" / "models"):
        d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    path = str(ROOT / "python_capi") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(MOJOLEARN_CAPI_DIR=str(ROOT / "src" / "capi"), MOJOLEARN_LIB_DIR=str(libdir),
               MOJOLEARN_RUNTIME_LIB_DIR=str(rtdir), MOJOLEARN_LIB_NAME=libname, PYTHONPATH=path,
               MOJOLEARN_EVIDENCE_MODELS_DIR=str(models_dir))
    if er.run_cmd([sys.executable, "-c", "import numpy"], out / "logs" / "numpy.log", env) != 0:
        print("custom_model_evidence: numpy is not importable by %s (the runner needs it)" % sys.executable)
        return 2
    workers, cores = er.workers(len(cases))
    started = er.now()
    column = er.column(args.device)
    print("custom_model_evidence: %s (%s) %s, tier %s, %d case(s), %d worker(s) of %d core(s), %s MB, library %s%s" % (
        args.device, column, MODE, args.tier, len(cases), workers, cores, er.memory_mb(), library.name,
        ", peer %s" % peer if peer else ""), flush=True)
    peer_box = {}
    if peer is not None and (peer / "box.json").is_file():
        pb = json.loads((peer / "box.json").read_text())
        peer_box = {k: pb.get(k) for k in ("host", "device", "column", "arch", "commit", "gpu")}
        peer_box["column"] = peer_box.get("column") or peer_box.get("device")
    host = socket.gethostname()
    summaries, rows = {}, {}
    # the peer cases read another machine's files only; the rest are independent: all side by side, within memory
    for c, (summary, case_rows) in parallel(cases, lambda c: one_case(env, c, out, peer, args.timeout), host_budget(),
                                            lambda c: mem_of(spec, c), solo=lambda c: alone(spec, c),
                                            workers=workers):
        summaries[c["id"]], rows[c["id"]] = summary, case_rows
        print("custom_model_evidence: %-30s %-10s %d/%d ok %7.1fs %s" % (
            summary["case"], summary["state"], summary["ok"], summary["cells"], summary["seconds"],
            summary["why"][:160]), flush=True)
    with open(out / "rows.jsonl", "w") as f:
        for c in cases:
            for row in rows[c["id"]]:
                if c.get("peer") and row["status"] == "ok":
                    # save on A, reload on B: the row names both columns
                    row = dict(row, saved_on=dict(column=peer_box.get("column"), host=peer_box.get("host")),
                               reloaded_on=dict(column=column, host=host))
                f.write(json.dumps(dict(row, host=host, device=args.device, column=column), sort_keys=True) + "\n")
    failed = [c["id"] for c in cases if summaries[c["id"]]["state"] == "run_failed"]
    box = dict(
        er.stamp("%s run" % TOOL, args.device, MODE, library, rtdir, started),
        langs=[ADAPTER], tier=args.tier, workers=workers, memory_mb=er.memory_mb(),
        cases_sha256=er.sha256_file(CASES), files=committed_files(spec, cases),
        pretrained=pretrained_provenance(spec, cases, models_dir),
        peer=dict(peer_box, dir=str(peer)) if peer else None,
        toolchains={ADAPTER: er.first_line([sys.executable, "--version"])},
        cases={cid: s for cid, s in summaries.items()},
        # one adapter, recorded as `compare` reads an adapter's state (a failed case fails it)
        languages={ADAPTER: dict(state="run_failed" if failed else "ran", why=", ".join(failed), rc=1 if failed else 0,
                                 ok=sum(s["ok"] for s in summaries.values()),
                                 cells=sum(s["cells"] for s in summaries.values()),
                                 seconds=round(sum(s["seconds"] for s in summaries.values()), 1),
                                 loads=str(library.resolve()))})
    (out / "box.json").write_text(json.dumps(box, indent=2, sort_keys=True) + "\n")
    skipped = [c["id"] for c in cases if summaries[c["id"]]["state"] == "skipped"]
    print("custom_model_evidence: SUMMARY device=%s column=%s tier=%s ran=%d skipped=%d failed=%d (%s) rows=%s" % (
        args.device, column, args.tier, len(cases) - len(skipped) - len(failed), len(skipped), len(failed),
        ",".join(failed) or "-", out / "rows.jsonl"))
    return 1 if failed else 0


# ---- compare and the section record


def read_run(d):
    d = Path(d)
    rows = [json.loads(line) for line in (d / "rows.jsonl").read_text().splitlines() if line.strip()]
    box = json.loads((d / "box.json").read_text()) if (d / "box.json").is_file() else {}
    return rows, box


def compare(run_dirs, record_dir, *, expected, verdicts=(), by_device=False, show="hash",
            title="Custom-model identity table", tool="%s compare" % TOOL):
    """Joins the runs' rows; writes the table and copies the runs' records; returns (rc, problems). (Moved here
    2026-12-14 from tools/ops/xlang_identity.py, deleted with the cross-language identity test: this evidence is its one
    user.)

    `expected` the [(case, output, dtype)] every run must answer; `verdicts` the (case, output) pairs whose cell is a
    verdict word written by the core's own comparison (verify-model of another machine's saved model): each ok cell
    must say MATCH, and one cell is enough (the comparison happened inside the run); `by_device` one column per device
    (one adapter); `show="verdict"` cells MATCH / DIFFER instead of hash prefixes; `title` and `tool` the table's
    words. rc 1 when a (case, output) has more than one digest among its ok cells, or fewer than two ok cells (nothing
    compared: the check cannot pass by doing nothing), or an expected cell is missing or failed, or a run's adapter
    failed, or a run is not identical."""
    verdicts = set(verdicts)
    runs = []
    for d in run_dirs:
        rows, box = read_run(d)
        host = box.get("host") or (rows[0].get("host") if rows else None) or Path(d).name
        device = box.get("device") or (rows[0].get("device") if rows else "?")
        mode = box.get("mode") or (rows[0].get("mode") if rows else "identical")
        langs = box.get("langs") or sorted({row["language"] for row in rows})
        # the column label: the stamp's `column` (the CPU's carries its architecture: cpu-aarch64, cpu-x86_64; lane
        # custom-evidence2), else the device (runs written before the stamp had it)
        col = box.get("column") or device
        runs.append(dict(dir=Path(d), rows=rows, box=box, host=host, device=device, column=col, mode=mode,
                         langs=langs))
    # columns: language x column (x mode when not identical); a host suffix only where two runs share the rest
    keys = collections.Counter((lang, run["column"], run["mode"]) for run in runs for lang in run["langs"])
    columns, col_of = [], {}
    for i, run in enumerate(runs):
        for lang in run["langs"]:
            label = ("%s" % run["column"] if by_device else "%s/%s" % (lang, run["column"])) + (
                "" if run["mode"] == "identical" else "/" + run["mode"])
            if keys[(lang, run["column"], run["mode"])] > 1:
                label += "@%s" % run["host"]
            while label in col_of.values():
                label += "+"
            col_of[(i, lang)] = label
            columns.append(dict(label=label, language=lang, device=run["device"], column=run["column"],
                                mode=run["mode"],
                                host=run["host"], run=str(run["dir"]),
                                library_sha256=(run["box"].get("library") or {}).get("sha256")))
    # the expected (case, output) pairs: the caller's list is the whole list (a run's skipped peer rows are not
    # expected)
    pairs, dtypes = [], {}
    for cid, name, dtype in expected:
        pairs.append((cid, name))
        dtypes[(cid, name)] = dtype
    cells = {key: {} for key in pairs}
    for i, run in enumerate(runs):
        for row in run["rows"]:
            label = col_of.get((i, row["language"]))
            if label is not None and (row["case"], row["output"]) in cells:
                cells[(row["case"], row["output"])][label] = row
    problems, table_rows = [], []
    for run in runs:
        # the contract is `identical` (fast promises no identical bits across columns: nothing to compare)
        if run["mode"] != "identical":
            problems.append("%s: mode %s; only identical runs are compared" % (run["dir"], run["mode"]))
        # an adapter whose run failed fails the compare even when every output it wrote is ok
        for lang, info in sorted((run["box"].get("languages") or {}).items()):
            if info.get("state") in ("build_failed", "run_failed"):
                problems.append("%s/%s: %s (rc %s) %s" % (lang, run["device"], info.get("state"), info.get("rc"),
                                                          info.get("why") or ""))
    labels = [c["label"] for c in columns]

    def cell_ok(row):
        # an ok row whose size is wrong (size_ok false) is a failed cell
        return row["status"] == "ok" and row.get("size_ok", True) is not False

    for key in pairs:
        got = cells[key]
        ok = [(label, got[label]["sha256"]) for label in labels if label in got and cell_ok(got[label])]
        counts = collections.Counter(h for _, h in ok)
        reference = None
        if counts:
            best = max(counts.values())
            reference = next(h for _, h in ok if counts[h] == best)  # ties: the first column's
        differs = [label for label, h in ok if h != reference]
        if key in verdicts:
            # a verdict cell: the core compared inside the run; every ok cell must be MATCH, one is enough
            differs = [label for label, h in ok if h != "MATCH"]
            if differs:
                problems.append("%s.%s: the core's verdict is not MATCH in %s" % (key[0], key[1], ", ".join(differs)))
            if not ok:
                problems.append("%s.%s: no ok cell: nothing was compared" % key)
        elif len(counts) > 1:
            problems.append("%s.%s: %d hashes among %d ok cells; differing: %s" % (
                key[0], key[1], len(counts), len(ok), ", ".join(differs)))
        if key not in verdicts and len(ok) < 2:
            # the test cannot pass by doing nothing: an output that fewer than two columns produced compared nothing
            problems.append("%s.%s: %d ok cell(s): nothing was compared" % (key[0], key[1], len(ok)))
        out_cells = {}
        for label in labels:
            row = got.get(label)
            if row is None:
                problems.append("%s.%s: %s is missing (no row, no recorded skip)" % (key[0], key[1], label))
                out_cells[label] = dict(state="missing")
            elif cell_ok(row):
                out_cells[label] = dict(state="differs" if label in differs else "ok", sha256=row["sha256"],
                                        nbytes=row.get("nbytes"), size_ok=row.get("size_ok", True))
            elif row["status"].startswith("skipped"):
                out_cells[label] = dict(state="skipped", status=row["status"])
            else:
                status = row["status"] if row["status"] != "ok" else "failed: %s bytes, the wrong size" % row.get("nbytes")
                problems.append("%s.%s: %s %s" % (key[0], key[1], label, status[:200]))
                out_cells[label] = dict(state="failed", status=status)
        table_rows.append(dict(case=key[0], output=key[1], dtype=dtypes.get(key), hashes=len(counts),
                               differs=differs, cells=out_cells))
    # ONE COPY (Andrew, 2026-12-07): the record directory holds the last comparison only (evidence_record's rule: what
    # an earlier comparison wrote there, its table and its runs' directories, is removed first; README.md stays)
    record = er.replace_one_copy(record_dir, "table.json")
    stamp = dict(date=er.now(),
                 commits=sorted({str(run["box"].get("commit")) for run in runs}),
                 library_versions=sorted({str((run["box"].get("library") or {}).get("version")) for run in runs}),
                 identical=not problems, outputs=len(table_rows), columns=len(columns))
    (record / "table.json").write_text(json.dumps(dict(stamp=stamp, columns=columns, rows=table_rows,
                                                       problems=problems), indent=2, sort_keys=True) + "\n")
    if show == "verdict":
        how = ("A cell is MATCH when that output's digest is the row's most common one and DIFFER when it is not; a "
               "verdict row's cell is the core's own verdict for another machine's saved model. table.json has the "
               "digests.")
    else:
        how = ("A cell is the first 12 hex digits of the SHA-256 of that output's bytes; `(differs)` marks a hash that "
               "is not the row's most common one.")
    md = ["# %s" % title, "",
          "Written by `%s`. %s `skip`, `FAIL` and `MISSING` are a recorded skip, a failed cell and an absent one "
          "(table.json has their texts)." % (tool, how), "",
          "Library version %s, commit %s, compared %s: %s (%d outputs, %d columns). This directory holds the last "
          "comparison only; each run overwrites it." % (
              ", ".join(stamp["library_versions"]), ", ".join(stamp["commits"]), stamp["date"],
              "IDENTICAL" if stamp["identical"] else "%d PROBLEMS" % len(problems), len(table_rows), len(columns)), "",
          "| case | output | dtype | " + " | ".join(labels) + " |",
          "|---|---|---|" + "---|" * len(labels)]
    for t in table_rows:
        shown = []
        for label in labels:
            c = t["cells"][label]
            if c["state"] in ("ok", "differs") and show == "verdict":
                if (t["case"], t["output"]) in verdicts:
                    shown.append(c["sha256"] if c["state"] == "ok" else "**%s**" % c["sha256"])
                else:
                    shown.append("MATCH" if c["state"] == "ok" else "**DIFFER**")
            elif c["state"] in ("ok", "differs"):
                shown.append("`%s`%s" % (c["sha256"][:12], " **(differs)**" if c["state"] == "differs" else ""))
            else:
                shown.append({"skipped": "skip", "failed": "FAIL", "missing": "MISSING"}[c["state"]])
        md.append("| %s | %s | %s | %s |" % (t["case"], t["output"], t["dtype"] or "", " | ".join(shown)))
    md += ["", "Columns:", ""]
    for c in columns:
        md.append("- `%s`: %s on %s (%s), library sha256 %s" % (c["label"], c["language"], c["device"], c["host"],
                                                                 (c["library_sha256"] or "?")[:12]))
    (record / "table.md").write_text("\n".join(md) + "\n")
    used = set()
    for run in runs:
        name = "%s-%s" % (run["host"], run["device"]) + ("" if run["mode"] == "identical" else "-" + run["mode"])
        base, k = name, 2
        while name in used:
            name, k = "%s-%d" % (base, k), k + 1
        used.add(name)
        dst = record / name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run["dir"] / "rows.jsonl", dst / "rows.jsonl")
        if (run["dir"] / "box.json").is_file():
            shutil.copyfile(run["dir"] / "box.json", dst / "box.json")
    return (1 if problems else 0), problems


def run_rows(run_dirs):
    """[(rows, box)] of the run directories."""
    out = []
    for d in run_dirs:
        p = Path(d) / "rows.jsonl"
        rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.is_file() else []
        b = Path(d) / "box.json"
        out.append((rows, json.loads(b.read_text()) if b.is_file() else {}))
    return out


def expected_pairs(spec, run_dirs):
    """[(case, output, kind)] every run must give: the cases of the tiers some run ran (a run written before the tiers
    ran the smoke cases), and the peer cases' when some run verified a peer (a run with no peer records them as
    skipped)."""
    seen, tiers = set(), set()
    for rows, box in run_rows(run_dirs):
        tiers |= set(TIERS) if box.get("tier") == "all" else {box.get("tier") or "smoke"}
        for row in rows:
            if row.get("status") == "ok":
                seen.add((row["case"], row["output"]))
    tier_of = {c["id"]: c.get("tier", "smoke") for c in spec["cases"]}
    out = [p for p in outputs_of(spec, peer=False) if tier_of[p[0]] in tiers]
    return out + [p for p in outputs_of(spec, peer=True) if (p[0], p[1]) in seen]


def group_of(spec, column):
    for g, cols in spec.get("column_groups", {}).items():
        if column in cols:
            return g
    return None


def claim_rows(spec, table, boxes):
    """One row per sentence of section 6.2: the claim, the cases, the columns present, MATCH / DIFFER / NOT RUN and
    why. `table` is the compare's table.json; `boxes` {column label: the run's box.json}."""
    by_case = {}
    for t in table["rows"]:
        by_case.setdefault(t["case"], []).append(t)
    columns = table["columns"]
    out = []
    six = ["pretrained_" + m for m in spec["pretrained"]]
    for claim in spec.get("claims", []):
        models_table = bool(claim.get("models_table"))
        # the Appendix C.4 row: the six models' digest rows, in every column present, plus their pinned operators
        cases = six if models_table else claim["cases"]
        want = claim["columns"]
        present = {g: [c["label"] for c in columns if group_of(spec, c.get("column") or c["device"]) == g]
                   for g in want}
        labels_all = [c["label"] for c in columns] if models_table else [x for g in want for x in present[g]]
        why, differ, held = ["no %s column" % g for g in want if not present[g]], [], []
        if models_table:
            why += ["%s: operators not pinned" % m for m, e in spec["pretrained"].items() if not e["prepared"].get("ops")]
        for cid in cases:
            if cid not in by_case:
                why.append("%s not in the record (its tier did not run, or no peer was given)" % cid)
                continue
            for t in by_case[cid]:
                for label in labels_all:
                    state = t["cells"].get(label, {}).get("state", "missing")
                    if state == "differs":
                        differ.append("%s.%s differs in %s" % (cid, t["output"], label))
                    elif state != "ok":
                        why.append("%s.%s %s in %s" % (cid, t["output"], state, label))
                    elif claim.get("saved_on"):
                        saved = ((boxes.get(label) or {}).get("peer") or {}).get("column")
                        if group_of(spec, saved) == claim["saved_on"]:
                            held.append("%s: saved on %s, reloaded on %s, MATCH" % (cid, saved, label))
                        else:
                            why.append("%s in %s reloaded a save from %s, not %s" % (cid, label, saved,
                                                                                     claim["saved_on"]))
        if claim.get("saved_on") and held and not differ:
            # one reload of a save from the named vendor, verified MATCH by the core, is the sentence; the other peer
            # cases are context
            verdict, why = "MATCH", held
        elif claim.get("saved_on") and not held and not differ:
            verdict, why = "NOT RUN", why or ["no reload of a %s save" % claim["saved_on"]]
        else:
            verdict = "DIFFER" if differ else ("NOT RUN" if why else "MATCH")
            why = differ + why
        out.append(dict(id=claim["id"], sentence=claim["sentence"], cases=cases,
                        columns={g: present[g] for g in want} if want else {"all": labels_all},
                        verdict=verdict, why="; ".join(why[:12]) + ("; ..." if len(why) > 12 else "")))
    return out


def model_rows(spec, table):
    """One row per pretrained model as Appendix C.4 lists them: source, files (url, SHA-256, bytes), the prepared
    file's SHA-256 and operators, the input, the digest per column (or the cell's state)."""
    cells = {t["case"]: t["cells"] for t in table["rows"] if t["output"] == "output0"}
    out = []
    for mid, e in spec["pretrained"].items():
        got = cells.get("pretrained_" + mid, {})
        out.append(dict(id=mid, name=e["name"], route=e["route"], source=e["source"], prepare=e["prepare"]["how"],
                        files=[{k: f.get(k) for k in ("name", "url", "sha256", "bytes")} for f in e["files"]],
                        prepared={k: e["prepared"].get(k) for k in ("sha256", "bytes", "opset", "ops", "versions")},
                        input=e["input"], input_shape=e["input_shape"],
                        digests={label: (c.get("sha256") if c.get("state") in ("ok", "differs") else c.get("state"))
                                 for label, c in got.items()}))
    return out


def claims_md(claims, models, table):
    labels = [c["label"] for c in table["columns"]]
    md = ["# Section 6.2, sentence by sentence", "",
          "Written by `%s compare` from this directory's table.json. A claim is MATCH when every output of its cases "
          "has the same digest (or the core's MATCH verdict) in every column it needs, DIFFER when one differs, and "
          "NOT RUN when a column or a case is absent, skipped or failed (the reason is given)." % TOOL, "",
          "| claim (the paper's sentence) | cases | columns present | verdict | why |", "|---|---|---|---|---|"]
    for c in claims:
        cols = "; ".join("%s: %s" % (g, ", ".join(v) or "none") for g, v in (c["columns"] or {}).items()) or "-"
        md.append("| %s | %s | %s | **%s** | %s |" % (c["sentence"], ", ".join(c["cases"]), cols, c["verdict"],
                                                     c["why"] or "-"))
    md += ["", "## The models of Appendix C.4", "",
           "| model | route | source (url, bytes, SHA-256) | imported file SHA-256 | operators | input | " +
           " | ".join(labels) + " |", "|---|---|---|---|---|---|" + "---|" * len(labels)]
    for m in models:
        src = "<br>".join("%s (%s bytes, `%s`)" % (f["url"], f["bytes"], f["sha256"]) for f in m["files"])
        ops = ", ".join("%s x%d" % (k, v) for k, v in (m["prepared"].get("ops") or {}).items()) or "not pinned"
        md.append("| %s | %s | %s | `%s` | %s | %s %s | %s |" % (
            m["name"], m["route"], src, m["prepared"].get("sha256"), ops, m["input"],
            "x".join(str(d) for d in m["input_shape"]),
            " | ".join("`%s`" % str(m["digests"].get(label))[:16] if m["digests"].get(label) else "-"
                       for label in labels)))
    return "\n".join(md) + "\n"


def cmd_compare(args):
    spec = load_cases()
    rc, problems = compare(args.dirs, args.write, expected=expected_pairs(spec, args.dirs),
                           verdicts=verdict_pairs(spec), by_device=True, show="verdict",
                           title="Custom-model identity table", tool="%s compare" % TOOL)
    record = Path(args.write)
    table = json.loads((record / "table.json").read_text())
    boxes = {}
    for c in table["columns"]:
        b = Path(c["run"]) / "box.json"
        boxes[c["label"]] = json.loads(b.read_text()) if b.is_file() else {}
    claims = claim_rows(spec, table, boxes)
    models = model_rows(spec, table)
    # the section record (evidence_record's layout: record.json and cases.jsonl beside the README; the compare above
    # already removed the previous comparison whole)
    er.write_record(record, dict(tool="%s compare" % TOOL, date=er.now(), runs=[str(d) for d in args.dirs],
                                 table=table["stamp"], claims=claims, problems=len(problems),
                                 columns=[dict(label=c["label"], column=c.get("column"), device=c["device"],
                                               host=c["host"], arch=boxes[c["label"]].get("arch"),
                                               peer=boxes[c["label"]].get("peer")) for c in table["columns"]]),
                    [dict(kind="claim", **c) for c in claims] + [dict(kind="model", **m) for m in models])
    (record / CLAIMS_MD).write_text(claims_md(claims, models, table))
    for p in problems[:50]:
        print("custom_model_evidence: %s" % p)
    if len(problems) > 50:
        print("custom_model_evidence: ... %d more in %s/table.json" % (len(problems) - 50, args.write))
    for c in claims:
        print("custom_model_evidence: CLAIM %-28s %-8s %s" % (c["id"], c["verdict"], c["why"][:160]))
    print("custom_model_evidence: COMPARE runs=%d problems=%d table=%s claims=%s" % (
        len(args.dirs), len(problems), record / "table.md", record / CLAIMS_MD))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, text in (("pin", cmd_pin, "fetch the pretrained models, fill the REQUIRED pins in cases.json"),
                           ("fetch", cmd_fetch, "fetch and prepare the pinned pretrained models into --models-dir")):
        f = sub.add_parser(name, help=text)
        f.add_argument("--model", default=None, help="pretrained ids, comma separated (default: all six)")
        f.add_argument("--models-dir", default=str(MODELS_DIR))
        if name == "pin":
            f.add_argument("--repin", action="store_true", help="replace the prepared file's pinned values")
        f.set_defaults(fn=fn)
    p = sub.add_parser("run", help="run the tier's cases on one column's core library; the core's digests and verdicts")
    p.add_argument("--device", required=True, choices=er.DEVICES)
    p.add_argument("--out", required=True)
    p.add_argument("--peer", default=None, help="another column's run directory: reload its saved models here")
    p.add_argument("--tier", default="all", choices=("all",) + TIERS)
    p.add_argument("--models-dir", default=str(MODELS_DIR), help="where fetch put the pretrained files")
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
