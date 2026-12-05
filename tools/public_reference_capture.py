#!/usr/bin/env python3
"""Capture the public tape and endpoint reference columns from an INSTALLED wheel (lane admit-tamper-owed, 2026-12-02).

`verify --tamper-test` also runs the public checks: the tape (`_verify_light`, judged against the shipped
`mojolearn/_verification_light_reference.py`) and the endpoints (`_verify_api_runner`, judged against
`mojolearn/_verification_api_reference.py`). Both references fingerprint the fixture source they were taken from;
when the fixtures change the shipped reference reads OWED until the columns are captured again from the release's
own wheels and admitted (tools/admit_public_references.py, at identity-admit, in the same commit as the lane table;
the repack ships them). 0.9.0 (freeze 87d64a5ac85b): both references dated from 0.8.67.dev0 / 0.8.63 and the
fixtures had moved since (d112a6e9c3 and 74 other commits), so the admission's tamper test read OWED and refused.

    python -I tools/public_reference_capture.py --column nvidia|amd|apple|cpu --out DIR [--jobs N]

writes DIR/public-references/<column>/:
    tape.json           the light tape capture, GPU side (vendor cuda / hip / metal; not on the cpu column)
    tape-cpu.json       the light tape capture, CPU side (device="cpu"): held to the GPU witness by the admission,
                        as verify holds it
    endpoints.json      the endpoint capture, GPU side (not on the cpu column)
    endpoints-cpu.json  the endpoint capture, CPU side (the CPU column of the endpoint reference)
    card.json           the pinned k-means stage card, GPU side (`verify --emit-reference`; not on the cpu column;
                        lane verify-ships, 2026-12-02): admitted as mojolearn/reference_cards/kmeans.identical.fp32.v1.card
                        when the Apple, NVIDIA and AMD cards agree stage for stage at one commit
    capture.json        each unit's exit status, seconds and log

Run it with the python of a venv holding the exact release wheels (numpy installed), from a directory without a
`mojolearn/` source tree. PARALLEL: the units are independent; each runs in its own process, all at once (up to
--jobs, default every unit: five on a GPU column, two on the cpu column; each is small, a few GiB at most). A unit
that fails leaves its file absent and the run exits 1; the admission then names the column owed. Nothing here
compares or decides: tools/admit_public_references.py does, fail closed.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

GPU_COLUMNS = ("nvidia", "amd", "apple")
COLUMNS = GPU_COLUMNS + ("cpu",)
#: unit -> (kind, side, file name)
UNITS = {
    "tape": ("tape", "gpu", "tape.json"),
    "tape-cpu": ("tape", "cpu", "tape-cpu.json"),
    "endpoints": ("endpoints", "gpu", "endpoints.json"),
    "endpoints-cpu": ("endpoints", "cpu", "endpoints-cpu.json"),
    "card": ("card", "gpu", "card.json"),
}


def units_for(column):
    return [u for u in UNITS if column != "cpu" or UNITS[u][1] == "cpu"]


def run_unit(unit, out):
    """One capture in this process; the report written to OUT. 0 when written."""
    kind, side, _ = UNITS[unit]
    os.environ.setdefault("MOJOLEARN_NUMERIC_MODE", "identical")
    if kind == "card":
        # the card CLI itself (`verify --emit-reference`), in its own process: one traced fit per process is the
        # trace's contract (bindings/mojolearn/_verify.py run_fixture)
        import tempfile
        card = os.path.join(tempfile.mkdtemp(prefix="public-reference-card-"), "kmeans.card")
        p = subprocess.run([sys.executable, "-I", "-m", "mojolearn", "verify", "--emit-reference", card],
                           capture_output=True, text=True, env=dict(os.environ, MOJOLEARN_NUMERIC_MODE="identical"))
        text = open(card, encoding="utf-8").read() if os.path.isfile(card) else ""
        Path(out).write_text(json.dumps(dict(format="mojolearn.reference-card-capture.v1", rc=p.returncode,
                                             text=text, log=(p.stdout + p.stderr)[-4000:]), indent=1,
                                        sort_keys=True) + "\n")
        return 0 if p.returncode == 0 and text else 1
    if kind == "tape":
        from mojolearn import _verify_light as light
        report = light.capture(side=side)
        Path(out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
        return 0 if report.get("status") == "CAPTURED" else 1
    from mojolearn import _verify_api_runner as api
    report = api.capture(Path(out), side=side)
    bad = [e for e, r in report["endpoints"].items() if r.get("status") not in ("captured", "not applicable")]
    return 1 if bad or report.get("pending") else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--column", required=True, choices=COLUMNS)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=0, help="concurrent units (0: every unit at once)")
    ap.add_argument("--unit", choices=tuple(UNITS), help=argparse.SUPPRESS)   # one unit, in this process
    ap.add_argument("--unit-out", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.unit:
        return run_unit(a.unit, a.unit_out)
    base = a.out / "public-references" / a.column
    base.mkdir(parents=True, exist_ok=True)
    units = units_for(a.column)
    jobs = a.jobs or len(units)
    pending, running, rows = list(units), [], {}
    while pending or running:
        while pending and len(running) < jobs:
            unit = pending.pop(0)
            path = base / UNITS[unit][2]
            if path.exists():
                path.unlink()
            log = open(base / (unit + ".log"), "w")
            argv_ = [sys.executable, "-I", os.path.abspath(__file__), "--column", a.column, "--out", str(a.out),
                     "--unit", unit, "--unit-out", str(path)]
            running.append((unit, path, log, time.monotonic(), subprocess.Popen(argv_, stdout=log,
                                                                               stderr=subprocess.STDOUT)))
        time.sleep(1)
        for item in list(running):
            unit, path, log, t0, proc = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            rc = proc.returncode if path.is_file() else (proc.returncode or 1)
            rows[unit] = dict(rc=rc, seconds=round(time.monotonic() - t0, 1), file=path.name if path.is_file() else None,
                              log=unit + ".log")
            print("public-reference %s %s: rc=%s %.0fs" % (a.column, unit, rc, rows[unit]["seconds"]), flush=True)
    (base / "capture.json").write_text(json.dumps(dict(format="mojolearn.public-reference-capture.v1",
                                                       column=a.column, units=rows), indent=1, sort_keys=True) + "\n")
    return 0 if all(r["rc"] == 0 for r in rows.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
