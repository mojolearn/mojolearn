#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The REPORT writer of the imaging end-to-end harness (lane imaging-e2e-1, 2026-11-29): one table

    model | imports | max diff | cpu == gpu bits | sliding window diff | fp16 diff | first refusal

to <results>/e2e_imaging_report.md, every row in full to <results>/e2e_imaging_rows.json, and below the table the
refusal and error texts verbatim. Differences are max |ours - torch| / max |torch| (the manifest's tolerance beside
it, PASS or FAIL). Called by run_mojolearn.py after its units; standalone it rebuilds the report from a results
dir: `python tools/e2e/imaging/imaging_report.py --ref <reference dir> --out <results dir>`. Pure Python: no NumPy,
no torch, no mojolearn (the bits column is read from the rows file run_mojolearn.py wrote).
"""
from __future__ import annotations

import argparse
import json
import os
import time


def _f(c):
    """'3.1e-06 PASS' for one comparison dict, or its error."""
    if not c:
        return "-"
    if c.get("error"):
        return "ERR " + str(c["error"])[:60]
    v = "%.2g" % c["rel"] if isinstance(c.get("rel"), (int, float)) else "?"
    nan = "" if c.get("nan_agree", True) else " NaN-mismatch"
    return "%s%s %s" % (v, nan, "PASS" if c.get("ok") else "FAIL")


def _worst(cs):
    cs = [c for c in cs if c]
    if not cs:
        return None
    bad = [c for c in cs if not c.get("ok")]
    pool = bad or cs
    return max(pool, key=lambda c: c.get("rel", float("inf")) if isinstance(c.get("rel"), (int, float)) else float("inf"))


def _first_line(s, n=110):
    s = (s or "").strip().splitlines()
    return (s[0][:n] + ("..." if len(s[0]) > n or len(s) > 1 else "")) if s else ""


def write(manifest, rows, bits, devices, out, seconds=None):
    by = {(r["name"], r["device"]): r for r in rows}
    names = [m["name"] for m in manifest["models"]]
    lines = ["# Imaging models end to end: Mojolearn against PyTorch", "",
             "Written %s by tools/e2e/imaging/run_mojolearn.py; reference %s (torch %s, created %s on %s); devices %s%s." %
             (time.strftime("%Y-%m-%d %H:%M:%S"), manifest.get("reference_dir", "?"), manifest.get("torch", "?"),
              manifest.get("created", "?"), manifest.get("host", "?"), ",".join(devices),
              "" if seconds is None else "; %ss" % seconds), "",
             "Differences: max |ours - torch| / max |torch| over each output, the worst output shown, PASS within the "
             "row's tolerance (float32 %s, float16 %s). `max diff`: the imported ONNX program (cpu / gpu) and, for the "
             "nnU-Net family, the Sequential twin with the same weights. `cpu == gpu bits`: every array both devices "
             "wrote, byte for byte (identical mode)." % (manifest.get("tolerances", {}).get("float32_rel", "1e-4"),
                                                         manifest.get("tolerances", {}).get("float16_rel", "1e-2")),
             "",
             "| model | imports | max diff | cpu == gpu bits | sliding window diff | fp16 diff | first refusal |",
             "|---|---|---|---|---|---|---|"]
    notes = []
    for m in manifest["models"]:
        n = m["name"]
        if m.get("status") != "ok":
            lines.append("| %s | reference failed | - | - | - | - | %s |" % (n, _first_line(m.get("error", ""))))
            notes.append(("%s (reference)" % n, m.get("error", "")))
            continue
        cells_imp, cells_diff, cells_swi, cells_fp, refusal = [], [], [], [], ""
        for d in devices:
            r = by.get((n, d))
            if r is None:
                cells_imp.append("%s: not run" % d)
                continue
            imp = r.get("import", "?")
            cells_imp.append("%s: %s" % (d, imp))
            if imp != "imported" and not refusal:
                refusal = "%s: %s" % (d, _first_line(r.get("refusal", "")))
            if r.get("refusal") or r.get("errors") or r.get("log_tail"):
                notes.append(("%s on %s" % (n, d), json.dumps({k: r[k] for k in ("refusal", "errors", "log_tail",
                                                                                  "import_traceback_tail")
                                                                if k in r}, indent=1, default=str)))
            w = _worst(r.get("outputs") or [])
            diff = "%s import %s" % (d, _f(w)) if w else ("%s import -" % d)
            tw = r.get("twin") or {}
            if tw:
                diff += "; twin %s" % _f(tw.get("predict"))
                if tw.get("errors"):
                    notes.append(("%s twin on %s" % (n, d), json.dumps(tw["errors"], indent=1, default=str)))
                if "sliding_window" in tw or "sliding_window_fp16" in tw:
                    cells_swi.append("%s %s / fp16 %s" % (d, _f(tw.get("sliding_window")),
                                                          _f(tw.get("sliding_window_fp16"))))
                if "fp16" in tw:
                    cells_fp.append("%s %s" % (d, _f(tw.get("fp16"))))
            cells_diff.append(diff)
        b = bits.get(n)
        if b is None:
            bcell = "n/a (one device)" if len(devices) < 2 else "n/a (a device did not run)"
        elif not b:
            bcell = "n/a (no outputs on both)"
        else:
            parts = []
            for k, v in b.items():
                if k == "import_outputs_differing":
                    continue
                parts.append("%s %s" % (k, "yes" if v else "NO"))
            if b.get("import_outputs_differing"):
                parts.append("differing: " + ",".join(b["import_outputs_differing"]))
            bcell = ", ".join(parts)
        swi = "; ".join(cells_swi) or ("n/a (ImportedProgram has no sliding window)" if not m.get("sliding_window")
                                       else "-")
        fp = "; ".join(cells_fp) or ("n/a (ImportedProgram has no float16 run)" if not m.get("fp16") else "-")
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (n, "; ".join(cells_imp), "; ".join(cells_diff), bcell,
                                                               swi, fp, refusal.replace("|", "\\|")))
    lines += ["", "## Reference rows", ""]
    for m in manifest["models"]:
        if m.get("status") == "ok":
            extra = []
            if m.get("twin"):
                extra.append("twin check %.2g" % m["twin"].get("twin_check_rel", float("nan")))
            if m.get("sliding_window"):
                sw = m["sliding_window"]
                extra.append("sliding window %s, %s windows, volume %s" % (sw.get("implementation"), sw.get("windows"),
                                                                          sw.get("volume")))
            lines.append("- %s: %s; graph ops %s%s" % (m["name"], m.get("weights_note", ""),
                                                        ", ".join("%s %s" % kv for kv in m.get("graph", {}).get("ops", {}).items()),
                                                        ("; " + "; ".join(extra)) if extra else ""))
    if notes:
        lines += ["", "## Refusals and errors, verbatim", ""]
        for title, text in notes:
            lines += ["### " + title, "", "```", str(text), "```", ""]
    path = os.path.join(out, "e2e_imaging_report.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "e2e_imaging_rows.json"), "w") as f:
        json.dump({"devices": devices, "bits": bits, "rows": rows, "models": names}, f, indent=1, default=str)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(os.path.join(a.ref, "MODELS.json")) as f:
        man = json.load(f)
    with open(os.path.join(a.out, "e2e_imaging_rows.json")) as f:
        saved = json.load(f)
    print(write(man, saved["rows"], saved["bits"], saved["devices"], a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
