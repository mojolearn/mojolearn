#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE INSTALLED CATALOG MODELS THROUGH THE CORE (lane verify-in-core round 2, 2026-12-08; lane old-python-release's
ask: the shipped mojolearn/models/mnist-12-opset13.onnx had only an old-Python reader, bindings/mojolearn/
_verify_api_models.py, deleted with the old verify).

    python3 tools/ops/core_verify_catalog.py [--out REPORT.json]

For every model file the package ships (in MOJOLEARN_MODELS_DIR when set, as tools/ops/core_verify_column.sh sets it
to the package's own models directory, else `<mojolearn_capi package>/models/`; a file the catalog pins as a package
file that is missing there is a failure, never a skip: audit w525a) that the catalog
(transformer/model_catalog.json, `models[].name`, its import file name) names, the core's own
`models.verify_catalog_entry` runs it on the catalog's check input (`check.input`: numpy's default_rng(seed)
standard normal of the first input's shape, float32; its first 16 hex digits of SHA-256 must equal `check.input_digest`)
and answers the output digest and whether it matches the digest recorded for this version and mode. The core
computes and judges; this tool only builds the catalog's input and prints the core's report. Exit 0 when every model
answered match true (or null: no digest recorded for this version yet, said on its line), 1 when one is false or
refused, 2 when no model file ships.

Run by tools/ops/core_verify_column.sh (its `catalog` step) with the column's library loaded through
MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME. Serial by nature: one or two model files, one run each.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "src" / "transformer" / "model_catalog.json"  # under the import root src/ (2026-12-09)


def catalog_input(check, spec):
    import numpy
    x = numpy.random.default_rng(int(check.get("seed", 0))).standard_normal(tuple(spec["shape"]), dtype=numpy.float32)
    digest = hashlib.sha256(x.tobytes()).hexdigest()[:16]
    want = check.get("input_digest")
    if want and digest != want:
        raise ValueError("the check input's digest is %s, the catalog records %s" % (digest, want))
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="", help="write every model's report here (JSON)")
    args = ap.parse_args(argv)
    import mojolearn_capi
    from mojolearn_capi import _generated_functions as F
    # (audit w525a) the models directory the column names (tools/ops/core_verify_column.sh sets MOJOLEARN_MODELS_DIR:
    # --models-dir, the shipped package's own, else the checkout's copy), else the adapter's own
    models_dir = Path(os.environ.get("MOJOLEARN_MODELS_DIR") or
                      Path(mojolearn_capi.__file__).resolve().parent / "models")
    catalog = json.loads(CATALOG.read_text())["models"]
    reports, bad = [], 0
    for entry in catalog:
        # audit w526a: the shipped file's name is the entry's "package" pin when it has one (MNIST-12, MobileNet V3
        # Small, BERT-Tiny), else the file its import string names; was the first quoted word of the import string,
        # which for BERT-Tiny is its repository's name
        pkg = entry.get("package") if isinstance(entry.get("package"), dict) else {}
        imp = str(entry.get("import", ""))
        name = pkg.get("file") or (imp.split("'")[1] if "'" in imp else "")
        path = models_dir / name if name else None
        if pkg.get("file") and (path is None or not path.is_file()):
            # (audit w525a) a file the package ships (its "package" pin) that is not there is a FAILURE, never a skip
            reports.append({"name": entry["name"], "match": False, "file": str(path),
                            "refused": "the packaged file %s is not in %s" % (name, models_dir)})
            bad += 1
            print("core_verify_catalog: %s %s MISSING from %s (a file the package ships)" % (
                entry["name"], name, models_dir))
            continue
        if path is None or not path.is_file():
            continue
        if (entry.get("check") or {}).get("input_kind", "image") != "image":
            # this tool builds the catalog's float check input only; a model of token ids (BERT-Tiny) is run on its
            # fixed ids by its verify test (identity.models-catalog.bert-tiny-run), not here
            print("core_verify_catalog: %s %s not run here (check input %r: its verify test runs it)" % (
                entry["name"], path.name, (entry.get("check") or {}).get("input_kind")))
            continue
        try:
            x = catalog_input(entry.get("check") or {}, entry["inputs"][0])
            answer = F.verify_catalog_entry(entry["name"], source=str(path), inputs=[x])
            report = json.loads(answer) if isinstance(answer, (str, bytes, bytearray)) else answer
        except Exception as e:  # the core's refusal, in its words
            report = {"name": entry["name"], "match": False, "refused": "%s: %s" % (type(e).__name__, e)}
        report["file"] = str(path)
        reports.append(report)
        match = report.get("match")
        bad += match is False
        print("core_verify_catalog: %s %s digest %s expected %s match %s%s" % (
            entry["name"], path.name, report.get("digest"), report.get("expected"), match,
            "  (" + report["refused"] + ")" if report.get("refused") else ""))
    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=1) + "\n")
    if not reports:
        print("core_verify_catalog: no catalog model file ships in %s" % models_dir)
        return 2
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
