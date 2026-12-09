#!/usr/bin/env python3
"""THE CATALOG CHECK INPUT for the verify lane identity.models-catalog.verify-entry (audit of lane fault-arms,
2026-12-09; arm coverage-catalog-output_digest in tools/identity_lanes/coverage_sabotage.tsv).

models.verify_catalog_entry refuses every input but the catalog's check input (src/transformer/model_catalog.json, a
model's "check": "input" is a NumPy expression, "input_digest" the SHA-256 of its float32 bytes, first 16 hex). The
core cannot draw it (randstreams/numpy_pcg64.mojo has NumPy's float64 ziggurat only; a float32 standard_normal uses
the float tables) and no file in the repository holds the words, so a verify lane must carry them as literal data.
This reference tool (testing tooling, never product: AGENTS.md "No Python in the runtime") draws the input with NumPy,
checks it against the catalog's input_digest, and prints it as the lane's array entry:

    python3 tools/ops/catalog_check_input.py [--model mnist-12]

prints one JSON object {"key": "inputs", "dtype": "F32", "shape": [...], "data": [...]} (float32 values written by
repr of their float64 widening, so the lane's float32 bytes are the drawn bytes), rc 1 when the digest differs.
The orchestrator pastes it into the lane's call (the lane text is in ~/mojolearn-evidence/briefs-20261209/
fault-arms-AUDIT.md, item F2).

Serial by nature: one draw of a few hundred values.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CATALOG = REPO / "src" / "transformer" / "model_catalog.json"


def _models(doc):
    """The catalog's model records (a list, or a dict of records under "models")."""
    models = doc.get("models", doc) if isinstance(doc, dict) else doc
    if isinstance(models, dict):
        return [dict(v, name=v.get("name", k)) for k, v in models.items()]
    return list(models)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="mnist-12")
    args = ap.parse_args()
    import numpy  # a reference tool's dependency, never the product's

    doc = json.loads(CATALOG.read_text(encoding="utf-8"))
    rows = [m for m in _models(doc) if m.get("name") == args.model]
    if len(rows) != 1:
        print("catalog_check_input: no single catalog model named %r" % args.model, file=sys.stderr)
        return 1
    check = rows[0]["check"]
    expr = check["input"]
    if not expr.startswith("numpy.random.default_rng("):
        print("catalog_check_input: check input %r is not a default_rng draw" % expr, file=sys.stderr)
        return 1
    x = eval(expr, {"__builtins__": {}}, {"numpy": numpy})  # the catalog's own expression, a NumPy draw only
    x = numpy.ascontiguousarray(x, dtype=numpy.float32)
    got = hashlib.sha256(x.tobytes()).hexdigest()[:16]
    if got != check["input_digest"]:
        print("catalog_check_input: digest %s, catalog %s" % (got, check["input_digest"]), file=sys.stderr)
        return 1
    # the values as JSON numbers: repr of each float32's float64 widening (exact, so the lane's float32 is the draw)
    data = ", ".join(repr(float(v)) for v in x.reshape(-1))
    print('{"key": "inputs", "dtype": "F32", "shape": %s, "data": [%s]}' % (json.dumps(list(x.shape)), data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
