# SPDX-License-Identifier: Apache-2.0
"""THE PYTHON RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane xlang-identity; contract:
verification/records/cross_language_identity/README.md). Every case is made through the generated Python adapter over
the C library (python_capi/mojolearn_capi: `Ridge(alpha=...)`, `fit`, `predict`, `coef_`, ...), not the existing
`mojolearn` wheel; each output is written in the case's dtype, row-major, to <out_dir>/<case>.<output>.bin;
<out_dir>/<case>.status is "ok" or the exception's text.

    PYTHONPATH=python_capi python3 tests/xlang_identity/python/run_cases.py <cases_dir> <out_dir>

The library is the one mojolearn_capi loads (MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR, MOJOLEARN_LIB_NAME). Reads
cases.json itself. Needs numpy. Serial by nature: eight small fits sharing one library.
"""
import json
import os
import sys

import numpy as np

from mojolearn_capi import _generated_estimators as gen

DTYPES = {"F32": "<f4", "F64": "<f8", "I32": "<i4", "I64": "<i8"}
KINDS = {"int": int, "float": float, "bool": bool, "str": str}


def load(cases_dir, spec):
    a = np.fromfile(os.path.join(cases_dir, spec["file"]), dtype=DTYPES[spec["dtype"]])
    return a.reshape(spec["shape"])


def put(out, cid, name, value, dtype):
    """The words as the core answered them, row-major and little-endian. The adapter's element type must BE the case's
    dtype: nothing is converted here (a float32 widened and narrowed back, or a float read as an integer, would hide
    what the core answered); another element type fails the case, in words."""
    want = np.dtype(DTYPES[dtype])
    arr = np.asarray(value)
    if arr.dtype.kind != want.kind or arr.dtype.itemsize != want.itemsize:
        raise TypeError("xlang_python: %s.%s: the adapter returns %s, cases.json says %s" % (cid, name, arr.dtype, dtype))
    arr = np.ascontiguousarray(arr).astype(want, copy=False)  # row-major; a byte swap only on a big-endian host
    with open(os.path.join(out, "%s.%s.bin" % (cid, name)), "wb") as f:
        f.write(arr.tobytes())


def run(case, inputs, out):
    params = {p["name"]: KINDS[p["kind"]](p["value"]) for p in case["params"]}
    model = getattr(gen, case["estimator"])(**params)
    fit = case["fit"]
    args = (inputs[fit["X"]],) + ((inputs[fit["y"]],) if fit.get("y") else ())
    fitted = getattr(model, fit["method"])(*args)
    if fit.get("output") is not None:
        put(out, case["id"], fit["output"]["name"], fitted, fit["output"]["dtype"])
    for o in case["outputs"]:
        if "method" in o:
            value = getattr(model, o["method"])(inputs[o["X"]])
        else:
            value = getattr(model, o["attribute"])
        put(out, case["id"], o["name"], value, o["dtype"])


def value_of(node):
    """A digests case's tagged node (cases.json "digests_about") as the Python value: int, float, bool, str (a NUL kept),
    None, list, tuple, dict with str keys in the given order. Layout only."""
    tag, x = next(iter(node.items()))
    if tag in ("int", "bool", "text", "none"):
        return x
    if tag == "float":
        return float(x)
    if tag == "list":
        return [value_of(v) for v in x]
    if tag == "tuple":
        return tuple(value_of(v) for v in x)
    return {key: value_of(v) for key, v in x}


def run_digest(case, out):
    """lane thin2-core: digest(value) through the generated Python adapter (one TREE sent; the core writes the
    structure text and hashes it); its 64 lower-case hex digits written as their ASCII bytes."""
    from mojolearn_capi import _generated_functions as fns
    text = fns.digest(value_of(case["value"]))
    if not isinstance(text, str) or len(text) != 64:
        raise TypeError("xlang_python: %s: digest answered %r, not 64 hex digits" % (case["id"], text))
    with open(os.path.join(out, "%s.digest.bin" % case["id"]), "wb") as f:
        f.write(text.encode("ascii"))


def main(argv):
    if len(argv) != 3:
        print("usage: run_cases.py <cases_dir> <out_dir>", file=sys.stderr)
        return 2
    cases_dir, out = argv[1], argv[2]
    with open(os.path.join(cases_dir, "cases.json")) as f:
        spec = json.load(f)
    inputs = {name: load(cases_dir, a) for name, a in spec["arrays"].items()}
    failures = 0
    for case in spec["cases"]:
        status = "ok"
        try:
            run(case, inputs, out)
        except Exception as e:  # noqa: BLE001 - the case's text is its record
            status = "%s: %s" % (type(e).__name__, e)
            failures += 1
        with open(os.path.join(out, case["id"] + ".status"), "w") as f:
            f.write(status)
        print("xlang_python: %s %s" % (case["id"], "ok" if status == "ok" else "FAILED"))
    for case in spec.get("digests", []):  # lane thin2-core: the digest(value) cases
        status = "ok"
        try:
            run_digest(case, out)
        except Exception as e:  # noqa: BLE001 - the case's text is its record
            status = "%s: %s" % (type(e).__name__, e)
            failures += 1
        with open(os.path.join(out, case["id"] + ".status"), "w") as f:
            f.write(status)
        print("xlang_python: %s %s" % (case["id"], "ok" if status == "ok" else "FAILED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
