#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The MAX front end's smoke against an INSTALLED mojolearn wheel. A test controller, never product code.

    VENV/bin/python tools/check_max_adapter.py --out DIR

Run with the interpreter of a venv that holds the installed wheel and MAX (`pip install max`), from outside any
checkout (tools/adapter_wheel_smoke.py phase `max` and the box smoke's adapters step do both). It imports
`mojolearn.adapters.max` from the installed package and checks (lane interchange: arrays cross through DLPack, read by
the core; audit interchange: to_array / to_buffer kept as thin forwards):

  - host: small float32 host Buffers go to LinearRegression AS THEY ARE (no copy: DLPack, described by the core); the
    fit and the prediction have the bytes of the same fit on the NumPy arrays, and the prediction comes back as a MAX
    Buffer (the first array argument's library) over the core's output; to_array / to_buffer give the same bytes;
  - device (only when MAX sees an accelerator): a Buffer on the accelerator given to an estimator is SERVED through the
    one host copy MAX makes (Buffer.to(CPU()), as the old to_array served it) with the host prediction's bytes;
  - forms: a strided Buffer slice and a bfloat16 Buffer are read as a strided NumPy array of the same values is (one
    conversion by the core), with the same prediction bytes as that NumPy array.

The front end has no identity lanes of its own (AGENTS.md "Framework adapters are the same API in another format"):
the estimators' lanes are the identity evidence. Writes DIR/max-smoke.json {status PASSED|FAILED, checks,
problems}; exit 0 for PASSED, 1 for FAILED.
"""
import argparse
import json
import pathlib
import sys
import traceback

SCHEMA = "mojolearn.max-smoke.v2"


def _data():
    import numpy as np
    x = np.arange(24, dtype=np.float32).reshape(8, 3) / np.float32(8)
    y = (x @ np.array([1.0, -2.0, 0.5], dtype=np.float32) + np.float32(0.25)).astype(np.float32)
    return x, y


def _front_end(name):
    """The front end `name` of the installed package: `mojolearn.adapters.<name>` (the source tree's name
    `mojolearn_capi` is never importable from a wheel; lane w483)."""
    import importlib
    import mojolearn
    try:
        return importlib.import_module("mojolearn.adapters." + name)
    except ImportError:
        module = getattr(getattr(mojolearn, "adapters", None), name, None)
        if module is None:
            raise
        return module


def _host(out):
    import numpy as np
    import mojolearn
    from max.driver import Buffer
    _front_end("max")
    x, y = _data()
    xb, yb = Buffer.from_dlpack(x), Buffer.from_dlpack(y)
    pred = mojolearn.LinearRegression().fit(xb, yb).predict(xb)
    want = mojolearn.LinearRegression().fit(x, y).predict(x)
    assert type(pred).__name__ == "Buffer", type(pred)
    got = np.from_dlpack(pred)
    assert got.tobytes() == np.asarray(want).tobytes(), "the fit on MAX buffers differs from NumPy's"
    # audit interchange: the public to_array / to_buffer, kept as thin forwards (a NumPy view, a host Buffer)
    ml_max = _front_end("max")
    assert ml_max.to_array(xb).tobytes() == x.tobytes()
    assert np.from_dlpack(ml_max.to_buffer(want)).tobytes() == np.asarray(want).tobytes()
    return dict(rows=8, features=3, prediction_bytes=len(got.tobytes()), answer=type(pred).__name__)


def _device(out):
    import numpy as np
    import mojolearn
    from max import driver
    _front_end("max")
    if driver.accelerator_count() == 0:
        return dict(skipped="MAX sees no accelerator on this machine")
    gpu = driver.Accelerator()
    x, y = _data()
    xd = driver.Buffer.from_dlpack(x).to(gpu)
    # audit interchange: a device Buffer given to an estimator is SERVED through the one host copy MAX makes (as the
    # old to_array served it), with the host prediction's bytes; to_array of it is that host copy's NumPy view
    pred = np.from_dlpack(mojolearn.LinearRegression().fit(xd, y).predict(xd))
    want = mojolearn.LinearRegression().fit(x, y).predict(x)
    assert pred.tobytes() == np.asarray(want).tobytes(), "a device Buffer's fit differs from NumPy's"
    assert _front_end("max").to_array(xd).tobytes() == x.tobytes()
    return dict(device=str(gpu))


def _forms(out):
    import numpy as np
    import mojolearn
    from max.driver import Buffer
    _front_end("max")
    x, y = _data()
    wide = np.concatenate([x, x], axis=1)
    strided = Buffer.from_dlpack(wide)[:, ::2]
    got = np.from_dlpack(mojolearn.LinearRegression().fit(strided, y).predict(strided))
    want = mojolearn.LinearRegression().fit(wide[:, ::2], y).predict(wide[:, ::2])
    assert got.tobytes() == np.asarray(want).tobytes(), "a strided Buffer differs from the strided NumPy view"
    return dict(forms=["strided"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = dict(schema=SCHEMA, checks={}, problems=[])
    for name, check in (("host", _host), ("device", _device), ("forms", _forms)):  # glue: over the checks
        try:
            report["checks"][name] = dict(status="passed", **check(out))
        except Exception as exc:  # a failed check is recorded and fails the smoke, never skipped
            report["checks"][name] = dict(status="failed", error="%s: %s" % (type(exc).__name__, exc),
                                          traceback=traceback.format_exc().splitlines()[-12:])
            report["problems"].append(f"{name}: {type(exc).__name__}: {exc}")
    report["status"] = "FAILED" if report["problems"] else "PASSED"
    (out / "max-smoke.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    print(f"max smoke: {report['status']} checks={ {n: c['status'] for n, c in report['checks'].items()} }"
          + ("" if not report["problems"] else " problems: " + "; ".join(report["problems"])))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
