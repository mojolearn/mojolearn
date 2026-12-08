#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The MAX format converter's smoke against an INSTALLED mojolearn wheel. A test controller, never product code.

    VENV/bin/python tools/check_max_adapter.py --out DIR

Run with the interpreter of a venv that holds the installed wheel and MAX (`pip install max`), from outside any
checkout (tools/adapter_wheel_smoke.py phase `max` and the box smoke's adapters step do both). It imports
`mojolearn.adapters.max` from the installed package and checks:

  - host: a small float32 host Buffer goes through to_array with no copy (the array views the buffer's memory),
    LinearRegression fits and predicts on it with the bytes of the same fit on the NumPy arrays, and to_buffer hands
    the prediction back as a Buffer over the prediction's memory (no copy) with the same bytes;
  - device (only when MAX sees an accelerator): the same buffers on the accelerator come back through to_array with
    the same bytes (MAX's one device-to-host copy), and the round trip's prediction equals the host one;
  - refusals: a strided slice, a bfloat16 buffer, a column-major result and a non-array are refused by name.

The converter has no identity lanes of its own (AGENTS.md "Framework adapters are the same API in another format"):
the estimators' lanes are the identity evidence. Writes DIR/max-smoke.json {status PASSED|FAILED, checks,
problems}; exit 0 for PASSED, 1 for FAILED.
"""
import argparse
import json
import pathlib
import sys
import traceback

SCHEMA = "mojolearn.max-smoke.v1"


def _data():
    import numpy as np
    x = np.arange(24, dtype=np.float32).reshape(8, 3) / np.float32(8)
    y = (x @ np.array([1.0, -2.0, 0.5], dtype=np.float32) + np.float32(0.25)).astype(np.float32)
    return x, y


def _front_end(name):
    """The format converter `name` of the shipped adapter: `mojolearn_capi.adapters.<name>` (lane old-python-core
    moved the converters there; the old package's is never imported)."""
    import importlib
    import mojolearn_capi
    try:
        return importlib.import_module("mojolearn_capi.adapters." + name)
    except ImportError:
        module = getattr(getattr(mojolearn_capi, "adapters", None), name, None)
        if module is None:
            raise
        return module


def _host(out):
    import numpy as np
    import mojolearn_capi as mojolearn
    from max.driver import Buffer
    ml_max = _front_end("max")
    x, y = _data()
    xb, yb = Buffer.from_dlpack(x), Buffer.from_dlpack(y)
    xa, ya = ml_max.to_array(xb), ml_max.to_array(yb)
    assert np.shares_memory(xa, x) and np.shares_memory(ya, y), "to_array copied a host buffer"
    assert xa.dtype == np.float32 and xa.shape == (8, 3), (xa.dtype, xa.shape)
    pred = mojolearn.LinearRegression().fit(xa, ya).predict(xa)
    want = mojolearn.LinearRegression().fit(x, y).predict(x)
    assert np.asarray(pred).tobytes() == np.asarray(want).tobytes(), "the fit on MAX data differs from NumPy's"
    back = ml_max.to_buffer(pred)
    assert type(back).__name__ == "Buffer" and tuple(back.shape) == tuple(np.asarray(pred).shape), back
    view = np.from_dlpack(back)
    assert np.shares_memory(view, np.asarray(pred)), "to_buffer copied the result"
    assert view.tobytes() == np.asarray(pred).tobytes()
    return dict(rows=8, features=3, prediction_bytes=len(view.tobytes()))


def _device(out):
    import numpy as np
    import mojolearn_capi as mojolearn
    from max import driver
    ml_max = _front_end("max")
    if driver.accelerator_count() == 0:
        return dict(skipped="MAX sees no accelerator on this machine")
    gpu = driver.Accelerator()
    x, y = _data()
    xd, yd = driver.Buffer.from_dlpack(x).to(gpu), driver.Buffer.from_dlpack(y).to(gpu)
    xa, ya = ml_max.to_array(xd), ml_max.to_array(yd)
    assert xa.tobytes() == x.tobytes() and ya.tobytes() == y.tobytes(), "the device round trip changed the bytes"
    pred = mojolearn.LinearRegression().fit(xa, ya).predict(xa)
    want = mojolearn.LinearRegression().fit(x, y).predict(x)
    assert np.asarray(pred).tobytes() == np.asarray(want).tobytes()
    back = ml_max.to_buffer(pred).to(gpu)
    assert ml_max.to_array(back).tobytes() == np.asarray(pred).tobytes()
    return dict(device=str(gpu))


def _raises(kind, call):
    try:
        call()
    except kind as exc:
        return str(exc)
    raise AssertionError(f"expected {kind.__name__}")


def _refused(out):
    import numpy as np
    from max.driver import Buffer
    from max.dtype import DType
    ml_max = _front_end("max")
    x, _ = _data()
    strided = Buffer.from_dlpack(x)[:, :2]
    texts = dict(
        strided=_raises(ValueError, lambda: ml_max.to_array(strided)),
        bfloat16=_raises(TypeError, lambda: ml_max.to_array(Buffer(DType.bfloat16, [2, 2]))),
        column_major=_raises(ValueError, lambda: ml_max.to_buffer(np.asfortranarray(x))),
        not_an_array=_raises(TypeError, lambda: ml_max.to_buffer([1.0, 2.0])))
    assert "contiguous" in texts["strided"] and "float32" in texts["bfloat16"], texts
    assert "C-contiguous" in texts["column_major"] and "mojolearn.Array" in texts["not_an_array"], texts
    return dict(refused=sorted(texts))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = dict(schema=SCHEMA, checks={}, problems=[])
    for name, check in (("host", _host), ("device", _device), ("refusals", _refused)):  # glue: over the checks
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
