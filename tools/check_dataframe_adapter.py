#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The DataFrame front-end's installed-wheel check. A test controller, never product code.

    python3 tools/check_dataframe_adapter.py --out DIR

Run with the interpreter of a venv that holds the installed mojolearn wheel (tools/adapter_wheel_smoke.py
runs it there). For each of pandas, Polars and pyarrow that imports, one small table is fitted and
transformed, and the result must be the bytes of the same estimator called on the equivalent NumPy
array (the native Arrow admission, bindings/arrow_table_unpack.mojo); then
`mojolearn.adapters.dataframe.transform` must return the input's container kind with its column names.
A library that is not installed is recorded as absent. Writes DIR/dataframe-results.json; exit 1 when a
check failed or no library is installed.
"""
import argparse
import json
import pathlib
import sys


def _tables(x, names):
    """{library: table} of x for each importable library."""
    cols = x.T.copy()
    out = {}
    try:
        import pandas as pd
        out["pandas"] = pd.DataFrame(x, columns=names)
    except ImportError:
        pass
    try:
        import polars as pl
        out["polars"] = pl.DataFrame({n: cols[j] for j, n in enumerate(names)})
    except ImportError:
        pass
    try:
        import pyarrow as pa
        out["pyarrow"] = pa.table({n: cols[j] for j, n in enumerate(names)})
    except ImportError:
        pass
    return out


def _names_of(table):
    return list(getattr(table, "column_names", None) or table.columns)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import mojolearn as ml
    from mojolearn.adapters import dataframe
    x = np.random.default_rng(11).normal(size=(64, 3)).astype(np.float32)
    names = ["a", "b", "c"]
    reference = ml.StandardScaler().fit(x)
    expected = np.ascontiguousarray(reference.transform(x)).tobytes()
    results, failures = {}, []
    for library, table in _tables(x, names).items():
        try:
            scaler = ml.StandardScaler().fit(table)
            same = np.ascontiguousarray(scaler.transform(table)).tobytes() == expected
            framed = dataframe.transform(scaler, table)
            kind = type(framed) is type(table) and _names_of(framed) == names
            results[library] = dict(bits=same, container=kind)
            if not same:
                failures.append(f"{library}: transform bytes differ from the NumPy input's")
            if not kind:
                failures.append(f"{library}: adapter returned {type(framed).__name__} {_names_of(framed)}")
        except Exception as exc:  # recorded, never hidden: the check fails
            results[library] = dict(error=f"{type(exc).__name__}: {exc}")
            failures.append(f"{library}: {type(exc).__name__}: {exc}")
    for library in ("pandas", "polars", "pyarrow"):
        results.setdefault(library, "absent")
    if all(v == "absent" for v in results.values()):
        failures.append("no DataFrame library is installed")
    report = dict(results=results, failures=failures, status="FAILED" if failures else "PASSED")
    (a.out / "dataframe-results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"dataframe adapter: {report['status']} {results}" + ("" if not failures else " " + "; ".join(failures)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
