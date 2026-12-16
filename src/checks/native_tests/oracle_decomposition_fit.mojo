# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`PCA` and `TruncatedSVD` against their pinned scikit-learn fixtures (lane oracle-G3b, 2026-12-04).

Each has one file under checks/oracle_fixtures/decomposition_fit/ (written once, offline, by
tools/oracle/gen_decomposition_fit.py; the file names the reference and its version). A case gives X and the
request words the door builds (bindings/pca_fit_native_door.mojo: count, keep_mode, fraction, dense = svd_solver
'full', whiten; bindings/tsvd_native_door.mojo: the randomized route, its oversamples / iterations / seed); this check
runs the host column's fit (decomposition/pca_native_host.mojo `pca_host_native_v1`; for TruncatedSVD's
algorithm='randomized', the door's route, the host decomposition provider x_decomp/tsvd_native_decomp.mojo
`tsvd_decomp_native_v1[HostExec, NoRDev, False]` (bindings/_mojolearn_x_decomp_host.mojo), through their typed
drivers) and compares, each component
(and its transform column) signed by its largest-magnitude entry as the generator signs the reference.

    pixi run mojo run -I . checks/native_tests/oracle_decomposition_fit.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from x_decomp.pca_native_api import PCANativeDriver, PCAFoldStore, PCAFitRequest, PCA_CAP_EXACT, PCA_CAP_FULL
from x_decomp.pca_fit_run import pca_fit_route, pca_check_shape, pca_keep_mode, pca_keep_plan, pca_check_solver_count
from decomposition.pca_native_host import pca_host_native_v1
from x_decomp.tsvd_native_api import TSVDNativeDriver, TSVDFitRequest, TSVD_RANDOMIZED
# The randomized route is the decomposition provider's (x_decomp_tsvd_randomized); the estimators image's
# `tsvd_host_native_v1` serves the exact routes and refuses it (oracle-1, 2026-12-05: every TSVD case raised
# "TruncatedSVD host estimator does not provide this fit route").
from x_decomp.tsvd_native_decomp import tsvd_decomp_native_v1
from x_decomp.host import HostExec
from x_decomp.pca_randomized import NoRDev

comptime DECOMPOSITION_FIT_ORACLE_FILES = 2


def _head(values: List[Float32], count: Int) -> List[Float64]:
    var out = List[Float64](length=max(count, 1), fill=0.0)
    for i in range(count):  # driver-loop: over one small result's cells (a widening copy)
        out[i] = Float64(values[i])
    return out^


def _component_signs(comps: List[Float32], keep: Int, cols: Int) -> List[Float64]:
    """+-1 per component: the sign of its largest-magnitude entry (the first of equals)."""
    var signs = List[Float64](length=max(keep, 1), fill=1.0)
    for i in range(keep):  # driver-loop: over the components
        var best = Float64(-1.0)
        for j in range(cols):  # driver-loop: over one component's entries
            var v = Float64(comps[i * cols + j])
            if abs(v) > best:
                best = abs(v)
                signs[i] = 1.0 if v >= 0.0 else -1.0
    return signs^


def _pca(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 0)
    var cols = c.word("COLS", 0)
    # The door's RUN (core/pca_fit_run.mojo) builds the request words from the case's parameters: DENSE is
    # svd_solver='full', KEEP_MODE the n_components kind, COUNT the given integer, FRACTION the given float.
    var route = pca_fit_route(c.word("DENSE", 0) != 0, False, cols, PCA_CAP_EXACT | PCA_CAP_FULL)
    pca_check_shape(route, rows, cols, 1)
    var keep_mode = pca_keep_mode(c.word("KEEP_MODE", 0), False)
    var count = pca_keep_plan(keep_mode, rows, cols, c.real("FRACTION", 0.0), True, c.word("COUNT", 0))
    pca_check_solver_count(route, count, rows, cols)
    if count != c.word("COUNT", 0):
        raise Error("PCA plan count " + String(count) + " differs from the case's " + String(c.word("COUNT", 0)))
    var x = c.ins[0].words.copy()
    var components = List[Float32](length=count * cols, fill=0.0)
    var mean = List[Float32](length=cols, fill=0.0)
    var variance = List[Float32](length=count, fill=0.0)
    var ratio = List[Float32](length=count, fill=0.0)
    var singular = List[Float32](length=count, fill=0.0)
    var projected = List[Float32](length=rows * count, fill=0.0)
    var request = PCAFitRequest(Int(x.unsafe_ptr()), Int(components.unsafe_ptr()), Int(mean.unsafe_ptr()),
        Int(variance.unsafe_ptr()), Int(ratio.unsafe_ptr()), Int(singular.unsafe_ptr()), Int(projected.unsafe_ptr()),
        rows, cols, count, route.dense, keep_mode, c.word("WHITEN", 0) != 0, route.randomized, 0, 0,
        False, 0, True, c.real("FRACTION", 0.0), PCAFoldStore())
    var answer = PCANativeDriver(pca_host_native_v1).fit(request)
    if answer.finite != 0 or answer.in_range != 0:
        raise Error("PCA fit status finite " + String(answer.finite) + " in_range " + String(answer.in_range))
    var keep = answer.keep
    var signs = _component_signs(components, keep, cols)
    var comps = _head(components, keep * cols)
    for i in range(keep):  # driver-loop: over the components (the sign convention)
        for j in range(cols):  # driver-loop: over one component
            comps[i * cols + j] *= signs[i]
    var z = _head(projected, rows * count)
    for r in range(rows):  # driver-loop: over the transform's rows (the same signs)
        for k in range(min(keep, count)):  # driver-loop: over one row's components
            z[r * count + k] *= signs[k]
    var out = List[List[Float64]]()
    var kept: List[Float64] = [Float64(keep)]
    out.append(kept^)
    out.append(_head(mean, cols))
    out.append(_head(singular, keep))
    out.append(_head(variance, keep))
    out.append(_head(ratio, keep))
    out.append(comps^)
    out.append(z^)
    var noise: List[Float64] = [answer.noise]
    out.append(noise^)
    _ = x^
    return out^


def _tsvd(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 0)
    var cols = c.word("COLS", 0)
    var count = c.word("COUNT", 0)
    var x = c.ins[0].words.copy()
    var components = List[Float32](length=count * cols, fill=0.0)
    var singular = List[Float32](length=count, fill=0.0)
    var variance = List[Float32](length=count, fill=0.0)
    var ratio = List[Float32](length=count, fill=0.0)
    var request = TSVDFitRequest(Int(x.unsafe_ptr()), Int(components.unsafe_ptr()), Int(singular.unsafe_ptr()),
        Int(variance.unsafe_ptr()), Int(ratio.unsafe_ptr()), rows, cols, count, c.word("OVERSAMPLES", 10),
        c.word("ITERATIONS", 0), c.word("AUTO", 1) != 0, c.word("SEED", 0), True, TSVD_RANDOMIZED, PCAFoldStore())
    var answer = TSVDNativeDriver(tsvd_decomp_native_v1[HostExec, NoRDev, False]).fit(request)
    if answer.finite != 0 or answer.in_range != 0:
        raise Error("TruncatedSVD fit status finite " + String(answer.finite) + " in_range " + String(answer.in_range))
    var signs = _component_signs(components, count, cols)
    var comps = _head(components, count * cols)
    for i in range(count):  # driver-loop: over the components (the sign convention)
        for j in range(cols):  # driver-loop: over one component
            comps[i * cols + j] *= signs[i]
    var out = List[List[Float64]]()
    out.append(comps^)
    out.append(_head(singular, count))
    out.append(_head(variance, count))
    out.append(_head(ratio, count))
    _ = x^
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "PCA":
        return _pca(c)
    if c.op == "TSVD":
        return _tsvd(c)
    raise Error("unknown decomposition_fit operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _file(unit: Int) raises:
    var paths = oracle_index("decomposition_fit")
    var fx = oracle_read(paths[unit], "decomposition_fit")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_decomposition_fit_oracle() raises:
    var n = len(oracle_index("decomposition_fit"))
    require(n == DECOMPOSITION_FIT_ORACLE_FILES, "src/checks/oracle_fixtures/decomposition_fit/INDEX lists " + String(n)
            + " files, expected " + String(DECOMPOSITION_FIT_ORACLE_FILES))
    check_cases("decomposition_fit oracle", n, _file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
