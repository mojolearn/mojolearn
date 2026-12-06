# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""CSP and SPoC against their pinned MNE fixtures (lane new-csp, 2026-12-06): checks/oracle_fixtures/signal_csp/
*.oracle, written once, offline, by tools/oracle/gen_signal_csp.py (RUN OWED: the orchestrator runs it once with
--write and commits the files; its docstring gives the words). Each case is fitted and transformed by the host
column (signal/host/csp_host.mojo: the CPU column of the C library), its filters and patterns put in the generator's
canonical sign (`_canonical`: each filter row times the sign of its largest-magnitude entry, its pattern row too),
and every output compared with the case's tolerance and reason. The files are independent units across the host
cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_signal_csp.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from signal.csp import CspRequest, CspTransform, CSP_KIND_CSP, CSP_KIND_SPOC, CSP_KIND_XDAWN, CSP_INTO_SPACE
from signal.host.csp_host import csp_fit_host, csp_transform_host

#: one file per estimator (CSP, SPoC, Xdawn: audit-new-csp)
comptime CSP_ORACLE_FILES = 3


def _canonical(mut f: List[Float32], mut p: List[Float32], rows: Int, cols: Int):
    """The generator's sign rule (tools/oracle/gen_signal_csp.py `canonical`)."""
    for j in range(rows):  # small-loop(the filters)
        var k = 0
        for a in range(1, cols):  # small-loop(the channels)
            if abs(f[j * cols + a]) > abs(f[j * cols + k]):
                k = a
        if f[j * cols + k] < Float32(0):
            for a in range(cols):  # small-loop(the channels)
                f[j * cols + a] = -f[j * cols + a]
                p[j * cols + a] = -p[j * cols + a]


def _null_row(f: List[Float32], rows: Int, cols: Int) -> Int:
    """The null component of a NULLDIR case (tools/oracle/gen_signal_csp.py `case_nulldir`): the filter row of the
    largest norm (its B-normalized filter ~ u / sqrt(u' C u), u'C u rounding-level)."""
    var best = 0
    var best_n = -1.0
    for j in range(rows):  # small-loop(the filters)
        var s = 0.0
        for a in range(cols):  # small-loop(the channels)
            s += Float64(f[j * cols + a]) * Float64(f[j * cols + a])
        if s > best_n:
            best_n = s
            best = j
    return best


def _drop_col(values: List[Float32], rows: Int, cols: Int, which: Int) -> List[Float32]:
    """The rows x cols row-major matrix without column `which` (a vector is 1 x cols)."""
    var out = List[Float32](capacity=rows * (cols - 1))
    for i in range(rows):  # small-loop(the matrix's rows)
        for a in range(cols):  # small-loop(the columns)
            if a != which:
                out.append(values[i * cols + a])
    return out^


def _drop_row(values: List[Float32], rows: Int, cols: Int, which: Int, center: Bool) -> List[Float32]:
    """The rows x cols row-major matrix without row `which`; center: each kept row minus its mean (a filter row
    projected off u = ones / sqrt(C), the generator's `f - f.mean(axis=1)`)."""
    var out = List[Float32](capacity=(rows - 1) * cols)
    for j in range(rows):  # small-loop(the matrix's rows)
        if j == which:
            continue
        var m = 0.0
        if center:
            for a in range(cols):  # small-loop(the channels)
                m += Float64(values[j * cols + a])
            m /= Float64(cols)
        for a in range(cols):  # small-loop(the channels)
            out.append(Float32(Float64(values[j * cols + a]) - m))
    return out^


def _run_xdawn(c: OracleCase) raises:
    """AUDIT (audit-new-csp): pyriemann's Xdawn: words N, C, T, K, NFILTER; inputs X and the class codes; outputs
    filters_, patterns_, evokeds_ (each row in the generator's canonical sign: the filter row's largest-magnitude
    entry positive, its pattern and evoked rows flipped with it) and transform(X) flattened."""
    var results = List[List[Float64]]()
    try:
        var req = CspRequest()
        req.kind = CSP_KIND_XDAWN
        req.n = c.word("N", 0)
        req.c = c.word("C", 0)
        req.t = c.word("T", 0)
        req.classes = c.word("K", 0)
        req.n_components = c.word("NFILTER", 4)
        req.transform_into = CSP_INTO_SPACE
        var x = c.ins[0].words.copy()
        var second = c.ins[1].words.copy()
        var codes = List[Int32](capacity=len(second))
        for i in range(len(second)):  # driver-loop: the fixture's class codes
            codes.append(Int32(Int(second[i])))
        req.x = Int(x.unsafe_ptr())
        req.codes = Int(codes.unsafe_ptr())
        var fit = csp_fit_host(req)
        var f = fit.filters.copy()
        var p = fit.patterns.copy()
        var ev = fit.evokeds.copy()
        for j in range(fit.k):  # small-loop(the filter rows): the canonical sign, evokeds flipped with the filter
            var k = 0
            for a in range(1, req.c):  # small-loop(the channels)
                if abs(f[j * req.c + a]) > abs(f[j * req.c + k]):
                    k = a
            if f[j * req.c + k] < Float32(0):
                for a in range(req.c):  # small-loop(the channels)
                    f[j * req.c + a] = -f[j * req.c + a]
                    p[j * req.c + a] = -p[j * req.c + a]
                for s in range(req.t):  # small-loop(the times)
                    ev[j * req.t + s] = -ev[j * req.t + s]
        var words = req.n * fit.k * req.t
        var feats = List[Float32](length=max(words, 1), fill=Float32(0))
        var tr = CspTransform()
        tr.n = req.n
        tr.c = req.c
        tr.t = req.t
        tr.k = fit.k
        tr.into = CSP_INTO_SPACE
        tr.dst = Int(feats.unsafe_ptr())
        csp_transform_host(tr, req.x, f, fit.mean, fit.std)
        results.append(widen(f))
        results.append(widen(p))
        results.append(widen(ev))
        var used = List[Float32](length=words, fill=Float32(0))
        for i in range(words):  # driver-loop: the transform's cells (a copy for the comparison)
            used[i] = feats[i]
        results.append(widen(used))
        _ = x^
        _ = second^
        _ = codes^
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(min(len(c.outs), len(results))):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _run_case(c: OracleCase) raises:
    if c.op == "XDAWN":
        _run_xdawn(c)
        return
    var results = List[List[Float64]]()
    try:
        var req = CspRequest()
        req.kind = CSP_KIND_SPOC if c.op == "SPOC" else CSP_KIND_CSP
        req.n = c.word("N", 0)
        req.c = c.word("C", 0)
        req.t = c.word("T", 0)
        req.classes = c.word("K", 0)
        req.n_components = c.word("NCOMP", 4)
        req.reg = c.word("REG", 0)
        req.reg_value = c.real("REGV", 0.0)
        req.log = c.word("LOG", -1)
        req.cov_est = c.word("COV_EST", 0)
        req.transform_into = c.word("INTO", 0)
        req.norm_trace = c.word("NORM_TRACE", 0) != 0
        req.rank = c.word("RANK", -1)
        req.order = c.word("ORDER", 0)
        var x = c.ins[0].words.copy()
        var second = c.ins[1].words.copy()
        var codes = List[Int32](capacity=len(second))
        for i in range(len(second)):  # driver-loop: the fixture's class codes, as the core hands them over
            codes.append(Int32(Int(second[i])))
        req.x = Int(x.unsafe_ptr())
        if req.kind == CSP_KIND_SPOC:
            req.y = Int(second.unsafe_ptr())
        else:
            req.codes = Int(codes.unsafe_ptr())
        var fit = csp_fit_host(req)
        var f = fit.filters.copy()
        var p = fit.patterns.copy()
        var fmean = fit.mean.copy()
        var fstd = fit.std.copy()
        var rows = fit.rank
        # a NULLDIR case (csp-fix, 2026-12-06; generator `case_nulldir`): the rounding-determined null component
        # dropped (its own position here), the other filter rows projected off u, as the generator does with MNE's
        var null_at = -1
        if c.word("NULLDIR", 0) != 0:
            require(fit.k == rows and rows == req.c and req.transform_into != CSP_INTO_SPACE,
                    c.label() + ": a NULLDIR case keeps every component in average_power")
            null_at = _null_row(f, rows, req.c)
            f = _drop_row(f, rows, req.c, null_at, True)
            p = _drop_row(p, rows, req.c, null_at, False)
            fmean = _drop_col(fmean, 1, fit.k, null_at)
            fstd = _drop_col(fstd, 1, fit.k, null_at)
            rows -= 1
        _canonical(f, p, rows, req.c)
        var words = req.n * fit.k * (req.t if req.transform_into == CSP_INTO_SPACE else 1)
        var feats = List[Float32](length=max(words, 1), fill=Float32(0))
        var tr = CspTransform()
        tr.n = req.n
        tr.c = req.c
        tr.t = req.t
        tr.k = fit.k
        tr.into = req.transform_into
        tr.log = req.log != 0
        tr.dst = Int(feats.unsafe_ptr())
        csp_transform_host(tr, req.x, fit.filters, fit.mean, fit.std)
        results.append(widen(f))
        results.append(widen(p))
        results.append(widen(fmean))
        results.append(widen(fstd))
        var used = List[Float32](length=words, fill=Float32(0))
        for i in range(words):  # driver-loop: the transform's cells (a copy for the comparison)
            used[i] = feats[i]
        if null_at >= 0:
            used = _drop_col(used, req.n, fit.k, null_at)
        results.append(widen(used))
        _ = x^
        _ = second^
        _ = codes^
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(min(len(c.outs), len(results))):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _csp_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("signal_csp")
    var fx = oracle_read(paths[unit], "signal_csp")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one estimator's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_signal_csp_oracle() raises:
    var n = len(oracle_index("signal_csp"))
    require(n == CSP_ORACLE_FILES, "checks/oracle_fixtures/signal_csp/INDEX lists " + String(n) + " files, expected "
            + String(CSP_ORACLE_FILES))
    check_cases("signal CSP oracle", n, _csp_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
