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


def _align_space_signs(mut used: List[Float32], want: List[Float64], n: Int, k: Int, t: Int):
    """native-fix2: the generator records transform(X) in csp_space with MNE's OWN filter signs (LAPACK's, arbitrary:
    tools/oracle/gen_signal_csp.py `case` canonicalizes filters_ and patterns_ only), so component j's N x T words
    are the canonical ones times an unknown sign s_j (SPoC csp_space: every word of a component negated). The one
    freedom is that sign: s_j is the sign of the dot product of this component's words with the fixture's, and the
    words are compared after it, at the case's own tolerance (nothing else is fitted to the fixture)."""
    if len(want) != len(used):
        return  # a size mismatch is the comparison's to report
    for j in range(k):  # small-loop(the components)
        var dot = 0.0
        for i in range(n):  # driver-loop: the epochs
            for s in range(t):  # driver-loop: the times
                var at = (i * k + j) * t + s
                dot += Float64(used[at]) * want[at]
        if dot < 0.0:
            for i in range(n):  # driver-loop: the epochs
                for s in range(t):  # driver-loop: the times
                    var at = (i * k + j) * t + s
                    used[at] = -used[at]


def _drop_null(values: List[Float32], n: Int, k: Int, inner: Int, mask: Int) -> List[Float32]:
    """audit native-fix3: the cells of the components NOT in `mask` (bit j: component j), laid out n x k x inner,
    in order (the generator's NULLMASK: tools/oracle/gen_signal_csp.py `case` leaves the same components out)."""
    var kept = List[Float32]()
    for e in range(n):  # driver-loop: the epochs (a comparison copy)
        for j in range(k):  # small-loop(the components)
            if ((mask >> j) & 1) == 0:
                for s in range(inner):  # driver-loop: the cells of one component (1, or T in csp_space)
                    kept.append(values[(e * k + j) * inner + s])
    return kept^


def _null_power_check(x: List[Float32], filters: List[Float32], n: Int, c: Int, t: Int, k: Int, mask: Int,
                      label: String) raises:
    """audit native-fix3: the components the fixture leaves out (NULLMASK) carry no power in Mojolearn either, by the
    generator's rule (`null_components`): every epoch's band power mean_t (f_j . x_e[:, t])^2 below float32's eps
    times the largest band power of any of the first k components in any epoch. So the comparison still fails when
    Mojolearn's filter of that component maps the data to real power."""
    var power = List[Float64](length=n * k, fill=0.0)
    var top = 0.0
    for e in range(n):  # driver-loop: the epochs (the check's own band powers)
        for j in range(k):  # small-loop(the components)
            var acc = 0.0
            for s in range(t):  # driver-loop: the times
                var v = 0.0
                for a in range(c):  # small-loop(the channels)
                    v += Float64(filters[j * c + a]) * Float64(x[(e * c + a) * t + s])
                acc += v * v
            power[e * k + j] = acc / Float64(t)
            if power[e * k + j] > top:
                top = power[e * k + j]
    var bound = top * 1.1920928955078125e-07  # float32's eps
    for j in range(k):  # small-loop(the components)
        if ((mask >> j) & 1) != 0:
            for e in range(n):  # driver-loop: the epochs
                require(power[e * k + j] < bound, label + ": component " + String(j) + " is powerless in the "
                        + "reference (NULLMASK) but carries band power " + String(power[e * k + j]) + " in epoch "
                        + String(e) + " (bound " + String(bound) + ")")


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
        # (the NULLDIR cases are gone: native-fix2 2026-12-08, generator gen_signal_csp.py `gen_spoc`)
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
        # audit native-fix3: the components the generator found powerless (NULLMASK) are checked powerless here
        # too, then left out of mean_, std_ and transform on this side as on the fixture's
        var mask = c.word("NULLMASK", 0)
        var inner = req.t if req.transform_into == CSP_INTO_SPACE else 1
        var kept_k = fit.k
        if mask != 0:
            _null_power_check(x, fit.filters, req.n, req.c, req.t, fit.k, mask, c.label())
            for j in range(fit.k):  # small-loop(the components)
                if ((mask >> j) & 1) != 0:
                    kept_k -= 1
        results.append(widen(f))
        results.append(widen(p))
        results.append(widen(_drop_null(fmean, 1, fit.k, 1, mask)))
        results.append(widen(_drop_null(fstd, 1, fit.k, 1, mask)))
        var used = _drop_null(feats, req.n, fit.k, inner, mask)
        if req.transform_into == CSP_INTO_SPACE and len(c.outs) > 4:
            _align_space_signs(used, c.outs[4].want, req.n, kept_k, req.t)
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
    require(n == CSP_ORACLE_FILES, "src/checks/oracle_fixtures/signal_csp/INDEX lists " + String(n) + " files, expected "
            + String(CSP_ORACLE_FILES))
    check_cases("signal CSP oracle", n, _csp_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
