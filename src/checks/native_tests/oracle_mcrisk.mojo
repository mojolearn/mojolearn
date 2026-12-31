# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The quantitative-finance family `mojolearn.mcrisk` against its pinned reference fixtures (lane oracle-G7,
2026-12-04).

Each public function with a reference has one file under checks/oracle_fixtures/mcrisk/ (written once, offline, by
tools/oracle/gen_mcrisk.py from py_vollib's closed forms in float64, the documented historical VaR/ES definitions and
statsmodels' copulas; the file names the reference and its version). A case gives the call's float32 words and this
family's option words (gen_mcrisk.py's docstring); this check makes the door's decisions through the same typed
functions the door calls (mcrisk/risk.mojo `mc_tail_count`, mcrisk/copula.mojo `copula_check_theta`), runs the host
table's entry (mcrisk/host_run.mojo `mcrisk_bs_host`, `mcrisk_iv_host`, `mcrisk_var_host`, `mcrisk_stress_host`,
`mcrisk_copula_host`: the CPU column of the door's `McDriver`) and compares every output with the case's tolerance and
reason. The files are independent units across the host cores (`check_cases`).

The simulation and Monte Carlo functions have no same-stream reference; their invariants (closed-form moments of GBM,
OU and Heston paths, Black-Scholes for the European price, the geometric Asian closed form, barrier in-out parity,
Longstaff-Schwartz's American put, the Monte Carlo VaR closed forms) are mcrisk/checks/paths_check.mojo and
risk_check.mojo (checks/native_tests/mcrisk_paths.mojo, mcrisk_risk.mojo).

    pixi run mojo run -I . checks/native_tests/oracle_mcrisk.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from mcrisk.host_run import mcrisk_bs_host, mcrisk_iv_host, mcrisk_var_host, mcrisk_stress_host, mcrisk_copula_host
from mcrisk.risk import mc_tail_count
from mcrisk.copula import copula_check_theta, COP_GAUSS, COP_T, COP_FIT
from mcrisk.mcrisk_run import mcrisk_copula_out

#: One file per public function with a reference (gen_mcrisk.py BUILDERS).
comptime MCRISK_ORACLE_FILES = 17


def _slots(c: OracleCase) -> List[List[Float32]]:
    """The case's input slots as owned float32 lists (their addresses go to the entry)."""
    var bufs = List[List[Float32]]()
    for s in range(len(c.ins)):  # small-loop(a case's input slots)
        bufs.append(c.ins[s].words.copy())
    return bufs^


def _bs(c: OracleCase) raises -> List[List[Float64]]:
    """MC_BS: inputs S, K, t, r, sigma, q, cp with their strides (the door's `_Broadcast` strides)."""
    var n = c.items
    var bufs = _slots(c)
    require(len(bufs) == 7, c.label() + ": MC_BS takes 7 input slots")
    var dst = List[Float32](length=n, fill=Float32(0))
    var a: Array[Int, 8] = [Int(bufs[0].unsafe_ptr()), Int(bufs[1].unsafe_ptr()), Int(bufs[2].unsafe_ptr()),
                            Int(bufs[3].unsafe_ptr()), Int(bufs[4].unsafe_ptr()), Int(bufs[5].unsafe_ptr()),
                            Int(bufs[6].unsafe_ptr()), Int(dst.unsafe_ptr())]
    var p: Array[Int, 10] = [n, c.word("WHAT", -1), c.ins[0].stride, c.ins[1].stride, c.ins[2].stride, c.ins[3].stride,
                             c.ins[4].stride, c.ins[5].stride, c.ins[6].stride, 0]  # (0: no address is device memory)
    mcrisk_bs_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
    _ = a^
    _ = p^
    _ = len(bufs)  # the inputs are read through `a`: named past the call (AGENTS.md part 6)
    var res = List[List[Float64]]()
    res.append(widen(dst))
    return res^


def _iv(c: OracleCase) raises -> List[List[Float64]]:
    """MC_IV: inputs price, S, K, t, r, q, cp; words MAXITER; float TOL (the door's float64 word)."""
    var n = c.items
    var bufs = _slots(c)
    require(len(bufs) == 7, c.label() + ": MC_IV takes 7 input slots")
    var dst = List[Float32](length=n, fill=Float32(0))
    var status = List[Int32](length=n, fill=Int32(0))
    var a: Array[Int, 9] = [Int(bufs[0].unsafe_ptr()), Int(bufs[1].unsafe_ptr()), Int(bufs[2].unsafe_ptr()),
                            Int(bufs[3].unsafe_ptr()), Int(bufs[4].unsafe_ptr()), Int(bufs[5].unsafe_ptr()),
                            Int(bufs[6].unsafe_ptr()), Int(dst.unsafe_ptr()), Int(status.unsafe_ptr())]
    var p: Array[Int, 10] = [n, c.word("MAXITER", 100), c.ins[0].stride, c.ins[1].stride, c.ins[2].stride,
                             c.ins[3].stride, c.ins[4].stride, c.ins[5].stride, c.ins[6].stride, 0]
    var f: Array[Float64, 1] = [c.real("TOL", 1e-6)]
    mcrisk_iv_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
    _ = a^
    _ = p^
    _ = f^
    _ = len(bufs)
    _ = len(status)
    var res = List[List[Float64]]()
    res.append(widen(dst))
    return res^


def _var(c: OracleCase) raises -> List[List[Float64]]:
    """MC_VAR: words N, M; float CONF; input the (N, M) P&L. The tail count (and the empty and confidence refusals)
    come from `mc_tail_count`, as in the door."""
    var n = c.word("N", -1)
    var m = c.word("M", -1)
    var k = mc_tail_count(n, c.real("CONF", 0.99), "value_at_risk")
    var bufs = _slots(c)
    var v = List[Float32](length=m, fill=Float32(0))
    var e = List[Float32](length=m, fill=Float32(0))
    var a: Array[Int, 3] = [Int(bufs[0].unsafe_ptr()), Int(v.unsafe_ptr()), Int(e.unsafe_ptr())]
    var p: Array[Int, 4] = [n, m, k, 0]
    mcrisk_var_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
    _ = a^
    _ = p^
    _ = len(bufs)
    var res = List[List[Float64]]()
    res.append(widen(v))
    res.append(widen(e))
    return res^


def _stress(c: OracleCase) raises -> List[List[Float64]]:
    """MC_STRESS: words S, M; inputs positions (M) and scenarios (S, M)."""
    var s = c.word("S", -1)
    var m = c.word("M", -1)
    var bufs = _slots(c)
    var dst = List[Float32](length=max(s, 1), fill=Float32(0))
    var a: Array[Int, 3] = [Int(bufs[0].unsafe_ptr()), Int(bufs[1].unsafe_ptr()), Int(dst.unsafe_ptr())]
    var p: Array[Int, 3] = [s, m, 0]
    mcrisk_stress_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
    _ = a^
    _ = p^
    _ = len(bufs)
    var res = List[List[Float64]]()
    res.append(widen(dst))
    return res^


def _copula(c: OracleCase) raises -> List[List[Float64]]:
    """MC_COPULA: words FAMILY, TASK, N, D; input 0 the raw parameter words, input 1 the observations. The
    Archimedean domain refusals come from `copula_check_theta` (the door's); status 1 is the door's refusal of a
    correlation matrix that is not positive definite. A fit writes float64 words (d x d, or theta)."""
    var family = c.word("FAMILY", -1)
    var task = c.word("TASK", -1)
    var n = c.word("N", -1)
    var d = c.word("D", -1)
    var bufs = _slots(c)
    var elliptical = family == COP_GAUSS or family == COP_T
    if not elliptical and task != COP_FIT:
        copula_check_theta(family, task, Float64(bufs[0][0]), "copula")
    # the fit's float64 words: the door's output layout (mcrisk/mcrisk_run.mojo), d x d or theta's one word
    var fit_out = mcrisk_copula_out(COP_FIT, elliptical, n, d)
    var fit_words = fit_out.rows * (fit_out.cols if fit_out.cols > 0 else 1)
    var dst = List[Float32](length=max(n, 1), fill=Float32(0))
    var dst64 = List[Float64](length=fit_words, fill=0.0)
    var status = List[Int32](length=1, fill=Int32(0))
    var dst_addr = Int(dst64.unsafe_ptr()) if task == COP_FIT else Int(dst.unsafe_ptr())
    var a: Array[Int, 4] = [Int(bufs[0].unsafe_ptr()), Int(bufs[1].unsafe_ptr()), dst_addr, Int(status.unsafe_ptr())]
    var p: Array[Int, 7] = [family, task, n, d, 0, 0, len(bufs[0])]
    var failed = mcrisk_copula_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
    _ = a^
    _ = p^
    _ = len(bufs)
    _ = len(status)
    if failed == 1:
        raise Error("ValueError: copula: corr is not positive definite")
    var res = List[List[Float64]]()
    if task == COP_FIT:
        res.append(dst64^)
    else:
        res.append(widen(dst))
    _ = len(dst)
    return res^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "MC_BS":
        return _bs(c)
    if c.op == "MC_IV":
        return _iv(c)
    if c.op == "MC_VAR":
        return _var(c)
    if c.op == "MC_STRESS":
        return _stress(c)
    if c.op == "MC_COPULA":
        return _copula(c)
    raise Error("unknown mcrisk operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _mcrisk_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("mcrisk")
    var fx = oracle_read(paths[unit], "mcrisk")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a native call over its items)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_mcrisk_oracle() raises:
    var n = len(oracle_index("mcrisk"))
    require(n == MCRISK_ORACLE_FILES, "src/checks/oracle_fixtures/mcrisk/INDEX lists " + String(n) + " files, expected "
            + String(MCRISK_ORACLE_FILES))
    check_cases("mcrisk oracle", n, _mcrisk_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
