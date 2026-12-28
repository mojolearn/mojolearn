# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
"""The device column of woe_binning and psi (x_prep/scorecard_device.mojo, lane devices-gaps-a 2026-11-29: the rows
sorted across the threads by the segmented radix sort, then the per-feature bodies) against the host column
(x_prep/host/scorecard_host.mojo, the heap sort per feature), word for word, on small generated fixtures. The cases
share the one device context, so they run in order (`check_cases_serial`).

    unit 0  woe_binning: 2 features x 3000 rows of 37 distinct values (ties), every 41st row NaN, every 53rd the
            special code -1, CART prebins (ascending trend) and quantile prebins (auto trend): every table word
    unit 1  psi: one column of 5000 expected and 4000 actual rows (NaNs in both), quantile edges and a uniform grid
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from x_prep.scorecard_table import SC_OP_BIN_FIT, SC_OP_PSI
from x_prep.host.scorecard_host import scorecard_ops_host_v1
from x_prep.scorecard_device import scorecard_ops_device_v1
from x_prep.scorecard import (
    SC_PREBIN_CART, SC_PREBIN_QUANTILE, SC_TREND_ASCENDING, SC_TREND_AUTO, SC_PSI_QUANTILE, SC_PSI_UNIFORM,
    sc_oi_stride, sc_of_stride, sc_psi_oi_stride, sc_psi_of_stride,
)

comptime SCD_UNITS = 2


def _fa(mut v: List[Float32]) -> Int:
    return Int(v.unsafe_ptr())


def _ia(mut v: List[Int32]) -> Int:
    return Int(v.unsafe_ptr())


def _same_f(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths")
    for i in range(len(a)):  # small-loop(over the fixture's output words)
        var wa = a[i]
        var wb = b[i]
        require((wa != wa and wb != wb) or wa == wb, what + " word " + String(i) + ": " + String(wa) + " vs " + String(wb))


def _same_i(a: List[Int32], b: List[Int32], what: String) raises:
    require(len(a) == len(b), what + ": lengths")
    for i in range(len(a)):  # small-loop(over the fixture's output words)
        require(a[i] == b[i], what + " word " + String(i) + ": " + String(a[i]) + " vs " + String(b[i]))


def _value(i: Int, j: Int) -> Float32:
    """Row i of feature j: one of 37 values (ties), NaN every 41st row, the special code -1 every 53rd."""
    if i % 41 == 7:
        return Float32(0) / Float32(0)
    if i % 53 == 11:
        return Float32(-1)
    return Float32(((i * 7919 + j * 104729) % 37)) * Float32(0.25) + Float32(j)


def _unit_bin() raises:
    var n = 3000
    var d = 2
    var bmax = 6
    var x = List[Float32](length=n * d, fill=Float32(0))
    var y = List[Int32](length=n, fill=Int32(0))
    for i in range(n):  # small-loop(over the fixture)
        y[i] = Int32(1 if (i * 31 + 5) % 7 < 3 else 0)
        for j in range(d):  # small-loop(over the fixture's features)
            x[i * d + j] = _value(i, j)
    var kinds = List[Int32](length=d, fill=Int32(0))
    var special = List[Float32](length=1, fill=Float32(-1))
    for method in range(2):  # small-loop(over two prebinning methods)
        var outs_i = List[List[Int32]]()
        var outs_f = List[List[Float32]]()
        for side in range(2):  # small-loop(device, then host)
            var outi = List[Int32](length=d * sc_oi_stride(bmax), fill=Int32(-7))
            var outf = List[Float32](length=d * sc_of_stride(bmax), fill=Float32(-7))
            var cv = List[Float32](length=1, fill=Float32(0))
            var cb = List[Int32](length=1, fill=Int32(0))
            var addrs: List[Int] = [_fa(x), _ia(y), _ia(kinds), _fa(special), _ia(outi), _fa(outf), _fa(cv), _ia(cb)]
            var pm = SC_PREBIN_CART if method == 0 else SC_PREBIN_QUANTILE
            var trend = SC_TREND_ASCENDING if method == 0 else SC_TREND_AUTO
            # n, d, s, method, M, min_prebin, min_bin, max_bin, min_nb, max_nb, trend, min_ev, min_nev,
            # cat_cutoff's low word, has_cat, max_ev, max_nev, cat_cutoff's high word, the tree's leaves
            var ints: List[Int] = [n, d, 1, pm, 12, 30, 0, 0, 0, bmax, trend, 0, 0, 0, 0, 0, 0, 0, 12]
            var floats: List[Float64] = [0.0, 0.0, 0.0, 0.0]
            var entry: NativeDescriptorCall = scorecard_ops_device_v1 if side == 0 else scorecard_ops_host_v1
            _ = native_descriptor_call(entry, SC_OP_BIN_FIT, addrs, ints, floats)
            outs_i.append(outi^)
            outs_f.append(outf^)
            _ = cv^
            _ = cb^
        _same_i(outs_i[0], outs_i[1], "woe_binning ints, method " + String(method))
        _same_f(outs_f[0], outs_f[1], "woe_binning floats, method " + String(method))
    _ = x^
    _ = y^
    _ = kinds^
    _ = special^


def _unit_psi() raises:
    var ne = 5000
    var na = 4000
    var nb = 10
    var e = List[Float32](length=ne, fill=Float32(0))
    var a = List[Float32](length=na, fill=Float32(0))
    for i in range(ne):  # small-loop(over the fixture)
        e[i] = Float32(0) / Float32(0) if i % 97 == 3 else Float32((i * 7919) % 211) * Float32(0.5)
    for i in range(na):  # small-loop(over the fixture)
        a[i] = Float32(0) / Float32(0) if i % 89 == 5 else Float32((i * 104729) % 223) * Float32(0.5) + Float32(3)
    var given = List[Float32](length=1, fill=Float32(0))
    for method in range(2):  # small-loop(over the quantile and the uniform edges)
        var outs_i = List[List[Int32]]()
        var outs_f = List[List[Float32]]()
        for side in range(2):  # small-loop(device, then host)
            var outi = List[Int32](length=sc_psi_oi_stride(nb), fill=Int32(-7))
            var outf = List[Float32](length=sc_psi_of_stride(nb), fill=Float32(-7))
            var addrs: List[Int] = [_fa(e), _fa(a), _fa(given), _ia(outi), _fa(outf)]
            var ints: List[Int] = [ne, na, 1, nb, SC_PSI_QUANTILE if method == 0 else SC_PSI_UNIFORM, 0]
            var floats: List[Float64] = [1e-4]
            var entry: NativeDescriptorCall = scorecard_ops_device_v1 if side == 0 else scorecard_ops_host_v1
            _ = native_descriptor_call(entry, SC_OP_PSI, addrs, ints, floats)
            outs_i.append(outi^)
            outs_f.append(outf^)
        _same_i(outs_i[0], outs_i[1], "psi ints, method " + String(method))
        _same_f(outs_f[0], outs_f[1], "psi floats, method " + String(method))
    _ = e^
    _ = a^
    _ = given^


def scd_unit(unit: Int) raises:
    if unit == 0:
        _unit_bin()
    else:
        _unit_psi()


def test_scorecard_device() raises:
    check_cases_serial("scorecard_device", SCD_UNITS, scd_unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
