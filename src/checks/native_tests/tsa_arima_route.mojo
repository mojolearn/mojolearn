# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The ARIMA operations entry and its route, on the host.

The route (core/device_route.mojo `DeviceRoute` over arima/arima_ops_host.mojo
`arima_ops_host_v1`, as tsa/member_route_rows_forecast.mojo names it) reports
the CPU words of the host entry; the fit, the forecast and the in-sample
prediction through it write the bytes of the direct host calls; the CPU entry
refuses the resident, criterion and grouped-search operations by name; an
unresolved route's entry refuses instead of calling anything.

The independent fixtures (two orders) run across the native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from arima.arima_ops_host import arima_ops_host_v1
from arima.host.arima_host_entries import arima_host_fit_into
from arima.host.arima_host_predict_run import arima_forecast_run as direct_forecast, arima_predict_run as direct_predict
from arima.impl.css_body import ARIMA_METHOD_MLE
from checks.numerics import GLOBAL_NUMERIC_MODE
from arima.arima_entry_table import (
    ARIMA_OP_FIT, ARIMA_OP_FLAGS, ARIMA_OP_FORECAST, ARIMA_OP_MODE, ARIMA_OP_VENDOR, ARIMA_OPERATION_COUNT,
    arima_ops_check_spans,
)
from arima.arima_run import (
    arima_fit_run, arima_forecast_run, arima_ic_run, arima_order_search_run,
    arima_predict_run, arima_resident_count_run, arima_resident_prepare_run, arima_route_fits,
    arima_route_has_ic, arima_route_resident, arima_route_searches, arima_search_switches_run,
)
from core.device_route import DeviceRoute, DEVICE_CPU
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word
from core.hostptr import f32_ptr, i32_ptr

comptime TSA_ARIMA_ROUTE_CASES = 2
comptime _N = 64
comptime _B = 2
comptime _H = 5
comptime _ITER = 25


def span_rules() raises:
    var word = List[Int](length=1, fill=0)
    var result = Int(word.unsafe_ptr())
    var eight: List[Int] = [1, 2, 3, 4, 5, 6, 7, 8]
    var thirteen: List[Int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    var two: List[Float64] = [0.5, 0.25]
    arima_ops_check_spans(ARIMA_OP_FLAGS, 0, 0, 0, 0, 0, 0, result)
    arima_ops_check_spans(ARIMA_OP_FIT, Int(eight.unsafe_ptr()), 8, Int(thirteen.unsafe_ptr()), 13,
        Int(two.unsafe_ptr()), 2, result)
    arima_ops_check_spans(ARIMA_OP_FORECAST, Int(eight.unsafe_ptr()), 5, Int(thirteen.unsafe_ptr()), 12, 0, 0, result)
    var refused = 0
    try:
        arima_ops_check_spans(ARIMA_OP_FIT, Int(eight.unsafe_ptr()), 7, Int(thirteen.unsafe_ptr()), 13,
            Int(two.unsafe_ptr()), 2, result)
    except:
        refused += 1
    try:
        arima_ops_check_spans(ARIMA_OP_FORECAST, Int(eight.unsafe_ptr()), 5, Int(thirteen.unsafe_ptr()), 13, 0, 0, result)
    except:
        refused += 1
    try:
        arima_ops_check_spans(ARIMA_OPERATION_COUNT, 0, 0, 0, 0, 0, 0, result)
    except:
        refused += 1
    try:
        arima_ops_check_spans(ARIMA_OP_FLAGS, 0, 0, 0, 0, 0, 0, 0)
    except:
        refused += 1
    _ = eight
    _ = thirteen
    _ = two
    _ = word
    require(refused == 4, "arima ops span rule accepted a malformed request")
    print("PASS arima ops span rules")


def host_route() raises -> DeviceRoute:
    """The CPU column's route, its flags the entry's own answer."""
    var mode = Int(GLOBAL_NUMERIC_MODE)
    var route = DeviceRoute(DEVICE_CPU)
    route.mode = mode
    route.vendor = 0
    route.entry = EntryRef(arima_ops_host_v1, entry_ref_word(mode, 0, ARIMA_OPERATION_COUNT))
    route.flags = entry_ref_call(route.entry, ARIMA_OP_FLAGS, List[Int](), List[Int](), List[Float64]())
    return route


def unresolved_route() raises:
    # An unresolved route's entry refuses and writes nothing.
    var idle = DeviceRoute(DEVICE_CPU)
    var sink = List[Float32](length=8, fill=-37)
    var order: List[Int] = [1, 0, 1, 0, 0, 0, 0]
    var called = False
    try:
        _ = arima_forecast_run(idle, Int(sink.unsafe_ptr()), Int(sink.unsafe_ptr()), Int(sink.unsafe_ptr()),
            Int(sink.unsafe_ptr()), Int(sink.unsafe_ptr()), 1, 4, 1, order, 1, 0)
        called = True
    except:
        pass
    require(not called and sink[0] == -37 and not arima_route_fits(idle), "an unresolved ARIMA route called an entry")
    _ = sink
    _ = order
    print("PASS arima unresolved route refused")


def series() -> List[Float32]:
    # Two short stationary-looking series: a decaying oscillation around a
    # level plus a small fixed pattern, different per series.
    var data = List[Float32](length=_B * _N, fill=0)
    for s in range(_B):  # small-loop(fixture construction, two short series)
        var previous = Float32(0.5) + Float32(s)
        for t in range(_N):
            var shock = Float32(((t * 7 + s * 3) % 11) - 5) * Float32(0.1)
            var value = Float32(0.6) * previous + shock + Float32(1 + s)
            data[s * _N + t] = value
            previous = value
    return data^


def same_bytes(left: List[Float32], right: List[Float32]) -> Bool:
    if len(left) != len(right):
        return False
    var lp = left.unsafe_ptr().unsafe_bitcast[UInt32]()
    var rp = right.unsafe_ptr().unsafe_bitcast[UInt32]()
    var same = True
    for i in range(len(left)):  # small-loop(fixture comparison words)
        if lp[i] != rp[i]:
            same = False
    _ = left
    _ = right
    return same


def same_words(left: List[Float64], right: List[Float64]) -> Bool:
    if len(left) != len(right):
        return False
    var lp = left.unsafe_ptr().unsafe_bitcast[UInt64]()
    var rp = right.unsafe_ptr().unsafe_bitcast[UInt64]()
    var same = True
    for i in range(len(left)):  # small-loop(fixture comparison words)
        if lp[i] != rp[i]:
            same = False
    _ = left
    _ = right
    return same


def fixture(differenced: Bool) raises:
    var route = host_route()
    # [p, d, q, P, D, Q, s] and the intercept: ARIMA(1,0,1) with a constant,
    # ARIMA(0,1,1) without.
    var order: List[Int] = [1, 0, 1, 0, 0, 0, 0]
    var k = 1
    if differenced:
        order[0] = 0
        order[1] = 1
        k = 0
    var big_n = order[0] + order[2] + order[3] + order[5] + k + 1
    var total = _B * big_n
    var data = series()
    var no_exog = List[Float32](length=1, fill=0)
    var params = List[Float32](length=total, fill=0)
    var x = List[Float32](length=total, fill=0)
    var x0 = List[Float32](length=total, fill=0)
    var stats = List[Float32](length=2 * _B, fill=0)
    var flags = List[Int32](length=2 * _B, fill=0)
    var ics = List[Float64](length=2 * _B, fill=0)
    var direct_params = List[Float32](length=total, fill=0)
    var direct_x = List[Float32](length=total, fill=0)
    var direct_x0 = List[Float32](length=total, fill=0)
    var direct_stats = List[Float32](length=2 * _B, fill=0)
    var direct_flags = List[Int32](length=2 * _B, fill=0)
    var direct_ics = List[Float64](length=2 * _B, fill=0)
    var pen_aic = Float64(2 * big_n)
    var pen_bic = Float64(big_n) * 4.0
    var written = arima_fit_run(route, Int(data.unsafe_ptr()), Int(no_exog.unsafe_ptr()), Int(params.unsafe_ptr()),
        Int(x.unsafe_ptr()), Int(x0.unsafe_ptr()), Int(stats.unsafe_ptr()), Int(flags.unsafe_ptr()),
        Int(ics.unsafe_ptr()), _B, _N, order, k, 0, ARIMA_METHOD_MLE, _ITER, pen_aic, pen_bic)
    var direct = arima_host_fit_into(Int(data.unsafe_ptr()), Int(no_exog.unsafe_ptr()),
        f32_ptr(Int(direct_params.unsafe_ptr())), f32_ptr(Int(direct_x.unsafe_ptr())),
        f32_ptr(Int(direct_x0.unsafe_ptr())), f32_ptr(Int(direct_stats.unsafe_ptr())),
        i32_ptr(Int(direct_flags.unsafe_ptr())), _B, _N, order[0], order[1], order[2], order[3], order[4],
        order[5], order[6], k, 0, _ITER, Int(direct_ics.unsafe_ptr()), pen_aic, pen_bic)
    require(written == total and direct == total, "ARIMA fit through the route returned a different parameter count")
    require(same_bytes(params, direct_params) and same_bytes(x, direct_x) and same_bytes(x0, direct_x0)
        and same_bytes(stats, direct_stats), "ARIMA fit through the route wrote different bytes")
    require(same_words(ics, direct_ics), "ARIMA fit through the route wrote different criteria")
    var fc = List[Float32](length=_H * _B, fill=0)
    var fc_direct = List[Float32](length=_H * _B, fill=0)
    _ = arima_forecast_run(route, Int(data.unsafe_ptr()), Int(no_exog.unsafe_ptr()), Int(no_exog.unsafe_ptr()),
        Int(params.unsafe_ptr()), Int(fc.unsafe_ptr()), _B, _N, _H, order, k, 0)
    _ = direct_forecast(Int(data.unsafe_ptr()), Int(no_exog.unsafe_ptr()), Int(no_exog.unsafe_ptr()),
        Int(params.unsafe_ptr()), f32_ptr(Int(fc_direct.unsafe_ptr())), _B, _N, _H, order[0], order[1], order[2],
        order[3], order[4], order[5], order[6], k, 0)
    require(same_bytes(fc, fc_direct), "ARIMA forecast through the route wrote different bytes")
    var start = _N - 8
    var steps = 8 + _H
    var inside = List[Float32](length=steps * _B, fill=0)
    var inside_direct = List[Float32](length=steps * _B, fill=0)
    _ = arima_predict_run(route, Int(data.unsafe_ptr()), Int(no_exog.unsafe_ptr()), Int(no_exog.unsafe_ptr()),
        Int(params.unsafe_ptr()), Int(inside.unsafe_ptr()), _B, _N, start, start + steps, order, k, 0)
    _ = direct_predict(Int(data.unsafe_ptr()), Int(no_exog.unsafe_ptr()), Int(no_exog.unsafe_ptr()),
        Int(params.unsafe_ptr()), f32_ptr(Int(inside_direct.unsafe_ptr())), _B, _N, start, start + steps, order[0],
        order[1], order[2], order[3], order[4], order[5], order[6], k, 0)
    require(same_bytes(inside, inside_direct), "ARIMA prediction through the route wrote different bytes")
    _ = data
    _ = no_exog
    _ = params
    _ = x
    _ = x0
    _ = stats
    _ = flags
    _ = ics
    _ = direct_params
    _ = direct_x
    _ = direct_x0
    _ = direct_stats
    _ = direct_flags
    _ = direct_ics
    _ = fc
    _ = fc_direct
    _ = inside
    _ = inside_direct
    _ = order


def entry_words() raises:
    var route = host_route()
    require(entry_ref_call(route.entry, ARIMA_OP_VENDOR, List[Int](), List[Int](), List[Float64]()) == 0
        and entry_ref_call(route.entry, ARIMA_OP_MODE, List[Int](), List[Int](), List[Float64]()) == route.mode
        and arima_route_fits(route) and not arima_route_resident(route) and not arima_route_searches(route)
        and not arima_route_has_ic(route), "the CPU ARIMA entry reports different words")
    var refused = 0
    var sink = List[Float32](length=16, fill=-37)
    var words = List[Int](length=11, fill=1)
    var wide = List[Float64](length=4, fill=-37)
    try:
        _ = arima_resident_prepare_run(route, Int(sink.unsafe_ptr()), Int(sink.unsafe_ptr()), Int(sink.unsafe_ptr()), words)
    except:
        refused += 1
    try:
        _ = arima_ic_run(route, Int(sink.unsafe_ptr()), Int(wide.unsafe_ptr()), 1, 2.0, 4.0)
    except:
        refused += 1
    try:
        var plan: List[Int] = [1, 8, 0, 5, 1, 0, 0]  # one series of 8, d 0, 5 iterations, the order (1, 0, 0)
        _ = arima_order_search_run(route, Int(sink.unsafe_ptr()), Int(sink.unsafe_ptr()), plan)
    except:
        refused += 1
    require(refused == 3 and sink[0] == -37 and wide[0] == -37,
        "a CPU resident, criterion or search operation was not refused")
    require(arima_resident_count_run(route) == 0, "the CPU ARIMA entry reports resident handles")
    require(arima_search_switches_run(route) == 0, "the CPU ARIMA entry reports a grouped search")
    _ = sink
    _ = words
    _ = wide
    print("PASS arima entry words and refusals")


def _route_fixture(unit: Int) raises:
    fixture(unit == 1)


def test_arima_route() raises:
    span_rules()
    unresolved_route()
    entry_words()
    check_cases("tsa_arima_route", TSA_ARIMA_ROUTE_CASES, _route_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
