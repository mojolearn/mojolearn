# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Holt-Winters operations entry and its route, on the host.

The route (core/device_route.mojo `DeviceRoute` over tsa/tsa_ops_host.mojo
`tsa_hw_ops_host_v1`, as tsa/forecast_x_rows.mojo names it) reports the CPU
words of the host entry; the fit, the forecast and the in-sample prediction
through it write the bytes of the direct host calls; the CPU entry refuses
the resident operations by name; an unresolved route's entry refuses instead
of calling anything.

The independent fixtures (additive, multiplicative) run across the native
host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word
from core.hostptr import f32_ptr, i32_ptr
from core.device_route import (
    DeviceRoute, DEVICE_CPU, DEVICE_GPU, DEVICE_INSTALL, device_code, device_installed, device_vendor_word,
)
from tsa.mojolearn_tsa_host_impl import holtwinters_fit_host_into
from tsa.tsa_entry_table import (
    TSA_OP_FLAGS, TSA_OP_HW_FIT, TSA_OP_HW_FORECAST, TSA_OP_MODE, TSA_OP_VENDOR, TSA_OPERATION_COUNT,
    tsa_ops_check_spans,
)
from holtwinters.tsa_hw_run import (
    tsa_hw_fit_run, tsa_hw_forecast_run, tsa_hw_predict_run, tsa_hw_resident_count_run,
    tsa_hw_resident_prepare_run, tsa_hw_query_resident_run, tsa_hw_route_fits, tsa_hw_route_resident,
)
from holtwinters.holtwinters_host_predict_run import holtwinters_forecast_run, holtwinters_predict_run
from holtwinters.impl.tsa.holtwinters_params import seasonal_name
from tsa.tsa_ops_host import tsa_hw_ops_host_v1

comptime TSA_HW_ROUTE_CASES = 2
comptime _N = 24
comptime _B = 2
comptime _FREQ = 4
comptime _START = 2
comptime _H = 5


def span_rules() raises:
    var word = List[Int](length=1, fill=0)
    var result = Int(word.unsafe_ptr())
    var four: List[Int] = [1, 2, 3, 4]
    var six: List[Int] = [1, 2, 3, 4, 5, 6]
    var one: List[Float64] = [0.5]
    tsa_ops_check_spans(TSA_OP_FLAGS, 0, 0, 0, 0, 0, 0, result)
    tsa_ops_check_spans(TSA_OP_HW_FIT, Int(four.unsafe_ptr()), 4, Int(six.unsafe_ptr()), 6,
        Int(one.unsafe_ptr()), 1, result)
    var refused = 0
    try:
        tsa_ops_check_spans(TSA_OP_HW_FIT, Int(four.unsafe_ptr()), 3, Int(six.unsafe_ptr()), 6,
            Int(one.unsafe_ptr()), 1, result)
    except:
        refused += 1
    try:
        tsa_ops_check_spans(TSA_OP_HW_FORECAST, Int(four.unsafe_ptr()), 2, Int(six.unsafe_ptr()), 6, 0, 0, result)
    except:
        refused += 1
    try:
        tsa_ops_check_spans(TSA_OPERATION_COUNT, 0, 0, 0, 0, 0, 0, result)
    except:
        refused += 1
    try:
        tsa_ops_check_spans(TSA_OP_FLAGS, 0, 0, 0, 0, 0, 0, 0)
    except:
        refused += 1
    _ = four
    _ = six
    _ = one
    _ = word
    require(refused == 4, "tsa ops span rule accepted a malformed request")
    print("PASS tsa ops span rules")


def device_rules() raises:
    require(device_code(String("gpu")) == DEVICE_GPU and device_code(String("cpu")) == DEVICE_CPU
        and device_code(String("GPU")) == -1, "device words differ")
    require(device_installed(DEVICE_INSTALL, 0) == DEVICE_CPU
        and device_installed(DEVICE_INSTALL, 2) == DEVICE_GPU
        and device_installed(DEVICE_CPU, 2) == DEVICE_CPU, "installed device rule differs")
    var refused = False
    try:
        _ = device_installed(DEVICE_GPU, 0)
    except:
        refused = True
    require(refused, "an explicit gpu on a CPU-only installation was not refused")
    require(device_vendor_word(0) == "cpu" and device_vendor_word(2) == "cuda", "vendor words differ")
    print("PASS tsa device rules")


def host_route() raises -> DeviceRoute:
    """The CPU column's route, its flags the entry's own answer."""
    var mode = Int(GLOBAL_NUMERIC_MODE)
    var route = DeviceRoute(DEVICE_CPU)
    route.mode = mode
    route.vendor = 0
    route.entry = EntryRef(tsa_hw_ops_host_v1, entry_ref_word(mode, 0, TSA_OPERATION_COUNT))
    route.flags = entry_ref_call(route.entry, TSA_OP_FLAGS, List[Int](), List[Int](), List[Float64]())
    return route


def unresolved_route() raises:
    # An unresolved route's entry refuses and writes nothing.
    var idle = DeviceRoute(DEVICE_CPU)
    var sink = List[Float32](length=4, fill=-37)
    var called = False
    try:
        _ = tsa_hw_forecast_run(idle, Int(sink.unsafe_ptr()), Int(sink.unsafe_ptr()), _N, 1, _FREQ, 1, 0)
        called = True
    except:
        pass
    require(not called and sink[0] == -37 and not tsa_hw_route_fits(idle), "an unresolved route called an entry")
    _ = sink
    print("PASS tsa unresolved route refused")


def series(multiplicative: Bool) -> List[Float32]:
    var data = List[Float32](length=_B * _N, fill=0)
    for s in range(_B):  # small-loop(fixture construction, two short series)
        for t in range(_N):
            var season = Float32((t % _FREQ) + 1)
            var level = Float32(10 + s) + Float32(t) * Float32(0.25)
            if multiplicative:
                data[s * _N + t] = level * (Float32(1) + season * Float32(0.05))
            else:
                data[s * _N + t] = level + season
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


def fixture(multiplicative: Bool) raises:
    var route = host_route()
    var seasonal = 1 if multiplicative else 0
    var cl = (_N - _FREQ) * _B
    var data = series(multiplicative)
    var packed = 3 * cl + 2 * _FREQ * _B  # the blocks and the in-sample head (holtwinters_params `hw_packed_len`)
    var comps = List[Float32](length=packed, fill=0)
    var stats = List[Float32](length=4 * _B, fill=0)
    var flags = List[Int32](length=2 * _B, fill=0)
    var direct_comps = List[Float32](length=packed, fill=0)
    var direct_stats = List[Float32](length=4 * _B, fill=0)
    var direct_flags = List[Int32](length=2 * _B, fill=0)
    var written = tsa_hw_fit_run(route, Int(data.unsafe_ptr()), Int(comps.unsafe_ptr()), Int(stats.unsafe_ptr()),
        Int(flags.unsafe_ptr()), _N, _B, _FREQ, _START, 1, seasonal, Float64(Float32(2.24e-3)))
    var direct = holtwinters_fit_host_into(Int(data.unsafe_ptr()), _N, _B, _FREQ, _START, Float32(2.24e-3), 1,
        seasonal_name(seasonal), f32_ptr(Int(direct_comps.unsafe_ptr())), f32_ptr(Int(direct_stats.unsafe_ptr())),
        i32_ptr(Int(direct_flags.unsafe_ptr())))
    require(written == cl and direct == cl, "fit through the route returned a different components length")
    require(same_bytes(comps, direct_comps) and same_bytes(stats, direct_stats),
        "fit through the route wrote different bytes")
    var fc = List[Float32](length=_H * _B, fill=0)
    var fc_direct = List[Float32](length=_H * _B, fill=0)
    _ = tsa_hw_forecast_run(route, Int(comps.unsafe_ptr()), Int(fc.unsafe_ptr()), _N, _B, _FREQ, _H, seasonal)
    _ = holtwinters_forecast_run(f32_ptr(Int(comps.unsafe_ptr())), f32_ptr(Int(fc_direct.unsafe_ptr())), _N, _B, _FREQ, _H,
        seasonal_name(seasonal))
    require(same_bytes(fc, fc_direct), "forecast through the route wrote different bytes")
    var steps = _N - _FREQ - 2
    var inside = List[Float32](length=steps * _B, fill=0)
    var inside_direct = List[Float32](length=steps * _B, fill=0)
    _ = tsa_hw_predict_run(route, Int(comps.unsafe_ptr()), Int(inside.unsafe_ptr()), _N, _B, _FREQ, _FREQ, _FREQ + steps, seasonal)
    _ = holtwinters_predict_run(f32_ptr(Int(comps.unsafe_ptr())), f32_ptr(Int(inside_direct.unsafe_ptr())), _N, _B, _FREQ,
        _FREQ, _FREQ + steps, seasonal_name(seasonal))
    require(same_bytes(inside, inside_direct), "in-sample prediction through the route wrote different bytes")
    _ = data
    _ = comps
    _ = stats
    _ = flags
    _ = direct_comps
    _ = direct_stats
    _ = direct_flags
    _ = fc
    _ = fc_direct
    _ = inside
    _ = inside_direct


def entry_words() raises:
    var route = host_route()
    require(entry_ref_call(route.entry, TSA_OP_VENDOR, List[Int](), List[Int](), List[Float64]()) == 0
        and entry_ref_call(route.entry, TSA_OP_MODE, List[Int](), List[Int](), List[Float64]()) == route.mode
        and tsa_hw_route_fits(route) and not tsa_hw_route_resident(route), "the CPU entry reports different words")
    var refused = 0
    var sink = List[Float32](length=8, fill=-37)
    try:
        _ = tsa_hw_resident_prepare_run(route, Int(sink.unsafe_ptr()), _N, 1, _FREQ)
    except:
        refused += 1
    try:
        _ = tsa_hw_query_resident_run(route, 1, Int(sink.unsafe_ptr()), 0, 1, 0)
    except:
        refused += 1
    require(refused == 2 and sink[0] == -37, "a CPU resident operation was not refused")
    require(tsa_hw_resident_count_run(route) == 0, "the CPU entry reports resident handles")
    _ = sink
    print("PASS tsa entry words and refusals")


def _route_fixture(unit: Int) raises:
    fixture(unit == 1)


def test_tsa_hw_route() raises:
    span_rules()
    device_rules()
    unresolved_route()
    entry_words()
    check_cases("tsa_hw_route", TSA_HW_ROUTE_CASES, _route_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
