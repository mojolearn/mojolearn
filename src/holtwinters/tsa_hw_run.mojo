# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of ExponentialSmoothing's public operations: one call through the
estimator's resolved operations entry (core/device_route.mojo `DeviceRoute`, slot `entry`) over typed
addresses and words.

Each function is one request of tsa/tsa_entry_table.mojo; a request has no
independent units to split here (the kernels batch the series themselves).
"""
from core.entry_table import entry_ref_call
from tsa.tsa_entry_table import (
    TSA_HAS_FIT, TSA_HAS_RESIDENT,
    TSA_OP_HW_FIT, TSA_OP_HW_FORECAST, TSA_OP_HW_PREDICT, TSA_OP_HW_RESIDENT_PREPARE,
    TSA_OP_HW_RESIDENT_RELEASE, TSA_OP_HW_RESIDENT_COUNT, TSA_OP_HW_QUERY_RESIDENT,
    TSA_OP_HW_QUERY_KEPT, TSA_OP_HW_PARTS_JOIN, TSA_OP_HW_PARTS_CUT,
    TSA_OP_KPSS_TEST, TSA_OP_SELECT_D,
)
from core.device_route import DeviceRoute


@always_inline
def tsa_hw_route_fits(route: DeviceRoute) -> Bool:
    return (route.flags & TSA_HAS_FIT) != 0


@always_inline
def tsa_hw_route_resident(route: DeviceRoute) -> Bool:
    return (route.flags & TSA_HAS_RESIDENT) != 0


def tsa_hw_fit_run(route: DeviceRoute, data: Int, comps: Int, stats: Int, flags: Int, n: Int, batch: Int,
    frequency: Int, start_periods: Int, init_method: Int, seasonal: Int, eps: Float64,
    initial: Int = 0) raises -> Int:
    """The fit: writes `hw_packed_len(n, batch, frequency)` float32 at `comps`
    (the three component blocks, then the in-sample head), the
    per-series statistics at `stats` and the flags at `flags`; returns
    `components_len`. `initial` (lane w1116; 0: not asked, the request of
    four addresses the fit always sent): `(frequency + 2) * batch` float32
    for the state the recurrence starts from, state-major
    (tsa/tsa_entry_table.mojo TSA_OP_HW_FIT)."""
    var a: List[Int] = [data, comps, stats, flags]
    if initial != 0:
        a.append(initial)
    var p: List[Int] = [n, batch, frequency, start_periods, init_method, seasonal]
    var f: List[Float64] = [eps]
    return entry_ref_call(route.entry, TSA_OP_HW_FIT, a, p, f)


def tsa_hw_forecast_run(route: DeviceRoute, comps: Int, dst: Int, n: Int, batch: Int, frequency: Int,
    h: Int, seasonal: Int) raises -> Int:
    """`h * batch` forecast float32 at `dst`, time-major."""
    var a: List[Int] = [comps, dst]
    var p: List[Int] = [n, batch, frequency, h, seasonal]
    return entry_ref_call(route.entry, TSA_OP_HW_FORECAST, a, p, List[Float64]())


def tsa_hw_predict_run(route: DeviceRoute, comps: Int, dst: Int, n: Int, batch: Int, frequency: Int,
    start: Int, end: Int, seasonal: Int) raises -> Int:
    """The in-sample steps `[start, end)` at `dst`, time-major."""
    var a: List[Int] = [comps, dst]
    var p: List[Int] = [n, batch, frequency, start, end, seasonal]
    return entry_ref_call(route.entry, TSA_OP_HW_PREDICT, a, p, List[Float64]())


def tsa_hw_resident_prepare_run(route: DeviceRoute, comps: Int, n: Int, batch: Int, frequency: Int) raises -> Int:
    """Upload the fitted components once; returns the resident handle."""
    var a: List[Int] = [comps]
    var p: List[Int] = [n, batch, frequency]
    return entry_ref_call(route.entry, TSA_OP_HW_RESIDENT_PREPARE, a, p, List[Float64]())


def tsa_hw_resident_release_run(route: DeviceRoute, handle: Int) raises:
    var p: List[Int] = [handle]
    _ = entry_ref_call(route.entry, TSA_OP_HW_RESIDENT_RELEASE, List[Int](), p, List[Float64]())


def tsa_hw_resident_count_run(route: DeviceRoute) raises -> Int:
    """Live resident handles of the route's binding (0 on a CPU binding)."""
    return entry_ref_call(route.entry, TSA_OP_HW_RESIDENT_COUNT, List[Int](), List[Int](), List[Float64]())


def tsa_hw_query_resident_run(route: DeviceRoute, handle: Int, dst: Int, start: Int, end: Int,
    seasonal: Int, index: Int = -1) raises -> Int:
    """Steps `[start, end)` over the resident components at `dst`: the
    in-sample steps, then the forecast steps, time-major; with `index` (lane
    w1142) that series' alone. `dst` may be a hand-off slot's word."""
    var a: List[Int] = [dst]
    var p: List[Int] = [handle, start, end, seasonal]
    if index >= 0:
        p.append(index)
    return entry_ref_call(route.entry, TSA_OP_HW_QUERY_RESIDENT, a, p, List[Float64]())


def tsa_hw_query_kept_run(route: DeviceRoute, handle: Int, start: Int, end: Int, seasonal: Int) raises -> Int:
    """`tsa_hw_query_resident_run` whose answer stays on the calling thread's device: its handle (lane w1142), freed by
    `tsa_hw_resident_release_run`."""
    var p: List[Int] = [handle, start, end, seasonal]
    return entry_ref_call(route.entry, TSA_OP_HW_QUERY_KEPT, List[Int](), p, List[Float64]())


def tsa_hw_parts_join_run(route: DeviceRoute, handles: List[Int], first: List[Int], dst: Int, rows: Int, cols: Int,
    cells: Int) raises -> Int:
    """The series ranges `handles` side by side, range p from column `first`[p], into the host matrix rows x cols at `dst`
    (tsa/tsa_entry_table.mojo TSA_OP_HW_PARTS_JOIN)."""
    var a: List[Int] = [Int(handles.unsafe_ptr()), Int(first.unsafe_ptr()), dst]
    var p: List[Int] = [len(handles), rows, cols, cells]
    var staged = entry_ref_call(route.entry, TSA_OP_HW_PARTS_JOIN, a, p, List[Float64]())
    _ = len(handles)  # read through their addresses by the call
    _ = len(first)
    return staged


def tsa_hw_parts_cut_run(route: DeviceRoute, comps: Int, first: List[Int], width: List[Int], devices: List[Int],
    mut handles: List[Int], n: Int, batch: Int, frequency: Int, cells: Int) raises -> Int:
    """The host components at `comps` cut into the series ranges, each on its device; `handles`, as long as the ranges, gets
    their handles (tsa/tsa_entry_table.mojo TSA_OP_HW_PARTS_CUT)."""
    var a: List[Int] = [comps, Int(first.unsafe_ptr()), Int(width.unsafe_ptr()), Int(devices.unsafe_ptr()),
                        Int(handles.unsafe_ptr())]
    var p: List[Int] = [len(first), n, batch, frequency, cells]
    var staged = entry_ref_call(route.entry, TSA_OP_HW_PARTS_CUT, a, p, List[Float64]())
    _ = len(first)  # read, and the handles written, through their addresses by the call
    _ = len(width)
    _ = len(devices)
    _ = len(handles)
    return staged


def tsa_kpss_run(route: DeviceRoute, y: Int, flags: Int, stat: Int, batch: Int, n_obs: Int, d: Int,
    seasonal_d: Int, period: Int, pval_threshold: Float64) raises -> Int:
    """`kpss_test`: `batch` uint8 flags (1 stationary) at `flags` and
    `batch` float32 statistics at `stat` from the series-major float32 `y`."""
    var a: List[Int] = [y, flags, stat]
    var p: List[Int] = [batch, n_obs, d, seasonal_d, period]
    var f: List[Float64] = [pval_threshold]
    return entry_ref_call(route.entry, TSA_OP_KPSS_TEST, a, p, f)


def tsa_kpss_run(route: DeviceRoute, y: Int, flags: Int, stat: Int, batch: Int, n_obs: Int, d: Int,
    seasonal_d: Int, period: Int, pval_threshold: Float64, scope_block: Int, layout: Int) raises -> Int:
    """With the door's `resident()` scope block (lane gd-resident-2; 0: the
    plain request) and the series layout (1: the caller's C order, read
    from the GPU image's resident slot)."""
    if scope_block == 0:
        return tsa_kpss_run(route, y, flags, stat, batch, n_obs, d, seasonal_d, period, pval_threshold)
    var a: List[Int] = [y, flags, stat]
    var p: List[Int] = [batch, n_obs, d, seasonal_d, period, scope_block, layout]
    var f: List[Float64] = [pval_threshold]
    return entry_ref_call(route.entry, TSA_OP_KPSS_TEST, a, p, f)


def tsa_select_d_run(route: DeviceRoute, y: Int, dst: Int, batch: Int, n_obs: Int, seasonal_d: Int,
    period: Int, d_max: Int, pval_threshold: Float64) raises -> Int:
    """`select_d`: `batch` int32 differencing orders at `dst`."""
    var a: List[Int] = [y, dst]
    var p: List[Int] = [batch, n_obs, seasonal_d, period, d_max]
    var f: List[Float64] = [pval_threshold]
    return entry_ref_call(route.entry, TSA_OP_SELECT_D, a, p, f)


def tsa_select_d_run(route: DeviceRoute, y: Int, dst: Int, batch: Int, n_obs: Int, seasonal_d: Int,
    period: Int, d_max: Int, pval_threshold: Float64, scope_block: Int, layout: Int) raises -> Int:
    """`tsa_kpss_run`'s scope block and layout words for `select_d`."""
    if scope_block == 0:
        return tsa_select_d_run(route, y, dst, batch, n_obs, seasonal_d, period, d_max, pval_threshold)
    var a: List[Int] = [y, dst]
    var p: List[Int] = [batch, n_obs, seasonal_d, period, d_max, scope_block, layout]
    var f: List[Float64] = [pval_threshold]
    return entry_ref_call(route.entry, TSA_OP_SELECT_D, a, p, f)
