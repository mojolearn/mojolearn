# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A HOLT-WINTERS MODEL WHOSE SERIES ARE SPLIT OVER SEVERAL DEVICES, ON THE DEVICES (lane w1142): the bodies of the operations
TSA_OP_HW_QUERY_KEPT, TSA_OP_HW_PARTS_JOIN and TSA_OP_HW_PARTS_CUT and of a fit that keeps its components on its device
(tsa/tsa_entry_table.mojo). The driver (parallel/parallel_devices_shard.mojo `devices_fit_es_split`, `devices_series_call`)
names the devices and the order of the calls; every component and every answer moves here.

A RANGE of the batch's series is an entry of its own in the registry of resident components (holtwinters/resident_state.mojo),
on its device: columns of the time-major matrices the one-device model holds whole (steps x series). An ANSWER kept by
`hw_query_kept` is an entry too, of `n` steps and no components.

  the fit          each range's components stay on its device, where the range's predictions read them; the whole matrix,
                   which the model's attributes and its file read, is joined on the first device and comes home once
  predict          each range's answer stays on its device, and the ranges' answers are joined the same way
  a loaded model   its components, in host memory, go up once and are cut there

THE HOST LINK for r rows of c series: a join and a cut move 4 r c bytes, what the ranges' own downloads and uploads came to
before; no word is placed by a host loop (core/column_parts_device.mojo, with its room)."""
from core.column_parts_device import ColumnParts, columns_cut, columns_joined
from core.driver_device_ctx import driver_process_ctx
from core.neural_context import neural_device_plan, process_ctx
from holtwinters.estimator import holtwinters_fit_kept
from holtwinters.impl.tsa.holtwinters_params import hw_packed_len
from holtwinters.resident_state import (
    ResidentHWComponents, _HW_CTX_SLOT, _device_of, _hw_view_on_device, _locked_insert, _locked_view, _registry,
    holtwinters_resident_release, hw_answer_there,
)

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def hw_fit_resident(data: _F32P, stats: _F32P, flags: _I32P, n: Int, batch: Int, frequency: Int, start_periods: Int,
                    seasonal: String, eps: Float32, init_method: Int) raises -> Int:
    """`holtwinters_fit_ptr` whose packed components stay on the calling thread's device: the statistics and the flags to
    their addresses, the components' handle returned."""
    var dplan = neural_device_plan()
    var ctx = process_ctx[_HW_CTX_SLOT](dplan)
    var comps = holtwinters_fit_kept(ctx, data, stats, flags, n, batch, frequency, start_periods, seasonal, eps, init_method)
    var made = ResidentHWComponents(ctx^, comps^, n, batch, frequency, _device_of(dplan.root))
    return _locked_insert(_registry(), made^)


def hw_query_kept(handle: Int, seasonal: String, start: Int, end: Int) raises -> Int:
    """`holtwinters_query_resident` whose answer, (end - start) x the handle's series, stays on the calling thread's device;
    its handle, which `holtwinters_resident_release` frees."""
    var view = _hw_view_on_device(handle)
    var whole = hw_answer_there(view, seasonal, start, end)
    view.ctx.synchronize()  # complete before another device's queue reads it
    var kept = ResidentHWComponents(view.ctx.copy(), whole^, end - start, view.batch_size, 0, view.device)
    _ = view^
    return _locked_insert(_registry(), kept^)


def hw_parts_join(handles: Int, first: Int, dst: Int, parts: Int, rows: Int, cols: Int, cells: Int) raises -> Int:
    """The matrices of the entries `handles` (rows x the entry's series each) side by side, entry p from column `first`[p],
    into the host matrix at `dst`, rows x cols float32, on the calling thread's device. Returns the words staged between two
    AMD devices."""
    if handles == 0 or first == 0 or parts < 1:
        raise Error("holtwinters: the join of a model over several devices needs its ranges")
    var ids = _IntP(unsafe_from_address=handles)
    var at = _IntP(unsafe_from_address=first)
    var ctx = process_ctx[_HW_CTX_SLOT]()
    var ranges = ColumnParts(parts)
    for p in range(parts):  # driver-loop: over the series ranges
        var view = _locked_view(_registry(), ids[unsafe_offset=p])
        if len(view.comps) != rows * view.batch_size:
            raise Error("holtwinters: a series range holds " + String(len(view.comps)) + " words, not " + String(rows)
                        + " rows of " + String(view.batch_size) + " series")
        ranges.add(at[unsafe_offset=p], view.batch_size, view.comps.copy(), driver_process_ctx[_HW_CTX_SLOT](view.device))
        _ = view^
    var staged = columns_joined(ctx, dst, rows, cols, ranges, cells)
    _ = ranges^
    return staged


def hw_parts_cut(comps: Int, first: Int, width: Int, devices: Int, handles: Int, parts: Int, n: Int, batch: Int,
                 frequency: Int, cells: Int) raises -> Int:
    """The packed components at `comps` (host memory: a fitted model's, `hw_packed_len` words) cut into the series ranges
    (`first`, `width`), each a new entry on its device (`devices`), its handle written at `handles`. Returns as
    `hw_parts_join`."""
    if first == 0 or width == 0 or devices == 0 or handles == 0 or parts < 1 or batch < 1 or n <= frequency:
        raise Error("holtwinters: the cut of a model over several devices needs its components and its ranges")
    var from_col = _IntP(unsafe_from_address=first)
    var cols = _IntP(unsafe_from_address=width)
    var on = _IntP(unsafe_from_address=devices)
    var into = _IntP(unsafe_from_address=handles)
    var rows = hw_packed_len(n, batch, frequency) // batch
    var ctx = process_ctx[_HW_CTX_SLOT]()
    var ranges = ColumnParts(parts)
    for p in range(parts):  # driver-loop: over the series ranges
        var there = driver_process_ctx[_HW_CTX_SLOT](on[unsafe_offset=p])
        var block = there.enqueue_create_buffer[DType.float32](max(rows * cols[unsafe_offset=p], 1))
        there.synchronize()  # the memory exists before another device's queue writes it
        ranges.add(from_col[unsafe_offset=p], cols[unsafe_offset=p], block^, there^)
    var staged = columns_cut(ctx, comps, rows, batch, ranges, cells)
    var made = 0
    try:
        for p in range(parts):  # driver-loop: over the series ranges
            var entry = ResidentHWComponents(ranges.contexts[p].copy(), ranges.blocks[p].copy(), n, ranges.width[p], frequency,
                                             on[unsafe_offset=p])
            into[unsafe_offset=p] = _locked_insert(_registry(), entry^)
            made += 1
    except error:
        for p in range(made):  # driver-loop: over the ranges entered
            holtwinters_resident_release(into[unsafe_offset=p])
        raise error^
    _ = ranges^
    return staged
