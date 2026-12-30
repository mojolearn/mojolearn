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

A RANGE OR AN ANSWER ITS DEVICE HAS NO MEMORY TO KEEP (core/column_parts_device.mojo `part_stays`) lies in host memory, under
its handle like the others: a prediction sends the range up for itself, a join reads it from there. A device then works on
one range at a time, which series_per_shard bounds.

THE HOST LINK for r rows of c series: a join and a cut move 4 r c bytes, what the ranges' own downloads and uploads came to
before; no word is placed by a host loop (core/column_parts_device.mojo, with its room)."""
from core.column_parts_device import ColumnParts, columns_cut, columns_joined, part_stays
from core.driver_device_ctx import driver_process_ctx
from core.neural_context import neural_device_plan, process_ctx
from holtwinters.estimator import holtwinters_fit_kept, holtwinters_fit_ptr
from holtwinters.impl.tsa.holtwinters_params import hw_packed_len
from holtwinters.resident_state import (
    HWHomeWords, ResidentHWComponents, _HW_CTX_SLOT, _device_of, _hw_view_on_device, _locked_insert, _locked_view, _registry,
    holtwinters_resident_release, hw_answer_there,
)

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
#: a fit's words a series beside its input and components: 64 iterations of 3 traced words, its parameters and statistics
comptime _FIT_WORDS = 256


def hw_fit_resident(data: _F32P, stats: _F32P, flags: _I32P, n: Int, batch: Int, frequency: Int, start_periods: Int,
                    seasonal: String, eps: Float32, init_method: Int) raises -> Int:
    """`holtwinters_fit_ptr` whose packed components stay on the calling thread's device: the statistics and the flags to
    their addresses, the components' handle returned. Where the device has no memory to keep them beside the next range's fit
    they come home, as the plain fit's do, and the handle names them there."""
    var dplan = neural_device_plan()
    var ctx = process_ctx[_HW_CTX_SLOT](dplan)
    if batch > 0 and frequency > 0 and n > frequency:  # (another shape is refused by the fit below, in its words)
        var words = hw_packed_len(n, batch, frequency)
        if not part_stays(ctx, words, _FIT_WORDS * batch):
            var home = HWHomeWords(List[Float32](length=words, fill=Float32(0.0)))
            _ = holtwinters_fit_ptr(data, _F32P(unsafe_from_address=Int(home[].unsafe_ptr())), stats, flags, n, batch,
                                    frequency, start_periods, seasonal, eps, init_method)
            var there = ResidentHWComponents(ctx^, home, n, batch, frequency, _device_of(dplan.root))
            return _locked_insert(_registry(), there^)
    var comps = holtwinters_fit_kept(ctx, data, stats, flags, n, batch, frequency, start_periods, seasonal, eps, init_method)
    var made = ResidentHWComponents(ctx^, comps^, n, batch, frequency, _device_of(dplan.root))
    return _locked_insert(_registry(), made^)


def hw_query_kept(handle: Int, seasonal: String, start: Int, end: Int) raises -> Int:
    """`holtwinters_query_resident` whose answer, (end - start) x the handle's series, stays on the calling thread's device
    (in host memory where the device has none to keep it); its handle, which `holtwinters_resident_release` frees."""
    var view = _hw_view_on_device(handle)
    var whole = hw_answer_there(view, seasonal, start, end)
    if not part_stays(view.ctx, len(whole)):
        var home = HWHomeWords(List[Float32](length=len(whole), fill=Float32(0.0)))
        view.ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=Int(home[].unsafe_ptr())), src_buf=whole)
        view.ctx.synchronize()
        _ = whole^
        var there = ResidentHWComponents(view.ctx.copy(), home, end - start, view.batch_size, 0, view.device)
        _ = view^
        return _locked_insert(_registry(), there^)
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
    var homes = List[HWHomeWords]()  # the ranges in host memory, read by the join
    for p in range(parts):  # driver-loop: over the series ranges
        var view = _locked_view(_registry(), ids[unsafe_offset=p])
        var words = len(view.home.value()[]) if view.home else len(view.comps)
        if words != rows * view.batch_size:
            raise Error("holtwinters: a series range holds " + String(words) + " words, not " + String(rows)
                        + " rows of " + String(view.batch_size) + " series")
        var there = driver_process_ctx[_HW_CTX_SLOT](view.device)
        if view.home:
            homes.append(view.home.value().copy())
            ranges.add_home(at[unsafe_offset=p], view.batch_size, Int(view.home.value()[].unsafe_ptr()), there^)
        else:
            ranges.add(at[unsafe_offset=p], view.batch_size, view.comps.copy(), there^)
        _ = view^
    var staged = columns_joined(ctx, dst, rows, cols, ranges, cells)
    _ = homes^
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
    var homes = List[HWHomeWords]()  # the ranges their devices have no memory for, in order
    var here = Int(ctx.id())
    var room = min(cells, rows * batch)  # the most words the cut's room takes beside the first device's ranges
    for p in range(parts):  # driver-loop: over the series ranges
        var there = driver_process_ctx[_HW_CTX_SLOT](on[unsafe_offset=p])
        var words = max(rows * cols[unsafe_offset=p], 1)
        if not part_stays(there, words, room if Int(there.id()) == here else 0):
            var home = HWHomeWords(List[Float32](length=words, fill=Float32(0.0)))
            ranges.add_home(from_col[unsafe_offset=p], cols[unsafe_offset=p], Int(home[].unsafe_ptr()), there^)
            homes.append(home^)
            continue
        var block = there.enqueue_create_buffer[DType.float32](words)
        there.synchronize()  # the memory exists before another device's queue writes it
        ranges.add(from_col[unsafe_offset=p], cols[unsafe_offset=p], block^, there^)
    var staged = columns_cut(ctx, comps, rows, batch, ranges, cells)
    var made = 0
    var from_home = 0
    try:
        for p in range(parts):  # driver-loop: over the series ranges
            if ranges.home[p] != 0:
                var kept = ResidentHWComponents(ranges.contexts[p].copy(), homes[from_home], n, ranges.width[p], frequency,
                                                on[unsafe_offset=p])
                into[unsafe_offset=p] = _locked_insert(_registry(), kept^)
                from_home += 1
            else:
                var entry = ResidentHWComponents(ranges.contexts[p].copy(), ranges.blocks[p].copy(), n, ranges.width[p],
                                                 frequency, on[unsafe_offset=p])
                into[unsafe_offset=p] = _locked_insert(_registry(), entry^)
            made += 1
    except error:
        for p in range(made):  # driver-loop: over the ranges entered
            holtwinters_resident_release(into[unsafe_offset=p])
        raise error^
    _ = homes^
    _ = ranges^
    return staged
