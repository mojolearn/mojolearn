# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""POINTS OF A SOBOL' SEQUENCE, AND A SAVED PROGRAM'S VALUES AT POINTS (lane w816, 2026-12-24): the two things
scipy.stats.sobol_indices of a function (x_prep/stats_kde_entry.mojo) takes from the families of this library that have them,
each once a call through optimize/seam_program_points.mojo:

  sobol_points     points 0 .. n - 1 of the sequence stats.qmc.Sobol(d, rng=seed, bits=64) draws, as float64 numbers
                   (randstreams/qmc.mojo's own fills at 64 bits, integrate.qmc_quad's);
  program_values   what a mojolearn.optimize.UserObjective's program answers at each of the points, in 64-bit words, by the
                   composed unit's launch of a program at many points (composed/points.mojo; the quadratures' own until lane w1474).

Both run on this library's column: the host's cores, or one device thread a number. No state.

CARE: once per call; the values are formed in parts only where they pass QUAD_MOST_VALUES words."""
from composed.seam_points import seam_points
from core.device_lent import device_view
from core.entry_table import EntryRef
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_state_entry import member_state_find
from core.points_ask import POINTS_VALUES, PointsAsk, points_launch
from optimize.device import _down64, _opt_ctx, _up64
from optimize.quad_column import QUAD_MOST_VALUES
from optimize.quad_fn_entry import _program
from optimize.words import opt_range
from randstreams.qmc import QMC_HALTON, QmcTable, halton_table, qmc_fill_device, qmc_fill_host, sobol_table
from randstreams.stream_member import QMC_W_BITS, qmc_engine_tables

#: the digits of SciPy's own engine here (scipy/stats/_sensitivity_analysis.py `sample_A_B`: qmc.Sobol(.., bits=64))
comptime _BITS = 64


def sobol_points(address: Int, n: Int, d: Int, seed: UInt64) raises:
    """The n x d float64 points at `address`, by rows, scrambled by `seed`."""
    var table = sobol_table(d, True, seed, _BITS, on_device=not MEMBER_ROUTE_COLUMN_HOST)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        qmc_fill_host[DType.uint64](table, UInt64(0), n, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address))
    else:
        var ctx = _opt_ctx()
        var points = ctx.enqueue_create_buffer[DType.uint64](n * d)
        qmc_fill_device[DType.uint64](ctx, table, UInt64(0), n, points.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        _down64(ctx, points, n * d, address)
        _ = len(points)  # read by the copy, to its wait


def engine_points(address: Int, handle: Int, n: Int, d: Int, seed: UInt64) raises:
    """(lane w1237) The next n points, d float64 numbers each, of the stats.qmc engine `handle`, of d dimensions (the caller read them of its
    record: sampling/sampling_entry.mojo `_engine_dimension`), which the call moves on by n; of 0 the first n of a scrambled Halton sequence
    of `seed`. At `address`, by rows: words of this library's column, on a device the caller's own there (one context: `_opt_ctx`)."""
    var tables = List[QmcTable](capacity=1)
    var first = 0
    if handle == 0:
        tables.append(halton_table(d, True, seed))
    else:
        var entry = member_state_find(handle)
        ref record = entry[].record
        var bits = Int(record.words[QMC_W_BITS]) if record.name == "Sobol" else 30
        first = qmc_engine_tables(entry[].state, QMC_HALTON, d, bits, n, 1, tables)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        qmc_fill_host[DType.uint64](tables[0], UInt64(first), n, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address))
    else:
        var ctx = _opt_ctx()
        var points = device_view[DType.uint64](ctx, address, n * d)
        qmc_fill_device[DType.uint64](ctx, tables[0], UInt64(first), n, points.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())  # (waits)
        _ = points^
    _ = len(tables)


def program_values(handle: Int, x: Int, rows: Int, d: Int, where: String, mut values: List[Float64]) raises -> Int:
    """The answers of the program of `handle` at `rows` points of d float64 numbers each at `x`, by rows, into `values`; how many
    it answers a point. `where` names the public function in a refusal."""
    var plans = List[UInt64]()
    var program = _program(handle, "func", where, d, 0, False, "the variables' numbers", plans)
    var m = program.outputs
    values = List[Float64](length=rows * m, fill=0.0)
    if rows < 1:
        return m
    var entry = EntryRef(seam_points(), 0)
    var ask = PointsAsk(POINTS_VALUES, Int(plans.unsafe_ptr()) + 8 * program.at, d, m, program.slots, 8 * program.slots, rows, x,
                        Int(values.unsafe_ptr()))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        points_launch(entry, ask)
    else:
        var ctx = _opt_ctx()
        var together = max(min(QUAD_MOST_VALUES // (d + m), rows), 1)
        var plan = _up64(ctx, Int(plans.unsafe_ptr()), len(plans))
        var given = ctx.enqueue_create_buffer[DType.uint64](together * d)
        var made = ctx.enqueue_create_buffer[DType.uint64](together * m)
        ask.room = opt_range(2 * program.slots, together) * program.slots
        var own = ctx.enqueue_create_buffer[DType.uint64](max(ask.room, 1))
        ask.plan = Int(plan.unsafe_ptr()) + 8 * program.at
        ask.x = Int(given.unsafe_ptr())
        ask.y = Int(made.unsafe_ptr())
        ask.words = Int(own.unsafe_ptr())
        ask.context = Int(Pointer(to=ctx))
        var at = 0
        while at < rows:  # driver-loop: over the parts of the points (one unless they are huge)
            ask.points = min(together, rows - at)
            ctx.enqueue_copy(dst_buf=given.create_sub_buffer[DType.uint64](0, ask.points * d), src_ptr=MutPointer[UInt64, MutUntrackedOrigin](
                unsafe_from_address=x + 8 * d * at))  # the caller's array, alive for the call
            points_launch(entry, ask)
            _down64(ctx, made, ask.points * m, Int(MutPointer(to=values[at * m])))  # (waits)
            at += ask.points
        _ = len(plan)  # read and written by the launches, to their last wait
        _ = len(given)
        _ = len(made)
        _ = len(own)
        _ = ctx
    _ = len(plans)  # (read through its address above)
    _ = len(values)
    return m
