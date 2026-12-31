# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""POINTS OF A SOBOL' SEQUENCE, AND A SAVED PROGRAM'S VALUES AT POINTS (lane w816, 2026-12-24): the two things
scipy.stats.sobol_indices of a function (x_prep/stats_kde_entry.mojo) takes from the families of this library that have them,
each once a call through optimize/seam_program_points.mojo:

  sobol_points     points 0 .. n - 1 of the sequence stats.qmc.Sobol(d, rng=seed, bits=64) draws, as float64 numbers
                   (randstreams/qmc.mojo's own fills at 64 bits, integrate.qmc_quad's);
  program_values   what a mojolearn.optimize.UserObjective's program answers at each of the points, in 64-bit words, by the
                   quadrature functions' launch of a program at inputs given in full (optimize/quad_words.mojo QC_AT).

Both run on this library's column: the host's cores, or one device thread a number. No state.

CARE: once per call; the values are formed in parts only where they pass QUAD_MOST_VALUES words."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_state_entry import member_state_find
from optimize.device import _down64, _opt_ctx
from optimize.device_quad import QuadDevice
from optimize.host.host_quad import QuadHost
from optimize.quad_column import QUAD_MOST_VALUES, QuadColumn
from optimize.quad_fn_entry import _program
from optimize.quad_words import QC_AT, QuadArgs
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
    """(lane w1237) The next n points, d float64 numbers each, of the stats.qmc engine `handle`, which the call moves on by n; of 0 the
    first n of a scrambled Halton sequence of `seed`. At `address`, by rows."""
    var tables = List[QmcTable](capacity=1)
    var first = 0
    if handle == 0:
        tables.append(halton_table(d, True, seed))
    else:
        var entry = member_state_find(handle)
        ref record = entry[].record
        if (record.name != "Halton" and record.name != "Sobol" and record.name != "LatinHypercube"
                and record.name != "PoissonDisk"):
            raise Error("ValueError: `qmc_engine` must be an instance of `scipy.stats.qmc.QMCEngine` or `None`.")
        if Int(record.words[1]) != d:
            raise Error("ValueError: `d` must be consistent with dimension of `qmc_engine`.")
        var bits = Int(record.words[QMC_W_BITS]) if record.name == "Sobol" else 30
        first = qmc_engine_tables(entry[].state, QMC_HALTON, d, bits, n, 1, tables)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        qmc_fill_host[DType.uint64](tables[0], UInt64(first), n, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address))
    else:
        var ctx = _opt_ctx()
        var points = ctx.enqueue_create_buffer[DType.uint64](n * d)
        qmc_fill_device[DType.uint64](ctx, tables[0], UInt64(first), n, points.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        _down64(ctx, points, n * d, address)
        _ = len(points)  # read by the copy, to its wait
    _ = len(tables)


def _values_on[C: QuadColumn](handle: Int, x: Int, rows: Int, d: Int, where: String, mut values: List[Float64]) raises -> Int:
    var plans = List[UInt64]()
    var program = _program(handle, "func", where, d, 0, False, "the variables' numbers", plans)
    var m = program.outputs
    values = List[Float64](length=rows * m, fill=0.0)
    var c = C(plans^)
    var together = max(min(QUAD_MOST_VALUES // (d + m), rows), 1)
    var at = 0
    while at < rows:  # driver-loop: over the parts of the points (one unless they are huge)
        var count = min(together, rows - at)
        c.room(0, count * (d + m))
        c.put_array(0, x + 8 * d * at, count * d)
        c.run[QC_AT](count, program.slots, 8 * program.slots,
                     QuadArgs(i0=0, i1=count * d, i3=program.inputs, i5=m, i9=program.at))
        c.take_array(count * d, count * m, Int(MutPointer(to=values[at * m])))
        at += count
    return m


def program_values(handle: Int, x: Int, rows: Int, d: Int, where: String, mut values: List[Float64]) raises -> Int:
    """The answers of the program of `handle` at `rows` points of d float64 numbers each at `x`, by rows, into `values`; how many
    it answers a point. `where` names the public function in a refusal."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _values_on[QuadHost](handle, x, rows, d, where, values)
    else:
        return _values_on[QuadDevice](handle, x, rows, d, where, values)
