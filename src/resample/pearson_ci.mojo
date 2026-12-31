# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BOOTSTRAP INTERVALS OF PEARSON'S r (lane w816, 2026-12-24): what scipy.stats.pearsonr's result answers for
`confidence_interval(method=BootstrapMethod(...))` (SciPy 1.18.1 stats/_stats_py.py `_pearsonr_bootstrap_ci`: bootstrap((x, y),
r, paired=True, ..), its ends held to [-1, 1]). There is no second bootstrap: each test is operation 0 of this library's
resample table (resample/host/resample_native.mojo on the CPU column, resample/resample_native.mojo on a GPU column), the
operation stats.bootstrap([x, y], 'pearson', paired=True) runs, BCa's jackknife and levels included. Every test takes the
same drawn observations, as SciPy's one index array does.

Asked by x_prep/stats_measures_entry.mojo through resample/seam_pearson_ci.mojo, once per call; the unit that holds the
resample table compiles this file.

CARE: one table call a test; the replicates and the jackknife are split inside it over the host's cores or the device. The
distribution's buffers are made once and used by every test."""
from core.device_lent import LentAnswers
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.fn_entry_kit import fn_lent
from core.host_predict_threads import host_list_ptr
from core.msel_split_words import ST_BOOTSTRAP_BASIC, ST_BOOTSTRAP_BCA, ST_BOOTSTRAP_PERCENTILE, StBootstrap
from core.native_descriptor_call import native_descriptor_call
from resample.host.resample_native import resample_native_v1 as resample_host_native_v1
from resample.resample_intervals import METHOD_BASIC, METHOD_BCA, METHOD_PERCENTILE
from resample.resample_native import resample_native_v1 as resample_device_native_v1
from resample.resample_statistics import STAT_PEARSON

#: the table's bootstrap of one table of rows (resample/host/resample_native.mojo, op 0)
comptime _OP_BOOTSTRAP = 0
#: the table's slot over words on the device, and its end (resample/resample_native.mojo, op 10)
comptime _OP_LENT_SLOT = 10


@always_inline
def _held(v: Float64) -> Float64:
    """An end of the interval held to a correlation's range (numpy's clip: NaN stays)."""
    if v < -1.0:
        return -1.0
    if v > 1.0:
        return 1.0
    return v


def pearson_bootstrap_intervals(pairs: Int, low: Int, high: Int, level: Float64, d: Int, n: Int, how: StBootstrap,
                                alternative: Int, there: Bool) raises -> Int:
    """`low` / `high` (d float64 each) for the d tests of n (x, y) float32 pairs at `pairs`, one test after another. How many
    tests have a NaN end: SciPy warns of them (a degenerate distribution). `there`: the pairs are device words, which each table call
    reads in a slot over them, and its two distributions, which nobody asked for, are words of the device too."""
    comptime assert (ST_BOOTSTRAP_PERCENTILE == METHOD_PERCENTILE and ST_BOOTSTRAP_BASIC == METHOD_BASIC
                     and ST_BOOTSTRAP_BCA == METHOD_BCA), "the bootstrap's method codes differ"
    var drawn = List[Float32](length=0 if there else how.n_resamples, fill=0.0)
    var ordered = List[Float32](length=0 if there else how.n_resamples, fill=0.0)
    var scalars = List[Float64](length=6, fill=0.0)
    var rooms = LentAnswers(there)
    var addresses: List[Int] = [pairs, rooms.room(how.n_resamples) if there else Int(host_list_ptr(drawn)),
                                rooms.room(how.n_resamples) if there else Int(host_list_ptr(ordered)),
                                Int(MutPointer(to=scalars[0])), 0]
    var ints: List[Int] = [n, 2, STAT_PEARSON, how.n_resamples, how.seed, how.method, alternative, 0, -1, 0, how.batch]
    if there:
        ints.append(1)
    var floats: List[Float64] = [level, 0.0]
    var none = List[Float64]()
    var lo = fn_lent[DType.float64](low, d)
    var hi = fn_lent[DType.float64](high, d)
    var undefined = 0
    for c in range(d):  # driver-loop: over the tests (each one table call over all its replicates)
        addresses[0] = pairs + 8 * n * c
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _ = native_descriptor_call(resample_host_native_v1, _OP_BOOTSTRAP, addresses, ints, floats)
        else:
            if there:
                ints[8] = native_descriptor_call(resample_device_native_v1, _OP_LENT_SLOT, [addresses[0]], [2 * n, 0], none)
            try:
                _ = native_descriptor_call(resample_device_native_v1, _OP_BOOTSTRAP, addresses, ints, floats)
            finally:
                if there:
                    _ = native_descriptor_call(resample_device_native_v1, _OP_LENT_SLOT, [0], [0, ints[8]], none)
        var a = scalars[2]
        var b = scalars[3]
        lo[c] = _held(a)
        hi[c] = _held(b)
        if a != a or b != b:
            undefined += 1
    _ = len(drawn)  # written through their addresses above
    _ = len(ordered)
    _ = len(rooms.rooms)
    _ = len(scalars)
    return undefined
