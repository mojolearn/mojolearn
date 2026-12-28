"""MiniBatchKMeans' center update as cells (lane/neural-pass133, 2026-10-02).

scikit-learn's `update_center_dense` for one center (the host ops' loop) and
for one (center, feature) word (the device kernel's thread), the same
statements: wsum counts the center's rows in batch order; a center with rows
gets `c * w`, then `+ x` for its rows in batch order, then
`* (1 / (w + wsum))`; its count becomes `w + wsum`. WEIGHTED (partial_fit's
sample_weight, the slot `bw`; lane w1011a: a host loop until then): wsum adds
the rows' weights and each row adds `x * weight`. Not WEIGHTED: `bw` is not
read."""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_mul
from core.soft_f64 import sf64_add, sf64_from_f32, sf64_from_int, sf64_lt, sf64_mul
from x_cluster.bodies import splitmix_at

comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]


@always_inline
def mb_row_weight[WEIGHTED: Bool](bw: FPtr, t: Int) -> Float32:
    """What batch row t adds to its center's count. (A subnormal weight is zero on every column: the Apple GPU's product
    reads it so, where another's product with a large value was a normal number; lane w1032.)"""
    comptime if WEIGHTED:
        return ftz(bw[unsafe_offset=t])
    else:
        return Float32(1)


@always_inline
def mb_row_term[WEIGHTED: Bool](v: Float32, bw: FPtr, t: Int) -> Float32:
    """What the value v of batch row t adds to its center's word."""
    comptime if WEIGHTED:
        return ftz(identical_mul(ftz(v), mb_row_weight[True](bw, t)))
    else:
        return ftz(v)


@always_inline
def mb_center_wsum[WEIGHTED: Bool](pl: IPtr, batch: Int, j: Int, bw: FPtr) -> Float32:
    var wsum = Float32(0)
    for t in range(batch):
        if Int(pl[unsafe_offset=t]) == j:
            wsum = ftz(wsum + mb_row_weight[WEIGHTED](bw, t))
    return wsum


@always_inline
def mb_center_word[WEIGHTED: Bool](pb: FPtr, batch: Int, pl: IPtr, cjf: Float32, wj: Float32, wsum: Float32, j: Int,
                                   f: Int, d: Int, bw: FPtr) -> Float32:
    """The center word (j, f) after the batch (wsum > 0)."""
    var acc = ftz(identical_mul(ftz(cjf), wj))  # (a center starts as a row, whose words may be subnormal)
    for t in range(batch):
        if Int(pl[unsafe_offset=t]) == j:
            acc = ftz(acc + mb_row_term[WEIGHTED](pb[unsafe_offset=t * d + f], bw, t))
    var alpha = ftz(identical_div(Float32(1), ftz(wj + wsum)))
    return ftz(identical_mul(acc, alpha))


@always_inline
def mb_center_update[WEIGHTED: Bool](pb: FPtr, batch: Int, pl: IPtr, pc: FPtr, pw: FPtr, j: Int, d: Int, bw: FPtr):
    var wsum = mb_center_wsum[WEIGHTED](pl, batch, j, bw)
    if wsum > Float32(0):
        var wj = pw[unsafe_offset=j]
        for f in range(d):
            pc[unsafe_offset=j * d + f] = mb_center_word[WEIGHTED](pb, batch, pl, pc[unsafe_offset=j * d + f], wj, wsum,
                                                                   j, f, d, bw)
        pw[unsafe_offset=j] = ftz(wj + wsum)


# 2^-53 as a binary64 bit pattern: `SplitMix64.unit`'s scale.
comptime MB_SF64_2M53 = UInt64(0x3CA0000000000000)


@always_inline
def mb_cum_word(cum: IPtr, i: Int) -> UInt64:
    """The bit pattern of cumulative weight i: words 2 i (low) and 2 i + 1."""
    return UInt64(UInt32(cum[unsafe_offset=2 * i])) | (UInt64(UInt32(cum[unsafe_offset=2 * i + 1])) << 32)


# THE CUMULATIVE WEIGHTS OF A WEIGHTED FIT, MADE WHERE THE WEIGHTS ARE (lane w1011; they were one ascending chain over a
# host list, uploaded). In binary64 (soft: integer instructions, the same words on every column), in runs of MB_CUM_RUN
# rows: each run's own ascending sums, then the running sums of the runs' totals by the same rule (a level up, until
# one run holds them), then to each word the total of the runs before its own. Every column makes the same sums in the
# same order. A run is one thread's loop, of at most MB_CUM_RUN additions; the levels number log_1024 of the rows.
comptime MB_CUM_RUN = 1024


def mb_cum_runs(n: Int) -> Int:
    """The runs of n rows."""
    return (n + MB_CUM_RUN - 1) // MB_CUM_RUN


@always_inline
def mb_cum_put(cum: IPtr, i: Int, bits: UInt64):
    """Cumulative weight i (`mb_cum_word`'s form)."""
    cum[unsafe_offset=2 * i] = bitcast[DType.int32](UInt32(bits & UInt64(0xFFFFFFFF)))
    cum[unsafe_offset=2 * i + 1] = bitcast[DType.int32](UInt32(bits >> 32))


@always_inline
def mb_cum_run_cell[ROWS: Bool](w: FPtr, below: IPtr, n_below: Int, cum: IPtr, n: Int, run: Int) -> Bool:
    """Run `run` of a level of n words: its own ascending sums into `cum`. ROWS: the words are the rows' weights `w`;
    else the totals of the runs of the level `below` (its n_below words before any total was added to them). False when a
    weight is negative, infinite or not a number."""
    var plain = True
    var sum = UInt64(0)
    for i in range(run * MB_CUM_RUN, min((run + 1) * MB_CUM_RUN, n)):  # native data loop (one run)
        comptime if ROWS:
            var v = w[unsafe_offset=i]
            if not (v >= Float32(0) and v <= Float32.MAX_FINITE):
                plain = False
            sum = sf64_add(sum, sf64_from_f32(v))
        else:
            sum = sf64_add(sum, mb_cum_word(below, min((i + 1) * MB_CUM_RUN, n_below) - 1))
        mb_cum_put(cum, i, sum)
    return plain


@always_inline
def mb_cum_base_cell(cum: IPtr, above: IPtr, i: Int):
    """Word i >= MB_CUM_RUN of a level: the total of the runs before its own (a word of the finished level `above`)."""
    mb_cum_put(cum, i, sf64_add(mb_cum_word(cum, i), mb_cum_word(above, i // MB_CUM_RUN - 1)))


@always_inline
def mb_wdraw_cell(idx: IPtr, cum: IPtr, n: Int, state: UInt64, t: Int):
    """idx[t] = `common.weighted_draw(cum_w, rng)`'s draw t + 1 of the
    splitmix64 stream at `state` (lane n3): `unit() * cum[n - 1]` and the
    side-left search in soft binary64 (`core/soft_f64`: integer
    instructions, correctly rounded), so the device and the host column
    write the host loop's indices on every vendor. `cum` holds the ascending
    Float64 cumulative weights as 2 n int32 words (`mb_cum_word`)."""
    var u = splitmix_at(state, UInt64(t + 1)) >> 11
    var unit = sf64_mul(sf64_from_int(Int(u)), MB_SF64_2M53)
    var v = sf64_mul(unit, mb_cum_word(cum, n - 1))
    var lo = 0
    var hi = n
    while lo < hi:
        var mid = (lo + hi) // 2
        # cum[mid] <= v (both non-negative, finite)
        if not sf64_lt(v, mb_cum_word(cum, mid)):
            lo = mid + 1
        else:
            hi = mid
    idx[unsafe_offset=t] = Int32(lo if lo < n else n - 1)
