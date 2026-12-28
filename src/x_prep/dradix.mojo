# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The radix form of the `sort_cols` stage (lane prep-apple3, 2026-09-28).
FAST on the Apple GPU, and (K1, lane ml-cluster-nbrs 2026-10-04) IDENTICAL on
every vendor: x_prep/device.mojo gates every call on RADIX_SORT. The sort has
one answer, so IDENTICAL keeps its bits (the host heapsort is unchanged).
the deleted `MOJOLEARN_IDN_XPREP_RADIX_OFF` (2026-11-15) restored the
bitonic sort under IDENTICAL. RBS = 64 assumes no wave width.

A sort has ONE answer under a total order on the words (x_prep/dsort.mojo),
so this sort writes the words the bitonic sort and the host heapsort write,
bit for bit. The order is `word_order` (x_prep/common.mojo): `key` first,
the raw bits second. `radix_key` is a bijection of the 32-bit words that is
monotone in that order (the non-NaN keys moved down by 0x007FFFFF, which
leaves the 2^24 - 2 NaN words their own slots above +inf, in raw bit order),
so an unsigned sort of the keys is the sort of the words and `radix_word`
gives each word back.

The sort is a least-significant-digit radix sort, RBITS bits per pass, each
pass a stable counting sort by CHUNKS of consecutive positions (the scheme
of TargetEncoder's parallel buckets, x_prep/target.mojo te_hist ..
te_hscatter): every (column, chunk) counts its digits, every (column, digit)
turns its chunk counts into the keys of that digit before each chunk, every
column lays out its digit starts, and every (column, chunk) places its keys
in position order. No arithmetic on the values, only moves of words.

Measured on the M4 (request 1790626651574): the bitonic sort of 16 columns
of 1M rows is 0.44 to 0.48 s (41 passes over the block), the largest FAST
phase of every estimator that sorts.
"""
from core.classical_fast_nvamd import CF_IDN_XPREP_RADIX, CF_IDN_DRADIX_RANGE_PASSES
from max.gpu import block_idx, block_dim, thread_idx
from std.memory import bitcast
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import ftz, GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_prep.common import FP, canon

comptime RUP = MutPointer[UInt32, MutAnyOrigin]
#: K1 (IDENTICAL, every vendor): the radix sort of sort_cols, same words as the bitonic sort
# TOMBSTONE: MOJOLEARN_IDN_XPREP_RADIX_OFF (old path, no A/B recorded beside the IDENTICAL default) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 60adf729d6.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XPREP_RADIX_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path umbrella; EXP:2438 deleted, the resident defaults kept) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 51e7b6d7ec.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-22-linear.patch
# lane fast-2-classical (2026-12-02): `or CF_IDN_XPREP_RADIX` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_XPREP_RADIX = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_XPREP_RADIX
#: FAST on Apple, IDENTICAL everywhere unless IDN_XPREP_RADIX is off
comptime RADIX_SORT = (GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL and TARGET_HAS_APPLE_GPU) or IDN_XPREP_RADIX
# C07 (IDENTICAL int sweep MOJOLEARN_CLASSICAL_C07_RADIX_BITS = 4|6|8, default 8):
# histogram storage scales with 2**digit bits; smaller digits trade extra
# passes for smaller clear/scan work. The sorted words are the same for every
# arm. The pass count must be even (the keys end in the first block).
from core.classical_identical_controls.shared_controls import C07_RADIX_BITS
comptime RBITS = C07_RADIX_BITS
comptime RBINS = 1 << RBITS
comptime RPASSES = (32 + RBITS - 1) // RBITS
#: threads per block of every launch here
comptime RBS = 64
#: threads per block of the load and the store (one thread per word)
comptime RWS = 256
#: below this many rows the bitonic sort runs (3 launches at one tile)
comptime RADIX_MIN_ROWS = 8192
# I3 (IDENTICAL experiment, lane xprep-one-copy 2026-10-11, default off):
# `-D MOJOLEARN_IDN_DRADIX_RANGE_PASSES`. Structural reason: the LSD sort runs
# every digit pass of all 32 key bits, though a column whose keys agree on a
# digit gains nothing from that pass (a stable counting sort by a constant
# digit is the identity permutation). One OR pass per (column, chunk) of
# key ^ first key marks the digits that vary; every pass kernel skips the
# columns whose digit is constant, and each column tracks which key block
# holds its keys by the parity of its active passes (computed from the mask in
# every kernel, no host read, no extra launch). A small-code column (e.g. 16
# categories) sorts in 1 pass of 4. The sort chunk also shrinks to at most
# 512 rows (grid control c07_radix_rows=1024 was 0.77-0.87x on onehot/kbins/
# quantile), 4x the (column, chunk) threads at any n: a size rule from thread
# occupancy, not a board shape. The sort has ONE answer (stable, total order),
# so the words are identical to the default on every vendor and the host.
# Expected: onehot/ordinal istella + taxi AMD 19-22 -> ~8-10 ms with I1.
#: PROMOTED to the IDENTICAL default 2026-10-11 (lane/w2-decide-algos, same-box A/B on main c8ef6c66d,
#: one run per arm, NV L40S / AMD MI325X, digests NV==AMD): ordinal NV/AMD 0.744/0.782, onehot
#: 0.816/0.808, kbins taxi 0.712 (istella 1.127, NV 1.308 vs AMD 0.946); mean over 14 prep cells 0.945
#: (AMD 0.59-0.69 on ordinal/onehot); same bits; runs v0125/a1707 vs A v0124/a1706. -D
#: the _OFF rollback was deleted 2026-11-15.
# TOMBSTONE: MOJOLEARN_IDN_DRADIX_RANGE_PASSES_OFF (old path; the range passes are the IDENTICAL default, EXP:2060) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 26ab6baddf.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_DRADIX_RANGE_PASSES_OFF.patch
# lane fast-2-classical (2026-12-02): `or CF_IDN_DRADIX_RANGE_PASSES` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_DRADIX_RANGE_PASSES = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_DRADIX_RANGE_PASSES
#: the sort chunk cap of IDN_DRADIX_RANGE_PASSES
comptime RANGE_CHUNK_ROWS = 512


@always_inline
def radix_key(b: UInt32) -> UInt32:
    """Monotone in `word_order`, one to one: -inf -> 0, -0.0 -> 0x7F800000,
    +0.0 -> 0x7F800001, +inf -> 0xFF000001, then the NaN words with the sign
    clear in bit order (0xFF000002 ..), then the NaN words with it set."""
    var mag = b & UInt32(0x7FFFFFFF)
    var neg = (b & UInt32(0x80000000)) != UInt32(0)
    if mag > UInt32(0x7F800000):
        if neg:
            return b
        return b + UInt32(0x7F800001)
    if neg:
        return (~b) - UInt32(0x007FFFFF)
    return (b | UInt32(0x80000000)) - UInt32(0x007FFFFF)


@always_inline
def radix_word(u: UInt32) -> UInt32:
    """The word whose `radix_key` is u."""
    if u >= UInt32(0xFF800001):
        return u
    if u >= UInt32(0xFF000002):
        return u - UInt32(0x7F800001)
    var k = u + UInt32(0x007FFFFF)
    if k >= UInt32(0x80000000):
        return k & UInt32(0x7FFFFFFF)
    return ~k


def radix_load_kernel(f: FP, w: RUP, X: Int32, n: Int32, d: Int32, cn: Int32, total: Int32):
    """t = c * n + i: w[t] = the key of the flushed (and with cn, canonical)
    word of X[i, c] (the unit's own load: ftz, then canon)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var nn = Int(n)
    var c = t // nn
    var i = t - c * nn
    var v = ftz(f.unsafe_load(Int(X) + i * Int(d) + c))
    if cn != Int32(0):
        v = canon(v)
    w[unsafe_offset=t] = radix_key(bitcast[DType.uint32](v))


def radix_store_kernel(f: FP, w: RUP, S: Int32, total: Int32):
    """t = c * n + i: S[t] = the word of key w[t], moved as bits."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var fu = f.unsafe_bitcast[UInt32]()
    fu[unsafe_offset=Int(S) + t] = radix_word(w[unsafe_offset=t])


def radix_hist_kernel(w: RUP, src: Int32, H: Int32, n: Int32, ch_n: Int32, shift: Int32, total: Int32):
    """t = c * CH + ch: w[H + t*RBINS + b] = how many keys of chunk ch of
    column c have digit b."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var nn = Int(n)
    var chn = Int(ch_n)
    var c = t // chn
    var ch = t - c * chn
    var hb = Int(H) + t * RBINS
    for b in range(RBINS):
        w[unsafe_offset=hb + b] = UInt32(0)
    var cs = (nn + chn - 1) // chn
    var lo = min(ch * cs, nn)
    var hi = min(lo + cs, nn)
    var base = Int(src) + c * nn
    var sh = UInt32(Int(shift))
    for i in range(lo, hi):
        var dg = Int((w[unsafe_offset=base + i] >> sh) & UInt32(RBINS - 1))
        w[unsafe_offset=hb + dg] = w[unsafe_offset=hb + dg] + UInt32(1)


def radix_hsum_kernel(w: RUP, H: Int32, TOT: Int32, ch_n: Int32, total: Int32):
    """t = c * RBINS + b: digit b's chunk counts become the keys of b before
    each chunk; w[TOT + t] = b's total in column c."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var chn = Int(ch_n)
    var c = t // RBINS
    var b = t - c * RBINS
    var run = UInt32(0)
    for ch in range(chn):
        var at = Int(H) + (c * chn + ch) * RBINS + b
        var v = w[unsafe_offset=at]
        w[unsafe_offset=at] = run
        run = run + v
    w[unsafe_offset=Int(TOT) + t] = run


def radix_hstart_kernel(w: RUP, TOT: Int32, START: Int32, total: Int32):
    """t = column c: w[START + c*RBINS + b] = the keys of column c with a
    digit below b."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var acc = UInt32(0)
    for b in range(RBINS):
        var v = w[unsafe_offset=Int(TOT) + t * RBINS + b]
        w[unsafe_offset=Int(START) + t * RBINS + b] = acc
        acc = acc + v


def radix_scatter_kernel(w: RUP, src: Int32, dst: Int32, H: Int32, START: Int32, n: Int32, ch_n: Int32,
                         shift: Int32, total: Int32):
    """t = c * CH + ch: the keys of chunk ch in position order, each at its
    digit's start plus the keys of that digit before it (a stable counting
    sort: equal digits keep their order)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var nn = Int(n)
    var chn = Int(ch_n)
    var c = t // chn
    var ch = t - c * chn
    var hb = Int(H) + t * RBINS
    var sb = Int(START) + c * RBINS
    for b in range(RBINS):
        w[unsafe_offset=hb + b] = w[unsafe_offset=hb + b] + w[unsafe_offset=sb + b]
    var cs = (nn + chn - 1) // chn
    var lo = min(ch * cs, nn)
    var hi = min(lo + cs, nn)
    var base = Int(src) + c * nn
    var out = Int(dst) + c * nn
    var sh = UInt32(Int(shift))
    for i in range(lo, hi):
        var v = w[unsafe_offset=base + i]
        var dg = Int((v >> sh) & UInt32(RBINS - 1))
        var k = w[unsafe_offset=hb + dg]
        w[unsafe_offset=out + Int(k)] = v
        w[unsafe_offset=hb + dg] = k + UInt32(1)


def _rblocks(total: Int) -> Int:
    return (total + RBS - 1) // RBS


def _wblocks(total: Int) -> Int:
    return (total + RWS - 1) // RWS


def radix_chunks(n: Int, chunk_rows: Int) -> Int:
    """Chunks per column: consecutive ranges of about chunk_rows positions."""
    var cr = max(chunk_rows, 1)
    return max(1, (n + cr - 1) // cr)


def _sort_chunk_rows(chunk_rows: Int) -> Int:
    """The chunk rows of `radix_sort_cols_device` (I3 caps them at 512)."""
    comptime if IDN_DRADIX_RANGE_PASSES:
        return min(max(chunk_rows, 1), RANGE_CHUNK_ROWS)
    else:
        return chunk_rows


def radix_scratch_words(n: Int, cols: Int, chunk_rows: Int) -> Int:
    """The scratch words `radix_sort_cols_device` needs: two key blocks, the
    chunk counts, the digit totals and the digit starts (I3: plus the
    (column, chunk) digit masks and the column masks)."""
    var c = max(cols, 0)
    var cr = _sort_chunk_rows(chunk_rows)
    var words = 2 * c * n + c * radix_chunks(n, cr) * RBINS + 2 * c * RBINS
    comptime if IDN_DRADIX_RANGE_PASSES:
        words += c * radix_chunks(n, cr) + c
    return words


# ---- I3 MOJOLEARN_IDN_DRADIX_RANGE_PASSES kernels (see the define) ----


@always_inline
def _rp_digit(mask: UInt32, shift: Int) -> Bool:
    """Whether the column's keys vary in the digit at `shift`."""
    return ((mask >> UInt32(shift)) & UInt32(RBINS - 1)) != UInt32(0)


@always_inline
def _rp_parity(mask: UInt32, passes: Int) -> Int:
    """Which key block (0 = first) holds the column's keys before pass
    `passes`: the parity of its active passes below it."""
    var p = 0
    for q in range(passes):
        if _rp_digit(mask, q * RBITS):
            p = 1 - p
    return p


def radix_rmask_part_kernel(w: RUP, src: Int32, P: Int32, n: Int32, ch_n: Int32, total: Int32):
    """t = c * CH + ch: w[P + t] = OR over chunk ch of key ^ the column's
    first key (OR is order free: same word on every vendor)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var nn = Int(n)
    var chn = Int(ch_n)
    var c = t // chn
    var ch = t - c * chn
    var cs = (nn + chn - 1) // chn
    var lo = min(ch * cs, nn)
    var hi = min(lo + cs, nn)
    var base = Int(src) + c * nn
    var k0 = w[unsafe_offset=base]
    var acc = UInt32(0)
    for i in range(lo, hi):
        acc |= w[unsafe_offset=base + i] ^ k0
    w[unsafe_offset=Int(P) + t] = acc


def radix_rmask_fold_kernel(w: RUP, P: Int32, M: Int32, ch_n: Int32, total: Int32):
    """t = column c: w[M + c] = OR of its chunk masks."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var chn = Int(ch_n)
    var acc = UInt32(0)
    for ch in range(chn):
        acc |= w[unsafe_offset=Int(P) + t * chn + ch]
    w[unsafe_offset=Int(M) + t] = acc


def radix_hist_rp_kernel(w: RUP, a_at: Int32, b_at: Int32, M: Int32, H: Int32, n: Int32, ch_n: Int32,
                         ps: Int32, total: Int32):
    """radix_hist_kernel for pass ps, skipping the columns whose digit is
    constant and reading each column's current key block."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var nn = Int(n)
    var chn = Int(ch_n)
    var c = t // chn
    var ch = t - c * chn
    var mask = w[unsafe_offset=Int(M) + c]
    var shift = Int(ps) * RBITS
    if not _rp_digit(mask, shift):
        return
    var src = Int(a_at)
    if _rp_parity(mask, Int(ps)) == 1:
        src = Int(b_at)
    var hb = Int(H) + t * RBINS
    for b in range(RBINS):
        w[unsafe_offset=hb + b] = UInt32(0)
    var cs = (nn + chn - 1) // chn
    var lo = min(ch * cs, nn)
    var hi = min(lo + cs, nn)
    var base = src + c * nn
    var sh = UInt32(shift)
    for i in range(lo, hi):
        var dg = Int((w[unsafe_offset=base + i] >> sh) & UInt32(RBINS - 1))
        w[unsafe_offset=hb + dg] = w[unsafe_offset=hb + dg] + UInt32(1)


def radix_hsum_rp_kernel(w: RUP, M: Int32, H: Int32, TOT: Int32, ch_n: Int32, ps: Int32, total: Int32):
    """radix_hsum_kernel skipping the columns whose digit is constant."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var chn = Int(ch_n)
    var c = t // RBINS
    var b = t - c * RBINS
    if not _rp_digit(w[unsafe_offset=Int(M) + c], Int(ps) * RBITS):
        return
    var run = UInt32(0)
    for ch in range(chn):
        var at = Int(H) + (c * chn + ch) * RBINS + b
        var v = w[unsafe_offset=at]
        w[unsafe_offset=at] = run
        run = run + v
    w[unsafe_offset=Int(TOT) + t] = run


def radix_hstart_rp_kernel(w: RUP, M: Int32, TOT: Int32, START: Int32, ps: Int32, total: Int32):
    """radix_hstart_kernel skipping the columns whose digit is constant."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    if not _rp_digit(w[unsafe_offset=Int(M) + t], Int(ps) * RBITS):
        return
    var acc = UInt32(0)
    for b in range(RBINS):
        var v = w[unsafe_offset=Int(TOT) + t * RBINS + b]
        w[unsafe_offset=Int(START) + t * RBINS + b] = acc
        acc = acc + v


def radix_scatter_rp_kernel(w: RUP, a_at: Int32, b_at: Int32, M: Int32, H: Int32, START: Int32, n: Int32,
                            ch_n: Int32, ps: Int32, total: Int32):
    """radix_scatter_kernel for pass ps from the column's current key block
    into the other one, skipping the columns whose digit is constant."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var nn = Int(n)
    var chn = Int(ch_n)
    var c = t // chn
    var ch = t - c * chn
    var mask = w[unsafe_offset=Int(M) + c]
    var shift = Int(ps) * RBITS
    if not _rp_digit(mask, shift):
        return
    var src = Int(a_at)
    var dst = Int(b_at)
    if _rp_parity(mask, Int(ps)) == 1:
        src = Int(b_at)
        dst = Int(a_at)
    var hb = Int(H) + t * RBINS
    var sb = Int(START) + c * RBINS
    for b in range(RBINS):
        w[unsafe_offset=hb + b] = w[unsafe_offset=hb + b] + w[unsafe_offset=sb + b]
    var cs = (nn + chn - 1) // chn
    var lo = min(ch * cs, nn)
    var hi = min(lo + cs, nn)
    var base = src + c * nn
    var out = dst + c * nn
    var sh = UInt32(shift)
    for i in range(lo, hi):
        var v = w[unsafe_offset=base + i]
        var dg = Int((v >> sh) & UInt32(RBINS - 1))
        var k = w[unsafe_offset=hb + dg]
        w[unsafe_offset=out + Int(k)] = v
        w[unsafe_offset=hb + dg] = k + UInt32(1)


def radix_store_rp_kernel(f: FP, w: RUP, a_at: Int32, b_at: Int32, M: Int32, S: Int32, n: Int32, total: Int32):
    """radix_store_kernel reading each column's final key block."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(total):
        return
    var nn = Int(n)
    var c = t // nn
    var i = t - c * nn
    var src = Int(a_at)
    if _rp_parity(w[unsafe_offset=Int(M) + c], RPASSES) == 1:
        src = Int(b_at)
    var fu = f.unsafe_bitcast[UInt32]()
    fu[unsafe_offset=Int(S) + t] = radix_word(w[unsafe_offset=src + c * nn + i])


def radix_sort_cols_device(ctx: DeviceContext, mut df: DeviceBuffer[DType.float32],
                           mut dw: DeviceBuffer[DType.uint32], cols: Int, X: Int, n: Int, d: Int, S: Int,
                           cn: Int, chunk_rows: Int) raises:
    """Enqueue the sort of columns 0 .. cols-1 of X[n, d] into S[c*n : c*n+n]
    (`sort_cols_device`'s contract) through the scratch `w` of at least
    radix_scratch_words(n, cols, chunk_rows) words."""
    comptime assert RBITS == 4 or RBITS == 6 or RBITS == 8, "MOJOLEARN_CLASSICAL_C07_RADIX_BITS must be 4, 6 or 8"
    comptime assert RPASSES % 2 == 0, "the radix pass count must be even"
    if n <= 0 or cols <= 0:
        return
    var f = df.unsafe_ptr()
    var w = dw.unsafe_ptr()
    var tot = cols * n
    var chn = radix_chunks(n, _sort_chunk_rows(chunk_rows))
    if radix_scratch_words(n, cols, chunk_rows) > 2 ** 31 - 1:
        raise Error("x_prep: sort_cols too large for the device sort")
    var a_at = 0
    var b_at = tot
    var h_at = 2 * tot
    var tot_at = h_at + cols * chn * RBINS
    var st_at = tot_at + cols * RBINS
    ctx.enqueue_function[radix_load_kernel](
        f, w, Int32(X), Int32(n), Int32(d), Int32(cn), Int32(tot), grid_dim=_wblocks(tot), block_dim=RWS,
    )
    var units = cols * chn
    comptime if IDN_DRADIX_RANGE_PASSES:
        var p_at = st_at + cols * RBINS
        var m_at = p_at + units
        ctx.enqueue_function[radix_rmask_part_kernel](
            w, Int32(a_at), Int32(p_at), Int32(n), Int32(chn), Int32(units), grid_dim=_rblocks(units), block_dim=RBS,
        )
        ctx.enqueue_function[radix_rmask_fold_kernel](
            w, Int32(p_at), Int32(m_at), Int32(chn), Int32(cols), grid_dim=_rblocks(cols), block_dim=RBS,
        )
        for ps in range(RPASSES):
            ctx.enqueue_function[radix_hist_rp_kernel](
                w, Int32(a_at), Int32(b_at), Int32(m_at), Int32(h_at), Int32(n), Int32(chn), Int32(ps),
                Int32(units), grid_dim=_rblocks(units), block_dim=RBS,
            )
            ctx.enqueue_function[radix_hsum_rp_kernel](
                w, Int32(m_at), Int32(h_at), Int32(tot_at), Int32(chn), Int32(ps), Int32(cols * RBINS),
                grid_dim=_rblocks(cols * RBINS), block_dim=RBS,
            )
            ctx.enqueue_function[radix_hstart_rp_kernel](
                w, Int32(m_at), Int32(tot_at), Int32(st_at), Int32(ps), Int32(cols),
                grid_dim=_rblocks(cols), block_dim=RBS,
            )
            ctx.enqueue_function[radix_scatter_rp_kernel](
                w, Int32(a_at), Int32(b_at), Int32(m_at), Int32(h_at), Int32(st_at), Int32(n), Int32(chn),
                Int32(ps), Int32(units), grid_dim=_rblocks(units), block_dim=RBS,
            )
        ctx.enqueue_function[radix_store_rp_kernel](
            f, w, Int32(a_at), Int32(b_at), Int32(m_at), Int32(S), Int32(n), Int32(tot),
            grid_dim=_wblocks(tot), block_dim=RWS,
        )
        return
    var src = a_at
    var dst = b_at
    for ps in range(RPASSES):
        var shift = ps * RBITS
        ctx.enqueue_function[radix_hist_kernel](
            w, Int32(src), Int32(h_at), Int32(n), Int32(chn), Int32(shift), Int32(units),
            grid_dim=_rblocks(units), block_dim=RBS,
        )
        ctx.enqueue_function[radix_hsum_kernel](
            w, Int32(h_at), Int32(tot_at), Int32(chn), Int32(cols * RBINS),
            grid_dim=_rblocks(cols * RBINS), block_dim=RBS,
        )
        ctx.enqueue_function[radix_hstart_kernel](
            w, Int32(tot_at), Int32(st_at), Int32(cols), grid_dim=_rblocks(cols), block_dim=RBS,
        )
        ctx.enqueue_function[radix_scatter_kernel](
            w, Int32(src), Int32(dst), Int32(h_at), Int32(st_at), Int32(n), Int32(chn), Int32(shift),
            Int32(units), grid_dim=_rblocks(units), block_dim=RBS,
        )
        var tmp = src
        src = dst
        dst = tmp
    # RPASSES is even: the sorted keys are back in the first block
    ctx.enqueue_function[radix_store_kernel](
        f, w, Int32(S), Int32(tot), grid_dim=_wblocks(tot), block_dim=RWS,
    )
