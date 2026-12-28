# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fingerprint metric words, chunk rules and per-cell bodies (Tanimoto on bit-packed rows, MinMax on counts, the
dense Tanimoto of the Gaussian-process kernel), moved unchanged out of `x_neighbors/fp_items.mojo` (lane
audit-build, 2026-11-29), which re-exports them. The SVM and Gaussian-process kernels (release family kernel:
bindings/svm_fp_kernel_door.mojo, bindings/fingerprint_input_unpack.mojo, neighbors/fp_run.mojo,
gaussian_process/gp_fp_items.mojo) import them from here, so the kernel family compiles these cells and not the
x_neighbors fingerprint items (the kNN, radius and scan items of fp_dev / fp_host): an edit to those rebuilds the
cluster family alone (AGENTS.md part 4). The numeric contract is in fp_items.mojo's docstring.
"""
from std.bit import pop_count
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_mul_add
from neighbors.impl.distance.detail.distance_cells import dot_norms_rows  # lane w530-t4: the one fold of the three sums

comptime FP = MutPointer[Float32, MutAnyOrigin]
comptime IP = MutPointer[Int32, MutAnyOrigin]
comptime BP = MutPointer[UInt8, MutAnyOrigin]

#: The metric words of every fingerprint operation.
comptime FP_TANIMOTO = 0
comptime FP_MINMAX = 1

#: Index rows below this many make one chunk; the kNN and radius operations
#: aim at FP_TARGET_CELLS (query row, chunk) items so a few queries against a
#: large library still fill a GPU, and never split below FP_MIN_CHUNK_ROWS
#: index rows a chunk (the per-item loop then outweighs its merge). A cost
#: rule over the two row counts, not a dataset size.
comptime FP_TARGET_CELLS = 65536
comptime FP_MIN_CHUNK_ROWS = 64

#: Elements per partial of the radius scan (x_neighbors XN_FOLD_BLOCK's size).
comptime FP_SCAN_BLOCK = 1024


@always_inline
def fp_chunks(n: Int, m: Int) -> Int:
    """The number of index chunks for n query rows against m index rows."""
    if n <= 0 or m <= 0:
        return 1
    var want = (FP_TARGET_CELLS + n - 1) // n
    var most = (m + FP_MIN_CHUNK_ROWS - 1) // FP_MIN_CHUNK_ROWS
    return max(1, min(want, most))


@always_inline
def fp_chunk_rows(m: Int, chunks: Int) -> Int:
    """Index rows per chunk (the last chunk may be shorter)."""
    return (m + chunks - 1) // chunks if m > 0 else 1


@always_inline
def fp_word_bytes(row_bytes: Int, x_addr: Int, y_addr: Int) -> Int:
    """The popcount word width for packed rows of `row_bytes` bytes at these
    base addresses: 8 when every row starts on an 8-byte boundary, else 4,
    else single bytes. Integer counts do not depend on it."""
    if row_bytes % 8 == 0 and x_addr % 8 == 0 and y_addr % 8 == 0:
        return 8
    if row_bytes % 4 == 0 and x_addr % 4 == 0 and y_addr % 4 == 0:
        return 4
    return 1


@always_inline
def fp_row_bytes(metric: Int, width: Int) -> Int:
    """Bytes per row: `width` packed bytes for Tanimoto, `width` float32
    counts for MinMax."""
    return width * 4 if metric == FP_MINMAX else width


# ------------------------------------------------------------------ bodies


@always_inline
def fp_bit_counts(x: BP, i: Int, y: BP, j: Int, nb: Int, word: Int) -> Tuple[Int, Int]:
    """(|x_i AND y_j|, |x_i OR y_j|): set bits of packed rows i and j, `nb`
    bytes each, the words ascending."""
    var inter = 0
    var uni = 0
    if word == 8:
        var xw = x.unsafe_bitcast[UInt64]()
        var yw = y.unsafe_bitcast[UInt64]()
        var nw = nb // 8
        var xo = i * nw
        var yo = j * nw
        for w in range(nw):
            # lane chem-graph-2: one 64-bit load, two 32-bit popcounts. A 64-bit
            # popcount on Apple Metal is unconfirmed, so every column counts the
            # two halves (NVIDIA's popc.b64 is two popc.b32 anyway); the counts are
            # exact integers, so no bit of any result depends on the split.
            var a = xw.unsafe_load(xo + w)
            var b = yw.unsafe_load(yo + w)
            var both = a & b
            var either = a | b
            inter += Int(pop_count((both & 0xFFFFFFFF).cast[DType.uint32]())) + Int(pop_count((both >> 32).cast[DType.uint32]()))
            uni += Int(pop_count((either & 0xFFFFFFFF).cast[DType.uint32]())) + Int(pop_count((either >> 32).cast[DType.uint32]()))
    elif word == 4:
        var xw = x.unsafe_bitcast[UInt32]()
        var yw = y.unsafe_bitcast[UInt32]()
        var nw = nb // 4
        var xo = i * nw
        var yo = j * nw
        for w in range(nw):
            var a = xw.unsafe_load(xo + w)
            var b = yw.unsafe_load(yo + w)
            inter += Int(pop_count(a & b))
            uni += Int(pop_count(a | b))
    else:
        var xo = i * nb
        var yo = j * nb
        for w in range(nb):
            var a = x.unsafe_load(xo + w)
            var b = y.unsafe_load(yo + w)
            inter += Int(pop_count(a & b))
            uni += Int(pop_count(a | b))
    return (inter, uni)


@always_inline
def fp_tanimoto_cell(inter: Int, uni: Int, dist: Int) -> Float32:
    """Tanimoto similarity |a&b| / |a|b| (dist == 0) or distance
    (|a|b| - |a&b|) / |a|b| (dist != 0); two empty rows are identical
    (similarity 1, distance 0, scipy's jaccard)."""
    if uni == 0:
        return Float32(0) if dist != 0 else Float32(1)
    var num = uni - inter if dist != 0 else inter
    return ftz(identical_div(Float32(num), Float32(uni)))


@always_inline
def fp_minmax_cell(x: FP, i: Int, y: FP, j: Int, d: Int, dist: Int) -> Float32:
    """MinMax similarity sum min / sum max (dist == 0) or distance
    (sum max - sum min) / sum max over the d count features, ascending; two
    all-zero rows are identical."""
    var lo = Float32(0)
    var hi = Float32(0)
    for f in range(d):
        var a = ftz(x.unsafe_load(i * d + f))
        var b = ftz(y.unsafe_load(j * d + f))
        if a < b:
            lo = ftz(lo + a)
            hi = ftz(hi + b)
        else:
            lo = ftz(lo + b)
            hi = ftz(hi + a)
    if hi == Float32(0):
        return Float32(0) if dist != 0 else Float32(1)
    if dist != 0:
        return ftz(identical_div(ftz(hi - lo), hi))
    return ftz(identical_div(lo, hi))


@always_inline
def fp_tanimoto_dense_cell(x: FP, i: Int, y: FP, j: Int, d: Int) -> Float32:
    """Tanimoto similarity of two dense float32 rows of d features (lane
    chem-graph-4, the Gaussian-process TanimotoKernel):
    <x, y> / (<x, x> + <y, y> - <x, y>), the three sums over the features
    ascending, each step one fused multiply-add (`identical_mul_add`) and
    `ftz`'d, then one division. On 0/1 rows every sum is an exact integer, so
    the value is the bit Tanimoto of `fp_tanimoto_cell`; on counts it is the
    continuous Tanimoto. Two all-zero rows are identical (1). The three sums
    are distance_cells.mojo `dot_norms_rows` (lane w530-t4: the one fold of the
    cosine similarity and the cosine distances, the same statements this cell
    spelled, no bit moves)."""
    var s = dot_norms_rows(x, i * d, y, j * d, d)
    var xy = s[0]
    var xx = s[1]
    var yy = s[2]
    var den = ftz(ftz(xx + yy) - xy)
    if den == Float32(0):
        return Float32(1)
    return ftz(identical_div(xy, den))


@always_inline
def fp_value(x: BP, i: Int, y: BP, j: Int, width: Int, word: Int, metric: Int, dist: Int) -> Float32:
    """One cell of either metric: `width` is the packed byte count of a row
    (Tanimoto) or its feature count (MinMax, the rows float32)."""
    if metric == FP_MINMAX:
        return fp_minmax_cell(x.unsafe_bitcast[Float32](), i, y.unsafe_bitcast[Float32](), j, width, dist)
    var c = fp_bit_counts(x, i, y, j, width, word)
    return fp_tanimoto_cell(c[0], c[1], dist)
