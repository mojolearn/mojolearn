# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed kernels of the row, fold and draw helpers of
`bindings/hotpath_helpers.mojo` (fold_pair_f32 onward).

The Python door stays in `bindings/hotpath_helpers.mojo`: it unpacks the
Python object arguments, calls one function here (with the GIL released
where it was released before) and returns the result as a Python int.
Every statement here is the binding's, word for word, in the same order
(lane thin-core, 2026-10-21: a pure move, no bit change). Each function
takes buffer addresses as Int and returns 0 (or the count / status the
binding returned).
"""
from std.math import fma, sqrt
from std.memory import bitcast
from checks.fixture_rng import splitmix64_next
from core.epoch_schedule import fill_epoch_order
from checks.numerics import portable_cosf, portable_log64, pinned_mul_f64
from core.canonical_nan import canonicalize_nan  # lane untangle-front: moved unchanged out of metrics/checks/pinned_sum
from core.hotpath_impl import HOTPATH_SABOTAGE, HP_F32, HP_F64, HP_I32, HP_I64, _ptr
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk


@always_inline
def _ftz_bits(v: Float32) -> Float32:
    """A subnormal becomes a zero of the same sign (checks/numerics `ftz`)."""
    var b = bitcast[DType.uint32](v)
    if (b & UInt32(0x7F800000)) == 0 and (b & UInt32(0x007FFFFF)) != 0:
        return bitcast[DType.float32](b & UInt32(0x80000000))
    return v


# TOMBSTONE: fold_pair_f32 (the host pair fold, one call per shard) deleted 2026-11-24 by lane vdf-linalg:
# replaced by ordered_fold_f32 below (same per-element recurrence, elements in tasks); recoverable at 354a1be9e9.


@always_inline
def ordered_fold_step(acc: Float32, value: Float32) -> Float32:
    """One step of the ordered fold: ftz(ftz(acc) + ftz(value)), one float32
    rounding, a NaN sum stored as the canonical word. The host column of
    `ordered_fold_f32` below (and of the deleted pair fold), and the device
    kernel's (core/hotpath_device.mojo `_ordered_fold_kernel`) arithmetic."""
    return canonicalize_nan(_ftz_bits(_ftz_bits(acc) + _ftz_bits(value)))


def ordered_fold_f32(dst_addr: Int, table_addr: Int, shards: Int, count: Int) raises -> Int:
    """cross_vendor's ordered fold of `shards` buffers into `dst` (lane
    vdf-linalg, 2026-11-24): for every element i, dst[i] is folded with
    shard 0, then shard 1, ... in the logical order of `table` (an Int64
    array of `shards` buffer addresses), each step `ordered_fold_step`.
    Exactly the recurrence of `shards` calls of `fold_pair_f32`, so the same
    bits; the elements are independent and run in tasks across the host's
    cores (the shard order inside each element is fixed)."""
    if count < 0 or shards < 0:
        raise Error("ordered_fold_f32: n and shards must be non-negative")
    if count == 0 or shards == 0:
        return 0
    var dp = _ptr[DType.float32](dst_addr)
    var tp = _ptr[DType.int64](table_addr)
    for j in range(shards):  # driver-loop: over the shard addresses, checked once before the tasks
        _ = _ptr[DType.float32](Int(tp.unsafe_load(j)))
    var tasks = host_predict_task_count_work(count, count * shards)
    var chunk = host_predict_chunk(count, tasks)

    def _part(t: Int) {imm dp, imm tp, imm shards, imm count, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        for i in range(lo, hi):  # parallel: this task's elements
            var acc = dp.unsafe_load(i)
            for j in range(shards):  # driver-loop: over the shards of one element in their logical order
                var shard = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(tp.unsafe_load(j)))
                acc = ordered_fold_step(acc, shard.unsafe_load(i))
                comptime if HOTPATH_SABOTAGE:
                    acc = -acc
            dp.unsafe_store(i, acc)

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)
    return 0


def threshold_labels_i64(
    src_addr: Int, c: Int, count: Int, t: Float64, st: Bool, lo: Int64, hi: Int64, dst_addr: Int,
) raises -> Int:
    """dst[i] = hi if src[i] > t (st) / >= t (not st), else lo; int64 out
    from a float32 (code 0) or float64 (code 1) score. NaN takes `lo`."""
    if count < 0:
        raise Error("threshold_labels_i64: n must be non-negative")
    if count == 0:
        return 0
    var dp = _ptr[DType.int64](dst_addr)
    if c != HP_F32 and c != HP_F64:
        raise Error("threshold_labels_i64: float32 or float64 scores only")
    var fp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src_addr)
    var gp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src_addr)
    for i in range(count):
        var v = Float64(fp.unsafe_load(i)) if c == HP_F32 else gp.unsafe_load(i)
        var up = v > t if st else v >= t
        comptime if HOTPATH_SABOTAGE:
            up = not up
        dp.unsafe_store(i, hi if up else lo)
    return 0


def bincount_i64(
    src_addr: Int, c: Int, count: Int, kk: Int, counts_addr: Int, accumulate: Bool,
) raises -> Int:
    """counts[v] += 1 for each of the n int32 (code 2) or int64 (code 3)
    values at `src` (counts zeroed first unless `accumulate`); a value
    outside [0, k) raises before any count is written."""
    if count < 0 or kk < 1 or (c != HP_I32 and c != HP_I64):
        raise Error("bincount_i64: needs n >= 0, k >= 1 and int32 or int64 values")
    var cp = _ptr[DType.int64](counts_addr)
    var bad = False
    if not accumulate:
        for j in range(kk):
            cp.unsafe_store(j, 0)
    if count > 0:
        var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src_addr)
        var lp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src_addr)
        for i in range(count):
            var v = Int(ip.unsafe_load(i)) if c == HP_I32 else Int(lp.unsafe_load(i))
            if v < 0 or v >= kk:
                bad = True
                break
        if not bad:
            for i in range(count):
                var v = Int(ip.unsafe_load(i)) if c == HP_I32 else Int(lp.unsafe_load(i))
                comptime if HOTPATH_SABOTAGE:
                    v = (v + 1) % kk
                cp.unsafe_store(v, cp.unsafe_load(v) + 1)
    if bad:
        raise Error("bincount_i64: value out of range")
    return 0


#: The most int64 words the per-task tables of `group_class_counts_i32`
#: take (tasks x groups x classes): past it the call runs fewer tasks.
comptime _GCC_TABLE_WORDS = 1 << 24


def group_class_counts_i32(
    codes_addr: Int, count: Int, kk: Int, groups_addr: Int, m: Int, rank_addr: Int, nc: Int, counts_addr: Int,
) raises -> Int:
    """StratifiedGroupKFold's group x class table in first-seen class order
    (lane vdf-scope-split2, 2026-11-24; the host column of the stored-code
    form MH_GROUP_CLASS_COUNTS_RES): int64 counts[g * nc + r] over the n
    rows, g = groups[i], r = rank[codes[i]] (the k int32 words at
    `rank_addr`; a null address: r = codes[i]). A row whose r >= nc is
    dropped (an absent class's column, empty by construction). A code
    outside [0, k) or a group outside [0, m) raises before any count is
    written, with the former `bincount2_i32`'s words. Was `bincount2_i32`
    over the raw codes and a host permutation of its class columns
    (`bincount2_i32` and its device twin deleted 2026-11-24 by lane
    vdf-tail-b: no caller left).

    The rows run in tasks across the host's cores, each counting into its
    own table; the tables are added in task order (integers: the same table
    in any order, the device column's bit for bit)."""
    if count < 0 or kk < 1 or m < 1 or nc < 1:
        raise Error("bincount2_i32: 0 <= n, 1 <= ka, kb")
    var cells = m * nc
    var cp = _ptr[DType.int64](counts_addr)
    if count == 0:
        for j in range(cells):  # small-loop(groups x classes: zero rows, the empty table)
            cp.unsafe_store(j, 0)
        return 0
    var ap = _ptr[DType.int32](codes_addr)
    var gp = _ptr[DType.int32](groups_addr)
    var has_rank = rank_addr != 0
    var rp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=rank_addr if has_rank else codes_addr)
    var tasks = host_predict_task_count_work(count, count)
    tasks = max(1, min(tasks, _GCC_TABLE_WORDS // cells))
    var chunk = host_predict_chunk(count, tasks)
    var tables = List[Int64](length=tasks * cells, fill=0)
    var bad = List[Int](length=tasks, fill=0)
    var tp = tables.unsafe_ptr()
    var bp = bad.unsafe_ptr()

    def _count(t: Int) {imm ap, imm gp, imm rp, imm has_rank, imm tp, imm bp, imm count, imm kk, imm m, imm nc,
                        imm cells, imm chunk}:
        var base = t * cells
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's rows
            var c = Int(ap.unsafe_load(i))
            var g = Int(gp.unsafe_load(i))
            if c < 0 or c >= kk or g < 0 or g >= m:
                bp[unsafe_offset=t] = 1
                return
            var r = Int(rp.unsafe_load(c)) if has_rank else c
            comptime if HOTPATH_SABOTAGE:
                r = (r + 1) % nc
            if r < 0 or r >= nc:
                continue
            tp[unsafe_offset=base + g * nc + r] += 1

    if tasks <= 1:
        _count(0)
    else:
        host_parallelize(_count, tasks)
    for t in range(tasks):  # driver-loop: over the tasks' refusal flags
        if bad[t] != 0:
            raise Error("bincount2_i32: a code is out of range")
    var merge_tasks = host_predict_task_count_work(cells, cells * tasks)
    var merge_chunk = host_predict_chunk(cells, merge_tasks)

    def _merge(u: Int) {imm cp, imm tp, imm cells, imm tasks, imm merge_chunk}:
        for j in range(u * merge_chunk, min((u + 1) * merge_chunk, cells)):  # parallel: this task's cells
            var acc = Int64(0)
            for t in range(tasks):  # small-loop(host tasks: the task tables in order)
                acc += tp[unsafe_offset=t * cells + j]
            cp.unsafe_store(j, acc)

    if merge_tasks <= 1:
        _merge(0)
    else:
        host_parallelize(_merge, merge_tasks)
    _ = tables  # the pointers above are not owners
    _ = bad
    return 0


def assign_fold_i64(idx_addr: Int, count: Int, rows: Int, f: Int32, folds_addr: Int) raises -> Int:
    """folds[idx[i]] = fold for the m int64 test indices of one split.
    Returns 0, 1 when an index is outside [0, n), 2 on an overlap."""
    if count < 0 or rows < 1:
        raise Error("assign_fold_i64: m >= 0, n >= 1")
    if count == 0:
        return 0
    var ip = _ptr[DType.int64](idx_addr)
    var fp = _ptr[DType.int32](folds_addr)
    var status = 0
    for i in range(count):
        var r = Int(ip.unsafe_load(i))
        if r < 0 or r >= rows:
            status = 1
            break
        if fp.unsafe_load(r) != -1:
            status = 2
            break
        fp.unsafe_store(r, f)
    return status


def count_fold_hits_i64(idx_addr: Int, count: Int, folds_addr: Int, rows: Int, f: Int32) raises -> Int:
    """How many of the m int64 indices sit in fold `f` of the folds array."""
    if count <= 0:
        return 0
    var ip = _ptr[DType.int64](idx_addr)
    var fp = _ptr[DType.int32](folds_addr)
    var hits = 0
    for i in range(count):
        var r = Int(ip.unsafe_load(i))
        if r >= 0 and r < rows and fp.unsafe_load(r) == f:
            hits += 1
    return hits


def mark_split_roles_f32(
    idx_addr: Int, count: Int, rows: Int, k: Int, r: Int, roles_addr: Int,
) raises -> Int:
    """roles[split * n + idx[i]] = role (1 training, 2 test). Returns 0, 1
    when an index is outside [0, n), 2 when a row already has a role."""
    if count < 0 or rows < 1 or k < 0 or (r != 1 and r != 2):
        raise Error("mark_split_roles_f32: m >= 0, n >= 1, split >= 0, role 1 or 2")
    if count == 0:
        return 0
    var ip = _ptr[DType.int64](idx_addr)
    var rp = _ptr[DType.float32](roles_addr)
    var base = k * rows
    var value = Float32(r)
    var status = 0
    for i in range(count):
        var row = Int(ip.unsafe_load(i))
        if row < 0 or row >= rows:
            status = 1
            break
        if rp.unsafe_load(base + row) != Float32(0):
            status = 2
            break
        rp.unsafe_store(base + row, value)
    return status


def scatter_rows_bytes_host(
    src_addr: Int, rows_addr: Int, count: Int, width: Int, dst_addr: Int, nd: Int,
) raises -> Int:
    """dst row rows[i] = src row i (row_bytes each); a row outside
    [0, dst_rows) raises before any write."""
    if count < 0 or width < 0 or nd < 0:
        raise Error("scatter_rows_bytes: dimensions must be non-negative")
    if count == 0 or width == 0:
        return 0
    var sp = _ptr[DType.uint8](src_addr)
    var dp = _ptr[DType.uint8](dst_addr)
    var rp = _ptr[DType.int64](rows_addr)
    var bad = False
    for i in range(count):
        var r = Int(rp.unsafe_load(i))
        if r < 0 or r >= nd:
            bad = True
            break
    if not bad:
        for i in range(count):
            var r = Int(rp.unsafe_load(i))
            for b in range(width):
                dp.unsafe_store(r * width + b, sp.unsafe_load(i * width + b))
    if bad:
        raise Error("scatter_rows_bytes: row index out of bounds")
    return 0


def uniform_init_f32(
    dst_addr: Int, count: Int, lo: Float64, hi: Float64, seed: UInt64, off: UInt64,
) raises -> Int:
    """dst[i] = float32(low + (high - low) * u_i), u_i the 53-bit uniform of
    splitmix64 at counter offset + i of the seed."""
    if count < 0:
        raise Error("uniform_init_f32: n must be non-negative")
    if count == 0:
        return 0
    var dp = _ptr[DType.float32](dst_addr)
    for i in range(count):
        var s = seed + (off + UInt64(i)) * UInt64(0x9E3779B97F4A7C15)
        var u = Float64(splitmix64_next(s) >> 11) * 1.1102230246251565e-16
        # lane fix-s1-shared: an explicit fma (Mojo's default fp-mode
        # contracts `lo + (hi - lo) * u` anyway); the device twin
        # (core/hotpath_device.mojo) is the same sf64_fma
        dp.unsafe_store(i, Float32(fma(hi - lo, u, lo)))
    return 0


def normal_init_f32(
    dst_addr: Int, count: Int, mu: Float64, sd: Float64, seed: UInt64, off: UInt64,
) raises -> Int:
    """dst[i] = float32(mean + std * z_i), Box-Muller over the splitmix64
    uniforms at counters 2c and 2c + 1, c = offset + i."""
    if count < 0:
        raise Error("normal_init_f32: n must be non-negative")
    if count == 0:
        return 0
    var dp = _ptr[DType.float32](dst_addr)
    for i in range(count):
        var c = (off + UInt64(i)) * UInt64(2)
        var s1 = seed + c * UInt64(0x9E3779B97F4A7C15)
        var s2 = seed + (c + UInt64(1)) * UInt64(0x9E3779B97F4A7C15)
        # an explicit fma (audit w96a-numerics, contraction census site _nn_graph_layer_member 12/11): the product is a
        # 53-bit integer times 2^-53, exact, so fused or not rounds the same exact difference once (bits unchanged);
        # spelled so it is no compiler's choice
        var u1 = fma(-Float64(splitmix64_next(s1) >> 11), Float64(1.1102230246251565e-16), Float64(1.0))
        var u2 = Float64(splitmix64_next(s2) >> 11) * 1.1102230246251565e-16
        var r = sqrt(-2.0 * portable_log64(u1))
        var cz = portable_cosf(Float32(6.283185307179586 * u2))
        # lane fix-s1-shared: an explicit fma, as the device twin's
        # sf64_fma (core/hotpath_device.mojo::_normal_init_kernel)
        dp.unsafe_store(i, Float32(fma(sd, r * Float64(cz), mu)))
    return 0


@always_inline
# TOMBSTONE: adam_hyper_f64 (dead native entry: no live caller; tools/identical_wave_quality.py holds x_cnn_adam_hyper_d to a NumPy reference) deleted 2026-10-26 by ce303e2d1; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/adam_hyper_f64.patch


def first_seen_i32(codes_addr: Int, rows: Int, kk: Int, enc_addr: Int, counts_addr: Int) raises -> Int:
    """Renumber int32 class codes by first appearance; returns the number of
    classes present."""
    if rows < 0 or kk < 1:
        raise Error("first_seen_i32: n >= 0, k >= 1")
    var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_addr)
    var ep = _ptr[DType.int32](enc_addr)
    var np = _ptr[DType.int64](counts_addr)
    var rank = List[Int](length=kk, fill=-1)
    var m = 0
    var bad = False
    for j in range(kk):
        np.unsafe_store(j, 0)
    for i in range(rows):
        var c = Int(cp.unsafe_load(i))
        if c < 0 or c >= kk:
            bad = True
            break
        if rank[c] < 0:
            rank[c] = m
            m += 1
        ep.unsafe_store(i, Int32(rank[c]))
        np.unsafe_store(rank[c], np.unsafe_load(rank[c]) + 1)
    if bad:
        raise Error("first_seen_i32: code out of range")
    return m


def first_seen_rank_i32(codes_addr: Int, rows: Int, kk: Int, counts_addr: Int, rank_addr: Int) raises -> Int:
    """`first_seen_i32` without the renumbered codes (lane vdf-scope-split,
    the host column of the stored-code form MH_FIRST_SEEN_RES): the k int64
    class sizes in first-seen order to `counts_addr` and, when `rank_addr`
    is not null, the k int32 words rank_of[c], the first-seen position of
    code c (a code with no row takes a position after the present ones, in
    code order, where the device column's stable sort of the first rows
    puts it). Returns the number of classes present.

    Serial by nature: a code's position depends on every row before it (the
    device column finds each code's first row in parallel and sorts them).
    The pass is `first_seen_i32`'s own, without its n-word write."""
    if rows < 0 or kk < 1:
        raise Error("first_seen_i32: n >= 0, k >= 1")
    var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_addr)
    var np = _ptr[DType.int64](counts_addr)
    var rank = List[Int](length=kk, fill=-1)
    var m = 0
    for j in range(kk):
        np.unsafe_store(j, 0)
    for i in range(rows):
        var c = Int(cp.unsafe_load(i))
        if c < 0 or c >= kk:
            raise Error("first_seen_i32: code out of range")
        if rank[c] < 0:
            rank[c] = m
            m += 1
        np.unsafe_store(rank[c], np.unsafe_load(rank[c]) + 1)
    if rank_addr != 0:
        var rp = _ptr[DType.int32](rank_addr)
        var after = m
        for c in range(kk):  # driver-loop: over classes (the absent codes' positions)
            if rank[c] < 0:
                rank[c] = after
                after += 1
            rp.unsafe_store(c, Int32(rank[c]))
    return m


@always_inline
def _floor_div_pos(a: Int, b: Int) -> Int:
    """floor(a / b) for b > 0 and any a (Python's `//`)."""
    if a >= 0:
        return a // b
    return -((-a + b - 1) // b)


def strat_alloc_i64(counts_addr: Int, kk: Int, K: Int, dst_addr: Int) raises -> Int:
    """StratifiedKFold's allocation table (sklearn _make_test_folds)."""
    if kk < 1 or K < 1:
        raise Error("strat_alloc_i64: k and n_folds must be >= 1")
    var cp = _ptr[DType.int64](counts_addr)
    var dp = _ptr[DType.int64](dst_addr)
    var s = 0
    for c in range(kk):
        var e = s + Int(cp.unsafe_load(c))
        for i in range(K):
            dp.unsafe_store(i * kk + c, Int64(_floor_div_pos(e - 1 - i, K) - _floor_div_pos(s - 1 - i, K)))
        s = e
    return 0


def np_pairwise_sum_f64(a: List[Float64], lo: Int, n: Int) -> Float64:
    """NumPy's float64 `add.reduce` over n contiguous values `a[lo : lo + n]` (numpy 2.5,
    `_core/src/umath/loops_utils.h.src` `DOUBLE_pairwise_sum`, entered with the identity 0.0 as the
    initial value: the -0.0 xfail of `_core/tests/test_ufunc.py` shows the identity is used): below 8
    values one ascending chain from -0.0; up to 128 eight running sums r[j] over the blocks of 8, combined
    ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), then the tail ascending; above 128 the halves at
    n / 2 rounded down to a multiple of 8, each summed the same way. Every square and quotient that
    scikit-learn sums along a CONTIGUOUS axis (np.std / np.mean over a row) is summed in this order; a
    sum along a strided axis (axis 0 of a C-order table) is the plain ascending chain instead."""
    if n < 8:
        var res = Float64(-0.0)
        for i in range(n):  # small-loop(numpy's chain below 8 values)
            res += a[lo + i]
        return res
    if n <= 128:
        var r0 = a[lo]
        var r1 = a[lo + 1]
        var r2 = a[lo + 2]
        var r3 = a[lo + 3]
        var r4 = a[lo + 4]
        var r5 = a[lo + 5]
        var r6 = a[lo + 6]
        var r7 = a[lo + 7]
        var i = 8
        while i < n - (n % 8):
            r0 += a[lo + i]
            r1 += a[lo + i + 1]
            r2 += a[lo + i + 2]
            r3 += a[lo + i + 3]
            r4 += a[lo + i + 4]
            r5 += a[lo + i + 5]
            r6 += a[lo + i + 6]
            r7 += a[lo + i + 7]
            i += 8
        var res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:
            res += a[lo + i]
            i += 1
        return res
    var n2 = n // 2
    n2 -= n2 % 8
    return np_pairwise_sum_f64(a, lo, n2) + np_pairwise_sum_f64(a, lo + n2, n - n2)


def _stable_order_f64(keys: List[Float64]) -> List[Int]:
    """The indices 0 .. len(keys) - 1 sorted ascending by key, ties in index
    order (a bottom-up merge sort: stable, O(m log m))."""
    var m = len(keys)
    var a = List[Int](capacity=m)
    for i in range(m):
        a.append(i)
    var b = List[Int](length=m, fill=0)
    var width = 1
    while width < m:
        var lo = 0
        while lo < m:
            var mid = min(lo + width, m)
            var hi = min(lo + 2 * width, m)
            var i = lo
            var j = mid
            var t = lo
            while i < mid and j < hi:
                if keys[a[j]] < keys[a[i]]:
                    b[t] = a[j]
                    j += 1
                else:
                    b[t] = a[i]
                    i += 1
                t += 1
            while i < mid:
                b[t] = a[i]
                i += 1
                t += 1
            while j < hi:
                b[t] = a[j]
                j += 1
                t += 1
            lo = hi
        var tmp = a.copy()
        a = b.copy()
        b = tmp^
        width *= 2
    return a^


def group_fold_assign_i32(
    counts_addr: Int, mm: Int, K: Int, pa: Int, dst_addr: Int, sizes_addr: Int,
) raises -> Int:
    """GroupKFold's fold of each of the m groups and each fold's row count
    (scikit-learn 1.9)."""
    if mm < 0 or K < 1:
        raise Error("group_fold_assign_i32: m >= 0 and n_folds >= 1")
    var cp = _ptr[DType.int64](counts_addr)
    var dp = _ptr[DType.int32](dst_addr)
    var sp = _ptr[DType.int64](sizes_addr)
    for f in range(K):
        sp.unsafe_store(f, Int64(0))
    if pa != 0:
        var pp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=pa)
        var start = 0
        for f in range(K):
            var size = mm // K + (1 if f < mm % K else 0)
            for j in range(start, start + size):
                var g = Int(pp.unsafe_load(j))
                if g < 0 or g >= mm:
                    raise Error("group_fold_assign_i32: a permuted group is out of range")
                dp.unsafe_store(g, Int32(f))
            start += size
    else:
        var keys = List[Float64](capacity=mm)
        for g in range(mm):
            keys.append(Float64(Int(cp.unsafe_load(g))))
        var asc = _stable_order_f64(keys)
        var load = List[Int](length=K, fill=0)
        for t in range(mm - 1, -1, -1):
            var g = asc[t]
            var best = 0
            for f in range(1, K):
                if load[f] < load[best]:
                    best = f
            load[best] += Int(cp.unsafe_load(g))
            dp.unsafe_store(g, Int32(best))
    for g in range(mm):
        var f = Int(dp.unsafe_load(g))
        sp.unsafe_store(f, sp.unsafe_load(f) + cp.unsafe_load(g))
    return 0


def strat_group_plan_i32(
    dist_addr: Int, pa: Int, dst_addr: Int, sizes_addr: Int, kk: Int, mm: Int, K: Int,
) raises -> Int:
    """`strat_group_assign_i32` from the group x class table (int64
    dist[g * k + c], the class columns in np.unique's sorted order: the
    caller's `msel_plan_strat_group` puts them so): the same statements in the
    same order after its row loop. Returns 1 when the largest class has fewer
    rows than n_folds, 2 when there are fewer groups than n_folds
    (scikit-learn 1.9.1 `_iter_test_indices`' two refusals, in its order)."""
    if kk < 1 or mm < 1 or K < 1:
        raise Error("strat_group_plan_i32: bad sizes")
    var tp = _ptr[DType.int64](dist_addr)
    var dp = _ptr[DType.int32](dst_addr)
    var sp = _ptr[DType.int64](sizes_addr)
    var counts = List[Int](length=kk, fill=0)
    var dist = List[Int](length=mm * kk, fill=0)
    for g in range(mm):
        for c in range(kk):
            var v = Int(tp.unsafe_load(g * kk + c))
            dist[g * kk + c] = v
            counts[c] += v
    var most = 0
    for c in range(kk):
        most = max(most, counts[c])
    if most < K:
        return 1
    if K > mm:
        return 2
    var order = List[Int](capacity=mm)
    if pa != 0:
        var pp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=pa)
        for j in range(mm):
            order.append(Int(pp.unsafe_load(j)))
    else:
        for j in range(mm):
            order.append(j)
    # IDENTICAL: pin contraction explicitly (the CPU host extension kept
    # mul/add separate while GPU-package host helpers fused them, changing
    # greedy fold choices on ordinary group distributions). The pin is
    # scikit-learn's own arithmetic: np.std squares each deviation (one
    # rounding) and then sums, so the square is `pinned_mul_f64` (never fused)
    # added to the running sum. It was an explicit fma, which picked other
    # folds than scikit-learn 1.9.1 (oracle_model_selection g20_k4, oracle-1,
    # 2026-12-05: a simulation of this plan matches scikit-learn without the
    # fma and differs with it). `_find_best_fold`'s tie is np.isclose
    # (rtol 1e-5, atol 1e-8 against the best so far), not equality.
    # The sums ALONG THE CLASS AXIS (np.std(y_counts_per_group, axis=1)'s
    # squares and np.mean(std_per_class)) are NumPy's contiguous reductions,
    # summed in its pairwise order (`np_pairwise_sum_f64`; the ascending chain
    # below 8 classes, so fewer than 8 classes keep their old words); the sums
    # along the FOLD axis (np.std(..., axis=0)) are strided: the ascending
    # chain (audit-o1, 2026-12-05). `row` holds a group's class terms and
    # `per_class` a fold's per-class std, both allocated once per call.
    # -std per group in `order`'s positions, stably sorted ascending
    var row = List[Float64](length=kk, fill=0)
    var per_class = List[Float64](length=kk, fill=0)
    var keys = List[Float64](capacity=mm)
    for j in range(mm):
        var g = order[j]
        for c in range(kk):
            row[c] = Float64(dist[g * kk + c])
        # integer counts: their sum is exact in any order
        var mu = np_pairwise_sum_f64(row, 0, kk) / Float64(kk)
        for c in range(kk):
            var dv = row[c] - mu
            row[c] = pinned_mul_f64(dv, dv)
        var ss = np_pairwise_sum_f64(row, 0, kk)
        keys.append(-sqrt(ss / Float64(kk)))
    var pos = _stable_order_f64(keys)
    var fold_dist = List[Int](length=K * kk, fill=0)
    var fold_n = List[Int](length=K, fill=0)
    var col = List[Float64](length=K, fill=0)
    for t in range(mm):
        var g = order[pos[t]]
        var best = -1
        var best_score = Float64(0)
        var best_n = 0
        for f in range(K):
            for c in range(kk):
                var mu = Float64(0)
                for j in range(K):
                    var v = fold_dist[j * kk + c] + (dist[g * kk + c] if j == f else 0)
                    col[j] = Float64(v) / Float64(counts[c])
                    mu += col[j]
                mu = mu / Float64(K)
                var ss = Float64(0)
                for j in range(K):
                    var dv = col[j] - mu
                    ss = ss + pinned_mul_f64(dv, dv)
                per_class[c] = sqrt(ss / Float64(K))
            var score = np_pairwise_sum_f64(per_class, 0, kk) / Float64(kk)
            # CONTRACTION CENSUS (lane w95-census-d, 2026-12-14; box job cpc1-0018, msel_plan_strat_group 1/0 on all
            # three libraries): the bare `1e-8 + 1e-5 * |best|` was fused by the x86-64 (+fma) build, so a near tie's
            # fold rested on the compiler; np.isclose rounds the product, then adds (NumPy does not fuse): the pinned
            # product, then the add. Bits change (a fold choice exactly at the tolerance) on every column together.
            var close = best >= 0 and abs(score - best_score) <= 1e-8 + pinned_mul_f64(1e-5, abs(best_score))
            if best < 0 or score < best_score or (close and fold_n[f] < best_n):
                best = f
                best_score = score
                best_n = fold_n[f]
        for c in range(kk):
            fold_dist[best * kk + c] += dist[g * kk + c]
            fold_n[best] += dist[g * kk + c]
        dp.unsafe_store(g, Int32(best))
    for f in range(K):
        sp.unsafe_store(f, Int64(fold_n[f]))
    return 0


def strat_fold_assign_i32(
    enc_addr: Int, rows: Int, kk: Int, K: Int, alloc_addr: Int, pa: Int, counts_addr: Int, dst_addr: Int,
) raises -> Int:
    """StratifiedKFold's test fold of every row (sklearn _make_test_folds)."""
    if rows < 1 or kk < 1 or K < 1:
        raise Error("strat_fold_assign_i32: n, k, n_folds >= 1")
    var ep = _ptr[DType.int32](enc_addr)
    var ap = _ptr[DType.int64](alloc_addr)
    var cp = _ptr[DType.int64](counts_addr)
    var dp = _ptr[DType.int32](dst_addr)
    var off = List[Int](length=kk + 1, fill=0)
    for c in range(kk):
        off[c + 1] = off[c] + Int(cp.unsafe_load(c))
    if off[kk] != rows:
        raise Error("strat_fold_assign_i32: counts do not sum to n")
    var seq = List[Int32](length=rows, fill=0)
    for c in range(kk):
        var at = off[c]
        for f in range(K):
            for _ in range(Int(ap.unsafe_load(f * kk + c))):
                if at >= off[c + 1]:
                    raise Error("strat_fold_assign_i32: alloc exceeds the class count")
                seq[at] = Int32(f)
                at += 1
    var seen = List[Int](length=kk, fill=0)
    var pp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=pa)
    for i in range(rows):
        var c = Int(ep.unsafe_load(i))
        if c < 0 or c >= kk:
            raise Error("strat_fold_assign_i32: class out of range")
        var j = seen[c]
        seen[c] = j + 1
        var src = j
        if pa != 0:
            src = Int(pp.unsafe_load(off[c] + j))
        var f = seq[off[c] + src]
        comptime if HOTPATH_SABOTAGE:
            f = Int32((Int(f) + 1) % K)
        dp.unsafe_store(i, f)
    return 0
