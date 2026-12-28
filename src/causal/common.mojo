# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The causal family's arithmetic and its fixed folds (lane nf-causal, 2026-12-01).

The effect estimates, their standard errors and every diagnostic are float64 on the host cores (econml, causalml,
DoWhy and scikit-uplift all report float64). The nuisance models are the tree's own float32 fits
(causal/nuisance.mojo). The learners' fits run on the host column; the scores, trimming, overlap, IPW, matching and
the uplift curves also run on the device column (lane cov-nf-c-gpu-causal, 2026-12-01: causal/device.mojo, from the
bodies of causal/bodies.mojo; a kernel holds float64 values as UInt64 words, core/d64_words.mojo).

PINNED ARITHMETIC. Every product that feeds a sum is `mul` (checks/numerics.mojo `identical_mul64`, never fused into
a neighbouring add); exp and log are the portable pair (`identical_exp64`, `identical_log64`); the square root is the
IEEE one (causal/bodies.mojo `sqrt_canon` on words, a negative or NaN argument gives the one NaN word). Additions
and divisions are IEEE.

THE FIXED FOLD. A sum over n terms is `fixed_sum`: chunks of CAUSAL_CHUNK terms, each folded ascending from 0.0 (the
chunks are split across the host cores), then the chunk totals folded ascending in chunk order. The chunk is a
constant, never the core count, so the rounding is one order on every machine and at every thread count. The prefix
sums of the uplift curves and of the trimming rule are `fixed_prefix`: the same chunks, each chunk's total folded
into its offset in chunk order, then each chunk scanned from its offset. The chunk bodies are causal/bodies.mojo's,
which the device column (causal/device_fold.mojo: one thread per chunk, one thread over the totals) runs too.

No module state.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_sort64 import host_sort_ids64
from checks.numerics import identical_mul64, identical_exp64, identical_log64
from core.step_words import StepWords  # a word by its place: the raw pointer is touched there alone
from core.tails64 import normal_p, TAIL_TWO_SIDED
from core.normal_dist_helpers_run import normal_inv_cdf64
from causal.bodies import FOLD_CHUNK, w64, chunk_fold, totals_fold, offsets_fold, chunk_scan

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime WP = MutPointer[Int, MutUntrackedOrigin]

#: The fold's chunk (terms per chunk). A constant: the order of every sum is a function of n alone. The one value
#: lives in causal/bodies.mojo (the device's chunk too).
comptime CAUSAL_CHUNK = FOLD_CHUNK

#: The one quiet NaN word a causal output carries (the survival family's word, core/soft_f64.mojo SF64_NAN).
comptime CAUSAL_NAN_WORD = UInt64(0x7FF8000000000000)


@always_inline
def mul(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


@always_inline
def expd(x: Float64) -> Float64:
    return identical_exp64(x)


@always_inline
def logd(x: Float64) -> Float64:
    return identical_log64(x)


@always_inline
def nan_word() -> Float64:
    return bitcast[DType.float64](CAUSAL_NAN_WORD)


@always_inline
def canon_nan(x: Float64) -> Float64:
    """x, or the one NaN word when x is NaN (the hardware's NaN of an invalid operation is not one word on every
    machine: x86-64 and arm64 differ in the sign bit)."""
    if x != x:
        return nan_word()
    return x


@always_inline
def ptr64(values: List[Float64]) -> F64P:
    """A List's storage as a float64 pointer. The List must outlive every read and write through the result."""
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def f64_at(address: Int) -> F64P:
    """The float64 words a caller or a kept block lends by address; its owner must outlive every use of the result."""
    return F64P(unsafe_from_address=address)


@always_inline
def f32_at(address: Int) -> F32P:
    return F32P(unsafe_from_address=address)


@always_inline
def ptr32(values: List[Float32]) -> F32P:
    return F32P(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def ptri(values: List[Int]) -> WP:
    return WP(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def tasks_for(units: Int, work: Int) -> Int:
    """The task count of a split of `units` independent units (each unit's answer is a function of its own inputs:
    the count moves no bit)."""
    var t = host_predict_task_count_work(units, work)
    return t if t > 1 else 1


@always_inline
def chunks_of(n: Int) -> Int:
    """The fold's chunk count over n terms (at least one)."""
    return max(1, (n + CAUSAL_CHUNK - 1) // CAUSAL_CHUNK)


def fixed_sum(p: F64P, n: Int) -> Float64:
    """THE FIXED FOLD of the n words at p (module docstring): chunk sums ascending, then the chunk totals in order."""
    if n <= 0:
        return 0.0
    var chunks = chunks_of(n)
    var parts = List[Float64](length=chunks, fill=0.0)
    var units = tasks_for(chunks, n)
    var per = host_predict_chunk(chunks, units)

    var pw = w64(Int(p))
    var partw = w64(Int(parts.unsafe_ptr()))

    def fold(unit: Int) {imm pw, imm partw, imm n, imm per, imm chunks}:
        for c in range(unit * per, min(chunks, (unit + 1) * per)):  # this task's chunks
            partw[unsafe_offset=c] = chunk_fold(pw, n, c)  # THE ONE BODY (causal/bodies.mojo), the device's too

    host_parallelize(fold, units)
    var total = bitcast[DType.float64](totals_fold(partw, chunks))
    _ = len(parts)
    return total


def fixed_prefix(p: F64P, n: Int, dst: F64P):
    """dst[i] = the sum of p[0..i] (inclusive) in the fixed chunk order (module docstring). dst may not alias p."""
    if n <= 0:
        return
    var chunks = chunks_of(n)
    var parts = List[Float64](length=chunks, fill=0.0)
    var units = tasks_for(chunks, n)
    var per = host_predict_chunk(chunks, units)

    var pw = w64(Int(p))
    var partw = w64(Int(parts.unsafe_ptr()))
    var dw_ = w64(Int(dst))

    def fold(unit: Int) {imm pw, imm partw, imm n, imm per, imm chunks}:
        for c in range(unit * per, min(chunks, (unit + 1) * per)):  # this task's chunks
            partw[unsafe_offset=c] = chunk_fold(pw, n, c)  # THE ONE BODY (causal/bodies.mojo), the device's too

    host_parallelize(fold, units)
    var offsets = List[Float64](length=chunks, fill=0.0)
    var offw = w64(Int(offsets.unsafe_ptr()))
    offsets_fold(partw, chunks, offw)

    def scan(unit: Int) {imm pw, imm offw, imm dw_, imm n, imm per, imm chunks}:
        for c in range(unit * per, min(chunks, (unit + 1) * per)):  # this task's chunks
            chunk_scan(pw, n, c, offw[unsafe_offset=c], dw_)

    host_parallelize(scan, units)
    _ = len(parts)
    _ = len(offsets)


def two_sided_p(z: Float64) -> Float64:
    """P(|N(0, 1)| > |z|) (core/tails64.mojo)."""
    return normal_p(z, TAIL_TWO_SIDED)


@fieldwise_init
struct Inference(Copyable, Movable):
    """One estimate with its normal-theory inference: the estimate, its standard error, the interval at level
    1 - alpha and the two-sided p-value of zero effect."""
    var estimate: Float64
    var stderr: Float64
    var lower: Float64
    var upper: Float64
    var pvalue: Float64


def inference(estimate: Float64, stderr: Float64, alpha: Float64) -> Inference:
    """estimate +- z_{1 - alpha / 2} stderr and the two-sided normal p-value of estimate / stderr (NaN words when
    the standard error is not a positive finite number)."""
    if not (stderr > 0.0) or stderr != stderr:
        return Inference(canon_nan(estimate), canon_nan(stderr), nan_word(), nan_word(), nan_word())
    var z = normal_inv_cdf64(1.0 - mul(0.5, alpha))
    var half = mul(z, stderr)
    return Inference(estimate, stderr, estimate - half, estimate + half, canon_nan(two_sided_p(estimate / stderr)))


def any_not_binary(p: F64P, n: Int) -> Bool:
    """Whether any of the n words is neither 0 nor 1 (the treatment refusal), one flag per task."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = ptri(flags)

    def scan(unit: Int) {imm chunk, imm n, imm p, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            var v = p[unsafe_offset=i]
            if not (v == 0.0 or v == 1.0):
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var found = False
    for u in range(units):  # small-loop(one flag per task)
        if flags[u] != 0:
            found = True
    return found


def arm_codes(t: F64P, n: Int, categories: List[Float64], dst: F64P) -> Int:
    """dst[i] = the place of t[i] among the `categories` (the first the control), split across the host cores; a row whose
    value is none of them, or -1 when there is none."""
    var units = tasks_for(n, n * len(categories))
    var chunk = host_predict_chunk(n, units)
    var strays = List[Int](length=units, fill=-1)
    var sp = ptri(strays)
    var given = StepWords[DType.float64](t)
    var codes = StepWords[DType.float64](dst)

    def scan(unit: Int) {imm chunk, imm n, imm categories, imm given, imm codes, imm sp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var value = given.load(i)
            var code = -1
            for c in range(len(categories)):  # small-loop(the treatments)
                if value == categories[c]:
                    code = c
            if code < 0:
                sp[unsafe_offset=unit] = i
                return
            codes.store(i, Float64(code))

    host_parallelize(scan, units)
    for u in range(units):  # small-loop(one row per task)
        if strays[u] >= 0:
            return strays[u]
    return -1


def arm_values(t: F64P, n: Int) -> List[Float64]:
    """The distinct values of t, ascending (econml's categories='auto'): one parallel sort, each sorted position compared with
    the one before it."""
    var order = host_sort_ids64(t, n)
    var starts = List[Float64](length=n, fill=0.0)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var given = StepWords[DType.float64](t)
    var marks = StepWords[DType.float64](ptr64(starts))

    def scan(unit: Int) {imm chunk, imm n, imm order, imm given, imm marks}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            if r == 0 or given.load(order[r - 1]) != given.load(order[r]):
                marks.store(r, 1.0)

    host_parallelize(scan, units)
    var first = rows_where(ptr64(starts), n, 1.0)
    var values = List[Float64](capacity=len(first))
    for v in range(len(first)):  # small-loop(the distinct values)
        values.append(given.load(order[first[v]]))
    _ = len(starts)
    return values^


def count_treated(t: F64P, n: Int) -> Int:
    """The number of rows with treatment 1 (an exact count: integers below 2^53 in float64)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units, fill=0)
    var cp = ptri(counts)

    def scan(unit: Int) {imm chunk, imm n, imm t, imm cp}:
        var c = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if t[unsafe_offset=i] == 1.0:
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(scan, units)
    var total = 0
    for u in range(units):  # small-loop(one count per task)
        total += counts[u]
    return total


def to_f32(src: F64P, n: Int, dst: F32P):
    """dst[i] = Float32(src[i]) (round to nearest), rows split across the host cores."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm src, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            dst[unsafe_offset=i] = Float32(src[unsafe_offset=i])

    host_parallelize(run, units)


def scale64(src: F64P, by: Float64, n: Int, dst: F64P):
    """dst[i] = src[i] by, one pinned product a word, split across the host cores."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm src, imm by, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            dst[unsafe_offset=i] = mul(src[unsafe_offset=i], by)

    host_parallelize(run, units)


def gather_rows_f32(x: F32P, d: Int, rows: List[Int], dst: F32P):
    """dst row r = x row rows[r] (d float32 words each), rows split across the host cores."""
    var m = len(rows)
    var rp = ptri(rows)
    var units = tasks_for(m, m * d)
    var chunk = host_predict_chunk(m, units)

    def run(unit: Int) {imm chunk, imm m, imm rp, imm x, imm dst, imm d}:
        for r in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            var src = rp[unsafe_offset=r] * d
            for j in range(d):  # the row's words
                dst[unsafe_offset=r * d + j] = x[unsafe_offset=src + j]

    host_parallelize(run, units)


def gather_f64(src: F64P, rows: List[Int], dst: F64P):
    """dst[r] = src[rows[r]]."""
    var m = len(rows)
    var rp = ptri(rows)
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def run(unit: Int) {imm chunk, imm m, imm rp, imm src, imm dst}:
        for r in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            dst[unsafe_offset=r] = src[unsafe_offset=rp[unsafe_offset=r]]

    host_parallelize(run, units)


def rows_where(t: F64P, n: Int, value: Float64) -> List[Int]:
    """The rows i (ascending) with t[i] == value: a count per task, the offsets in task order, then each task writes
    its own rows (a compaction; the result does not depend on the task count)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units, fill=0)
    var cp = ptri(counts)

    def count(unit: Int) {imm chunk, imm n, imm t, imm cp, imm value}:
        var c = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if t[unsafe_offset=i] == value:
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(count, units)
    var starts = List[Int](length=units, fill=0)
    var total = 0
    for u in range(units):  # small-loop(one offset per task)
        starts[u] = total
        total += counts[u]
    var rows = List[Int](length=total, fill=0)
    var rp = ptri(rows)
    var sp = ptri(starts)

    def write(unit: Int) {imm chunk, imm n, imm t, imm sp, imm rp, imm value}:
        var at = sp[unsafe_offset=unit]
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if t[unsafe_offset=i] == value:
                rp[unsafe_offset=at] = i
                at += 1

    host_parallelize(write, units)
    _ = len(counts)
    _ = len(starts)
    return rows^


def copy64(src: F64P, n: Int, dst: F64P):
    """dst[i] = src[i], rows split across the host cores."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm src, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            dst[unsafe_offset=i] = src[unsafe_offset=i]

    host_parallelize(run, units)


def any_outside_open_unit(p: F64P, n: Int) -> Bool:
    """Whether any of the n words is not strictly inside (0, 1), one flag per task."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = ptri(flags)

    def scan(unit: Int) {imm chunk, imm n, imm p, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if not (p[unsafe_offset=i] > 0.0 and p[unsafe_offset=i] < 1.0):
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var found = False
    for u in range(units):  # small-loop(one flag per task)
        if flags[u] != 0:
            found = True
    return found


def hstack_f32(a: F32P, da: Int, b: F32P, db: Int, n: Int, dst: F32P):
    """dst row i = a row i (da words) then b row i (db words), rows split across the host cores."""
    var d = da + db
    var units = tasks_for(n, n * d)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm a, imm da, imm b, imm db, imm d, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            for j in range(da):  # the row's first block
                dst[unsafe_offset=i * d + j] = a[unsafe_offset=i * da + j]
            for j in range(db):  # the row's second block
                dst[unsafe_offset=i * d + da + j] = b[unsafe_offset=i * db + j]

    host_parallelize(run, units)


def mean_of(p: F64P, n: Int) -> Float64:
    """The fixed-fold mean of n words."""
    return fixed_sum(p, n) / Float64(n)


def to_i64(values: List[Int]) -> List[Int64]:
    """The values as int64 words, split across the host cores."""
    var n = len(values)
    var words = List[Int64](length=n, fill=0)
    var vp = ptri(values)
    var wp = I64P(unsafe_from_address=Int(words.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm vp, imm wp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            wp[unsafe_offset=i] = Int64(vp[unsafe_offset=i])

    host_parallelize(run, units)
    return words^
