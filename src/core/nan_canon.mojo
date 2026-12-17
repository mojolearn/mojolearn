# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE NaN WORD FOR EVERY COLUMN, written where a float32 result leaves the
device (or, on the CPU column, where the host kernel has finished the
caller's array): lane fx-nan-canon, 2026-11-19.

WHY. IEEE 754 says WHEN an operation returns a NaN (inf - inf, 0 * inf,
0 / 0, sqrt of a negative) and leaves the word to the implementation.
Measured (checks/ieee_arith_check.mojo, IDENTITY_PATHS row 39): NVIDIA
0x7fffffff, Apple and an ARM host 0x7fc00000, AMD and an x86 host
0xffc00000. So an `identical` result that holds a computed NaN was not the
same bits on the three vendors, and neither was the hash of the returned
bytes. A GEMM reaches one from finite inputs: two products overflow to
+inf and -inf and the fold adds them
(gemm/checks/gemm_rtf_boundary_check.mojo, the +-FLT_MAX draw at k = 300).

WHAT (the experiment MOJOLEARN_IDENTITY_FAST_NAN_CANON; DEFAULT ON since
2026-11-20, row `identity-nan-canon` of
bench/results/paper_compare/owed-pre0867.json; see NAN_CANON_ON below):
every NaN word of a downloaded float32 result becomes NAN_CANON_BITS, the
quiet NaN with a clear sign and an empty payload (the word
`metrics/checks/pinned_sum.mojo` `canonicalize_nan` already writes for the
metric scalars). No other word moves: an infinity, a signed zero, a
subnormal and every finite value keep their bits, because the test is an
integer compare on the word and the only store is the constant.

WHERE, AND WHY NOT IN THE KERNEL. The pass runs on the host over the
caller's pages right after the copy that filled them: one read of words
the copy has just written, and a store only where a NaN is. A select per
cell inside the GEMM leaf loop would sit on the hot path of every cell of
every launch on every vendor for a word that almost no result contains.
Nothing is added on the device.

NOT EVERY float32 BUFFER HOLDS FLOATS. `x_prep/device.mojo` moves int32
words (the LabelBinarizer output, the count cells) through float32 device
buffers and `core/staged_download.mojo` `download_f32_into`; the int32 word
-1 is 0xffffffff, which reads as a NaN. So the transport itself does NOT
canonicalize: a door whose buffer holds float32 results asks for it
(`download_f32_into_canon`, or `nan_canon_f32` after its own copy), and a
door that moves words keeps the plain copy.

Outside `identical` every entry here compiles to nothing at its call sites
(`comptime if NAN_CANON_ON`).
"""
from std.memory import bitcast

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

#: The one NaN word: quiet bit set, sign clear, payload empty. Equal to
#: `metrics/checks/pinned_sum.mojo` CANONICAL_NAN_BITS and to the constant
#: IDENTITY_PATHS Clause B names.
comptime NAN_CANON_BITS: UInt32 = 0x7FC00000

#: The switch. `identical` only: `fast` promises no bits. DEFAULT ON since 2026-11-20.
# This is a cross-vendor identity fix, not a speed arm: a computed NaN was three different words on the three
# vendors. Its cost, A/B round 3, 2026-11-20 (lane fx-verdicts5; NVIDIA L40S host 2ef132a6de04, wheel 28a780604c and
# its B set, base and arm back to back in one pod job, tag nvc-ab-20261120T063324Z-c630ad; one scored run per arm;
# digests and quality equal on both cells, which hold no NaN). Base -> arm ms: neural/gemm 73.55 -> 67.42 (0.917;
# the row's other base in the job is 61.74, so the row's own spread is 19 %: no cost readable), transformer-decode
# 1,086.0 -> 1,095.6 (1.009; the row's three bases in the job are 1,086.0 to 1,086.8 and an arm that does not touch
# it reads 1,089.4, so +0.9 % is above the row's base spread: a cost of at most 9.6 ms a call, one reading). DEFAULT
# as the identity fix it is: no cost on the GEMM row, under 1 % on the decode row. (The decode row's answer is token
# ids, an integer output: the publishing pass below reads none of it, one dtype compare.) BITS CHANGE on every column
# together, only in results that hold a NaN: NVIDIA 0x7fffffff, AMD and x86 host 0xffc00000 -> 0x7fc00000.
# TOMBSTONE: MOJOLEARN_IDENTITY_FAST_NAN_CANON_OFF (old path beside the 2026-11-20 default, EXP:4733 KEPT; kept until
# the release's one verification recorded the columns, which 0.9.1 did) deleted 2026-12-03 by lane/purge-classical;
# code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDENTITY_FAST_NAN_CANON_OFF.purge-classical.patch; record in docs/TOMBSTONES.md.
# The doors lane fx-nan-canon listed as still returning the vendor's word are covered by THE PUBLISHING PASS below
# (2026-12-17), never door by door: the dequantize and widening functions of gemm/host/linalg_native.mojo, qr /
# svdvals / eigen and the cross-entropy gradient are FUNCTION outputs (core/function_call.mojo: the caller's dst
# written by the entry, a converted dst, an in-place array, a RESULT field); the estimator outputs that leave through
# a raw `enqueue_copy(dst_ptr=...)` or a private download (kernel_methods, mixture, gaussian_process, cholesky,
# x_cnn, x_ann distances, resample statistics, embedding) are MEMBER outputs (core/member_host_door.mojo `_apply`:
# `member_publish_view` or the published conversion) or RESULT fields (core/result_store.mojo `result_mint`); state
# exports (byte-LM state and gradients) reach a caller as fitted attributes (core/member_schema_run.mojo) or saved
# bytes (core/native_archive_write.mojo `prepare`, core/member_meta_archive.mojo `_save_view`). The passes some
# writers already run over their own download (gemm/host_transport.mojo `_down_canon`, gemm/host/linalg_native.mojo,
# sequence/mlp_fit.mojo, sequence/cnn_classifier_program.mojo, sequence/seq_tensor.mojo) leave the words the
# publishing pass then only reads.
comptime NAN_CANON_ON = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


@always_inline
def nan_canon_span_f32(p: MutPointer[Float32, MutUntrackedOrigin], n: Int) -> Int:
    """Every NaN word of `p[0:n]` replaced by NAN_CANON_BITS; returns how
    many words were NaN. Eight lanes at a time, an integer test on the bits
    (`SIMD.ne(x, x)` reads False on a NaN lane: core/host_simd_identical.mojo
    `isnan_v`), and the scalar walk only over a vector that holds one. A
    span with no NaN is read and never written. Runs on the calling thread:
    `nan_canon_f32` is the split."""
    comptime W = 8
    var absmask = SIMD[DType.uint32, W](0x7FFFFFFF)
    var inf = SIMD[DType.uint32, W](0x7F800000)
    var canon = bitcast[DType.float32](NAN_CANON_BITS)
    var hits = 0
    var i = 0
    var body = n - n % W
    while i < body:
        var bits = bitcast[DType.uint32, W](p.unsafe_load[width=W](i)) & absmask
        if bits.gt(inf).reduce_or():
            for j in range(W):  # driver-loop: over the 8 lanes of the one vector that holds a NaN
                if (bitcast[DType.uint32](p.unsafe_load(i + j)) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
                    p.unsafe_store(i + j, canon)
                    hits += 1
        i += W
    while i < n:
        if (bitcast[DType.uint32](p.unsafe_load(i)) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
            p.unsafe_store(i, canon)
            hits += 1
        i += 1
    return hits


def nan_canon_f32(p: MutPointer[Float32, MutUntrackedOrigin], n: Int) -> Int:
    """`nan_canon_span_f32` over `p[0:n]`, split into contiguous spans
    across the host's cores above the grain floor (the split of
    core/staged_download.mojo `_copy_out`). Each word is a function of
    itself alone, so the result does not depend on the split. Returns the
    number of NaN words found (summed over the spans). The caller owns
    `p[0:n]` and keeps it alive for the call."""
    # parallel: independent float32 words over contiguous spans across the host's cores
    if n <= 0:
        return 0
    var tasks = host_predict_task_count_work(n, n)
    if tasks <= 1:
        return nan_canon_span_f32(p, n)
    # 1024 floats = one 4 KiB page: whole pages per span
    var span = ((host_predict_chunk(n, tasks) + 1023) // 1024) * 1024
    var base = Int(p)
    var found = List[Int](length=tasks, fill=0)
    var found_ptr = rebind[MutPointer[Int, MutUntrackedOrigin]](found.unsafe_ptr())

    def _span(t: Int) {imm base, imm n, imm span, imm found_ptr}:
        var lo = t * span
        if lo >= n:
            return
        var hi = min(lo + span, n)
        var at = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=base + lo * 4)
        found_ptr.unsafe_store(t, nan_canon_span_f32(at, hi - lo))

    host_parallelize(_span, tasks)
    var hits = 0
    for t in range(tasks):  # driver-loop: over the tasks' counts (at most one per core)
        hits += found[t]
    _ = found^
    return hits


# ---- THE PUBLISHING PASS: every float dtype a caller receives (2026-12-17)
#
# WHERE. Every float value a caller receives from the core leaves through one of these, in `identical` only:
#   - a member operation's output (predict, transform, ... : the caller's dst and second dst, `*value`):
#     core/member_host_door.mojo `_apply`, after the member wrote them;
#   - a function's outputs (the caller's dsts, the `values` scalars): core/function_call.mojo, after the entry;
#   - a RESULT's fields (every kept output, entry-minted or not, read by mojolearn_result_get / _read / DLPack /
#     Arrow / the result digest): core/result_store.mojo `result_mint`, once, before any reader sees them;
#   - a fitted attribute read out: core/member_schema_run.mojo, after its copy;
#   - a conversion into the caller's dtype or layout (core/member_convert.mojo `member_convert_published`): the
#     rule is applied in the same pass as the copy, element by element.
# Integer, bool, text and the state-handle dtypes pay one dtype compare (`nan_canon_dtype`) and are never read.
#
# THE WORDS. float32 0x7FC00000, float64 0x7FF8000000000000, float16 0x7E00, bfloat16 0x7FC0: the quiet NaN with a
# clear sign and an empty payload; complex64 / complex128 are their float32 / float64 halves. Only a NaN word is
# written (an integer compare on the bits finds it): an infinity, a signed zero, a subnormal and every finite value
# keep their bits, so a result with no NaN is read and never written.
#
# COST. One read of the published words over the host's cores (8 x float32, 4 x float64, 16 x 16-bit words a
# vector), a store only where a NaN is, at the point the words were just written (hot in cache for every output
# that fits it). Where the core already copies the words (a conversion), the test is folded into that copy and no
# pass is added. `fast` compiles none of it (NAN_CANON_ON).

#: the one float64 NaN word (quiet, sign clear, payload empty)
comptime NAN_CANON_BITS64: UInt64 = 0x7FF8000000000000
#: the one float16 NaN word
comptime NAN_CANON_BITS_F16: UInt16 = 0x7E00
#: the one bfloat16 NaN word (the high half of NAN_CANON_BITS)
comptime NAN_CANON_BITS_BF16: UInt16 = 0x7FC0

# the member ABI's dtype words of the float dtypes (core/member_dtypes.mojo, written here so this leaf imports none
# of the ABI; checked against it by checks/native_tests/publish_nan_words.mojo)
comptime _F32 = 0
comptime _F64 = 1
comptime _F16 = 6
comptime _BF16 = 7
comptime _C64 = 11
comptime _C128 = 12


@always_inline
def nan_canon_dtype(dtype: Int) -> Bool:
    """Whether elements of member dtype word `dtype` (its dtype part) are floats the publishing pass reads: float32,
    float64, float16, bfloat16, complex64, complex128. One compare chain; every other dtype reads nothing."""
    var d = dtype & 255
    return d == _F32 or d == _F64 or d == _F16 or d == _BF16 or d == _C64 or d == _C128


@always_inline
def nan_canon_value_f64(x: Float64) -> Float64:
    """One float64 value: a NaN becomes the one float64 NaN word, anything else keeps its bits. In `fast` the value
    as it is."""
    comptime if NAN_CANON_ON:
        if x != x:
            return bitcast[DType.float64](NAN_CANON_BITS64)
    return x


@always_inline
def nan_canon_value_f32(x: Float32) -> Float32:
    """One float32 value (nan_canon_value_f64's rule, NAN_CANON_BITS)."""
    comptime if NAN_CANON_ON:
        if x != x:
            return bitcast[DType.float32](NAN_CANON_BITS)
    return x


@always_inline
def _canon_span_words[U: DType, W: Int](address: Int, n: Int, absmask: Scalar[U], inf: Scalar[U],
                                        canon: Scalar[U]) -> Int:
    """`n` words of integer type U at `address`: each whose bits under `absmask` exceed `inf` (a NaN of that float
    format) becomes `canon`. W words a vector; the scalar walk only over a vector that holds one. Returns the count."""
    var q = MutPointer[Scalar[U], MutUntrackedOrigin](unsafe_from_address=address)
    var vm = SIMD[U, W](absmask)
    var vi = SIMD[U, W](inf)
    var hits = 0
    var i = 0
    var body = n - n % W
    while i < body:
        var bits = q.unsafe_load[width=W](i) & vm
        if bits.gt(vi).reduce_or():
            for j in range(W):  # driver-loop: over the W lanes of the one vector that holds a NaN
                if (q.unsafe_load(i + j) & absmask) > inf:
                    q.unsafe_store(i + j, canon)
                    hits += 1
        i += W
    while i < n:
        if (q.unsafe_load(i) & absmask) > inf:
            q.unsafe_store(i, canon)
            hits += 1
        i += 1
    return hits


@always_inline
def _canon_span_of(address: Int, kind: Int, n: Int) -> Int:
    """`n` WORDS of float format `kind` (_F32, _F64, _F16, _BF16; a complex is passed as its halves) at `address`."""
    if kind == _F32:
        return _canon_span_words[DType.uint32, 8](address, n, UInt32(0x7FFFFFFF), UInt32(0x7F800000), NAN_CANON_BITS)
    if kind == _F64:
        return _canon_span_words[DType.uint64, 4](address, n, UInt64(0x7FFFFFFFFFFFFFFF), UInt64(0x7FF0000000000000),
                                                  NAN_CANON_BITS64)
    if kind == _F16:
        return _canon_span_words[DType.uint16, 16](address, n, UInt16(0x7FFF), UInt16(0x7C00), NAN_CANON_BITS_F16)
    return _canon_span_words[DType.uint16, 16](address, n, UInt16(0x7FFF), UInt16(0x7F80), NAN_CANON_BITS_BF16)


@always_inline
def _word_kind(dtype: Int) -> Tuple[Int, Int, Int]:
    """(word format, words an element, bytes a word) of member dtype `dtype` (its dtype part); format -1 for a dtype
    the pass does not read."""
    var d = dtype & 255
    if d == _F32:
        return (_F32, 1, 4)
    if d == _F64:
        return (_F64, 1, 8)
    if d == _C64:
        return (_F32, 2, 4)
    if d == _C128:
        return (_F64, 2, 8)
    if d == _F16:
        return (_F16, 1, 2)
    if d == _BF16:
        return (_BF16, 1, 2)
    return (-1, 0, 0)


def nan_canon_words(address: Int, dtype: Int, count: Int) -> Int:
    """THE PUBLISHING PASS (module section above) over `count` contiguous ELEMENTS of member dtype `dtype` at
    `address` (host memory the caller of this function keeps alive): every NaN word becomes its format's one word.
    Returns the number of NaN words found. A dtype that is not a float, a NULL address, no element, or a `fast`
    build: nothing read, 0. Split into contiguous spans of whole 4 KiB pages across the host's cores above the
    grain floor (each word is a function of itself alone: the split moves no bit)."""
    # parallel: independent words over contiguous page spans across the host's cores
    comptime if not NAN_CANON_ON:
        return 0
    if address == 0 or count <= 0:
        return 0
    var kind = _word_kind(dtype)
    if kind[0] < 0:
        return 0
    var words = count * kind[1]
    var bytes = kind[2]
    var tasks = host_predict_task_count_work(words, words)
    if tasks <= 1:
        return _canon_span_of(address, kind[0], words)
    var per_page = 4096 // bytes
    var span = ((host_predict_chunk(words, tasks) + per_page - 1) // per_page) * per_page
    var found = List[Int](length=tasks, fill=0)
    var found_ptr = rebind[MutPointer[Int, MutUntrackedOrigin]](found.unsafe_ptr())
    var format = kind[0]

    def _span(t: Int) {imm address, imm words, imm span, imm bytes, imm format, imm found_ptr}:
        var lo = t * span
        if lo >= words:
            return
        var hi = min(lo + span, words)
        found_ptr.unsafe_store(t, _canon_span_of(address + lo * bytes, format, hi - lo))

    host_parallelize(_span, tasks)
    var hits = 0
    for t in range(tasks):  # driver-loop: over the tasks' counts (at most one per core)
        hits += found[t]
    _ = found^
    return hits


def nan_canon_rows(address: Int, dtype: Int, rows: Int, cols: Int, stride: Int) -> Int:
    """The publishing pass over a row-major view: `rows` rows of `cols` elements, row r at `address + r * stride`
    elements (a member output view's stride; `cols` 0 is a vector of `rows` elements). A dense view is
    `nan_canon_words` over rows * cols; a strided one splits its rows across the host's cores and passes each row
    (the gaps between rows are the caller's and are never read)."""
    # parallel: independent rows across the host's cores
    comptime if not NAN_CANON_ON:
        return 0
    var width = max(cols, 1)
    if address == 0 or rows <= 0:
        return 0
    if stride == width or rows == 1:
        return nan_canon_words(address, dtype, rows * width)
    var kind = _word_kind(dtype)
    if kind[0] < 0:
        return 0
    var item = kind[1] * kind[2]
    var tasks = host_predict_task_count_work(rows, rows * width)
    var chunk = host_predict_chunk(rows, tasks)
    var found = List[Int](length=max(tasks, 1), fill=0)
    var found_ptr = rebind[MutPointer[Int, MutUntrackedOrigin]](found.unsafe_ptr())
    var format = kind[0]
    var per = kind[1]

    def _rows(t: Int) {imm address, imm rows, imm width, imm stride, imm item, imm format, imm per, imm chunk,
                       imm found_ptr}:
        var hits = 0
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # driver-loop: over this task's rows
            hits += _canon_span_of(address + r * stride * item, format, width * per)
        found_ptr.unsafe_store(t, hits)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    var hits = 0
    for t in range(len(found)):  # driver-loop: over the tasks' counts (at most one per core)
        hits += found[t]
    _ = found^
    return hits


def nan_canon_words_serial(address: Int, dtype: Int, count: Int) -> Int:
    """`nan_canon_words` on the calling thread (for a caller that is itself one task of a split: a digest chunk, a
    saved block's rows): the same rule over `count` contiguous elements. `fast`: nothing, 0."""
    comptime if not NAN_CANON_ON:
        return 0
    if address == 0 or count <= 0:
        return 0
    var kind = _word_kind(dtype)
    if kind[0] < 0:
        return 0
    return _canon_span_of(address, kind[0], count * kind[1])


@always_inline
def _any_span_words[U: DType, W: Int](address: Int, n: Int, absmask: Scalar[U], inf: Scalar[U]) -> Bool:
    """Whether any of `n` words of integer type U at `address` is a NaN of that format (read only)."""
    var q = MutPointer[Scalar[U], MutUntrackedOrigin](unsafe_from_address=address)
    var vm = SIMD[U, W](absmask)
    var vi = SIMD[U, W](inf)
    var i = 0
    var body = n - n % W
    while i < body:
        if (q.unsafe_load[width=W](i) & vm).gt(vi).reduce_or():
            return True
        i += W
    while i < n:
        if (q.unsafe_load(i) & absmask) > inf:
            return True
        i += 1
    return False


def nan_words_any(address: Int, dtype: Int, count: Int) -> Bool:
    """Whether `count` contiguous elements of member dtype `dtype` at `address` hold a NaN word of any payload
    (read only, on the calling thread): a writer that must not modify the words it was lent (a saved model's view of
    a fitted state, a digest chunk) copies them only when this answers True. False for a non-float dtype and in
    `fast`."""
    comptime if not NAN_CANON_ON:
        return False
    if address == 0 or count <= 0:
        return False
    var kind = _word_kind(dtype)
    var n = count * kind[1]
    if kind[0] == _F32:
        return _any_span_words[DType.uint32, 8](address, n, UInt32(0x7FFFFFFF), UInt32(0x7F800000))
    if kind[0] == _F64:
        return _any_span_words[DType.uint64, 4](address, n, UInt64(0x7FFFFFFFFFFFFFFF), UInt64(0x7FF0000000000000))
    if kind[0] == _F16:
        return _any_span_words[DType.uint16, 16](address, n, UInt16(0x7FFF), UInt16(0x7C00))
    if kind[0] == _BF16:
        return _any_span_words[DType.uint16, 16](address, n, UInt16(0x7FFF), UInt16(0x7F80))
    return False


def nan_canon_npy_dtype(descr: String) -> Int:
    """The member dtype word of a saved array's numpy `descr` that the publishing pass reads ('<f4', '<f8', '<f2',
    '<c8', '<c16'), -1 for any other (integers, bools, texts, big-endian words the writer never makes)."""
    if descr == "<f4":
        return _F32
    if descr == "<f8":
        return _F64
    if descr == "<f2":
        return _F16
    if descr == "<c8":
        return _C64
    if descr == "<c16":
        return _C128
    if descr == "bf16":
        return _BF16  # core/member_digest.mojo `_dtype_word`: a bfloat16 fitted value's word
    return -1


@always_inline
def nan_f64() -> Float64:
    """The one float64 NaN word as a value (0x7FF8000000000000), a bitcast constant: the NaN a result field, a
    missing value or a sentinel is written with. Never `0.0 / 0.0`: a division the compiler does not fold runs on the
    hardware (x86-64 writes 0xFFF8000000000000)."""
    return bitcast[DType.float64](NAN_CANON_BITS64)


@always_inline
def nan_f32() -> Float32:
    """The one float32 NaN word as a value (0x7FC00000), a bitcast constant (`nan_f64`'s rule)."""
    return bitcast[DType.float32](NAN_CANON_BITS)
