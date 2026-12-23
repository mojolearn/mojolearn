# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE `cluster.vq` FUNCTIONS' TYPED ENTRY (lane w780, 2026-12-23): SciPy's `scipy.cluster.vq` `whiten`, `vq`, `kmeans`
and `kmeans2` through the generic C function call (table mojolearn.vq.functions.v1, routed by
cluster/function_rows_cluster.mojo). Each runs x_cluster/vq_fn.mojo on this library's column: the CPU column's HostOps, a
GPU column's DeviceOps, chosen at compile time. No estimator is made.

  addresses 0 the observations (float32: n, or n x d), 1 the codes (float32: k, or k x d; vq), 2 k_or_guess / k given as an
            array (float64 words, row by row)
  ints      0 n, 1 d, 2 the observations' rank, 3 check_finite, 4 the codes' rows, 5 their columns, 6 their rank, 7
            k_or_guess' form (1 an array, 2 a number), 8 the array's count, 9 iter, 10 the seed, 11 its given flag, 12
            minit (vq_fn VQ_INIT_*), 13 missing (0 'warn', 1 'raise')
  floats    0 k_or_guess as a number, 1 thresh
  op 0 whiten   field result (float32, as the observations)
  op 1 vq       fields code (int32, n), dist (float32, n)
  op 2 kmeans   fields codebook (float32, k x d, or k), distortion (float64 scalar)
  op 3 kmeans2  fields centroid (as codebook), label (int32, n)
  result    the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")

CARE: once per call: the arrays read once, one run on the column, the answer minted. State: none.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_notice_text import MEMBER_NOTICE_CATEGORY_USER, MEMBER_NOTICE_CATEGORY_RUNTIME
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.fn_words import fn_given, fn_word_int
from core.hostptr import read_f32
from core.host_finite_scan import host_all_finite_list
from core.result_array import result_notices_append
from core.result_store import ResultArray, result_mint
from x_cluster.ops import ClusterOps
from x_cluster.host.host_ops import HostOps
from x_cluster.device_ops import DeviceOps
from x_cluster.vq_fn import (
    whiten_run, vq_run, vq_kmeans_run, vq_kmeans2_run, VQ_INIT_MATRIX, VQ_INIT_POINTS, VQ_INIT_PP,
)

comptime VQ_FN_ABI = "mojolearn.vq.functions.v1"
comptime VQ_FN_WHITEN = 0
comptime VQ_FN_VQ = 1
comptime VQ_FN_KMEANS = 2
comptime VQ_FN_KMEANS2 = 3
comptime VQ_FN_OPERATION_COUNT = 4
comptime VQ_FN_ADDRESSES = 4
comptime VQ_FN_INTS = 16
comptime VQ_FN_FLOATS = 4
#: The operation list a later tool reads (code, public name, the body it runs).
comptime VQ_FN_OPERATIONS = "0 whiten whiten_run;1 vq vq_run;2 kmeans vq_kmeans_run;3 kmeans2 vq_kmeans2_run"
#: SciPy's texts (scipy/cluster/vq/_vq_impl.py `_missing_warn` / `_missing_raise`, `whiten`)
comptime VQ_MISSING_TEXT = "One of the clusters is empty. Re-run kmeans with a different initialization."
comptime VQ_FLAT_TEXT = "Some columns have standard deviation zero. The values of these columns will not change."

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _f32_field(var name: String, words: List[Float32], rank: Int, rows: Int, cols: Int) -> ResultArray:
    var count = rows * (cols if rank == 2 else 1)
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for t in range(count):  # small-loop(one answer's words, one copy per call)
        dst[t] = words[t]
    return ResultArray(name^, MEMBER_F32, rank, rows, cols if rank == 2 else 0, bytes^)


def _i32_field(var name: String, words: List[Int32]) -> ResultArray:
    var bytes = List[UInt8](unsafe_uninit_length=max(len(words) * 4, 8))
    var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for t in range(len(words)):  # small-loop(one answer's words, one copy per call)
        dst[t] = words[t]
    return ResultArray(name^, MEMBER_I32, 1, len(words), 0, bytes^)


def _f64_scalar(var name: String, value: Float64) -> ResultArray:
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    _F64P(unsafe_from_address=Int(bytes.unsafe_ptr()))[] = value
    return ResultArray(name^, MEMBER_F64, 0, 1, 0, bytes^)


def _finite(words: List[Float32], q: _IntP) raises:
    """NumPy's asarray_chkfinite, when the caller left check_finite on."""
    if q[3] != 0 and not host_all_finite_list(words):
        raise Error("ValueError: array must not contain infs or NaNs")


def _given_codes(a: _IntP, q: _IntP) raises -> List[Float32]:
    """The codes given as k_or_guess (kmeans) or k (kmeans2), row by row."""
    var count = q[8]
    var src = _F64P(unsafe_from_address=a[2])
    var codes = List[Float32](capacity=max(count, 1))
    for t in range(count):  # small-loop(k x d words, once per call)
        codes.append(Float32(src[t]))
    return codes^


def _seed(q: _IntP) -> UInt64:
    """The seed of the draws; None is the seed 0 (AGENTS.md "Defaults are deterministic")."""
    return UInt64(fn_word_int(q, 10)) if fn_given(q, 11) else UInt64(0)


def _kmeans[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, f: _F64P, x: List[Float32], n: Int, d: Int, mut fields: List[ResultArray]
) raises:
    var starts = q[9]
    if starts < 1:
        raise Error("ValueError: iter must be at least 1, got " + String(starts))
    var number = f[0]
    var guess = List[Float32]()
    if fn_word_int(q, 7) == 1:
        guess = _given_codes(a, q)
        _finite(guess, q)
        if len(guess) == 0:
            raise Error("ValueError: Asked for 0 clusters. Initial book was []")
        if len(guess) == 1:  # SciPy: an array of one value is the count
            number = Float64(guess[0])
            guess = List[Float32]()
    var k: Int
    if len(guess) > 0:
        if len(guess) % d != 0:
            raise Error("ValueError: mojolearn kmeans: k_or_guess has " + String(len(guess)) + " values, which are not "
                        + "rows of the " + String(d) + " features of obs")
        k = len(guess) // d
    else:
        if number != number or not (number > -9.0e15 and number < 9.0e15) or Float64(Int(number)) != number:
            raise Error("ValueError: If k_or_guess is a scalar, it must be an integer.")
        k = Int(number)
        if k < 1:
            raise Error("ValueError: Asked for " + String(k) + " clusters.")
        if k > n:
            raise Error("ValueError: Cannot take a larger sample than population when 'replace=False'")
    var got = vq_kmeans_run(ops, x, n, d, guess, k, starts, f[1], _seed(q))
    fields.append(_f32_field(String("codebook"), got.book, q[2], got.k, d))
    fields.append(_f64_scalar(String("distortion"), got.distortion))


def _kmeans2[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, f: _F64P, x: List[Float32], n: Int, d: Int, mut fields: List[ResultArray]
) raises:
    var steps = q[9]
    if steps < 1:
        raise Error("ValueError: Invalid iter (" + String(steps) + "), must be a positive integer.")
    var minit = q[12]
    var number = f[0]
    var guess = List[Float32]()
    if fn_word_int(q, 7) == 1:
        guess = _given_codes(a, q)
        _finite(guess, q)
        if len(guess) == 0:
            raise Error("ValueError: Empty input is not supported.")
        if len(guess) == 1 and minit != VQ_INIT_MATRIX:  # SciPy: an array of one value is the count
            number = Float64(guess[0])
            guess = List[Float32]()
    elif minit == VQ_INIT_MATRIX:
        raise Error("ValueError: k array doesn't match data rank")
    var notices = List[String]()
    var categories = List[Int]()
    var k: Int
    if len(guess) > 0:
        minit = VQ_INIT_MATRIX
        if len(guess) % d != 0:
            raise Error("ValueError: k array doesn't match data dimension")
        k = len(guess) // d
    else:
        var whole = number == number and number > -9.0e15 and number < 9.0e15
        k = Int(number) if whole else 0
        if k < 1:
            raise Error("ValueError: Cannot ask kmeans2 for " + String(k) + " clusters (k was " + String(number) + ")")
        if Float64(k) != number:
            notices.append(String("k was not an integer, was converted."))
            categories.append(MEMBER_NOTICE_CATEGORY_USER)
        if k > n and (minit == VQ_INIT_POINTS or minit == VQ_INIT_PP):
            raise Error("ValueError: Cannot take a larger sample than population when 'replace=False'")
    var got = vq_kmeans2_run(ops, x, n, d, guess, k, steps, minit, _seed(q), q[13] != 0,
                             String("RuntimeError: ") + VQ_MISSING_TEXT)
    fields.append(_f32_field(String("centroid"), got.book, q[2], k, d))
    fields.append(_i32_field(String("label"), got.label))
    if got.missing > 0:
        notices.append(String(VQ_MISSING_TEXT))
        categories.append(MEMBER_NOTICE_CATEGORY_USER)
    result_notices_append(fields, notices, categories)


def _run[O: ClusterOps](mut ops: O, operation: Int, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """One operation on this column's ops."""
    var n = q[0]
    var d = q[1] if q[2] == 2 else 1
    var x = read_f32(a[0], n * d)
    if n * d == 0:
        raise Error("ValueError: Empty input is not supported.")
    _finite(x, q)
    if operation == VQ_FN_WHITEN:
        var flat = False
        fields.append(_f32_field(String("result"), whiten_run(ops, x, n, d, flat), q[2], n, d))
        if flat and q[3] != 0:
            var texts: List[String] = [String(VQ_FLAT_TEXT)]
            var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_RUNTIME]
            result_notices_append(fields, texts, kinds)
    elif operation == VQ_FN_VQ:
        if q[6] != q[2]:
            raise Error("ValueError: Observation and code_book should have the same rank")
        var k = q[4]
        if (q[5] if q[6] == 2 else 1) != d:
            raise Error("ValueError: mojolearn vq: code_book has " + String(q[5]) + " features and obs has " + String(d))
        if k < 1:
            raise Error("ValueError: mojolearn vq: code_book has no code")
        var book = read_f32(a[1], k * d)
        _finite(book, q)
        var got = vq_run(ops, x, n, d, book, k)
        fields.append(_i32_field(String("code"), got.code))
        fields.append(_f32_field(String("dist"), got.dist, 1, n, 0))
    elif operation == VQ_FN_KMEANS:
        _kmeans(ops, a, q, f, x, n, d, fields)
    else:
        _kmeans2(ops, a, q, f, x, n, d, fields)


def vq_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != VQ_FN_ADDRESSES or np != VQ_FN_INTS or nf != VQ_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: cluster.vq function entry: the request layout differs")
        if operation < 0 or operation >= VQ_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown cluster.vq function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var fields = List[ResultArray]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var ops = HostOps()
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        else:
            var ops = DeviceOps()
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
