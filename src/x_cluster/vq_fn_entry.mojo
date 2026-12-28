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
            minit (vq_fn VQ_INIT_*), 13 missing (0 'warn', 1 'raise'), 14 the observations' dtype word, 15 the codes': with
            core/device_write.mojo's device bit the array is read where it lies on the device, and the call's array
            answers stay there (lane w913b)
  floats    0 k_or_guess as a number, 1 thresh
  op 0 whiten   field result (float32, as the observations)
  op 1 vq       fields code (int32, n), dist (float32, n)
  op 2 kmeans   fields codebook (float32, k x d, or k), distortion (float64 scalar)
  op 3 kmeans2  fields centroid (as codebook), label (int32, n)
  result    the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")

CARE: once per call: the arrays one slot each, one run on the column, the answer minted. State: none.
"""
from core.device_write import on_device
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER, MEMBER_NOTICE_CATEGORY_RUNTIME
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.fn_words import fn_given, fn_word_int
from core.host_finite_scan import host_all_finite_list
from core.result_array import result_notices_append
from core.result_store import ResultArray, result_mint
from core.result_words import result_words
from core.fn_entry_kit import fn_numbers
from x_cluster.ops import ClusterOps
from x_cluster.host.host_ops import HostOps
from x_cluster.device_ops import DeviceOps, x_cluster_fn_ctx
from x_cluster.lent_slots import ClusterAnswers, words_finite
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


def _finite(address: Int, count: Int, there: Bool, q: _IntP) raises:
    """NumPy's asarray_chkfinite, when the caller left check_finite on."""
    if q[unsafe_offset=3] != 0 and not words_finite(address, count, there):
        raise Error("ValueError: array must not contain infs or NaNs")


def _finite_codes(codes: List[Float32], q: _IntP) raises:
    """The same rule of the codes given as k_or_guess or k."""
    if q[unsafe_offset=3] != 0 and not host_all_finite_list(codes):
        raise Error("ValueError: array must not contain infs or NaNs")


def _rows_shape(q: _IntP, rows: Int, d: Int) -> List[Int]:
    """The shape of `rows` rows in the observations' rank."""
    var shape: List[Int] = [rows]
    if q[unsafe_offset=2] == 2:
        shape.append(d)
    return shape^


def _given_codes(a: _IntP, q: _IntP) raises -> List[Float32]:
    """The codes given as k_or_guess (kmeans) or k (kmeans2), row by row."""
    var given = fn_numbers(a[unsafe_offset=2], q[unsafe_offset=8])
    var codes = List[Float32](capacity=max(len(given), 1))
    for t in range(len(given)):  # small-loop(k x d words, once per call)
        codes.append(Float32(given[t]))
    return codes^


def _seed(q: _IntP) -> UInt64:
    """The seed of the draws; None is the seed 0 (AGENTS.md "Defaults are deterministic")."""
    return UInt64(fn_word_int(q, 10)) if fn_given(q, 11) else UInt64(0)


def _kmeans[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, f: _F64P, xs: Int, n: Int, d: Int, there: Bool, mut fields: List[ResultArray]
) raises:
    var starts = q[unsafe_offset=9]
    if starts < 1:
        raise Error("ValueError: iter must be at least 1, got " + String(starts))
    var number = f[unsafe_offset=0]
    var guess = List[Float32]()
    if fn_word_int(q, 7) == 1:
        guess = _given_codes(a, q)
        _finite_codes(guess, q)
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
    var got = vq_kmeans_run(ops, xs, n, d, guess, k, starts, f[unsafe_offset=1], _seed(q))
    var answers = ClusterAnswers(there)
    answers.floats(ops, String("codebook"), got.book, _rows_shape(q, got.k, d), fields)
    answers.done(ops, fields)
    var left: List[Float64] = [got.distortion]
    fields.append(result_words(String("distortion"), left, 0))


def _kmeans2[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, f: _F64P, xs: Int, n: Int, d: Int, there: Bool, mut fields: List[ResultArray]
) raises:
    var steps = q[unsafe_offset=9]
    if steps < 1:
        raise Error("ValueError: Invalid iter (" + String(steps) + "), must be a positive integer.")
    var minit = q[unsafe_offset=12]
    var number = f[unsafe_offset=0]
    var guess = List[Float32]()
    if fn_word_int(q, 7) == 1:
        guess = _given_codes(a, q)
        _finite_codes(guess, q)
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
    var got = vq_kmeans2_run(ops, xs, n, d, guess, k, steps, minit, _seed(q), q[unsafe_offset=13] != 0,
                             String("RuntimeError: ") + VQ_MISSING_TEXT)
    var answers = ClusterAnswers(there)
    answers.floats(ops, String("centroid"), got.book, _rows_shape(q, k, d), fields)
    answers.ints(ops, String("label"), got.label, n, fields)
    answers.done(ops, fields)
    if got.missing > 0:
        notices.append(String(VQ_MISSING_TEXT))
        categories.append(MEMBER_NOTICE_CATEGORY_USER)
    result_notices_append(fields, notices, categories)


def _run[O: ClusterOps](mut ops: O, operation: Int, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """One operation on this column's ops."""
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1] if q[unsafe_offset=2] == 2 else 1
    var there = on_device(q[unsafe_offset=14])
    if n * d == 0:
        raise Error("ValueError: Empty input is not supported.")
    _finite(a[unsafe_offset=0], n * d, there, q)
    if operation == VQ_FN_WHITEN:
        var flat = False
        var xs = ops.lend(a[unsafe_offset=0], n * d, there)
        var scaled = whiten_run(ops, xs, n, d, flat)
        var answers = ClusterAnswers(there)
        answers.floats(ops, String("result"), scaled, _rows_shape(q, n, d), fields)
        answers.done(ops, fields)
        if flat and q[unsafe_offset=3] != 0:
            var texts: List[String] = [String(VQ_FLAT_TEXT)]
            var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_RUNTIME]
            result_notices_append(fields, texts, kinds)
    elif operation == VQ_FN_VQ:
        if q[unsafe_offset=6] != q[unsafe_offset=2]:
            raise Error("ValueError: Observation and code_book should have the same rank")
        var k = q[unsafe_offset=4]
        if (q[unsafe_offset=5] if q[unsafe_offset=6] == 2 else 1) != d:
            raise Error("ValueError: mojolearn vq: code_book has " + String(q[unsafe_offset=5]) + " features and obs has " + String(d))
        if k < 1:
            raise Error("ValueError: mojolearn vq: code_book has no code")
        var book_there = on_device(q[unsafe_offset=15])
        _finite(a[unsafe_offset=1], k * d, book_there, q)
        var xs = ops.lend(a[unsafe_offset=0], n * d, there)
        var bs = ops.lend(a[unsafe_offset=1], k * d, book_there)
        var got = vq_run(ops, xs, n, d, bs, k)
        var answers = ClusterAnswers(there or book_there)
        answers.ints(ops, String("code"), got.code, n, fields)
        answers.floats(ops, String("dist"), got.dist, [n], fields)
        answers.done(ops, fields)
    else:
        var xs = ops.lend(a[unsafe_offset=0], n * d, there)
        if operation == VQ_FN_KMEANS:
            _kmeans(ops, a, q, f, xs, n, d, there, fields)
        else:
            _kmeans2(ops, a, q, f, xs, n, d, there, fields)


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
            var ops = DeviceOps(x_cluster_fn_ctx())
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
