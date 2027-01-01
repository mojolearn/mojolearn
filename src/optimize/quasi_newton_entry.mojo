# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize's QUASI-NEWTON MATRICES AS OBJECTS (lane w804, 2026-12-23): BFGS and SR1 (_hessian_update_strategy.py) and
LbfgsInvHessProduct (_lbfgsb_py.py), for a caller's own iteration. The table "mojolearn.optimize.search.v1", operations 42 to
48. (minimize's own methods keep their matrices on the device: optimize/min_methods_body.mojo.)

THE REQUEST (optimize/search_request.mojo's layout), arrays float64:
  42 quasi_newton_start   ints 84 n, 85 the kind (0 the Hessian, 1 its inverse). Fields matrix, first, approx
  43 bfgs_update, 44 sr1_update   arrays 0 matrix, 1 delta_x, 2 delta_grad, 3 init_scale (address 3, count int 86, columns
     87); ints 84 init_scale's form (0 'auto', 1 a number, float 0, 2 an array), 88 exception_strategy (1 'damp_update'), 89
     min_curvature given (float 1), 90 whether no update was made yet, 91 the kind; float 2 min_denominator. The same fields
  45 quasi_newton_dot     arrays 0 matrix, 1 p. Field Hp
  46 quasi_newton_matrix  array 0 matrix. Field M
  47 lbfgs_inverse_product, 48 lbfgs_inverse_dense   arrays 0 sk, 1 yk, 2 x

WHERE. Every product, sum and update is a step of optimize/quasi_newton_run.mojo on the column asked for, in float64 with the
same words on every column; the caller's thread reads the few numbers that decide what comes next (the curvature, a
denominator). L-BFGS's two passes go over the pairs one after another, each pair's sums and updates side by side. CARE: once
per call. No state."""
from std.math import ceildiv, sqrt
from checks.numerics import identical_mul64
from core.d64_words import D64_ONE, dw
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_mint
from core.fn_words import fn_word_int
from core.member_dtypes import MEMBER_F64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import ResultArray, result_notices_append
from core.fn_entry_kit import field_i64
from optimize.quasi_newton_run import (
    QN_BLEND, QN_CHUNK, QN_CURVE, QN_DOTS, QN_DOWN, QN_LESS, QN_PAIR, QN_REST, QN_SPREAD, QN_TAKE, QN_TIMES, QN_UNIT, QN_UP, QnArgs,
    QnGiven, QuasiRun, qn_words,
)
from core.device_lent import LentAnswers, device_words_copy  # lane w922: arrays that lie on the device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device import _opt_ctx
from optimize.fn_shared import opt_ran_on_cpu
from optimize.search_request import SearchCall, SearchNotes

comptime QUASI_FIRST = 42
comptime QUASI_LAST = 48
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _numbers(call: SearchCall, k: Int, name: String) raises -> QnGiven:
    if not call.given(k) and f5_count(call.shape(k)) > 0:
        raise Error("TypeError: " + call.where + ": " + name + " is required")
    var count = f5_count(call.shape(k)) if call.given(k) else 0
    if count > 0 and call.lent(k):  # lane w922: read where it lies
        return QnGiven(List[Float64](), call.a[unsafe_offset=k], count)
    var l = List[Float64](capacity=count)
    if count > 0:
        l.extend(Span(unsafe_ptr=_F64P(unsafe_from_address=call.a[unsafe_offset=k]), length=count))
    return QnGiven(l^, 0, count)


def _put(name: String, values: List[Float64], shape: List[Int]) -> ResultArray:
    var field = f5_field(name, MEMBER_F64, shape, False)
    var dst = _F64P(unsafe_from_address=f5_addr(field))
    for i in range(len(values)):  # PACK: the field's numbers
        dst[unsafe_offset=i] = values[i]
    return field^


def _same(name: String, given: QnGiven, shape: List[Int]) raises -> List[ResultArray]:
    """The array given as the one field `name`: a copy of the host's numbers, or of the device's words, which stays there."""
    var fields = List[ResultArray]()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if given.address != 0:
            var made = LentAnswers(True)
            var address = made.make(name.copy(), MEMBER_F64, shape, 8 * given.count, 0)
            device_words_copy(_opt_ctx(), address, given.address, given.count, MEMBER_F64)
            made.give_into(fields)
            return fields^
    fields.append(_put(name, given.host, shape))
    return fields^


def _state(var fields: List[ResultArray], first: Int, kind: Int) -> List[ResultArray]:
    """An approximation's two whole numbers behind its matrix."""
    fields.append(field_i64("first", first))  # (int64: a language holds either as the integer a later call takes)
    fields.append(field_i64("approx", kind))
    return fields^


def _given_scale(call: SearchCall, n: Int) raises -> List[Float64]:
    """init_scale as an array: one number, or the whole symmetric matrix."""
    var count = fn_word_int(call.q, 86)
    var given = List[Float64](capacity=count)
    if count > 0:
        given.extend(Span(unsafe_ptr=_F64P(unsafe_from_address=call.a[unsafe_offset=3]), length=count))
    if count == 1:
        return given^
    if count != n * n or fn_word_int(call.q, 87) != n:
        raise Error("ValueError: If init_scale is an array, it must have the dimensions of the hess/inv_hess: ("
                    + String(n) + ", " + String(n) + ").")
    for i in range(n):  # admission: the matrix given
        for j in range(i):  # admission: the matrix given
            if given[i * n + j] != given[j * n + i]:
                raise Error("ValueError: If init_scale is an array, it must be symmetric (passing "
                            + "scipy.linalg.issymmetric) to be an approximation of a hess/inv_hess.")
    return given^


def _taken[DEVICE: Bool](mut run: QuasiRun[DEVICE], name: String, at: Int, count: Int, shape: List[Int],
                         there: Bool) raises -> List[ResultArray]:
    """`count` numbers of the run from `at` on as the one field `name`, on the device where the call was lent an array."""
    var fields = List[ResultArray]()
    if there and count > 0:
        var made = LentAnswers(True)
        run.row(made, fields, name.copy(), at, count, shape)
        made.give_into(fields)
    else:
        fields.append(_put(name, run.take(at, count), shape))
    return fields^


struct _Update[DEVICE: Bool](Movable):
    """The matrix M (n x n), delta_x, delta_grad and M w on the column, and room for a sum."""
    var run: QuasiRun[Self.DEVICE]
    var n: Int
    var x: Int
    var g: Int
    var mw: Int
    var parts: Int
    var w: Int
    var z: Int
    var inverse: Bool
    var there: Bool  # an array of the call lies on the device: so does the updated matrix (lane w922)

    def __init__(out self, m: QnGiven, dx: QnGiven, dg: QnGiven, inverse: Bool) raises:
        """w the vector the matrix multiplies and z the one it should answer: the step and the gradient's change, or for the
        inverse the other way round."""
        self.there = m.address != 0 or dx.address != 0 or dg.address != 0
        self.n = dx.count
        self.x = self.n * self.n
        self.g = self.x + self.n
        self.mw = self.g + self.n
        self.parts = self.mw + self.n
        self.inverse = inverse
        self.w = self.g if inverse else self.x
        self.z = self.x if inverse else self.g
        var total = self.parts + ceildiv(self.n, QN_CHUNK) + QN_DOTS
        if self.there:  # (every word behind the three arrays is written before it is read)
            self.run = QuasiRun[Self.DEVICE](List[UInt64](), total)
            self.run.place(0, m)
            self.run.place(self.x, dx)
            self.run.place(self.g, dg)
            return
        var words = List[UInt64](capacity=total)
        qn_words(m.host, words)
        qn_words(dx.host, words)
        qn_words(dg.host, words)
        words.resize(total, UInt64(0))
        self.run = QuasiRun[Self.DEVICE](words^)

    def dot(self, a: Int, b: Int) raises -> Float64:
        return self.run.dot(a, b, self.n, self.parts)

    def dots(self, a: List[Int], b: List[Int]) raises -> List[Float64]:
        """Several products, one wait."""
        return self.run.dots(a, b, self.n, self.parts)

    def auto(self) raises -> Float64:
        """scipy's `_auto_scale` (Nocedal and Wright, 6.20)."""
        var of = self.dots([self.g, self.g, self.x], [self.g, self.x, self.x])
        var yy = of[0]
        var ys = abs(of[1])
        if ys == 0.0 or yy == 0.0 or of[2] == 0.0:
            return 1.0
        return ys / yy if self.inverse else yy / ys

    def unit(self, by: Float64) raises:
        """M = by times the identity."""
        self.run.run[QN_UNIT](self.n, self.n, QnArgs(0, 0, 0, self.n, d0=dw(by)))

    def times(self) raises:
        """M w."""
        self.run.run[QN_TIMES](self.n, 2 * self.n, QnArgs(0, self.w, self.mw, self.n))

    def pair(self, u: Int, v: Int, by: Float64) raises:
        """M + by (u v^T + v u^T) / 2."""
        self.run.run[QN_PAIR](self.n, 6 * self.n, QnArgs(0, u, v, self.n, d0=dw(by)))

    def fields(mut self, kind: Int) raises -> List[ResultArray]:
        """The updated approximation as the RESULT's fields."""
        return _state(_taken(self.run, "matrix", 0, self.n * self.n, [self.n, self.n], self.there), 0, kind)


def _update[DEVICE: Bool](call: SearchCall, rank_two: Bool, mut notes: SearchNotes) raises -> List[ResultArray]:
    var m = _numbers(call, 0, String("matrix"))
    var dx = _numbers(call, 1, String("delta_x"))
    var dg = _numbers(call, 2, String("delta_grad"))
    var n = dx.count
    if n == 0 or dg.count != n or m.count != n * n:
        raise Error("ValueError: " + call.where + ": the matrix holds " + String(m.count) + " numbers and delta_x and delta_grad "
                    + String(n) + " and " + String(dg.count) + ": call initialize(n, approx_type) first, and give vectors of n")
    var first = fn_word_int(call.q, 90)
    var kind = 1 if fn_word_int(call.q, 91) != 0 else 0
    if dx.zero():
        return _state(_same("matrix", m, [n, n]), first, kind)
    if dg.zero():
        notes.add("delta_grad == 0.0. Check if the approximated function is linear. If the function is linear better results can "
                  + "be obtained by defining the Hessian as zero instead of using quasi-Newton approximations.",
                  MEMBER_NOTICE_CATEGORY_USER)
        return _state(_same("matrix", m, [n, n]), first, kind)
    var form = fn_word_int(call.q, 84) if first != 0 else -1
    var scale = call.f[unsafe_offset=0]
    if form == 2:
        var given = _given_scale(call, n)
        if len(given) == 1:
            scale = given[0]
            form = 1
        else:
            m = QnGiven(given^, 0, n * n)
    var s = _Update[DEVICE](m, dx, dg, kind == 1)
    if form == 0 or form == 1:
        s.unit(s.auto() if form == 0 else scale)
    s.times()
    if not rank_two:
        s.run.run[QN_LESS](n, 1, QnArgs(s.z, s.mw, 0, n))
        var of = s.dots([s.w, s.w, s.z], [s.z, s.w, s.z])
        var below = of[0]
        var least = identical_mul64(call.f[unsafe_offset=2], identical_mul64(sqrt(of[1]), sqrt(of[2])))
        if not (abs(below) <= least):
            s.pair(s.z, s.z, 1.0 / below)
        return s.fields(kind)
    var of = s.dots([s.w, s.mw], [s.z, s.w])
    var wz = of[0]
    var wmw = of[1]
    if wmw <= 0.0:  # a matrix that rounding made indefinite begins anew
        s.unit(s.auto())
        s.times()
        wmw = s.dot(s.mw, s.w)
    var damp = fn_word_int(call.q, 88) != 0
    var curvature = call.f[unsafe_offset=1] if fn_word_int(call.q, 89) != 0 else (0.2 if damp else 1e-8)
    if wz <= identical_mul64(curvature, wmw):
        if not damp:
            return s.fields(kind)
        var share = (1.0 - curvature) / (1.0 - wz / wmw)
        s.run.run[QN_BLEND](n, 3, QnArgs(s.z, s.mw, 0, n, d0=dw(share), d1=dw(1.0 - share)))
        wz = s.dot(s.w, s.z)
    if s.inverse:  # H <- H - (z (Hw)^T + (Hw) z^T) / wz + (wz + wHw) / wz^2 z z^T
        s.pair(s.z, s.mw, -2.0 / wz)
        s.pair(s.z, s.z, (wz + wmw) / identical_mul64(wz, wz))
    else:  # B <- B + z z^T / wz - (Bw) (Bw)^T / wBw
        s.pair(s.z, s.z, 1.0 / wz)
        s.pair(s.mw, s.mw, -1.0 / wmw)
    return s.fields(kind)


def _two_loops[DEVICE: Bool](call: SearchCall, dense: Bool) raises -> List[ResultArray]:
    """The product with L-BFGS's inverse Hessian of the pairs (sk, yk), the last ones the newest (Nocedal 1980)."""
    var shape = call.shape(0)
    var other = call.shape(1)
    if len(shape) != 2 or len(other) != 2 or shape[0] != other[0] or shape[1] != other[1]:
        raise Error("ValueError: sk and yk must have matching shape, (n_corrs, n)")
    var pairs = shape[0]
    var n = shape[1]
    var sk = _numbers(call, 0, String("sk"))
    var yk = _numbers(call, 1, String("yk"))
    var x = QnGiven(List[Float64](), 0, 0)
    var given: List[Int]
    if dense:
        given = [n, n]
    else:
        given = call.shape(2)
        x = _numbers(call, 2, String("x"))
        if len(given) < 1 or len(given) > 2 or given[0] != n:
            raise Error("ValueError: dimension mismatch: the operator is (" + String(n) + ", " + String(n) + "), x has "
                        + String(x.count) + " numbers")
    var there = sk.address != 0 or yk.address != 0 or x.address != 0
    var k = given[1] if len(given) == 2 else 1
    var chunks = ceildiv(n, QN_CHUNK)
    var y = pairs * n
    var block = 2 * y
    var rho = block + n * k
    var alpha = rho + pairs
    var parts = alpha + pairs * k
    var words = List[UInt64]()
    if not there:
        qn_words(sk.host, words)
        qn_words(yk.host, words)
        qn_words(x.host, words)
        words.resize(parts + chunks * k, UInt64(0))
    var run = QuasiRun[DEVICE](words^, parts + chunks * k if there else 0)
    if there:  # lane w922 (every other word is written before it is read)
        run.place(0, sk)
        run.place(y, yk)
        run.place(block, x)
    if dense:
        run.run[QN_UNIT](n, n, QnArgs(block, 0, 0, n, d0=D64_ONE))
    run.run[QN_CURVE](pairs, 2 * n, QnArgs(0, y, rho, n))
    var part = 2 * min(n, QN_CHUNK)
    for back in range(pairs):  # driver-loop: over the pairs, the newest first
        var i = pairs - 1 - back
        run.run[QN_SPREAD](chunks * k, part, QnArgs(i * n, block, parts, n, k))
        run.run[QN_TAKE](k, chunks, QnArgs(parts, chunks, alpha + i * k, rho + i, k))
        run.run[QN_DOWN](n * k, 2, QnArgs(y + i * n, block, alpha + i * k, 0, k))
    for i in range(pairs):  # driver-loop: over the pairs, the oldest first
        run.run[QN_SPREAD](chunks * k, part, QnArgs(y + i * n, block, parts, n, k))
        run.run[QN_REST](k, chunks, QnArgs(parts, chunks, alpha + i * k, rho + i, k))
        run.run[QN_UP](n * k, 2, QnArgs(i * n, block, alpha + i * k, 0, k))
    return _taken(run, "H" if dense else "y", block, n * k, given, there)


def _product[DEVICE: Bool](call: SearchCall, m: QnGiven, n: Int) raises -> List[ResultArray]:
    var p = _numbers(call, 1, String("p"))
    if p.count != n or m.count != n * n:
        raise Error("ValueError: " + call.where + ": p must hold " + String(n) + " numbers, got " + String(p.count))
    var there = m.address != 0 or p.address != 0
    var words = List[UInt64]()
    if not there:
        words.reserve(n * n + 2 * n)
        qn_words(m.host, words)
        qn_words(p.host, words)
        words.resize(n * n + 2 * n, UInt64(0))
    var run = QuasiRun[DEVICE](words^, n * n + 2 * n if there else 0)
    if there:
        run.place(0, m)
        run.place(n * n, p)
    run.run[QN_TIMES](n, 2 * n, QnArgs(0, n * n, n * n + n, n))
    return _taken(run, "Hp", n * n + n, n, [n], there)


def quasi_newton_run[DEVICE: Bool](operation: Int, call: SearchCall) raises:
    var notes = SearchNotes()
    var fields: List[ResultArray]
    if operation == 42:
        var n = fn_word_int(call.q, 84)
        if n < 0:
            raise Error("ValueError: " + call.where + ": n must not be negative, got " + String(n))
        var m = List[Float64](length=n * n, fill=0.0)
        for i in range(n):  # small-loop(the variables)
            m[i * n + i] = 1.0
        fields = _state(_same("matrix", QnGiven(m^, 0, n * n), [n, n]), 1, fn_word_int(call.q, 85))
        opt_ran_on_cpu(fields, "the state before the first update is the identity, written once")
    elif operation == 43 or operation == 44:
        fields = _update[DEVICE](call, operation == 43, notes)
    elif operation == 45 or operation == 46:
        var m = _numbers(call, 0, String("matrix"))
        var shape = call.shape(0)
        var n = shape[0] if len(shape) == 2 else 0
        if operation == 46:
            fields = _same("M", m, [n, n])
            if m.address == 0:
                opt_ran_on_cpu(fields, "the host's matrix is copied, nothing is computed")
        else:
            fields = _product[DEVICE](call, m, n)
    else:
        fields = _two_loops[DEVICE](call, operation == 48)
    if len(notes.texts) > 0:
        result_notices_append(fields, notes.texts, notes.categories)
    f5_mint(fields^, call.result)
