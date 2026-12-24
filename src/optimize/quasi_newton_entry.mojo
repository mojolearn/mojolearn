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

WHERE. float64 on the host's cores in every library, every product pinned, each sum in the order of its index: a call brings the
whole matrix from the caller's memory and gives it back, 16 n^2 bytes, for one or two operations a number, less than the way
to a device and back takes; L-BFGS's two passes over the pairs each need the vector the one before left. A GPU library says so
in a notice. CARE: once per call. No state."""
from std.math import sqrt
from checks.numerics import identical_mul64
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_mint
from core.fn_words import fn_word_int
from core.host_parallel import host_parallelize
from core.member_abi import MEMBER_F64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import ResultArray, result_notices_append
from optimize.fn_shared import opt_put_int
from optimize.search_request import SearchCall, SearchNotes

comptime QUASI_FIRST = 42
comptime QUASI_LAST = 48
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _numbers(call: SearchCall, k: Int, name: String) raises -> List[Float64]:
    if not call.given(k) and f5_count(call.shape(k)) > 0:
        raise Error("TypeError: " + call.where + ": " + name + " is required")
    var count = f5_count(call.shape(k)) if call.given(k) else 0
    var l = List[Float64](capacity=count)
    if count > 0:
        l.extend(Span(unsafe_ptr=_F64P(unsafe_from_address=call.a[k]), length=count))
    return l^


def _put(name: String, values: List[Float64], shape: List[Int]) -> ResultArray:
    var field = f5_field(name, MEMBER_F64, shape, False)
    var dst = _F64P(unsafe_from_address=f5_addr(field))
    for i in range(len(values)):  # PACK: the field's numbers
        dst[i] = values[i]
    return field^


def _dot(a: List[Float64], b: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(len(a)):  # small-loop(the variables)
        s += identical_mul64(a[i], b[i])
    return s


def _times(m: List[Float64], p: List[Float64], n: Int) -> List[Float64]:
    """The matrix times a vector."""
    var y = List[Float64](length=n, fill=0.0)

    def row(i: Int) {mut y, imm m, imm p, imm n}:
        var s = 0.0
        for j in range(n):
            s += identical_mul64(m[i * n + j], p[j])
        y[i] = s

    host_parallelize(row, n, 2 * n * n)
    return y^


def _add_pair(mut m: List[Float64], n: Int, u: List[Float64], v: List[Float64], by: Float64):
    """m + by (u v^T + v u^T) / 2, symmetric to the bit."""

    def row(i: Int) {mut m, imm u, imm v, imm n, imm by}:
        for j in range(n):
            m[i * n + j] += identical_mul64(by, 0.5 * (identical_mul64(u[i], v[j]) + identical_mul64(v[i], u[j])))

    host_parallelize(row, n, 6 * n * n)


def _scaled_unit(n: Int, by: Float64) -> List[Float64]:
    var m = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(the variables)
        m[i * n + i] = by
    return m^


def _auto(dx: List[Float64], dg: List[Float64], inverse: Bool) -> Float64:
    """scipy's `_auto_scale` (Nocedal and Wright, 6.20)."""
    var yy = _dot(dg, dg)
    var ys = abs(_dot(dg, dx))
    if ys == 0.0 or yy == 0.0 or _dot(dx, dx) == 0.0:
        return 1.0
    return ys / yy if inverse else yy / ys


def _zero(v: List[Float64]) -> Bool:
    for i in range(len(v)):  # small-loop(the variables)
        if v[i] != 0.0:
            return False
    return True


def _matrix_fields(m: List[Float64], n: Int, first: Int, kind: Int) -> List[ResultArray]:
    var fields = List[ResultArray]()
    fields.append(_put("matrix", m, [n, n]))
    fields.append(opt_put_int("first", first))
    fields.append(opt_put_int("approx", kind))
    return fields^


def _update(call: SearchCall, rank_two: Bool, mut notes: SearchNotes) raises -> List[ResultArray]:
    var m = _numbers(call, 0, String("matrix"))
    var dx = _numbers(call, 1, String("delta_x"))
    var dg = _numbers(call, 2, String("delta_grad"))
    var n = len(dx)
    if n == 0 or len(dg) != n or len(m) != n * n:
        raise Error("ValueError: " + call.where + ": the matrix holds " + String(len(m)) + " numbers and delta_x and delta_grad "
                    + String(n) + " and " + String(len(dg)) + ": call initialize(n, approx_type) first, and give vectors of n")
    var first = fn_word_int(call.q, 90)
    var inverse = fn_word_int(call.q, 91) != 0
    if _zero(dx):
        return _matrix_fields(m, n, first, 1 if inverse else 0)
    if _zero(dg):
        notes.add("delta_grad == 0.0. Check if the approximated function is linear. If the function is linear better results can "
                  + "be obtained by defining the Hessian as zero instead of using quasi-Newton approximations.",
                  MEMBER_NOTICE_CATEGORY_USER)
        return _matrix_fields(m, n, first, 1 if inverse else 0)
    if first != 0:
        var form = fn_word_int(call.q, 84)
        if form == 2:
            var given = List[Float64]()
            var count = fn_word_int(call.q, 86)
            for i in range(count):  # admission: the matrix given
                given.append(_F64P(unsafe_from_address=call.a[3])[i])
            if count == 1:
                m = _scaled_unit(n, given[0])
            else:
                if count != n * n or fn_word_int(call.q, 87) != n:
                    raise Error("ValueError: If init_scale is an array, it must have the dimensions of the hess/inv_hess: ("
                                + String(n) + ", " + String(n) + ").")
                for i in range(n):  # admission: the matrix given
                    for j in range(i):  # admission: the matrix given
                        if given[i * n + j] != given[j * n + i]:
                            raise Error("ValueError: If init_scale is an array, it must be symmetric (passing "
                                        + "scipy.linalg.issymmetric) to be an approximation of a hess/inv_hess.")
                m = given^
        else:
            m = _scaled_unit(n, _auto(dx, dg, inverse) if form == 0 else call.f[0])
        first = 0
    var w = dg.copy() if inverse else dx.copy()
    var z = dx.copy() if inverse else dg.copy()
    var mw = _times(m, w, n)
    if not rank_two:
        for i in range(n):  # small-loop(the variables)
            z[i] -= mw[i]
        var below = _dot(w, z)
        var least = identical_mul64(call.f[2], identical_mul64(sqrt(_dot(w, w)), sqrt(_dot(z, z))))
        if not (abs(below) <= least):
            _add_pair(m, n, z, z, 1.0 / below)
        return _matrix_fields(m, n, first, 1 if inverse else 0)
    var wz = _dot(w, z)
    var wmw = _dot(mw, w)
    if wmw <= 0.0:  # a matrix that rounding made indefinite begins anew
        m = _scaled_unit(n, _auto(dx, dg, inverse))
        mw = _times(m, w, n)
        wmw = _dot(mw, w)
    var damp = fn_word_int(call.q, 88) != 0
    var curvature = call.f[1] if fn_word_int(call.q, 89) != 0 else (0.2 if damp else 1e-8)
    if wz <= identical_mul64(curvature, wmw):
        if not damp:
            return _matrix_fields(m, n, first, 1 if inverse else 0)
        var share = (1.0 - curvature) / (1.0 - wz / wmw)
        for i in range(n):  # small-loop(the variables)
            z[i] = identical_mul64(share, z[i]) + identical_mul64(1.0 - share, mw[i])
        wz = _dot(w, z)
    if inverse:  # H <- H - (z (Hw)^T + (Hw) z^T) / wz + (wz + wHw) / wz^2 z z^T
        _add_pair(m, n, z, mw, -2.0 / wz)
        _add_pair(m, n, z, z, (wz + wmw) / identical_mul64(wz, wz))
    else:  # B <- B + z z^T / wz - (Bw) (Bw)^T / wBw
        _add_pair(m, n, z, z, 1.0 / wz)
        _add_pair(m, n, mw, mw, -1.0 / wmw)
    return _matrix_fields(m, n, first, 1 if inverse else 0)


def _two_loops(call: SearchCall, dense: Bool) raises -> List[ResultArray]:
    """The product with L-BFGS's inverse Hessian of the pairs (sk, yk), the last ones the newest (Nocedal 1980)."""
    var shape = call.shape(0)
    var other = call.shape(1)
    if len(shape) != 2 or len(other) != 2 or shape[0] != other[0] or shape[1] != other[1]:
        raise Error("ValueError: sk and yk must have matching shape, (n_corrs, n)")
    var pairs = shape[0]
    var n = shape[1]
    var s = _numbers(call, 0, String("sk"))
    var y = _numbers(call, 1, String("yk"))
    var x: List[Float64]
    var given: List[Int]
    if dense:
        x = _scaled_unit(n, 1.0)
        given = [n, n]
    else:
        x = _numbers(call, 2, String("x"))
        given = call.shape(2)
        if len(given) < 1 or len(given) > 2 or given[0] != n:
            raise Error("ValueError: dimension mismatch: the operator is (" + String(n) + ", " + String(n) + "), x has "
                        + String(len(x)) + " numbers")
    var k = given[1] if len(given) == 2 else 1
    var rho = List[Float64](capacity=pairs)
    for i in range(pairs):  # small-loop(the pairs)
        var total = 0.0
        for j in range(n):  # small-loop(the variables)
            total += identical_mul64(s[i * n + j], y[i * n + j])
        rho.append(1.0 / total)
    var made = x.copy()

    def column(c: Int) {mut made, imm s, imm y, imm rho, imm pairs, imm n, imm k}:
        var alpha = List[Float64](length=pairs, fill=0.0)
        for back in range(pairs):
            var i = pairs - 1 - back
            var total = 0.0
            for j in range(n):
                total += identical_mul64(s[i * n + j], made[j * k + c])
            alpha[i] = identical_mul64(rho[i], total)
            for j in range(n):
                made[j * k + c] -= identical_mul64(alpha[i], y[i * n + j])
        for i in range(pairs):
            var total = 0.0
            for j in range(n):
                total += identical_mul64(y[i * n + j], made[j * k + c])
            var rest = alpha[i] - identical_mul64(rho[i], total)
            for j in range(n):
                made[j * k + c] += identical_mul64(s[i * n + j], rest)

    host_parallelize(column, k, 8 * k * n * max(pairs, 1))
    var fields = List[ResultArray]()
    fields.append(_put("H" if dense else "y", made, given))
    return fields^


def quasi_newton_run[DEVICE: Bool](operation: Int, call: SearchCall) raises:
    var notes = SearchNotes()
    var fields: List[ResultArray]
    if operation == 42:
        var n = fn_word_int(call.q, 84)
        if n < 0:
            raise Error("ValueError: " + call.where + ": n must not be negative, got " + String(n))
        fields = _matrix_fields(_scaled_unit(n, 1.0), n, 1, fn_word_int(call.q, 85))
    elif operation == 43 or operation == 44:
        fields = _update(call, operation == 43, notes)
    elif operation == 45 or operation == 46:
        var m = _numbers(call, 0, String("matrix"))
        var shape = call.shape(0)
        var n = shape[0] if len(shape) == 2 else 0
        fields = List[ResultArray]()
        if operation == 46:
            fields.append(_put("M", m, [n, n]))
        else:
            var p = _numbers(call, 1, String("p"))
            if len(p) != n or len(m) != n * n:
                raise Error("ValueError: " + call.where + ": p must hold " + String(n) + " numbers, got " + String(len(p)))
            fields.append(_put("Hp", _times(m, p, n), [n]))
    else:
        fields = _two_loops(call, operation == 48)
    if operation != 42 and operation != 46:
        notes.on_host[DEVICE](call, String("the matrix's update or product"),
                              String("the whole matrix comes from the caller's memory and goes back for one or two operations a "
                                     + "number"))
    if len(notes.texts) > 0:
        result_notices_append(fields, notes.texts, notes.categories)
    f5_mint(fields^, call.result)
