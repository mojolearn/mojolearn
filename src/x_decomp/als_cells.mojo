# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ROW OF ALTERNATING LEAST SQUARES, for every caller in the library: with the other side's rows y_i held, row u's x is the solution of

    (G + reg I + sum_i extra_ui y_i y_i') x = sum_i aim_ui y_i,

by the Cholesky factor of its own small matrix (`als_row`) or by conjugate gradients from the row it had (`als_cg_row`). W says where the
entries of row u are and what each says:

  ALS_STORED   C is a dense n x m matrix of confidences, an entry where it is not 0, in the items' order: extra = |c| - 1, aim = c for c > 0
               and 0 for c < 0, G = Y'Y. mojolearn.AlternatingLeastSquares (c = alpha r).
  ALS_RAISED   the entries are listed (C their numbers r, row u's from offsets[u] to offsets[u + 1], places their items): the confidence is
               1 + alpha |r| (Hu, Koren and Volinsky 2008), so extra = alpha |r|, aim = 1 + alpha r for r > 0 and 0 else, G = Y'Y.
               mojolearn.recsys, feedback 'implicit'.
  ALS_RATED    listed too, r the target itself: extra = 1, aim = r, no G. feedback 'explicit', of mojolearn.recsys and of the estimator.
  ALS_WEIGHED  listed too, C the confidences themselves as ALS_STORED has them (alpha r): the estimator's sparse matrix. One that is 0 says
               nothing, as in the dense form.

W is a compile-time word: the dense form holds no test, load or argument of the listed ones inside its loops.

A row without a listed entry is 0. A matrix that is not positive definite: 0 and the flag 1 of a dense row, NaN of a listed one (its caller
refuses in words). On the device the exact row is a team of threads' (x_decomp/device.mojo `als_block_body`), the same sums in the same order.

float32, every sum in the entries' ascending order (DEVIATION 5316, 5321), through the pinned operations. A leaf: no state."""
from checks.numerics import _nd_nan, ftz, identical_mul_add
from core.pinned_scalar import pk_a as add, pk_m as mul
from x_decomp.qr_cells import F32Ptr, div0, sqrt0, sub

comptime I32Ptr = MutPointer[Int32, MutAnyOrigin]

comptime ALS_STORED = 0
comptime ALS_RAISED = 1
comptime ALS_RATED = 2
comptime ALS_WEIGHED = 3


@always_inline
def als_listed_words(f: Int, cg: Int) -> Int:
    """The floats of scratch one row takes: of `als_row` (`cg` 0) or of `als_cg_row`."""
    return 3 * f if cg > 0 else f * f + f


# ---------------------------------------------------------------- what an entry says


@always_inline
def als_extra[W: Int](v: Float32, alpha: Float32) -> Float32:
    """What the entry v adds to the weight of its y y'."""
    comptime if W == ALS_RATED:
        return Float32(1)
    elif W == ALS_RAISED:
        return mul(alpha, v if v > Float32(0) else -v)
    elif W == ALS_WEIGHED:
        return Float32(0) if v == Float32(0) else sub(v if v > Float32(0) else -v, Float32(1))
    else:
        return sub(v if v > Float32(0) else -v, Float32(1))


@always_inline
def als_aimed[W: Int](v: Float32) -> Bool:
    """Whether the entry v adds to the right side."""
    comptime if W == ALS_RATED:
        return True
    else:
        return v > Float32(0)


@always_inline
def als_aim[W: Int](v: Float32, extra: Float32) -> Float32:
    """Weight times target of the entry v, whose `als_extra` is `extra`."""
    comptime if W == ALS_RATED:
        return v
    elif W == ALS_RAISED:
        return add(Float32(1), extra) if v > Float32(0) else Float32(0)
    else:
        return v if v > Float32(0) else Float32(0)


# ---------------------------------------------------------------- the exact row


# DEVIATION 5316 (PIN; row 138): per row, items ascending into A and b, the
# Cholesky solve (posv) ascending; arm 5316_als_order.
@always_inline
def als_gather[W: Int](
    C: F32Ptr, Y: F32Ptr, YtY: F32Ptr, A: F32Ptr, b: F32Ptr, offsets: I32Ptr, places: I32Ptr, u: Int, m: Int, f: Int,
    reg: Float32, alpha: Float32,
):
    """Row u's matrix at A (f x f; of a listed row the lower triangle alone is whole) and its right side at b (module note). `m`: the
    columns of a dense C; `offsets`, `places` and `alpha` are read by the listed forms only."""
    for j in range(f * f):
        comptime if W == ALS_RATED:
            A.unsafe_store(j, Float32(0))
        else:
            A.unsafe_store(j, YtY.unsafe_load(j))
    for j in range(f):
        A.unsafe_store(j * f + j, add(A.unsafe_load(j * f + j), reg))
        b.unsafe_store(j, Float32(0))
    var first = 0
    var last = m
    comptime if W != ALS_STORED:
        first = Int(offsets.unsafe_load(u))
        last = Int(offsets.unsafe_load(u + 1))
    for e in range(first, last):
        var i = e
        var at = e
        comptime if W == ALS_STORED:
            at = u * m + e
        else:
            i = Int(places.unsafe_load(e))
        var conf = ftz(C.unsafe_load(at))
        comptime if W == ALS_STORED:
            if conf == Float32(0):
                continue
        var extra = als_extra[W](conf, alpha)
        if als_aimed[W](conf):
            var aim = als_aim[W](conf, extra)
            for j in range(f):
                b.unsafe_store(j, ftz(identical_mul_add(aim, ftz(Y.unsafe_load(i * f + j)), ftz(b.unsafe_load(j)))))
        for j in range(f):
            var t = mul(extra, Y.unsafe_load(i * f + j))
            var wide = f
            comptime if W != ALS_STORED:
                wide = j + 1  # (the factor reads the lower triangle)
            for l in range(wide):
                A.unsafe_store(j * f + l, ftz(identical_mul_add(t, ftz(Y.unsafe_load(i * f + l)), ftz(A.unsafe_load(j * f + l)))))


def als_row[W: Int](
    C: F32Ptr, Y: F32Ptr, YtY: F32Ptr, X: F32Ptr, S: F32Ptr, offsets: I32Ptr, places: I32Ptr, u: Int, slot: Int, m: Int,
    f: Int, reg: Float32, alpha: Float32,
) -> Float32:
    """Row u of X by the exact solve. S: f*f + f floats of scratch for each slot. Returns 1 where the Cholesky met a
    pivot that is not positive, else 0."""
    comptime if W != ALS_STORED:
        if offsets.unsafe_load(u) == offsets.unsafe_load(u + 1):  # (nothing is listed: the right side is 0)
            for q in range(f):
                X.unsafe_store(u * f + q, Float32(0))
            return Float32(0)
    var A = S.unsafe_offset(slot * (f * f + f))
    als_gather[W](C, Y, YtY, A, A.unsafe_offset(f * f), offsets, places, u, m, f, reg, alpha)
    var bad = als_row_solve(X, S, u, slot, f)
    comptime if W != ALS_STORED:
        if bad != Float32(0):
            for q in range(f):
                X.unsafe_store(u * f + q, _nd_nan())
    return bad


def als_row_solve(X: F32Ptr, S: F32Ptr, u: Int, slot: Int, f: Int) -> Float32:
    """`als_row`'s tail on its accumulated scratch (A at slot * (f*f + f), b
    after it): the Cholesky (lower, left-looking, sums ascending), then the
    two solves into row u of X. Returns 1 at a non-positive pivot (x_u = 0),
    else 0. x_decomp/device.mojo `als_block_body` runs the same sums with
    the Cholesky's rows below the diagonal in parallel."""
    var ab = slot * (f * f + f)
    var bb = ab + f * f
    # Cholesky (lower, left-looking, sums ascending), then the two solves
    for j in range(f):
        var acc = ftz(S.unsafe_load(ab + j * f + j))
        for p in range(j):
            var l = ftz(S.unsafe_load(ab + j * f + p))
            acc = ftz(identical_mul_add(-l, l, acc))
        if not (acc > Float32(0)):
            for q in range(f):
                X.unsafe_store(u * f + q, Float32(0))
            return Float32(1)
        var dj = sqrt0(acc)
        S.unsafe_store(ab + j * f + j, dj)
        for r in range(j + 1, f):
            var s = ftz(S.unsafe_load(ab + r * f + j))
            for p in range(j):
                s = ftz(identical_mul_add(-ftz(S.unsafe_load(ab + r * f + p)), ftz(S.unsafe_load(ab + j * f + p)), s))
            S.unsafe_store(ab + r * f + j, div0(s, dj))
    for a in range(f):
        var acc = ftz(S.unsafe_load(bb + a))
        for p in range(a):
            acc = ftz(identical_mul_add(-ftz(S.unsafe_load(ab + a * f + p)), ftz(S.unsafe_load(bb + p)), acc))
        S.unsafe_store(bb + a, div0(acc, S.unsafe_load(ab + a * f + a)))
    for aa in range(f):
        var a = f - 1 - aa
        var acc = ftz(S.unsafe_load(bb + a))
        for p in range(a + 1, f):
            acc = ftz(identical_mul_add(-ftz(S.unsafe_load(ab + p * f + a)), ftz(S.unsafe_load(bb + p)), acc))
        S.unsafe_store(bb + a, div0(acc, S.unsafe_load(ab + a * f + a)))
    for q in range(f):
        X.unsafe_store(u * f + q, S.unsafe_load(bb + q))
    return Float32(0)


# ---------------------------------------------------------------- the row by conjugate gradients


# DEVIATION 5321 (PIN; row 138): conjugate gradients for one row, from the
# previous factor: every dot product and every YtY row product
# ascending in the factor index, the items ascending; arm 5321_als_cg_order.
comptime ALS_CG_EPS = Float32(1e-20)


@always_inline
def _yt_x(Y: F32Ptr, i: Int, x: F32Ptr, xo: Int, f: Int) -> Float32:
    var acc = Float32(0)
    for j in range(f):
        acc = ftz(identical_mul_add(ftz(Y.unsafe_load(i * f + j)), ftz(x.unsafe_load(xo + j)), acc))
    return acc


@always_inline
def _dot_s(a: F32Ptr, ao: Int, b: F32Ptr, bo: Int, f: Int) -> Float32:
    var acc = Float32(0)
    for j in range(f):
        acc = ftz(identical_mul_add(ftz(a.unsafe_load(ao + j)), ftz(b.unsafe_load(bo + j)), acc))
    return acc


@always_inline
def _held_times[W: Int](YtY: F32Ptr, reg: Float32, x: F32Ptr, xo: Int, dst: F32Ptr, d0: Int, f: Int, sign: Float32):
    """dst = sign * (G + reg I) x, each row's sum ascending."""
    for j in range(f):
        var acc = Float32(0)
        comptime if W == ALS_RATED:
            acc = mul(reg, x.unsafe_load(xo + j))
        else:
            for l in range(f):
                var a = ftz(YtY.unsafe_load(j * f + l))
                if l == j:
                    a = add(a, reg)
                acc = ftz(identical_mul_add(a, ftz(x.unsafe_load(xo + l)), acc))
        dst.unsafe_store(d0 + j, mul(sign, acc))


def als_cg_row[W: Int](
    C: F32Ptr, Y: F32Ptr, YtY: F32Ptr, X: F32Ptr, S: F32Ptr, offsets: I32Ptr, places: I32Ptr, u: Int, slot: Int, m: Int,
    f: Int, reg: Float32, alpha: Float32, cg_steps: Int,
) -> Float32:
    """Row u of X in place (the previous factor is the start): r = b - A x
    (module note; the entries ascending), then `cg_steps` conjugate-gradient
    steps, stopping when r.r < 1e-20. S is 3 f floats of scratch for each slot
    (r, p, Ap). Returns the number of steps taken."""
    var ro = slot * 3 * f
    var po = ro + f
    var ao = po + f
    var xo = u * f
    var first = 0
    var last = m
    comptime if W != ALS_STORED:
        first = Int(offsets.unsafe_load(u))
        last = Int(offsets.unsafe_load(u + 1))
        if first == last:  # (nothing is listed: the right side is 0)
            for j in range(f):
                X.unsafe_store(xo + j, Float32(0))
            return Float32(0)
    _held_times[W](YtY, reg, X, xo, S, ro, f, Float32(-1))
    for e in range(first, last):
        var i = e
        var at = e
        comptime if W == ALS_STORED:
            at = u * m + e
        else:
            i = Int(places.unsafe_load(e))
        var conf = ftz(C.unsafe_load(at))
        comptime if W == ALS_STORED:
            if conf == Float32(0):
                continue
        var extra = als_extra[W](conf, alpha)
        var temp = sub(als_aim[W](conf, extra), mul(extra, _yt_x(Y, i, X, xo, f)))
        for j in range(f):
            S.unsafe_store(ro + j, ftz(identical_mul_add(temp, ftz(Y.unsafe_load(i * f + j)), ftz(S.unsafe_load(ro + j)))))
    for j in range(f):
        S.unsafe_store(po + j, S.unsafe_load(ro + j))
    var rsold = _dot_s(S, ro, S, ro, f)
    if rsold < ALS_CG_EPS:
        return Float32(0)
    var steps = 0
    for _ in range(cg_steps):
        steps += 1
        _held_times[W](YtY, reg, S, po, S, ao, f, Float32(1))
        for e in range(first, last):
            var i = e
            var at = e
            comptime if W == ALS_STORED:
                at = u * m + e
            else:
                i = Int(places.unsafe_load(e))
            var conf = ftz(C.unsafe_load(at))
            comptime if W == ALS_STORED:
                if conf == Float32(0):
                    continue
            var temp = mul(als_extra[W](conf, alpha), _yt_x(Y, i, S, po, f))
            for j in range(f):
                S.unsafe_store(ao + j, ftz(identical_mul_add(temp, ftz(Y.unsafe_load(i * f + j)), ftz(S.unsafe_load(ao + j)))))
        var step = div0(rsold, _dot_s(S, po, S, ao, f))
        for j in range(f):
            X.unsafe_store(xo + j, ftz(identical_mul_add(step, ftz(S.unsafe_load(po + j)), ftz(X.unsafe_load(xo + j)))))
        for j in range(f):
            S.unsafe_store(ro + j, ftz(identical_mul_add(-step, ftz(S.unsafe_load(ao + j)), ftz(S.unsafe_load(ro + j)))))
        var rsnew = _dot_s(S, ro, S, ro, f)
        if rsnew < ALS_CG_EPS:
            break
        var beta = div0(rsnew, rsold)
        for j in range(f):
            S.unsafe_store(po + j, ftz(identical_mul_add(beta, ftz(S.unsafe_load(po + j)), ftz(S.unsafe_load(ro + j)))))
        rsold = rsnew
    return Float32(steps)
