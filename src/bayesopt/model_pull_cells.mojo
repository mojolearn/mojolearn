# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS IN A MODEL AND IN AN ACQUISITION FUNCTION, one function a launch (bayesopt/cells.mojo); the driver: bayesopt/model_pull.mojo.
Every gradient is laid out as the array it is in (bayesopt/words.mojo) and is the partial derivative in each of its numbers, the others held.

THE MODEL. With g, G, vb and kb the gradients in the means, the covariances, v and k (bayesopt/acq_cells.mojo THE PULL), h the kernel's slope
word and D = x_i - X_t:
    X_t       sum_i kb_it h D / l^2                          L^-1      sum_i vb_i k_i', its lower triangle
    alpha     sd sum_i g_i k_i                               mu        sd sum_i g_i
    l         sum kb h D^2 / l^3 over every covariance taken scale     sum kb k / scale
    y's mean  sum_i g_i                                      y's sd    sum_i g_i (mean_i - ymean) / sd + 2 / sd sum G C + 2 sd noise N
    noise     sd^2 N, N the gradient in what an observation adds to a variance
    the box   a point x in the caller's units is (x - low) / width: low -sum_i d / dx_i, width -sum_i (x_i - low) / width d / dx_i
The 1e-9 of the prior's variance that keeps a factor regular is held.

THE FRONT. A batch reads its v, its points, its factor and its samples' two numbers: with L_qF = C_qF L_F^-T the batch's rows and G_qF as
they are left by the pull, the gradient in L_F is -G_qF' L_qF, its lower triangle.

THE FRONT'S OWN PULL. Its samples are y = mean + L_F z; the number an improvement is counted from is one of them, and the pending points' best
item moves with one point's (`bo_pick`). Their gradients in L_F are taken back to C by S = L^-T Phi(L' Lb) L^-1 and evened, a row or a column a
unit; the rest is the posterior's pull with the front as its points.
No allocation, no state."""
from cholesky.chol_cell import chol_backward_d64, chol_forward_d64
from core.d64_words import D64, D64_HALF, D64_TWO, D64_ZERO, dadd, ddiv, deq, dfma, dgt, dmul, dneg, dsub, dto_int
from optimize.quad_words import QuadArgs
from bayesopt.acq_cells import _kind as bo_kind, _lengths as bo_lengths, _model as bo_model_row, _number as bo_number
from bayesopt.fit_cells import bw
from bayesopt.kernel import BW, bo_distance2, bo_kernel
from bayesopt.words import (
    AH_BEST, AH_OBJECTIVE, AH_SIGN, AH_TOP, AK_KG, MR_MEAN, MR_NOISE, MR_SCALE, MR_YMEAN, MR_YSD, PK_ON_MEAN, PK_ON_REF, PK_REF, PK_SLOPES,
    PK_TOP, W_AB, W_B, W_BF, W_COV, W_D, W_F, W_GB, W_GC, W_GM, W_GMF, W_GN, W_GP, W_GR, W_GT, W_GX, W_HEAD, W_KB, W_KS, W_LF, W_LQ, W_M,
    W_MB, W_MEAN, W_MF, W_N, W_PICK, W_Q, W_S, W_T2, W_V, W_VB, W_XF, W_XU, W_ZF, model_cols, model_rows,
)


@always_inline
def bo_clear(u: Int, a: QuadArgs, w: BW):
    """BC_CLEAR. Word i0 + u is 0."""
    w[unsafe_offset=a.i0 + u] = D64_ZERO


@always_inline
def bo_noised(u: Int, a: QuadArgs, w: BW):
    """BC_NOISED. The gradient in the noise of an observation at point u of the outputs' points: i0 1 that in its variance, which the seeds have
    put on the covariances' diagonal; 0 none."""
    var f = bw(w, W_F)
    var q = bw(w, W_Q)
    var at = bw(w, W_GC) + u * (f + q) + f + (u % (bw(w, W_B) * q)) % q
    w[unsafe_offset=bw(w, W_GN) + u] = w[unsafe_offset=at] if a.i0 != 0 else D64_ZERO


@always_inline
def bo_seeds(u: Int, a: QuadArgs, w: BW):
    """BC_SEEDS. The gradients of point u of the outputs' points in its mean, covariances and noise, times its batch's weight at i0."""
    var q = bw(w, W_Q)
    var wide = bw(w, W_F) + q
    var points = bw(w, W_B) * q
    var weight = w[unsafe_offset=a.i0 + (u % points) // q]
    var gm = bw(w, W_GM) + u
    w[unsafe_offset=gm] = dmul(weight, w[unsafe_offset=gm])
    w[unsafe_offset=bw(w, W_GN) + u] = dmul(weight, w[unsafe_offset=bw(w, W_GN) + u])
    var row = w.unsafe_offset(bw(w, W_GC) + u * wide)
    for c in range(wide):  # the front, then the batch's points
        row[unsafe_offset=c] = dmul(weight, row[unsafe_offset=c])


@always_inline
def bo_parts(u: Int, w: BW):
    """BC_PARTS. What point u of the outputs' points adds to the gradients in the d lengthscales, the scale and y's deviation."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var q = bw(w, W_Q)
    var f = bw(w, W_F)
    var points = bw(w, W_B) * q
    var o = u // points
    var t = u - o * points
    var b = t // q
    var to = w.unsafe_offset(bw(w, W_GP) + u * (d + 2))
    for j in range(d + 2):  # the numbers
        to[unsafe_offset=j] = D64_ZERO
    var sd = bo_number(w, o, 1, MR_YSD)
    var squared = dmul(sd, sd)
    var scale = bo_number(w, o, 0, MR_SCALE)
    var lengths = bo_lengths(w, o)
    var at = w.unsafe_offset(bw(w, W_XU) + t * d)
    var gk = w.unsafe_offset(bw(w, W_KB) + u * n)
    var gc = w.unsafe_offset(bw(w, W_GC) + u * (f + q))
    var cov = w.unsafe_offset(bw(w, W_COV) + u * (f + q))
    var spread = D64_ZERO
    var kind = bo_kind(w, o)
    var trained = bo_model_row(w, o, 0)
    var cols = model_cols(n, d)
    var front = w.unsafe_offset(bw(w, W_XF))
    var own = w.unsafe_offset(bw(w, W_XU) + b * q * d)
    for e in range(n + f + q):  # the training points, the front, the batch's points
        var other: BW
        var weight: D64
        if e < n:
            other = trained.unsafe_offset(e * cols)
            weight = gk[unsafe_offset=e]
        else:
            var c = e - n
            other = front.unsafe_offset(c * d) if c < f else own.unsafe_offset((c - f) * d)
            weight = dmul(squared, gc[unsafe_offset=c])
            spread = dfma(gc[unsafe_offset=c], cov[unsafe_offset=c], spread)
        var slope = D64_ZERO
        var value = bo_kernel(kind, bo_distance2(at, other, lengths, d), scale, slope)
        to[unsafe_offset=d] = dfma(weight, ddiv(value, scale), to[unsafe_offset=d])
        var part = dmul(weight, slope)
        for j in range(d):  # the variables
            var l = lengths[unsafe_offset=j]
            var z = ddiv(dsub(at[unsafe_offset=j], other[unsafe_offset=j]), l)
            to[unsafe_offset=j] = dfma(part, ddiv(dmul(z, z), l), to[unsafe_offset=j])
    var from_mean = dmul(w[unsafe_offset=bw(w, W_GM) + u], dsub(w[unsafe_offset=bw(w, W_MEAN) + u], bo_number(w, o, 1, MR_YMEAN)))
    to[unsafe_offset=d + 1] = ddiv(dfma(D64_TWO, spread, from_mean), sd)


@always_inline
def bo_model_bar(u: Int, w: BW):
    """BC_MODEL_ROW. Row u of the gradient in the model, added to what stands there (module note THE MODEL)."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var points = bw(w, W_B) * bw(w, W_Q)
    var o = u // model_rows(n)
    var r = u - o * model_rows(n)
    var to = w.unsafe_offset(bw(w, W_MB) + u * model_cols(n, d))
    var g = w.unsafe_offset(bw(w, W_GM) + o * points)
    var sd = bo_number(w, o, 1, MR_YSD)
    if r < n:
        var here = bo_model_row(w, o, r)
        var lengths = bo_lengths(w, o)
        var alpha = D64_ZERO
        var kind = bo_kind(w, o)
        var scale = bo_number(w, o, 0, MR_SCALE)
        var xs = w.unsafe_offset(bw(w, W_XU))
        var ks = w.unsafe_offset(bw(w, W_KS) + o * points * n)
        var kbs = w.unsafe_offset(bw(w, W_KB) + o * points * n + r)
        var vbs = w.unsafe_offset(bw(w, W_VB) + o * points * n + r)
        for t in range(points):  # the points
            var at = xs.unsafe_offset(t * d)
            var k = ks.unsafe_offset(t * n)
            var weight = kbs[unsafe_offset=t * n]
            var slope = D64_ZERO
            _ = bo_kernel(kind, bo_distance2(at, here, lengths, d), scale, slope)
            var part = dmul(weight, slope)
            for j in range(d):  # the variables
                var l = lengths[unsafe_offset=j]
                to[unsafe_offset=j] = dfma(part, ddiv(dsub(at[unsafe_offset=j], here[unsafe_offset=j]), dmul(l, l)), to[unsafe_offset=j])
            var v = vbs[unsafe_offset=t * n]
            for j in range(r + 1):  # L^-1's row
                to[unsafe_offset=d + j] = dfma(v, k[unsafe_offset=j], to[unsafe_offset=d + j])
            alpha = dfma(g[unsafe_offset=t], k[unsafe_offset=r], alpha)
        to[unsafe_offset=d + n] = dfma(sd, alpha, to[unsafe_offset=d + n])
        return
    var numbers = to.unsafe_offset(d)
    var parts = w.unsafe_offset(bw(w, W_GP) + o * points * (d + 2))
    var gx = w.unsafe_offset(bw(w, W_GX))
    var noise = w.unsafe_offset(bw(w, W_GN) + o * points)
    if r == n + 2:
        for t in range(points):  # the points
            for j in range(d):  # the lengthscales
                to[unsafe_offset=j] = dadd(to[unsafe_offset=j], parts[unsafe_offset=t * (d + 2) + j])
        return
    var means = D64_ZERO
    var noises = D64_ZERO
    for t in range(points):  # the points
        means = dadd(means, g[unsafe_offset=t])
        noises = dadd(noises, noise[unsafe_offset=t])
        var which = MR_SCALE if r == n else MR_YSD
        numbers[unsafe_offset=which] = dadd(numbers[unsafe_offset=which], parts[unsafe_offset=t * (d + 2) + (d if r == n else d + 1)])
        if o == 0:  # (every point is scaled by the first output's box)
            for j in range(d):  # the variables
                var part = gx[unsafe_offset=t * d + j]
                if r != n:
                    part = dmul(part, w[unsafe_offset=bw(w, W_XU) + t * d + j])
                to[unsafe_offset=j] = dsub(to[unsafe_offset=j], part)
    if r == n:
        numbers[unsafe_offset=MR_MEAN] = dfma(sd, means, numbers[unsafe_offset=MR_MEAN])
        numbers[unsafe_offset=MR_NOISE] = dfma(dmul(sd, sd), noises, numbers[unsafe_offset=MR_NOISE])
    else:
        numbers[unsafe_offset=MR_YMEAN] = dadd(numbers[unsafe_offset=MR_YMEAN], means)
        numbers[unsafe_offset=MR_YSD] = dfma(dmul(D64_TWO, dmul(sd, bo_number(w, o, 0, MR_NOISE))), noises, numbers[unsafe_offset=MR_YSD])


# ---------------------------------------------------------------- what a batch reads of the front


@always_inline
def bo_front_rows(u: Int, w: BW):
    """BC_FRONT_ROWS. The row of point u of the outputs' points in the joint factor, over the front."""
    var f = bw(w, W_F)
    var q = bw(w, W_Q)
    var o = u // (bw(w, W_B) * q)
    chol_forward_d64(w, bw(w, W_LF) + o * f * f, f, w, bw(w, W_COV) + u * (f + q), 1, w, bw(w, W_LQ) + u * f, 1)


@always_inline
def bo_front_bar(u: Int, a: QuadArgs, w: BW):
    """BC_FRONT_BAR. Added to the gradient in output u // F's front point u % F: in its mean, its v and its row of the factor, which begin at i0, i1
    and i2; i3: 1 where there is a factor, i4: 1 where the means count (the knowledge gradient's)."""
    var n = bw(w, W_N)
    var f = bw(w, W_F)
    var q = bw(w, W_Q)
    var batches = bw(w, W_B)
    var points = batches * q
    var o = u // f
    var c = u - o * f
    var gc = w.unsafe_offset(bw(w, W_GC) + o * points * (f + q))
    if a.i4 != 0:
        var mean = w[unsafe_offset=a.i0 + u]
        for b in range(batches):  # the batches, weighed as BC_SEEDS weighs the others
            mean = dfma(w[unsafe_offset=a.i5 + b], w[unsafe_offset=bw(w, W_GMF) + b * f + c], mean)
        w[unsafe_offset=a.i0 + u] = mean
    var sd = bo_number(w, o, 1, MR_YSD)
    var squared = dneg(dmul(sd, sd))
    var v = w.unsafe_offset(a.i1 + u * n)
    var row = w.unsafe_offset(a.i2 + (o * f + c) * f)
    for t in range(points):  # the points
        var g = gc[unsafe_offset=t * (f + q) + c]
        if deq(g, D64_ZERO):
            continue
        var theirs = w.unsafe_offset(bw(w, W_V) + (o * points + t) * n)
        var weight = dmul(squared, g)
        for e in range(n):  # the numbers
            v[unsafe_offset=e] = dfma(weight, theirs[unsafe_offset=e], v[unsafe_offset=e])
        if a.i3 != 0:
            var over = w.unsafe_offset(bw(w, W_LQ) + (o * points + t) * f)
            for e in range(c + 1):  # the row
                row[unsafe_offset=e] = dfma(dneg(g), over[unsafe_offset=e], row[unsafe_offset=e])


@always_inline
def bo_front_x(c: Int, a: QuadArgs, w: BW):
    """BC_FRONT_X. Added to the gradient in front point c, in the unit box, at i0."""
    var d = bw(w, W_D)
    var f = bw(w, W_F)
    var q = bw(w, W_Q)
    var points = bw(w, W_B) * q
    var here = w.unsafe_offset(bw(w, W_XF) + c * d)
    var to = w.unsafe_offset(a.i0 + c * d)
    var xs = w.unsafe_offset(bw(w, W_XU))
    for o in range(bw(w, W_M)):  # the outputs
        var sd = bo_number(w, o, 1, MR_YSD)
        var squared = dmul(sd, sd)
        var lengths = bo_lengths(w, o)
        var kind = bo_kind(w, o)
        var scale = bo_number(w, o, 0, MR_SCALE)
        var gc = w.unsafe_offset(bw(w, W_GC) + o * points * (f + q) + c)
        for t in range(points):  # the points
            var at = xs.unsafe_offset(t * d)
            var slope = D64_ZERO
            _ = bo_kernel(kind, bo_distance2(at, here, lengths, d), scale, slope)
            var part = dmul(dmul(squared, gc[unsafe_offset=t * (f + q)]), slope)
            for j in range(d):  # the variables
                var l = lengths[unsafe_offset=j]
                to[unsafe_offset=j] = dfma(part, ddiv(dsub(at[unsafe_offset=j], here[unsafe_offset=j]), dmul(l, l)), to[unsafe_offset=j])


@always_inline
def bo_front_sample(s: Int, a: QuadArgs, w: BW):
    """BC_FRONT_SAMPLE. Added to the gradients in sample s's two numbers, at i0 + s and i1 + s; the batches' weights at i5."""
    var samples = bw(w, W_S)
    var first = w[unsafe_offset=a.i0 + s]
    var second = w[unsafe_offset=a.i1 + s]
    for b in range(bw(w, W_B)):  # the batches
        var weight = w[unsafe_offset=a.i5 + b]
        first = dfma(weight, w[unsafe_offset=bw(w, W_GR) + b * samples + s], first)
        second = dfma(weight, w[unsafe_offset=bw(w, W_GT) + b * samples + s], second)
    w[unsafe_offset=a.i0 + s] = first
    w[unsafe_offset=a.i1 + s] = second


@always_inline
def bo_front_head(a: QuadArgs, w: BW):
    """BC_FRONT_HEAD. Added to the gradient in best_f, or (i0 the kind) in the knowledge gradient's largest mean; the weights at i5."""
    var at = bw(w, W_AB) + (AH_TOP if a.i0 == AK_KG else AH_BEST)
    var total = w[unsafe_offset=at]
    for b in range(bw(w, W_B)):  # the batches
        total = dfma(w[unsafe_offset=a.i5 + b], w[unsafe_offset=bw(w, W_GB) + b], total)
    w[unsafe_offset=at] = total


# ---------------------------------------------------------------- the front's own pull, its points one batch of F


@always_inline
def bo_factor_bar(u: Int, a: QuadArgs, w: BW):
    """BC_FACTOR_BAR. The gradients in front point u % F's mean of output u // F, into GM, and in its row of the factor, into BF; those that are given
    stand at i0 and i1. i2: F; i3: 1 for the knowledge gradient, whose largest mean's gradient stands at i4 and which has no factor."""
    var f = a.i2
    var m = bw(w, W_M)
    var o = u // f
    var i = u - o * f
    var mean = w[unsafe_offset=a.i0 + u]
    var row = w.unsafe_offset(bw(w, W_BF) + u * f)
    if a.i3 != 0:
        var sign = w[unsafe_offset=bw(w, W_HEAD) + AH_SIGN]
        var means = w.unsafe_offset(bw(w, W_MF))
        var where_best = 0
        for j in range(1, f):  # the front's points
            if dgt(dmul(sign, means[unsafe_offset=j]), dmul(sign, means[unsafe_offset=where_best])):
                where_best = j
        if where_best == i:
            mean = dfma(sign, w[unsafe_offset=a.i4], mean)
        w[unsafe_offset=bw(w, W_GM) + u] = mean
        return
    for e in range(f):  # the row
        row[unsafe_offset=e] = w[unsafe_offset=a.i1 + u * f + e] if e <= i else D64_ZERO
    var objective = dto_int(w[unsafe_offset=bw(w, W_HEAD) + AH_OBJECTIVE])
    var picks = w.unsafe_offset(bw(w, W_PICK))
    var normals = w.unsafe_offset(bw(w, W_ZF) + o * f)
    for s in range(bw(w, W_S)):  # the samples
        var pick = picks.unsafe_offset(s * (PK_SLOPES + m))
        var g = D64_ZERO
        if o == objective and dto_int(pick[unsafe_offset=PK_REF]) == i:
            g = pick[unsafe_offset=PK_ON_REF]
        if dto_int(pick[unsafe_offset=PK_TOP]) == i:
            g = dadd(g, pick[unsafe_offset=PK_SLOPES + o])
            if o == objective:
                mean = dadd(mean, pick[unsafe_offset=PK_ON_MEAN])
        if deq(g, D64_ZERO):
            continue
        mean = dadd(mean, g)
        var z = normals.unsafe_offset(s * m * f)
        for e in range(i + 1):  # the row
            row[unsafe_offset=e] = dfma(g, z[unsafe_offset=e], row[unsafe_offset=e])
    w[unsafe_offset=bw(w, W_GM) + u] = mean


@always_inline
def bo_phi(u: Int, a: QuadArgs, w: BW):
    """BC_PHI. Row u % F of Phi(L' Lb): 0 above the diagonal, half of it on it. i2: F."""
    var f = a.i2
    var o = u // f
    var i = u - o * f
    var l = w.unsafe_offset(bw(w, W_LF) + o * f * f)
    var bars = w.unsafe_offset(bw(w, W_BF) + o * f * f)
    var to = w.unsafe_offset(bw(w, W_T2) + u * f)
    for j in range(f):  # the row
        var t = D64_ZERO
        if j <= i:
            for e in range(i, f):  # the rows below
                t = dfma(l[unsafe_offset=e * f + i], bars[unsafe_offset=e * f + j], t)
            if j == i:
                t = dmul(D64_HALF, t)
        to[unsafe_offset=j] = t


@always_inline
def bo_left(u: Int, a: QuadArgs, w: BW):
    """BC_LEFT. L^-T of column u % F of it."""
    var f = a.i2
    var o = u // f
    var at = bw(w, W_T2) + o * f * f + u - o * f
    chol_backward_d64(w, bw(w, W_LF) + o * f * f, f, w, at, f, at, f)


@always_inline
def bo_right(u: Int, a: QuadArgs, w: BW):
    """BC_RIGHT. Row u % F of that times L^-1."""
    var f = a.i2
    var at = bw(w, W_T2) + u * f
    chol_backward_d64(w, bw(w, W_LF) + (u // f) * f * f, f, w, at, 1, at, 1)


@always_inline
def bo_even(u: Int, a: QuadArgs, w: BW):
    """BC_EVEN. Row u % F of its symmetric part, the gradient in the front's covariances."""
    var f = a.i2
    var o = u // f
    var i = u - o * f
    var from_ = w.unsafe_offset(bw(w, W_T2) + o * f * f)
    for j in range(f):  # the row
        w[unsafe_offset=bw(w, W_GC) + u * f + j] = dmul(D64_HALF, dadd(from_[unsafe_offset=i * f + j], from_[unsafe_offset=j * f + i]))
