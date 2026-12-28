# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Ridge with non-negative coefficients (`positive=True`; lane w708): the one body of RidgeClassifier's and Ridge's.

scikit-learn 1.9.1 (sklearn/linear_model/_ridge.py `_solve_lbfgs`) minimizes, per target,
    f(w) = |y - X w|^2 / 2 + alpha |w|^2 / 2   subject to w >= 0
by L-BFGS-B on the centred data, stopped when no projected gradient exceeds `tol`, after at most `max_iter`
iterations. Here the same problem is solved over the statistics the ridge fit has already formed, the centred Gram G
and X'y = b (x_linear/ridge.mojo), by block principal pivoting (Kim and Park 2011, "Fast nonnegative matrix
factorization", section 4; Judice and Pires 1994): a set of coefficients is held at zero, the others solve
(G + alpha I) w = b on their own block, and the coefficients that break a condition change sides:
    a free coefficient below 0; a held one whose gradient (G w - b)_j is below -tol.
None breaks one: w is the minimizer (the problem is strictly convex). All of them change at once while their number
falls (NN_SPARE tries without a new least), otherwise the last one alone (Murty's rule, which cannot cycle). The free
block is factored as the d x d matrix whose held rows and columns are the identity's, by the family's one Cholesky
(`t_cholesky`), so the host runs the team of one and a device one block of threads a target, the same words.

`max_iter` bounds the pivoting steps (each one factor and one solve; L-BFGS-B's iterations are matrix-vector
products), `tol` is the gradient test, widened to the rounding of a float32 gradient: NN_REL times the sum of its
terms' sizes, without which a gradient of a large Gram, which rounding alone moves by more than tol, would never pass.
A fit cut by max_iter keeps its last solve with the negative coefficients at zero (scikit-learn warns and keeps
L-BFGS-B's last point).

A free block float32 cannot be trusted with (x_linear/ridge.mojo `chol_trusted`'s test) goes to the float-float
statistics, as the unconstrained fit does (`nn_ff_step`, whose arithmetic is another operation: 48-bit pairs, its own
factor; the pivoting rule is the shared `nn_pivot`).

No launch, allocation or thread here: x_linear/ridge_host.mojo runs the targets on the host's cores,
x_linear/ridge_grid.mojo and x_linear/device.mojo on the device.
"""
from x_decomp.ops import FP, fa, fs, fm, fmad, fabs, ld, st, i2f, chol_solve
from x_decomp.ff import ff_ld, ff_st, ff_of, ff_add, ff_add_f, ff_sub, ff_mul, ff_f32, ff_cholesky, ff_chol_solve
from x_linear.team import Team
from x_linear.tops import t_cholesky
from x_linear.ridge import RIDGE_FF_GATE

#: a target's state after a step (the first control word)
comptime NN_RUN = 0
comptime NN_DONE = 1
comptime NN_UNTRUSTED = 2
comptime NN_CUT = 3
#: control words: [state, steps done, fewest breaches so far, tries left before the single change, 1 once the target's
#: free block was singular without a penalty (`nn_ff_step`)]
comptime NN_CTL = 5
#: 2^-30 of a column's own diagonal word of the Gram: its penalty in a singular free block without one. The minimizer
#: is then not unique and this one is the shortest with every column at its own length, to about 1e-9 of its size (far
#: above float-float's 2^-48)
comptime NN_FF_FLOOR = Float32(9.313225746154785e-10)
#: 2^-36: a float-float pivot of a block without a penalty below this share of its diagonal word is the rounding of a
#: zero one (dependent columns leave about 2^-46 of either sign): the block is singular. The floor's own pivots, 2^-30,
#: are above it
comptime NN_FF_GATE = Float32(1.4551915228366852e-11)
#: block changes allowed without a new least count (Kim and Park's 3)
comptime NN_SPARE = 3
#: 2^-18: thirty-two float32 roundings of a gradient's terms
comptime NN_REL = Float32(3.814697265625e-06)
#: 2^-36: the same for the float-float gradient, whose words are rounded once
comptime NN_FF_REL = Float32(1.4551915228366852e-11)
#: the pivoting steps one device launch runs before the host reads the targets' states
comptime NN_LAUNCH_STEPS = 4


@always_inline
def nn_words(d: Int) -> Int:
    """Scratch words of one target: the factor d*d | w d | held d (1: held at zero) | breach d | control NN_CTL.
    Zeros start it (every coefficient free: the unconstrained solution)."""
    return d * d + 3 * d + NN_CTL


@always_inline
def nn_ff_words(d: Int) -> Int:
    """Scratch words of one float-float target: the factor's pairs 2 d*d | w's pairs 2 d | held d | breach d |
    control NN_CTL."""
    return 2 * d * d + 4 * d + NN_CTL


@always_inline
def nn_control(s: FP, d: Int) -> FP:
    """The control words of a target's `nn_words` scratch."""
    return s.unsafe_offset(d * d + 3 * d)


@always_inline
def nn_ff_control(s: FP, d: Int) -> FP:
    return s.unsafe_offset(2 * d * d + 4 * d)


def nn_pivot(held: FP, breach: FP, ctl: FP, d: Int, cap: Int) -> Int:
    """The end of one step (see the module note): no breach ends the target, the cap cuts it, otherwise the breaches
    change sides. Returns, and keeps in the control words, the target's state."""
    var count = 0
    var last = 0
    for j in range(d):  # small-loop(one step's breaches)
        if ld(breach, j) != Float32(0):
            count += 1
            last = j
    var steps = Int(ld(ctl, 1)) + 1
    st(ctl, 1, i2f(steps))
    var state = NN_RUN
    if count == 0:
        state = NN_DONE
    elif steps >= cap:
        state = NN_CUT
    st(ctl, 0, i2f(state))
    if state != NN_RUN:
        return state
    var fewest = d + 1 if steps == 1 else Int(ld(ctl, 2))
    var spare = NN_SPARE if steps == 1 else Int(ld(ctl, 3))
    var single = False
    if count < fewest:
        fewest = count
        spare = NN_SPARE
    elif spare > 0:
        spare -= 1
    else:
        single = True
    st(ctl, 2, i2f(fewest))
    st(ctl, 3, i2f(spare))
    if single:
        st(held, last, fs(Float32(1), ld(held, last)))
        return state
    for j in range(d):  # small-loop(one step's changes)
        if ld(breach, j) != Float32(0):
            st(held, j, fs(Float32(1), ld(held, j)))
    return state


def nn_step(t: Team, g: FP, b: FP, d: Int, alpha: Float32, tol: Float32, cap: Int, s: FP) -> Int:
    """One pivoting step of one target on a team: g the centred Gram (d x d, its lower triangle read), b its X'y, s its
    `nn_words` scratch (largest index written nn_words(d) - 1). Every value is one thread's; the state is the lead's,
    in every thread."""
    var wo = d * d
    var held = s.unsafe_offset(wo + d)
    var breach = s.unsafe_offset(wo + 2 * d)
    var ctl = nn_control(s, d)
    for c in range(t.tid, d * d, t.nt):
        var j = c // d
        var k = c - j * d
        var v = Float32(1) if j == k else Float32(0)
        if ld(held, j) == Float32(0) and ld(held, k) == Float32(0):
            v = ld(g, c)
            if j == k:
                v = fa(v, alpha)
        st(s, c, v)
    t.sync()
    var ok = t_cholesky(t, s, 0, d)
    var trusted = 0
    if t.lead():
        trusted = 1 if ok else 0
        if ok:
            # x_linear/ridge.mojo `chol_trusted` over the free block
            for j in range(d):  # small-loop(one factor's pivots)
                var lj = ld(s, j * d + j)
                if ld(held, j) == Float32(0) and fm(lj, lj) < fm(fa(ld(g, j * d + j), alpha), RIDGE_FF_GATE):
                    trusted = 0
        if trusted == 1:
            for j in range(d):  # small-loop(one right-hand side)
                st(s, wo + j, ld(b, j) if ld(held, j) == Float32(0) else Float32(0))
            chol_solve(s, 0, d, s, wo)
        else:
            st(ctl, 0, i2f(NN_UNTRUSTED))
    if t.bcast_int(trusted, 1) == 0:
        return NN_UNTRUSTED
    for j in range(t.tid, d, t.nt):
        var bad = False
        if ld(held, j) == Float32(0):
            bad = ld(s, wo + j) < Float32(0)
        else:
            # a held coefficient is 0, so its penalty term is too
            var grad = fs(Float32(0), ld(b, j))
            var size = fabs(ld(b, j))
            for k in range(d):
                var term = fm(ld(g, j * d + k) if k <= j else ld(g, k * d + j), ld(s, wo + k))
                grad = fa(grad, term)
                size = fa(size, fabs(term))
            bad = fa(grad, fmad(NN_REL, size, tol)) < Float32(0)
        st(breach, j, Float32(1) if bad else Float32(0))
    t.sync()
    var state = NN_RUN
    if t.lead():
        state = nn_pivot(held, breach, ctl, d, cap)
    return t.bcast_int(state, 2)


def nn_take(s: FP, d: Int, tt: Int, t_n: Int, fi: Bool, xm: FP, ym: Float32, res: FP):
    """Target tt's coefficients (its last solve, the held and any negative one 0) and intercept into the fit's result
    words, by `_ridge_solve_best`'s chain."""
    var wo = d * d
    var acc = Float32(0)
    for j in range(d):
        var w = ld(s, wo + j)
        if not (w > Float32(0)):
            w = Float32(0)
        st(res, tt * d + j, w)
        acc = fmad(ld(xm, j), w, acc)
    st(res, t_n * d + tt, fs(ym, acc) if fi else Float32(0))


def nn_ff_step(d: Int, t_n: Int, tt: Int, alpha: Float32, tol: Float32, cap: Int, st_h: FP, st_l: FP, s: FP) -> Int:
    """`nn_step` in float-float over x_linear/ridge.mojo `ridge_ff_unit`'s statistics (st_h / st_l: [xm d | ym T]
    [G d*d] [X'Y d*T]), one thread a target; s its `nn_ff_words` scratch. NN_UNTRUSTED: float-float cannot factor the
    free block either.

    Without a penalty (alpha 0: LinearRegression, or Ridge(alpha=0)) dependent columns leave a singular block. It is
    then solved, and every later step of the target too, with NN_FF_FLOOR of each column's own diagonal word as its
    penalty (lane w849): scipy's nnls, which scikit-learn's LinearRegression runs, answers such data as well. Its own,
    not the largest one's (lane w859): that share of a large column's outweighs the whole diagonal of a column 2^-15 of
    its size, whose coefficient it pressed to 0 for the dependence of two others."""
    var gofs = d + t_n
    var xofs = gofs + d * d
    var fh = s
    var fl = s.unsafe_offset(d * d)
    var wh = s.unsafe_offset(2 * d * d)
    var wl = wh.unsafe_offset(d)
    var held = wl.unsafe_offset(d)
    var breach = held.unsafe_offset(d)
    var ctl = nn_ff_control(s, d)
    var factored = False
    for _ in range(2):  # small-loop(the block as it is; once more with the floor when it is singular without a penalty)
        var floored = ld(ctl, 4) != Float32(0)
        for c in range(d * d):
            var j = c // d
            var k = c - j * d
            var v = ff_of(Float32(1) if j == k else Float32(0))
            if ld(held, j) == Float32(0) and ld(held, k) == Float32(0):
                v = ff_ld(st_h, st_l, gofs + c)
                if j == k:
                    var lift = alpha
                    if floored:
                        lift = fm(v.hi, NN_FF_FLOOR) if v.hi > Float32(0) else Float32(1)
                    v = ff_add_f(v, lift)
            ff_st(fh, fl, c, v)
        factored = ff_cholesky(fh, fl, d)
        if factored and alpha == Float32(0) and ld(ctl, 4) == Float32(0):
            for j in range(d):  # small-loop(one factor's pivots, as `nn_step` tests the float32 factor's)
                var lj = ld(fh, j * d + j)
                if ld(held, j) == Float32(0) and fm(lj, lj) < fm(ld(st_h, gofs + j * d + j), NN_FF_GATE):
                    factored = False
        if factored or alpha != Float32(0) or ld(ctl, 4) != Float32(0):
            break
        st(ctl, 4, Float32(1))
    if not factored:
        st(ctl, 0, i2f(NN_UNTRUSTED))
        return NN_UNTRUSTED
    for j in range(d):
        ff_st(wh, wl, j, ff_ld(st_h, st_l, xofs + j * t_n + tt) if ld(held, j) == Float32(0) else ff_of(Float32(0)))
    ff_chol_solve(fh, fl, d, wh, wl)
    for j in range(d):
        var bad = False
        if ld(held, j) == Float32(0):
            bad = ff_f32(ff_ld(wh, wl, j)) < Float32(0)
        else:
            var grad = ff_sub(ff_of(Float32(0)), ff_ld(st_h, st_l, xofs + j * t_n + tt))
            var size = fabs(ff_f32(grad))
            for k in range(d):
                var term = ff_mul(ff_ld(st_h, st_l, gofs + j * d + k), ff_ld(wh, wl, k))
                grad = ff_add(grad, term)
                size = fa(size, fabs(ff_f32(term)))
            bad = fa(ff_f32(grad), fmad(NN_FF_REL, size, tol)) < Float32(0)
        st(breach, j, Float32(1) if bad else Float32(0))
    return nn_pivot(held, breach, ctl, d, cap)


def nn_ff_take(d: Int, t_n: Int, tt: Int, fi: Bool, st_h: FP, st_l: FP, s: FP, res: FP):
    """`nn_take` of a float-float target, by `ridge_ff_solve`'s chain."""
    var wh = s.unsafe_offset(2 * d * d)
    var wl = wh.unsafe_offset(d)
    var acc = ff_of(Float32(0))
    for j in range(d):
        var w = ff_ld(wh, wl, j)
        if not (ff_f32(w) > Float32(0)):
            w = ff_of(Float32(0))
        st(res, tt * d + j, ff_f32(w))
        acc = ff_add(acc, ff_mul(ff_ld(st_h, st_l, j), w))
    st(res, t_n * d + tt, ff_f32(ff_sub(ff_ld(st_h, st_l, d + tt), acc)) if fi else Float32(0))
