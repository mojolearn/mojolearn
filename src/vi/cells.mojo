# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARITHMETIC of variational inference, one function a launch: `vi_cell` is what a host task's turn and a device thread
run (vi/column.mojo). The mathematics is in docs/families/vi.md; the order of the launches in vi/solve.mojo.

THE LOSS. A particle s has its noise e_s, its unconstrained numbers u_s = g(theta, e_s), x_s = T(u_s) and
  f_s = c log p(y | x_s) + log p(x_s) + log |dT/du| - log q(u_s),       c the rows over the minibatch's.
  Trace_ELBO            - mean of f_s
  TraceMeanField_ELBO   the same, the part of a site with a declared prior replaced by its divergence in closed form
  RenyiELBO             - log mean exp((1 - a) f_s) / (1 - a)
  TraceGraph_ELBO       - mean of f_s, its gradient by the score function
Each is differentiated through the draws with weights w_s: 1 / S, or for Renyi's the shares of the exponentials.

THE GRADIENT is formed in the parameters themselves (a scale, not its logarithm), a thread a parameter, out of what the
particles left: G_s = d log joint / du and the noise.
  mean field   loc: - sum w G            scale:   - sum w G e           - 1 / scale
  full rank    loc: the same             L_ij:    - sum w G_i e_j       - [i = j] / L_ii
  low rank     loc: the same             W_ik:    - sum w ((G + a)_i e_k - a_i (W' a)_k) - (Sigma^-1 W)_ik
                                         d_i:     - sum w ((G + a)_i e_(r + i) - a_i^2 d_i) - (Sigma^-1)_ii d_i
  a caller's   - sum w (the pull of the draw with G - d log q / dx, less d log q / d theta)
               by the score function - sum w (f_s - b_s) d log q / d theta, b_s the mean of the other particles' f
A SITE WITH A DECLARED PRIOR has it as a normal law of its unconstrained number: the lognormal law's density is that of log x
over x, and the map's Jacobian x takes the x away. Guides that draw x itself (AutoDelta, a caller's) keep it.

float32, a fixed sequence of seam operations; sums over the particles in ascending order. No allocation, no state."""
from bayes.common import F32P, add, div, dot4, ex, lg, mul, qnan, sq, sub
from checks.numerics import _nd_inf
from core.step_run import StepInts
from randstreams.stream import (
    RS_HALF_LOG_2PI, RandStream, rs_normal_at, rs_permutation_at, rs_stream_words, rs_uniform_at,
)
from sequence.opt_torch_body import torch_adam_element, torch_adam_scalars, torch_sgd_element
from vi.adjoint_cells import add_cell, aside_cell, curve_cell, most_cell, optimizer_pull_cell, reach_cell, shift_cell
from vi.program_cells import density_cell, draw_cell, hessian_cell, predict_cell, predict_pull_cell, pull_cell, tape_cell, value_cell
from vi.scale_cells import (
    column_cell, deviation_cell, differ_cell, gram_cell, gram_factor_cell, inverse_row_cell, laplace_out_cell, low_rank_density,
    nudge_cell, pivot_cell, project_cell, solve_cell, triangle_cell, turn_cell,
)
from vi.sites import site_map, site_pull
from vi.words import (
    AI_BATCH, AI_FULL, AI_LEN, AI_ROW, FLAG_RUN, GK_DELTA, GK_FULL, GK_LAPLACE, GK_LOW_RANK, GK_NORMAL, GK_PROGRAM, IP, LAW_LOGNORMAL,
    LAW_NONE, LS_GRAPH, LS_MEAN_FIELD, LS_RENYI, OP_ADAM, OP_CLIPPED_ADAM, OP_MOMENTUM, OP_SGD, SEED_HALF, SI_LAW, SI_LEN, SI_NU, SI_NX,
    SI_SUPPORT, SI_U, SI_X, VI_PURPOSE_DRAW, VI_PURPOSE_PREDICT, VI_PURPOSE_ROWS, VS_D, VS_ENTROPY, VS_HAS_PRIOR, VS_K, VS_KIND, VS_LEN,
    VS_LOSS, VS_MARGINAL, VS_N, VS_NA, VS_NATURAL, VS_NE, VS_NI, VS_OPTIM, VS_P, VS_RANK, VS_S, VS_SCORE, VS_STABLE, VS_X, tri_place, vs,
)
from vi.words import (
    VN_ALPHA, VN_B1, VN_B2, VN_CLIP, VN_EPS, VN_MOMENTUM, VN_RATE, VN_ROOT, VN_SCALE, VN_STEP, VO_ARGS, VO_AV, VO_BATCH, VO_BOUNDS, VO_BW,
    VO_C, VO_CHUNKS, VO_DG, VO_EPS, VO_FLAG, VO_FS, VO_FULL, VO_GA, VO_GIVEN, VO_GP, VO_GRAD, VO_GU, VO_GX, VO_KL, VO_LOSS, VO_LP,
    VO_LQ, VO_LQG, VO_LS, VO_NUM, VO_OM, VO_OUT, VO_PRIOR_LOC, VO_PRIOR_SCALE, VO_QV, VO_R1G, VO_R1V, VO_R2G, VO_R2V, VO_STATE, VO_U,
    VO_XS,
)
from vi.words import (
    ST_BACK, ST_BACK_PULL, ST_CHUNK, ST_COLUMN, ST_COPY, ST_COTANGENT, ST_COUNT, ST_DATA, ST_DENSITY, ST_DEVIATION, ST_DIFFER, ST_DRAW,
    ST_FILL, ST_FLAG, ST_GRAD, ST_HESSIAN, ST_JOINT, ST_KL, ST_LAPLACE_OUT, ST_LR_FACTOR, ST_LR_GRAM, ST_LR_PROJECT, ST_LR_ROW,
    ST_LR_SOLVE, ST_LR_TURN, ST_NATURAL, ST_NATURAL_SITE, ST_NOISE, ST_NUDGE, ST_PIVOT, ST_PLACE, ST_PREDICT, ST_PREDICT_PULL, ST_PULL,
    ST_ROWS, ST_SITE, ST_STATE_PULL, ST_STEP, ST_SUM, ST_TRIANGLE, ST_VALUE, ST_WEIGH,
)
from vi.words import ST_ADD, ST_ASIDE, ST_CURVE, ST_DEAL, ST_MOST, ST_MOVED, ST_OPT_PULL, ST_REACH, ST_SHIFT, ST_TAPE, VO_DEALT, VO_LOGS
from vi.words import ST_PARTS, VO_PARTS, WEIGH_RUN, weigh_runs

comptime _HALF = Float32(0.5)
comptime _NONE = Float32(0)
comptime _ONE = Float32(1)


@always_inline
def _at(spec: IP, w: F32P, place: Int) -> F32P:
    """The first word of a part."""
    return w.unsafe_offset(vs(spec, place))


@always_inline
def _less(v: Float32) -> Float32:
    return sub(_NONE, v)


@always_inline
def _finite(v: Float32) -> Bool:
    return v - v == Float32(0)


@always_inline
def _tri_row(t: Int) -> Int:
    """The row of a packed triangle's entry t: the root of 2 t, moved to where it belongs."""
    var i = Int(sq(Float32(2 * t)))
    while tri_place(i, 0) > t:  # small-loop(the root's rounding)
        i -= 1
    while tri_place(i + 1, 0) <= t:  # small-loop(the same)
        i += 1
    return i


@always_inline
def _is_scale(j: Int, spec: IP) -> Bool:
    """Whether parameter j is a scale, which the optimizer moves by its logarithm."""
    var kind = vs(spec, VS_KIND)
    var nd = vs(spec, VS_D)
    if j < nd:
        return False
    if kind == GK_NORMAL:
        return True
    if kind == GK_LOW_RANK:
        return j >= nd + nd * vs(spec, VS_RANK)
    if kind == GK_FULL:
        var i = _tri_row(j - nd)
        return tri_place(i, i) == j - nd
    return False


@always_inline
def _stream(spec: IP, w: F32P, q: StepInts, purpose: UInt32) -> RandStream:
    """The draws of one step: the seed the state holds, and the step's number, counted from 1 over the state's life."""
    var tail = _at(spec, w, VO_STATE).unsafe_offset(3 * vs(spec, VS_P))
    var step = Int(tail[unsafe_offset=0]) + q.a0 + 1
    return rs_stream_words(UInt32(Int(tail[unsafe_offset=1])), UInt32(Int(tail[unsafe_offset=2])), UInt32(step), purpose)


# ---------------------------------------------------------------- the parameters and the data


@always_inline
def _natural(j: Int, spec: IP, w: F32P):
    """ST_NATURAL. A scale out of its logarithm; every other parameter is its own."""
    var v = _at(spec, w, VO_STATE)[unsafe_offset=j]
    _at(spec, w, VO_C)[unsafe_offset=j] = ex(v) if _is_scale(j, spec) else v


@always_inline
def _map_site(k: Int, spec: IP, w: F32P, u: F32P, x: F32P) -> Float32:
    """Site k's part of a whole u as its part of a whole x; log |J|."""
    var row = spec.unsafe_offset(VS_LEN + k * SI_LEN)
    var bounds = _at(spec, w, VO_BOUNDS).unsafe_offset(2 * k)
    return site_map(vs(row, SI_SUPPORT), vs(row, SI_NU), bounds[unsafe_offset=0], bounds[unsafe_offset=1], u.unsafe_offset(vs(row, SI_U)),
                    x.unsafe_offset(vs(row, SI_X)))


@always_inline
def _pull_site(k: Int, spec: IP, w: F32P, u: F32P, x: F32P, gx: F32P, gu: F32P, jacobian: Bool):
    """Site k's part of J' gx."""
    var row = spec.unsafe_offset(VS_LEN + k * SI_LEN)
    var bounds = _at(spec, w, VO_BOUNDS).unsafe_offset(2 * k)
    var at_x = vs(row, SI_X)
    var at_u = vs(row, SI_U)
    site_pull(vs(row, SI_SUPPORT), vs(row, SI_NU), bounds[unsafe_offset=0], bounds[unsafe_offset=1], u.unsafe_offset(at_u),
              x.unsafe_offset(at_x), gx.unsafe_offset(at_x), gu.unsafe_offset(at_u), jacobian)


@always_inline
def _deal(b: Int, q: StepInts, spec: IP, w: F32P):
    """ST_DEAL. Row b of the minibatch: number b of a permutation of all the rows, drawn a step."""
    var row = Int(rs_permutation_at(_stream(spec, w, q, VI_PURPOSE_ROWS), UInt64(vs(spec, VS_N)), UInt64(b)))
    _at(spec, w, VO_DEALT).unsafe_bitcast[Int32]()[unsafe_offset=b] = Int32(row)


@always_inline
def _row_place(e: Int, spec: IP, w: F32P) -> Int:
    """Where number e of the minibatch stands among the data, by the rows that were dealt (`_deal`)."""
    var rows = spec.unsafe_offset(VS_LEN + vs(spec, VS_K) * SI_LEN)
    var i = 0
    while i + 1 < vs(spec, VS_NI) and e >= vs(rows, (i + 1) * AI_LEN + AI_BATCH):  # small-loop(the inputs of the data)
        i += 1
    var own = rows.unsafe_offset(i * AI_LEN)
    var each = vs(own, AI_ROW)
    var b = (e - vs(own, AI_BATCH)) // each
    var part = e - vs(own, AI_BATCH) - b * each
    var row = Int(_at(spec, w, VO_DEALT).unsafe_bitcast[Int32]()[unsafe_offset=b])
    return vs(own, AI_FULL) + row * each + part


@always_inline
def _noise(t: Int, q: StepInts, spec: IP, w: F32P):
    """ST_NOISE. Number t of the noise at place a2; a1: 1 for a predictive program's own; a3: 1 for uniform numbers."""
    var s = _stream(spec, w, q, VI_PURPOSE_PREDICT if q.a1 != 0 else VI_PURPOSE_DRAW)
    w[unsafe_offset=q.a2 + t] = rs_uniform_at(s, UInt64(t), _NONE, _ONE) if q.a3 != 0 else rs_normal_at(s, UInt64(t), _NONE, _ONE)


# ---------------------------------------------------------------- a particle


@always_inline
def _counts(i: Int, spec: IP, w: F32P) -> Bool:
    """Whether number i of a normal guide's draws stands in `_joint`'s density: of LS_MEAN_FIELD a declared site's stand in its divergence."""
    return vs(spec, VS_LOSS) != LS_MEAN_FIELD or vs(spec, VS_KIND) != GK_NORMAL or not (_at(spec, w, VO_PRIOR_SCALE)[unsafe_offset=i] > _NONE)


@always_inline
def _scale_of(i: Int, spec: IP, w: F32P) -> Float32:
    """The scale of number i's noise in a guide of independent numbers, or of a whole triangle (its diagonal)."""
    return _at(spec, w, VO_C)[unsafe_offset=vs(spec, VS_D) + (i if vs(spec, VS_KIND) == GK_NORMAL else tri_place(i, i))]


@always_inline
def _place(t: Int, spec: IP, w: F32P):
    """ST_PLACE. The unconstrained number i of particle s; with the first particle's, the logarithm of its scale (VO_LOGS)."""
    var nd = vs(spec, VS_D)
    var s = t // nd
    var i = t - s * nd
    var kind = vs(spec, VS_KIND)
    var c = _at(spec, w, VO_C)
    var e = _at(spec, w, VO_EPS).unsafe_offset(s * vs(spec, VS_NE))
    var v = c[unsafe_offset=i]
    if kind == GK_LAPLACE:
        pass
    elif vs(spec, VS_MARGINAL) != 0:
        v = add(v, mul(_at(spec, w, VO_DG)[unsafe_offset=i], e[unsafe_offset=0]))
    elif kind == GK_NORMAL:
        v = add(v, mul(c[unsafe_offset=nd + i], e[unsafe_offset=i]))
    elif kind == GK_FULL:
        v = add(v, dot4(c.unsafe_offset(nd + tri_place(i, 0)), e, i + 1))
    elif kind == GK_LOW_RANK:
        var r = vs(spec, VS_RANK)
        v = add(v, add(dot4(c.unsafe_offset(nd + i * r), e, r), mul(c[unsafe_offset=nd + nd * r + i], e[unsafe_offset=r + i])))
    _at(spec, w, VO_U)[unsafe_offset=t] = v
    if s == 0 and vs(spec, VO_LOGS) != 0 and _counts(i, spec, w):
        _at(spec, w, VO_LOGS)[unsafe_offset=i] = lg(_scale_of(i, spec, w))


@always_inline
def _site(t: Int, spec: IP, w: F32P):
    """ST_SITE. Site k of particle s: x, and log |J| as the site's part of the log joint until ST_BACK says otherwise. AutoDelta's
    particles are its parameters."""
    var nk = vs(spec, VS_K)
    var s = t // nk
    var k = t - s * nk
    var x = _at(spec, w, VO_XS).unsafe_offset(s * vs(spec, VS_X))
    if vs(spec, VS_KIND) == GK_DELTA:
        var row = spec.unsafe_offset(VS_LEN + k * SI_LEN)
        for e in range(vs(row, SI_X), vs(row, SI_X) + vs(row, SI_NX)):  # the site's numbers
            x[unsafe_offset=e] = _at(spec, w, VO_C)[unsafe_offset=e]
        _at(spec, w, VO_LS)[unsafe_offset=t] = _NONE
        return
    _at(spec, w, VO_LS)[unsafe_offset=t] = _map_site(k, spec, w, _at(spec, w, VO_U).unsafe_offset(s * vs(spec, VS_D)), x)


@always_inline
def _back(t: Int, spec: IP, w: F32P):
    """ST_BACK. Site k of particle s: the programs' gradients joined in x, and in u; the declared prior."""
    var nk = vs(spec, VS_K)
    var nd = vs(spec, VS_D)
    var nx = vs(spec, VS_X)
    var kind = vs(spec, VS_KIND)
    var s = t // nk
    var k = t - s * nk
    var row = spec.unsafe_offset(VS_LEN + k * SI_LEN)
    var at_x = vs(row, SI_X)
    var at_u = vs(row, SI_U)
    var law = vs(row, SI_LAW)
    var x = _at(spec, w, VO_XS).unsafe_offset(s * nx)
    var gx = _at(spec, w, VO_GX).unsafe_offset(s * nx)
    var scale = _at(spec, w, VO_NUM)[unsafe_offset=VN_SCALE]
    var likelihood = _at(spec, w, VO_R1G).unsafe_offset(s * nx)
    var prior = _at(spec, w, VO_R2G).unsafe_offset(s * nx)
    var has_prior = vs(spec, VS_HAS_PRIOR) != 0
    for e in range(at_x, at_x + vs(row, SI_NX)):  # the site's numbers
        var g = mul(scale, likelihood[unsafe_offset=e])
        if has_prior:
            g = add(g, prior[unsafe_offset=e])
        gx[unsafe_offset=e] = g
    var direct = kind == GK_DELTA or kind == GK_PROGRAM
    if not direct:
        _pull_site(k, spec, w, _at(spec, w, VO_U).unsafe_offset(s * nd), x, gx, _at(spec, w, VO_GU).unsafe_offset(s * nd), law == LAW_NONE)
    if law == LAW_NONE:
        if direct:
            _at(spec, w, VO_LS)[unsafe_offset=t] = _NONE
        return
    var total = _NONE
    if vs(spec, VS_LOSS) != LS_MEAN_FIELD or kind != GK_NORMAL:
        for i in range(vs(row, SI_NU)):  # the site's numbers: as many in x as in u
            var spread = _at(spec, w, VO_PRIOR_SCALE)[unsafe_offset=at_u + i]
            var own = x[unsafe_offset=at_x + i]
            var v = own
            if law == LAW_LOGNORMAL:
                v = lg(own) if direct else _at(spec, w, VO_U)[unsafe_offset=s * nd + at_u + i]
            var z = div(sub(v, _at(spec, w, VO_PRIOR_LOC)[unsafe_offset=at_u + i]), spread)
            total = sub(total, add(add(mul(_HALF, mul(z, z)), lg(spread)), RS_HALF_LOG_2PI))
            var g = _less(div(z, spread))
            if not direct:
                var gu = _at(spec, w, VO_GU).unsafe_offset(s * nd + at_u + i)
                gu[unsafe_offset=0] = add(gu[unsafe_offset=0], g)
                continue
            if law == LAW_LOGNORMAL:
                total = sub(total, v)
                g = div(sub(g, _ONE), own)
            gx[unsafe_offset=at_x + i] = add(gx[unsafe_offset=at_x + i], g)
    _at(spec, w, VO_LS)[unsafe_offset=t] = total


@always_inline
def _back_pull(t: Int, q: StepInts, spec: IP, w: F32P):
    """ST_BACK_PULL. J' of a gradient in x alone (VO_GX to VO_GU), site k of particle s; a0: AutoDelta's, whose u is the state's."""
    var nk = vs(spec, VS_K)
    var s = t // nk
    var k = t - s * nk
    var nx = vs(spec, VS_X)
    var nd = vs(spec, VS_D)
    var u = _at(spec, w, VO_STATE) if q.a0 != 0 else _at(spec, w, VO_U).unsafe_offset(s * nd)
    _pull_site(k, spec, w, u, _at(spec, w, VO_XS).unsafe_offset(s * nx), _at(spec, w, VO_GX).unsafe_offset(s * nx),
               _at(spec, w, VO_GU).unsafe_offset(s * nd), False)


@always_inline
def _normal_part(i: Int, e: Float32, spec: IP, w: F32P) -> Float32:
    """log N of number i, drawn as loc + scale e."""
    var log_scale = _at(spec, w, VO_LOGS)[unsafe_offset=i] if vs(spec, VO_LOGS) != 0 else lg(_scale_of(i, spec, w))
    return _less(add(add(mul(_HALF, mul(e, e)), log_scale), RS_HALF_LOG_2PI))


@always_inline
def _joint(s: Int, spec: IP, w: F32P):
    """ST_JOINT. Particle s's log joint and, but for a caller's guide, its log q."""
    var nk = vs(spec, VS_K)
    var nd = vs(spec, VS_D)
    var kind = vs(spec, VS_KIND)
    var lp = mul(_at(spec, w, VO_NUM)[unsafe_offset=VN_SCALE], _at(spec, w, VO_R1V)[unsafe_offset=s])
    if vs(spec, VS_HAS_PRIOR) != 0:
        lp = add(lp, _at(spec, w, VO_R2V)[unsafe_offset=s])
    for k in range(nk):  # the sites
        lp = add(lp, _at(spec, w, VO_LS)[unsafe_offset=s * nk + k])
    _at(spec, w, VO_LP)[unsafe_offset=s] = lp
    if kind == GK_PROGRAM:
        return
    var lq = _NONE
    var e = _at(spec, w, VO_EPS).unsafe_offset(s * vs(spec, VS_NE))
    if kind == GK_NORMAL or kind == GK_FULL:
        for i in range(nd):  # the particle's numbers
            if _counts(i, spec, w):
                lq = add(lq, _normal_part(i, e[unsafe_offset=i], spec, w))
    elif kind == GK_LOW_RANK:
        lq = sub(low_rank_density(s, spec, w), mul(Float32(nd), RS_HALF_LOG_2PI))
    _at(spec, w, VO_LQ)[unsafe_offset=s] = lq


@always_inline
def _divergence(k: Int, spec: IP, w: F32P):
    """ST_KL. The divergence of a declared site's guide from its prior, two normal laws of the unconstrained numbers."""
    var row = spec.unsafe_offset(VS_LEN + k * SI_LEN)
    var total = _NONE
    if vs(row, SI_LAW) != LAW_NONE:
        var c = _at(spec, w, VO_C)
        for i in range(vs(row, SI_U), vs(row, SI_U) + vs(row, SI_NU)):  # the site's numbers
            var spread = _at(spec, w, VO_PRIOR_SCALE)[unsafe_offset=i]
            var own = div(c[unsafe_offset=vs(spec, VS_D) + i], spread)
            var apart = div(sub(c[unsafe_offset=i], _at(spec, w, VO_PRIOR_LOC)[unsafe_offset=i]), spread)
            total = add(total, sub(mul(_HALF, sub(add(mul(own, own), mul(apart, apart)), _ONE)), lg(own)))
    _at(spec, w, VO_KL)[unsafe_offset=k] = total


# ---------------------------------------------------------------- the loss


# Of at most WEIGH_RUN particles `_weigh` does all of this by itself; of more, `_parts` does it a run of them a thread, and the runs'
# numbers are added (or the greatest taken) in their order.


@always_inline
def _greatest(at: F32P, count: Int) -> Float32:
    """The greatest of some numbers; one that is none stands."""
    var most = _less(_nd_inf())
    for k in range(count):  # the runs
        var v = at[unsafe_offset=k]
        if v > most or v != v:
            most = v
    return most


@always_inline
def _added(at: F32P, count: Int) -> Float32:
    var total = _NONE
    for k in range(count):  # the runs
        total = add(total, at[unsafe_offset=k])
    return total


@always_inline
def _gains(first: Int, end: Int, spec: IP, w: F32P) -> Float32:
    """The sum of f_s = log p - log q over particles first .. end - 1."""
    var total = _NONE
    for s in range(first, end):  # the particles
        total = add(total, sub(_at(spec, w, VO_LP)[unsafe_offset=s], _at(spec, w, VO_LQ)[unsafe_offset=s]))
    return total


@always_inline
def _shares(first: Int, end: Int, mean: Float32, spec: IP, w: F32P):
    """Those particles' weights, and for the score function each f_s beside the mean of the others."""
    var n = vs(spec, VS_S)
    var count = Float32(n)
    for s in range(first, end):  # the particles
        _at(spec, w, VO_OM)[unsafe_offset=s] = div(_ONE, count)
    if vs(spec, VS_LOSS) == LS_GRAPH:
        for s in range(first, end):  # the particles: each beside the mean of the others
            var f = sub(_at(spec, w, VO_LP)[unsafe_offset=s], _at(spec, w, VO_LQ)[unsafe_offset=s])
            _at(spec, w, VO_FS)[unsafe_offset=s] = f if n == 1 else mul(sub(f, mean), div(count, Float32(n - 1)))


@always_inline
def _renyi_logs(first: Int, end: Int, rest: Float32, spec: IP, w: F32P) -> Float32:
    """Renyi's loss: the logarithms of those particles' weights, and the greatest."""
    var most = _less(_nd_inf())
    for s in range(first, end):  # the particles
        var v = mul(rest, sub(_at(spec, w, VO_LP)[unsafe_offset=s], _at(spec, w, VO_LQ)[unsafe_offset=s]))
        _at(spec, w, VO_OM)[unsafe_offset=s] = v
        if v > most or v != v:
            most = v
    return most


@always_inline
def _renyi_weights(first: Int, end: Int, most: Float32, spec: IP, w: F32P) -> Float32:
    """The weights beside the greatest of all, and their sum."""
    var om = _at(spec, w, VO_OM)
    var total = _NONE
    for s in range(first, end):  # the particles
        var v = ex(sub(om[unsafe_offset=s], most))
        om[unsafe_offset=s] = v
        total = add(total, v)
    return total


@always_inline
def _renyi_shares(first: Int, end: Int, total: Float32, spec: IP, w: F32P):
    var om = _at(spec, w, VO_OM)
    for s in range(first, end):  # the particles
        om[unsafe_offset=s] = div(om[unsafe_offset=s], total)


@always_inline
def _parts(t: Int, q: StepInts, spec: IP, w: F32P):
    """ST_PARTS. Run t of WEIGH_RUN particles, before ST_WEIGH. a0 0: its sum, or Renyi's greatest logarithm; 1: Renyi's sum of weights; 2: the
    weights themselves."""
    var n = vs(spec, VS_S)
    var first = t * WEIGH_RUN
    var end = min(first + WEIGH_RUN, n)
    var runs = weigh_runs(n)
    var parts = _at(spec, w, VO_PARTS)
    if vs(spec, VS_LOSS) == LS_RENYI:
        if q.a0 == 0:
            parts[unsafe_offset=t] = _renyi_logs(first, end, sub(_ONE, _at(spec, w, VO_NUM)[unsafe_offset=VN_ALPHA]), spec, w)
        elif q.a0 == 1:
            parts[unsafe_offset=runs + t] = _renyi_weights(first, end, _greatest(parts, runs), spec, w)
        else:
            _renyi_shares(first, end, _added(parts.unsafe_offset(runs), runs), spec, w)
    elif q.a0 == 0:
        parts[unsafe_offset=t] = _gains(first, end, spec, w)
    else:
        _shares(first, end, div(_added(parts, runs), Float32(n)), spec, w)


@always_inline
def _weigh(q: StepInts, spec: IP, w: F32P):
    """ST_WEIGH. The loss of step a0, the particles' weights, and the step's own two numbers of Adam. One thread: a sum over the
    particles of a step, a number each, or over their runs (`_parts`)."""
    var n = vs(spec, VS_S)
    var loss = vs(spec, VS_LOSS)
    var num = _at(spec, w, VO_NUM)
    var count = Float32(n)
    var runs = weigh_runs(n)
    var parts = _at(spec, w, VO_PARTS)  # (read where there are several runs)
    var made: Float32
    if loss == LS_RENYI:
        var rest = sub(_ONE, num[unsafe_offset=VN_ALPHA])
        var most = _greatest(parts, runs) if runs > 1 else _renyi_logs(0, n, rest, spec, w)
        var total = _added(parts.unsafe_offset(runs), runs) if runs > 1 else _renyi_weights(0, n, most, spec, w)
        if runs == 1:
            _renyi_shares(0, n, total, spec, w)
        made = _less(div(add(most, sub(lg(total), lg(count))), rest))
    else:
        var mean = div(_added(parts, runs) if runs > 1 else _gains(0, n, spec, w), count)
        if runs == 1:
            _shares(0, n, mean, spec, w)
        made = _less(mean)
        if loss == LS_MEAN_FIELD and vs(spec, VS_KIND) == GK_NORMAL:
            for k in range(vs(spec, VS_K)):  # the sites
                made = add(made, _at(spec, w, VO_KL)[unsafe_offset=k])
    _at(spec, w, VO_LOSS)[unsafe_offset=q.a0] = made
    if vs(spec, VS_OPTIM) == OP_ADAM or vs(spec, VS_OPTIM) == OP_CLIPPED_ADAM:
        var t = Int(_at(spec, w, VO_STATE)[unsafe_offset=3 * vs(spec, VS_P)]) + q.a0 + 1
        var own = torch_adam_scalars(num[unsafe_offset=VN_STEP], num[unsafe_offset=VN_B1], num[unsafe_offset=VN_B2], t)
        num[unsafe_offset=VN_RATE] = own[4]
        num[unsafe_offset=VN_ROOT] = own[5]


@always_inline
def _program_term(j: Int, s: Int, spec: IP, w: F32P) -> Float32:
    """What particle s gives parameter j of a caller's guide: the derivative of f_s, or by the score function."""
    var np = vs(spec, VS_P)
    var slope = _NONE
    if vs(spec, VS_ENTROPY) != 0:
        slope = _at(spec, w, VO_LQG)[unsafe_offset=s * (np + vs(spec, VS_X)) + j]
    if vs(spec, VS_SCORE) != 0 and vs(spec, VS_ENTROPY) != 0:
        return mul(_at(spec, w, VO_FS)[unsafe_offset=s], slope)
    return sub(_at(spec, w, VO_GP)[unsafe_offset=s * np + j], slope)


@always_inline
def _gradient(j: Int, spec: IP, w: F32P):
    """ST_GRAD. The gradient of the loss in parameter j itself; or (VS_ENTROPY 0) the pull of the draws, whose weights are -1."""
    var nd = vs(spec, VS_D)
    var ne = vs(spec, VS_NE)
    var r = vs(spec, VS_RANK)
    var kind = vs(spec, VS_KIND)
    var entropy = vs(spec, VS_ENTROPY) != 0
    var marginal = vs(spec, VS_MARGINAL) != 0
    var c = _at(spec, w, VO_C)
    var gu = _at(spec, w, VO_GU)
    var eps = _at(spec, w, VO_EPS)
    # which number of u the parameter moves, and by which number of the noise
    var i = j
    var k = -1
    if kind == GK_NORMAL and j >= nd:
        i = j - nd
        k = i
    elif kind == GK_FULL and j >= nd:
        i = _tri_row(j - nd)
        k = j - nd - tri_place(i, 0)
    elif kind == GK_LOW_RANK and j >= nd + nd * r:
        i = j - nd - nd * r
        k = r + i
    elif kind == GK_LOW_RANK and j >= nd:
        i = (j - nd) // r
        k = j - nd - i * r
    # AutoDelta's own parameters are x
    var whole = kind == GK_DELTA and vs(spec, VS_NATURAL) != 0
    var width = vs(spec, VS_X) if whole else nd
    var from_x = _at(spec, w, VO_GX) if whole else gu
    var share = div(c[unsafe_offset=j], _at(spec, w, VO_DG)[unsafe_offset=i]) if marginal and k >= 0 else _NONE
    var total = _NONE
    for s in range(vs(spec, VS_S)):  # the particles
        var term: Float32
        if kind == GK_PROGRAM:
            term = _program_term(j, s, spec, w)
        else:
            term = from_x[unsafe_offset=s * width + i]
            if k >= 0 and marginal:
                term = mul(term, mul(share, eps[unsafe_offset=s]))
            elif k >= 0 and kind == GK_LOW_RANK and entropy:
                var a = _at(spec, w, VO_AV)[unsafe_offset=s * nd + i]
                term = mul(add(term, a), eps[unsafe_offset=s * ne + k])
                if k < r:
                    term = sub(term, mul(a, _at(spec, w, VO_QV)[unsafe_offset=s * r + k]))
                else:
                    term = sub(term, mul(mul(a, a), c[unsafe_offset=j]))
            elif k >= 0:
                term = mul(term, eps[unsafe_offset=s * ne + k])
        total = add(total, mul(_at(spec, w, VO_OM)[unsafe_offset=s], term))
    var g = _less(total)
    if entropy and k >= 0:
        if kind == GK_LOW_RANK:
            g = sub(g, _at(spec, w, VO_BW)[unsafe_offset=i * r + k] if k < r else mul(_at(spec, w, VO_DG)[unsafe_offset=i], c[unsafe_offset=j]))
        elif kind == GK_NORMAL or k == i:
            g = sub(g, div(_ONE, c[unsafe_offset=j]))
    if entropy and kind == GK_NORMAL and vs(spec, VS_LOSS) == LS_MEAN_FIELD:
        var spread = _at(spec, w, VO_PRIOR_SCALE)[unsafe_offset=i]
        if spread > _NONE:
            var apart = c[unsafe_offset=j] if k >= 0 else sub(c[unsafe_offset=i], _at(spec, w, VO_PRIOR_LOC)[unsafe_offset=i])
            g = add(g, div(apart, mul(spread, spread)))
    _at(spec, w, VO_GRAD)[unsafe_offset=j] = g


# ---------------------------------------------------------------- the optimizer


@always_inline
def _chunk(t: Int, spec: IP, w: F32P):
    """ST_CHUNK. 1 where a gradient of this run of parameters is not finite."""
    var bad = _NONE
    for j in range(t * FLAG_RUN, min((t + 1) * FLAG_RUN, vs(spec, VS_P))):  # a run of the parameters
        if not _finite(_at(spec, w, VO_GRAD)[unsafe_offset=j]):
            bad = _ONE
    _at(spec, w, VO_CHUNKS)[unsafe_offset=t] = bad


@always_inline
def _flag(q: StepInts, spec: IP, w: F32P):
    """ST_FLAG. 1 where step a0's loss and every gradient are finite. A step that is not taken answers no number for its loss, and is
    not counted: the count, which the later steps of the run add their places to, goes back by one, and the seed on by one, so that the
    next step, of the same number, draws anew."""
    var fine = _finite(_at(spec, w, VO_LOSS)[unsafe_offset=q.a0])
    for t in range((vs(spec, VS_P) + FLAG_RUN - 1) // FLAG_RUN):  # the runs of parameters
        if _at(spec, w, VO_CHUNKS)[unsafe_offset=t] != _NONE:
            fine = False
    _at(spec, w, VO_FLAG)[unsafe_offset=0] = _ONE if fine else _NONE
    if not fine:
        _at(spec, w, VO_LOSS)[unsafe_offset=q.a0] = qnan()
        var tail = _at(spec, w, VO_STATE).unsafe_offset(3 * vs(spec, VS_P))
        tail[unsafe_offset=0] = sub(tail[unsafe_offset=0], _ONE)
        var low = add(tail[unsafe_offset=1], _ONE)
        tail[unsafe_offset=1] = _NONE if low == Float32(SEED_HALF) else low


@always_inline
def _step(j: Int, spec: IP, w: F32P):
    """ST_STEP. The optimizer's step of parameter j (sequence/opt_torch_body.mojo, the one body of these updates)."""
    if vs(spec, VS_STABLE) != 0 and _at(spec, w, VO_FLAG)[unsafe_offset=0] == _NONE:
        return
    var np = vs(spec, VS_P)
    var state = _at(spec, w, VO_STATE)
    var num = _at(spec, w, VO_NUM)
    var g = _at(spec, w, VO_GRAD)[unsafe_offset=j]
    if _is_scale(j, spec):
        g = mul(g, _at(spec, w, VO_C)[unsafe_offset=j])
    var p = state[unsafe_offset=j]
    var m = state[unsafe_offset=np + j]
    var kind = vs(spec, VS_OPTIM)
    if kind == OP_SGD or kind == OP_MOMENTUM:
        var mass = num[unsafe_offset=VN_MOMENTUM] if kind == OP_MOMENTUM else _NONE
        var moved = torch_sgd_element[False](p, g, m, True, mass, _ONE, _NONE, False, _less(num[unsafe_offset=VN_STEP]))
        state[unsafe_offset=j] = moved[0]
        state[unsafe_offset=np + j] = moved[1]
        return
    if kind == OP_CLIPPED_ADAM:
        var most = num[unsafe_offset=VN_CLIP]
        if g > most:
            g = most
        elif g < _less(most):
            g = _less(most)
    var b1 = num[unsafe_offset=VN_B1]
    var b2 = num[unsafe_offset=VN_B2]
    var moved = torch_adam_element[False](
        p, g, m, state[unsafe_offset=2 * np + j], False, _NONE, _ONE, b1, sub(_ONE, b1), b2, sub(_ONE, b2),
        num[unsafe_offset=VN_ROOT], num[unsafe_offset=VN_EPS], num[unsafe_offset=VN_RATE])
    state[unsafe_offset=j] = moved[0]
    state[unsafe_offset=np + j] = moved[1]
    state[unsafe_offset=2 * np + j] = moved[2]


# ---------------------------------------------------------------- the pulls' ends


@always_inline
def _data(e: Int, spec: IP, w: F32P):
    """ST_DATA. The gradient of the loss in number e of the data an evaluation read, where the caller has that number."""
    var na = vs(spec, VS_NA)
    var total = _NONE
    for s in range(vs(spec, VS_S)):  # the particles
        total = add(total, mul(_at(spec, w, VO_OM)[unsafe_offset=s], _at(spec, w, VO_GA)[unsafe_offset=s * na + e]))
    var at = _row_place(e, spec, w) if vs(spec, VS_NI) > 0 else e
    _at(spec, w, VO_FULL)[unsafe_offset=at] = _less(mul(_at(spec, w, VO_NUM)[unsafe_offset=VN_SCALE], total))


@always_inline
def _summed(e: Int, spec: IP, w: F32P):
    """ST_SUM. A predictive program's gradient in number e of the data, over the samples."""
    var na = vs(spec, VS_NA)
    var total = _NONE
    for s in range(vs(spec, VS_S)):  # the samples
        total = add(total, _at(spec, w, VO_GA)[unsafe_offset=s * na + e])
    _at(spec, w, VO_FULL)[unsafe_offset=e] = total


@always_inline
def _state_pull(j: Int, q: StepInts, spec: IP, w: F32P):
    """ST_STATE_PULL. A gradient in the parameters as one in the state: a scale's by its logarithm, AutoDelta's through the sites'
    maps (ST_BACK_PULL before; a0: it was formed in the state's numbers already); 0 in the optimizer's other numbers."""
    var g = _NONE
    if j < vs(spec, VS_P):
        if vs(spec, VS_KIND) == GK_DELTA and q.a0 == 0:
            g = _at(spec, w, VO_GU)[unsafe_offset=j]
        else:
            g = _at(spec, w, VO_GIVEN)[unsafe_offset=j]
            if _is_scale(j, spec):
                g = mul(g, _at(spec, w, VO_C)[unsafe_offset=j])
    _at(spec, w, VO_OUT)[unsafe_offset=j] = g


@always_inline
def _cotangent(t: Int, spec: IP, w: F32P):
    """ST_COTANGENT. What a particle's draw is pulled with: d f_s / dx."""
    var nx = vs(spec, VS_X)
    var np = vs(spec, VS_P)
    var s = t // nx
    var e = t - s * nx
    _at(spec, w, VO_GU)[unsafe_offset=t] = sub(_at(spec, w, VO_GX)[unsafe_offset=t],
                                              _at(spec, w, VO_LQG)[unsafe_offset=s * (np + nx) + np + e])


# ---------------------------------------------------------------- the launches


@always_inline
def vi_cell[STAGE: Int](t: Int, q: StepInts, spec: IP, plan: F32P, w: F32P, scr: F32P):
    """Unit t of the launch STAGE (vi/words.mojo ST_*)."""
    comptime if STAGE == ST_NATURAL:
        _natural(t, spec, w)
    elif STAGE == ST_NATURAL_SITE:
        _ = _map_site(t, spec, w, _at(spec, w, VO_STATE), _at(spec, w, VO_C))
    elif STAGE == ST_ROWS:
        _at(spec, w, VO_BATCH)[unsafe_offset=t] = _at(spec, w, VO_ARGS)[unsafe_offset=_row_place(t, spec, w)]
    elif STAGE == ST_DEAL:
        _deal(t, q, spec, w)
    elif STAGE == ST_NOISE:
        _noise(t, q, spec, w)
    elif STAGE == ST_PLACE:
        _place(t, spec, w)
    elif STAGE == ST_SITE:
        _site(t, spec, w)
    elif STAGE == ST_VALUE:
        value_cell(t, q, spec, plan, w, scr)
    elif STAGE == ST_BACK:
        _back(t, spec, w)
    elif STAGE == ST_BACK_PULL:
        _back_pull(t, q, spec, w)
    elif STAGE == ST_JOINT:
        _joint(t, spec, w)
    elif STAGE == ST_KL:
        _divergence(t, spec, w)
    elif STAGE == ST_WEIGH:
        _weigh(q, spec, w)
    elif STAGE == ST_GRAD:
        _gradient(t, spec, w)
    elif STAGE == ST_CHUNK:
        _chunk(t, spec, w)
    elif STAGE == ST_FLAG:
        _flag(q, spec, w)
    elif STAGE == ST_STEP:
        _step(t, spec, w)
    elif STAGE == ST_COUNT:
        var at = _at(spec, w, VO_STATE).unsafe_offset(3 * vs(spec, VS_P))
        at[unsafe_offset=0] = add(at[unsafe_offset=0], Float32(q.a0))
    elif STAGE == ST_LR_GRAM:
        gram_cell(t, spec, w)
    elif STAGE == ST_LR_FACTOR:
        gram_factor_cell(spec, w)
    elif STAGE == ST_LR_ROW:
        inverse_row_cell(t, spec, w)
    elif STAGE == ST_LR_PROJECT:
        project_cell(t, spec, w)
    elif STAGE == ST_LR_SOLVE:
        solve_cell(t, spec, w)
    elif STAGE == ST_LR_TURN:
        turn_cell(t, spec, w)
    elif STAGE == ST_DRAW:
        draw_cell(t, spec, plan, w, scr)
    elif STAGE == ST_DENSITY:
        density_cell(t, spec, plan, w, scr)
    elif STAGE == ST_PULL:
        pull_cell(t, spec, plan, w, scr)
    elif STAGE == ST_COTANGENT:
        _cotangent(t, spec, w)
    elif STAGE == ST_HESSIAN:
        hessian_cell(t, q, spec, plan, w, scr)
    elif STAGE == ST_TAPE:
        tape_cell(t, q, spec, plan, w)
    elif STAGE == ST_PARTS:
        _parts(t, q, spec, w)
    elif STAGE == ST_DIFFER:
        differ_cell(t, spec, w)
    elif STAGE == ST_PIVOT:
        pivot_cell(q, spec, w)
    elif STAGE == ST_COLUMN:
        column_cell(t, q, spec, w)
    elif STAGE == ST_TRIANGLE:
        triangle_cell(t, spec, w)
    elif STAGE == ST_NUDGE:
        nudge_cell(t, q, spec, w)
    elif STAGE == ST_LAPLACE_OUT:
        laplace_out_cell(t, spec, w)
    elif STAGE == ST_DATA:
        _data(t, spec, w)
    elif STAGE == ST_FILL:
        w[unsafe_offset=q.a0 + t] = Float32(q.a1)
    elif STAGE == ST_COPY:
        w[unsafe_offset=q.a1 + t] = w[unsafe_offset=q.a0 + t]
    elif STAGE == ST_DEVIATION:
        deviation_cell(t, spec, w)
    elif STAGE == ST_PREDICT:
        predict_cell(t, spec, plan, w, scr)
    elif STAGE == ST_PREDICT_PULL:
        predict_pull_cell(t, spec, plan, w, scr)
    elif STAGE == ST_SUM:
        _summed(t, spec, w)
    elif STAGE == ST_STATE_PULL:
        _state_pull(t, q, spec, w)
    elif STAGE == ST_ASIDE:
        aside_cell(t, q, spec, w)
    elif STAGE == ST_MOVED:
        var slope = _at(spec, w, VO_GRAD)[unsafe_offset=t]
        w[unsafe_offset=q.a0 + t] = mul(slope, _at(spec, w, VO_C)[unsafe_offset=t]) if _is_scale(t, spec) else slope
    elif STAGE == ST_OPT_PULL:
        optimizer_pull_cell(t, q, spec, w)
    elif STAGE == ST_MOST:
        most_cell(t, q, spec, w)
    elif STAGE == ST_REACH:
        reach_cell(spec, w)
    elif STAGE == ST_SHIFT:
        shift_cell(t, q, spec, w)
    elif STAGE == ST_CURVE:
        curve_cell(t, q, spec, w)
    elif STAGE == ST_ADD:
        add_cell(t, q, w)
