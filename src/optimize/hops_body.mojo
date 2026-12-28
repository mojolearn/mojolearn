# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize's two random walks with local searches (lane w750, 2026-12-23): `basinhopping`
(scipy/optimize/_basinhopping.py) and `dual_annealing` (_dual_annealing.py), statement for statement, one whole walk per
unit (a start) on both columns (optimize/search_cells.mojo). A walk is a chain, each step reading the last; the
independent units of a call are its starts. Float32. The local searches are minimize's bodies, called and not copied:
BFGS (optimize/min_methods_body.mojo) and L-BFGS-B (optimize/min_body.mojo); basinhopping's others in
optimize/hop_local_body.mojo.

THE DRAWS are the library's Philox streams (randstreams/stream.mojo): start t reads stream (HOP_STREAM or ANNEAL_STREAM,
t) of the seed, a word a draw in the order the walk asks (a normal takes two), so a walk is the same on every column.

THE PINNED DECISIONS:
  H1 annealing's fixed numbers (the visiting distribution's, which need the gamma function) are computed once on the
     host in float64 and handed over as float32 words.
  H2 a visit that is a NaN (0 / 0 of the visiting formula) is no visit: 0.
  H3 `fmod` is exact: the divisor's largest power-of-two multiple is taken away until none is left.
  H4 scipy's `K < 90 n` branch of annealing's local search never runs (K is 100 n), so it is not written."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from core.width_words import uexp, ulog
from optimize.hop_free_body import hop_free_search
from optimize.hop_local_body import hop_local_search
from optimize.linalg_body import PF, PI, opt_abs, opt_is_nan, opt_min
from optimize.min_body import _opt_lbfgs, opt_min_scratch
from optimize.min_methods_body import _opt_bfgs, opt_line_scratch
from optimize.usermodel_objective import OBJ_USER
from optimize.words import (
    MI_FUN, MI_NFEV, MI_STATUS, MIN_SUCCESS, MM_SUCCESS, XF_LEN, XI_FUN, XI_LEN, XI_NFEV, XI_NJEV, XI_STATUS,
)
from randstreams.stream import RandStream, rs_block, rs_normal_words, rs_stream_words, rs_u32_at, rs_unit, rs_word
from usermodel.arith import upow
from usermodel.eval import um_value

comptime HOP_STREAM = UInt32(0xD2000000)
comptime ANNEAL_STREAM = UInt32(0xD3000000)
comptime HOP_MAXCOR = 10   # L-BFGS-B's pairs and line-search trials, scipy's defaults
comptime HOP_MAXLS = 20

# ---- the call's ints
comptime HQ_N = 0
comptime HQ_PLAN = 1
comptime HQ_SLOTS = 2
comptime HQ_X0 = 3          # the starts' words in `a` (annealing: 0, a drawn start)
comptime HQ_BOUNDS = 4      # lb (n) then ub (n) in `a`
comptime HQ_ITER = 5        # niter, or maxiter
comptime HQ_SUCCESS = 6     # niter_success
comptime HQ_INTERVAL = 7
comptime HQ_LOCAL_ITER = 8  # the local search's maxiter
comptime HQ_SEED_LO = 9
comptime HQ_SEED_HI = 10
comptime HQ_MAXFUN = 11     # annealing
comptime HQ_NO_LOCAL = 12
comptime HQ_LEN = 13        # then, for HOP_LINE and HOP_TRUST, the local method's block (optimize/words.mojo MW_*)
# ---- the local searches one kernel holds (`hop_unit`)
comptime HOP_LBFGS = 0
comptime HOP_BFGS = 1
comptime HOP_LINE = 2       # Nelder-Mead, SLSQP, CG, Newton-CG, Powell, TNC (optimize/hop_local_body.mojo, lane w787)
comptime HOP_TRUST = 3      # dogleg, trust-ncg, trust-krylov, trust-exact, trust-constr
comptime HOP_COBYLA = 4     # and COBYQA (optimize/hop_free_body.mojo), a kernel each: the block is where theirs starts in
comptime HOP_COBYQA = 5     # `a`, then its ints (optimize/free_body.mojo FQ_*)
# ---- its floats: the first XF_LEN words of `a` are BFGS's settings (optimize/words.mojo XF_*), then
comptime HF_T = XF_LEN           # basinhopping's T; annealing's initial_temp
comptime HF_STEP = XF_LEN + 1
comptime HF_TARGET = XF_LEN + 2
comptime HF_FACTOR = XF_LEN + 3
comptime HF_GTOL = XF_LEN + 4    # L-BFGS-B's two tolerances
comptime HF_FTOL = XF_LEN + 5
comptime HF_VISIT = XF_LEN + 6   # annealing
comptime HF_ACCEPT = XF_LEN + 7
comptime HF_RESTART = XF_LEN + 8
comptime HF_T1 = XF_LEN + 9      # 2^(visit - 1) - 1
comptime HF_FACTOR4 = XF_LEN + 10
comptime HF_FACTOR6 = XF_LEN + 11
comptime HF_LEN = XF_LEN + 12
# ---- one start's answer in `s`: x (n), the gradient at x (n; basinhopping), these words
comptime HI_FUN = 0
comptime HI_NIT = 1
comptime HI_NFEV = 2
comptime HI_NJEV = 3
comptime HI_FAILURES = 4
comptime HI_OK = 5
comptime HI_CODE = 6       # HOP_* / ANNEAL_*
comptime HI_LEN = 7
comptime HOP_DONE = 0
comptime HOP_SETTLED = 1
comptime ANNEAL_MAXITER = 0
comptime ANNEAL_MAXFUN = 1        # reached during annealing
comptime ANNEAL_MAXFUN_LOCAL = 2  # during a local search
comptime ANNEAL_MAXFUN_DUAL = 3   # during the local search after a long stall
comptime ANNEAL_NO_START = 4      # no finite value at 1000 drawn starts

comptime _TAIL = Float32(1.0e8)
comptime _MIN_VISIT = Float32(1.0e-10)


@always_inline
def hop_row(n: Int) -> Int:
    return 2 * n + HI_LEN


@always_inline
def hop_scratch(n: Int, slots: Int, bfgs: Bool) -> Int:
    """One walk's scratch: 5 n-vectors, the local search's info, its inverse Hessian (BFGS), its own words."""
    var m = 2 * slots
    if bfgs:
        return 5 * n + XI_LEN + n * n + opt_line_scratch(n, m)
    return 5 * n + XI_LEN + opt_min_scratch(n, m, HOP_MAXCOR, 0, True)


@always_inline
def _copy(dst: PF, src: PF, n: Int):
    for j in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=j] = src[unsafe_offset=j]


@always_inline
def _local[LOCAL: Int](x: PF, g: PF, a: PF, q: PI, ws: PF, mut f: Float32, mut nfev: Int, mut njev: Int) -> Bool:
    """One local search from x (in place), its gradient in g, its value in f; whether it succeeded. ws: XI_LEN words, then
    the method's."""
    var n = Int(q[unsafe_offset=HQ_N])
    var m = 2 * Int(q[unsafe_offset=HQ_SLOTS])
    var plan = a.unsafe_offset(Int(q[unsafe_offset=HQ_PLAN]))
    var info = ws
    var maxiter = Int(q[unsafe_offset=HQ_LOCAL_ITER])
    comptime if LOCAL >= HOP_LINE:
        var ok: Bool
        comptime if LOCAL >= HOP_COBYLA:
            ok = hop_free_search[LOCAL == HOP_COBYLA](x, g, a.unsafe_offset(Int(q[unsafe_offset=HQ_LEN])), q.unsafe_offset(HQ_LEN + 1), ws)
        else:
            ok = hop_local_search[LOCAL == HOP_TRUST](x, g, plan, a, q.unsafe_offset(HQ_LEN), a.unsafe_offset(Int(q[unsafe_offset=HQ_BOUNDS])), ws)
        f = ws[unsafe_offset=0]
        nfev += Int(ws[unsafe_offset=1])
        njev += Int(ws[unsafe_offset=2])
        return ok
    elif LOCAL == HOP_BFGS:
        var H = ws.unsafe_offset(XI_LEN)
        _opt_bfgs(x, n, OBJ_USER, plan, plan, m, Float32(0), maxiter, a, H.unsafe_offset(n * n), g, H, False, info)
        f = info[unsafe_offset=XI_FUN]
        nfev += Int(info[unsafe_offset=XI_NFEV])
        njev += Int(info[unsafe_offset=XI_NJEV])
        return Int(info[unsafe_offset=XI_STATUS]) == MM_SUCCESS
    else:
        _opt_lbfgs[True](x, n, OBJ_USER, plan, plan, m, Float32(0), maxiter, HOP_MAXCOR, HOP_MAXLS, 15000, a[unsafe_offset=HF_GTOL],
                         a[unsafe_offset=HF_FTOL], ws.unsafe_offset(XI_LEN), g, info, a, Int(q[unsafe_offset=HQ_BOUNDS]))
        f = info[unsafe_offset=MI_FUN]
        nfev += Int(info[unsafe_offset=MI_NFEV])
        njev += Int(info[unsafe_offset=MI_NFEV])
        return Int(info[unsafe_offset=MI_STATUS]) == MIN_SUCCESS


# ---------------------------------------------------------------- basinhopping


@always_inline
def hop_unit[LOCAL: Int](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t of basinhopping."""
    var n = Int(q[unsafe_offset=HQ_N])
    var x_best = s.unsafe_offset(t * hop_row(n))
    var g_best = x_best.unsafe_offset(n)
    var info = g_best.unsafe_offset(n)
    var x = ws
    var xt = ws.unsafe_offset(n)
    var gt = ws.unsafe_offset(2 * n)
    var own = ws.unsafe_offset(5 * n)
    var rand = rs_stream_words(q[unsafe_offset=HQ_SEED_LO].cast[DType.uint32](), q[unsafe_offset=HQ_SEED_HI].cast[DType.uint32](), UInt32(t),
                               HOP_STREAM)
    var draw = 0
    var nfev = 0
    var njev = 0
    var failures = 0
    _copy(xt, a.unsafe_offset(Int(q[unsafe_offset=HQ_X0])).unsafe_offset(t * n), n)
    var f = Float32(0)
    var ok = _local[LOCAL](xt, gt, a, q, own, f, nfev, njev)
    if not ok:
        failures += 1
    _copy(x, xt, n)
    _copy(x_best, xt, n)
    _copy(g_best, gt, n)
    var f_best = f
    var ok_best = ok
    var step = a[unsafe_offset=HF_STEP]
    var T = a[unsafe_offset=HF_T]
    var steps = 0
    var accepted = 0
    var count = 0
    var code = HOP_DONE
    var it = 0
    while it < Int(q[unsafe_offset=HQ_ITER]):  # small-loop(over the hops: a setting)
        it += 1
        steps += 1
        if steps % Int(q[unsafe_offset=HQ_INTERVAL]) == 0:
            var rate = _nd_div(Float32(accepted), Float32(steps))
            step = _nd_div(step, a[unsafe_offset=HF_FACTOR]) if rate > a[unsafe_offset=HF_TARGET] else _nd_mul(step, a[unsafe_offset=HF_FACTOR])
        for j in range(n):  # small-loop(over the variables: a draw in [-step, step))
            var u = rs_unit(rs_u32_at(rand, UInt64(draw + j)))
            xt[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], _nd_mul(step, _nd_sub(_nd_mul(Float32(2), u), Float32(1))))
        var ft = Float32(0)
        var ok_t = _local[LOCAL](xt, gt, a, q, own, ft, nfev, njev)
        if not ok_t:
            failures += 1
        # Metropolis: exp(min(0, -(f_new - f_old) / T)) against a uniform draw
        var up = _nd_sub(ft, f)
        var w = Float32(1)
        if up > Float32(0):
            w = Float32(0) if T == Float32(0) else uexp(-_nd_div(up, T))
        elif opt_is_nan(up):
            w = Float32(0)
        var u = rs_unit(rs_u32_at(rand, UInt64(draw + n)))
        draw += n + 1
        var better = False
        if w >= u and (ok_t or not ok) and not opt_is_nan(up):
            accepted += 1
            f = ft
            ok = ok_t
            _copy(x, xt, n)
            if ok_t and (ft < f_best or not ok_best):
                better = True
                f_best = ft
                ok_best = True
                _copy(x_best, xt, n)
                _copy(g_best, gt, n)
        count += 1
        if better:
            count = 0
        elif count > Int(q[unsafe_offset=HQ_SUCCESS]):
            code = HOP_SETTLED
            break
    info[unsafe_offset=HI_FUN] = f_best
    info[unsafe_offset=HI_NIT] = Float32(it)
    info[unsafe_offset=HI_NFEV] = Float32(nfev)
    info[unsafe_offset=HI_NJEV] = Float32(njev)
    info[unsafe_offset=HI_FAILURES] = Float32(failures)
    info[unsafe_offset=HI_OK] = Float32(1 if ok_best else 0)
    info[unsafe_offset=HI_CODE] = Float32(code)


# ---------------------------------------------------------------- dual_annealing


@always_inline
def _rest(x: Float32, r: Float32) -> Float32:
    """fmod(x, r), r > 0 (H3); 0 where r is no positive finite number (a box whose width float32 flushes or overflows:
    the loops below would not end)."""
    var left = opt_abs(x)
    if not (left < _nd_inf()) or not (r > Float32(0) and r < _nd_inf()):
        return Float32(0)
    var top = r
    while top <= _nd_mul(Float32(0.5), left):  # small-loop(over the exponents between r and |x|: under 160)
        top = _nd_mul(Float32(2), top)
    while top >= r:  # small-loop(the same exponents, downwards)
        if left >= top:
            left = _nd_sub(left, top)
        top = _nd_mul(Float32(0.5), top)
    return -left if x < Float32(0) else left


@always_inline
def _uniform(rand: RandStream, mut draw: Int) -> Float32:
    draw += 1
    return rs_unit(rs_u32_at(rand, UInt64(draw - 1)))


@always_inline
def _visit(rand: RandStream, mut draw: Int, a: PF, sigma: Float32, power: Float32) -> Float32:
    """One draw of the visiting distribution: sigma z1 / |z2|^power."""
    # words draw .. draw + 3 lie in one block of the generator, or in two
    var off = draw & 3
    var here = rs_block(rand, UInt64(draw >> 2))
    var after = here
    if off != 0:
        after = rs_block(rand, UInt64((draw >> 2) + 1))
    var z1 = rs_normal_words(rs_word(here, off), rs_word(here, off + 1) if off < 3 else after[0])
    var z2 = rs_normal_words(rs_word(here, off + 2) if off < 2 else rs_word(after, off - 2),
                             rs_word(here, 3) if off < 1 else rs_word(after, off - 1))
    draw += 4
    var v = _nd_div(_nd_mul(sigma, z1), uexp(_nd_mul(power, ulog(opt_abs(z2)))))
    return Float32(0) if opt_is_nan(v) else v


@always_inline
def _inside(x: Float32, lo: Float32, hi: Float32) -> Float32:
    """scipy's wrap of a visited coordinate into the box."""
    var r = _nd_sub(hi, lo)
    var back = _rest(_nd_add(_rest(_nd_sub(x, lo), r), r), r)
    if back < _MIN_VISIT:
        back = _nd_add(back, _MIN_VISIT)
    return opt_min(_nd_add(back, lo), hi)


@always_inline
def _somewhere(rand: RandStream, mut draw: Int, lo: PF, hi: PF, x: PF, n: Int):
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = _nd_add(lo[unsafe_offset=j], _nd_mul(_uniform(rand, draw), _nd_sub(hi[unsafe_offset=j], lo[unsafe_offset=j])))


@always_inline
def _start(plan: PF, scr: PF, rand: RandStream, mut draw: Int, lo: PF, hi: PF, x: PF, n: Int, mut f: Float32,
           mut nfev: Int) -> Bool:
    """scipy's `EnergyState.reset`: the value at x, drawn again until it is finite (1000 times)."""
    for k in range(1001):  # small-loop(over the starts)
        f = um_value(plan, scr, x)
        nfev += 1
        if opt_abs(f) < _nd_inf():
            return True
        if k < 1000:
            _somewhere(rand, draw, lo, hi, x, n)
    return False


@always_inline
def anneal_unit[LOCAL: Int](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t of dual_annealing, its local searches by LOCAL (HOP_LBFGS is scipy's own; the others are its
    minimizer_kwargs's: lane w795)."""
    var n = Int(q[unsafe_offset=HQ_N])
    var plan = a.unsafe_offset(Int(q[unsafe_offset=HQ_PLAN]))
    var lo = a.unsafe_offset(Int(q[unsafe_offset=HQ_BOUNDS]))
    var hi = lo.unsafe_offset(n)
    var x_best = s.unsafe_offset(t * hop_row(n))
    var g = x_best.unsafe_offset(n)
    var info = g.unsafe_offset(n)
    var x = ws              # the current location
    var xmin = ws.unsafe_offset(n)       # the chain's own best
    var xv = ws.unsafe_offset(2 * n)     # a visit
    var own = ws.unsafe_offset(5 * n)    # the local search's words; the program's scratch between searches
    var scr = own.unsafe_offset(XI_LEN)
    var rand = rs_stream_words(q[unsafe_offset=HQ_SEED_LO].cast[DType.uint32](), q[unsafe_offset=HQ_SEED_HI].cast[DType.uint32](), UInt32(t),
                               ANNEAL_STREAM)
    var draw = 0
    var nfev = 0
    var njev = 0
    var maxiter = Int(q[unsafe_offset=HQ_ITER])
    var maxfun = Int(q[unsafe_offset=HQ_MAXFUN])
    var f = Float32(0)
    if q[unsafe_offset=HQ_X0] != Int32(0):
        _copy(x, a.unsafe_offset(Int(q[unsafe_offset=HQ_X0])).unsafe_offset(t * n), n)
    else:
        _somewhere(rand, draw, lo, hi, x, n)
    var code = ANNEAL_MAXITER
    var going = _start(plan, scr, rand, draw, lo, hi, x, n, f, nfev)
    if not going:
        code = ANNEAL_NO_START
    _copy(x_best, x, n)
    _copy(xmin, x, n)
    var f_best = f
    var fmin = f
    var visit = a[unsafe_offset=HF_VISIT]
    var qm = _nd_sub(visit, Float32(1))
    var qr = _nd_sub(Float32(3), visit)
    var power = _nd_div(qm, qr)
    var am = _nd_sub(Float32(1), a[unsafe_offset=HF_ACCEPT])
    var t0 = a[unsafe_offset=HF_T]
    var restart = _nd_mul(t0, a[unsafe_offset=HF_RESTART])
    var idle = 0
    var most_idle = 1000
    var iteration = 0
    while going:  # small-loop(over the annealings: each ends at the restart temperature)
        var i = 0
        while i < maxiter:  # small-loop(over the steps: a setting)
            var t2 = _nd_sub(upow(Float32(i + 2), qm), Float32(1))
            var temperature = _nd_div(_nd_mul(t0, a[unsafe_offset=HF_T1]), t2)
            if iteration >= maxiter:
                going = False
                break
            # (the first temperature is the initial one, never under the restart's: a ratio that rounds to 1 in float32
            # would restart for ever)
            if i > 0 and temperature < restart:
                _somewhere(rand, draw, lo, hi, x, n)
                if not _start(plan, scr, rand, draw, lo, hi, x, n, f, nfev):
                    code = ANNEAL_NO_START
                    going = False
                break
            # the strategy chain: every coordinate at once n times, then one at a time
            var step_t = _nd_div(temperature, Float32(i + 1))
            var factor4 = _nd_mul(a[unsafe_offset=HF_FACTOR4], uexp(_nd_div(ulog(temperature), qm)))
            var sigma = uexp(-_nd_mul(power, ulog(_nd_div(a[unsafe_offset=HF_FACTOR6], factor4))))
            var improved = i == 0
            idle += 1
            for j in range(2 * n):  # small-loop(over the chain)
                _copy(xv, x, n)
                if j < n:
                    for k in range(n):  # small-loop(over the variables)
                        xv[unsafe_offset=k] = _visit(rand, draw, a, sigma, power)
                    var over = _nd_mul(_TAIL, _uniform(rand, draw))
                    var under = _nd_mul(-_TAIL, _uniform(rand, draw))
                    for k in range(n):  # small-loop(over the variables)
                        var v = xv[unsafe_offset=k]
                        if v > _TAIL:
                            v = over
                        elif v < -_TAIL:
                            v = under
                        xv[unsafe_offset=k] = _inside(_nd_add(v, x[unsafe_offset=k]), lo[unsafe_offset=k], hi[unsafe_offset=k])
                else:
                    var v = _visit(rand, draw, a, sigma, power)
                    if v > _TAIL:
                        v = _nd_mul(_TAIL, _uniform(rand, draw))
                    elif v < -_TAIL:
                        v = _nd_mul(-_TAIL, _uniform(rand, draw))
                    xv[unsafe_offset=j - n] = _inside(_nd_add(v, x[unsafe_offset=j - n]), lo[unsafe_offset=j - n], hi[unsafe_offset=j - n])
                var e = um_value(plan, scr, xv)
                nfev += 1
                if e < f:
                    f = e
                    _copy(x, xv, n)
                    if e < f_best:
                        f_best = e
                        _copy(x_best, xv, n)
                        improved = True
                        idle = 0
                else:
                    var r = _uniform(rand, draw)
                    var left = _nd_sub(Float32(1), _nd_div(_nd_mul(am, _nd_sub(e, f)), step_t))
                    var chance = Float32(0)
                    if left > Float32(0):
                        chance = uexp(_nd_div(ulog(left), am))
                    if r <= chance and not opt_is_nan(e):
                        f = e
                        _copy(x, xv, n)
                        _copy(xmin, x, n)
                    if idle >= most_idle and (j == 0 or f < fmin):
                        fmin = f
                        _copy(xmin, x, n)
                if nfev >= maxfun:
                    code = ANNEAL_MAXFUN
                    going = False
                    break
            if not going:
                break
            if q[unsafe_offset=HQ_NO_LOCAL] == Int32(0):
                for k in range(2):  # small-loop(after an improvement, and after a long stall)
                    var wanted = improved if k == 0 else idle >= most_idle
                    if not wanted:
                        continue
                    var from_best = k == 0
                    _copy(xv, x_best if from_best else xmin, n)
                    var e = Float32(0)
                    _ = _local[LOCAL](xv, g, a, q, own, e, nfev, njev)
                    var old = f_best if from_best else fmin
                    var valid = opt_abs(e) < _nd_inf() and e < old
                    for c in range(n):  # small-loop(over the variables)
                        valid = valid and xv[unsafe_offset=c] >= lo[unsafe_offset=c] and xv[unsafe_offset=c] <= hi[unsafe_offset=c]
                    if not from_best:
                        idle = 0
                        most_idle = n
                        if valid:
                            fmin = e
                            _copy(xmin, xv, n)
                        else:
                            e = fmin
                            _copy(xv, xmin, n)
                    if (valid or not from_best) and e < f_best:
                        idle = 0
                        f_best = e
                        _copy(x_best, xv, n)
                        f = e
                        _copy(x, xv, n)
                    if nfev >= maxfun:
                        code = ANNEAL_MAXFUN_LOCAL if from_best else ANNEAL_MAXFUN_DUAL
                        going = False
                        break
            if not going:
                break
            iteration += 1
            i += 1
        if maxiter < 1:
            going = False
    info[unsafe_offset=HI_FUN] = f_best
    info[unsafe_offset=HI_NIT] = Float32(iteration)
    info[unsafe_offset=HI_NFEV] = Float32(nfev)
    info[unsafe_offset=HI_NJEV] = Float32(njev)
    info[unsafe_offset=HI_FAILURES] = Float32(0)
    info[unsafe_offset=HI_OK] = Float32(1 if code == ANNEAL_MAXITER else 0)
    info[unsafe_offset=HI_CODE] = Float32(code)
