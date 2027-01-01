# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The roots of a function of ONE variable (lane w730), written ONCE: scipy.optimize's bracketing methods (bisect,
brentq, brenth, ridder: scipy/optimize/Zeros/*.c; toms748: `_zeros_py.py` `TOMS748Solver`) and its open ones
(newton, halley, secant: `_zeros_py.py` `newton`), statement for statement. optimize.root_scalar, brentq, bisect and
newton (optimize/scalar_fn_entry.mojo) run them.

THE FUNCTION is any `OptScalarFn` (optimize/scalar_body.mojo); the open methods take an `OptSlopeFn`, whose `eval`
gives the value, the slope and (Halley's) the second derivative of one point.

THE PINNED DECISIONS:
  R1 every product `_nd_mul`, every sum and difference one flushed IEEE operation, in the order written here.
  R2 a sign test reads the sign of the value, as scipy's signbit; an exactly zero value has returned before.
  R3 FLOAT32'S RESOLUTION: a relative tolerance under ROOT_RTOL_MIN (four spacings, 2^-21) is that: scipy's own
     smallest allowed rtol is the same multiple of float64's epsilon. A smaller one asks for a bracket narrower than
     two neighbouring float32 values.
     WHY FLOAT32, for one number on the host (decided in lane w835): these methods share the program's evaluation and its
     numbers (its tensors and args are float32), its exact slope (a reverse sweep, float32 alone: usermodel/eval.mojo) and
     one contract with newton's array form, whose starts are a device's threads and must give the number that one start
     gives here. WHAT BOUNDS THE ANSWER: the last bracket, at most xtol + max(rtol, 2^-21) |x| wide, and the program's own
     rounding, about 2^-23 of its largest term over |f'(x)|. A tolerance above that ends a method at scipy's iteration;
     below it (scipy's defaults, 2e-12 and 8.9e-16) sooner than scipy's float64 does.
  R4 ridder's quotient fm dm / sqrt(fm^2 - fa fb) is formed on the three values divided by the largest of them, so
     that small values do not underflow; the tolerance's |xn| is an absolute value (scipy's `rtol * xn` is negative
     for a negative root).
No allocation, no module state: the caller's words r (RR_*) hold the result.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div
from core.width_words import uabs, ueq, ugt, uisnan, ult, uneg, unum
from optimize.linalg_body import PF, opt_abs, opt_is_nan, opt_max, opt_min, opt_sqrt
from optimize.scalar_body import OptScalarFn
from pkpd.width_steps import oint
from usermodel.arith import uadd, udiv, umul, usub

# ---- the result words
comptime RR_X = 0
comptime RR_IT = 1
comptime RR_CALLS = 2
comptime RR_FLAG = 3
comptime RR_NOTE = 4  # why a method stopped without converging (RN_*)
comptime RR_AUX = 5   # RN_SECANT: the points' distance
comptime RR_LEN = 6

# ---- the flags (scipy's _ECONVERGED, _ESIGNERR, _ECONVERR, _EVALUEERR)
comptime RF_CONVERGED = 0
comptime RF_SIGN = -1
comptime RF_LIMIT = -2
comptime RF_VALUE = -3

comptime RN_NONE = 0
comptime RN_ZERO_SLOPE = 1
comptime RN_SECANT = 2

# ---- the bracketing methods
comptime ROOT_BISECT = 0
comptime ROOT_BRENTQ = 1
comptime ROOT_BRENTH = 2
comptime ROOT_RIDDER = 3
comptime ROOT_TOMS748 = 4
# ---- the open methods
comptime ROOT_NEWTON = 5
comptime ROOT_SECANT = 6
comptime ROOT_HALLEY = 7

comptime ROOT_RTOL_MIN = Float32(4.76837158203125e-07)  # 2^-21 (R3): scipy's own rule in float32's epsilon
comptime _SECANT_EPS = Float32(1.0e-4)  # scipy's offset of the second start
comptime _F32_EPS = Float32(1.1920928955078125e-07)
comptime _TOMS_APART = Float32(3.814697265625e-06)  # 32 float32 epsilons (scipy: float64's)
comptime _TWO_M50 = Float32(8.881784197001252e-16)


trait OptSlopeFn(OptScalarFn):
    """A function of one float32 variable with its derivatives."""

    def eval(self, t: Float32, dst: PF): ...


# THE WORD W of `root_brent` (lane S10) is float32, the default, or a binary64 in 64 bits (usermodel/arith.mojo): an
# integration in float64 finds its events to float64's resolution. The function answers through `at_in` (scalar_body.mojo).
@always_inline
def _put[W: DType = DType.float32](r: MutPointer[Scalar[W], MutAnyOrigin], x: Scalar[W], it: Int, calls: Int, flag: Int):
    r[unsafe_offset=RR_X] = x
    r[unsafe_offset=RR_IT] = oint[W](it)
    r[unsafe_offset=RR_CALLS] = oint[W](calls)
    r[unsafe_offset=RR_FLAG] = oint[W](flag)


@always_inline
def _negative[W: DType = DType.float32](x: Scalar[W]) -> Bool:
    return ult(x, unum[W, 0.0]())


@always_inline
def _start[F: OptScalarFn, W: DType = DType.float32](fun: F, a: Scalar[W], b: Scalar[W], r: MutPointer[Scalar[W], MutAnyOrigin],
                                                     mut fa: Scalar[W], mut fb: Scalar[W]) -> Bool:
    """f at both ends; True when the call is over: an end is a root, a value is NaN, or the signs agree."""
    var zero = unum[W, 0.0]()
    r[unsafe_offset=RR_NOTE] = oint[W](RN_NONE)
    r[unsafe_offset=RR_AUX] = zero
    for e in range(2):  # small-loop(the two ends: one place that evaluates f, for a Metal kernel holds f whole at each)
        var x = a if e == 0 else b
        var f = fun.at_in[W](x)
        if uisnan(f):
            _put[W](r, x, 0, 1 + e, RF_VALUE)
            return True
        if e == 0:
            fa = f
        else:
            fb = f
    if ueq(fa, zero):
        _put[W](r, a, 0, 2, RF_CONVERGED)
        return True
    if ueq(fb, zero):
        _put[W](r, b, 0, 2, RF_CONVERGED)
        return True
    if _negative[W](fa) == _negative[W](fb):
        _put[W](r, zero, 0, 2, RF_SIGN)
        return True
    return False


@always_inline
def _least_rtol[W: DType]() -> Scalar[W]:
    """R3's smallest relative tolerance: four spacings of the word at 1, ROOT_RTOL_MIN for float32, scipy's own for float64."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](UInt64(0x3CD0000000000000))  # 2^-50
    else:
        return rebind[Scalar[W]](ROOT_RTOL_MIN)


def root_bisect[F: OptScalarFn](fun: F, a: Float32, b: Float32, xtol: Float32, rtol_in: Float32, maxiter: Int, r: PF):
    """Zeros/bisect.c."""
    var fa = Float32(0)
    var fb = Float32(0)
    if _start(fun, a, b, r, fa, fb):
        return
    var rtol = opt_max(rtol_in, ROOT_RTOL_MIN)
    var xa = a
    var dm = _nd_sub(b, a)
    var calls = 2
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        dm = _nd_mul(dm, Float32(0.5))
        var xm = _nd_add(xa, dm)
        var fm = fun.at(xm)
        calls += 1
        if opt_is_nan(fm):
            _put(r, xm, k + 1, calls, RF_VALUE)
            return
        if _negative(fm) == _negative(fa) and fm != Float32(0):
            xa = xm
        if fm == Float32(0) or opt_abs(dm) < _nd_add(xtol, _nd_mul(rtol, opt_abs(xm))):
            _put(r, xm, k + 1, calls, RF_CONVERGED)
            return
    _put(r, xa, maxiter, calls, RF_LIMIT)


def root_brent[F: OptScalarFn, HYPERBOLIC: Bool, W: DType = DType.float32](
    fun: F, a: Scalar[W], b: Scalar[W], xtol: Scalar[W], rtol_in: Scalar[W], maxiter: Int, r: MutPointer[Scalar[W], MutAnyOrigin]):
    """Zeros/brentq.c, and with HYPERBOLIC Zeros/brenth.c (the extrapolation's formula is their one difference)."""
    var zero = unum[W, 0.0]()
    var fpre = zero
    var fcur = zero
    if _start[F, W](fun, a, b, r, fpre, fcur):
        return
    var least = _least_rtol[W]()
    var rtol = rtol_in if ugt(rtol_in, least) else least
    var xpre = a
    var xcur = b
    var xblk = zero
    var fblk = zero
    var spre = zero
    var scur = zero
    var calls = 2
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        if not ueq(fpre, zero) and not ueq(fcur, zero) and _negative[W](fpre) != _negative[W](fcur):
            xblk = xpre
            fblk = fpre
            spre = usub(xcur, xpre)
            scur = spre
        if ult(uabs(fblk), uabs(fcur)):
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre
        var delta = umul(unum[W, 0.5](), uadd(xtol, umul(rtol, uabs(xcur))))
        var sbis = umul(unum[W, 0.5](), usub(xblk, xcur))
        if ueq(fcur, zero) or ult(uabs(sbis), delta):
            _put[W](r, xcur, k + 1, calls, RF_CONVERGED)
            return
        if ugt(uabs(spre), delta) and ult(uabs(fcur), uabs(fpre)):
            var stry = zero
            if ueq(xpre, xblk):  # the secant through the bracket
                stry = udiv(umul(uneg(fcur), usub(xcur, xpre)), usub(fcur, fpre))
            else:  # extrapolate through three points
                var dpre = udiv(usub(fpre, fcur), usub(xpre, xcur))
                var dblk = udiv(usub(fblk, fcur), usub(xblk, xcur))
                comptime if HYPERBOLIC:
                    stry = udiv(umul(uneg(fcur), usub(fblk, fpre)), usub(umul(fblk, dpre), umul(fpre, dblk)))
                else:
                    stry = udiv(umul(uneg(fcur), usub(umul(fblk, dblk), umul(fpre, dpre))), umul(umul(dblk, dpre), usub(fblk, fpre)))
            var most = usub(umul(unum[W, 3.0](), uabs(sbis)), delta)
            if not ult(most, uabs(spre)):
                most = uabs(spre)
            if ult(umul(unum[W, 2.0](), uabs(stry)), most):
                spre = scur
                scur = stry
            else:
                spre = sbis
                scur = sbis
        else:
            spre = sbis
            scur = sbis
        xpre = xcur
        fpre = fcur
        if ugt(uabs(scur), delta):
            xcur = uadd(xcur, scur)
        else:
            xcur = uadd(xcur, delta if ugt(sbis, zero) else uneg(delta))
        fcur = fun.at_in[W](xcur)
        calls += 1
        if uisnan(fcur):
            _put[W](r, xcur, k + 1, calls, RF_VALUE)
            return
    _put[W](r, xcur, maxiter, calls, RF_LIMIT)


def root_ridder[F: OptScalarFn](fun: F, a: Float32, b: Float32, xtol: Float32, rtol_in: Float32, maxiter: Int, r: PF):
    """Zeros/ridder.c (R4)."""
    var fa = Float32(0)
    var fb = Float32(0)
    if _start(fun, a, b, r, fa, fb):
        return
    var rtol = opt_max(rtol_in, ROOT_RTOL_MIN)
    var xa = a
    var xb = b
    var xn = Float32(0)
    var tol = _nd_add(xtol, _nd_mul(rtol, opt_min(opt_abs(xa), opt_abs(xb))))
    var calls = 2
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        var dm = _nd_mul(Float32(0.5), _nd_sub(xb, xa))
        var xm = _nd_add(xa, dm)
        var fm = fun.at(xm)
        calls += 1
        if opt_is_nan(fm):
            _put(r, xm, k + 1, calls, RF_VALUE)
            return
        var big = opt_max(opt_max(opt_abs(fa), opt_abs(fb)), opt_abs(fm))
        var ma = _nd_div(fa, big)
        var mb = _nd_div(fb, big)
        var mm = _nd_div(fm, big)
        var root = opt_sqrt(_nd_sub(_nd_mul(mm, mm), _nd_mul(ma, mb)))
        # fa and fb differ in sign, so the root is 0 only by underflow: the midpoint then
        var dn = _nd_div(_nd_mul(dm, mm), root) if root > Float32(0) else Float32(0)
        if fb < fa:
            dn = -dn
        var cap = opt_min(opt_abs(dn), _nd_sub(opt_abs(dm), _nd_mul(Float32(0.5), tol)))
        xn = _nd_sub(xm, cap if dn >= Float32(0) else -cap)
        var fn_ = fun.at(xn)
        calls += 1
        if opt_is_nan(fn_):
            _put(r, xn, k + 1, calls, RF_VALUE)
            return
        if fn_ == Float32(0):
            _put(r, xn, k + 1, calls, RF_CONVERGED)
            return
        if fm == Float32(0):
            _put(r, xm, k + 1, calls, RF_CONVERGED)
            return
        if _negative(fn_) != _negative(fm):
            xa = xn
            fa = fn_
            xb = xm
            fb = fm
        elif _negative(fn_) != _negative(fa):
            xb = xn
            fb = fn_
        else:
            xa = xn
            fa = fn_
        tol = _nd_add(xtol, _nd_mul(rtol, opt_abs(xn)))
        if opt_abs(_nd_sub(xb, xa)) < tol:
            _put(r, xn, k + 1, calls, RF_CONVERGED)
            return
    _put(r, xn, maxiter, calls, RF_LIMIT)


@always_inline
def _close(p: Float32, q: Float32, tol: Float32, rtol: Float32) -> Bool:
    """numpy's isclose(p, q, rtol, atol=tol) with R3's floor on the relative part."""
    return opt_abs(_nd_sub(p, q)) <= opt_max(_nd_add(tol, _nd_mul(rtol, opt_abs(q))),
                                             _nd_mul(ROOT_RTOL_MIN, opt_abs(q)))


@always_inline
def _part(p: Float32, q: Float32) -> Bool:
    """Two values further apart than 32 spacings of 1 (toms748's test for an inverse cubic through them)."""
    return opt_abs(_nd_sub(p, q)) > _TOMS_APART


struct _TomsBracket(Movable):
    """toms748's state: the bracket a < b with its values, and the last two points it dropped (d, then e)."""

    var a: Float32
    var b: Float32
    var fa: Float32
    var fb: Float32
    var d: Float32
    var fd: Float32
    var e: Float32
    var fe: Float32

    def __init__(out self, a: Float32, b: Float32, fa: Float32, fb: Float32):
        self.a = a
        self.b = b
        self.fa = fa
        self.fb = fb
        self.d = Float32(0)
        self.fd = Float32(0)
        self.e = Float32(0)
        self.fe = Float32(0)

    @always_inline
    def inside(self, c: Float32) -> Bool:
        return self.a < c and c < self.b

    @always_inline
    def middle(self) -> Float32:
        return _nd_mul(Float32(0.5), _nd_add(self.a, self.b))

    @always_inline
    def take(mut self, c: Float32, fc: Float32):
        """scipy's `_update_bracket`: c replaces the end whose value has its sign; that end becomes d, and d e."""
        self.e = self.d
        self.fe = self.fd
        if _negative(self.fa) == _negative(fc):
            self.d = self.a
            self.fd = self.fa
            self.a = c
            self.fa = fc
        else:
            self.d = self.b
            self.fd = self.fb
            self.b = c
            self.fb = fc

    def inner(self, steps: Int) -> Float32:
        """The root of the inverse cubic through the four points where their values lie apart and it falls inside the
        bracket, else `steps` Newton steps on the quadratic through a, b and d (`_newton_quadratic`)."""
        var a = self.a
        var b = self.b
        var fa = self.fa
        var fb = self.fb
        var fd = self.fd
        var fe = self.fe
        if (fd != Float32(0) and fe != Float32(0) and _part(fa, fb) and _part(fa, fd) and _part(fa, fe)
                and _part(fb, fd) and _part(fb, fe) and _part(fd, fe)):
            var q11 = _nd_div(_nd_mul(_nd_sub(self.d, self.e), fd), _nd_sub(fe, fd))
            var bd = _nd_div(_nd_sub(b, self.d), _nd_sub(fd, fb))
            var ab = _nd_div(_nd_sub(a, b), _nd_sub(fb, fa))
            var q21 = _nd_mul(bd, fb)
            var d21 = _nd_mul(bd, fd)
            var q31 = _nd_mul(ab, fa)
            var d31 = _nd_mul(ab, fb)
            var q22 = _nd_div(_nd_mul(_nd_sub(d21, q11), fb), _nd_sub(fe, fb))
            var third = _nd_div(_nd_sub(d31, q21), _nd_sub(fd, fa))
            var q32 = _nd_mul(third, fa)
            var d32 = _nd_mul(third, fd)
            var q33 = _nd_div(_nd_mul(_nd_sub(d32, q22), fa), _nd_sub(fe, fa))
            var c = _nd_add(a, _nd_add(_nd_add(q31, q32), q33))
            if self.inside(c):
                return c
        var B = _nd_div(_nd_sub(fb, fa), _nd_sub(b, a))
        var A = _nd_div(_nd_sub(_nd_div(_nd_sub(fd, fb), _nd_sub(self.d, b)), B), _nd_sub(self.d, a))
        if A == Float32(0) or not (opt_abs(A) >= Float32(0)):
            return _nd_sub(a, _nd_div(fa, B))
        var r = a if _negative(A) == _negative(fa) else b
        for _ in range(steps):  # small-loop(the Newton steps)
            var value = _nd_add(_nd_mul(_nd_add(_nd_mul(A, _nd_sub(r, b)), B), _nd_sub(r, a)), fa)
            var slope = _nd_add(B, _nd_mul(A, _nd_sub(_nd_sub(_nd_mul(Float32(2), r), a), b)))
            var next = _nd_sub(r, _nd_div(value, slope))
            if not self.inside(next):
                return r if self.inside(r) else self.middle()
            r = next
        return r

    def double_secant(self, xtol: Float32, rtol: Float32) -> Float32:
        """u - 2 f(u) / slope from the end u with the smaller value; the middle where that is more than half the
        bracket away, and a step of the tolerance's size where it does not move from u."""
        var left = opt_abs(self.fa) < opt_abs(self.fb)
        var u = self.a if left else self.b
        var fu = self.fa if left else self.fb
        var width = _nd_sub(self.b, self.a)
        var slope = _nd_div(_nd_sub(self.fb, self.fa), width)
        var c = _nd_sub(u, _nd_div(_nd_mul(Float32(2), fu), slope))
        if not (opt_abs(_nd_sub(c, u)) <= _nd_mul(Float32(0.5), width)):
            return self.middle()
        if opt_abs(_nd_sub(c, u)) <= _nd_mul(_F32_EPS, opt_abs(u)):
            var other = self.b if left else self.a
            var fo = self.fb if left else self.fa
            if opt_abs(fu) < _nd_mul(_TWO_M50, opt_abs(fo)):
                c = _nd_div(_nd_add(_nd_mul(Float32(31), u), other), Float32(32))
            else:
                var step = _nd_add(_nd_mul(opt_abs(c), rtol), xtol)
                c = _nd_add(u, step if left else -step)
            if not self.inside(c):
                return self.middle()
        return c


def root_toms748[F: OptScalarFn](fun: F, a: Float32, b: Float32, xtol: Float32, rtol_in: Float32, maxiter: Int, k: Int,
                                 r: PF):
    """scipy's `TOMS748Solver`: algorithm 748 of Alefeld, Potra and Shi, k interpolated points an iteration, the t-th by t +
    1 Newton steps where the cubic gives none. (scipy 1.18.1 evaluates the last point again there, for k above 1: its
    `c = None` stands before the loop over them.) a < b."""
    var fa = Float32(0)
    var fb = Float32(0)
    if _start(fun, a, b, r, fa, fb):
        return
    var rtol = opt_max(rtol_in, ROOT_RTOL_MIN)
    var s = _TomsBracket(a, b, fa, fb)
    # the first point: the secant's
    var c = Float32(0)
    if opt_abs(fb) > opt_abs(fa):
        var q = _nd_div(fa, fb)
        c = _nd_div(_nd_sub(a, _nd_mul(q, b)), _nd_sub(Float32(1), q))
    else:
        var q = _nd_div(fb, fa)
        c = _nd_div(_nd_sub(b, _nd_mul(q, a)), _nd_sub(Float32(1), q))
    if not s.inside(c):
        c = s.middle()
    var calls = 2
    var it = 1
    while True:  # small-loop(over the iterations, at most maxiter: a setting)
        # an iteration is k + 2 points: the k interpolations', the double secant's, and the middle when the bracket did
        # not halve; the first one is the secant's alone
        var width = _nd_sub(s.b, s.a)
        var points = 1 if it == 1 else k + 2
        for t in range(points):  # small-loop(the iteration's points)
            if it > 1:
                if t < k:
                    c = s.inner(t + 2)
                elif t == k:
                    c = s.double_secant(xtol, rtol)
                else:
                    if _nd_sub(s.b, s.a) <= _nd_mul(Float32(0.5), width):
                        break
                    c = s.middle()
            var fc = fun.at(c)
            calls += 1
            if opt_is_nan(fc):
                _put(r, c, it, calls, RF_VALUE)
                return
            if fc == Float32(0):
                _put(r, c, it if it > 1 else 0, calls, RF_CONVERGED)  # (scipy counts the secant's point after its test)
                return
            s.take(c, fc)
        if it > 1:
            if _close(s.a, s.b, xtol, rtol):
                _put(r, s.middle(), it, calls, RF_CONVERGED)
                return
            if it >= maxiter:
                _put(r, s.middle(), it, calls, RF_LIMIT)
                return
        it += 1


def root_newton[F: OptSlopeFn, HALLEY: Bool](fun: F, x0: Float32, tol: Float32, rtol: Float32, maxiter: Int, d: PF,
                                             r: PF):
    """`newton` with fprime (and with HALLEY fprime2): d three words of the caller's (value, slope, second
    derivative). RR_CALLS counts scipy's calls: one for the value, one per derivative used."""
    r[unsafe_offset=RR_NOTE] = Float32(RN_NONE)
    r[unsafe_offset=RR_AUX] = Float32(0)
    var p0 = x0
    var calls = 0
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        fun.eval(p0, d)
        calls += 1
        if d[unsafe_offset=0] == Float32(0):
            _put(r, p0, k, calls, RF_CONVERGED)
            return
        calls += 1
        if d[unsafe_offset=1] == Float32(0):
            _put(r, p0, k + 1, calls, RF_LIMIT)
            r[unsafe_offset=RR_NOTE] = Float32(RN_ZERO_SLOPE)
            return
        var step = _nd_div(d[unsafe_offset=0], d[unsafe_offset=1])
        comptime if HALLEY:
            calls += 1
            var adj = _nd_mul(Float32(0.5), _nd_div(_nd_mul(step, d[unsafe_offset=2]), d[unsafe_offset=1]))
            if opt_abs(adj) < Float32(1):
                step = _nd_div(step, _nd_sub(Float32(1), adj))
        var p = _nd_sub(p0, step)
        if _close(p, p0, tol, rtol):
            _put(r, p, k + 1, calls, RF_CONVERGED)
            return
        p0 = p
    _put(r, p0, maxiter, calls, RF_LIMIT)


def root_secant[F: OptScalarFn](fun: F, x0: Float32, x1: Float32, has_x1: Bool, tol: Float32, rtol: Float32,
                                maxiter: Int, r: PF):
    """`newton` without fprime: the secant method from x0 and x1 (scipy's x0 (1 + 1e-4) +- 1e-4 without one)."""
    r[unsafe_offset=RR_NOTE] = Float32(RN_NONE)
    r[unsafe_offset=RR_AUX] = Float32(0)
    var p0 = x0
    var p1 = x1
    if not has_x1:
        p1 = _nd_mul(x0, Float32(1.0001))
        p1 = _nd_add(p1, _SECANT_EPS if p1 >= Float32(0) else -_SECANT_EPS)
    var q0 = fun.at(p0)
    var q1 = fun.at(p1)
    var calls = 2
    if opt_abs(q1) < opt_abs(q0):
        var tp = p0
        p0 = p1
        p1 = tp
        var tq = q0
        q0 = q1
        q1 = tq
    var p = p1
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        if q1 == q0:
            p = _nd_mul(Float32(0.5), _nd_add(p1, p0))
            _put(r, p, k + 1, calls, RF_LIMIT)
            if p1 != p0:
                r[unsafe_offset=RR_NOTE] = Float32(RN_SECANT)
                r[unsafe_offset=RR_AUX] = _nd_sub(p1, p0)
                # two points a tolerance apart with one value: float32 separates them no further (R3)
                if _close(p1, p0, tol, rtol):
                    r[unsafe_offset=RR_FLAG] = Float32(RF_CONVERGED)
                    r[unsafe_offset=RR_NOTE] = Float32(RN_NONE)
            elif q1 == Float32(0):
                r[unsafe_offset=RR_FLAG] = Float32(RF_CONVERGED)
            return
        if opt_abs(q1) > opt_abs(q0):
            var c = _nd_div(q0, q1)
            p = _nd_div(_nd_add(_nd_mul(-c, p1), p0), _nd_sub(Float32(1), c))
        else:
            var c = _nd_div(q1, q0)
            p = _nd_div(_nd_add(_nd_mul(-c, p0), p1), _nd_sub(Float32(1), c))
        if _close(p, p1, tol, rtol):
            _put(r, p, k + 1, calls, RF_CONVERGED)
            return
        p0 = p1
        q0 = q1
        p1 = p
        q1 = fun.at(p1)
        calls += 1
    _put(r, p, maxiter, calls, RF_LIMIT)


def root_bracketed[F: OptScalarFn](fun: F, method: Int, a: Float32, b: Float32, xtol: Float32, rtol: Float32,
                                   maxiter: Int, k: Int, r: PF):
    """The bracketing method `method` (ROOT_BISECT .. ROOT_TOMS748, whose k is `k`)."""
    if method == ROOT_BISECT:
        root_bisect(fun, a, b, xtol, rtol, maxiter, r)
    elif method == ROOT_BRENTQ:
        root_brent[F, False](fun, a, b, xtol, rtol, maxiter, r)
    elif method == ROOT_BRENTH:
        root_brent[F, True](fun, a, b, xtol, rtol, maxiter, r)
    elif method == ROOT_TOMS748:
        root_toms748(fun, a, b, xtol, rtol, maxiter, k, r)
    else:
        root_ridder(fun, a, b, xtol, rtol, maxiter, r)
