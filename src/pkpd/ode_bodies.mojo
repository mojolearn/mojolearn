# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ODE integrators of one subject (lane pk-ode-1): SciPy's `RK45` (explicit Dormand-Prince 5(4) with its quartic
dense output) and SciPy's `BDF` (variable order 1 to 5, quasi-constant step, NDF corrections, Newton iterations with
an analytic Jacobian), ported step for step from `scipy/integrate/_ivp/rk.py` and `bdf.py` (SciPy 1.16) in float32.

THE STEP-SIZE CONTROLLER IS FIXED ARITHMETIC: every error norm, power and factor goes through the IDENTICAL seams in
one order, so the accept / reject decisions and every step size are the same words on every device and on the host
column: each subject takes the same steps everywhere. A subject is integrated by one thread (one host task), so no
subject waits on another's step.

The state of one solver is `PkOde` (integers and words only: the arrays are spans of the subject's workspace at the
offsets it holds). A solver is (re)started at every discontinuity of the input (`pk_ode_begin`), as `solve_ivp`
restarted on each piece; `pk_ode_step` takes one accepted step that never passes `t_bound`; `pk_ode_eval` evaluates
the dense output of the last step.

THE RIGHT-HAND SIDE is an `OdeField` chosen at compile time (lane w741): `PkTerms`, the subject's term catalogue
(pkpd/rhs_bodies.mojo), behind the `pk_ode_*` functions the engine calls, or integrate.solve_ivp's saved program
(optimize/ivp_body.mojo `ProgramField`), behind the `ode_*` ones. The field's constants compile the parts only one of
them needs (the stage times, a tolerance per component, SciPy's retry of a step that overflows) out of the other. RK23
and DOP853 are the same stepper (`_rk_step`) over other coefficients, which solve_ivp's request holds as words
(core/rk_tableau.mojo, the one home of the three tableaus); RK45's are that module's inlined functions. SciPy's `Radau` (radau.py; lane w741a) is
integrate.solve_ivp's alone (`_radau_step`): BDF's Jacobian and inverse, over the three stages of a collocation step.

THE WORD W of an integration (lane S10) is a compile-time parameter of the explicit pairs' steps, their start and their
interpolants: DType.float32, the default, or DType.uint64, a binary64 number in 64 bits (pkpd/width_steps.mojo), which is
float64 on every column, Apple's GPU included. One body. The state is `OdeState[W]`; `PkOde` is the float32 one, which BDF and
Radau are written over. A function with W is called with it in brackets where a caller is generic.
"""
from pkpd.bodies import (
    FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_pow, pk_sqrt, pk_abs, pk_max, pk_min, pk_finite, pk_rms,
    pk_ulp_next, pk_inf, pk_copy, pk_fill,
)
from pkpd.rhs_bodies import pk_rhs, pk_jac
from pkpd.width_steps import (
    WPtr, oa, ofinite, ofma, oint, om, omax, omin, onum, opow, oq, os, osqrt, oulp_next,
)
from core.width_words import uabs, ueq, ugt, ule, ult
from core.lu_inverse import lu_inverse
# lane w883: the tableaus' one home (the names this file's kernels call are kept: no kernel line changed)
from core.rk_tableau import (
    rk_tab_c as ode_tab_c, rk_tab_e as ode_tab_e, rk_tab_dense, rk45_a as _dp_a, rk45_b as _dp_b, rk45_c as _dp_c,
    rk45_e as _dp_e, rk45_p as _dp_p,
)

from pkpd.codes import PK_METHOD_RK45, PK_METHOD_BDF
from pkpd.codes import PK_METHOD_RK23, PK_METHOD_DOP853, PK_METHOD_RADAU  # solve_ivp's (lanes w741, w741a)

comptime PK_ODE_OK = 0
comptime PK_ODE_MAX_STEPS = 4
comptime PK_ODE_TOO_SMALL = 5
comptime PK_ODE_NONFINITE = 6
comptime PK_ODE_SINGULAR = 9

comptime _SAFETY = Float32(0.9)
comptime _MIN_FACTOR = Float32(0.2)
comptime _MAX_FACTOR = Float32(10.0)
comptime _NEWTON_MAXITER = 4
comptime _MAX_ORDER = 5
comptime _EPS32 = Float32(1.1920928955078125e-07)
# Piece time starts at 0, where 10 * spacing(0) is subnormal and flushes to zero: the floor keeps the smallest-step
# test meaningful there (ten times the smallest normal float32; SciPy's float64 floor at 0 is 10 * 5e-324).
comptime _MIN_STEP_FLOOR = Float32(1.1754943508222875e-37)


@always_inline
def pk_ode_ws_words(method: Int, n: Int) -> Int:
    """RK45: y, f, K (7 n), y_new, y_old, two scratch vectors. BDF: y, f, D (8 n), J, M^-1, the LU copy (3 n^2), the
    three 6 x 6 step-change blocks, a 6 n D copy and nine vectors."""
    if method == PK_METHOD_RK45:
        return 13 * n
    return 2 * n + 8 * n + 3 * n * n + 3 * 36 + 6 * n + 9 * n


@always_inline
def ode_eps[W: DType]() -> Scalar[W]:
    """The spacing of the words at 1."""
    return onum[W, 2.220446049250313e-16]() if W == DType.uint64 else onum[W, 1.1920928955078125e-07]()


@always_inline
def _step_floor[W: DType]() -> Scalar[W]:
    """`_MIN_STEP_FLOOR`; of float64 ten times its smallest normal number."""
    return onum[W, 2.2250738585072014e-307]() if W == DType.uint64 else onum[W, 1.1754943508222875e-37]()


@always_inline
def _safety[W: DType]() -> Scalar[W]:
    comptime if W == DType.float32:
        return rebind[Scalar[W]](_SAFETY)
    else:
        return onum[W, 0.9]()


#: the float32 state, by the name that the implicit steps and every other float32 reader have
comptime PkOde = OdeState[DType.float32]


@fieldwise_init
struct OdeState[W: DType](Copyable, Movable):
    var method: Int
    var n: Int
    var y: Int
    var f: Int
    var k: Int
    var yn: Int
    var yo: Int
    var t1: Int
    var t2: Int
    var dd: Int
    var jm: Int
    var mi: Int
    var luw: Int
    var rr: Int
    var dcopy: Int
    var yp: Int
    var psi: Int
    var dv: Int
    var dy: Int
    var sc: Int
    var er: Int
    var piv: Int
    var t: Scalar[Self.W]
    var t_old: Scalar[Self.W]
    var h_abs: Scalar[Self.W]
    var h_prev: Scalar[Self.W]
    var order: Int
    var n_equal: Int
    var lu_ok: Bool
    var jac_const: Bool
    var rtol: Scalar[Self.W]
    var atol: Scalar[Self.W]
    var max_step: Scalar[Self.W]
    var first_step: Scalar[Self.W]
    var newton_tol: Scalar[Self.W]
    var nfev: Int
    var njev: Int
    var nlu: Int
    var nsteps: Int
    var max_steps: Int
    # The piece origin: o.t, o.t_old and the bounds the steps see are times since the piece began (pk_ode_begin),
    # so float32 resolves steps after a dose to 10 ulps of the elapsed time, not of the absolute record time.
    var t0: Scalar[Self.W]


def pk_ode_layout[W: DType = DType.float32](method: Int, n: Int, wb: Int, pivb: Int, rtol: Scalar[W], atol: Scalar[W],
                                            max_step: Scalar[W], first_step: Scalar[W], max_steps: Int) -> OdeState[W]:
    var y = wb
    var f = y + n
    var k = f + n
    var yn = k + 7 * n
    var yo = yn + n
    var t1 = yo + n
    var t2 = t1 + n
    var dd = f + n
    var jm = dd + 8 * n
    var mi = jm + n * n
    var luw = mi + n * n
    var rr = luw + n * n
    var dcopy = rr + 3 * 36
    var yp = dcopy + 6 * n
    var psi = yp + n
    var dv = psi + n
    var dy = dv + n
    var sc = dy + n
    var er = sc + n
    if method == PK_METHOD_BDF:
        t1 = er + n
        t2 = t1 + n
        yn = t2 + n
    # newton_tol = max(10 EPS / rtol, min(0.03, rtol ** 0.5))
    var zero = oint[W](0)
    var ntol = omax(oq(om(oint[W](10), ode_eps[W]()), rtol), omin(onum[W, 0.03](), osqrt(rtol)))
    return OdeState[W](method, n, y, f, k, yn, yo, t1, t2, dd, jm, mi, luw, rr, dcopy, yp, psi, dv, dy, sc, er, pivb,
                       zero, zero, zero, zero, 1, 0, False, False, rtol, atol, max_step, first_step,
                       ntol, 0, 0, 0, 0, max_steps, zero)


# ---------------------------------------------------------------- the right-hand side (lane w741)
trait OdeField:
    """dy/dt = f(t, y) and its Jacobian. `prm`, `pb`, `spec` and `ws[r_at ..]` are the field's own words, as the
    solver's caller gave them; every call reads the state at ws[x_at ..] and writes at ws[f_at ..] or ws[j_at ..]."""

    comptime TIMED: Bool       # f reads t: the stage times are formed
    comptime VECTOR_TOL: Bool  # rtol and atol are n words each at prm[pb ..] and prm[pb + n ..], not two scalars
    comptime RETRY: Bool       # a trial step whose values overflow is tried again shorter, as SciPy's is; else a refusal
    comptime CONTROLLED: Bool  # an explicit pair's step size by the four RK_* words after its tableau, not by the constants

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        """f(t, x)."""
        ...

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        """d f / d x at (t, x), n x n column-major."""
        ...

    @staticmethod
    @always_inline
    def rhs_in[W: DType](prm: MutPointer[Scalar[W], MutAnyOrigin], pb: Int, spec: IPtr, n: Int, ws: MutPointer[Scalar[W], MutAnyOrigin],
                         x_at: Int, r_at: Int, f_at: Int, t: Scalar[W]):
        """`rhs` over the integration's word W: what the explicit steps call. A field that is float32 alone has this body; one
        that has float64 too writes its own (optimize/ivp_body.mojo `ProgramField`)."""
        comptime assert W == DType.float32, "this right-hand side is float32's alone"
        Self.rhs(rebind[FPtr](prm), pb, spec, n, rebind[FPtr](ws), x_at, r_at, f_at, rebind[Float32](t))


struct PkTerms(OdeField):
    """The pharmacometric catalogue: K x + r + terms (pkpd/rhs_bodies.mojo), r at ws[r_at ..]; it reads no time."""

    comptime TIMED = False
    comptime VECTOR_TOL = False
    comptime RETRY = False
    comptime CONTROLLED = False

    @staticmethod
    @always_inline
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        pk_rhs(prm, pb, spec, n, ws, x_at, ws, r_at, ws, f_at)

    @staticmethod
    @always_inline
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        pk_jac(prm, pb, spec, n, ws, x_at, ws, j_at)


# ---------------------------------------------------------------- what an implicit step solves (lane w1202)
trait ImplicitSystem:
    """THE EQUATIONS A STEP OF BDF OR RADAU SOLVES, F(t, y, y') = 0 with M = dF/dy' and J = dF/dy, as the two steps below
    ask for them. An ordinary equation is F = y' - f(t, y): M = I and J = -df/dy (`OdeSystem`, whose statements are the ones
    the steps held before). A differential-algebraic one has a singular M (dae/system.mojo). The predictor, the
    convergence test, the error, the step sizes, the order and the interpolant are the steps' own, for both.

    `r_at` is the system's own scratch; the matrices are column-major. A step writes o.nfev, o.njev through these."""

    comptime RETRY: Bool  # OdeField's
    comptime MIXED: Bool  # an equation may join components of very different sizes: `_NOISE_NORM`

    @staticmethod
    def rtol(o: PkOde, prm: FPtr, pb: Int, i: Int) -> Float32:
        ...

    @staticmethod
    def atol(o: PkOde, prm: FPtr, pb: Int, i: Int) -> Float32:
        ...

    @staticmethod
    def entry(o: PkOde, ws: FPtr, r_at: Int, mu: Float32, h: Float32, i: Int, j: Int) -> Float32:
        """(mu M + h J)[i, j]."""
        ...

    @staticmethod
    def mass(o: PkOde, ws: FPtr, r_at: Int, mu: Float32, i: Int, j: Int) -> Float32:
        """(mu M)[i, j]."""
        ...

    @staticmethod
    def bdf_right(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, c: Float32, t: Float32) -> Bool:
        """-c F(t, y, (psi + d) / c) at the iterate y = ws[o.yn ..], d = ws[o.dv ..], into ws[o.t1 ..]; False where it is not
        finite."""
        ...

    @staticmethod
    def bdf_matrices(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, c: Float32, t: Float32):
        """J (and M) at the predicted state ws[o.yp ..]."""
        ...

    @staticmethod
    def radau_right(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t: Float32, h: Float32, h_lu: Float32,
                    m_real: Float32, m_re: Float32, m_im: Float32) -> Bool:
        """The three right-hand sides of a Newton step, -h_lu T^-1 F at the stages Z = ws[o.dcopy ..], into ws[o.dv ..]; False
        where one is not finite. m_*: the eigenvalues of A^-1 times h_lu / h."""
        ...

    @staticmethod
    def radau_matrices(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, x_at: Int, t: Float32):
        """J (and M) at the state ws[x_at ..], whose slope is ws[o.f ..]."""
        ...

    @staticmethod
    def radau_error(o: PkOde, ws: FPtr, r_at: Int):
        """M times ws[o.t1 ..], in place: h y' + E Z becomes the right-hand side of the error."""
        ...

    @staticmethod
    def radau_error_again(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, h_lu: Float32, t: Float32):
        """That right-hand side once more, with the slope at y + the first error (ws[o.t2 ..])."""
        ...

    @staticmethod
    def radau_slope(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, h: Float32, t: Float32):
        """y' at the step's end ws[o.yn ..] into ws[o.f ..]."""
        ...


#: A MIXED system's Newton correction, in units of the tolerance, that ends the iteration when it stops shrinking: the
#: residual of an equation that joins a large and a small component is known to the large one's rounding only, and a tenth of
#: what the error test allows is no reason to refuse a step. y1 + y2 = 1 in float32 is known to 6e-8, so a y2 near 0 with atol 1e-6
#: moves by 0.06 of its tolerance for ever: above the Newton tolerance (0.03 at most), and a shorter step changes nothing, since
#: the equation has no h: without the rule the step is halved until it is refused. WHAT IT CHANGES: such a step is accepted
#: with its last correction, at most 0.1 of the tolerance, left out, where the Newton tolerance would leave 0.03. An iteration
#: that shrinks as it should never meets it, nor does an ordinary equation (MIXED is False: no instruction). The 0.1 is
#: reasoned, not fitted to a run
comptime _NOISE_NORM = Float32(0.1)


# (The tangent system's field, `PkTangent`, and its begin and step are pkpd/tangent_ode.mojo's: audit w1116a moved
# them out of this file, which the initial-value solvers of other families import, so that an edit to the
# pharmacometrics sensitivities' catalogue rebuilds the pharmacometrics libraries alone. What they read here: `OdeField`,
# `ode_begin`, `_rk_step` and `_bdf_step`, with HEAD.)


@always_inline
def _rtol_of[F: OdeField, W: DType = DType.float32](o: OdeState[W], prm: MutPointer[Scalar[W], MutAnyOrigin], pb: Int, i: Int) -> Scalar[W]:
    comptime if F.VECTOR_TOL:
        return prm[unsafe_offset=pb + i]
    else:
        return o.rtol


@always_inline
def _atol_of[F: OdeField, W: DType = DType.float32](o: OdeState[W], prm: MutPointer[Scalar[W], MutAnyOrigin], pb: Int, i: Int) -> Scalar[W]:
    comptime if F.VECTOR_TOL:
        return prm[unsafe_offset=pb + o.n + i]
    else:
        return o.atol


# ---------------------------------------------------------------- the explicit pairs' coefficients
@always_inline
def ode_rk_stages(method: Int) -> Int:
    """The stages of one step (SciPy's n_stages); f at the step's end follows them in K."""
    if method == PK_METHOD_RK23:
        return 3
    if method == PK_METHOD_DOP853:
        return 12
    return 6


@always_inline
def ode_rk_rows(method: Int) -> Int:
    """The rows of K: the stages, f at the step's end, and DOP853's three more of its dense output."""
    return 16 if method == PK_METHOD_DOP853 else ode_rk_stages(method) + 1


@always_inline
def ode_error_order(method: Int) -> Int:
    """SciPy's error_estimator_order (BDF starts at order 1)."""
    if method == PK_METHOD_RK45:
        return 4
    if method == PK_METHOD_RK23:
        return 2
    if method == PK_METHOD_DOP853:
        return 7
    if method == PK_METHOD_RADAU:
        return 3
    return 1


@always_inline
def _rk_exponent[W: DType, M: Int]() -> Scalar[W]:
    """SciPy's error_exponent, -1 / (error_estimator_order + 1)."""
    comptime if M == PK_METHOD_RK23:
        return onum[W, -1.0 / 3.0]()
    elif M == PK_METHOD_DOP853:
        return onum[W, -0.125]()
    else:
        return onum[W, -0.2]()


# The tableaus are core/rk_tableau.mojo's (lane w883: their one home; nothing of them is written here). RK45's are
# its inlined functions (`_dp_*` below are those, by import); RK23's and DOP853's are its words, lent after the 2 n
# tolerance words at prm[pb ..], W = ode_rk_rows(method), in the layout that module states (`ode_tab_c`, `ode_tab_e`).
@always_inline
def ode_tab_dense(method: Int, w: Int) -> Int:
    return rk_tab_dense(method == PK_METHOD_DOP853, w)


@always_inline
def ode_tab_words(method: Int) -> Int:
    """The whole tableau's words: none for RK45 (constants of the code) and BDF."""
    if method == PK_METHOD_RK23:
        return ode_tab_dense(method, 4) + 12
    if method == PK_METHOD_DOP853:
        return ode_tab_dense(method, 16) + 64
    return 0


@always_inline
def _rk_a[M: Int, W: DType = DType.float32](prm: MutPointer[Scalar[W], MutAnyOrigin], tab: Int, s: Int, j: Int) -> Scalar[W]:
    comptime if M == PK_METHOD_RK45:
        return _dp_a[W](s, j)
    else:
        return prm[unsafe_offset=tab + s * ode_rk_rows(M) + j]


@always_inline
def _rk_b[M: Int, W: DType = DType.float32](prm: MutPointer[Scalar[W], MutAnyOrigin], tab: Int, j: Int) -> Scalar[W]:
    comptime if M == PK_METHOD_RK45:
        return _dp_b[W](j)
    else:
        return prm[unsafe_offset=tab + ode_rk_stages(M) * ode_rk_rows(M) + j]


@always_inline
def _rk_c[M: Int, W: DType = DType.float32](prm: MutPointer[Scalar[W], MutAnyOrigin], tab: Int, s: Int) -> Scalar[W]:
    comptime if M == PK_METHOD_RK45:
        return _dp_c[W](s)
    else:
        return prm[unsafe_offset=tab + ode_tab_c(ode_rk_rows(M)) + s]


@always_inline
def _rk_e[M: Int, W: DType = DType.float32](prm: MutPointer[Scalar[W], MutAnyOrigin], tab: Int, j: Int) -> Scalar[W]:
    comptime if M == PK_METHOD_RK45:
        return _dp_e[W](j)
    else:
        return prm[unsafe_offset=tab + ode_tab_e(ode_rk_rows(M)) + j]


# ---------------------------------------------------------------- BDF constants (SciPy BDF.__init__)
@always_inline
def _bdf_gamma(k: Int) -> Float32:
    if k == 0:
        return Float32(0.0)
    if k == 1:
        return Float32(1.0)
    if k == 2:
        return Float32(1.0 + 1.0 / 2.0)
    if k == 3:
        return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0)
    if k == 4:
        return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0)
    return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0 + 1.0 / 5.0)


@always_inline
def _bdf_alpha(k: Int) -> Float32:
    """(1 - kappa) gamma, kappa = [0, -0.1850, -1/9, -0.0823, -0.0415, 0]."""
    if k == 0:
        return Float32(0.0)
    if k == 1:
        return Float32((1.0 + 0.1850) * 1.0)
    if k == 2:
        return Float32((1.0 + 1.0 / 9.0) * (1.0 + 1.0 / 2.0))
    if k == 3:
        return Float32((1.0 + 0.0823) * (1.0 + 1.0 / 2.0 + 1.0 / 3.0))
    if k == 4:
        return Float32((1.0 + 0.0415) * (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0))
    return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0 + 1.0 / 5.0)


@always_inline
def _bdf_error_const(k: Int) -> Float32:
    """kappa gamma + 1 / (k + 1)."""
    if k == 0:
        return Float32(1.0)
    if k == 1:
        return Float32(-0.1850 * 1.0 + 1.0 / 2.0)
    if k == 2:
        return Float32(-(1.0 / 9.0) * (1.0 + 1.0 / 2.0) + 1.0 / 3.0)
    if k == 3:
        return Float32(-0.0823 * (1.0 + 1.0 / 2.0 + 1.0 / 3.0) + 1.0 / 4.0)
    if k == 4:
        return Float32(-0.0415 * (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0) + 1.0 / 5.0)
    return Float32(1.0 / 6.0)


# ---------------------------------------------------------------- shared pieces
def _rhs[F: OdeField, W: DType = DType.float32](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, x_at: Int,
                                                r_at: Int, f_at: Int, t: Scalar[W]):
    F.rhs_in[W](prm, pb, spec, o.n, ws, x_at, r_at, f_at, t)
    o.nfev += 1


def _select_initial_step[F: OdeField, HEAD: Bool, W: DType = DType.float32](
    mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int, t_bound: Scalar[W], order: Int) -> Scalar[W]:
    """SciPy `select_initial_step` (common.py) for y = ws[o.y], f0 = ws[o.f]; scratch o.t1, o.t2.
    HEAD (lane w1116; True for the tangent system under RK45 alone, pkpd/tangent_bodies.mojo): the three norms read
    the first n / 2 components, the amounts, so the step is the one the amounts' own system starts with. False: `ne`
    is n and every statement is the one it was."""
    var n = o.n
    var ne = n
    comptime if HEAD:
        ne = n // 2
    var interval = os(t_bound, o.t)
    var zero = oint[W](0)
    if not ugt(interval, zero):
        return zero
    var s0 = zero
    var s1 = zero
    for i in range(ne):
        var scale = ofma(uabs(ws[unsafe_offset=o.y + i]), _rtol_of[F, W](o, prm, pb, i), _atol_of[F, W](o, prm, pb, i))
        var a = oq(ws[unsafe_offset=o.y + i], scale)
        var b = oq(ws[unsafe_offset=o.f + i], scale)
        s0 = ofma(a, a, s0)
        s1 = ofma(b, b, s1)
    var d0 = osqrt(oq(s0, oint[W](ne)))
    var d1 = osqrt(oq(s1, oint[W](ne)))
    var h0: Scalar[W]
    if ult(d0, onum[W, 1e-5]()) or ult(d1, onum[W, 1e-5]()):
        h0 = onum[W, 1e-6]()
    else:
        h0 = om(onum[W, 0.01](), oq(d0, d1))
    h0 = omin(h0, interval)
    for i in range(n):
        ws[unsafe_offset=o.t1 + i] = ofma(h0, ws[unsafe_offset=o.f + i], ws[unsafe_offset=o.y + i])
    var ts = zero
    comptime if F.TIMED:
        ts = oa(o.t, h0)
    _rhs[F, W](o, ws, prm, pb, spec, o.t1, r_at, o.t2, ts)
    var s2 = zero
    for i in range(ne):
        var scale = ofma(uabs(ws[unsafe_offset=o.y + i]), _rtol_of[F, W](o, prm, pb, i), _atol_of[F, W](o, prm, pb, i))
        var c = oq(os(ws[unsafe_offset=o.t2 + i], ws[unsafe_offset=o.f + i]), scale)
        s2 = ofma(c, c, s2)
    var d2 = oq(osqrt(oq(s2, oint[W](ne))), h0)
    var h1: Scalar[W]
    if ule(d1, onum[W, 1e-15]()) and ule(d2, onum[W, 1e-15]()):
        h1 = omax(onum[W, 1e-6](), om(h0, onum[W, 1e-3]()))
    else:
        h1 = opow(oq(onum[W, 0.01](), omax(d1, d2)), oq(oint[W](1), oint[W](order + 1)))
    return omin(omin(omin(om(oint[W](100), h0), h1), interval), o.max_step)


def pk_ode_begin(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t: Float32, t_bound: Float32):
    """Restart the solver at (t, ws[o.y]) under the input ws[r_at]: a new piece, as `solve_ivp` starts one. The
    piece runs in local time from 0 (o.t0 = t): the right-hand side does not read time, and SciPy's floor
    10 * spacing(t) then bounds a step by the time since the piece began, as float64 absolute time does in SciPy.
    Absolute float32 time made that floor 1.9e-5 h at t = 24, above the steps a fast transient after a dose needs
    (fn-pkpd-simulate-bdf, TMDD kon 50, refused at its ADDL dose on the L40S smokes of 1a2b017793 and 79542eaaa0)."""
    var order = 4 if o.method == PK_METHOD_RK45 else 1
    ode_begin[PkTerms, False](o, ws, prm, pb, spec, r_at, t, t_bound, order)


@always_inline
def ode_begin[F: OdeField, HEAD: Bool](mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t: Float32,
                                       t_bound: Float32, order: Int):
    """`pk_ode_begin` over the field F, `order` the method's `ode_error_order` (HEAD: `_select_initial_step`'s)."""
    _first_step_from[F, HEAD](o, ws, prm, pb, spec, r_at, t, t_bound, order)
    if o.method == PK_METHOD_BDF:
        bdf_begin(o, ws)
        F.jac(prm, pb, spec, o.n, ws, o.y, r_at, o.jm, Float32(0))
        o.njev += 1


@always_inline
def _first_step_from[F: OdeField, HEAD: Bool, W: DType = DType.float32](
    mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int, t: Scalar[W], t_bound: Scalar[W], order: Int):
    """The slope at the start ws[o.y ..], local time 0, and the first step: the whole beginning of an explicit pair."""
    var zero = oint[W](0)
    o.t0 = t
    o.t = zero
    o.t_old = zero
    o.h_prev = zero
    var t_end = os(t_bound, t)
    _rhs[F, W](o, ws, prm, pb, spec, o.y, r_at, o.f, zero)
    if ugt(o.first_step, zero):
        o.h_abs = omin(o.first_step, t_end)
    else:
        o.h_abs = _select_initial_step[F, HEAD, W](o, ws, prm, pb, spec, r_at, t_end, order)


@always_inline
def bdf_begin(mut o: PkOde, ws: FPtr):
    """BDF at order 1 from the state ws[o.y ..], its slope ws[o.f ..] and the first step o.h_abs."""
    var n = o.n
    for i in range(n):
        ws[unsafe_offset=o.dd + i] = ws[unsafe_offset=o.y + i]
        ws[unsafe_offset=o.dd + n + i] = pk_m(ws[unsafe_offset=o.f + i], o.h_abs)
    for i in range(2 * n, 8 * n):
        ws[unsafe_offset=o.dd + i] = Float32(0)
    o.order = 1
    o.n_equal = 0
    o.lu_ok = False


# ---- the step-size control of a CONTROLLED field (lane w819: the four options of scipy.integrate.ode's 'dopri5' and 'dop853'):
# its words after the pair's tableau. Hairer's DOPRI5 and DOP853 make the next step
#     h' = h min(ifactor, max(dfactor, safety err^-(1/k - w beta) err_old^beta)),
# k = 5 and w = 3/4, or k = 8 and w = 1/5; err_old the last accepted step's error, at least 1e-4, and 1 at a rejected step.
# With beta 0 this is the constants' rule.
comptime RK_SAFETY = 0
comptime RK_DFACTOR = 1
comptime RK_IFACTOR = 2
comptime RK_BETA = 3
comptime RK_CONTROL_LEN = 4
comptime _RK_ERROR_LEAST = 1e-4


@always_inline
def _rk_least[F: OdeField, M: Int, W: DType](prm: WPtr[W], tab: Int) -> Scalar[W]:
    """The most a step is shortened."""
    comptime if F.CONTROLLED:
        return prm[unsafe_offset=tab + ode_tab_words(M) + RK_DFACTOR]
    else:
        return onum[W, 0.2]()  # (_MIN_FACTOR)


@always_inline
def _rk_most[F: OdeField, M: Int, W: DType](prm: WPtr[W], tab: Int) -> Scalar[W]:
    """The most it is lengthened."""
    comptime if F.CONTROLLED:
        return prm[unsafe_offset=tab + ode_tab_words(M) + RK_IFACTOR]
    else:
        return oint[W](10)  # (_MAX_FACTOR)


@always_inline
def _rk_wanted[F: OdeField, M: Int, W: DType](prm: WPtr[W], tab: Int, err: Scalar[W]) -> Scalar[W]:
    """safety err^-(1/k - w beta), err > 0."""
    var exponent = _rk_exponent[W, M]()
    comptime if F.CONTROLLED:
        var share = onum[W, 0.2]() if M == PK_METHOD_DOP853 else onum[W, 0.75]()
        var own = tab + ode_tab_words(M)
        return om(prm[unsafe_offset=own + RK_SAFETY], opow(err, ofma(share, prm[unsafe_offset=own + RK_BETA], exponent)))
    else:
        return om(_safety[W](), opow(err, exponent))


# ---------------------------------------------------------------- the explicit Runge-Kutta pairs (RK45, RK23, DOP853)
def _rk_step[F: OdeField, M: Int, HEAD: Bool, W: DType = DType.float32](
    mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int, t_bound: Scalar[W]) -> Int:
    """SciPy `RungeKutta._step_impl` for the pair M (its coefficients: `_rk_a` .. `_rk_e`).
    HEAD (lane w1116; True for the tangent system under RK45 alone, pkpd/tangent_bodies.mojo): the error norm is the
    first n / 2 components', the amounts', so every trial is accepted, rejected and resized exactly as the amounts'
    own step is, and the second half is carried through the same stages: the derivative of that step. False: the
    statements are the ones they were (the two HEAD branches below compile to the old lines)."""
    comptime STAGES = ode_rk_stages(M)
    var tab = pb + 2 * o.n  # the coefficient words (none for RK45), then a CONTROLLED field's RK_* words
    var n = o.n
    var t = o.t
    var zero = oint[W](0)
    var one = oint[W](1)
    var min_step = omax(om(oint[W](10), oulp_next(t)), _step_floor[W]())
    var h_abs = o.h_abs
    if ugt(h_abs, o.max_step):
        h_abs = o.max_step
    elif ult(h_abs, min_step):
        h_abs = min_step
    var rejected = False
    while True:  # driver-loop: over the rejected trials of one step (each shrinks h by at least 0.2..0.9)
        if ult(h_abs, min_step):
            return PK_ODE_TOO_SMALL
        var t_new = oa(t, h_abs)
        if ugt(t_new, t_bound):
            t_new = t_bound
        var h = os(t_new, t)
        h_abs = h
        # stages: K0 = f; Ks = f(y + h sum_{j<s} a_sj Kj)
        for i in range(n):
            ws[unsafe_offset=o.k + i] = ws[unsafe_offset=o.f + i]
        for s in range(1, STAGES):
            for i in range(n):
                var acc = zero
                for j in range(s):
                    acc = ofma(_rk_a[M, W](prm, tab, s, j), ws[unsafe_offset=o.k + j * n + i], acc)
                ws[unsafe_offset=o.t1 + i] = ofma(h, acc, ws[unsafe_offset=o.y + i])
            var ts = zero
            comptime if F.TIMED:
                ts = ofma(_rk_c[M, W](prm, tab, s), h, t)
            _rhs[F, W](o, ws, prm, pb, spec, o.t1, r_at, o.k + s * n, ts)
        for i in range(n):
            var acc = zero
            for j in range(STAGES):
                acc = ofma(_rk_b[M, W](prm, tab, j), ws[unsafe_offset=o.k + j * n + i], acc)
            ws[unsafe_offset=o.yn + i] = ofma(h, acc, ws[unsafe_offset=o.y + i])
        _rhs[F, W](o, ws, prm, pb, spec, o.yn, r_at, o.k + STAGES * n, t_new)
        var s2 = zero
        var s3 = zero  # DOP853's second estimate
        var finite = True
        for i in range(n):
            var scale = ofma(omax(uabs(ws[unsafe_offset=o.y + i]), uabs(ws[unsafe_offset=o.yn + i])), _rtol_of[F, W](o, prm, pb, i),
                             _atol_of[F, W](o, prm, pb, i))
            var e = zero
            comptime if M == PK_METHOD_DOP853:
                var e3 = zero
                for j in range(STAGES + 1):
                    e = ofma(_rk_e[M, W](prm, tab, j), ws[unsafe_offset=o.k + j * n + i], e)
                    e3 = ofma(prm[unsafe_offset=tab + ode_tab_e(16) + 16 + j], ws[unsafe_offset=o.k + j * n + i], e3)
                var w3 = oq(e3, scale)
                s3 = ofma(w3, w3, s3)
            else:
                for j in range(STAGES + 1):
                    e = ofma(_rk_e[M, W](prm, tab, j), ws[unsafe_offset=o.k + j * n + i], e)
                e = om(e, h)
            var w = oq(e, scale)
            comptime if HEAD:
                if i < n // 2:
                    s2 = ofma(w, w, s2)
            else:
                s2 = ofma(w, w, s2)
            if not ofinite(ws[unsafe_offset=o.yn + i]):
                finite = False
        comptime if not F.RETRY:
            if not finite:
                return PK_ODE_NONFINITE
        var err: Scalar[W]
        comptime if M == PK_METHOD_DOP853:
            # SciPy: |h| |e5|^2 / sqrt((|e5|^2 + 0.01 |e3|^2) n), 0 when both are 0
            var both = ofma(onum[W, 0.01](), s3, s2)
            err = zero if ueq(both, zero) else oq(om(h, s2), osqrt(om(both, oint[W](n))))
        else:
            comptime if HEAD:
                err = osqrt(oq(s2, oint[W](n // 2)))
            else:
                err = osqrt(oq(s2, oint[W](n)))
        comptime if F.RETRY:
            # SciPy's error norm is then inf or NaN, and max(MIN_FACTOR, ...) of either is MIN_FACTOR
            if not finite or not ofinite(err):
                h_abs = om(h_abs, _rk_least[F, M, W](prm, tab))
                rejected = True
                continue
        if ult(err, one):
            var factor: Scalar[W]
            if ueq(err, zero):
                factor = _rk_most[F, M, W](prm, tab)
            else:
                var wanted = _rk_wanted[F, M, W](prm, tab, err)
                comptime if F.CONTROLLED:  # err_old is the word ws[o.t2], which no explicit pair's step uses
                    var beta = prm[unsafe_offset=tab + ode_tab_words(M) + RK_BETA]
                    if ugt(beta, zero):
                        wanted = om(wanted, opow(ws[unsafe_offset=o.t2], beta))
                    wanted = omax(_rk_least[F, M, W](prm, tab), wanted)
                factor = omin(_rk_most[F, M, W](prm, tab), wanted)
            comptime if F.CONTROLLED:
                ws[unsafe_offset=o.t2] = omax(err, onum[W, _RK_ERROR_LEAST]())
            if rejected:
                factor = omin(one, factor)
            h_abs = om(h_abs, factor)
            o.h_prev = h
            for i in range(n):
                ws[unsafe_offset=o.yo + i] = ws[unsafe_offset=o.y + i]
                ws[unsafe_offset=o.y + i] = ws[unsafe_offset=o.yn + i]
                ws[unsafe_offset=o.f + i] = ws[unsafe_offset=o.k + STAGES * n + i]
            o.t_old = t
            o.t = t_new
            o.h_abs = h_abs
            return PK_ODE_OK
        h_abs = om(h_abs, omax(_rk_least[F, M, W](prm, tab), _rk_wanted[F, M, W](prm, tab, err)))
        rejected = True
    return PK_ODE_TOO_SMALL  # not reached: the loop returns


def _rk45_dense[W: DType = DType.float32](o: OdeState[W], ws: WPtr[W], tt: Scalar[W], dst: WPtr[W], db: Int):
    """y(tt) for tt in [t_old, t] (SciPy RkDenseOutput: y_old + h Q p, Q = K^T P, p = (x, x^2, x^3, x^4))."""
    var n = o.n
    var h = o.h_prev
    var x = oq(os(tt, o.t_old), h)
    var p1 = x
    var p2 = om(p1, x)
    var p3 = om(p2, x)
    var p4 = om(p3, x)
    for i in range(n):
        var acc = oint[W](0)
        for s in range(7):
            var w = om(_dp_p[W](s, 0), p1)
            w = ofma(_dp_p[W](s, 1), p2, w)
            w = ofma(_dp_p[W](s, 2), p3, w)
            w = ofma(_dp_p[W](s, 3), p4, w)
            acc = ofma(ws[unsafe_offset=o.k + s * n + i], w, acc)
        dst[unsafe_offset=db + i] = ofma(h, acc, ws[unsafe_offset=o.yo + i])


@always_inline
def _rk23_weight[W: DType](prm: WPtr[W], at: Int, s: Int, x: Scalar[W]) -> Scalar[W]:
    """Row s of P at (x, x^2, x^3), by Horner."""
    return om(x, ofma(x, ofma(x, prm[unsafe_offset=at + 3 * s + 2], prm[unsafe_offset=at + 3 * s + 1]), prm[unsafe_offset=at + 3 * s]))


def _rk23_dense[W: DType = DType.float32](o: OdeState[W], ws: WPtr[W], prm: WPtr[W], tab: Int, tt: Scalar[W], dst: WPtr[W], db: Int):
    """`_rk45_dense` for RK23 (lane w741): SciPy's cubic Hermite, the weights of the four stages formed once."""
    var n = o.n
    var h = o.h_prev
    var x = oq(os(tt, o.t_old), h)
    var at = tab + ode_tab_dense(PK_METHOD_RK23, 4)
    var w0 = _rk23_weight[W](prm, at, 0, x)
    var w1 = _rk23_weight[W](prm, at, 1, x)
    var w2 = _rk23_weight[W](prm, at, 2, x)
    var w3 = _rk23_weight[W](prm, at, 3, x)
    for i in range(n):
        var acc = om(ws[unsafe_offset=o.k + i], w0)
        acc = ofma(ws[unsafe_offset=o.k + n + i], w1, acc)
        acc = ofma(ws[unsafe_offset=o.k + 2 * n + i], w2, acc)
        acc = ofma(ws[unsafe_offset=o.k + 3 * n + i], w3, acc)
        dst[unsafe_offset=db + i] = ofma(h, acc, ws[unsafe_offset=o.yo + i])


def _dop853_prepare[F: OdeField, W: DType = DType.float32](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int):
    """SciPy `DOP853._dense_output_impl` (lane w741): the three extra stages of the last step and the interpolant's
    seven rows F at ws[o.dd ..]; once per step that is evaluated inside."""
    var n = o.n
    var h = o.h_prev
    var tab = pb + 2 * n
    for s in range(13, 16):  # the extra stages, each reading the earlier ones
        for i in range(n):
            var acc = oint[W](0)
            for j in range(s):
                acc = ofma(prm[unsafe_offset=tab + s * 16 + j], ws[unsafe_offset=o.k + j * n + i], acc)
            ws[unsafe_offset=o.t1 + i] = ofma(h, acc, ws[unsafe_offset=o.yo + i])
        var ts = oint[W](0)
        comptime if F.TIMED:
            ts = ofma(prm[unsafe_offset=tab + ode_tab_c(16) + s], h, o.t_old)
        _rhs[F, W](o, ws, prm, pb, spec, o.t1, r_at, o.k + s * n, ts)
    var d_at = tab + ode_tab_dense(PK_METHOD_DOP853, 16)
    for i in range(n):
        var delta = os(ws[unsafe_offset=o.y + i], ws[unsafe_offset=o.yo + i])
        var hf = om(h, ws[unsafe_offset=o.k + i])
        ws[unsafe_offset=o.dd + i] = delta
        ws[unsafe_offset=o.dd + n + i] = os(hf, delta)
        ws[unsafe_offset=o.dd + 2 * n + i] = os(om(oint[W](2), delta), ofma(h, ws[unsafe_offset=o.f + i], hf))
        for r in range(4):  # D's rows
            var acc = oint[W](0)
            for j in range(16):
                acc = ofma(prm[unsafe_offset=d_at + r * 16 + j], ws[unsafe_offset=o.k + j * n + i], acc)
            ws[unsafe_offset=o.dd + (3 + r) * n + i] = om(h, acc)


def _dop853_dense[W: DType = DType.float32](o: OdeState[W], ws: WPtr[W], tt: Scalar[W], dst: WPtr[W], db: Int):
    """SciPy `Dop853DenseOutput` over the rows `_dop853_prepare` left."""
    var n = o.n
    var x = oq(os(tt, o.t_old), o.h_prev)
    var x1 = os(oint[W](1), x)
    for i in range(n):
        var acc = oint[W](0)
        for r in range(7):  # the rows, last to first, by x and 1 - x in turn
            acc = oa(acc, ws[unsafe_offset=o.dd + (6 - r) * n + i])
            acc = om(acc, x if r % 2 == 0 else x1)
        dst[unsafe_offset=db + i] = oa(acc, ws[unsafe_offset=o.yo + i])


# ---------------------------------------------------------------- BDF
def _compute_r(ws: FPtr, at: Int, order: Int, factor: Float32):
    """SciPy `compute_R(order, factor)`, (order + 1)^2 words row-major with stride 6 at ws[at]."""
    for j in range(order + 1):
        ws[unsafe_offset=at + j] = Float32(1.0)
    for i in range(1, order + 1):
        for j in range(order + 1):
            var mij: Float32
            if j == 0:
                mij = Float32(0)
            else:
                mij = pk_q(pk_s(Float32(i - 1), pk_m(factor, Float32(j))), Float32(i))
            ws[unsafe_offset=at + i * 6 + j] = pk_m(ws[unsafe_offset=at + (i - 1) * 6 + j], mij)


def _change_d(o: PkOde, ws: FPtr, order: Int, factor: Float32):
    """SciPy `change_D`: D[:order+1] = (R U)^T D[:order+1]."""
    var n = o.n
    var r_at = o.rr
    var u_at = o.rr + 36
    var ru = o.rr + 72
    _compute_r(ws, r_at, order, factor)
    _compute_r(ws, u_at, order, Float32(1.0))
    for i in range(order + 1):
        for j in range(order + 1):
            var acc = Float32(0)
            for k in range(order + 1):
                acc = pk_fma(ws[unsafe_offset=r_at + i * 6 + k], ws[unsafe_offset=u_at + k * 6 + j], acc)
            ws[unsafe_offset=ru + i * 6 + j] = acc
    for i in range((order + 1) * n):
        ws[unsafe_offset=o.dcopy + i] = ws[unsafe_offset=o.dd + i]
    for i in range(order + 1):
        for c in range(n):
            var acc = Float32(0)
            for k in range(order + 1):
                acc = pk_fma(ws[unsafe_offset=ru + k * 6 + i], ws[unsafe_offset=o.dcopy + k * n + c], acc)
            ws[unsafe_offset=o.dd + i * n + c] = acc


def _bdf_lu[S: ImplicitSystem](mut o: PkOde, ws: FPtr, piv: IPtr, r_at: Int, c: Float32) -> Bool:
    """(M + c J)^-1, an ordinary equation's (I - c df/dy)^-1, through `lu_inverse` (on a copy: it factors in place)."""
    var n = o.n
    for j in range(n):
        for i in range(n):
            ws[unsafe_offset=o.luw + i + j * n] = S.entry(o, ws, r_at, Float32(1.0), c, i, j)
    o.nlu += 1
    var info = lu_inverse(ws, o.luw, ws, o.mi, n, piv, o.piv)
    o.lu_ok = info == Int32(0)
    return o.lu_ok


def _scaled_rms(ws: FPtr, v: Int, sc: Int, n: Int, mult: Float32) -> Float32:
    var s = Float32(0)
    for i in range(n):
        var w = pk_q(pk_m(mult, ws[unsafe_offset=v + i]), ws[unsafe_offset=sc + i])
        s = pk_fma(w, w, s)
    return pk_sqrt(pk_q(s, Float32(n)))


@always_inline
def _mat_vec(ws: FPtr, m_at: Int, n: Int, v_at: Int, dst_at: Int):
    """ws[dst_at ..] = M v, M n x n column-major: a Newton step through the inverse, a row's sum ascending."""
    for i in range(n):
        var acc = Float32(0)
        for k in range(n):
            acc = pk_fma(ws[unsafe_offset=m_at + i + k * n], ws[unsafe_offset=v_at + k], acc)
        ws[unsafe_offset=dst_at + i] = acc


@always_inline
def _rounding_norm(rtol: Float32) -> Float32:
    """The scaled norm of a Newton correction of 4 spacings of the state (lane w741a). A stiff component at rest has
    corrections of that size whose rate is near 1, however short the step: SciPy's test of the rate would refuse the
    iteration and halve h, over and over; float64 meets this only at tolerances near its own spacing. Such a
    correction ends the iteration instead. It is under half of the Newton tolerance's own floor, 10 EPS / rtol."""
    return pk_q(pk_m(Float32(4.0), _EPS32), rtol)


struct OdeSystem[F: OdeField](ImplicitSystem):
    """dy/dt = f(t, y) as the implicit steps' system: M = I, and ws[o.jm ..] holds df/dy, not its negative."""

    comptime RETRY = Self.F.RETRY
    comptime MIXED = False

    @staticmethod
    @always_inline
    def rtol(o: PkOde, prm: FPtr, pb: Int, i: Int) -> Float32:
        return _rtol_of[Self.F](o, prm, pb, i)

    @staticmethod
    @always_inline
    def atol(o: PkOde, prm: FPtr, pb: Int, i: Int) -> Float32:
        return _atol_of[Self.F](o, prm, pb, i)

    @staticmethod
    @always_inline
    def entry(o: PkOde, ws: FPtr, r_at: Int, mu: Float32, h: Float32, i: Int, j: Int) -> Float32:
        var v = -pk_m(h, ws[unsafe_offset=o.jm + i + j * o.n])
        if i == j:
            v = pk_a(mu, v)
        return v

    @staticmethod
    @always_inline
    def mass(o: PkOde, ws: FPtr, r_at: Int, mu: Float32, i: Int, j: Int) -> Float32:
        if i == j:
            return mu
        return Float32(0)

    @staticmethod
    @always_inline
    def bdf_right(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, c: Float32, t: Float32) -> Bool:
        var n = o.n
        _rhs[Self.F](o, ws, prm, pb, spec, o.yn, r_at, o.f, t)
        var fin = True
        for i in range(n):
            if not pk_finite(ws[unsafe_offset=o.f + i]):
                fin = False
        if not fin:
            return False
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = pk_s(pk_s(pk_m(c, ws[unsafe_offset=o.f + i]), ws[unsafe_offset=o.psi + i]), ws[unsafe_offset=o.dv + i])
        return True

    @staticmethod
    @always_inline
    def bdf_matrices(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, c: Float32, t: Float32):
        Self.F.jac(prm, pb, spec, o.n, ws, o.yp, r_at, o.jm, t)

    @staticmethod
    @always_inline
    def radau_right(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t: Float32, h: Float32, h_lu: Float32,
                    m_real: Float32, m_re: Float32, m_im: Float32) -> Bool:
        var n = o.n
        for s in range(3):
            for i in range(n):
                ws[unsafe_offset=o.t1 + i] = pk_a(ws[unsafe_offset=o.y + i], ws[unsafe_offset=o.dcopy + s * n + i])
            var ts = Float32(0)
            comptime if Self.F.TIMED:
                ts = pk_fma(_radau_c(s), h, t)
            _rhs[Self.F](o, ws, prm, pb, spec, o.t1, r_at, o.dv + s * n, ts)
        var fin = True
        for i in range(3 * n):
            if not pk_finite(ws[unsafe_offset=o.dv + i]):
                fin = False
        if not fin:
            return False
        for i in range(n):  # the residuals, in place of F
            var a = ws[unsafe_offset=o.dv + i]
            var b = ws[unsafe_offset=o.dv + n + i]
            var c = ws[unsafe_offset=o.dv + 2 * n + i]
            var w1 = ws[unsafe_offset=o.psi + n + i]
            var w2 = ws[unsafe_offset=o.psi + 2 * n + i]
            ws[unsafe_offset=o.dv + i] = pk_s(pk_m(h_lu, _radau_ti0(a, b, c)), pk_m(m_real, ws[unsafe_offset=o.psi + i]))
            ws[unsafe_offset=o.dv + n + i] = pk_s(pk_m(h_lu, _radau_ti1(a, b, c)), pk_fma(m_re, w1, pk_m(m_im, w2)))
            ws[unsafe_offset=o.dv + 2 * n + i] = pk_s(pk_m(h_lu, _radau_ti2(a, b, c)), pk_s(pk_m(m_re, w2), pk_m(m_im, w1)))
        return True

    @staticmethod
    @always_inline
    def radau_matrices(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, x_at: Int, t: Float32):
        Self.F.jac(prm, pb, spec, o.n, ws, x_at, r_at, o.jm, t)

    @staticmethod
    @always_inline
    def radau_error(o: PkOde, ws: FPtr, r_at: Int):
        pass

    @staticmethod
    @always_inline
    def radau_error_again(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, h_lu: Float32, t: Float32):
        var n = o.n
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = pk_a(ws[unsafe_offset=o.y + i], ws[unsafe_offset=o.t2 + i])
        _rhs[Self.F](o, ws, prm, pb, spec, o.t1, r_at, o.dv, t)
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = pk_fma(h_lu, ws[unsafe_offset=o.dv + i], ws[unsafe_offset=o.er + i])

    @staticmethod
    @always_inline
    def radau_slope(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, h: Float32, t: Float32):
        _rhs[Self.F](o, ws, prm, pb, spec, o.yn, r_at, o.f, t)


@always_inline
def _bdf_step[F: OdeField](mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                           t_bound: Float32) -> Int:
    return bdf_step_of[OdeSystem[F]](o, ws, piv, prm, pb, spec, r_at, t_bound)


def bdf_step_of[S: ImplicitSystem](mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                                   t_bound: Float32) -> Int:
    """One accepted step of BDF on the system S."""
    var n = o.n
    var t = o.t
    var min_step = pk_max(pk_m(Float32(10.0), pk_ulp_next(t)), _MIN_STEP_FLOOR)
    var h_abs: Float32
    if o.h_abs > o.max_step:
        h_abs = o.max_step
        _change_d(o, ws, o.order, pk_q(o.max_step, o.h_abs))
        o.n_equal = 0
    elif o.h_abs < min_step:
        h_abs = min_step
        _change_d(o, ws, o.order, pk_q(min_step, o.h_abs))
        o.n_equal = 0
    else:
        h_abs = o.h_abs
    var order = o.order
    var current_jac = o.jac_const
    var t_new = t
    var n_iter = 0
    while True:  # driver-loop: over the trials of one step (each halves h or shrinks it by the error factor)
        if h_abs < min_step:
            return PK_ODE_TOO_SMALL
        t_new = pk_a(t, h_abs)
        if t_new > t_bound:
            t_new = t_bound
            _change_d(o, ws, order, pk_q(pk_s(t_new, t), h_abs))
            o.n_equal = 0
            o.lu_ok = False
        var h = pk_s(t_new, t)
        h_abs = h
        # y_predict = sum D[:order+1]; scale; psi = D[1:order+1]^T gamma[1:order+1] / alpha[order]
        var alpha = _bdf_alpha(order)
        for i in range(n):
            var acc = Float32(0)
            for k in range(order + 1):
                acc = pk_a(acc, ws[unsafe_offset=o.dd + k * n + i])
            ws[unsafe_offset=o.yp + i] = acc
            ws[unsafe_offset=o.sc + i] = pk_fma(S.rtol(o, prm, pb, i), pk_abs(acc), S.atol(o, prm, pb, i))
            var ps = Float32(0)
            for k in range(1, order + 1):
                ps = pk_fma(ws[unsafe_offset=o.dd + k * n + i], _bdf_gamma(k), ps)
            ws[unsafe_offset=o.psi + i] = pk_q(ps, alpha)
        var c = pk_q(h, alpha)
        var converged = False
        while not converged:  # driver-loop: over at most two Newton solves (the second with a fresh Jacobian)
            if not o.lu_ok:
                if not _bdf_lu[S](o, ws, piv, r_at, c):
                    comptime if S.RETRY:
                        break  # no Newton step can be solved: as scipy's that does not converge, h is halved
                    else:
                        return PK_ODE_SINGULAR
            # solve_bdf_system
            for i in range(n):
                ws[unsafe_offset=o.yn + i] = ws[unsafe_offset=o.yp + i]
                ws[unsafe_offset=o.dv + i] = Float32(0)
            var dy_norm_old = Float32(-1)
            n_iter = 0
            for kk in range(_NEWTON_MAXITER):
                n_iter = kk + 1
                if not S.bdf_right(o, ws, prm, pb, spec, r_at, c, t_new):
                    break
                _mat_vec(ws, o.mi, n, o.t1, o.dy)
                var dy_norm = _scaled_rms(ws, o.dy, o.sc, n, Float32(1.0))
                var have_rate = dy_norm_old >= Float32(0)
                var rate = Float32(0)
                var settled = False
                comptime if S.RETRY:
                    settled = dy_norm <= _rounding_norm(o.rtol)
                if have_rate and not settled:
                    rate = pk_q(dy_norm, dy_norm_old)
                    if rate >= Float32(1.0):
                        comptime if S.MIXED:
                            converged = dy_norm <= _NOISE_NORM
                        break
                    var pw = Float32(1.0)
                    for _ in range(_NEWTON_MAXITER - kk):
                        pw = pk_m(pw, rate)
                    if pk_m(pk_q(pw, pk_s(Float32(1.0), rate)), dy_norm) > o.newton_tol:
                        comptime if S.MIXED:
                            converged = dy_norm <= _NOISE_NORM
                        break
                for i in range(n):
                    ws[unsafe_offset=o.yn + i] = pk_a(ws[unsafe_offset=o.yn + i], ws[unsafe_offset=o.dy + i])
                    ws[unsafe_offset=o.dv + i] = pk_a(ws[unsafe_offset=o.dv + i], ws[unsafe_offset=o.dy + i])
                if dy_norm == Float32(0) or settled or (
                    have_rate and pk_m(pk_q(rate, pk_s(Float32(1.0), rate)), dy_norm) < o.newton_tol
                ):
                    converged = True
                    break
                dy_norm_old = dy_norm
            if not converged:
                if current_jac:
                    break
                S.bdf_matrices(o, ws, prm, pb, spec, r_at, c, t_new)
                o.njev += 1
                o.lu_ok = False
                current_jac = True
        if not converged:
            h_abs = pk_m(h_abs, Float32(0.5))
            _change_d(o, ws, order, Float32(0.5))
            o.n_equal = 0
            o.lu_ok = False
            continue
        var safety = pk_q(pk_m(_SAFETY, Float32(2 * _NEWTON_MAXITER + 1)), Float32(2 * _NEWTON_MAXITER + n_iter))
        for i in range(n):
            ws[unsafe_offset=o.sc + i] = pk_fma(S.rtol(o, prm, pb, i), pk_abs(ws[unsafe_offset=o.yn + i]), S.atol(o, prm, pb, i))
        var error_norm = _scaled_rms(ws, o.dv, o.sc, n, _bdf_error_const(order))
        if error_norm > Float32(1.0):
            var factor = pk_max(_MIN_FACTOR,
                                pk_m(safety, pk_pow(error_norm, pk_q(Float32(-1.0), Float32(order + 1)))))
            h_abs = pk_m(h_abs, factor)
            _change_d(o, ws, order, factor)
            o.n_equal = 0
            comptime if S.MIXED:
                # SciPy keeps the inverse made at the longer step; an algebraic equation's correction would then be short by the
                # steps' ratio, and Newton's iteration as slow
                o.lu_ok = False
            continue
        # accepted
        o.n_equal += 1
        o.t_old = t
        o.t = t_new
        o.h_abs = h_abs
        o.h_prev = h_abs
        for i in range(n):
            if not pk_finite(ws[unsafe_offset=o.yn + i]):
                return PK_ODE_NONFINITE
            ws[unsafe_offset=o.y + i] = ws[unsafe_offset=o.yn + i]
        # D[order+2] = d - D[order+1]; D[order+1] = d; D[i] += D[i+1] for i = order .. 0
        for i in range(n):
            ws[unsafe_offset=o.dd + (order + 2) * n + i] = pk_s(ws[unsafe_offset=o.dv + i], ws[unsafe_offset=o.dd + (order + 1) * n + i])
            ws[unsafe_offset=o.dd + (order + 1) * n + i] = ws[unsafe_offset=o.dv + i]
        var ii = order
        while ii >= 0:  # driver-loop: over the difference rows (at most six)
            for i in range(n):
                ws[unsafe_offset=o.dd + ii * n + i] = pk_a(ws[unsafe_offset=o.dd + ii * n + i], ws[unsafe_offset=o.dd + (ii + 1) * n + i])
            ii -= 1
        if o.n_equal < order + 1:
            return PK_ODE_OK
        var em = pk_inf()
        if order > 1:
            em = _scaled_rms(ws, o.dd + order * n, o.sc, n, _bdf_error_const(order - 1))
        var ep = pk_inf()
        if order < _MAX_ORDER:
            ep = _scaled_rms(ws, o.dd + (order + 2) * n, o.sc, n, _bdf_error_const(order + 1))
        # factors = norms ** (-1 / (order, order + 1, order + 2)); argmax (first maximum, as numpy)
        var f0 = _norm_factor(em, order)
        var f1 = _norm_factor(error_norm, order + 1)
        var f2 = _norm_factor(ep, order + 2)
        var delta = -1
        var best = f0
        if f1 > best:
            best = f1
            delta = 0
        if f2 > best:
            best = f2
            delta = 1
        order += delta
        o.order = order
        var factor = pk_min(_MAX_FACTOR, pk_m(safety, best))
        o.h_abs = pk_m(o.h_abs, factor)
        _change_d(o, ws, order, factor)
        o.n_equal = 0
        o.lu_ok = False
        return PK_ODE_OK
    return PK_ODE_TOO_SMALL  # not reached: the loop returns


@always_inline
def _norm_factor(norm: Float32, k: Int) -> Float32:
    """norm ** (-1 / k) with numpy's limits: inf -> 0, 0 -> inf."""
    if not pk_finite(norm):
        return Float32(0)
    if norm == Float32(0):
        return pk_inf()
    return pk_pow(norm, pk_q(Float32(-1.0), Float32(k)))


def _bdf_dense(o: PkOde, ws: FPtr, tt: Float32, dst: FPtr, db: Int):
    """SciPy BdfDenseOutput: y = D0 + sum_j D_{j+1} prod_{q<=j} (tt - (t - h q)) / (h (1 + q))."""
    var n = o.n
    var h = o.h_abs
    for i in range(n):
        dst[unsafe_offset=db + i] = ws[unsafe_offset=o.dd + i]
    var p = Float32(1.0)
    for j in range(o.order):
        var shift = pk_s(o.t, pk_m(h, Float32(j)))
        var x = pk_q(pk_s(tt, shift), pk_m(h, Float32(1 + j)))
        p = pk_m(p, x)
        for i in range(n):
            dst[unsafe_offset=db + i] = pk_fma(ws[unsafe_offset=o.dd + (j + 1) * n + i], p, dst[unsafe_offset=db + i])


# ---------------------------------------------------------------- Radau (lane w741a: integrate.solve_ivp's)
# SciPy's radau.py: the three-stage Radau IIA method of order 5. The stages' system is solved by a simplified Newton
# iteration in the variables W = T^-1 Z that split it into a real n x n system (the eigenvalue _RD_REAL of A^-1) and a
# complex one (_RD_RE - i _RD_IM). The complex system is solved as the real 2n x 2n one of its real and imaginary
# parts, [[a, _RD_IM I], [-_RD_IM I, a]] (u, v) = (r, s), by the `lu_inverse` BDF uses: no complex factorization.
# Both matrices are SciPy's times the h they were made with (mu I - h J, not mu / h I - J: no overflow at a small h), so
# a right-hand side takes that h too, and an inverse kept over a step cut to t_bound answers what SciPy's answers.
comptime _RADAU_NEWTON_MAXITER = 6
comptime _RD_REAL = Float32(3.6378342527444957)  # 3 + 3^(2/3) - 3^(1/3)
comptime _RD_RE = Float32(2.6810828736277521)    # 3 + (3^(1/3) - 3^(2/3)) / 2
comptime _RD_IM = Float32(3.0504301992474105)    # (3^(5/6) + 3^(7/6)) / 2
# SciPy's C, E and the interpolant's P, each with S = 6^(1/2) = 2.449489742783178 (compile-time words: no kernel holds
# a float64)
comptime _RD_C0 = Float32((4.0 - 2.449489742783178) / 10.0)
comptime _RD_C1 = Float32((4.0 + 2.449489742783178) / 10.0)
comptime _RD_E0 = Float32((-13.0 - 7.0 * 2.449489742783178) / 3.0)
comptime _RD_E1 = Float32((-13.0 + 7.0 * 2.449489742783178) / 3.0)
comptime _RD_E2 = Float32(-1.0 / 3.0)
comptime _RD_P00 = Float32((13.0 + 7.0 * 2.449489742783178) / 3.0)
comptime _RD_P10 = Float32((13.0 - 7.0 * 2.449489742783178) / 3.0)
comptime _RD_P20 = Float32(1.0 / 3.0)
comptime _RD_P01 = Float32((-23.0 - 22.0 * 2.449489742783178) / 3.0)
comptime _RD_P11 = Float32((-23.0 + 22.0 * 2.449489742783178) / 3.0)
comptime _RD_P21 = Float32(-8.0 / 3.0)
comptime _RD_P02 = Float32(10.0 / 3.0 + 5.0 * 2.449489742783178)
comptime _RD_P12 = Float32(10.0 / 3.0 - 5.0 * 2.449489742783178)
comptime _RD_P22 = Float32(10.0 / 3.0)
# the words that outlive a step, at ws[o.yp ..] (a launch leaves them in the state's workspace)
comptime _RC_H_OLD = 0     # SciPy's h_abs_old and error_norm_old; negative: None
comptime _RC_ERROR_OLD = 1
comptime _RC_SOLVED = 2    # 1: the last step's interpolant is the next one's first guess
comptime _RC_JAC_NOW = 3   # 1: the Jacobian is the one at the current state
comptime _RC_H_LU = 4      # the h the two inverses were made with
comptime _RC_LEN = 5


@always_inline
def _dot3(a: Float32, x: Float32, b: Float32, y: Float32, c: Float32, z: Float32) -> Float32:
    return pk_fma(c, z, pk_fma(b, y, pk_m(a, x)))


@always_inline
def _radau_c(s: Int) -> Float32:
    """The stages' times."""
    if s == 0:
        return _RD_C0
    if s == 1:
        return _RD_C1
    return Float32(1.0)


def _radau_w(ws: FPtr, z_at: Int, w_at: Int, n: Int):
    """W = T^-1 Z."""
    for i in range(n):
        var a = ws[unsafe_offset=z_at + i]
        var b = ws[unsafe_offset=z_at + n + i]
        var c = ws[unsafe_offset=z_at + 2 * n + i]
        ws[unsafe_offset=w_at + i] = _radau_ti0(a, b, c)
        ws[unsafe_offset=w_at + n + i] = _radau_ti1(a, b, c)
        ws[unsafe_offset=w_at + 2 * n + i] = _radau_ti2(a, b, c)


@always_inline
def _radau_ti0(a: Float32, b: Float32, c: Float32) -> Float32:
    return _dot3(Float32(4.17871859155190428), a, Float32(0.32768282076106237), b, Float32(0.52337644549944951), c)


@always_inline
def _radau_ti1(a: Float32, b: Float32, c: Float32) -> Float32:
    return _dot3(Float32(-4.17871859155190428), a, Float32(-0.32768282076106237), b, Float32(0.47662355450055044), c)


@always_inline
def _radau_ti2(a: Float32, b: Float32, c: Float32) -> Float32:
    return _dot3(Float32(0.50287263494578682), a, Float32(-2.57192694985560522), b, Float32(0.59603920482822492), c)


def _radau_begin(o: PkOde, ws: FPtr):
    """What SciPy's __init__ sets: no step yet, the Jacobian that of the start."""
    ws[unsafe_offset=o.yp + _RC_H_OLD] = Float32(-1)
    ws[unsafe_offset=o.yp + _RC_ERROR_OLD] = Float32(-1)
    ws[unsafe_offset=o.yp + _RC_SOLVED] = Float32(0)
    ws[unsafe_offset=o.yp + _RC_JAC_NOW] = Float32(1)
    ws[unsafe_offset=o.yp + _RC_H_LU] = Float32(0)


def _radau_lu[S: ImplicitSystem](mut o: PkOde, ws: FPtr, piv: IPtr, r_at: Int, h: Float32) -> Bool:
    """(_RD_REAL M + h J)^-1, an ordinary equation's (_RD_REAL I - h df/dy)^-1, at ws[o.mi ..] and the complex system's
    2n x 2n inverse at ws[o.rr ..]."""
    var n = o.n
    var m = 2 * n
    o.nlu += 2
    o.lu_ok = False
    for j in range(n):
        for i in range(n):
            ws[unsafe_offset=o.luw + i + j * n] = S.entry(o, ws, r_at, _RD_REAL, h, i, j)
    if lu_inverse(ws, o.luw, ws, o.mi, n, piv, o.piv) != Int32(0):
        return False
    for j in range(n):
        for i in range(n):
            var v = S.entry(o, ws, r_at, _RD_RE, h, i, j)
            var w = S.mass(o, ws, r_at, _RD_IM, i, j)
            ws[unsafe_offset=o.luw + i + j * m] = v
            ws[unsafe_offset=o.luw + (n + i) + (n + j) * m] = v
            ws[unsafe_offset=o.luw + i + (n + j) * m] = w
            ws[unsafe_offset=o.luw + (n + i) + j * m] = -w
    o.lu_ok = lu_inverse(ws, o.luw, ws, o.rr, m, piv, o.piv) == Int32(0)
    ws[unsafe_offset=o.yp + _RC_H_LU] = h
    return o.lu_ok


def _radau_guess(o: PkOde, ws: FPtr, h: Float32):
    """Z0: the last step's interpolant past its end, less y; 0 at the first step."""
    var n = o.n
    if ws[unsafe_offset=o.yp + _RC_SOLVED] == Float32(0):
        for i in range(3 * n):
            ws[unsafe_offset=o.dcopy + i] = Float32(0)
        return
    var ratio = pk_q(h, o.h_prev)
    for s in range(3):
        _radau_at(o, ws, pk_fma(_radau_c(s), ratio, Float32(1.0)), ws, o.dcopy + s * n)
        for i in range(n):
            ws[unsafe_offset=o.dcopy + s * n + i] = pk_s(ws[unsafe_offset=o.dcopy + s * n + i], ws[unsafe_offset=o.y + i])


@always_inline
def _radau_at(o: PkOde, ws: FPtr, x: Float32, dst: FPtr, db: Int):
    """SciPy `RadauDenseOutput` at the fraction x of the last step: y_old + Q (x, x^2, x^3), by Horner."""
    var n = o.n
    for i in range(n):
        var acc = pk_fma(pk_fma(ws[unsafe_offset=o.dd + 2 * n + i], x, ws[unsafe_offset=o.dd + n + i]), x, ws[unsafe_offset=o.dd + i])
        dst[unsafe_offset=db + i] = pk_fma(acc, x, ws[unsafe_offset=o.yo + i])


@always_inline
def _radau_factor(h_abs: Float32, h_old: Float32, error: Float32, error_old: Float32) -> Float32:
    """SciPy `predict_factor`. An old error of exactly 0, which float32 meets, is taken as None: SciPy's formula
    would then ask for a step of length 0."""
    var multiplier = Float32(1.0)
    if h_old > Float32(0) and error_old > Float32(0) and error != Float32(0):
        multiplier = pk_min(Float32(1.0),
                            pk_m(pk_q(h_abs, h_old), pk_pow(pk_q(error_old, error), Float32(0.25))))
    return pk_m(multiplier, _norm_factor(error, 4))


@always_inline
def _radau_step[F: OdeField](mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                             t_bound: Float32) -> Int:
    return radau_step_of[OdeSystem[F]](o, ws, piv, prm, pb, spec, r_at, t_bound)


def radau_step_of[S: ImplicitSystem](mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                                     t_bound: Float32) -> Int:
    """SciPy `Radau._step_impl` on the system S: Z at ws[o.dcopy ..], W at o.psi, F and the right-hand sides at o.dv, dW at o.dy (three
    vectors each), the interpolant's Q at o.dd."""
    var n = o.n
    var t = o.t
    var ctl = o.yp
    var min_step = pk_max(pk_m(Float32(10.0), pk_ulp_next(t)), _MIN_STEP_FLOOR)
    var h_old = ws[unsafe_offset=ctl + _RC_H_OLD]
    var error_old = ws[unsafe_offset=ctl + _RC_ERROR_OLD]
    var h_abs = o.h_abs
    if o.h_abs > o.max_step:
        h_abs = o.max_step
        h_old = Float32(-1)
        error_old = Float32(-1)
    elif o.h_abs < min_step:
        h_abs = min_step
        h_old = Float32(-1)
        error_old = Float32(-1)
    for i in range(n):  # the Newton iteration's scale: y does not change over the trials
        ws[unsafe_offset=o.sc + i] = pk_fma(pk_abs(ws[unsafe_offset=o.y + i]), S.rtol(o, prm, pb, i), S.atol(o, prm, pb, i))
    var current_jac = ws[unsafe_offset=ctl + _RC_JAC_NOW] != Float32(0)
    var rejected = False
    while True:  # driver-loop: over the trials of one step (each halves h or shrinks it by the error factor)
        if h_abs < min_step:
            return PK_ODE_TOO_SMALL
        var t_new = pk_a(t, h_abs)
        if t_new > t_bound:
            t_new = t_bound
        var h = pk_s(t_new, t)
        h_abs = h
        var converged = False
        var n_iter = 0
        var rate = Float32(0)
        var h_lu = h
        var part = Float32(1.0)  # h_lu / h: 1 but for an inverse kept from the step before
        while not converged:  # driver-loop: over at most two Newton solves (the second with a fresh Jacobian)
            if not o.lu_ok:
                if not _radau_lu[S](o, ws, piv, r_at, h):
                    break  # no Newton step can be solved: as one that does not converge, h is halved
            h_lu = ws[unsafe_offset=ctl + _RC_H_LU]
            part = pk_q(h_lu, h)
            var m_real = pk_m(_RD_REAL, part)
            var m_re = pk_m(_RD_RE, part)
            var m_im = pk_m(_RD_IM, part)
            _radau_guess(o, ws, h)
            _radau_w(ws, o.dcopy, o.psi, n)
            var norm_old = Float32(-1)
            for kk in range(_RADAU_NEWTON_MAXITER):
                n_iter = kk + 1
                if not S.radau_right(o, ws, prm, pb, spec, r_at, t, h, h_lu, m_real, m_re, m_im):
                    break
                _mat_vec(ws, o.mi, n, o.dv, o.dy)
                _mat_vec(ws, o.rr, 2 * n, o.dv + n, o.dy + n)
                var s2 = Float32(0)
                for s in range(3):
                    for i in range(n):
                        var q = pk_q(ws[unsafe_offset=o.dy + s * n + i], ws[unsafe_offset=o.sc + i])
                        s2 = pk_fma(q, q, s2)
                var norm = pk_sqrt(pk_q(s2, Float32(3 * n)))
                var have_rate = norm_old >= Float32(0)
                var settled = norm <= _rounding_norm(o.rtol)
                if settled:
                    rate = Float32(0)  # solved to the last word: no reason for a fresh Jacobian
                elif have_rate:
                    rate = pk_q(norm, norm_old)
                    if not (rate < Float32(1.0)):
                        comptime if S.MIXED:
                            converged = norm <= _NOISE_NORM
                        break
                    var pw = Float32(1.0)
                    for _ in range(_RADAU_NEWTON_MAXITER - kk):
                        pw = pk_m(pw, rate)
                    if pk_m(pk_q(pw, pk_s(Float32(1.0), rate)), norm) > o.newton_tol:
                        comptime if S.MIXED:
                            converged = norm <= _NOISE_NORM
                        break
                for i in range(n):  # W += dW; Z = T W
                    var w0 = pk_a(ws[unsafe_offset=o.psi + i], ws[unsafe_offset=o.dy + i])
                    var w1 = pk_a(ws[unsafe_offset=o.psi + n + i], ws[unsafe_offset=o.dy + n + i])
                    var w2 = pk_a(ws[unsafe_offset=o.psi + 2 * n + i], ws[unsafe_offset=o.dy + 2 * n + i])
                    ws[unsafe_offset=o.psi + i] = w0
                    ws[unsafe_offset=o.psi + n + i] = w1
                    ws[unsafe_offset=o.psi + 2 * n + i] = w2
                    ws[unsafe_offset=o.dcopy + i] = _dot3(Float32(0.09443876248897524), w0, Float32(-0.14125529502095421), w1,
                                            Float32(0.03002919410514742), w2)
                    ws[unsafe_offset=o.dcopy + n + i] = _dot3(Float32(0.25021312296533332), w0, Float32(0.20412935229379994), w1,
                                                Float32(-0.38294211275726192), w2)
                    ws[unsafe_offset=o.dcopy + 2 * n + i] = pk_a(w0, w1)
                if settled or (
                    have_rate and pk_m(pk_q(rate, pk_s(Float32(1.0), rate)), norm) < o.newton_tol
                ):
                    converged = True
                    break
                norm_old = norm
            if not converged:
                if current_jac:
                    break
                S.radau_matrices(o, ws, prm, pb, spec, r_at, o.y, t)
                o.njev += 1
                o.lu_ok = False
                current_jac = True
        if not converged:
            h_abs = pk_m(h_abs, Float32(0.5))
            o.lu_ok = False
            continue
        # y_new = y + Z_3; the error (mu / h I - J)^-1 (f + Z^T E / h)
        for i in range(n):
            ws[unsafe_offset=o.yn + i] = pk_a(ws[unsafe_offset=o.y + i], ws[unsafe_offset=o.dcopy + 2 * n + i])
            ws[unsafe_offset=o.k + i] = pk_fma(pk_max(pk_abs(ws[unsafe_offset=o.y + i]), pk_abs(ws[unsafe_offset=o.yn + i])), S.rtol(o, prm, pb, i),
                                 S.atol(o, prm, pb, i))
            ws[unsafe_offset=o.er + i] = pk_m(part, _dot3(_RD_E0, ws[unsafe_offset=o.dcopy + i], _RD_E1, ws[unsafe_offset=o.dcopy + n + i], _RD_E2,
                                            ws[unsafe_offset=o.dcopy + 2 * n + i]))
            ws[unsafe_offset=o.t1 + i] = pk_fma(h_lu, ws[unsafe_offset=o.f + i], ws[unsafe_offset=o.er + i])
        S.radau_error(o, ws, r_at)
        _mat_vec(ws, o.mi, n, o.t1, o.t2)
        var error = _scaled_rms(ws, o.t2, o.k, n, Float32(1.0))
        if rejected and error > Float32(1.0):
            S.radau_error_again(o, ws, prm, pb, spec, r_at, h_lu, t)
            _mat_vec(ws, o.mi, n, o.t1, o.t2)
            error = _scaled_rms(ws, o.t2, o.k, n, Float32(1.0))
        var fin = pk_finite(error)
        for i in range(n):
            if not pk_finite(ws[unsafe_offset=o.yn + i]):
                fin = False
        if not fin:  # float32 ran out in the state or its error: a shorter step, as one that does not converge
            h_abs = pk_m(h_abs, Float32(0.5))
            o.lu_ok = False
            rejected = True
            continue
        var safety = pk_q(pk_m(_SAFETY, Float32(2 * _RADAU_NEWTON_MAXITER + 1)),
                          Float32(2 * _RADAU_NEWTON_MAXITER + n_iter))
        var factor = pk_m(safety, _radau_factor(h_abs, h_old, error, error_old))
        if error > Float32(1.0):
            h_abs = pk_m(h_abs, pk_max(_MIN_FACTOR, factor))
            o.lu_ok = False
            rejected = True
            continue
        # accepted
        factor = pk_min(_MAX_FACTOR, factor)
        var fresh_jac = not o.jac_const and n_iter > 2 and rate > Float32(1e-3)
        if not fresh_jac and factor < Float32(1.2):
            factor = Float32(1.0)  # h and with it the inverses are kept
        else:
            o.lu_ok = False
        S.radau_slope(o, ws, prm, pb, spec, r_at, h, t_new)
        if fresh_jac:
            S.radau_matrices(o, ws, prm, pb, spec, r_at, o.yn, t_new)
            o.njev += 1
        ws[unsafe_offset=ctl + _RC_JAC_NOW] = Float32(1) if fresh_jac or o.jac_const else Float32(0)
        ws[unsafe_offset=ctl + _RC_H_OLD] = o.h_abs
        ws[unsafe_offset=ctl + _RC_ERROR_OLD] = error
        ws[unsafe_offset=ctl + _RC_SOLVED] = Float32(1)
        for i in range(n):
            var a = ws[unsafe_offset=o.dcopy + i]
            var b = ws[unsafe_offset=o.dcopy + n + i]
            var c = ws[unsafe_offset=o.dcopy + 2 * n + i]
            ws[unsafe_offset=o.dd + i] = _dot3(_RD_P00, a, _RD_P10, b, _RD_P20, c)
            ws[unsafe_offset=o.dd + n + i] = _dot3(_RD_P01, a, _RD_P11, b, _RD_P21, c)
            ws[unsafe_offset=o.dd + 2 * n + i] = _dot3(_RD_P02, a, _RD_P12, b, _RD_P22, c)
            ws[unsafe_offset=o.yo + i] = ws[unsafe_offset=o.y + i]
            ws[unsafe_offset=o.y + i] = ws[unsafe_offset=o.yn + i]
        o.t_old = t
        o.t = t_new
        o.h_prev = h
        o.h_abs = pk_m(h_abs, factor)
        return PK_ODE_OK
    return PK_ODE_TOO_SMALL  # not reached: the loop returns


# ---------------------------------------------------------------- the solver's public face
def pk_ode_step(mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                t_bound: Float32) -> Int:
    """One accepted step from o.t toward t_bound (never past it), both in piece time (`pk_ode_local`)."""
    if o.nsteps >= o.max_steps:
        return PK_ODE_MAX_STEPS
    o.nsteps += 1
    if o.method == PK_METHOD_RK45:
        return _rk_step[PkTerms, PK_METHOD_RK45, False](o, ws, prm, pb, spec, r_at, t_bound)
    return _bdf_step[PkTerms](o, ws, piv, prm, pb, spec, r_at, t_bound)


@always_inline
def pk_ode_local(o: PkOde, tt: Float32) -> Float32:
    """An absolute time in the current piece's local time (the subtraction every bound and stop goes through, so
    the comparisons agree with the steps exactly)."""
    return pk_s(tt, o.t0)


def pk_ode_eval(o: PkOde, ws: FPtr, tt: Float32, dst: FPtr, db: Int):
    """The state at absolute time tt, inside [o.t_old, o.t] in piece time: the current state itself at the step's end,
    else the step's dense output."""
    var tl = pk_s(tt, o.t0)
    if tl == o.t:
        for i in range(o.n):
            dst[unsafe_offset=db + i] = ws[unsafe_offset=o.y + i]
        return
    if o.method == PK_METHOD_RK45:
        _rk45_dense(o, ws, tl, dst, db)
    else:
        _bdf_dense(o, ws, tl, dst, db)


# ---------------------------------------------------------------- the face over any field and any of the five methods
# (lane w741: integrate.solve_ivp, one piece from local time 0; the method M a compile-time word, so a kernel holds one)
@always_inline
def ode_implicit(method: Int) -> Bool:
    """The methods that read the Jacobian."""
    return method == PK_METHOD_BDF or method == PK_METHOD_RADAU


@always_inline
def ode_pivots(method: Int, n: Int) -> Int:
    """Int32 words of the factorizations' pivots."""
    return 2 * n if method == PK_METHOD_RADAU else n


@always_inline
def ode_words(method: Int, n: Int) -> Int:
    """`pk_ode_ws_words` for the five methods. An explicit pair: y, f, K, y_new, y_old, two scratch vectors, and
    DOP853's seven interpolant rows. Radau: J and the real inverse (n^2 each), the complex system's inverse and the LU
    copy (4 n^2 each), Z, W, F, dW and Q (3 n each), nine vectors and the _RC_* words."""
    if method == PK_METHOD_BDF:
        return pk_ode_ws_words(method, n)
    if method == PK_METHOD_RADAU:
        return 10 * n * n + 24 * n + _RC_LEN
    return (6 + ode_rk_rows(method) + (7 if method == PK_METHOD_DOP853 else 0)) * n


def ode_layout[M: Int, W: DType = DType.float32](n: Int, wb: Int, pivb: Int, rtol: Scalar[W], max_step: Scalar[W],
                                                 first_step: Scalar[W]) -> OdeState[W]:
    """`pk_ode_layout` for the method M; the tolerances are the field's words (rtol, one number, sets the implicit
    methods' Newton tolerance)."""
    var o = pk_ode_layout[W](M, n, wb, pivb, rtol, oint[W](0), max_step, first_step, 0)
    comptime if M == PK_METHOD_RK23 or M == PK_METHOD_DOP853:
        o.yn = o.k + ode_rk_rows(M) * n
        o.yo = o.yn + n
        o.t1 = o.yo + n
        o.t2 = o.t1 + n
        o.dd = o.t2 + n
    elif M == PK_METHOD_RADAU:
        o.yn = o.k + n
        o.yo = o.yn + n
        o.t1 = o.yo + n
        o.t2 = o.t1 + n
        o.sc = o.t2 + n
        o.er = o.sc + n
        o.dcopy = o.er + n
        o.psi = o.dcopy + 3 * n
        o.dv = o.psi + 3 * n
        o.dy = o.dv + 3 * n
        o.dd = o.dy + 3 * n
        o.yp = o.dd + 3 * n
        o.jm = o.yp + _RC_LEN
        o.mi = o.jm + n * n
        o.rr = o.mi + n * n
        o.luw = o.rr + 4 * n * n
    return o^


@always_inline
def ode_start[F: OdeField, M: Int](mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                                   t_bound: Float32):
    """The method M at local time 0 on the state at ws[o.y ..]: f, the first step, and the Jacobian of an implicit
    method."""
    ode_begin[F, False](o, ws, prm, pb, spec, r_at, Float32(0), t_bound, ode_error_order(M))
    comptime if F.CONTROLLED:
        ws[unsafe_offset=o.t2] = Float32(_RK_ERROR_LEAST)  # no step's error yet (Hairer's FACOLD)
    comptime if M == PK_METHOD_RADAU:
        F.jac(prm, pb, spec, o.n, ws, o.y, r_at, o.jm, Float32(0))
        o.njev += 1
        _radau_begin(o, ws)


@always_inline
def ode_step[F: OdeField, M: Int](mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                                  t_bound: Float32) -> Int:
    """One accepted step from o.t toward t_bound, never past it (PK_ODE_OK or why none could be taken)."""
    comptime if M == PK_METHOD_BDF:
        return _bdf_step[F](o, ws, piv, prm, pb, spec, r_at, t_bound)
    elif M == PK_METHOD_RADAU:
        return _radau_step[F](o, ws, piv, prm, pb, spec, r_at, t_bound)
    else:
        return _rk_step[F, M, False](o, ws, prm, pb, spec, r_at, t_bound)


@always_inline
def ode_prepare[F: OdeField, M: Int](mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int):
    """What `ode_eval` inside the last step needs beyond the step itself: DOP853's interpolant (three evaluations)."""
    comptime if M == PK_METHOD_DOP853:
        _dop853_prepare[F](o, ws, prm, pb, spec, r_at)


@always_inline
def ode_eval[M: Int](o: PkOde, ws: FPtr, prm: FPtr, pb: Int, tl: Float32, dst: FPtr, db: Int):
    """The state at time tl in [o.t_old, o.t]: the current state itself at the step's end, else the interpolant."""
    comptime if M == PK_METHOD_BDF or M == PK_METHOD_RADAU:
        if tl == o.t:
            for i in range(o.n):
                dst[unsafe_offset=db + i] = ws[unsafe_offset=o.y + i]
            return
        comptime if M == PK_METHOD_BDF:
            _bdf_dense(o, ws, tl, dst, db)
        else:
            _radau_at(o, ws, pk_q(pk_s(tl, o.t_old), o.h_prev), dst, db)
    else:
        ode_pair_eval[M, DType.float32](o, ws, prm, pb, tl, dst, db)


# ---- the explicit pairs' faces over the word W (lane S10): what an integration in float64 calls; `ode_eval` above in float32
@always_inline
def ode_pair(method: Int) -> Bool:
    """The methods whose steps are written over the word W."""
    return method == PK_METHOD_RK45 or method == PK_METHOD_RK23 or method == PK_METHOD_DOP853


@always_inline
def ode_pair_start[F: OdeField, M: Int, W: DType](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int,
                                                  t_bound: Scalar[W]):
    """`ode_start` of a pair whose step-size control is its own (no CONTROLLED field)."""
    comptime assert ode_pair(M) and not F.CONTROLLED, "an explicit pair by its own control"
    _first_step_from[F, False, W](o, ws, prm, pb, spec, r_at, oint[W](0), t_bound, ode_error_order(M))


@always_inline
def ode_pair_step[F: OdeField, M: Int, W: DType](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int,
                                                 t_bound: Scalar[W]) -> Int:
    return _rk_step[F, M, False, W](o, ws, prm, pb, spec, r_at, t_bound)


@always_inline
def ode_pair_prepare[F: OdeField, M: Int, W: DType](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int):
    comptime if M == PK_METHOD_DOP853:
        _dop853_prepare[F, W](o, ws, prm, pb, spec, r_at)


@always_inline
def ode_pair_eval[M: Int, W: DType](o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, tl: Scalar[W], dst: WPtr[W], db: Int):
    """The state at time tl in [o.t_old, o.t]: the current state itself at the step's end, else the pair's interpolant."""
    if ueq(tl, o.t):
        for i in range(o.n):
            dst[unsafe_offset=db + i] = ws[unsafe_offset=o.y + i]
        return
    comptime if M == PK_METHOD_RK45:
        _rk45_dense[W](o, ws, tl, dst, db)
    elif M == PK_METHOD_RK23:
        _rk23_dense[W](o, ws, prm, pb + 2 * o.n, tl, dst, db)
    else:
        _dop853_dense[W](o, ws, tl, dst, db)
