# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""The HOST ORACLE for `cdFit`: serial, one step at a time, through the same
helpers the device kernels use, plus a Float64 reference and the fixtures.

NO REFERENCE FILE. cuML ships one backend and needs no oracle. This file is what
`solver/impl/cd.mojo` is gated against BIT FOR BIT under IDENTICAL
(`check_cd_device_equals_oracle`), stage by stage: the column norms, the
means, and after EVERY epoch the coefficient vector, the residual and the
`ConvState` triple. Under FAST the same comparison is a REPORT.

THE ARITHMETIC IS THE DEVICE'S, NOT A SECOND OPINION ABOUT IT:

- every row-length reduction is `gemm_oracle_cell` at the contract's leaf
  size (`solver/checks/profile_dot.mojo::profile_dot_host`), IMPORTED
  from the gemm lane, so the fold tree is the device's by construction;
- the axpys are `ftz(identical_mul_add(ftz(a), ftz(x), ftz(y)))`, character
  for character `axpy_device_alpha_kernel`;
- the update is `cdUpdateCoefKernel` written once more (the device
  file has the citations), with the flushed quotient, diff and |r|;
- the stopping test is the host's own Float32 `coefMax < tol ||
  diffMax / coefMax < tol`, as in both.

`cd_oracle_fit(..., profile=True)` is the normative oracle. `profile=False`
replaces every reduction with the WHOLE-ROW serial ascending chain
(`serial_dot_host`, the one-leaf case): at `n_rows <= 128` the two are the
same bits (gemm contract section 6), and at `n_rows > 128` they differ in
the last bits -- the check REPORTS how many cells of `coef` and `residual`
move between the two, which is the witness that the balanced tree is
reached and that a serial spelling is a different answer.

`cd_reference_f64` is the Float64 reference: the same algorithm, plain
arithmetic, serial dots, no flush. It exists for TOLERANCE sanity only
(the bitwise gates are against the Float32 oracle); `check_cd_recovers_the
_planted_support` holds the device within a tolerance of it and requires
the recovered support to be the planted one.

SABOTAGE SWITCH (a no-op unless named): `MOJOLEARN_CD_SABOTAGE_NO_FTZ_RESID`
drops the `ftz` at the oracle's RESIDUAL seam -- the residual as STORED by
each axpy and as RE-READ by the next one (the dot's loads keep the gemm
contract's 5b flush, so what moves is the residual alone). Found while
building it: dropping only the store-side flush is invisible at n_cols > 1,
because the next coordinate's axpy flushes the denormal residual on load
and the sweep-end snapshot is all zeros either way; the seam is the pair.
On Apple the device flush is
HARDWARE (`checks/numerics.mojo::ftz` is bit-inert there), so a device-
side drop could not be seen on this column; the host honors denormals, so
dropping the oracle's flush is how the reach of that seam is demonstrated
on this machine -- `check_cd_device_equals_oracle` on the denormal fixture
MUST FAIL with it, at the first epoch's `resid` stage. On a denormal-
honoring backend the same define on the DEVICE side would be the witness.

FIXTURES, all HASHED (no uniform or constant data; IDENTITY_PATHS' "uniform
test data hides permutation"):

    fixture_planted_sparse(n, d, seed)  X hashed in [-0.5, 0.5); w* with
                                        ceil(d/4) nonzeros (hashed magnitude
                                        in [1, 3), hashed sign); y = X w* +
                                        0.1 * hashed noise. Lasso at alpha =
                                        0.01 must recover exactly w*'s support.
    fixture_denormal_residual(n, d)     X hashed; y = X[:, 0] * 1e-37, so the
                                        first coordinate's update drives the
                                        residual to the denormal range (and a
                                        quarter of y is denormal on input).
                                        alpha = 0.
    fixture_large(n, d)                 planted_sparse at n = 20,000: P = 157
                                        leaves, so the SPLITK leaf kernel
                                        spans two blocks and the gemm lane's
                                        LEAF_ROTATE sabotage can bite.
    fixture_signed_zero(n, d, negate)   X, y hashed; with alpha 1e36 and
                                        l1_ratio 0 every quotient flushes to
                                        a zero SIGNED by its dot; `negate`
                                        flips every sign (row 39, both orders)
    fixture_nonfinite_labels(n, d, k)   y with one +inf (k = 0: a COMPUTED
                                        NaN in the residual) or one payload
                                        NaN 0x7FC0BEEF (k = 1: a PROPAGATED
                                        NaN); DEVIATION 612's gate
"""

from std.memory import bitcast
from std.sys.compile import is_defined

from gemm.host.identical_gemm import contract_leaf_size
# lane w659 (warm_start): the predict product's host cells (solver/mojolearn_solver_host_impl.mojo
# `cd_predict_host_into` reads the same), the start residual's X coef
from gemm.host.identical_gemm import OP_TN as _PREDICT_OP_TN, gemm_oracle as _predict_gemm
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt, identical_mul64
from solver.host.profile_dot_host import (
    column_as_list,
    profile_dot_host,
    serial_dot_host,
)
from gemm.checks.gemm_oracle import (
    OP_NT,
    contract_leaf_size as _oracle_leaf,
    gemm_oracle_cell,
    gemm_oracle_serial_cell,
)
# lane w689 (selection='random'): THE ONE DRAW of the coordinate order, shared with the device (a pure function of
# integers; the host column's sweeps around it are written here on their own)
from solver.impl.cd_selection import cd_fill_random_order
from solver.impl.cd_gram_rule import (  # lane w732: a given Gram matrix, the one rule of both columns
    cd_gram_element_col, cd_gram_element_refusal, cd_gram_element_row, cd_gram_means_are_zero,
)

comptime SAB_NO_FTZ_RESID = is_defined["MOJOLEARN_CD_SABOTAGE_NO_FTZ_RESID"]()

#: `cd.cuh:62`, `math_t(1e-5)` -- the same constant `cd.mojo` carries.
comptime ORACLE_SQUARED_GUARD = Float32(1.0e-5)


@always_inline
def _ftz_resid(v: Float32) -> Float32:
    comptime if SAB_NO_FTZ_RESID:
        return v
    return ftz(v)


def oracle_sabotage_name() -> String:
    comptime if SAB_NO_FTZ_RESID:
        return String("NO_FTZ_RESID")
    return String("none")


# ===========================================================================
# HASHED FIXTURES
# ===========================================================================


def _u01(row: Int, k: Int, salt: Int) -> Float64:
    """A hashed uniform in [0, 1): splitmix-style mixing of (row, k, salt)."""
    var z = (
        UInt64(row) * 0x9E3779B97F4A7C15
        + UInt64(k + 1) * 0xBF58476D1CE4E5B9
        + UInt64(salt + 1) * 0x94D049BB133111EB
    )
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    z = z ^ (z >> 31)
    return Float64(z >> 11) / Float64(1 << 53)


def planted_w(d: Int, seed: Int) -> List[Float32]:
    """`w*`: nonzero at `k % 4 == 1`, hashed magnitude in [1, 3), hashed sign."""
    var w = List[Float32]()
    for k in range(d):
        if k % 4 == 1:
            var mag = 1.0 + 2.0 * _u01(k, 7, seed)
            var sgn = 1.0 if _u01(k, 11, seed) < 0.5 else -1.0
            w.append(Float32(sgn * mag))
        else:
            w.append(Float32(0.0))
    return w^


def fixture_planted_sparse(
    n: Int, d: Int, seed: Int
) -> Tuple[List[Float32], List[Float32], List[Float32]]:
    """`(X column-major n x d, y, w*)`. `y` is assembled in Float64 and
    rounded once, so the fixture itself performs no Float32 contraction
    (glm/README.md's note on a host `target += v * w` chain)."""
    var w = planted_w(d, seed)
    var x = List[Float32]()
    x.reserve(n * d)
    for k in range(d):
        for i in range(n):
            x.append(Float32(_u01(i, k, seed) - 0.5))
    var y = List[Float32]()
    y.reserve(n)
    for i in range(n):
        var t = 0.0
        for k in range(d):
            t += Float64(x[k * n + i]) * Float64(w[k])
        t += 0.1 * (_u01(i, 991, seed + 17) - 0.5)
        y.append(Float32(t))
    return (x^, y^, w^)


def fixture_denormal_residual(
    n: Int, d: Int
) -> Tuple[List[Float32], List[Float32]]:
    """`y = X[:, 0] * 1e-37`: after coordinate 0's first update the residual
    is rounding noise at ~1e-44, i.e. denormal or zero, and the seam is
    reached. About a quarter of `y` is itself denormal (|x| < 0.1175)."""
    var x = List[Float32]()
    x.reserve(n * d)
    for k in range(d):
        for i in range(n):
            x.append(Float32(_u01(i, k, 4242) - 0.5))
    var y = List[Float32]()
    y.reserve(n)
    for i in range(n):
        y.append(Float32(Float64(x[i]) * 1.0e-37))
    return (x^, y^)


def fixture_signed_zero(
    n: Int, d: Int, negate: Bool
) -> Tuple[List[Float32], List[Float32]]:
    """IDENTITY_PATHS row 39's fixture: `X` hashed in [-0.5, 0.5), `y`
    hashed in [-0.5, 0.5) and NEGATED when `negate`. Meant to be fit with
    `fit_intercept = False, alpha = 1e36, l1_ratio = 0, tol = 0`: `squared`
    is `colnorm + 1e36 * n` (~2.56e38 at n = 256) and every coordinate's
    quotient `dot / squared` lies below the normal floor, so `r` flushes to
    a zero CARRYING THE SIGN OF THE DOT -- a -0.0 coefficient wherever
    `dot(X[:, j], y) < 0`, a +0.0 wherever it is positive, and the negated
    fixture flips every one (negation is exact, `fma(x, -y, -acc)` is
    `-fma(x, y, acc)`). Both zeros reach `cdUpdateCoefKernel`'s `coefMax` /
    `diffMax` folds, in both orders across the two fixtures, and the
    coefficient array on the card carries them."""
    var x = List[Float32]()
    x.reserve(n * d)
    for k in range(d):
        for i in range(n):
            x.append(Float32(_u01(i, k, 3939) - 0.5))
    var y = List[Float32]()
    y.reserve(n)
    for i in range(n):
        var v = _u01(i, 0, 3940) - 0.5
        if negate:
            v = -v
        y.append(Float32(v))
    return (x^, y^)


def fixture_nonfinite_labels(
    n: Int, d: Int, kind: Int
) -> Tuple[List[Float32], List[Float32]]:
    """IDENTITY_PATHS row 39 FACT 2's fixture (DEVIATION 612): `X` hashed;
    `y` hashed with ONE non-finite label. `kind = 0`: `y[5] = +inf`, so the
    first coordinate's dot is `+-inf`, its coefficient `+-inf`, and the
    second axpy writes `(-inf) * x + inf` -- a COMPUTED NaN with the
    vendor's payload -- into `residual[5]`; the next epoch's first axpy
    makes every residual `inf - inf`. `kind = 1`: `y[9]` is the quiet NaN
    `0x7FC0BEEF`, a payload-carrying NaN that PROPAGATES (`fma(-0, x, NaN)`)
    into the residual and the dot. Fit with `fit_intercept = False`."""
    var x = List[Float32]()
    x.reserve(n * d)
    for k in range(d):
        for i in range(n):
            x.append(Float32(_u01(i, k, 6121) - 0.5))
    var y = List[Float32]()
    y.reserve(n)
    for i in range(n):
        y.append(Float32(_u01(i, 0, 6122) - 0.5))
    if kind == 0:
        y[5] = bitcast[DType.float32](UInt32(0x7F800000))  # +inf
    else:
        y[9] = bitcast[DType.float32](UInt32(0x7FC0BEEF))  # quiet NaN, payload
    return (x^, y^)


# ===========================================================================
# THE ORACLE (Float32, the device's arithmetic, serial)
# ===========================================================================


struct CdOracleResult(Movable):
    var x_input: List[Float32]
    var y_input: List[Float32]
    var coef: List[Float32]
    var residual: List[Float32]
    var x_after: List[Float32]
    var y_after: List[Float32]
    var intercept: Float32
    var n_iter: Int
    var l1_alpha: Float32
    var l2_alpha: Float32
    var colnorm: List[Float32]
    var squared: List[Float32]
    var mu_input: List[Float32]
    var mu_labels: Float32
    var coef_sweeps: List[List[Float32]]
    var resid_sweeps: List[List[Float32]]
    var conv_sweeps: List[List[Float32]]
    # lane w520-s1a: the duality gap of the last stopping check (scikit-learn's rule), n_rows times dual_gap_
    var gap: Float64
    # lane w732: a given Gram matrix put aside (the columns were centered), and the words that refuse one that is not
    # the design's (nothing is fitted then)
    var put_aside: Bool
    var refusal: String

    def __init__(out self):
        self.gap = 0.0
        self.put_aside = False
        self.refusal = String("")
        self.x_input = List[Float32]()
        self.y_input = List[Float32]()
        self.coef = List[Float32]()
        self.residual = List[Float32]()
        self.x_after = List[Float32]()
        self.y_after = List[Float32]()
        self.intercept = Float32(0.0)
        self.n_iter = 0
        self.l1_alpha = Float32(0.0)
        self.l2_alpha = Float32(0.0)
        self.colnorm = List[Float32]()
        self.squared = List[Float32]()
        self.mu_input = List[Float32]()
        self.mu_labels = Float32(0.0)
        self.coef_sweeps = List[List[Float32]]()
        self.resid_sweeps = List[List[Float32]]()
        self.conv_sweeps = List[List[Float32]]()


def _oracle_gap(xtr: List[Float64], w: List[Float64], rr: Float64, ry: Float64, l1: Float64, l2: Float64,
                positive: Bool = False) -> Float64:
    """scikit-learn's duality gap (`_cd_fast.pyx` `enet_coordinate_descent`), written here on its own
    (independent-oracle: the device's `cd_gap_value` is what the sabotage arms move): float64, ascending. Under
    `positive` (lane w643) the dual norm is the signed largest XtA word (scikit-learn's `max(n_features, XtA)`)."""
    var dual_norm = 0.0
    var l1_norm = 0.0
    var w_norm2 = 0.0
    # every product pinned (`identical_mul64`, IDENTITY_PATHS row 9), then the add, in the device's fixed order;
    # `positive` decided once, outside the loop (the default loop is the old one, statement for statement)
    if positive:
        dual_norm = -1.7976931348623157e308  # below every finite word: the signed maximum, as scikit-learn's `max`
        for j in range(len(w)):
            var xta = xtr[j] - identical_mul64(l2, w[j])
            if xta > dual_norm:
                dual_norm = xta
            l1_norm = l1_norm + abs(w[j])
            w_norm2 = w_norm2 + identical_mul64(w[j], w[j])
    else:
        for j in range(len(w)):
            var xta = xtr[j] - identical_mul64(l2, w[j])
            if abs(xta) > dual_norm:
                dual_norm = abs(xta)
            l1_norm = l1_norm + abs(w[j])
            w_norm2 = w_norm2 + identical_mul64(w[j], w[j])
    var cst = 1.0
    var cst2 = 1.0
    var gap = rr
    if dual_norm > l1:
        cst = l1 / dual_norm
        cst2 = identical_mul64(cst, cst)
        gap = identical_mul64(0.5, rr + identical_mul64(rr, cst2))
    var p1 = identical_mul64(l1, l1_norm)
    var p2 = identical_mul64(cst, ry)
    var p3 = identical_mul64(identical_mul64(identical_mul64(0.5, l2), 1.0 + cst2), w_norm2)
    return ((gap + p1) - p2) + p3


def _dot(a: List[Float32], b: List[Float32], k: Int, profile: Bool) -> Float32:
    if profile:
        return profile_dot_host(a, b, k)
    return serial_dot_host(a, b, k)


def _col_dot(
    x: List[Float32], ci: Int, d: Int, b: List[Float32], bj: Int, bm: Int, n: Int, profile: Bool
) -> Float32:
    """`_dot(column ci of x, row bj of b, n)` read in place (lane linear-cpu):
    x holds d columns of n contiguous floats, so column ci is row ci of a
    d x n NT operand and the cell is the same `gemm_oracle_cell` (or the
    serial cell) `profile_dot_host` computes on a copy of it."""
    if profile:
        return gemm_oracle_cell(x, b, OP_NT, ci, bj, d, bm, n, _oracle_leaf(n))
    return gemm_oracle_serial_cell(x, b, OP_NT, ci, bj, d, bm, n)


def cd_oracle_fit[RANDOM: Bool = False](
    x_in: List[Float32],
    y_in: List[Float32],
    n: Int,
    d: Int,
    fit_intercept: Bool,
    epochs: Int,
    alpha: Float32,
    l1_ratio: Float32,
    tol: Float32,
    profile: Bool = True,
    trace: Bool = True,
    gram: Bool = False,
    positive: Bool = False,
    start_address: Int = 0,
    seed: Int = 0,
    given_gram: Optional[List[Float32]] = None,
    auto_gram: Bool = False,
) -> CdOracleResult:
    """`given_gram` (lane w732, scikit-learn's precompute given as an array; `gram` True): the d x d matrix the Gram
    sweeps read in place of X^T X, by the device's rule (solver/impl/cd_gram_rule.mojo CD_PRECOMPUTE_GIVEN): with
    fit_intercept and a column mean that is not 0 it is put aside (`put_aside`) and `auto_gram` is the route; else its
    one element is checked, and a matrix that is not the design's leaves its words in `refusal` and nothing fitted.

    RANDOM (lane w689, scikit-learn's selection='random'; the caller chooses the instantiation once per fit): visit
    `vi` of epoch `e` updates coordinate `order[vi]`, the epoch's d draws of solver/impl/cd_selection.mojo from `seed`
    (one fill per epoch into a list made once per fit), on the row sweeps and the Gram sweeps alike: the device's
    order. The cyclic instantiation (the default) compiles the loops it ran before (no list, no read).

    `cdFit` on the host, stage for stage. `coef` starts at zero (cuML's
    Python passes `cp.zeros`), or, with `start_address` nonzero (lane w659, scikit-learn's warm_start=True), at the
    `d` host float32 words there, the residual then set up as the device's `cd_warm_residual` does (r = y - X coef:
    the predict product's cells, then `ftz(identical_mul_add(-1, ftz(xw), ftz(r)))` per row) and the Gram sweeps'
    q at X^T r. `profile` selects the normative fold (True)
    or the whole-row serial chain (False, diagnostic). `trace` False skips
    the per-sweep copies (`coef_sweeps`, `resid_sweeps`, `conv_sweeps`) and
    the input/output snapshots, which only the checks read; the fit's
    values do not depend on it. `positive` (lane w643, scikit-learn's
    positive=True): a dot below l1_alpha gives 0 (the negative branch's floor
    is below every finite dot) and the gap's dual norm is the signed maximum."""
    var out = CdOracleResult()
    if trace:
        out.x_input = x_in.copy()
        out.y_input = y_in.copy()
    var x = x_in.copy()
    var y = y_in.copy()
    var ones = List[Float32]()
    ones.reserve(n)
    for _ in range(n):
        ones.append(Float32(1.0))
    var ratio = Float32(1.0) / Float32(n)

    # preProcessData
    var mu_input = List[Float32]()
    var mu_labels = Float32(0.0)
    if fit_intercept:
        for j in range(d):
            var s = _col_dot(x, j, d, ones, 0, 1, n, profile)
            mu_input.append(ftz(s * ratio))
        for j in range(d):
            var m = ftz(mu_input[j])
            for i in range(n):
                x[j * n + i] = ftz(ftz(x[j * n + i]) + Float32(-1.0) * m)
        var sy = _dot(y, ones, n, profile)
        mu_labels = ftz(sy * ratio)
        var ml = ftz(mu_labels)
        for i in range(n):
            y[i] = ftz(ftz(y[i]) + Float32(-1.0) * ml)
    out.mu_input = mu_input.copy()
    out.mu_labels = mu_labels

    # lane w732: a given Gram matrix, decided once per fit as the device decides it
    var use_gram = gram
    var use_given = False
    if given_gram:
        var means = List[Float64](capacity=d)
        for j in range(len(mu_input)):  # (no means without an intercept)
            means.append(Float64(mu_input[j]))
        if not cd_gram_means_are_zero(means):
            out.put_aside = True
            use_gram = auto_gram
        else:
            var f1 = cd_gram_element_row(d)
            var f2 = cd_gram_element_col(d)
            out.refusal = cd_gram_element_refusal(d, _col_dot(x, f1, d, x, f2, d, n, True), given_gram.value())
            if out.refusal.byte_length() > 0:
                return out^
            use_given = use_gram

    # cd.cuh:168-169
    var one_minus = Float32(1.0) - l1_ratio
    var l2_a = one_minus * alpha
    var l2_alpha = l2_a * Float32(n)
    var l1_a = l1_ratio * alpha
    var l1_alpha = l1_a * Float32(n)
    out.l1_alpha = l1_alpha
    out.l2_alpha = l2_alpha
    # lane w643: the soft-threshold's negative-branch floor, once per fit (written here on its own, independent of
    # the device's `cd_l1_floor`: -l1_alpha, or the most negative finite float32 under positive)
    var l1_floor = Float32(-3.4028234663852886e38) if positive else -l1_alpha

    # colNorm, + l2_alpha
    var squared = List[Float32]()
    for j in range(d):
        var nn = _col_dot(x, j, d, x, j, d, n, profile)
        out.colnorm.append(nn)
        squared.append(ftz(nn + l2_alpha))
    out.squared = squared.copy()

    var residual = y.copy()
    var coef = List[Float32]()
    for _ in range(d):
        coef.append(Float32(0.0))
    if start_address != 0:
        # lane w659 (warm_start=True): the starting words, then r = y - X coef once (the device's `cd_warm_residual`,
        # written here on its own); a cold fit never enters
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=start_address)
        for j in range(d):
            coef[j] = sp[j]
        var xw = _predict_gemm(x, coef, _PREDICT_OP_TN, n, 1, d)
        for i in range(n):
            residual[i] = ftz(identical_mul_add(Float32(-1.0), ftz(xw[i]), ftz(residual[i])))
    # scikit-learn's stopping rule (lane w520-s1a): ||y||^2 of the centered labels, the profile GEMM's 1 x 1 cell
    var yy = Float64(_col_dot(y, 0, 1, y, 0, 1, n, True))
    var tol_s = identical_mul64(Float64(tol), yy)
    var gap = 0.0
    var gap_at = -1

    var n_iter = 0
    # lane w689: a random fit's order list, made once per fit (the cyclic instantiation makes none)
    var order = List[Int]()
    comptime if RANDOM:
        order = List[Int](length=d, fill=0)
    # lane w659a: the sweeps' bound; a converged warm start sets it to 0 (scikit-learn's check before the first sweep);
    # a cold fit compares n_iter with epochs as before
    var sweep_cap = epochs
    if (not use_gram) and start_address != 0:
        # lane w659a: scikit-learn 1.9.1 enet_coordinate_descent's check before the first sweep (`if gap <= tol:
        # return ..., 0`), the device's `cd_gap_rows` of the start: X^T r, r.r, r.y as the profile GEMM's cells
        var xtr0 = List[Float64]()
        var w640 = List[Float64]()
        for j in range(d):
            xtr0.append(Float64(_col_dot(x, j, d, residual, 0, 1, n, True)))
            w640.append(Float64(coef[j]))
        var rr0 = Float64(_col_dot(residual, 0, 1, residual, 0, 1, n, True))
        var ry0 = Float64(_col_dot(residual, 0, 1, y, 0, 1, n, True))
        gap = _oracle_gap(xtr0, w640, rr0, ry0, Float64(l1_alpha), Float64(l2_alpha), positive)
        gap_at = n_iter
        if gap <= tol_s:
            sweep_cap = 0
    if use_gram:
        # lane/fam-linear: the device's CD_IDN_GRAM sweeps
        # independent-oracle: host column of the CD sabotage arms (SAB_*): sharing the device body would sabotage this column too.
        # (`solver/impl/cd.mojo::cd_idn_gram_sweep_kernel`), word for word.
        # G = X^T X and q = X^T y are the profile GEMM's cells (always the
        # contract fold; the cell (a, b) and (b, a) chains multiply the same
        # operands in the same row order, so the mirror is the same word).
        var gm = List[Float32](length=d * d, fill=Float32(0.0))
        if use_given:
            # lane w732: the caller's matrix is G, and its diagonal the sweeps' denominators (scikit-learn 1.9.1
            # enet_coordinate_descent_gram reads Q[ii, ii]), as on the device
            ref words = given_gram.value()
            for ga in range(d * d):
                gm[ga] = words[ga]
            for ga in range(d):
                squared[ga] = ftz(gm[ga * d + ga] + l2_alpha)
        else:
            for ga in range(d):
                for gb in range(ga, d):
                    var cell = _col_dot(x, ga, d, x, gb, d, n, True)
                    gm[ga * d + gb] = cell
                    gm[gb * d + ga] = cell
        var gq = List[Float32]()
        for ga in range(d):
            gq.append(ftz(_col_dot(x, ga, d, y, 0, 1, n, True)))
        var q0 = gq.copy()  # X^T y; gq becomes X^T r
        if start_address != 0:
            # lane w659: a warm start's q is X^T r of the starting coefficients (the device's second profile GEMM)
            if use_given:
                # lane w732: scikit-learn's start under a given matrix, q = X^T y - Q w (the device's `cd_warm_residual`
                # over the matrix)
                var gw = _predict_gemm(gm, coef, _PREDICT_OP_TN, d, 1, d)
                for ga in range(d):
                    gq[ga] = ftz(identical_mul_add(Float32(-1.0), ftz(gw[ga]), ftz(gq[ga])))
            else:
                for ga in range(d):
                    gq[ga] = ftz(_col_dot(x, ga, d, residual, 0, 1, n, True))
            # lane w659a: scikit-learn 1.9.1 enet_coordinate_descent_gram's check before the first sweep (`if 0 <=
            # gap <= tol: return ..., 0`), the device's statement for statement: a converged warm start runs no sweep
            var wq0 = 0.0
            var wc0 = 0.0
            var xtr0 = List[Float64]()
            var w640 = List[Float64]()
            for j in range(d):
                wq0 = wq0 + identical_mul64(Float64(coef[j]), Float64(q0[j]))
                wc0 = wc0 + identical_mul64(Float64(coef[j]), Float64(gq[j]))
                xtr0.append(Float64(gq[j]))
                w640.append(Float64(coef[j]))
            gap = _oracle_gap(xtr0, w640, yy - wq0 - wc0, yy - wq0, Float64(l1_alpha), Float64(l2_alpha), positive)
            gap_at = n_iter
            if gap >= 0.0 and gap <= tol_s:
                sweep_cap = 0
        while n_iter < sweep_cap:
            var g_coef_max = Float32(0.0)
            var g_diff_max = Float32(0.0)
            comptime if RANDOM:
                cd_fill_random_order(order, seed, 0, n_iter, d)  # lane w689: this epoch's draws
            for jv in range(d):
                var j = jv
                comptime if RANDOM:
                    j = order[jv]
                var old = ftz(coef[j])
                var c = ftz(identical_mul_add(ftz(gm[j * d + j]), old, gq[j]))
                var r: Float32
                if c > l1_alpha:
                    r = c - l1_alpha
                elif c < l1_floor:
                    r = c + l1_alpha
                else:
                    r = Float32(0.0)
                var sq = ftz(squared[j])
                if sq > ORACLE_SQUARED_GUARD:
                    r = r / sq
                else:
                    r = Float32(0.0)
                r = ftz(r)
                var diff = ftz(abs(old - r))
                if g_diff_max < diff:
                    g_diff_max = diff
                var absv = abs(r)
                if g_coef_max < absv:
                    g_coef_max = absv
                coef[j] = r
                var delta = ftz(old - r)
                for k in range(d):
                    gq[k] = ftz(identical_mul_add(delta, ftz(gm[k * d + j]), gq[k]))
            n_iter += 1
            if g_coef_max == Float32(0.0) or identical_div(g_diff_max, g_coef_max) <= tol:
                # a candidate sweep: the gap from the Gram words (r.r = yy - w.q0 - w.c, r.y = yy - w.q0)
                var wq = 0.0
                var wc = 0.0
                var xtr = List[Float64]()
                var w64 = List[Float64]()
                for j in range(d):
                    wq = wq + identical_mul64(Float64(coef[j]), Float64(q0[j]))
                    wc = wc + identical_mul64(Float64(coef[j]), Float64(gq[j]))
                    xtr.append(Float64(gq[j]))
                    w64.append(Float64(coef[j]))
                gap = _oracle_gap(xtr, w64, yy - wq - wc, yy - wq, Float64(l1_alpha), Float64(l2_alpha), positive)
                gap_at = n_iter
                if gap < tol_s:
                    break
        if gap_at != n_iter:
            var wq = 0.0
            var wc = 0.0
            var xtr = List[Float64]()
            var w64 = List[Float64]()
            for j in range(d):
                wq = wq + identical_mul64(Float64(coef[j]), Float64(q0[j]))
                wc = wc + identical_mul64(Float64(coef[j]), Float64(gq[j]))
                xtr.append(Float64(gq[j]))
                w64.append(Float64(coef[j]))
            gap = _oracle_gap(xtr, w64, yy - wq - wc, yy - wq, Float64(l1_alpha), Float64(l2_alpha), positive)
            gap_at = n_iter
    while (not use_gram) and n_iter < sweep_cap:
        var conv_coef = Float32(0.0)
        var coef_max = Float32(0.0)
        var diff_max = Float32(0.0)
        comptime if RANDOM:
            cd_fill_random_order(order, seed, 0, n_iter, d)  # lane w689: this epoch's draws
        for cv in range(d):
            var ci = cv
            comptime if RANDOM:
                ci = order[cv]
            # remember current coef
            conv_coef = coef[ci]
            # residual += coef[ci] * X[:, ci]
            var a1 = ftz(coef[ci])
            for i in range(n):
                var xi = ftz(x[ci * n + i])
                var ri = _ftz_resid(residual[i])
                residual[i] = _ftz_resid(identical_mul_add(a1, xi, ri))
            # coef[ci] = dot(X[:, ci], residual)
            coef[ci] = _col_dot(x, ci, d, residual, 0, 1, n, profile)
            # cdUpdateCoefKernel
            var c = ftz(coef[ci])
            var r: Float32
            if c > l1_alpha:
                r = c - l1_alpha
            elif c < l1_floor:
                r = c + l1_alpha
            else:
                r = Float32(0.0)
            var sq = ftz(squared[ci])
            if sq > ORACLE_SQUARED_GUARD:
                r = r / sq
            else:
                r = Float32(0.0)
            r = ftz(r)
            # IDENTITY_PATHS row 39: the same spelling as the device's
            # independent-oracle: host column of the CD sabotage arms (SAB_*): sharing the device body would sabotage this column too.
            # `cd_update_coef_kernel` -- `abs()` candidates (never -0.0),
            # +0.0 seeds, STRICT `<` (the earlier value survives a tie by
            # position; a NaN never enters). `r` itself may be -0.0 and is
            # kept as such, like the device's.
            var diff = ftz(abs(ftz(conv_coef) - r))
            if diff_max < diff:
                diff_max = diff
            var absv = abs(r)
            if coef_max < absv:
                coef_max = absv
            conv_coef = -r
            coef[ci] = r
            # residual += conv.coef * X[:, ci]
            var a2 = ftz(conv_coef)
            for i in range(n):
                var xi = ftz(x[ci * n + i])
                var ri = _ftz_resid(residual[i])
                residual[i] = _ftz_resid(identical_mul_add(a2, xi, ri))
        n_iter += 1
        if trace:
            out.coef_sweeps.append(coef.copy())
            out.resid_sweeps.append(residual.copy())
            var cv = List[Float32]()
            cv.append(conv_coef)
            cv.append(coef_max)
            cv.append(diff_max)
            out.conv_sweeps.append(cv^)
        if coef_max == Float32(0.0) or identical_div(diff_max, coef_max) <= tol or n_iter == epochs:
            # a candidate sweep (or the last): X^T r, r.r, r.y as the profile GEMM's cells (lane w520-s1a)
            var xtr = List[Float64]()
            var w64 = List[Float64]()
            for j in range(d):
                xtr.append(Float64(_col_dot(x, j, d, residual, 0, 1, n, True)))
                w64.append(Float64(coef[j]))
            var rr = Float64(_col_dot(residual, 0, 1, residual, 0, 1, n, True))
            var ry = Float64(_col_dot(residual, 0, 1, y, 0, 1, n, True))
            gap = _oracle_gap(xtr, w64, rr, ry, Float64(l1_alpha), Float64(l2_alpha), positive)
            gap_at = n_iter
            if gap < tol_s:
                break
    if (not use_gram) and gap_at != n_iter:
        var xtr = List[Float64]()
        var w64 = List[Float64]()
        for j in range(d):
            xtr.append(Float64(_col_dot(x, j, d, residual, 0, 1, n, True)))
            w64.append(Float64(coef[j]))
        var rr = Float64(_col_dot(residual, 0, 1, residual, 0, 1, n, True))
        var ry = Float64(_col_dot(residual, 0, 1, y, 0, 1, n, True))
        gap = _oracle_gap(xtr, w64, rr, ry, Float64(l1_alpha), Float64(l2_alpha), positive)
    out.gap = gap

    var intercept = Float32(0.0)
    if fit_intercept:
        var dot_mu = _dot(mu_input, coef, d, profile)
        intercept = ftz(ftz(mu_labels) - ftz(dot_mu))
        for j in range(d):
            var m = ftz(mu_input[j])
            for i in range(n):
                x[j * n + i] = ftz(ftz(x[j * n + i]) + Float32(1.0) * m)
        var ml = ftz(mu_labels)
        for i in range(n):
            y[i] = ftz(ftz(y[i]) + Float32(1.0) * ml)

    out.coef = coef^
    out.residual = residual^
    if trace:
        out.x_after = x^
        out.y_after = y^
    out.intercept = intercept
    out.n_iter = n_iter
    return out^


def cd_oracle_fit_weighted(
    x_in: List[Float32],
    y_in: List[Float32],
    w_in: List[Float32],
    n: Int,
    d: Int,
    fit_intercept: Bool,
    epochs: Int,
    alpha: Float32,
    l1_ratio: Float32,
    tol: Float32,
    gram: Bool = False,
    positive: Bool = False,
    start_address: Int = 0,
    shuffle: Bool = False,
    seed: Int = 0,
    given_gram: Optional[List[Float32]] = None,
    auto_gram: Bool = False,
) -> CdOracleResult:
    """`given_gram` / `auto_gram` (lane w732): `cd_oracle_fit`'s, over the transformed problem; the weighted column means
    are read here (the transformed problem has no intercept), as the device's `cd_fit_weighted` reads them.

    `shuffle` / `seed` (lane w689, selection='random'): the transformed problem's fit draws its order as the
    unweighted one does (`cd_oracle_fit`'s RANDOM instantiation, chosen here once per fit).

    The host column of `solver/impl/cd_weighted.mojo::cd_fit_weighted`,
    step for step (lane sk-kernels): w' = w * (n / sum w); under
    `fit_intercept` the weighted means (the profile dot against w', times
    1/n) and the centering; every row scaled by sqrt(w'); then
    `cd_oracle_fit` without an intercept; the intercept mu_y - mu_x . coef.
    `x_in` is column-major `n x d`; `w_in` holds `n` checked weights."""
    var x = x_in.copy()
    var y = y_in.copy()
    var w = w_in.copy()
    var ones = List[Float32](length=n, fill=Float32(1.0))
    var wsum = profile_dot_host(w, ones, n)
    var ratio = ftz(identical_div(Float32(n), ftz(wsum)))
    for i in range(n):
        w[i] = ftz(identical_mul(ftz(w[i]), ratio))
    var inv_n = Float32(1.0) / Float32(n)
    var mu_input = List[Float32]()
    var mu_labels = Float32(0.0)
    if fit_intercept:
        for j in range(d):
            var sj = _col_dot(x, j, d, w, 0, 1, n, True)
            mu_input.append(ftz(sj * inv_n))
        mu_labels = ftz(profile_dot_host(y, w, n) * inv_n)
        for j in range(d):
            var m = ftz(mu_input[j])
            for i in range(n):
                x[j * n + i] = ftz(identical_mul_add(Float32(-1.0), m, ftz(x[j * n + i])))
        var ml = ftz(mu_labels)
        for i in range(n):
            y[i] = ftz(identical_mul_add(Float32(-1.0), ml, ftz(y[i])))
    for i in range(n):
        var sc = ftz(identical_sqrt(ftz(w[i])))
        for j in range(d):
            x[j * n + i] = ftz(identical_mul(ftz(x[j * n + i]), sc))
        y[i] = ftz(identical_mul(ftz(y[i]), sc))
    # lane w732: a given Gram matrix of columns that were centered is put aside and the route is 'auto'
    var put_aside = False
    if given_gram:
        var means = List[Float64](capacity=d)
        for j in range(len(mu_input)):  # (no means without an intercept)
            means.append(Float64(mu_input[j]))
        put_aside = not cd_gram_means_are_zero(means)
    # lane w659: a warm start's words go to the transformed problem as they are (its coefficients are the same)
    var out: CdOracleResult
    if put_aside and shuffle:
        out = cd_oracle_fit[True](
            x, y, n, d, False, epochs, alpha, l1_ratio, tol, True, False, auto_gram, positive, start_address, seed
        )
    elif put_aside:
        out = cd_oracle_fit(
            x, y, n, d, False, epochs, alpha, l1_ratio, tol, True, False, auto_gram, positive, start_address
        )
    elif shuffle:
        out = cd_oracle_fit[True](
            x, y, n, d, False, epochs, alpha, l1_ratio, tol, True, False, gram, positive, start_address, seed,
            given_gram, auto_gram,
        )
    else:
        out = cd_oracle_fit(
            x, y, n, d, False, epochs, alpha, l1_ratio, tol, True, False, gram, positive, start_address, 0,
            given_gram, auto_gram,
        )
    if out.refusal.byte_length() > 0:
        return out^
    out.put_aside = put_aside
    if fit_intercept:
        var dot_mu = profile_dot_host(mu_input, out.coef, d)
        out.intercept = ftz(ftz(mu_labels) - ftz(dot_mu))
        out.mu_input = mu_input^
        out.mu_labels = mu_labels
    return out^


# ===========================================================================
# THE FLOAT64 REFERENCE (tolerance sanity only)
# ===========================================================================


def cd_reference_f64(
    x_in: List[Float32],
    y_in: List[Float32],
    n: Int,
    d: Int,
    fit_intercept: Bool,
    epochs: Int,
    alpha: Float64,
    l1_ratio: Float64,
    tol: Float64,
) -> Tuple[List[Float64], Float64, Int]:
    """The same algorithm in Float64 with serial dots and no flush. Returns
    `(coef, intercept, n_iter)`."""
    var x = List[Float64]()
    x.reserve(n * d)
    for v in x_in:
        x.append(Float64(v))
    var y = List[Float64]()
    y.reserve(n)
    for v in y_in:
        y.append(Float64(v))
    var mu = List[Float64]()
    var mu_y = 0.0
    if fit_intercept:
        for j in range(d):
            var s = 0.0
            for i in range(n):
                s += x[j * n + i]
            var m = s / Float64(n)
            mu.append(m)
            for i in range(n):
                x[j * n + i] -= m
        var sy = 0.0
        for i in range(n):
            sy += y[i]
        mu_y = sy / Float64(n)
        for i in range(n):
            y[i] -= mu_y
    var l2_alpha = (1.0 - l1_ratio) * alpha * Float64(n)
    var l1_alpha = l1_ratio * alpha * Float64(n)
    var squared = List[Float64]()
    for j in range(d):
        var s = 0.0
        for i in range(n):
            s += x[j * n + i] * x[j * n + i]
        squared.append(s + l2_alpha)
    var residual = y.copy()
    var coef = List[Float64]()
    for _ in range(d):
        coef.append(0.0)
    var n_iter = 0
    while n_iter < epochs:
        var coef_max = 0.0
        var diff_max = 0.0
        for ci in range(d):
            var old = coef[ci]
            for i in range(n):
                residual[i] += old * x[ci * n + i]
            var dot = 0.0
            for i in range(n):
                dot += x[ci * n + i] * residual[i]
            var r: Float64
            if dot > l1_alpha:
                r = dot - l1_alpha
            elif dot < -l1_alpha:
                r = dot + l1_alpha
            else:
                r = 0.0
            if squared[ci] > 1.0e-5:
                r = r / squared[ci]
            else:
                r = 0.0
            var diff = abs(old - r)
            if diff_max < diff:
                diff_max = diff
            if coef_max < abs(r):
                coef_max = abs(r)
            coef[ci] = r
            for i in range(n):
                residual[i] -= r * x[ci * n + i]
        n_iter += 1
        if coef_max == 0.0 or (diff_max / coef_max) <= tol or n_iter == epochs:
            # scikit-learn's stopping rule (lane w520-s1a): the duality gap decides, in float64
            var yy = 0.0
            var rr = 0.0
            var ry = 0.0
            for i in range(n):
                yy += y[i] * y[i]
                rr += residual[i] * residual[i]
                ry += residual[i] * y[i]
            var xtr = List[Float64]()
            for j in range(d):
                var s = 0.0
                for i in range(n):
                    s += x[j * n + i] * residual[i]
                xtr.append(s)
            if _oracle_gap(xtr, coef, rr, ry, l1_alpha, l2_alpha) < tol * yy:
                break
    var intercept = 0.0
    if fit_intercept:
        var s = 0.0
        for j in range(d):
            s += mu[j] * coef[j]
        intercept = mu_y - s
    return (coef^, intercept, n_iter)
