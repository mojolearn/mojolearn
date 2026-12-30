# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The cells of the Gaussian process kernels RationalQuadratic, ExpSineSquared, DotProduct, PairwiseKernel, Matern at a
general nu, and Exponentiation (lane w737, 2026-12-23): ONE definition for the device kernels
(gaussian_process/checks/kernels.mojo, checks/kernel_gradient.mojo) and the host column
(host/gpr_oracle.mojo, host/gpr_grad_oracle.mojo). The reference is scikit-learn 1.9.1 gaussian_process/kernels.py.

A LEAF reads two rows and up to three words, its node's length-scale table entries:

    RationalQuadratic  [alpha, length_scale]        (1 + d2 / (2 alpha l^2))^-alpha
    ExpSineSquared     [length_scale, periodicity]  exp(-2 (sin(pi d / p) / l)^2)
    DotProduct         [sigma_0]                    x . y + sigma_0^2
    PairwiseKernel     [gamma, coef0, degree]       metrics.pairwise's kernel of its metric (kernel_methods/kernel_cells.mojo
                                                    `pair_kernel`, the one pairwise kernel body); the node's parameter is
                                                    the metric's PK_* code

in the order of scikit-learn's theta (its hyperparameters by name). THE GRADIENTS are in the log of each hyperparameter
and exact, where scikit-learn takes PairwiseKernel's and the general Matern's by a finite difference.

NUMERIC CHOICES. The rational quadratic is exp(-alpha log1p(t)): the power of 1 + t loses t's low bits, which alpha
(up to 1e5 under the default bounds) multiplies. The sine is of pi times d / p less its nearest whole number: the square
of the sine has period 1 there, so a long distance keeps its accuracy.

THE GENERAL MATERN is core/matern_nu.mojo's cell, which answers (k, W): dk / dlog(l_f) = (D_f / d2) W, D_f the feature's
scaled squared difference.

Nothing here imports a GPU module."""
from std.math import floor
from checks.numerics import (
    ftz, identical_cos, identical_div, identical_exp, identical_log1p, identical_mul, identical_sin, identical_sqrt,
)
from core.matern_nu import GP_NU_MAX
from kernel_methods.kernel_cells import (
    PK_ADDITIVE_CHI2, PK_CHI2, PK_KIND_COUNT, PK_LAPLACIAN, PK_LINEAR, PK_MAX_INT_DEGREE, PK_POLYNOMIAL, PK_POLYNOMIAL_REAL, PK_RBF, PK_SIGMOID,
    chi2_sum_rows, kernel_dot_rows, pair_kernel, poly_epilogue_cell, poly_real_cell,
)
from neighbors.impl.distance.detail.distance_cells import cityblock_rows, sqeuclidean_rows

comptime _P = MutPointer[Float32, MutAnyOrigin]

#: gaussian_process/checks/kernels.mojo GP_K_*, after the older kinds (0 .. 7)
comptime GP_K_RATQUAD = 8
comptime GP_K_EXPSINE = 9
comptime GP_K_DOT = 10
comptime GP_K_POW = 11
comptime GP_K_PAIRWISE = 12
comptime GP_K_LAST = 12

#: the leaves' compile-time codes: PairwiseKernel's are its metric's PK_*, the others follow
comptime GP_LEAF_RATQUAD = PK_KIND_COUNT
comptime GP_LEAF_EXPSINE = PK_KIND_COUNT + 1
comptime GP_LEAF_DOT = PK_KIND_COUNT + 2
comptime GP_LEAF_COUNT = PK_KIND_COUNT + 3

comptime _PI = Float32(3.141592653589793)


def gp_leaf_table_words(kind: Int) -> Int:
    """The length-scale table entries a node of `kind` holds, -1 for RBF and Matern (one, or one per feature)."""
    if kind == GP_K_RATQUAD or kind == GP_K_EXPSINE:
        return 2
    if kind == GP_K_DOT:
        return 1
    if kind == GP_K_PAIRWISE:
        return 3
    if kind == 2 or kind == 3:
        return -1
    return 0


def gp_leaf_is_table(kind: Int) -> Bool:
    """A leaf of this file whose words are in the length-scale table."""
    return kind >= GP_K_RATQUAD and kind <= GP_K_LAST and kind != GP_K_POW


def _table_scale(value: Float32, what: String) raises:
    """A strictly positive, finite hyperparameter of a table leaf."""
    if not (value > Float32(0.0)) or value - value != Float32(0.0):
        raise Error("ValueError: " + what + " must be a positive finite number, got " + String(value))


def gp_leaf_table_check(kind: Int, param: Float32, table: List[Float32]) raises:
    """A table leaf's values, judged where an estimator or a call builds its kernel, on either column: once per kernel."""
    if len(table) != gp_leaf_table_words(kind):
        raise Error("gp_kernel: a node of kind " + String(kind) + " holds " + String(gp_leaf_table_words(kind))
                    + " values, got " + String(len(table)))
    if kind == GP_K_RATQUAD:
        _table_scale(table[0], String("RationalQuadratic: alpha"))
        _table_scale(table[1], String("RationalQuadratic: length_scale"))
    elif kind == GP_K_EXPSINE:
        _table_scale(table[0], String("ExpSineSquared: length_scale"))
        _table_scale(table[1], String("ExpSineSquared: periodicity"))
    elif kind == GP_K_DOT:
        if not (table[0] >= Float32(0.0)) or table[0] - table[0] != Float32(0.0):
            raise Error("ValueError: DotProduct: sigma_0 must be a finite number >= 0, got " + String(table[0]))
    else:
        if not (param >= Float32(PK_LINEAR) and param <= Float32(PK_ADDITIVE_CHI2)):
            raise Error("ValueError: PairwiseKernel: unknown metric code " + String(param))
        for i in range(len(table)):  # small-loop(gamma, coef0 and the degree)
            if table[i] - table[i] != Float32(0.0):
                raise Error("ValueError: PairwiseKernel: gamma, coef0 and degree must be finite numbers, got "
                            + String(table[i]))


def gp_leaf_table_take(
    kind: Int, node: Int, ls_len: Int, scales: MutPointer[Float32, MutUntrackedOrigin], off: Int, n_ls: Int, what: String
) raises -> List[Float32]:
    """A table leaf's entries out of a request's length-scale table, from `off`; the caller moves its offset by their
    count. Once per node of a rebuilt kernel."""
    var words = gp_leaf_table_words(kind)
    if ls_len != words or off + words > n_ls:
        raise Error(what + ": node " + String(node) + " of kind " + String(kind) + " consumes " + String(words)
                    + " table entries from " + String(off) + ", but says " + String(ls_len) + " of a table holding "
                    + String(n_ls) + "; the two sides of this boundary disagree about the spec")
    var table = List[Float32](capacity=words)
    for i in range(words):  # small-loop(the leaf's one to three values)
        table.append(scales.unsafe_load(off + i))
    return table^


def gp_exponent_check(exponent: Float32) raises:
    if exponent - exponent != Float32(0.0):
        raise Error("ValueError: Exponentiation: exponent must be a finite number, got " + String(exponent))


def gp_matern_nu_is_rbf(nu: Float32) raises -> Bool:
    """A Matern's nu, judged: True at infinity, where the kernel is the RBF."""
    if nu > Float32(3.4028234663852886e38):
        return True
    if not (nu > Float32(0.0)) or nu > GP_NU_MAX:
        raise Error("ValueError: Matern: nu must be positive and at most 1000, or infinity (the RBF kernel, which the "
                    + "Matern kernel approaches as nu grows), got " + String(nu))
    return False


@fieldwise_init
struct GPPower(ImplicitlyCopyable, Movable):
    """An exponent, decided once per call: `degree` the repeated products of a whole one in 0 .. PK_MAX_INT_DEGREE, else
    -1 and `value` through the pinned power (`poly_real_cell`: NumPy's sign and NaN of a negative base)."""
    var degree: Int
    var value: Float32
    var whole: Bool
    var odd: Bool


@always_inline
def gp_power_of(value: Float32) -> GPPower:
    # (inlined since audit w1116a: the second derivatives' cell calls it inside a device kernel, where a called
    # function must not hand a struct back through a reference, AGENTS.md part 6; the host callers call it once a call)
    var whole = floor(value) == value and abs(value) < Float32(16777216.0)
    var odd = whole and Int(value) % 2 != 0
    if whole and value >= Float32(0.0) and value <= Float32(PK_MAX_INT_DEGREE):
        return GPPower(Int(value), value, True, odd)
    return GPPower(-1, value, whole, odd)


@always_inline
def gp_pow_cell[REAL: Bool](k: Float32, power: GPPower) -> Float32:
    """k ** exponent: the polynomial kernel's power at gain 1 and offset 0. REAL: `power.degree` is -1."""
    comptime if REAL:
        return poly_real_cell(k, Float32(1.0), Float32(0.0), power.value, power.whole, power.odd)
    else:
        return poly_epilogue_cell[True](k, Float32(1.0), Float32(0.0), power.degree)


@always_inline
def gp_pow_grad_cell[REAL: Bool](g: Float32, k: Float32, exponent: Float32, less: GPPower) -> Float32:
    """An inner gradient times exponent k ** (exponent - 1); `less` is the exponent less one."""
    return ftz(identical_mul(ftz(g), ftz(identical_mul(exponent, gp_pow_cell[REAL](ftz(k), less)))))


def gp_leaf_code(kind: Int, param: Float32, power: GPPower) -> Int:
    """The compile-time code of a table leaf: a PairwiseKernel's polynomial at a degree that is no whole number up to
    PK_MAX_INT_DEGREE takes the pinned power."""
    if kind == GP_K_RATQUAD:
        return GP_LEAF_RATQUAD
    if kind == GP_K_EXPSINE:
        return GP_LEAF_EXPSINE
    if kind == GP_K_DOT:
        return GP_LEAF_DOT
    var metric = Int(param)
    if metric == PK_POLYNOMIAL and power.degree < 0:
        return PK_POLYNOMIAL_REAL
    return metric


@always_inline
def gp_leaf_words[CODE: Int](table: _P) -> SIMD[DType.float32, 2]:
    """What a leaf's cells read of its table, once per row task or thread."""
    var first = ftz(table.unsafe_load(0))
    comptime if CODE == GP_LEAF_DOT:
        return SIMD[DType.float32, 2](ftz(identical_mul(first, first)), Float32(0.0))
    elif CODE == GP_LEAF_RATQUAD:
        var scale = ftz(table.unsafe_load(1))
        return SIMD[DType.float32, 2](
            first, ftz(identical_mul(ftz(identical_mul(Float32(2.0), first)), ftz(identical_mul(scale, scale))))
        )
    else:
        return SIMD[DType.float32, 2](first, ftz(table.unsafe_load(1)))


@always_inline
def _turn(d2: Float32, period: Float32) -> Float32:
    """d / p."""
    return ftz(identical_div(ftz(identical_sqrt(d2)), period))


@always_inline
def _angle(turn: Float32) -> Float32:
    """pi times `turn` less its nearest whole number."""
    return ftz(identical_mul(_PI, ftz(turn - floor(ftz(turn + Float32(0.5))))))


@always_inline
def gp_leaf_cell[CODE: Int](x: _P, i: Int, y: _P, j: Int, d: Int, w: SIMD[DType.float32, 2], power: GPPower) -> Float32:
    """k(row i of x, row j of y); `w` from `gp_leaf_words`, `power` a PairwiseKernel's degree."""
    comptime if CODE == GP_LEAF_RATQUAD:
        var t = ftz(identical_div(ftz(sqeuclidean_rows(x, i * d, y, j * d, d)), w[1]))
        return ftz(identical_exp(ftz(identical_mul(-w[0], ftz(identical_log1p(t))))))
    elif CODE == GP_LEAF_EXPSINE:
        var a = _angle(_turn(ftz(sqeuclidean_rows(x, i * d, y, j * d, d)), w[1]))
        var s = ftz(identical_div(ftz(identical_sin(a)), w[0]))
        return ftz(identical_exp(ftz(identical_mul(Float32(-2.0), ftz(identical_mul(s, s))))))
    elif CODE == GP_LEAF_DOT:
        return ftz(kernel_dot_rows(x, i * d, y, j * d, d) + w[0])
    else:
        return pair_kernel[CODE](x, i * d, y, j * d, d, w[0], w[1], power.degree, power.value, power.whole, power.odd)


@always_inline
def gp_leaf_grad_cell[CODE: Int](
    x: _P, i: Int, y: _P, j: Int, d: Int, w: SIMD[DType.float32, 2], power: GPPower, less: GPPower, k: Float32
) -> SIMD[DType.float32, 2]:
    """The derivatives of a leaf's cell, whose value is `k`, in the log of its first and second hyperparameter (0 where it
    has none). `less`: a polynomial's degree less one."""
    var one = Float32(0.0)
    var two = Float32(0.0)
    comptime if CODE == GP_LEAF_RATQUAD:
        # alpha: k alpha (t / (1 + t) - log(1 + t)); length_scale: 2 alpha k t / (1 + t)
        var t = ftz(identical_div(ftz(sqeuclidean_rows(x, i * d, y, j * d, d)), w[1]))
        var share = ftz(identical_div(t, ftz(Float32(1.0) + t)))
        var weight = ftz(identical_mul(w[0], k))
        one = ftz(identical_mul(weight, ftz(share - ftz(identical_log1p(t)))))
        two = ftz(identical_mul(Float32(2.0), ftz(identical_mul(weight, share))))
    elif CODE == GP_LEAF_EXPSINE:
        # length_scale: 4 (sin / l)^2 k; periodicity: 4 (pi d / p) sin cos / l^2 k
        var turn = _turn(ftz(sqeuclidean_rows(x, i * d, y, j * d, d)), w[1])
        var a = _angle(turn)
        var s = ftz(identical_div(ftz(identical_sin(a)), w[0]))
        var c = ftz(identical_div(ftz(identical_cos(a)), w[0]))
        var weight = ftz(identical_mul(Float32(4.0), k))
        one = ftz(identical_mul(weight, ftz(identical_mul(s, s))))
        two = ftz(identical_mul(ftz(identical_mul(weight, ftz(identical_mul(_PI, turn)))), ftz(identical_mul(s, c))))
    elif CODE == GP_LEAF_DOT:
        one = ftz(identical_mul(Float32(2.0), w[0]))
    elif CODE == PK_RBF:
        one = ftz(identical_mul(ftz(identical_mul(-w[0], ftz(sqeuclidean_rows(x, i * d, y, j * d, d)))), k))
    elif CODE == PK_LAPLACIAN:
        one = ftz(identical_mul(ftz(identical_mul(-w[0], ftz(cityblock_rows[False](x, i * d, y, j * d, d, x)))), k))
    elif CODE == PK_CHI2:
        one = ftz(identical_mul(ftz(identical_mul(-w[0], chi2_sum_rows(x, i * d, y, j * d, d))), k))
    elif CODE == PK_SIGMOID:
        var slope = ftz(Float32(1.0) - ftz(identical_mul(k, k)))
        one = ftz(identical_mul(slope, ftz(identical_mul(w[0], kernel_dot_rows(x, i * d, y, j * d, d)))))
    elif CODE == PK_POLYNOMIAL or CODE == PK_POLYNOMIAL_REAL:
        var dot = kernel_dot_rows(x, i * d, y, j * d, d)
        var slope: Float32
        comptime if CODE == PK_POLYNOMIAL:
            slope = poly_epilogue_cell[True](dot, w[0], w[1], less.degree)
        else:
            slope = poly_real_cell(dot, w[0], w[1], less.value, less.whole, less.odd)
        one = ftz(identical_mul(ftz(identical_mul(power.value, slope)), ftz(identical_mul(w[0], dot))))
    # the linear, additive chi2 and cosine kernels read no gamma: 0
    return SIMD[DType.float32, 2](one, two)


@always_inline
def gp_expsine_hess_cell(
    x: _P, i: Int, y: _P, j: Int, d: Int, w: SIMD[DType.float32, 2], k: Float32, g: SIMD[DType.float32, 2]
) -> SIMD[DType.float32, 4]:
    """The second derivatives of an ExpSineSquared cell in (log length_scale, log periodicity), whose value is `k` and
    first derivatives `g` (`gp_leaf_grad_cell`): (H[l, l], H[l, p], H[p, p], 0). With u = pi d / p, s = sin(u) / l and
    c = cos(u) / l: k = exp(-2 s^2), g_l = A k with A = 4 s^2, g_p = B k with B = 4 u s c, and
        dA / dlog(l) = -2 A,   dA / dlog(p) = -2 B,   dB / dlog(p) = -B - 4 u^2 (c^2 - s^2),
    so H[l, l] = g_l (A - 2), H[l, p] = g_p (A - 2), H[p, p] = g_p (B - 1) - 4 u^2 (c^2 - s^2) k. The sine and the
    cosine are of the reduced angle, as the value's and the gradient's are (audit w1116a)."""
    var turn = _turn(ftz(sqeuclidean_rows(x, i * d, y, j * d, d)), w[1])
    var a = _angle(turn)
    var s = ftz(identical_div(ftz(identical_sin(a)), w[0]))
    var c = ftz(identical_div(ftz(identical_cos(a)), w[0]))
    var u = ftz(identical_mul(_PI, turn))
    var ss = ftz(identical_mul(s, s))
    var lead = ftz(ftz(identical_mul(Float32(4.0), ss)) - Float32(2.0))
    var b = ftz(identical_mul(ftz(identical_mul(Float32(4.0), u)), ftz(identical_mul(s, c))))
    var turned = ftz(identical_mul(ftz(identical_mul(Float32(4.0), ftz(identical_mul(u, u)))),
                                   ftz(ftz(identical_mul(c, c)) - ss)))
    var hll = ftz(identical_mul(g[0], lead))
    var hlp = ftz(identical_mul(g[1], lead))
    var hpp = ftz(ftz(identical_mul(g[1], ftz(b - Float32(1.0)))) - ftz(identical_mul(turned, k)))
    return SIMD[DType.float32, 4](hll, hlp, hpp, Float32(0.0))


@always_inline
def gp_pairwise_hess_cell[CODE: Int](
    x: _P, i: Int, y: _P, j: Int, d: Int, w: SIMD[DType.float32, 2], power: GPPower, least: GPPower, k: Float32,
    g: Float32,
) -> Float32:
    """The second derivative of a PairwiseKernel cell in log gamma, whose value is `k` and first derivative `g`
    (`gp_leaf_grad_cell`); `least` is a polynomial's degree less two (audit w1116a). gamma moves with its log by itself:
        rbf, laplacian, chi2   k = exp(u), u = -gamma D:        g = u k,                      H = g (1 + u)
        sigmoid                k = tanh(a + coef0), a = gamma x . y: g = (1 - k^2) a,        H = g (1 - 2 k a)
        polynomial             k = (a + coef0)^n:               g = n (a + coef0)^(n - 1) a, H = g + n (n - 1) (a + coef0)^(n - 2) a^2
                               (the second term is left out where n (n - 1) is 0: no power of a negative degree is read)
        linear, cosine, additive chi2   read no gamma: 0."""
    var h = Float32(0.0)
    comptime if CODE == PK_RBF:
        var u = ftz(identical_mul(-w[0], ftz(sqeuclidean_rows(x, i * d, y, j * d, d))))
        h = ftz(identical_mul(g, ftz(Float32(1.0) + u)))
    elif CODE == PK_LAPLACIAN:
        var u = ftz(identical_mul(-w[0], ftz(cityblock_rows[False](x, i * d, y, j * d, d, x))))
        h = ftz(identical_mul(g, ftz(Float32(1.0) + u)))
    elif CODE == PK_CHI2:
        var u = ftz(identical_mul(-w[0], chi2_sum_rows(x, i * d, y, j * d, d)))
        h = ftz(identical_mul(g, ftz(Float32(1.0) + u)))
    elif CODE == PK_SIGMOID:
        var a = ftz(identical_mul(w[0], kernel_dot_rows(x, i * d, y, j * d, d)))
        h = ftz(identical_mul(g, ftz(Float32(1.0) - ftz(identical_mul(Float32(2.0), ftz(identical_mul(k, a)))))))
    elif CODE == PK_POLYNOMIAL or CODE == PK_POLYNOMIAL_REAL:
        h = g
        var n = power.value
        var twice = ftz(identical_mul(n, ftz(n - Float32(1.0))))
        if twice != Float32(0.0):
            var dot = kernel_dot_rows(x, i * d, y, j * d, d)
            var a = ftz(identical_mul(w[0], dot))
            var base: Float32
            comptime if CODE == PK_POLYNOMIAL:
                base = poly_epilogue_cell[True](dot, w[0], w[1], least.degree)
            else:
                base = poly_real_cell(dot, w[0], w[1], least.value, least.whole, least.odd)
            h = ftz(g + ftz(identical_mul(ftz(identical_mul(twice, base)), ftz(identical_mul(a, a)))))
    return h


@always_inline
def gp_matern_nu_grad(dd: Float32, d2: Float32, w: Float32) -> Float32:
    """One feature's share of W: D_f / d2 W, 0 at a distance of 0."""
    if not (d2 > Float32(0.0)):
        return Float32(0.0)
    return ftz(identical_mul(ftz(identical_div(dd, d2)), w))
