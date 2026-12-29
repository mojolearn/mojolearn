# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""dK/dtheta on the device (2026-09-15): the `eval_gradient` arms of
scikit-learn 1.9.0 `sklearn/gaussian_process/kernels.py`, for every node kind
`kernels.mojo` implements, in one postfix walk that also produces K.

DEVIATION 2880 (header of `gaussian_process/host/gp_theta.mojo`) defines
theta; this file pins each gradient's arithmetic. `D` is the per-feature
squared scaled difference for an ARD length scale, `diff_f = ftz(x_f/l_f -
y_f/l_f)`, `D_f = ftz(diff_f * diff_f)` by `identical_mul`; for an isotropic
length scale it is the scaled squared distance `d2` itself, exactly the value
`gp_scaled_sqdist` computes for K (so no second fold exists). `dist =
ftz(sqrt(d2))`; `k` is the leaf's own value cell.

    ConstantKernel   c everywhere                  kernels.py (np.full)
    WhiteKernel      noise on the diagonal         kernels.py (eye)
    RBF              ftz(D * k)                    kernels.py:1576-1584
    Matern nu=0.5    ftz(k * ftz(D / dist)), 0 where dist == 0
                                                   kernels.py:1757-1766
    Matern nu=1.5    ftz(ftz(3 * D) * ftz(exp(-s)))   s = ftz(dist * sqrt3)
                                                   kernels.py:1768
    Matern nu=2.5    ftz(ftz(ftz(ftz(5 * D) / 3) * ftz(1 + s5)) * ftz(exp(-s5)))
                                                   s5 = ftz(dist * sqrt5),
                                                   kernels.py:1770-1771
    Sum              the operands' gradients, unchanged
    Product          left gradients * right value, then right gradients *
                     left value, elementwise `identical_mul`, BEFORE the value
                     product overwrites the left value (kernels.py Product:
                     `dstack(K1_grad * K2, K2_grad * K1)`)

`s` and `s5` are the kernel's own `dist * sqrt3` and `dist * sqrt5` rather
than the reference's `sqrt(3 * D.sum())` and `sqrt(5 * D.sum())`: the same
real number, one rounding fewer, and the same bits K was built from.

One thread owns one cell and walks the feature axis ascending, `kernels.mojo`'s
discipline; the gradient buffer holds `n_free` matrices in theta order.
"""

from max.gpu import block_dim, block_idx, thread_idx
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import (
    ftz,
    identical_div,
    identical_exp,
    identical_mul,
    identical_sqrt,
)
from gaussian_process.checks.kernels import (
    GP_ELEM_TPB,
    GP_IDN_PRESCALE,
    GP_K_CONST,
    GP_K_MATERN,
    GP_K_MINMAX,
    GP_K_PROD,
    GP_K_RBF,
    GP_K_SUM,
    GP_K_WHITE,
    GPKernelSpec,
    GP_NU_GENERAL,
    gp_any,
    gp_combine_kernel,
    gp_const_kernel,
    gp_copy_kernel,
    gp_fp_kernel,
    gp_kernel_stack_floats,
    gp_leaf_launch,
    gp_matern_kernel,
    gp_matern_nu_launch,
    gp_matern_nu_selector,
    gp_pow_launch,
    gp_prescale_kernel,
    gp_rbf_kernel,
    gp_scaled_sqdist,
    gp_sqrt3,
    gp_sqrt5,
    gp_validate_kernel,
    gp_white_kernel,
)
from core.special_bessel import BesselKOrder
from gaussian_process.gp_grad_items import gp_free_entries, gp_free_first
from core.matern_nu import GPMaternNu, gp_matern_nu_cell, gp_matern_nu_words
from gaussian_process.gp_leaf_cells import (
    GP_K_PAIRWISE, GP_K_POW, GP_LEAF_COUNT, GPPower, gp_leaf_code, gp_leaf_grad_cell, gp_leaf_is_table,
    gp_leaf_words, gp_matern_nu_grad, gp_pow_grad_cell, gp_power_of,
)
from gaussian_process.host.gp_theta import gp_free_count

#: The length-scale gradient forms.
#: fam2-kernel-gp (2026-10-04), IDENTICAL, ON by default
#: (`-D MOJOLEARN_IDN_GP_GRAD_PRESCALE_OFF` restores the in-cell divisions;
#: also off with `GP_IDN_PRESCALE`): `gp_kernel_matrix_grad`, the single
#: evaluation behind `log_marginal_likelihood(theta, eval_gradient=True)`,
#: takes the optimizer walk's prescaled form (gp_optim.mojo). Each quotient
#: is rounded before the subtraction either way (DEVIATION 1753): no bit
#: moves, and the host column is untouched. The function now waits once at
#: its end (the scaled copy is its own).
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (its terms here: every IDENTICAL switch off at once; EXP:2438 old path) deleted 2026-11-15 by lane/expdel2-25-neural; code recoverable at 5cde955daf.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-25-neural.patch.
comptime GP_IDN_GRAD_PRESCALE = GP_IDN_PRESCALE and not (
    is_defined["MOJOLEARN_IDN_GP_GRAD_PRESCALE_OFF"]()
)

comptime GP_GRAD_RBF = 0
comptime GP_GRAD_MATERN05 = 1
comptime GP_GRAD_MATERN15 = 2
comptime GP_GRAD_MATERN25 = 3


def gp_ls_gradient_value(
    form: Int, dd: Float32, d2: Float32, k: Float32, sqrt3: Float32, sqrt5: Float32
) -> Float32:
    """One gradient cell from `D` (`dd`), `d2` and the leaf value `k`, this
    file's table. Shared by the device kernel and nothing else; the verifier
    restates it (`gpr_grad_oracle.mojo`)."""
    if form == GP_GRAD_RBF:
        return ftz(identical_mul(dd, k))
    var dist = ftz(identical_sqrt(d2))
    if form == GP_GRAD_MATERN05:
        if not (dist > Float32(0.0)):
            return Float32(0.0)
        return ftz(identical_mul(k, ftz(identical_div(dd, dist))))
    if form == GP_GRAD_MATERN15:
        var s = ftz(identical_mul(dist, sqrt3))
        var e = ftz(identical_exp(-s))
        return ftz(identical_mul(ftz(identical_mul(Float32(3.0), dd)), e))
    var s5 = ftz(identical_mul(dist, sqrt5))
    var a = ftz(identical_div(ftz(identical_mul(Float32(5.0), dd)), Float32(3.0)))
    var b = ftz(identical_mul(a, ftz(Float32(1.0) + s5)))
    return ftz(identical_mul(b, ftz(identical_exp(-s5))))


def gp_ls_grad_kernel(
    g: MutPointer[Float32, MutAnyOrigin],
    kval: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    ls_len_in: Int32,
    form_in: Int32,
    sqrt3: Float32,
    sqrt5: Float32,
):
    """The length-scale gradient of one RBF or Matern leaf over `K(X, X)`:
    `ls_len` matrices written at `g[f * n * n + t]`."""
    var n = Int(n_in)
    var d = Int(d_in)
    var ls_len = Int(ls_len_in)
    var form = Int(form_in)
    var cells = n * n
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= cells:
        return
    var i = t // n
    var j = t - i * n
    var k = ftz(kval.unsafe_load(t))
    var d2 = gp_scaled_sqdist(x, x, ls, i, j, d, ls_len)
    if ls_len == 1:
        g.unsafe_store(t, gp_ls_gradient_value(form, d2, d2, k, sqrt3, sqrt5))
        return
    for f in range(d):
        var lv = ftz(ls.unsafe_load(f))
        var xv = ftz(identical_div(ftz(x.unsafe_load(i * d + f)), lv))
        var yv = ftz(identical_div(ftz(x.unsafe_load(j * d + f)), lv))
        var diff = ftz(xv - yv)
        var dd = ftz(identical_mul(diff, diff))
        g.unsafe_store(f * cells + t, gp_ls_gradient_value(form, dd, d2, k, sqrt3, sqrt5))


def gp_ls_grad_pre_kernel(
    g: MutPointer[Float32, MutAnyOrigin],
    kval: MutPointer[Float32, MutAnyOrigin],
    xs: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    ls_len_in: Int32,
    form_in: Int32,
    sqrt3: Float32,
    sqrt5: Float32,
):
    """`gp_ls_grad_kernel` over the scaled copy `xs = X / length_scale`
    (`kernels.mojo::gp_prescale_kernel`, GP_IDN_PRESCALE): the same cells
    from the stored quotients, no division in the cell. `ls_len` is the
    leaf's own (1 or d) and only selects the output layout."""
    var n = Int(n_in)
    var d = Int(d_in)
    var ls_len = Int(ls_len_in)
    var form = Int(form_in)
    var cells = n * n
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= cells:
        return
    var i = t // n
    var j = t - i * n
    var k = ftz(kval.unsafe_load(t))
    var d2 = gp_scaled_sqdist(xs, xs, xs, i, j, d, 0)
    if ls_len == 1:
        g.unsafe_store(t, gp_ls_gradient_value(form, d2, d2, k, sqrt3, sqrt5))
        return
    for f in range(d):
        var xv = ftz(xs.unsafe_load(i * d + f))
        var yv = ftz(xs.unsafe_load(j * d + f))
        var diff = ftz(xv - yv)
        var dd = ftz(identical_mul(diff, diff))
        g.unsafe_store(f * cells + t, gp_ls_gradient_value(form, dd, d2, k, sqrt3, sqrt5))


# ---------------------------------------------------------------------------
# lane w737: the gradients of the table leaves, the general Matern and the
# exponentiation; the cells are gaussian_process/gp_leaf_cells.mojo's, which
# the host column calls too.
# ---------------------------------------------------------------------------


def gp_leaf_grad_kernel[CODE: Int](
    g: MutPointer[Float32, MutAnyOrigin],
    kval: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    first: Int32,
    count: Int32,
    degree: Int32,
    degree_f: Float32,
    whole: Int32,
    odd: Int32,
    less_degree: Int32,
    less_f: Float32,
):
    """The free hyperparameters' gradients of a table leaf over `K(X, X)`:
    `count` matrices from the leaf's hyperparameter `first`."""
    var n = Int(n_in)
    var cells = n * n
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= cells:
        return
    var i = t // n
    var j = t - i * n
    # a degree less one is whole when the degree is, and odd when it is even
    var power = GPPower(Int(degree), degree_f, whole != 0, odd != 0)
    var less = GPPower(Int(less_degree), less_f, whole != 0, whole != 0 and odd == 0)
    var pair = gp_leaf_grad_cell[CODE](
        x, i, x, j, Int(d_in), gp_leaf_words[CODE](table), power, less, ftz(kval.unsafe_load(t))
    )
    for q in range(Int(count)):  # at most the leaf's two hyperparameters
        g.unsafe_store(q * cells + t, pair[Int(first) + q])


def gp_leaf_grad_launch(
    ctx: DeviceContext,
    g: MutPointer[Float32, MutAnyOrigin],
    kval: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    n: Int,
    d: Int,
    spec: GPKernelSpec,
    t: Int,
    flag: Int,
    elem_tpb: Int,
) raises -> Int:
    """`gp_leaf_grad_kernel` of node `t` with the free flag `flag`
    (gp_grad_items.mojo A NODE'S FREE FLAG), its value matrix at `kval`.
    Returns the matrices written. ASYNCHRONOUS."""
    var kind = Int(spec.kinds[t])
    var power = gp_power_of(spec.length_scales[Int(spec.ls_off[t]) + 2] if kind == GP_K_PAIRWISE else Float32(0.0))
    var less = gp_power_of(power.value - Float32(1.0))
    var code = gp_leaf_code(kind, spec.params[t], power)
    var count = gp_free_entries(kind, Int(spec.ls_len[t]), flag)
    comptime for c in range(GP_LEAF_COUNT):
        if code == c:
            ctx.enqueue_function[gp_leaf_grad_kernel[c]](
                g, kval, x, table, Int32(n), Int32(d), Int32(gp_free_first(flag)), Int32(count),
                Int32(power.degree), power.value, Int32(1) if power.whole else Int32(0),
                Int32(1) if power.odd else Int32(0), Int32(less.degree), less.value,
                grid_dim=((n * n + elem_tpb - 1) // elem_tpb, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
            return count
    raise Error("gp_kernel_matrix_grad: node " + String(t) + " has no leaf code " + String(code))


def gp_matern_nu_grad_kernel(
    out_k: MutPointer[Float32, MutAnyOrigin],
    g: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    ls_len_in: Int32,
    scaled: Int32,
    nu: Float32,
    steps: Int32,
    root: Float32,
    lead: Float32,
    mu: Float32,
    g1: Float32,
    g2: Float32,
    gamma_plus: Float32,
    gamma_minus: Float32,
):
    """A general-nu Matern leaf's value and its length-scale gradients from
    ONE evaluation of the Bessel pair. `scaled` 1: `x` already holds X /
    length_scale (`gp_prescale_kernel`)."""
    var n = Int(n_in)
    var d = Int(d_in)
    var ls_len = Int(ls_len_in)
    var cells = n * n
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= cells:
        return
    var i = t // n
    var j = t - i * n
    var d2 = gp_scaled_sqdist(x, x, ls, i, j, d, 0 if scaled != 0 else ls_len)
    var words = GPMaternNu(nu, Int(steps), root, lead, BesselKOrder(mu, g1, g2, gamma_plus, gamma_minus))
    var pair = gp_matern_nu_cell(d2, words)
    out_k.unsafe_store(t, pair[0])
    if ls_len == 1:
        g.unsafe_store(t, pair[1])
        return
    for f in range(d):
        var xv = ftz(x.unsafe_load(i * d + f))
        var yv = ftz(x.unsafe_load(j * d + f))
        if scaled == 0:
            var lv = ftz(ls.unsafe_load(f))
            xv = ftz(identical_div(xv, lv))
            yv = ftz(identical_div(yv, lv))
        var diff = ftz(xv - yv)
        g.unsafe_store(f * cells + t, gp_matern_nu_grad(ftz(identical_mul(diff, diff)), d2, pair[1]))


def gp_matern_nu_grad_launch(
    ctx: DeviceContext,
    dst: MutPointer[Float32, MutAnyOrigin],
    g: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    n: Int,
    d: Int,
    ls_len: Int32,
    scaled: Bool,
    nu: Float32,
    elem_tpb: Int,
) raises:
    """`gp_matern_nu_grad_kernel`. ASYNCHRONOUS."""
    var w = gp_matern_nu_words(nu)
    ctx.enqueue_function[gp_matern_nu_grad_kernel](
        dst, g, x, ls, Int32(n), Int32(d), ls_len, Int32(1) if scaled else Int32(0), w.nu, Int32(w.steps), w.root,
        w.lead, w.order.mu, w.order.g1, w.order.g2, w.order.gamma_plus, w.order.gamma_minus,
        grid_dim=((n * n + elem_tpb - 1) // elem_tpb, 1, 1), block_dim=(elem_tpb, 1, 1),
    )


def gp_pow_grad_kernel[REAL: Bool](
    g: MutPointer[Float32, MutAnyOrigin],
    kval: MutPointer[Float32, MutAnyOrigin],
    cells: Int32,
    exponent: Float32,
    degree: Int32,
    value: Float32,
    whole: Int32,
    odd: Int32,
):
    """One inner gradient of an exponentiation, in place, from the operand's
    value BEFORE it is raised (scikit-learn's `K_gradient *= exponent * K **
    (exponent - 1)`)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(cells):
        var less = GPPower(Int(degree), value, whole != 0, odd != 0)
        g.unsafe_store(t, gp_pow_grad_cell[REAL](g.unsafe_load(t), kval.unsafe_load(t), exponent, less))


def gp_pow_grad_launch(
    ctx: DeviceContext,
    mut dgrad: DeviceBuffer[DType.float32],
    kval: MutPointer[Float32, MutAnyOrigin],
    first: Int,
    count: Int,
    cells: Int,
    exponent: Float32,
    elem_tpb: Int,
) raises:
    """`gp_pow_grad_kernel` over the operand's `count` gradient matrices from
    the `first`-th of `dgrad`: one launch over all of them would read `kval`
    by a remainder per cell, so one launch a matrix. ASYNCHRONOUS."""
    var less = gp_power_of(exponent - Float32(1.0))
    var whole = Int32(1) if less.whole else Int32(0)
    var odd = Int32(1) if less.odd else Int32(0)
    var grid = (cells + elem_tpb - 1) // elem_tpb
    for q in range(count):  # driver-loop: over the operand's free hyperparameters (model structure)
        var gsub = dgrad.create_sub_buffer[DType.float32]((first + q) * cells, cells)
        if less.degree < 0:
            ctx.enqueue_function[gp_pow_grad_kernel[True]](
                gp_any(gsub), kval, Int32(cells), exponent, Int32(less.degree), less.value, whole, odd,
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
        else:
            ctx.enqueue_function[gp_pow_grad_kernel[False]](
                gp_any(gsub), kval, Int32(cells), exponent, Int32(less.degree), less.value, whole, odd,
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
        _ = gsub^


def gp_kernel_matrix_grad(
    ctx: DeviceContext,
    mut out: DeviceBuffer[DType.float32],
    x_input: DeviceBuffer[DType.float32],
    mut dls: DeviceBuffer[DType.float32],
    mut stack: DeviceBuffer[DType.float32],
    mut dgrad: DeviceBuffer[DType.float32],
    n: Int,
    d: Int,
    spec: GPKernelSpec,
    free: List[Int32],
    elem_tpb: Int = GP_ELEM_TPB,
) raises -> Int:
    """`out[n x n] = k(X, X)` (is_self, bit for bit `gp_kernel_matrix`'s
    value launches) and `dgrad[p * n * n + t]` the gradient of theta entry
    `p`. Returns the number of theta entries. ASYNCHRONOUS; the caller
    synchronizes and keeps every buffer alive."""
    # DEVIATION 2487: the self-kernel reads X through two views, one buffer.
    var x = x_input.create_sub_buffer[DType.float32](0, len(x_input))
    var x2 = x_input.create_sub_buffer[DType.float32](0, len(x_input))
    if n <= 0 or d <= 0:
        raise Error("gp_kernel_matrix_grad: n and d must be positive")
    # GP_IDN_GRAD_PRESCALE: the n x d scaled copy of X, rewritten per RBF /
    # Matern leaf (one float when the define is off, never read)
    var xs_floats = 1
    comptime if GP_IDN_GRAD_PRESCALE:
        xs_floats = n * d
    var xs_own = ctx.enqueue_create_buffer[DType.float32](xs_floats)
    var xs = xs_own.create_sub_buffer[DType.float32](0, xs_floats)
    var xs2 = xs_own.create_sub_buffer[DType.float32](0, xs_floats)
    if elem_tpb <= 0:
        raise Error("gp_kernel_matrix_grad: elem_tpb must be positive")
    gp_validate_kernel(spec, d)
    var n_free = gp_free_count(spec.kinds, spec.ls_len, free)
    var cells = n * n
    if len(out) < cells or len(stack) < gp_kernel_stack_floats(n, n):
        raise Error("gp_kernel_matrix_grad: the output or stack buffer is too small")
    if len(dgrad) < max(n_free * cells, 1):
        raise Error("gp_kernel_matrix_grad: the gradient buffer is too small")
    var grid = (cells + elem_tpb - 1) // elem_tpb
    var sqrt3 = gp_sqrt3()
    var sqrt5 = gp_sqrt5()

    var sp = 0
    var gi = 0
    var first = List[Int]()
    var count = List[Int]()
    for t in range(len(spec.kinds)):
        var kind = Int(spec.kinds[t])
        if kind == GP_K_SUM or kind == GP_K_PROD:
            var lhs = stack.create_sub_buffer[DType.float32]((sp - 2) * cells, cells)
            var rhs = stack.create_sub_buffer[DType.float32]((sp - 1) * cells, cells)
            var fb = first.pop()
            var cb = count.pop()
            var fa = first.pop()
            var ca = count.pop()
            if kind == GP_K_PROD:
                for q in range(ca):
                    var gsub = dgrad.create_sub_buffer[DType.float32]((fa + q) * cells, cells)
                    ctx.enqueue_function[gp_combine_kernel](
                        gsub.unsafe_ptr(), rhs.unsafe_ptr(), Int32(cells), Int32(1),
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                    _ = gsub^
                for q in range(cb):
                    var gsub = dgrad.create_sub_buffer[DType.float32]((fb + q) * cells, cells)
                    ctx.enqueue_function[gp_combine_kernel](
                        gsub.unsafe_ptr(), lhs.unsafe_ptr(), Int32(cells), Int32(1),
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                    _ = gsub^
            ctx.enqueue_function[gp_combine_kernel](
                lhs.unsafe_ptr(), rhs.unsafe_ptr(), Int32(cells),
                Int32(1) if kind == GP_K_PROD else Int32(0),
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
            _ = lhs^
            _ = rhs^
            first.append(fa)
            count.append(ca + cb)
            sp -= 1
            continue
        if kind == GP_K_POW:
            # the operand's gradients first: they read its value before it is raised
            var top = stack.create_sub_buffer[DType.float32]((sp - 1) * cells, cells)
            var last = len(count) - 1
            gp_pow_grad_launch(ctx, dgrad, gp_any(top), first[last], count[last], cells, spec.params[t], elem_tpb)
            gp_pow_launch(ctx, gp_any(top), cells, spec.params[t], elem_tpb)
            _ = top^
            continue

        var slot = stack.create_sub_buffer[DType.float32](sp * cells, cells)
        var is_free = Int(free[t]) != 0
        first.append(gi)
        if kind == GP_K_CONST:
            ctx.enqueue_function[gp_const_kernel](
                slot.unsafe_ptr(), Int32(cells), spec.params[t],
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
            if is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, cells)
                ctx.enqueue_function[gp_const_kernel](
                    gsub.unsafe_ptr(), Int32(cells), spec.params[t],
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                _ = gsub^
                gi += 1
                count.append(1)
            else:
                count.append(0)
        elif kind == GP_K_WHITE:
            ctx.enqueue_function[gp_white_kernel](
                slot.unsafe_ptr(), Int32(n), Int32(n), spec.params[t], Int32(1), Int32(0),
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
            if is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, cells)
                ctx.enqueue_function[gp_white_kernel](
                    gsub.unsafe_ptr(), Int32(n), Int32(n), spec.params[t], Int32(1), Int32(0),
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                _ = gsub^
                gi += 1
                count.append(1)
            else:
                count.append(0)
        elif kind < GP_K_SUM:
            var ln = Int(spec.ls_len[t])
            var lsview = dls.create_sub_buffer[DType.float32](Int(spec.ls_off[t]), ln)
            var form = GP_GRAD_RBF
            var ls_arg = spec.ls_len[t]
            var xa = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var xb = x2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            comptime if GP_IDN_GRAD_PRESCALE:
                # gp_optim.mojo's form: X / length_scale written once for
                # this leaf, the cells fold the stored quotients
                ctx.enqueue_function[gp_prescale_kernel](
                    xs.unsafe_ptr(), x.unsafe_ptr(), lsview.unsafe_ptr(),
                    Int32(n), Int32(d), spec.ls_len[t],
                    grid_dim=((n * d + elem_tpb - 1) // elem_tpb, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                ls_arg = Int32(0)
                xa = xs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                xb = xs2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            if kind == GP_K_RBF:
                ctx.enqueue_function[gp_rbf_kernel](
                    slot.unsafe_ptr(), xa, xb, lsview.unsafe_ptr(),
                    Int32(n), Int32(n), Int32(d), ls_arg,
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
            else:
                var nu_sel = gp_matern_nu_selector(spec.params[t])
                form = GP_GRAD_MATERN05 + nu_sel
                if nu_sel != GP_NU_GENERAL:
                    ctx.enqueue_function[gp_matern_kernel](
                        slot.unsafe_ptr(), xa, xb, lsview.unsafe_ptr(),
                        Int32(n), Int32(n), Int32(d), ls_arg, Int32(nu_sel), sqrt3, sqrt5,
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                elif not is_free:
                    gp_matern_nu_launch(ctx, gp_any(slot), xa, xb, gp_any(lsview), n, n, d, ls_arg, spec.params[t],
                                        elem_tpb)
            if is_free and form == GP_GRAD_MATERN05 + GP_NU_GENERAL:
                # the value and the gradients from one Bessel pair a cell
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, ln * cells)
                gp_matern_nu_grad_launch(ctx, gp_any(slot), gp_any(gsub), xa, gp_any(lsview), n, d, spec.ls_len[t],
                                         Int(ls_arg) == 0, spec.params[t], elem_tpb)
                _ = gsub^
                gi += ln
                count.append(ln)
            elif is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, ln * cells)
                comptime if GP_IDN_GRAD_PRESCALE:
                    ctx.enqueue_function[gp_ls_grad_pre_kernel](
                        gsub.unsafe_ptr(), slot.unsafe_ptr(), xs.unsafe_ptr(),
                        Int32(n), Int32(d), Int32(ln), Int32(form), sqrt3, sqrt5,
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                else:
                    ctx.enqueue_function[gp_ls_grad_kernel](
                        gsub.unsafe_ptr(), slot.unsafe_ptr(), x.unsafe_ptr(), lsview.unsafe_ptr(),
                        Int32(n), Int32(d), Int32(ln), Int32(form), sqrt3, sqrt5,
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                _ = gsub^
                gi += ln
                count.append(ln)
            else:
                count.append(0)
            _ = lsview^
        elif gp_leaf_is_table(kind):
            # lane w737: the raw rows, the hyperparameters from the node's table entries
            var table = dls.create_sub_buffer[DType.float32](Int(spec.ls_off[t]), Int(spec.ls_len[t]))
            gp_leaf_launch(ctx, gp_any(slot), gp_any(x), gp_any(x2), gp_any(table), n, n, d, spec, t, elem_tpb)
            var made = 0
            if is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, len(dgrad) - gi * cells)
                made = gp_leaf_grad_launch(ctx, gp_any(gsub), gp_any(slot), gp_any(x), gp_any(table), n, d, spec, t,
                                           Int(free[t]), elem_tpb)
                _ = gsub^
            gi += made
            count.append(made)
            _ = table^
        else:
            # lane chem-graph-4: GP_K_TANIMOTO / GP_K_MINMAX (`gp_kernel_matrix`'s
            # launch); d K / d log(variance) = K, a copy of the leaf
            ctx.enqueue_function[gp_fp_kernel](
                slot.unsafe_ptr(), x.unsafe_ptr(), x2.unsafe_ptr(),
                Int32(n), Int32(n), Int32(d),
                Int32(1) if kind == GP_K_MINMAX else Int32(0), spec.params[t],
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
            if is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, cells)
                ctx.enqueue_function[gp_copy_kernel](
                    gsub.unsafe_ptr(), slot.unsafe_ptr(), Int32(cells),
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                _ = gsub^
                gi += 1
                count.append(1)
            else:
                count.append(0)
        _ = slot^
        sp += 1

    var root = stack.create_sub_buffer[DType.float32](0, cells)
    ctx.enqueue_function[gp_copy_kernel](
        out.unsafe_ptr(), root.unsafe_ptr(), Int32(cells),
        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
    )
    _ = root^
    comptime if GP_IDN_GRAD_PRESCALE:
        # the scaled copy is this function's own: wait before it is freed
        ctx.synchronize()
    _ = xs^
    _ = xs2^
    _ = xs_own^
    return n_free
