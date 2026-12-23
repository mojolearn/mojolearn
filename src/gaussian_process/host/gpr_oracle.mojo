# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""Profile `mojolearn.identical.gp.fp32.v1` on the HOST: exact dense
Gaussian process regression, fit and predict, with no device (workstream
E, the gp host lane, 2026-09-14).

WHAT THIS IS. `gaussian_process/estimator.mojo::gpr_fit_host` and
`gpr_predict_host` launch the kernels of `gaussian_process/checks/
kernels.mojo`, factor through `cholesky/estimator.mojo` and take the
posterior mean from `gemm/checks/gemm_identical.mojo::identical_gemm_into`.
This file is a SECOND spelling of that path, in the device's order, so the
`gp` CPU host binding (`bindings/_mojolearn_gp_host.mojo`) can serve
`GaussianProcessRegressor` on a CPU-only install. It imports only the
`checks/numerics.mojo` seams, `cholesky/host/chol_oracle.mojo` (the
Cholesky profile restated on the host) and `gemm/host/gemm_oracle.mojo`
(the gemm profile's normative answer, GPU-free host code already shipped).
`kernels.mojo` is not imported because it imports `std.gpu` and
`max.gpu.host`; its host-side constructors and validators are restated here
under the same refusal sentences.

THE FIT HERE IS THE ONE-SHOT FIT: one kernel matrix, one ridge, one
factorization, one solve and three scalars, at the kernel it is handed
(`gpr_fit_host`'s own contract; `optimizer` and `n_restarts_optimizer` are
not arguments of this entry). Kernel hyperparameter optimization (2026-09-15)
is `gaussian_process/host/gpr_grad_oracle.mojo` -- the likelihood and its
gradient at a candidate kernel, the verifier of
`estimator.mojo::gpr_lml_grad_host` -- driven by
`python/mojolearn/_gp_optimizer.py` (DEVIATIONS 2880 and 2881), which runs
the same state machine on every column.

THE STAGES, EACH WITH THE DEVICE LINE IT MIRRORS

    validation          estimator.mojo:613-617, in that order:
                        gp_validate_data, gp_validate_targets,
                        gp_validate_kernel, gp_validate_alpha
    K = k(X, X)         kernels.mojo:1069-1305 (gp_kernel_matrix, the
                        postfix walk) over kernels.mojo:737-958 (the scaled
                        distance with l2_unexp_core, the const, white, RBF,
                        Matern and combine kernels), is_self True
    the ridge, L        estimator.mojo:714 -> chol_oracle.mojo
                        (potrf.mojo:618-1182), alpha IS the jitter
    dual = K^-1 y       estimator.mojo:722 -> chol_host_solve (trsm.mojo)
    logdet              estimator.mojo:764-788 -> the factor's logdet
                        (potrf.mojo:780-818), never recomputed
    y^T dual            estimator.mojo:791-821, i ascending
    lml                 estimator.mojo:824-855, t1 + t2 then + t3
    info != 0           estimator.mojo:730-732: the partial factor, a zero
                        dual and zero scalars
    kss                 kernels.mojo:691-729 (gp_kernel_diag)
    K_* = k(Xtr, X*)    estimator.mojo:1010-1026, is_self False, stored
                        n_train x n_star (DEVIATION 1758)
    mean                estimator.mojo:1040-1042, identical_gemm_into at
                        OP_TN -> gemm_oracle (m = n_star, n = 1,
                        k = n_train)
    V = L^-1 K_*        estimator.mojo:1053-1062 (trsm_lower in place)
    var, std, clamp     kernels.mojo:961-1034 (gp_variance_kernel)

THE SABOTAGE (-D MOJOLEARN_HOST_SABOTAGE=1, the routed set's negative
control). The scaled squared distance walks the feature axis DESCENDING
(`GPR_ORACLE_HOST_SABOTAGE`), so every off-diagonal kernel cell of every
fit and every cross-covariance cell of every predict moves; the diagonal
stays exactly 1 (a chain of exact zeros in any order). The Cholesky
trailing update and the posterior mean move as well through
`gemm_oracle`'s own descending leaf.
"""

from gaussian_process.gpc_items import gpr_ydot_host
from gaussian_process.host.gpr_targets_host import gpr_host_targets_ydots
from gaussian_process.gp_var_seg import GP_IDN_VAR_SEG, gp_var_seg_sumsq_host
from std.memory import bitcast
from std.sys.compile import is_defined

from core.host_parallel import host_parallelize
from gaussian_process.gp_fp_items import gp_fp_value, gp_combine_cell, gp_white_cell
from gaussian_process.gp_stationary_cells import gp_matern_cell, gp_rbf_cell
from gaussian_process.gp_leaf_cells import (
    GP_K_DOT, GP_K_EXPSINE, GP_K_LAST, GP_K_PAIRWISE, GP_K_POW, GP_K_RATQUAD, gp_exponent_check, gp_leaf_is_table,
    gp_leaf_table_check, gp_leaf_table_words, gp_matern_nu_is_rbf, gp_pow_cell, gp_power_of,
)
from gaussian_process.host.gp_leaf_rows import gp_host_leaf_rows, gp_host_matern_nu_rows, gp_host_pow

from checks.numerics import (
    ftz,
    identical_div,
    identical_exp,
    identical_mul,
    identical_mul_add,
    identical_mul_add_simd,
    identical_sqrt,
)
from core.host_simd_identical import ftz_v
from core.host_predict_threads import (
    HostF32Ptr,
    host_list_ptr,
    host_predict_chunk,
    host_predict_task_count,
)
from cholesky.host.chol_oracle import (
    chol_host_hex32_bits,
    chol_host_potrf,
    chol_host_solve,
    chol_host_trsm_lower,
)
from gemm.host.identical_gemm import OP_TN, gemm_oracle
from gemm.host_gemm_simd import host_gemm_identical

#: THE NEGATIVE CONTROL. See this file's header.
comptime GPR_ORACLE_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()

# `kernels.mojo`'s node kinds, mirrored in `_gp_impl.py`.
comptime GPR_K_CONST = 0
comptime GPR_K_WHITE = 1
comptime GPR_K_RBF = 2
comptime GPR_K_MATERN = 3
comptime GPR_K_SUM = 4
comptime GPR_K_PROD = 5
# lane chem-graph-4: `kernels.mojo`'s GP_K_TANIMOTO / GP_K_MINMAX.
comptime GPR_K_TANIMOTO = 6
comptime GPR_K_MINMAX = 7
# (lane w737: the kinds after them are gaussian_process/gp_leaf_cells.mojo's GP_K_*, one definition for both columns)
comptime GPR_K_KIND_COUNT = GP_K_LAST + 1

#: `kernels.mojo::GP_MAX_NODES` and `GP_MAX_STACK` (DEVIATION 1756).
comptime GPR_MAX_NODES = 16
comptime GPR_MAX_STACK = 4

#: `kernels.mojo`'s pinned constants, by their bits (DEVIATION 1767).
comptime GPR_SQRT3_BITS: UInt32 = 0x3FDDB3D7
comptime GPR_SQRT5_BITS: UInt32 = 0x400F1BBD
comptime GPR_LOG_2PI_BITS: UInt32 = 0x3FEB3F8E
comptime GPR_NU_0_5_BITS: UInt32 = 0x3F000000
comptime GPR_NU_1_5_BITS: UInt32 = 0x3FC00000
comptime GPR_NU_2_5_BITS: UInt32 = 0x40200000


# ===========================================================================
# THE KERNEL EXPRESSION (kernels.mojo:218-729, host code on both paths)
# ===========================================================================


@fieldwise_init
struct GPHostKernelSpec(Copyable, Movable):
    """`kernels.mojo::GPKernelSpec`, field for field."""

    var kinds: List[Int32]
    var params: List[Float32]
    var ls_off: List[Int32]
    var ls_len: List[Int32]
    var length_scales: List[Float32]


def _leaf(kind: Int, param: Float32, ls: List[Float32]) -> GPHostKernelSpec:
    var kinds = List[Int32]()
    kinds.append(Int32(kind))
    var params = List[Float32]()
    params.append(param)
    var off = List[Int32]()
    off.append(Int32(0))
    var ln = List[Int32]()
    ln.append(Int32(len(ls)))
    return GPHostKernelSpec(kinds^, params^, off^, ln^, ls.copy())


def gpr_host_kernel_const(constant_value: Float32) raises -> GPHostKernelSpec:
    """`kernels.mojo::gp_kernel_const`."""
    if constant_value != constant_value:
        raise Error(
            "gp_kernel_const: constant_value is NaN; pass a number"
        )
    if constant_value < Float32(0.0):
        raise Error(
            "gp_kernel_const: constant_value must be non-negative, got bits"
            " 0x"
            + chol_host_hex32_bits(constant_value)
            + ". A negative constant kernel is not positive semi-definite,"
            " so the factorization would refuse at a pivot several stages"
            " downstream of the actual mistake"
        )
    return _leaf(GPR_K_CONST, constant_value, List[Float32]())


def gpr_host_kernel_white(noise_level: Float32) raises -> GPHostKernelSpec:
    """`kernels.mojo::gp_kernel_white`."""
    if noise_level != noise_level:
        raise Error(
            "gp_kernel_white: noise_level is NaN; pass a number"
        )
    if noise_level < Float32(0.0):
        raise Error(
            "gp_kernel_white: noise_level must be non-negative, got bits 0x"
            + chol_host_hex32_bits(noise_level)
        )
    return _leaf(GPR_K_WHITE, noise_level, List[Float32]())


def _validate_variance(variance: Float32, what: String) raises:
    """`kernels.mojo::_validate_variance` (lane chem-graph-4)."""
    if variance != variance:
        raise Error(what + ": variance is NaN; pass a number")
    if variance < Float32(0.0):
        raise Error(
            what
            + ": variance must be non-negative, got bits 0x"
            + chol_host_hex32_bits(variance)
            + ". A negative variance makes the kernel matrix negative"
            " definite, so the factorization would refuse at a pivot"
            " downstream of the actual mistake"
        )


def gpr_host_kernel_tanimoto(variance: Float32) raises -> GPHostKernelSpec:
    """`kernels.mojo::gp_kernel_tanimoto`."""
    _validate_variance(variance, String("gp_kernel_tanimoto"))
    return _leaf(GPR_K_TANIMOTO, variance, List[Float32]())


def gpr_host_kernel_minmax(variance: Float32) raises -> GPHostKernelSpec:
    """`kernels.mojo::gp_kernel_minmax`."""
    _validate_variance(variance, String("gp_kernel_minmax"))
    return _leaf(GPR_K_MINMAX, variance, List[Float32]())


def _validate_length_scale(ls: List[Float32], what: String) raises:
    """`kernels.mojo::_validate_length_scale`."""
    if len(ls) < 1:
        raise Error(
            what
            + ": length_scale must have at least one entry (one for an"
            " isotropic kernel, n_features for ARD)"
        )
    for i in range(len(ls)):
        var v = ls[i]
        if v != v:
            raise Error(
                what
                + ": length_scale["
                + String(i)
                + "] is NaN; pass a number"
            )
        if not (v > Float32(0.0)):
            raise Error(
                what
                + ": length_scale["
                + String(i)
                + "] must be strictly positive, got bits 0x"
                + chol_host_hex32_bits(v)
                + ". A zero or negative length scale divides every"
                " coordinate by it, and sklearn's own"
                " length_scale_bounds refuse the same range"
            )
        if v > Float32(3.4028234663852886e38):
            raise Error(
                what
                + ": length_scale["
                + String(i)
                + "] is infinite; refused by name"
            )


def gpr_host_kernel_rbf(length_scale: List[Float32]) raises -> GPHostKernelSpec:
    """`kernels.mojo::gp_kernel_rbf`."""
    _validate_length_scale(length_scale, String("gp_kernel_rbf"))
    return _leaf(GPR_K_RBF, Float32(0.0), length_scale)


def gpr_host_kernel_matern(
    length_scale: List[Float32], nu: Float32
) raises -> GPHostKernelSpec:
    """`kernels.mojo::gp_kernel_matern`: an infinite nu is the RBF's node."""
    _validate_length_scale(length_scale, String("gp_kernel_matern"))
    if gp_matern_nu_is_rbf(nu):
        return _leaf(GPR_K_RBF, Float32(0.0), length_scale)
    return _leaf(GPR_K_MATERN, nu, length_scale)


def gpr_host_kernel_table_leaf(kind: Int, param: Float32, table: List[Float32]) raises -> GPHostKernelSpec:
    """`kernels.mojo::gp_kernel_table_leaf`."""
    gp_leaf_table_check(kind, param, table)
    return _leaf(kind, param, table)


def gpr_host_kernel_pow(var spec: GPHostKernelSpec, exponent: Float32) raises -> GPHostKernelSpec:
    """`kernels.mojo::gp_kernel_pow`."""
    gp_exponent_check(exponent)
    if len(spec.kinds) + 1 > GPR_MAX_NODES:
        raise Error("gp_kernel: the composed expression has " + String(len(spec.kinds) + 1)
                    + " postfix nodes and GP_MAX_NODES is " + String(GPR_MAX_NODES)
                    + ". Use a kernel expression with fewer terms")
    spec.kinds.append(Int32(GP_K_POW))
    spec.params.append(exponent)
    spec.ls_off.append(Int32(0))
    spec.ls_len.append(Int32(0))
    return spec^


def _combine(
    a: GPHostKernelSpec, b: GPHostKernelSpec, op: Int
) raises -> GPHostKernelSpec:
    """`kernels.mojo::_combine`: a's nodes, b's nodes with their offsets
    shifted past a's table, then the operator."""
    var kinds = List[Int32]()
    var params = List[Float32]()
    var off = List[Int32]()
    var ln = List[Int32]()
    var ls = List[Float32]()
    for i in range(len(a.length_scales)):
        ls.append(a.length_scales[i])
    var shift = len(a.length_scales)
    for t in range(len(a.kinds)):
        kinds.append(a.kinds[t])
        params.append(a.params[t])
        off.append(a.ls_off[t])
        ln.append(a.ls_len[t])
    for i in range(len(b.length_scales)):
        ls.append(b.length_scales[i])
    for t in range(len(b.kinds)):
        kinds.append(b.kinds[t])
        params.append(b.params[t])
        off.append(b.ls_off[t] + Int32(shift))
        ln.append(b.ls_len[t])
    kinds.append(Int32(op))
    params.append(Float32(0.0))
    off.append(Int32(0))
    ln.append(Int32(0))
    if len(kinds) > GPR_MAX_NODES:
        raise Error(
            "gp_kernel: the composed expression has "
            + String(len(kinds))
            + " postfix nodes and GP_MAX_NODES is "
            + String(GPR_MAX_NODES)
            + ". That is a pinned CAPACITY, not a numerical parameter (no"
            " bit depends on it), and it is refused rather than grown"
            " silently because the device operand stack is allocated from"
            " it. Use a kernel expression with fewer terms."
        )
    return GPHostKernelSpec(kinds^, params^, off^, ln^, ls^)


def gpr_host_kernel_sum(
    a: GPHostKernelSpec, b: GPHostKernelSpec
) raises -> GPHostKernelSpec:
    return _combine(a, b, GPR_K_SUM)


def gpr_host_kernel_prod(
    a: GPHostKernelSpec, b: GPHostKernelSpec
) raises -> GPHostKernelSpec:
    return _combine(a, b, GPR_K_PROD)


def gpr_host_kernel_stack_depth(spec: GPHostKernelSpec) raises -> Int:
    """`kernels.mojo::gp_kernel_stack_depth`."""
    if len(spec.kinds) < 1:
        raise Error("gp_kernel: the expression has no nodes")
    if len(spec.kinds) > GPR_MAX_NODES:
        raise Error(
            "gp_kernel: the expression has "
            + String(len(spec.kinds))
            + " nodes and GP_MAX_NODES is "
            + String(GPR_MAX_NODES)
        )
    var sp = 0
    var peak = 0
    for t in range(len(spec.kinds)):
        var k = Int(spec.kinds[t])
        if k == GPR_K_SUM or k == GPR_K_PROD:
            if sp < 2:
                raise Error(
                    "gp_kernel: the postfix node at index "
                    + String(t)
                    + " is an operator with "
                    + String(sp)
                    + " operand(s) on the stack. The expression is"
                    " ill-formed"
                )
            sp -= 1
        elif k >= 0 and k < GPR_K_SUM:
            sp += 1
            if sp > peak:
                peak = sp
        elif k == GPR_K_TANIMOTO or k == GPR_K_MINMAX or gp_leaf_is_table(k):
            sp += 1
            if sp > peak:
                peak = sp
        elif k == GP_K_POW:
            if sp < 1:
                raise Error(
                    "gp_kernel: the postfix node at index "
                    + String(t)
                    + " is an exponentiation with no operand on the stack."
                    " The expression is ill-formed"
                )
        else:
            raise Error(
                "gp_kernel: the postfix node at index "
                + String(t)
                + " has kind "
                + String(k)
                + ", which is not one of the "
                + String(GPR_K_KIND_COUNT)
                + " GP_K_* values"
            )
    if sp != 1:
        raise Error(
            "gp_kernel: the postfix expression leaves "
            + String(sp)
            + " matrices on the stack; a well-formed one leaves exactly 1"
        )
    if peak > GPR_MAX_STACK:
        raise Error(
            "gp_kernel: the expression needs an operand stack "
            + String(peak)
            + " deep and GP_MAX_STACK is "
            + String(GPR_MAX_STACK)
            + ". That is a pinned capacity, refused rather than grown"
            " silently; use a kernel expression with fewer nested terms."
        )
    return peak


def gpr_host_validate_kernel(spec: GPHostKernelSpec, n_features: Int) raises:
    """`kernels.mojo::gp_validate_kernel`."""
    _ = gpr_host_kernel_stack_depth(spec)
    if n_features < 1:
        raise Error(
            "gp_validate_kernel: n_features must be positive, got "
            + String(n_features)
        )
    for t in range(len(spec.kinds)):
        var k = Int(spec.kinds[t])
        var table = gp_leaf_is_table(k)
        if k != GPR_K_RBF and k != GPR_K_MATERN and not table:
            continue
        var ln = Int(spec.ls_len[t])
        var off = Int(spec.ls_off[t])
        if table:
            if ln != gp_leaf_table_words(k):
                raise Error("gp_validate_kernel: node " + String(t) + " of kind " + String(k) + " holds " + String(ln)
                            + " values, " + String(gp_leaf_table_words(k)) + " are needed")
        elif ln != 1 and ln != n_features:
            raise Error(
                "Gaussian process kernel: node "
                + String(t)
                + " has a length scale of "
                + String(ln)
                + " entries; pass 1 (isotropic) or n_features="
                + String(n_features)
                + " (one per feature), as scikit-learn requires"
            )
        if off < 0 or off + ln > len(spec.length_scales):
            raise Error(
                "gp_validate_kernel: node "
                + String(t)
                + " addresses length scales ["
                + String(off)
                + ", "
                + String(off + ln)
                + ") of a table holding "
                + String(len(spec.length_scales))
            )


def gpr_host_kernel_diag(spec: GPHostKernelSpec) raises -> Float32:
    """`kernels.mojo::gp_kernel_diag` (DEVIATION 1770): one scalar, the
    postfix fold of the leaves' diagonals through `ftz` and
    `identical_mul`; 0 where the diagonal varies with the row
    (`gpr_host_kernel_diag_rows`)."""
    _ = gpr_host_kernel_stack_depth(spec)
    if gpr_host_kernel_diag_varies(spec):
        return Float32(0.0)
    var stack = List[Float32]()
    for t in range(len(spec.kinds)):
        var k = Int(spec.kinds[t])
        if k == GP_K_POW:
            var power = gp_power_of(spec.params[t])
            var at = len(stack) - 1
            stack[at] = gp_pow_cell[True](stack[at], power) if power.degree < 0 else gp_pow_cell[False](stack[at], power)
        elif k != GPR_K_SUM and k != GPR_K_PROD:
            stack.append(_leaf_diag(k, spec.params[t]))
        else:
            var b = stack[len(stack) - 1]
            var a = stack[len(stack) - 2]
            _ = stack.pop()
            _ = stack.pop()
            if k == GPR_K_PROD:
                stack.append(ftz(identical_mul(a, b)))
            else:
                stack.append(ftz(a + b))
    return stack[0]


def gpr_host_kernel_diag_varies(spec: GPHostKernelSpec) -> Bool:
    """`kernels.mojo::gp_kernel_diag_varies`."""
    for t in range(len(spec.kinds)):  # driver-loop: over the kernel's postfix nodes (model structure)
        var k = Int(spec.kinds[t])
        if k == GP_K_DOT or k == GP_K_PAIRWISE:
            return True
    return False


def _leaf_diag(kind: Int, param: Float32) -> Float32:
    """`kernels.mojo::gp_leaf_diag_constant`."""
    if kind == GPR_K_RBF or kind == GPR_K_MATERN or kind == GP_K_RATQUAD or kind == GP_K_EXPSINE:
        return Float32(1.0)
    return ftz(param)


def _any_ptr(x: List[Float32]) -> MutPointer[Float32, MutAnyOrigin]:
    """`host_list_ptr` in the shared cells' pointer type; its rule on lifetimes."""
    return host_list_ptr(x).unsafe_origin_cast[MutAnyOrigin]()


def gpr_host_kernel_diag_rows(x: List[Float32], rows: Int, d: Int, spec: GPHostKernelSpec) raises -> List[Float32]:
    """`kernel.diag(X)`, one value a row: gaussian_process/gp_diag.mojo
    `gp_kernel_diag_rows` on the host, the postfix walk over vectors."""
    gpr_host_validate_kernel(spec, d)
    var stack = List[List[Float32]]()
    for t in range(len(spec.kinds)):  # driver-loop: over the kernel's postfix nodes (model structure)
        var kind = Int(spec.kinds[t])
        if kind == GPR_K_SUM or kind == GPR_K_PROD:
            var rhs = stack.pop()
            var lhs = stack.pop()
            for i in range(rows):
                lhs[i] = gp_combine_cell(lhs[i], rhs[i], kind == GPR_K_PROD)
            stack.append(lhs^)
            continue
        if kind == GP_K_POW:
            var top = stack.pop()
            gp_host_pow(_any_ptr(top), rows, 1, spec.params[t])
            stack.append(top^)
            continue
        if kind == GP_K_DOT or kind == GP_K_PAIRWISE:
            var slot = List[Float32](length=rows, fill=Float32(0.0))
            gp_host_leaf_rows[True](_any_ptr(slot), _any_ptr(x), rows, _any_ptr(x), rows, d, kind, spec.params[t],
                                    _any_ptr(spec.length_scales) + Int(spec.ls_off[t]))
            stack.append(slot^)
        else:
            stack.append(List[Float32](length=rows, fill=_leaf_diag(kind, spec.params[t])))
    return stack.pop()


def _matern_selector(nu: Float32) -> Int:
    """`kernels.mojo::gp_matern_nu_selector`: 3 for a nu without a closed form."""
    var b = bitcast[DType.uint32](nu)
    if b == GPR_NU_0_5_BITS:
        return 0
    if b == GPR_NU_1_5_BITS:
        return 1
    if b == GPR_NU_2_5_BITS:
        return 2
    return 3


# ===========================================================================
# THE KERNEL MATRIX (kernels.mojo:737-958 and 1069-1305)
# ===========================================================================


def _scaled_sqdist(
    x: List[Float32],
    y: List[Float32],
    table: List[Float32],
    ls_off: Int,
    ls_len: Int,
    i: Int,
    j: Int,
    d: Int,
) -> Float32:
    """`kernels.mojo::gp_scaled_sqdist`: per feature, both coordinates
    divided by the length scale through `identical_div`, then
    `l2_unexp_core` (`diff = ftz(xv - yv); ftz(fma(diff, diff, acc))`,
    neighbors/impl/distance/detail/distance_ops.mojo:405-408), `f`
    ascending, seeded +0.0."""
    var acc = Float32(0.0)
    for q in range(d):
        var f = q
        comptime if GPR_ORACLE_HOST_SABOTAGE:
            # THE SABOTAGE ARM: the feature axis descending.
            f = d - 1 - q
        var li = f
        if ls_len == 1:
            li = 0
        var lv = ftz(table[ls_off + li])
        var xv = ftz(identical_div(ftz(x[i * d + f]), lv))
        var yv = ftz(identical_div(ftz(y[j * d + f]), lv))
        # ITS OWN STATEMENTS, NOT THE BODY'S CALL (audit w530-t3a, 2026-12-20): this file is the restated host
        # reference of the device path (kernels.mojo's scaled distance calls distance_cells.mojo `l2_unexp_core`);
        # a reference that called the body it checks would prove nothing, so the step is spelled here.
        var diff = ftz(xv - yv)
        acc = ftz(identical_mul_add(diff, diff, acc))
    return ftz(acc)


comptime GPR_W = 8
comptime GprV = SIMD[DType.float32, GPR_W]


def _gpr_scaled(
    x: List[Float32], rows: Int, d: Int, table: List[Float32], ls_off: Int,
    ls_len: Int,
) -> List[Float32]:
    """`_scaled_sqdist`'s per-coordinate operand, once per coordinate:
    `ftz(identical_div(ftz(x[r, f]), ftz(ls[f])))` (ls[0] when isotropic)."""
    var out = List[Float32](length=rows * d, fill=Float32(0.0))
    for f in range(d):
        var li = f
        if ls_len == 1:
            li = 0
        var lv = ftz(table[ls_off + li])
        for r in range(rows):
            out[r * d + f] = ftz(identical_div(ftz(x[r * d + f]), lv))
    return out^


@always_inline
def _gpr_sqdist_v(xs: HostF32Ptr, yb: HostF32Ptr, d: Int) -> GprV:
    """GPR_W cells of `_scaled_sqdist` from the pre-scaled operands: the
    `diff` chain `f` ascending (DESCENDING under the sabotage arm), then
    the output `ftz`."""
    var acc = GprV(0.0)
    for q in range(d):
        var f = q
        comptime if GPR_ORACLE_HOST_SABOTAGE:
            f = d - 1 - q
        # its own statements (audit w530-t3a: the restated reference stays independent of distance_cells.mojo)
        var diff = ftz_v[GPR_W](GprV(xs.unsafe_load(f)) - yb.unsafe_load[width=GPR_W](f * GPR_W))
        acc = ftz_v[GPR_W](identical_mul_add_simd[GPR_W](diff, diff, acc))
    return ftz_v[GPR_W](acc)


@always_inline
def _gpr_store(p: HostF32Ptr, at: Int, left: Int, v: GprV):
    if left >= GPR_W:
        p.unsafe_store[width=GPR_W](at, v)
    else:
        for l in range(left):
            p.unsafe_store(at + l, v[l])


def gpr_host_kernel_matrix(
    x: List[Float32],
    m: Int,
    y: List[Float32],
    n: Int,
    d: Int,
    spec: GPHostKernelSpec,
    is_self: Bool,
) raises -> List[Float32]:
    """`kernels.mojo::gp_kernel_matrix` on one device (MOJOLEARN_GP_DEVICE_COUNT
    unset; the row-sharded driver is par-gp's and is not served here):
    `out[m x n] = k(x[m x d], y[n x d])`, row-major, the postfix list walked
    once, a leaf pushing a matrix, an operator combining the top two into
    the deeper slot, the root copied bit for bit."""
    if m <= 0 or n <= 0 or d <= 0:
        raise Error(
            "gp_kernel_matrix: m, n and d must all be positive, got "
            + String(m)
            + ", "
            + String(n)
            + ", "
            + String(d)
        )
    gpr_host_validate_kernel(spec, d)
    var cells = m * n
    var sqrt3 = bitcast[DType.float32](GPR_SQRT3_BITS)
    var sqrt5 = bitcast[DType.float32](GPR_SQRT5_BITS)
    var stack = List[List[Float32]]()
    for t in range(len(spec.kinds)):
        var kind = Int(spec.kinds[t])
        if kind == GPR_K_SUM or kind == GPR_K_PROD:
            # the device combine kernel's body: into the LEFT (deeper) operand's slot.
            var rhs = stack.pop()
            var lhs = stack.pop()
            var is_prod = kind == GPR_K_PROD
            for c in range(cells):
                lhs[c] = gp_combine_cell(lhs[c], rhs[c], is_prod)
            stack.append(lhs^)
            _ = rhs^
            continue
        if kind == GP_K_POW:
            var top = stack.pop()
            gp_host_pow(_any_ptr(top), m, n, spec.params[t])
            stack.append(top^)
            continue
        # Allocate the complete slot before exposing its storage to worker
        # tasks.  Each task owns whole, contiguous output rows; the feature
        # fold and every transcendental within a cell remain in precisely
        # the serial order above.
        var slot = List[Float32](length=cells, fill=Float32(0.0))
        var slotp = host_list_ptr(slot)
        if kind == GPR_K_CONST:
            # the device constant kernel: one flushed value in every cell
            var v = ftz(spec.params[t])
            for c in range(cells):
                slotp.unsafe_store(c, v)
        elif kind == GPR_K_WHITE:
            # the device white kernel's body: the STRUCTURAL test (DEVIATION 1762),
            # global row start 0.
            var noise = spec.params[t]
            for i in range(m):
                for j in range(n):
                    slotp.unsafe_store(i * n + j, gp_white_cell(i, j, is_self, noise))
        elif gp_leaf_is_table(kind):
            # lane w737: the device table leaves' cells over the raw rows
            gp_host_leaf_rows(_any_ptr(slot), _any_ptr(x), m, _any_ptr(y), n, d, kind, spec.params[t],
                              _any_ptr(spec.length_scales) + Int(spec.ls_off[t]))
        elif kind == GPR_K_MATERN and _matern_selector(spec.params[t]) == 3:
            # the device's general-nu cell over the scaled rows
            var gx = _gpr_scaled(x, m, d, spec.length_scales, Int(spec.ls_off[t]), Int(spec.ls_len[t]))
            var gy = _gpr_scaled(y, n, d, spec.length_scales, Int(spec.ls_off[t]), Int(spec.ls_len[t]))
            gp_host_matern_nu_rows(_any_ptr(slot), _any_ptr(gx), m, _any_ptr(gy), n, d, spec.params[t])
            _ = len(gx)  # read through their addresses above
            _ = len(gy)
        elif kind < GPR_K_SUM:
            # RBF and MATERN (lane chem-graph-4: the one compare that sends the
            # fingerprint leaves past this branch)
            var off = Int(spec.ls_off[t])
            var ln = Int(spec.ls_len[t])
            var tasks = host_predict_task_count(m)
            var chunk = host_predict_chunk(m, tasks)
            # lane neighbors-cpu (2026-09-28): `_scaled_sqdist`'s operands
            # `ftz(identical_div(ftz(v), ftz(ls[f])))` are a pure function
            # of one coordinate and its length scale, so they are formed
            # ONCE per coordinate (the same division, the same bits)
            # instead of once per cell; y's are packed flushed and
            # feature-major, GPR_W columns per block, and GPR_W cells run
            # as the lanes of one register (the `diff` chain and the
            # epilogue lane-wise through gp_stationary_cells; `expf_v` is measured equal to
            # `portable_expf` on all 2^32 words; `identical_sqrt` per lane).
            var xs = _gpr_scaled(x, m, d, spec.length_scales, off, ln)
            var nbj = (n + GPR_W - 1) // GPR_W
            var ysp = List[Float32](length=nbj * d * GPR_W, fill=Float32(0.0))
            var ys = _gpr_scaled(y, n, d, spec.length_scales, off, ln)
            for j in range(n):
                for f in range(d):
                    ysp[((j // GPR_W) * d + f) * GPR_W + j % GPR_W] = ys[j * d + f]
            var xsp = host_list_ptr(xs)
            var yspp = host_list_ptr(ysp)
            if kind == GPR_K_RBF:
                # the device RBF kernel's epilogue (gp_rbf_cell), GPR_W cells a register
                def _rbf_rows(c: Int) {imm xsp, imm yspp, imm slotp, imm chunk, imm m, imm n, imm d, imm nbj}:
                    var lo = c * chunk
                    var hi = min(lo + chunk, m)
                    for i in range(lo, hi):
                        for jb in range(nbj):
                            var d2 = _gpr_sqdist_v(xsp + i * d, yspp + jb * d * GPR_W, d)
                            _gpr_store(slotp, i * n + jb * GPR_W, n - jb * GPR_W, gp_rbf_cell[GPR_W](d2))
                if tasks == 1:
                    _rbf_rows(0)
                else:
                    host_parallelize(_rbf_rows, tasks)
            else:
                # the device Matern kernel's epilogue (gp_matern_cell), the three closed forms in sklearn's order
                var nu_sel = _matern_selector(spec.params[t])
                def _matern_rows(c: Int) {imm xsp, imm yspp, imm slotp, imm chunk, imm m, imm n, imm d, imm nbj, imm nu_sel, imm sqrt3, imm sqrt5}:
                    var lo = c * chunk
                    var hi = min(lo + chunk, m)
                    for i in range(lo, hi):
                        for jb in range(nbj):
                            var d2 = _gpr_sqdist_v(xsp + i * d, yspp + jb * d * GPR_W, d)
                            var val = gp_matern_cell[GPR_W](d2, nu_sel, sqrt3, sqrt5)
                            _gpr_store(slotp, i * n + jb * GPR_W, n - jb * GPR_W, val)
                if tasks == 1:
                    _matern_rows(0)
                else:
                    host_parallelize(_matern_rows, tasks)
            _ = xs^
            _ = ys^
            _ = ysp^
        else:
            # lane chem-graph-4: GPR_K_TANIMOTO / GPR_K_MINMAX, the device fingerprint kernel's
            # cell (gaussian_process/gp_fp_items.mojo, the one spelling), whole
            # rows per task as the RBF above
            var minmax = kind == GPR_K_MINMAX
            var variance = spec.params[t]
            var xfp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x.unsafe_ptr()))
            var yfp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(y.unsafe_ptr()))
            var fp_tasks = host_predict_task_count(m)
            var fp_chunk = host_predict_chunk(m, fp_tasks)
            def _fp_rows(c: Int) {imm xfp, imm yfp, imm slotp, imm fp_chunk, imm m, imm n, imm d, imm minmax, imm variance}:
                var lo = c * fp_chunk
                var hi = min(lo + fp_chunk, m)
                for i in range(lo, hi):
                    for j in range(n):
                        slotp.unsafe_store(i * n + j, gp_fp_value(xfp, i, yfp, j, d, minmax, variance))
            if fp_tasks == 1:
                _fp_rows(0)
            else:
                host_parallelize(_fp_rows, fp_tasks)
        stack.append(slot^)
    # the device's final copy kernel: bit for bit, no ftz (no arithmetic).
    return stack.pop()


# ===========================================================================
# VALIDATION (estimator.mojo:248-407, host code on both paths)
# ===========================================================================


def gpr_host_validate_alpha(alpha: Float32) raises:
    """`estimator.mojo::gp_validate_alpha`."""
    if alpha != alpha:
        raise Error(
            "GaussianProcessRegressor: alpha is NaN; pass a finite non-negative number"
        )
    if alpha < Float32(0.0):
        raise Error(
            "GaussianProcessRegressor: alpha must be non-negative, got the"
            " float32 bits 0x" + chol_host_hex32_bits(alpha)
            + ". alpha is added to the diagonal of the kernel matrix; a"
            " negative one can make the matrix indefinite. Pass alpha >= 0"
        )
    if alpha > Float32(3.4028234663852886e38):
        raise Error("gpr_fit_host: alpha is +inf; refused by name")
    # (lane w695b) IDENTICAL takes any finite non-negative ridge here too, as the device column's `gp_validate_alpha`
    # and the Cholesky's `chol_host_validate_jitter` have since 2026-10-15 (the ridge is the caller's recorded alpha,
    # one flush-to-zero float32 add per diagonal entry, the same word on every vendor). This host copy had kept
    # DEVIATION 1637's two-value pin, so every C fit with scikit-learn's alpha other than 0 or 2^-20 was refused
    # (identity.judged.gpr and the six gp-*-kernel verify tests, alpha 1.0) and the member's tenfold ridge retries
    # (gp_member.mojo `_fit`) could never run their second step.


def gpr_host_validate_data(
    x: List[Float32], rows: Int, cols: Int, what: String
) raises:
    """`estimator.mojo::gp_validate_data`."""
    if rows <= 0:
        raise Error(
            "gpr: " + what + " must have at least one row, got "
            + String(rows)
        )
    if cols <= 0:
        raise Error(
            "gpr: " + what + " must have at least one feature, got "
            + String(cols)
        )
    if len(x) != rows * cols:
        raise Error(
            "gpr: "
            + what
            + " holds "
            + String(len(x))
            + " floats, "
            + String(rows)
            + " x "
            + String(cols)
            + " needs "
            + String(rows * cols)
        )
    for i in range(len(x)):
        var v = x[i]
        if v != v:
            raise Error(
                "gpr: "
                + what
                + " contains NaN at row "
                + String(i // cols)
                + ", feature "
                + String(i % cols)
                + "; remove or impute it first"
            )
        if v > Float32(3.4028234663852886e38) or v < Float32(
            -3.4028234663852886e38
        ):
            raise Error(
                "gpr: "
                + what
                + " contains infinity at row "
                + String(i // cols)
                + ", feature "
                + String(i % cols)
                + " (bits 0x"
                + chol_host_hex32_bits(v)
                + "); refused by name. An infinite coordinate reaches exp"
                " and returns a zero or a NaN rather than an error"
            )


def gpr_host_validate_targets(y: List[Float32], n_train: Int) raises:
    """`estimator.mojo::gp_validate_targets`."""
    if len(y) != n_train:
        raise Error(
            "gpr_fit_host: y holds "
            + String(len(y))
            + " values for "
            + String(n_train)
            + " training rows. Multi-output y is not implemented on this"
            " entry; fit one model per output column."
        )
    for i in range(len(y)):
        var v = y[i]
        if v != v:
            raise Error(
                "gpr_fit_host: y contains NaN at index "
                + String(i)
                + "; remove or impute it first"
            )
        if v > Float32(3.4028234663852886e38) or v < Float32(
            -3.4028234663852886e38
        ):
            raise Error(
                "gpr_fit_host: y contains infinity at index "
                + String(i)
                + "; remove or impute it first"
            )


# ===========================================================================
# FIT (estimator.mojo:573-748)
# ===========================================================================


@fieldwise_init
struct GPHostFit(Movable):
    """What `gpr_fit_binding` writes back: `GPRegressor`'s l, dual_coef,
    info, nb, logdet, ydotalpha and lml."""

    var l: List[Float32]
    var dual: List[Float32]
    var info: Int
    var nb: Int
    var logdet: Float32
    var ydotalpha: Float32
    var lml: Float32


def gpr_host_lml(ydotalpha: Float32, logdet: Float32, n: Int) -> Float32:
    """`estimator.mojo::gp_log_marginal_likelihood_value`: two named
    partials, then the third term, every product `identical_mul`."""
    var t1 = ftz(identical_mul(Float32(-0.5), ftz(ydotalpha)))
    var t2 = ftz(identical_mul(Float32(-0.5), ftz(logdet)))
    var half_n = ftz(identical_mul(Float32(-0.5), Float32(n)))
    var t3 = ftz(identical_mul(half_n, bitcast[DType.float32](GPR_LOG_2PI_BITS)))
    return ftz(ftz(t1 + t2) + t3)


def gpr_host_fit(
    x: List[Float32],
    n_train: Int,
    n_features: Int,
    y: List[Float32],
    spec: GPHostKernelSpec,
    alpha: Float32,
    targets: Int = 1,
) raises -> GPHostFit:
    """`gpr_fit_host(x, n_train, n_features, y, kernel, alpha)` at its
    defaults (optimizer 'none', no restarts, normalize_y False, no
    sabotage probe, no trace), on the host. `targets` T >= 2 (lane w708a):
    `gpr_fit_ptr_device`'s, y and the dual n_train x T row-major."""
    gpr_host_validate_data(x, n_train, n_features, String("X"))
    gpr_host_validate_targets(y, n_train * targets)
    gpr_host_validate_kernel(spec, n_features)
    gpr_host_validate_alpha(alpha)

    var k = gpr_host_kernel_matrix(x, n_train, x, n_train, n_features, spec, True)
    # The ridge is applied inside the factorization, because alpha IS the
    # Cholesky profile's jitter (DEVIATION 1751).
    var factor = chol_host_potrf(k, n_train, alpha)
    _ = k^

    var dual = List[Float32]()
    var logdet = Float32(0.0)
    var ydotalpha = Float32(0.0)
    var lml = Float32(0.0)
    if factor.info == 0:
        dual = chol_host_solve(factor, y, targets)
        # _logdet_of: the factor's own value (cholesky_logdet_host).
        logdet = factor.logdet
        if targets == 1:
            # y^T alpha_: the device's GPC_FOLD blocks, partials ascending
            # (gpc_items.gpr_ydot_*, lane/cgr-kernel)
            ydotalpha = gpr_ydot_host(
                MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(y.unsafe_ptr())),
                MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(dual.unsafe_ptr())),
                n_train,
            )
            lml = gpr_host_lml(ydotalpha, logdet, n_train)
        else:
            var ydots = gpr_host_targets_ydots(y, dual, n_train, targets)
            ydotalpha = ydots[0]
            lml = gpr_host_lml(ydotalpha, logdet, n_train)
            for t in range(1, targets):  # small-loop(one scalar a target, ascending as the device's)
                ydotalpha = ftz(ydotalpha + ydots[t])
                lml = ftz(lml + gpr_host_lml(ydots[t], logdet, n_train))
    else:
        for _i in range(n_train * targets):
            dual.append(Float32(0.0))
    var info = factor.info
    var nb = factor.nb
    return GPHostFit(factor.l.copy(), dual^, info, nb, logdet, ydotalpha, lml)


# ===========================================================================
# PREDICT (estimator.mojo:897-1099)
# ===========================================================================


@fieldwise_init
struct GPHostPrediction(Movable):
    """`estimator.mojo::GPPrediction`'s mean, variance, std, clamp flags and
    their count."""

    var mean: List[Float32]
    var variance: List[Float32]
    var std: List[Float32]
    var clamped: List[Int32]
    var n_clamped: Int


def gpr_host_predict(
    x_train: List[Float32],
    l: List[Float32],
    dual: List[Float32],
    n_train: Int,
    n_features: Int,
    spec: GPHostKernelSpec,
    info: Int,
    x_star: List[Float32],
    n_star: Int,
    return_std: Bool,
    targets: Int = 1,
) raises -> GPHostPrediction:
    """`gpr_predict_host(model, x_star, n_star, return_std)` at its
    defaults, on the host, with the fitted arrays handed in as the GPU
    binding hands them (`bindings/_mojolearn_gp.mojo::gpr_predict_binding`).
    `targets` T >= 2: the dual is n_train x T and the mean n_star x T, both
    normalized; the variance is one per row."""
    if info != 0:
        raise Error(
            "gpr_predict_host: refusing to predict from a FAILED fit"
            " (info="
            + String(info)
            + "). The factor's columns from "
            + String(info - 1)
            + " onward are unfinished, and solving against them returns"
            " infinities that look like numbers. Refit with a larger alpha."
        )
    if n_star <= 0:
        raise Error(
            "gpr_predict_host: n_star must be positive, got "
            + String(n_star)
        )
    gpr_host_validate_data(x_star, n_star, n_features, String("X_star"))
    var kss = gpr_host_kernel_diag(spec)

    # K_trans^T = k(X_train, X_star), is_self False (DEVIATION 1762).
    var kcross = gpr_host_kernel_matrix(
        x_train, n_train, x_star, n_star, n_features, spec, False
    )
    # The mean BEFORE the solve, which overwrites kcross in place.
    var mean = host_gemm_identical(kcross, dual, OP_TN, n_star, targets, n_train)

    var variance = List[Float32]()
    var std = List[Float32]()
    var clamped = List[Int32]()
    var n_clamped = 0
    if return_std:
        chol_host_trsm_lower(l, kcross, n_train, n_star)
        # k(x, x): one value, flushed once here (it was flushed again for every row), or the rows' own
        var varies = gpr_host_kernel_diag_varies(spec)
        var diag = List[Float32]()
        if varies:
            diag = gpr_host_kernel_diag_rows(x_star, n_star, n_features, spec)
        var own = ftz(kss)
        for t in range(n_star):
            if varies:
                own = ftz(diag[t])
            var acc = Float32(0.0)
            comptime if GP_IDN_VAR_SEG:
                acc = gp_var_seg_sumsq_host(kcross, n_train, n_star, t)
            else:
                for i in range(n_train):
                    var vv = ftz(kcross[i * n_star + t])
                    acc = ftz(identical_mul_add(vv, vv, acc))
            var raw = ftz(own - acc)
            var outv = raw
            if not (raw > Float32(0.0)):
                outv = Float32(0.0)
            var moved = bitcast[DType.uint32](outv) != bitcast[DType.uint32](raw)
            variance.append(outv)
            std.append(ftz(identical_sqrt(outv)))
            if moved:
                clamped.append(Int32(1))
                n_clamped += 1
            else:
                clamped.append(Int32(0))
    _ = kcross^
    return GPHostPrediction(mean^, variance^, std^, clamped^, n_clamped)
