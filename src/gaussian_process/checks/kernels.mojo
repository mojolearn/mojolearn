# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The covariance functions of profile `mojolearn.identical.gp.fp32.v1`.

**NO REFERENCE FILE.** cuML, cuVS and RAFT implement
no Gaussian process at any of the pinned commits; `CONTRIBUTING.md` (Algorithms and references) therefore points at nothing here, and every design question in this lane
was answered in this lane. scikit-learn's `sklearn/gaussian_process/kernels.py` is the
SEMANTICS reference and the ORACLE and is never the design source: it is
CPU, LAPACK-shaped and float64, and it is cited below line by line so that
what our parameters MEAN is checkable against a file rather than against a
recollection.

THE SEMANTICS, CITED (scikit-learn 1.9.0, `77def0e`, at
`/Users/andrewhendel/CascadeProjects/upstream/scikit-learn`)

    RBF.__call__            kernels.py:1568-1570
        dists = cdist(X / length_scale, Y / length_scale, "sqeuclidean")
        K     = np.exp(-0.5 * dists)
    Matern.__call__         kernels.py:1718-1730
        dists = cdist(X / length_scale, Y / length_scale, "euclidean")
        nu=0.5   K = np.exp(-dists)
        nu=1.5   K = dists * sqrt(3);  K = (1.0 + K) * np.exp(-K)
        nu=2.5   K = dists * sqrt(5);  K = (1.0 + K + K**2 / 3.0) * np.exp(-K)
        general  K = 2^(1-nu)/gamma(nu) * (sqrt(2 nu) d)^nu * kv(nu, .)
                 -- gaussian_process/gp_leaf_cells.mojo `gp_matern_nu_cell`
    RationalQuadratic, ExpSineSquared, DotProduct, PairwiseKernel and
    Exponentiation: gaussian_process/gp_leaf_cells.mojo (lane w737)
    ConstantKernel.__call__ kernels.py:1278-1282   K = full(constant_value)
    WhiteKernel.__call__    kernels.py:1406-1419
        Y is None -> noise_level * eye(n);   Y given -> zeros
    Sum.__call__            kernels.py:871      k1(X, Y) + k2(X, Y)
    Product.__call__        kernels.py:971      k1(X, Y) * k2(X, Y)
    Sum.diag / Product.diag kernels.py:889 / :989

THE ONE PLACE THE SEMANTICS REFERENCE IS DELIBERATELY NOT FOLLOWED, and it
is a simplification rather than a change: sklearn's `Y is None` path uses
`pdist` + `squareform` and then `np.fill_diagonal(K, 1)` (kernels.py:1564,
:1741), i.e. it FORCES the unit diagonal. The unexpanded distance below
returns exactly `+0.0` on the diagonal for any coordinate set, because
`x_f/l - x_f/l` is exactly zero at every `f` and a chain of `fma(0, 0, 0)`
is exactly `+0.0`, and `portable_expf(+0.0)` is exactly `1.0`. So the unit
diagonal is ARITHMETIC here where it is an assignment there, and
`check_kernels_vs_oracle` asserts it BY BITS rather than assuming it. That
matters downstream: `cholesky/README.md`'s first correction records that
every correlation-shaped kernel matrix has a unit diagonal and that the
Cholesky lane's absolute and relative jitter policies therefore COINCIDE on
exactly the matrices this file produces. Nothing here re-derives that and
nothing here adds a second jitter knob (DEVIATION 1751).

THE ARITHMETIC, and which pin each seam answers to
---------------------------------------------------
    scale     x_f / l_f          `identical_div`, row 49
    distance  sum_f (dx)^2       `l2_unexp_core`, IMPORTED from
                                 `kde/impl/distance/distance_ops.mojo`
                                 rather than re-spelled (DEVIATION 1754)
    root      sqrt(d2)           `identical_sqrt`, row 10
    exp       exp(e)             `identical_exp`, row 12
    products  a * b              `identical_mul`, row 9 (DEVIATION 826)
    every stored intermediate    `ftz`, row 10

THE SHAPE: ONE THREAD OWNS ONE CELL and walks the feature axis in its own
registers. No float crosses a thread boundary anywhere in this file: no
shared-memory staging, no block fold, no cross-block combination, no warp
primitive and no atomic of any kind. So the summation order is a pure
function of `d` and of the loops written here, and launch invariance and
batch invariance are properties of the kernel's SHAPE rather than of a check
that happens to pass. That is `neighbors/checks/pinned_distance_tile.mojo`'s
discipline and `kde/impl/distance/distance_ops.mojo`'s, applied to a
covariance function.

The price is stated rather than hidden, exactly as those two files state
theirs: this reads `d` floats of `X` and `d` of `Y` per output cell with no
reuse, where a Contractions tile would read each row once per tile. It is a
speed idea, it would introduce a staging shape, and this lane has measured
nothing, so it is named in `gaussian_process/README.md` under WHAT IS OWED
rather than attempted.

THE TOTAL ORDER, stated because IDENTITY_PATHS asks every tie to state one
--------------------------------------------------------------------------
There is no tie to break in a covariance function: no max, no min, no argmax
and no selection of any kind reaches an output here. The one comparison in
the lane is the predictive variance's clamp, and it is spelled
`not (v > 0.0)` so that NaN and both zeros take the same branch on every
vendor (IDENTITY_PATHS row 39, and row 39's measured Apple-versus-NVIDIA
split on `max(+0.0, -0.0)` is why it is not spelled as a `max`). What IS
pinned is the SUMMATION order, and it is: **`f` ASCENDING over the feature
axis, `i` ASCENDING over the training axis, in every loop of this lane.**

THE EXPRESSION IS EVALUATED IN POSTFIX AND NEVER REWRITTEN (DEVIATION 1756)
---------------------------------------------------------------------------
A kernel is a postfix (reverse-Polish) node list. `Sum` and `Product`
combine the top two matrices of a stack and nothing distributes, factors or
reassociates anything: `(A + B) * C` is three leaves and two nodes, and it
is NOT rewritten as `A*C + B*C`, because distributing changes both the
number of roundings and the order they happen in. sklearn's `Sum` and
`Product` are the same two lines and the same non-rewriting.
"""

from core.classical_fast_nvamd import CF_GP_IDN_PRESCALE
from core.device_plan import device_plan_device, device_plan_setting
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from gaussian_process.gp_var_seg import (
    gp_var_sumsq_part,
    GP_IDN_VAR_SEG,
    GP_VAR_PTS,
    GP_VAR_SEGS,
    GP_VAR_SMEM_FLOATS,
    GP_VAR_SMEM_LIMIT_BYTES,
    gp_var_seg_len,
    gp_var_tree8,
)
from max.gpu.host import DeviceBuffer, DeviceContext
from core.driver_device_ctx import driver_device_ctx_on
from core.multi_gpu import peer_clone
from std.os import getenv
from std.sys.compile import is_defined
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

from core.identity_trace import IdentityTrace
from gaussian_process.checks.gp_sabotage import (
    GP_SAB_NONE,
    gp_sabotage_touches_kernel_matrix,
    gp_sabotage_touches_variance,
    sabotage_combine_kernel,
    sabotage_matern_kernel,
    sabotage_rbf_kernel,
    sabotage_variance_kernel,
)
from neighbors.impl.distance.detail.distance_cells import l2_unexp_core  # the one distance body (lane w530-t4: not through KDE's distance_ops)
from gaussian_process.gp_fp_items import gp_fp_value, gp_combine_cell, gp_white_cell
from gaussian_process.gp_stationary_cells import gp_matern_cell, gp_rbf_cell
# lane w737: the leaves RationalQuadratic, ExpSineSquared, DotProduct and PairwiseKernel, the operator Exponentiation and
# the general Matern (their node codes GP_K_RATQUAD .. GP_K_PAIRWISE are that file's)
from core.special_bessel import BesselKOrder
from gaussian_process.gp_leaf_cells import (
    GP_K_DOT, GP_K_EXPSINE, GP_K_PAIRWISE, GP_K_POW, GP_K_RATQUAD, GP_LEAF_COUNT, GP_NU_MAX, GPMaternNu, GPPower,
    gp_leaf_cell, gp_leaf_code, gp_leaf_is_table, gp_leaf_table_words, gp_leaf_words, gp_matern_nu_cell,
    gp_matern_nu_words, gp_pow_cell, gp_power_of,
)
from kernel_methods.kernel_cells import PK_ADDITIVE_CHI2, PK_LINEAR
from checks.numerics import (
    ftz,
    identical_div,
    identical_exp,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)


#: The profile's name. Changing any pinned constant below, the postfix
#: evaluation order, the feature-axis order or the variance fold creates a
#: v2; it does not amend v1. Same discipline as
#: `mojolearn.identical.cholesky.fp32.v1` and
#: `mojolearn.identical.gemm.fp32.v1`, both of which this profile CONTAINS.
comptime GP_PROFILE = "mojolearn.identical.gp.fp32.v1"

#: SCHEDULING. One thread owns one cell; the block width moves no bit, and
#: `check_launch_invariance` varies it precisely to say so out loud.
comptime GP_ELEM_TPB = 256

# ---------------------------------------------------------------------------
# THE NODE KINDS. Postfix; leaves push, operators pop two and push one.
# ---------------------------------------------------------------------------
comptime GP_K_CONST = 0
comptime GP_K_WHITE = 1
comptime GP_K_RBF = 2
comptime GP_K_MATERN = 3
comptime GP_K_SUM = 4
comptime GP_K_PROD = 5
# lane chem-graph-4 (2026-11-29): the fingerprint leaves, numbered after every
# older kind so each dispatch chain tests them last
# (gaussian_process/gp_fp_items.mojo).
comptime GP_K_TANIMOTO = 6
comptime GP_K_MINMAX = 7
comptime GP_K_KIND_COUNT = 13

#: **STRUCTURAL PIN. DEVIATION 1756.** The longest postfix node list and the
#: deepest operand stack accepted. Not a numerical parameter -- no bit
#: depends on either -- but a pinned CAPACITY: the device stack is allocated
#: at `GP_MAX_STACK * m * n` floats, and a kernel that needed a deeper stack
#: would otherwise silently overwrite an operand. Refused by name instead.
comptime GP_MAX_NODES = 16
comptime GP_MAX_STACK = 4

# ---------------------------------------------------------------------------
# THE PINNED CONSTANTS, WRITTEN AS FLOAT32 BITS. DEVIATION 1767.
#
# `[[mojo-string-float-roundtrip]]`: `String(Float32)` does not round trip in
# this toolchain, so a profile constant written as a decimal literal is a
# constant no log line can reproduce and no reviewer can check. Each is the
# correctly-rounded float32 of the float64 value sklearn uses, and
# `check_gp_constants` asserts exactly that by recomputing it from
# `std.math` in float64 and comparing bit patterns -- so if one of these
# digits is wrong the gate NAMES it instead of shipping it.
# ---------------------------------------------------------------------------

#: `sqrt(3)`, sklearn `kernels.py:1725`'s `math.sqrt(3)`.
comptime GP_SQRT3_BITS: UInt32 = 0x3FDDB3D7

#: `sqrt(5)`, sklearn `kernels.py:1728`'s `math.sqrt(5)`.
comptime GP_SQRT5_BITS: UInt32 = 0x400F1BBD

#: `log(2 pi)`, sklearn `_gpr.py:615`'s `np.log(2 * np.pi)`.
comptime GP_LOG_2PI_BITS: UInt32 = 0x3FEB3F8E

#: The three Matern orders with a closed form, as float32 bits; every other
#: finite order is `gp_matern_nu_kernel`'s, an infinite one the RBF.
comptime GP_NU_0_5_BITS: UInt32 = 0x3F000000
comptime GP_NU_1_5_BITS: UInt32 = 0x3FC00000
comptime GP_NU_2_5_BITS: UInt32 = 0x40200000


def gp_sqrt3() -> Float32:
    """`GP_SQRT3_BITS` as a value. A function rather than a `comptime`
    binding because the constant is defined by its BITS and the bitcast is
    the definition."""
    return bitcast[DType.float32](GP_SQRT3_BITS)


def gp_sqrt5() -> Float32:
    return bitcast[DType.float32](GP_SQRT5_BITS)


def gp_log_2pi() -> Float32:
    return bitcast[DType.float32](GP_LOG_2PI_BITS)


def gp_hex32_bits(v: Float32) -> String:
    """Eight lowercase hex digits of a float32's bit pattern. Every error
    message and every printed float in this lane names a float by its BITS
    beside its decimal, never by `String(Float32)` alone."""
    comptime DIGITS = "0123456789abcdef"
    var u = bitcast[DType.uint32](v)
    var out = String("")
    for i in range(8):
        var nib = Int((u >> UInt32(28 - 4 * i)) & UInt32(0xF))
        out += String(DIGITS[byte=nib])
    return out


# ===========================================================================
# THE KERNEL EXPRESSION
# ===========================================================================


@fieldwise_init
struct GPKernelSpec(Copyable, Movable):
    """A covariance function as a POSTFIX node list. DEVIATION 1756.

    Five parallel host lists rather than a tree of heap nodes, because the
    evaluation is a loop over `kinds` on the host that launches one kernel
    per node, and because a flat list is what an `IdentityTrace` can hash and
    what a binding layer can hand over without a graph representation.

    `kinds[t]`      one of the `GP_K_*` values
    `params[t]`     `constant_value` for CONST, `noise_level` for WHITE,
                    `nu` for MATERN, `variance` for TANIMOTO and MINMAX, the
                    exponent for POW, the metric's code for PAIRWISE,
                    unused (`+0.0`) for the others
    `ls_off[t]`     offset into `length_scales` for RBF, MATERN and the table
                    leaves (gp_leaf_cells.mojo A LEAF: every hyperparameter
                    of theirs is a table entry)
    `ls_len[t]`     1 for an isotropic length scale, `n_features` for ARD.
                    **Anisotropic IS the ARD case**; there is no third
                    spelling, exactly as sklearn's `RBF.anisotropic` is
                    `length_scale` having more than one entry
    `length_scales` every leaf's length scales, concatenated

    Nothing here is mutable after construction and there is no `theta`, no
    bounds and no gradient: hyperparameter optimization is not implemented
    (DEVIATION 1761) and the pieces that exist only to serve it are absent
    rather than present and unused.
    """

    var kinds: List[Int32]
    var params: List[Float32]
    var ls_off: List[Int32]
    var ls_len: List[Int32]
    var length_scales: List[Float32]


def _leaf_spec(
    kind: Int, param: Float32, ls: List[Float32]
) -> GPKernelSpec:
    var kinds = List[Int32]()
    kinds.append(Int32(kind))
    var params = List[Float32]()
    params.append(param)
    var off = List[Int32]()
    off.append(Int32(0))
    var ln = List[Int32]()
    ln.append(Int32(len(ls)))
    return GPKernelSpec(kinds^, params^, off^, ln^, ls.copy())


def gp_kernel_const(constant_value: Float32) raises -> GPKernelSpec:
    """`ConstantKernel(constant_value)`, sklearn `kernels.py:1187`.

    `k(x, y) = constant_value` for every pair, including the diagonal and
    including the cross-covariance. sklearn's constructor requires a
    positive value through its `constant_value_bounds`; a NON-FINITE or
    NEGATIVE value is refused here by name, because a negative constant
    kernel is not a covariance function and the Cholesky would discover that
    as a pivot failure several stages downstream of the mistake.
    """
    if constant_value != constant_value:
        raise Error(
            "gp_kernel_const: constant_value is NaN; refused by name"
            " (DEVIATION 1768)"
        )
    if constant_value < Float32(0.0):
        raise Error(
            "gp_kernel_const: constant_value must be non-negative, got bits"
            " 0x"
            + gp_hex32_bits(constant_value)
            + ". A negative constant kernel is not positive semi-definite,"
            " so the factorization would refuse at a pivot several stages"
            " downstream of the actual mistake"
        )
    return _leaf_spec(GP_K_CONST, constant_value, List[Float32]())


def gp_kernel_white(noise_level: Float32) raises -> GPKernelSpec:
    """`WhiteKernel(noise_level)`, sklearn `kernels.py:1325`.

    `k(X, X) = noise_level * I` and `k(X, Y) = 0` for `Y` given
    (`kernels.py:1406-1419`). **THAT IS A STRUCTURAL TEST, NOT A COORDINATE
    TEST** (DEVIATION 1762): sklearn asks whether the second argument was
    passed, not whether the two rows are equal. Two IDENTICAL training rows
    therefore get the white noise on the diagonal and NOT on their
    off-diagonal cell, which is exactly what makes a duplicated input a
    rank-deficiency the ridge has to fix rather than a case the white noise
    quietly absorbs. `check_duplicate_inputs_need_the_ridge` is that gate.
    """
    if noise_level != noise_level:
        raise Error(
            "gp_kernel_white: noise_level is NaN; refused by name"
            " (DEVIATION 1768)"
        )
    if noise_level < Float32(0.0):
        raise Error(
            "gp_kernel_white: noise_level must be non-negative, got bits 0x"
            + gp_hex32_bits(noise_level)
        )
    return _leaf_spec(GP_K_WHITE, noise_level, List[Float32]())


def _validate_length_scale(ls: List[Float32], what: String) raises:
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
                + "] is NaN; refused by name (DEVIATION 1768)"
            )
        if not (v > Float32(0.0)):
            raise Error(
                what
                + ": length_scale["
                + String(i)
                + "] must be strictly positive, got bits 0x"
                + gp_hex32_bits(v)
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


def gp_kernel_rbf(length_scale: List[Float32]) raises -> GPKernelSpec:
    """`RBF(length_scale)`, sklearn `kernels.py:1448`. One entry is the
    isotropic case, `n_features` entries the ARD (anisotropic) one."""
    _validate_length_scale(length_scale, String("gp_kernel_rbf"))
    return _leaf_spec(GP_K_RBF, Float32(0.0), length_scale)


def gp_kernel_matern(
    length_scale: List[Float32], nu: Float32
) raises -> GPKernelSpec:
    """`Matern(length_scale, nu)`, sklearn `kernels.py:1601`: the closed
    forms at nu 0.5, 1.5 and 2.5, the Bessel form at every other finite nu
    (lane w737, gaussian_process/gp_leaf_cells.mojo `gp_matern_nu_cell`),
    and at an infinite nu the RBF, whose node it becomes: the same function
    (`kernels.py:1731`), so every walk runs the RBF's launches."""
    _validate_length_scale(length_scale, String("gp_kernel_matern"))
    if nu > Float32(3.4028234663852886e38):
        return _leaf_spec(GP_K_RBF, Float32(0.0), length_scale)
    if not (nu > Float32(0.0)) or nu > GP_NU_MAX:
        raise Error(
            "ValueError: Matern: nu must be positive and at most 1000, or infinity (the RBF kernel, which the Matern"
            " kernel approaches as nu grows), got " + String(nu)
        )
    return _leaf_spec(GP_K_MATERN, nu, length_scale)


def _table_scale(value: Float32, what: String) raises:
    """A strictly positive, finite hyperparameter of a table leaf."""
    if not (value > Float32(0.0)) or value > Float32(3.4028234663852886e38):
        raise Error("ValueError: " + what + " must be a positive finite number, got " + String(value))


def gp_kernel_table_leaf(kind: Int, param: Float32, table: List[Float32]) raises -> GPKernelSpec:
    """A leaf whose hyperparameters are its length-scale table entries (lane
    w737; gp_leaf_cells.mojo A LEAF): RationalQuadratic(alpha,
    length_scale), ExpSineSquared(length_scale, periodicity),
    DotProduct(sigma_0), PairwiseKernel(gamma, coef0, degree) with the
    metric's PK_* code as `param`. The host column's constructor is
    `gpr_host_kernel_table_leaf`."""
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
        if not (table[0] >= Float32(0.0)) or table[0] > Float32(3.4028234663852886e38):
            raise Error("ValueError: DotProduct: sigma_0 must be a finite number >= 0, got " + String(table[0]))
    else:
        if not (param >= Float32(PK_LINEAR) and param <= Float32(PK_ADDITIVE_CHI2)):
            raise Error("ValueError: PairwiseKernel: unknown metric code " + String(param))
        for i in range(3):  # small-loop(gamma, coef0 and the degree)
            if table[i] - table[i] != Float32(0.0):
                raise Error("ValueError: PairwiseKernel: gamma, coef0 and degree must be finite numbers, got "
                            + String(table[i]))
    return _leaf_spec(kind, param, table)


def gp_kernel_pow(inner: GPKernelSpec, exponent: Float32) raises -> GPKernelSpec:
    """`Exponentiation(kernel, exponent)`, sklearn `kernels.py:1003`:
    `kernel(X, Y) ** exponent`. Postfix `a **`, the exponent the node's
    parameter."""
    if exponent - exponent != Float32(0.0):
        raise Error("ValueError: Exponentiation: exponent must be a finite number, got " + String(exponent))
    if len(inner.kinds) + 1 > GP_MAX_NODES:
        raise Error("gp_kernel: the composed expression has " + String(len(inner.kinds) + 1)
                    + " postfix nodes and GP_MAX_NODES is " + String(GP_MAX_NODES)
                    + ". Use a kernel expression with fewer terms")
    var spec = inner.copy()
    spec.kinds.append(Int32(GP_K_POW))
    spec.params.append(exponent)
    spec.ls_off.append(Int32(0))
    spec.ls_len.append(Int32(0))
    return spec^


def _validate_variance(variance: Float32, what: String) raises:
    """A fingerprint leaf's variance, refused as `gp_kernel_const` refuses
    its constant: NaN and negative values by name."""
    if variance != variance:
        raise Error(what + ": variance is NaN; refused by name (DEVIATION 1768)")
    if variance < Float32(0.0):
        raise Error(
            what
            + ": variance must be non-negative, got bits 0x"
            + gp_hex32_bits(variance)
            + ". A negative variance makes the kernel matrix negative"
            " definite, so the factorization would refuse at a pivot"
            " downstream of the actual mistake"
        )


def gp_kernel_tanimoto(variance: Float32) raises -> GPKernelSpec:
    """`TanimotoKernel(variance)` (lane chem-graph-4, GAUCHE's
    TanimotoKernel times a scale): `variance * <x, y> / (<x, x> + <y, y> -
    <x, y>)` on rows holding one column per fingerprint bit or counts
    (`gaussian_process/gp_fp_items.mojo`). No length scale."""
    _validate_variance(variance, String("gp_kernel_tanimoto"))
    return _leaf_spec(GP_K_TANIMOTO, variance, List[Float32]())


def gp_kernel_minmax(variance: Float32) raises -> GPKernelSpec:
    """`MinMaxKernel(variance)` (lane chem-graph-4, GAUCHE's MinMaxKernel
    times a scale): `variance * sum min(x_f, y_f) / sum max(x_f, y_f)` on
    non-negative count rows. No length scale."""
    _validate_variance(variance, String("gp_kernel_minmax"))
    return _leaf_spec(GP_K_MINMAX, variance, List[Float32]())


def _combine(
    a: GPKernelSpec, b: GPKernelSpec, op: Int
) raises -> GPKernelSpec:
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
    if len(kinds) > GP_MAX_NODES:
        raise Error(
            "gp_kernel: the composed expression has "
            + String(len(kinds))
            + " postfix nodes and GP_MAX_NODES is "
            + String(GP_MAX_NODES)
            + ". That is a pinned CAPACITY, not a numerical parameter (no"
            " bit depends on it), and it is refused rather than grown"
            " silently because the device operand stack is allocated from"
            " it. DEVIATION 1756"
        )
    return GPKernelSpec(kinds^, params^, off^, ln^, ls^)


def gp_kernel_sum(a: GPKernelSpec, b: GPKernelSpec) raises -> GPKernelSpec:
    """`Sum(k1, k2)`, sklearn `kernels.py:799`. `k1(X, Y) + k2(X, Y)`,
    `kernels.py:871`. Postfix `a b +`; NOTHING is distributed or
    reassociated (DEVIATION 1756)."""
    return _combine(a, b, GP_K_SUM)


def gp_kernel_prod(a: GPKernelSpec, b: GPKernelSpec) raises -> GPKernelSpec:
    """`Product(k1, k2)`, sklearn `kernels.py:896`. `k1(X, Y) * k2(X, Y)`,
    `kernels.py:971`. Postfix `a b *`."""
    return _combine(a, b, GP_K_PROD)


def gp_kernel_from_name(name: String) raises -> Int:
    """The kernel-name table: a leaf's or an operator's `GP_K_*` value.

    A string entry point so a binding layer, a driver's environment knob and
    an error message all agree about what the names are.
    """
    if name == "ConstantKernel":
        return GP_K_CONST
    if name == "WhiteKernel":
        return GP_K_WHITE
    if name == "RBF":
        return GP_K_RBF
    if name == "Matern":
        return GP_K_MATERN
    if name == "TanimotoKernel":
        return GP_K_TANIMOTO
    if name == "MinMaxKernel":
        return GP_K_MINMAX
    if name == "RationalQuadratic":
        return GP_K_RATQUAD
    if name == "ExpSineSquared":
        return GP_K_EXPSINE
    if name == "DotProduct":
        return GP_K_DOT
    if name == "PairwiseKernel":
        return GP_K_PAIRWISE
    if name == "Exponentiation":
        return GP_K_POW
    if name == "CompoundKernel":
        raise Error(
            "gp_kernel_from_name: a CompoundKernel holds several kernels side"
            " by side and is no covariance function of its own"
        )
    raise Error(
        "gp_kernel_from_name: unknown kernel '"
        + name
        + "'. The supported names are ConstantKernel, WhiteKernel, RBF,"
        " Matern, TanimotoKernel, MinMaxKernel, RationalQuadratic,"
        " ExpSineSquared, DotProduct, PairwiseKernel and Exponentiation"
    )


def _gp_length_scale_render(spec: GPKernelSpec, t: Int) -> String:
    """`ls<count>=<bits>[,<bits>...]` for one RBF or Matern node.

    **A COUNT IS NOT AN IDENTITY, AND THIS USED TO PRINT ONLY THE COUNT.**
    Every RBF node rendered as `RBF(ls1)` whatever its length scale was, so
    `RBF([1.0])` and `RBF([2.0])` carried the SAME NAME, and a card header
    built out of that name could not tell two fits of the same shape apart.
    The length scale is the only free parameter an RBF has and every cell of
    the Gram matrix is divided by it, so a header that omits it cannot say
    what produced the matrix recorded below it. Found 2026-09-01 while
    closing the header defect in
    `bench/results/e1/GP_CROSS_VENDOR_DIVERGENCE.md`.

    Written as BITS, for the reason every other float in this lane is
    (`[[mojo-string-float-roundtrip]]`), and every entry is listed rather
    than summarized: an ARD vector reduced to a count or a hash is a second
    thing to get wrong, and the whole point of the field is that a reader
    can reproduce the number.

    The bounds are re-checked here rather than assumed, because this
    function is a NAMING function and is called from paths that run BEFORE
    `gp_validate_kernel` does -- `gp_main.mojo` prints the kernel's name
    before it calls `gpr_fit_host` -- so a malformed offset must come back
    as a question mark and never as a read past the table.
    """
    var ln = Int(spec.ls_len[t])
    var off = Int(spec.ls_off[t])
    var out = String("ls")
    out += String(ln)
    out += "="
    if ln < 0 or off < 0 or off + ln > len(spec.length_scales):
        out += "?"
        return out
    for i in range(ln):
        if i > 0:
            out += ","
        out += "0x" + gp_hex32_bits(spec.length_scales[off + i])
    return out


def gp_kernel_name(spec: GPKernelSpec) -> String:
    """A one-line rendering of the postfix expression, for the card header
    and for an error message. Not sklearn's `__repr__` and not parseable
    back: it names the nodes in evaluation order, which is what a card
    reader needs.

    **EVERY HYPERPARAMETER IS IN IT, AS BITS.** A node's constant, its noise
    level, its `nu` and its length scales all appear, because this string is
    the card header's entire account of the covariance function and a header
    that cannot distinguish two kernels cannot name the block it heads.
    `_gp_length_scale_render` carries the length-scale half of that and the
    argument for it.
    """
    var out = String("")
    for t in range(len(spec.kinds)):
        if t > 0:
            out += " "
        var k = Int(spec.kinds[t])
        if k == GP_K_CONST:
            out += "Const(0x" + gp_hex32_bits(spec.params[t]) + ")"
        elif k == GP_K_WHITE:
            out += "White(0x" + gp_hex32_bits(spec.params[t]) + ")"
        elif k == GP_K_RBF:
            out += "RBF(" + _gp_length_scale_render(spec, t) + ")"
        elif k == GP_K_MATERN:
            out += (
                "Matern("
                + _gp_length_scale_render(spec, t)
                + ",nu=0x"
                + gp_hex32_bits(spec.params[t])
                + ")"
            )
        elif k == GP_K_SUM:
            out += "+"
        elif k == GP_K_PROD:
            out += "*"
        elif k == GP_K_TANIMOTO:
            out += "Tanimoto(0x" + gp_hex32_bits(spec.params[t]) + ")"
        elif k == GP_K_MINMAX:
            out += "MinMax(0x" + gp_hex32_bits(spec.params[t]) + ")"
        elif k == GP_K_RATQUAD:
            out += "RationalQuadratic(" + _gp_length_scale_render(spec, t) + ")"
        elif k == GP_K_EXPSINE:
            out += "ExpSineSquared(" + _gp_length_scale_render(spec, t) + ")"
        elif k == GP_K_DOT:
            out += "DotProduct(" + _gp_length_scale_render(spec, t) + ")"
        elif k == GP_K_PAIRWISE:
            out += "Pairwise" + String(Int(spec.params[t])) + "(" + _gp_length_scale_render(spec, t) + ")"
        elif k == GP_K_POW:
            out += "**0x" + gp_hex32_bits(spec.params[t])
        else:
            out += "?"
    return out


def gp_kernel_stack_depth(spec: GPKernelSpec) raises -> Int:
    """The deepest operand stack the postfix list reaches, and the arity
    check. Raises on an ill-formed expression -- a leading operator, a
    trailing leaf, an operator with one operand -- rather than reading past
    the stack on the device."""
    if len(spec.kinds) < 1:
        raise Error("gp_kernel: the expression has no nodes")
    if len(spec.kinds) > GP_MAX_NODES:
        raise Error(
            "gp_kernel: the expression has "
            + String(len(spec.kinds))
            + " nodes and GP_MAX_NODES is "
            + String(GP_MAX_NODES)
        )
    var sp = 0
    var peak = 0
    for t in range(len(spec.kinds)):
        var k = Int(spec.kinds[t])
        if k == GP_K_SUM or k == GP_K_PROD:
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
        elif k >= 0 and k < GP_K_SUM:
            sp += 1
            if sp > peak:
                peak = sp
        elif k == GP_K_TANIMOTO or k == GP_K_MINMAX or gp_leaf_is_table(k):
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
                + String(GP_K_KIND_COUNT)
                + " GP_K_* values"
            )
    if sp != 1:
        raise Error(
            "gp_kernel: the postfix expression leaves "
            + String(sp)
            + " matrices on the stack; a well-formed one leaves exactly 1"
        )
    if peak > GP_MAX_STACK:
        raise Error(
            "gp_kernel: the expression needs an operand stack "
            + String(peak)
            + " deep and GP_MAX_STACK is "
            + String(GP_MAX_STACK)
            + ". That is a pinned CAPACITY (DEVIATION 1756): the device"
            " scratch is allocated at GP_MAX_STACK * m * n floats, and a"
            " deeper expression would overwrite an operand. Refused rather"
            " than grown silently. To close this, raise GP_MAX_STACK and"
            " re-run every gate; nothing numerical depends on the value"
        )
    return peak


def gp_validate_kernel(spec: GPKernelSpec, n_features: Int) raises:
    """Every leaf's length scale is either isotropic or exactly `n_features`
    long, every offset is in range, and the expression is well formed.

    Refused on the HOST, before any upload, naming the node. This is
    sklearn's `_check_length_scale` (`kernels.py:34-48`) plus the bound
    checking a flat representation needs and a tree does not.
    """
    _ = gp_kernel_stack_depth(spec)
    if n_features < 1:
        raise Error(
            "gp_validate_kernel: n_features must be positive, got "
            + String(n_features)
        )
    for t in range(len(spec.kinds)):
        var k = Int(spec.kinds[t])
        var table = gp_leaf_is_table(k)
        if k != GP_K_RBF and k != GP_K_MATERN and not table:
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


def gp_kernel_diag_varies(spec: GPKernelSpec) -> Bool:
    """`k(x, x)` depends on the row (lane w737): a DotProduct or
    PairwiseKernel leaf in the expression. Its diagonal is then a vector
    (gaussian_process/gp_diag.mojo `gp_kernel_diag_rows`)."""
    for t in range(len(spec.kinds)):  # driver-loop: over the kernel's postfix nodes (model structure)
        var k = Int(spec.kinds[t])
        if k == GP_K_DOT or k == GP_K_PAIRWISE:
            return True
    return False


def gp_leaf_diag_constant(kind: Int, param: Float32) -> Float32:
    """`k(x, x)` of a leaf whose diagonal is one value: 1 of a normalized
    kernel (RBF, Matern, RationalQuadratic, ExpSineSquared), else its
    parameter (the constant, the noise, a fingerprint's variance)."""
    if kind == GP_K_RBF or kind == GP_K_MATERN or kind == GP_K_RATQUAD or kind == GP_K_EXPSINE:
        return Float32(1.0)
    return ftz(param)


def gp_kernel_diag(spec: GPKernelSpec) raises -> Float32:
    """`kernel.diag(X)`, sklearn `_gpr.py:480`. **DEVIATION 1770.**

    For every kernel but a DotProduct or a PairwiseKernel, `k(x, x)` is a
    CONSTANT that does not depend on the coordinates at all -- RBF and
    Matern are 1 (their distance to themselves is exactly zero),
    ConstantKernel is its value, WhiteKernel is its noise level -- so `diag`
    is one scalar rather than an `n`-vector, and it is computed once on the
    host and recorded as the card stage `gp.kss`. An expression with one of
    those two (`gp_kernel_diag_varies`) answers 0 here: the part of the
    diagonal that is one value for every row; the rows' own values are added
    by gaussian_process/gp_diag.mojo.

    The fold is sklearn's own: `Sum.diag = k1.diag + k2.diag`
    (`kernels.py:889`), `Product.diag = k1.diag * k2.diag`
    (`kernels.py:989`), `Exponentiation.diag = kernel.diag ** exponent`,
    evaluated in the same postfix order the matrices are, through the same
    `ftz` and `identical_mul` pins.
    """
    _ = gp_kernel_stack_depth(spec)
    if gp_kernel_diag_varies(spec):
        return Float32(0.0)
    var stack = List[Float32]()
    for t in range(len(spec.kinds)):
        var k = Int(spec.kinds[t])
        if k == GP_K_POW:
            var power = gp_power_of(spec.params[t])
            var at = len(stack) - 1
            stack[at] = gp_pow_cell[True](stack[at], power) if power.degree < 0 else gp_pow_cell[False](stack[at], power)
        elif k != GP_K_SUM and k != GP_K_PROD:
            # lane chem-graph-4: a fingerprint row's similarity to itself is
            # exactly 1 (gaussian_process/gp_fp_items.mojo): k(x, x) = variance
            stack.append(gp_leaf_diag_constant(k, spec.params[t]))
        else:
            var b = stack[len(stack) - 1]
            var a = stack[len(stack) - 2]
            _ = stack.pop()
            _ = stack.pop()
            if k == GP_K_PROD:
                stack.append(ftz(identical_mul(a, b)))
            else:
                stack.append(ftz(a + b))
    return stack[0]


# ===========================================================================
# THE DEVICE KERNELS
# ===========================================================================


#: fam-kernel-gp (2026-10-04), IDENTICAL, ON by default
#: (`-D MOJOLEARN_IDN_GP_PRESCALE_OFF` restores the divide inside the cell):
#: each RBF / Matern leaf first writes `X / length_scale` and
#: `Y / length_scale` once ((m + n) d portable divisions, one thread a
#: coordinate), and the cell kernels fold the stored quotients
#: (`gp_scaled_sqdist` at `ls_len == 0`). Before, every cell divided both
#: coordinates of every feature itself: 2 m n d portable divisions a leaf.
#: Each quotient is rounded to float32 before the subtraction either way
#: (DEVIATION 1753 says so and `check_kernels_vs_oracle`'s oracle
#: materializes the scaled copy), so no bit moves on any column.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path umbrella; the resident defaults kept, EXP:2438) deleted 2026-11-15 by lane/expdel2-07-base; code recoverable at 508bbde394.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-07-base.patch
# lane fast-2-classical (2026-12-02): `or CF_GP_IDN_PRESCALE` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime GP_IDN_PRESCALE = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and not (
    is_defined["MOJOLEARN_IDN_GP_PRESCALE_OFF"]()
) or CF_GP_IDN_PRESCALE

#: fast-refusals (2026-12-07): the row-shard device-range refusal (the IDENTICAL library keeps its old words).
comptime _GP_DEVICE_RANGE_TEXT = (
    "parallel GP requires IDENTICAL and 1..64 devices" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "parallel GP requires 1..64 devices"
)


def gp_prescale_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    rows_in: Int32,
    d_in: Int32,
    ls_len_in: Int32,
):
    """`dst[r, f] = ftz(identical_div(ftz(src[r, f]), ftz(l_f)))`, one thread
    a coordinate: `gp_scaled_sqdist`'s two quotient lines, once per
    coordinate instead of once per cell. `ls_len` is 1 (isotropic) or `d`."""
    var d = Int(d_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(rows_in) * d:
        return
    var li = t % d
    if Int(ls_len_in) == 1:
        li = 0
    var lv = ftz(ls.unsafe_load(li))
    dst.unsafe_store(t, ftz(identical_div(ftz(src.unsafe_load(t)), lv)))


def gp_scaled_sqdist(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    i: Int,
    j: Int,
    d: Int,
    ls_len: Int,
) -> Float32:
    """`sum_f ((x[i,f] - y[j,f]) / l_f)^2`, `f` ASCENDING, in one thread.

    **THE ARD LENGTH SCALE IS APPLIED BY SCALING THE COORDINATES, not by
    changing the distance. DEVIATION 1753.** That is sklearn's own spelling
    -- `cdist(X / length_scale, Y / length_scale, ...)`, `kernels.py:1568`
    and `:1720` -- and it is bit-equal to materializing `X / length_scale`
    into a buffer first, because each quotient is rounded to float32 before
    the subtraction either way. Fusing it saves two `m x d` scratch buffers
    and two launches per leaf and moves no bit; the equality is asserted,
    not assumed, by `check_kernels_vs_oracle`, whose oracle DOES materialize
    the scaled copy.

    `ls_len` is 1 for an isotropic kernel and `d` for ARD, and
    `gp_validate_kernel` has already refused everything else, so the index
    below has exactly two cases and no clamp.

    **The per-feature step is `l2_unexp_core`, IMPORTED rather than
    re-spelled. DEVIATION 1754.** It lives in
    `kde/impl/distance/distance_ops.mojo`, implemented from cuVS
    `distance_ops/l2_unexp.cuh:62-63`, and is `diff = ftz(x - y);
    ftz(fma(diff, diff, acc))`. Writing those two lines again here would be
    a second spelling of one arithmetic, which is exactly what
    `gemm_identical.mojo::contract_partition` records having gone wrong once
    already. What is NOT reusable is the surrounding kernel: that file's
    `pairwise_unexpanded_kernel` applies cuVS's `L2SqrtUnexpanded` epilog
    (`identical_sqrt`) unconditionally, and an RBF needs the SQUARED
    distance with no root. The right merge is a `DIST_L2_SQ_UNEXPANDED`
    metric value in that file, which is the KDE lane's to add, so it is
    named in `gaussian_process/README.md` rather than done here.
    """
    var acc = Float32(0.0)
    if ls_len == 0:
        # GP_IDN_PRESCALE: `x` and `y` already hold the rounded quotients
        # (`gp_prescale_kernel`), so the fold reads them as they are.
        for f in range(d):
            acc = l2_unexp_core(acc, ftz(x.unsafe_load(i * d + f)), ftz(y.unsafe_load(j * d + f)))
        return ftz(acc)
    for f in range(d):
        var li = f
        if ls_len == 1:
            li = 0
        var lv = ftz(ls.unsafe_load(li))
        var xv = ftz(identical_div(ftz(x.unsafe_load(i * d + f)), lv))
        var yv = ftz(identical_div(ftz(y.unsafe_load(j * d + f)), lv))
        acc = l2_unexp_core(acc, xv, yv)
    return ftz(acc)


def gp_const_kernel(
    out_k: MutPointer[Float32, MutAnyOrigin],
    mn_in: Int32,
    value: Float32,
):
    """`ConstantKernel.__call__`, sklearn `kernels.py:1278-1282`. Every cell
    is the same value, including the cross-covariance."""
    var mn = Int(mn_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < mn:
        out_k.unsafe_store(t, ftz(value))


def gp_white_kernel(
    out_k: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    noise: Float32,
    is_self_in: Int32,
    global_row_start: Int32 = 0,
):
    """`WhiteKernel.__call__`, sklearn `kernels.py:1406-1419`.

    `is_self` is sklearn's `Y is None`: a STRUCTURAL flag decided by the
    caller, never a coordinate comparison (DEVIATION 1762). Two identical
    rows of `X` get the noise on their diagonal cells and zero on their
    off-diagonal cell, which is what makes a duplicated input a rank
    deficiency the ridge must fix.
    """
    var m = Int(m_in)
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= m * n:
        return
    var i = t // n
    var j = t - i * n
    out_k.unsafe_store(t, gp_white_cell(i + Int(global_row_start), j, Int(is_self_in) != 0, noise))



# TOMBSTONE: MOJOLEARN_C54_PREDICT_TILES (no A/B recorded for the opt-in arm) deleted 2026-11-15 by lane/expdel2-07-base; code recoverable at a474d66fa6.
# Restore: git apply experiments/removed/MOJOLEARN_C54_PREDICT_TILES.patch

def gp_rbf_kernel(
    out_k: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    d_in: Int32,
    ls_len_in: Int32,
):
    """`RBF.__call__`, sklearn `kernels.py:1568-1570`.
    `K = exp(-0.5 * sqeuclidean(X / l, Y / l))`.

    `-0.5` is a power of two so the multiply is exact at every input, and it
    is spelled `identical_mul` anyway (DEVIATION 826): no bit depends on the
    spelling, and no codegen may contract it into a neighbouring add.

    THE DIAGONAL. When `x` and `y` are the same buffer and `i == j`, every
    `xv - yv` is exactly `+0.0`, so the chain is `fma(0, 0, +0.0)` repeated
    and `d2` is exactly `+0.0`; `identical_mul(-0.5, +0.0)` is `-0.0`, and
    `portable_expf(-0.0)` is exactly `1.0`. So `K_ii = 1.0` by arithmetic,
    where sklearn assigns it (`np.fill_diagonal(K, 1)`, `kernels.py:1564`).
    `check_kernels_vs_oracle` asserts it by bits.
    """
    var m = Int(m_in)
    var n = Int(n_in)
    var d = Int(d_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    # TOMBSTONE: MOJOLEARN_C54_PREDICT_TILES (no A/B recorded for the opt-in arm) deleted 2026-11-15 by lane/expdel2-07-base; code recoverable at a474d66fa6.
    # Restore: git apply experiments/removed/MOJOLEARN_C54_PREDICT_TILES.patch
    if t >= m * n:
        return
    var i = t // n
    var j = t - i * n
    var d2 = gp_scaled_sqdist(x, y, ls, i, j, d, Int(ls_len_in))
    # The one epilogue (gaussian_process/gp_stationary_cells.mojo), one cell wide; the host column calls it too.
    out_k.unsafe_store(t, gp_rbf_cell[1](d2)[0])


def gp_matern_kernel(
    out_k: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    d_in: Int32,
    ls_len_in: Int32,
    nu_sel_in: Int32,
    sqrt3: Float32,
    sqrt5: Float32,
):
    """`Matern.__call__`, the three closed forms, sklearn
    `kernels.py:1720-1730`, in the reference order.

        d      = euclidean(X / l, Y / l)          = sqrt(sqeuclidean)
        nu=0.5 K = exp(-d)
        nu=1.5 K = d * sqrt(3);  K = (1 + K) * exp(-K)
        nu=2.5 K = d * sqrt(5);  K = (1 + K + K*K / 3) * exp(-K)

    `nu_sel` is `0`, `1` or `2`, resolved on the HOST from the float `nu`
    (`gp_matern_nu_selector`), so no float comparison decides a branch on
    the device and the general case cannot be reached from here at all.
    `sqrt3` and `sqrt5` arrive as kernel ARGUMENTS from `gp_sqrt3()` /
    `gp_sqrt5()` rather than as device literals, so there is exactly one
    definition of each constant in the lane and the oracle reads the same
    one.

    `K**2 / 3.0` is spelled as a DIVIDE (`identical_div`), not as a
    multiply by a stored one-third: sklearn divides, and `x * (1/3)` is two
    roundings where a divide is one. Same argument as DEVIATION 1643 in the
    triangular solves.
    """
    var m = Int(m_in)
    var n = Int(n_in)
    var d = Int(d_in)
    var nu_sel = Int(nu_sel_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    # TOMBSTONE: MOJOLEARN_C54_PREDICT_TILES (no A/B recorded for the opt-in arm) deleted 2026-11-15 by lane/expdel2-07-base; code recoverable at a474d66fa6.
    # Restore: git apply experiments/removed/MOJOLEARN_C54_PREDICT_TILES.patch
    if t >= m * n:
        return
    var i = t // n
    var j = t - i * n
    var d2 = gp_scaled_sqdist(x, y, ls, i, j, d, Int(ls_len_in))
    # The one epilogue (gaussian_process/gp_stationary_cells.mojo), one cell wide; the host column calls it too.
    out_k.unsafe_store(t, gp_matern_cell[1](d2, nu_sel, sqrt3, sqrt5)[0])


def gp_fp_kernel(
    out_k: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    d_in: Int32,
    minmax_in: Int32,
    variance: Float32,
):
    """`TanimotoKernel` / `MinMaxKernel` (lane chem-graph-4): one thread a
    cell, `gp_fp_value` over the raw rows (no length scale, no prescale).
    `minmax` is resolved on the host from the node kind."""
    var m = Int(m_in)
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= m * n:
        return
    var i = t // n
    var j = t - i * n
    out_k.unsafe_store(t, gp_fp_value(x, i, y, j, Int(d_in), Int(minmax_in) != 0, variance))


# ---------------------------------------------------------------------------
# lane w737: the table leaves, the general Matern and the exponentiation. One
# thread a cell; the cells are gaussian_process/gp_leaf_cells.mojo's, which the
# host column calls too. The formula is a compile-time code, chosen once per
# launch.
# ---------------------------------------------------------------------------


def gp_leaf_kernel[CODE: Int, DIAG: Bool](
    out_k: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    d_in: Int32,
    degree: Int32,
    degree_f: Float32,
    whole: Int32,
    odd: Int32,
):
    """k(x_i, y_j) of a table leaf; DIAG: k(x_i, y_i), one cell a row."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var i = t
    var j = t
    comptime if DIAG:
        if t >= Int(m_in):
            return
    else:
        if t >= Int(m_in) * n:
            return
        i = t // n
        j = t - i * n
    var power = GPPower(Int(degree), degree_f, whole != 0, odd != 0)
    out_k.unsafe_store(t, gp_leaf_cell[CODE](x, i, y, j, Int(d_in), gp_leaf_words[CODE](table), power))


def gp_matern_nu_kernel(
    out_k: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    d_in: Int32,
    ls_len_in: Int32,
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
    """`Matern.__call__` at a general nu, sklearn `kernels.py:1733-1739`."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(m_in) * n:
        return
    var i = t // n
    var j = t - i * n
    var d2 = gp_scaled_sqdist(x, y, ls, i, j, Int(d_in), Int(ls_len_in))
    var words = GPMaternNu(nu, Int(steps), root, lead, BesselKOrder(mu, g1, g2, gamma_plus, gamma_minus))
    out_k.unsafe_store(t, gp_matern_nu_cell(d2, words)[0])


def gp_pow_kernel[REAL: Bool](
    a: MutPointer[Float32, MutAnyOrigin],
    cells: Int32,
    degree: Int32,
    value: Float32,
    whole: Int32,
    odd: Int32,
):
    """`Exponentiation.__call__`, sklearn `kernels.py:1140`, elementwise in
    place over the top of the operand stack."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(cells):
        var power = GPPower(Int(degree), value, whole != 0, odd != 0)
        a.unsafe_store(t, gp_pow_cell[REAL](ftz(a.unsafe_load(t)), power))


def gp_leaf_launch[DIAG: Bool = False](
    ctx: DeviceContext,
    dst: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    m: Int,
    n: Int,
    d: Int,
    spec: GPKernelSpec,
    t: Int,
    elem_tpb: Int,
) raises:
    """Node `t` of `spec`, a table leaf, over m x n cells (DIAG: over the m
    rows of x = y). Its hyperparameters are read on the device from `table`,
    the node's entries of the length-scale table; a PairwiseKernel's degree
    and every node's parameter are the expression's own. ASYNCHRONOUS."""
    var kind = Int(spec.kinds[t])
    var power = gp_power_of(spec.length_scales[Int(spec.ls_off[t]) + 2] if kind == GP_K_PAIRWISE else Float32(0.0))
    var code = gp_leaf_code(kind, spec.params[t], power)
    var cells = m if DIAG else m * n
    comptime for c in range(GP_LEAF_COUNT):
        if code == c:
            ctx.enqueue_function[gp_leaf_kernel[c, DIAG]](
                dst, x, y, table, Int32(m), Int32(n), Int32(d), Int32(power.degree), power.value,
                Int32(1) if power.whole else Int32(0), Int32(1) if power.odd else Int32(0),
                grid_dim=((cells + elem_tpb - 1) // elem_tpb, 1, 1),
                block_dim=(elem_tpb, 1, 1),
            )
            return
    raise Error("gp_kernel: node " + String(t) + " has no leaf code " + String(code))


def gp_matern_nu_launch(
    ctx: DeviceContext,
    dst: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    ls: MutPointer[Float32, MutAnyOrigin],
    m: Int,
    n: Int,
    d: Int,
    ls_len: Int32,
    nu: Float32,
    elem_tpb: Int,
) raises:
    """`gp_matern_nu_kernel`, its order's constants made here. ASYNCHRONOUS."""
    var w = gp_matern_nu_words(nu)
    ctx.enqueue_function[gp_matern_nu_kernel](
        dst, x, y, ls, Int32(m), Int32(n), Int32(d), ls_len, w.nu, Int32(w.steps), w.root, w.lead,
        w.order.mu, w.order.g1, w.order.g2, w.order.gamma_plus, w.order.gamma_minus,
        grid_dim=((m * n + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )


def gp_pow_launch(
    ctx: DeviceContext,
    a: MutPointer[Float32, MutAnyOrigin],
    cells: Int,
    exponent: Float32,
    elem_tpb: Int,
) raises:
    """`gp_pow_kernel` over `cells` values. ASYNCHRONOUS."""
    var power = gp_power_of(exponent)
    var whole = Int32(1) if power.whole else Int32(0)
    var odd = Int32(1) if power.odd else Int32(0)
    var grid = (cells + elem_tpb - 1) // elem_tpb
    if power.degree < 0:
        ctx.enqueue_function[gp_pow_kernel[True]](
            a, Int32(cells), Int32(power.degree), power.value, whole, odd,
            grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
        )
    else:
        ctx.enqueue_function[gp_pow_kernel[False]](
            a, Int32(cells), Int32(power.degree), power.value, whole, odd,
            grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
        )


@always_inline
def gp_any(mut buf: DeviceBuffer[DType.float32]) -> MutPointer[Float32, MutAnyOrigin]:
    """The kernel pointer of a buffer the caller holds in a `var` past the launch."""
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def gp_combine_kernel(
    a: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    mn_in: Int32,
    is_prod_in: Int32,
):
    """`Sum` (`kernels.py:871`) and `Product` (`kernels.py:971`), elementwise
    into the LEFT operand's slot. `a` is the deeper stack entry, so the
    operand order is the source order and not the stack order."""
    var mn = Int(mn_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= mn:
        return
    a.unsafe_store(t, gp_combine_cell(a.unsafe_load(t), b.unsafe_load(t), Int(is_prod_in) != 0))


def gp_copy_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    mn_in: Int32,
):
    """A bit-for-bit copy, no arithmetic and no `ftz`. The postfix
    evaluation finishes in a stack slot and the caller wants it in `out`."""
    var mn = Int(mn_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < mn:
        dst.unsafe_store(t, src.unsafe_load(t))


def gp_variance_kernel(
    var_out: MutPointer[Float32, MutAnyOrigin],
    std_out: MutPointer[Float32, MutAnyOrigin],
    clamped: MutPointer[Int32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    n_train_in: Int32,
    n_star_in: Int32,
    kss: Float32,
):
    """`y_var = kernel.diag(X) - einsum("ij,ji->i", V.T, V)`, sklearn
    `_gpr.py:480-481`, then the clamp at `_gpr.py:485-491`.

    ONE THREAD PER TEST POINT, walking the training axis ASCENDING in its
    own registers. **NOT A GEMM, and DEVIATION 1759 is the argument**: only
    the DIAGONAL of `V^T V` is wanted, so a matrix product would compute
    `n_star x n_star` cells and discard all but `n_star` of them, and would
    put a fold tree where a serial chain does. sklearn makes the same choice
    for the same reason and says so in a comment (`_gpr.py:109-110`, "Use
    einsum to avoid explicitly forming the large matrix V^T @ V just to
    extract its diagonal afterward").

    No float crosses a thread boundary, so there is no fold shape to pin and
    `check_launch_invariance`'s one-point-alone-versus-in-a-batch arm is a
    property of the shape rather than an observation.

    **THE CLAMP, AND WHY IT IS COUNTED. DEVIATION 1760.** In exact
    arithmetic `k** - v^T v` is non-negative, because it is a Schur
    complement of a positive-definite matrix. In float32 it is not: at a
    test point that coincides with a training point the true value is
    exactly zero and the computed one is a few ulps either side of it. So
    the clamp FIRES in ordinary use, and a Gaussian process that clamps
    without saying so is a Gaussian process that lies quietly.

    The record is a PER-TEST-POINT FLAG, hashed as the card stage
    `gp.clamped` and summed on the host -- never a device counter. A count
    is a TOTAL and says nothing about placement (CONTRIBUTING.md (Evidence must be able to fail): "a
    check whose expected value is the same in every cell verifies the total
    and nothing about placement"); the flag vector is placement, and it is
    also the thing a cross-vendor diff can align. There is no atomic of any
    kind here, integer or float.

    The flag is set from a BIT COMPARISON of the stored value against the
    computed one, not from the branch: an exactly `+0.0` variance takes the
    clamp branch and changes nothing, and calling that a clamp would
    overcount. A `-0.0` variance changes bits and IS counted, which is the
    row-39 case sklearn misses (`y_var < 0` is False for `-0.0`, so sklearn
    returns a negative zero and every tolerance comparison downstream is
    blind to it).

    The comparison is spelled `not (v > 0.0)` and never as a `max`:
    IDENTITY_PATHS row 39 measured `max(+0.0, -0.0)` returning `+0` on
    NVIDIA and AMD and `-0` on Apple, so a `max` here would be a
    vendor-shaped sign in a certified stage.
    """
    var n_train = Int(n_train_in)
    var n_star = Int(n_star_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= n_star:
        return
    var acc = Float32(0.0)
    for i in range(n_train):
        var vv = ftz(v.unsafe_load(i * n_star + t))
        acc = ftz(identical_mul_add(vv, vv, acc))
    var raw = ftz(ftz(kss) - acc)
    var outv = raw
    if not (raw > Float32(0.0)):
        outv = Float32(0.0)
    var moved = bitcast[DType.uint32](outv) != bitcast[DType.uint32](raw)
    var_out.unsafe_store(t, outv)
    clamped.unsafe_store(t, Int32(1) if moved else Int32(0))
    # sklearn returns the STANDARD DEVIATION from `return_std`
    # (`_gpr.py:500`, `np.sqrt(y_var)`), so the root is taken here on the
    # already-clamped value and can never see a negative operand.
    std_out.unsafe_store(t, ftz(identical_sqrt(outv)))


def gp_variance_seg_kernel(
    var_out: MutPointer[Float32, MutAnyOrigin],
    std_out: MutPointer[Float32, MutAnyOrigin],
    clamped: MutPointer[Int32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    n_train_in: Int32,
    n_star_in: Int32,
    kss: Float32,
):
    """GP_IDN_VAR_SEG (`gaussian_process/gp_var_seg.mojo`): `gp_variance_kernel`
    with the training-axis fold cut into GP_VAR_SEGS segments, one per
    thread_idx.y, combined in the fixed tree; block (GP_VAR_PTS,
    GP_VAR_SEGS). The clamp, its flag and the root are the lines of
    `gp_variance_kernel`. Every thread reaches the barrier: no early return
    before it."""
    comptime assert GP_VAR_SMEM_FLOATS * 4 <= GP_VAR_SMEM_LIMIT_BYTES, "gp var smem fits"
    var n_train = Int(n_train_in)
    var n_star = Int(n_star_in)
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var t = Int(block_idx.x) * GP_VAR_PTS + tx
    var part = stack_allocation[
        GP_VAR_SMEM_FLOATS, Float32, address_space=AddressSpace.SHARED
    ]()
    var seg_len = gp_var_seg_len(n_train)
    var lo = ty * seg_len
    var hi = min(lo + seg_len, n_train)
    var acc = Float32(0.0)
    if t < n_star:
        acc = gp_var_sumsq_part(v, lo, hi, n_star, t)
    part[unsafe_offset=ty * GP_VAR_PTS + tx] = acc
    barrier()
    if ty != 0 or t >= n_star:
        return
    var total = gp_var_tree8(
        part[unsafe_offset=0 * GP_VAR_PTS + tx], part[unsafe_offset=1 * GP_VAR_PTS + tx],
        part[unsafe_offset=2 * GP_VAR_PTS + tx], part[unsafe_offset=3 * GP_VAR_PTS + tx],
        part[unsafe_offset=4 * GP_VAR_PTS + tx], part[unsafe_offset=5 * GP_VAR_PTS + tx],
        part[unsafe_offset=6 * GP_VAR_PTS + tx], part[unsafe_offset=7 * GP_VAR_PTS + tx],
    )
    var raw = ftz(ftz(kss) - total)
    var outv = raw
    if not (raw > Float32(0.0)):
        outv = Float32(0.0)
    var moved = bitcast[DType.uint32](outv) != bitcast[DType.uint32](raw)
    var_out.unsafe_store(t, outv)
    clamped.unsafe_store(t, Int32(1) if moved else Int32(0))
    std_out.unsafe_store(t, ftz(identical_sqrt(outv)))


# ===========================================================================
# THE DRIVER
# ===========================================================================


#: `gp_matern_nu_selector` of a nu without a closed form (`gp_matern_nu_kernel`)
comptime GP_NU_GENERAL = 3


def gp_matern_nu_selector(nu: Float32) -> Int:
    """`0`, `1` or `2` for `nu` in `{0.5, 1.5, 2.5}`, `GP_NU_GENERAL` for
    every other. Resolved on the HOST so no float comparison decides a device
    branch."""
    var b = bitcast[DType.uint32](nu)
    if b == GP_NU_0_5_BITS:
        return 0
    if b == GP_NU_1_5_BITS:
        return 1
    if b == GP_NU_2_5_BITS:
        return 2
    return GP_NU_GENERAL


def gp_kernel_stack_floats(m: Int, n: Int) -> Int:
    """Floats `gp_kernel_matrix` needs in `stack` at this shape:
    `GP_MAX_STACK` slots of `m * n`. Never less than 1, so the buffer is
    always constructible."""
    var need = GP_MAX_STACK * m * n
    if need < 1:
        return 1
    return need


def gp_kernel_matrix(
    ctx: DeviceContext,
    mut output: DeviceBuffer[DType.float32],
    x_input: DeviceBuffer[DType.float32],
    y_input: DeviceBuffer[DType.float32],
    mut dls: DeviceBuffer[DType.float32],
    mut stack: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    d: Int,
    spec: GPKernelSpec,
    is_self: Bool,
    mut trace: IdentityTrace,
    tag: StringSlice,
    elem_tpb: Int = GP_ELEM_TPB,
    sabotage: Int = GP_SAB_NONE,
    distribute: Bool = True,
    global_row_start: Int = 0,
) raises:
    """`output[m x n] = k(x[m x d], y[n x d])`, row-major, on the device.

    `is_self` is sklearn's `Y is None` and reaches exactly one kernel
    (`gp_white_kernel`); it is a caller's structural statement about whether
    `x` and `y` are the same rows, never a coordinate test (DEVIATION 1762).

    `stack` must hold at least `gp_kernel_stack_floats(m, n)` floats. The
    postfix list is walked ONCE, in order: a leaf launches into stack slot
    `sp` and pushes, an operator launches into slot `sp - 2` reading slot
    `sp - 1` and pops. `gp_kernel_stack_depth` has already refused any
    expression that would exceed `GP_MAX_STACK`, so no launch below can
    address past the buffer.

    ASYNCHRONOUS except for the trace record, which drains by construction
    (`core/identity_trace.mojo` rule 4). The caller keeps every buffer alive
    past its own `ctx.synchronize()`.

    `tag` is the single card stage this evaluation records, over the FINAL
    matrix. Per-node stages are deliberately NOT recorded: the tag-uniqueness
    invariant would make the stage list a function of the kernel expression,
    so two runs of one program with two kernels would produce cards a differ
    cannot align. `gaussian_process/README.md` carries that under WHAT IS
    OWED, with the fix (a per-node tag derived from the node index, the way
    `chol_panel_tag` derives one from the panel index).
    """
    # DEVIATION 2487: borrowed inputs may share the same allocation.
    # Sub-buffers are views; kernels only read these two operands.
    var x = x_input.create_sub_buffer[DType.float32](0, len(x_input))
    var y = y_input.create_sub_buffer[DType.float32](0, len(y_input))
    if m <= 0 or n <= 0 or d <= 0:
        raise Error(
            "gp_kernel_matrix: m, n and d must all be positive, got "
            + String(m)
            + ", "
            + String(n)
            + ", "
            + String(d)
        )
    if elem_tpb <= 0:
        raise Error("gp_kernel_matrix: elem_tpb must be positive")
    gp_validate_kernel(spec, d)
    if len(output) < m * n:
        raise Error(
            "gp_kernel_matrix: the output buffer holds "
            + String(len(output))
            + " floats, an "
            + String(m)
            + " x "
            + String(n)
            + " matrix needs "
            + String(m * n)
        )
    if len(stack) < gp_kernel_stack_floats(m, n):
        raise Error(
            "gp_kernel_matrix: the operand stack holds "
            + String(len(stack))
            + " floats and this shape needs "
            + String(gp_kernel_stack_floats(m, n))
            + ". Sizing it for one expression and evaluating another is an"
            " output-of-bounds write a small shape will not show you; use"
            " gp_kernel_stack_floats"
        )

    if distribute:
        var setting = device_plan_setting("MOJOLEARN_GP_DEVICE_COUNT")
        if setting != "" and setting != "1":
            var count = Int(setting)
            # fast-refusals (2026-12-07): the refusal outside IDENTICAL is gone;
            # the device-range refusal keeps its IDENTICAL words unchanged. Each
            # owner evaluates its own rows with this function on one device.
            if count < 1 or count > 64:
                raise Error(String(_GP_DEVICE_RANGE_TEXT))
            if sabotage != GP_SAB_NONE:
                raise Error("parallel GP does not execute sabotage probes")
            _gp_rows(ctx, output, x, y, dls, m, n, d, spec, is_self, elem_tpb, count)
            trace.record_device(ctx, tag, output, m * n)
            return

    var cells = m * n
    var grid = (cells + elem_tpb - 1) // elem_tpb
    var sab_kernels = gp_sabotage_touches_kernel_matrix(sabotage)
    var sqrt3 = gp_sqrt3()
    var sqrt5 = gp_sqrt5()
    var self_flag = Int32(1) if is_self else Int32(0)

    # GP_IDN_PRESCALE: one scaled copy of each operand, rewritten per leaf
    # (the launches of one leaf are queued before the next leaf's rewrite,
    # on one stream). Sabotage arms keep the divide inside the cell.
    var pre = False
    comptime if GP_IDN_PRESCALE:
        pre = not sab_kernels
    var xs = ctx.enqueue_create_buffer[DType.float32](m * d if pre else 1)
    var ys = ctx.enqueue_create_buffer[DType.float32](n * d if pre else 1)

    var sp = 0
    for t in range(len(spec.kinds)):
        var kind = Int(spec.kinds[t])
        if kind == GP_K_SUM or kind == GP_K_PROD:
            var lhs = stack.create_sub_buffer[DType.float32](
                (sp - 2) * cells, cells
            )
            var rhs = stack.create_sub_buffer[DType.float32](
                (sp - 1) * cells, cells
            )
            var is_prod = Int32(1) if kind == GP_K_PROD else Int32(0)
            if sab_kernels:
                ctx.enqueue_function[sabotage_combine_kernel](
                    lhs.unsafe_ptr(),
                    rhs.unsafe_ptr(),
                    Int32(cells),
                    is_prod,
                    Int32(sabotage),
                    grid_dim=(grid, 1, 1),
                    block_dim=(elem_tpb, 1, 1),
                )
            else:
                ctx.enqueue_function[gp_combine_kernel](
                    lhs.unsafe_ptr(),
                    rhs.unsafe_ptr(),
                    Int32(cells),
                    is_prod,
                    grid_dim=(grid, 1, 1),
                    block_dim=(elem_tpb, 1, 1),
                )
            _ = lhs^
            _ = rhs^
            sp -= 1
            continue
        if kind == GP_K_POW:
            var top = stack.create_sub_buffer[DType.float32]((sp - 1) * cells, cells)
            gp_pow_launch(ctx, gp_any(top), cells, spec.params[t], elem_tpb)
            _ = top^
            continue

        var slot = stack.create_sub_buffer[DType.float32](sp * cells, cells)
        if kind == GP_K_CONST:
            ctx.enqueue_function[gp_const_kernel](
                slot.unsafe_ptr(),
                Int32(cells),
                spec.params[t],
                grid_dim=(grid, 1, 1),
                block_dim=(elem_tpb, 1, 1),
            )
        elif kind == GP_K_WHITE:
            ctx.enqueue_function[gp_white_kernel](
                slot.unsafe_ptr(),
                Int32(m),
                Int32(n),
                spec.params[t],
                self_flag,
                Int32(global_row_start),
                grid_dim=(grid, 1, 1),
                block_dim=(elem_tpb, 1, 1),
            )
        elif kind < GP_K_SUM:
            # RBF and MATERN (lane chem-graph-4: the one compare that sends the
            # fingerprint leaves past this branch)
            var lsview = dls.create_sub_buffer[DType.float32](
                Int(spec.ls_off[t]), Int(spec.ls_len[t])
            )
            if pre:
                ctx.enqueue_function[gp_prescale_kernel](
                    xs.unsafe_ptr(), x.unsafe_ptr(), lsview.unsafe_ptr(),
                    Int32(m), Int32(d), spec.ls_len[t],
                    grid_dim=((m * d + elem_tpb - 1) // elem_tpb, 1, 1),
                    block_dim=(elem_tpb, 1, 1),
                )
                ctx.enqueue_function[gp_prescale_kernel](
                    ys.unsafe_ptr(), y.unsafe_ptr(), lsview.unsafe_ptr(),
                    Int32(n), Int32(d), spec.ls_len[t],
                    grid_dim=((n * d + elem_tpb - 1) // elem_tpb, 1, 1),
                    block_dim=(elem_tpb, 1, 1),
                )
                if kind == GP_K_RBF:
                    ctx.enqueue_function[gp_rbf_kernel](
                        slot.unsafe_ptr(), xs.unsafe_ptr(), ys.unsafe_ptr(), lsview.unsafe_ptr(),
                        Int32(m), Int32(n), Int32(d), Int32(0),
                        grid_dim=(grid, 1, 1),
                        block_dim=(elem_tpb, 1, 1),
                    )
                else:
                    var nu_pre = gp_matern_nu_selector(spec.params[t])
                    if nu_pre == GP_NU_GENERAL:
                        gp_matern_nu_launch(ctx, gp_any(slot), gp_any(xs), gp_any(ys), gp_any(lsview), m, n, d,
                                            Int32(0), spec.params[t], elem_tpb)
                    else:
                        ctx.enqueue_function[gp_matern_kernel](
                            slot.unsafe_ptr(), xs.unsafe_ptr(), ys.unsafe_ptr(), lsview.unsafe_ptr(),
                            Int32(m), Int32(n), Int32(d), Int32(0), Int32(nu_pre), sqrt3, sqrt5,
                            grid_dim=(grid, 1, 1),
                            block_dim=(elem_tpb, 1, 1),
                        )
            elif kind == GP_K_RBF:
                if sab_kernels:
                    ctx.enqueue_function[sabotage_rbf_kernel](
                        slot.unsafe_ptr(),
                        x.unsafe_ptr(),
                        y.unsafe_ptr(),
                        lsview.unsafe_ptr(),
                        Int32(m),
                        Int32(n),
                        Int32(d),
                        spec.ls_len[t],
                        Int32(sabotage),
                        grid_dim=(grid, 1, 1),
                        block_dim=(elem_tpb, 1, 1),
                    )
                else:
                    ctx.enqueue_function[gp_rbf_kernel](
                        slot.unsafe_ptr(),
                        x.unsafe_ptr(),
                        y.unsafe_ptr(),
                        lsview.unsafe_ptr(),
                        Int32(m),
                        Int32(n),
                        Int32(d),
                        spec.ls_len[t],
                        grid_dim=(grid, 1, 1),
                        block_dim=(elem_tpb, 1, 1),
                    )
            else:
                var nu_sel = gp_matern_nu_selector(spec.params[t])
                if nu_sel == GP_NU_GENERAL:
                    gp_matern_nu_launch(ctx, gp_any(slot), gp_any(x), gp_any(y), gp_any(lsview), m, n, d,
                                        spec.ls_len[t], spec.params[t], elem_tpb)
                elif sab_kernels:
                    ctx.enqueue_function[sabotage_matern_kernel](
                        slot.unsafe_ptr(),
                        x.unsafe_ptr(),
                        y.unsafe_ptr(),
                        lsview.unsafe_ptr(),
                        Int32(m),
                        Int32(n),
                        Int32(d),
                        spec.ls_len[t],
                        Int32(nu_sel),
                        sqrt3,
                        sqrt5,
                        Int32(sabotage),
                        grid_dim=(grid, 1, 1),
                        block_dim=(elem_tpb, 1, 1),
                    )
                else:
                    ctx.enqueue_function[gp_matern_kernel](
                        slot.unsafe_ptr(),
                        x.unsafe_ptr(),
                        y.unsafe_ptr(),
                        lsview.unsafe_ptr(),
                        Int32(m),
                        Int32(n),
                        Int32(d),
                        spec.ls_len[t],
                        Int32(nu_sel),
                        sqrt3,
                        sqrt5,
                        grid_dim=(grid, 1, 1),
                        block_dim=(elem_tpb, 1, 1),
                    )
            _ = lsview^
        elif gp_leaf_is_table(kind):
            # lane w737: the raw rows; the hyperparameters from the node's table entries
            var table = dls.create_sub_buffer[DType.float32](Int(spec.ls_off[t]), Int(spec.ls_len[t]))
            gp_leaf_launch(ctx, gp_any(slot), gp_any(x), gp_any(y), gp_any(table), m, n, d, spec, t, elem_tpb)
            _ = table^
        else:
            # GP_K_TANIMOTO / GP_K_MINMAX (gp_kernel_stack_depth refused every
            # other kind): the raw rows, the variance from the node
            ctx.enqueue_function[gp_fp_kernel](
                slot.unsafe_ptr(),
                x.unsafe_ptr(),
                y.unsafe_ptr(),
                Int32(m),
                Int32(n),
                Int32(d),
                Int32(1) if kind == GP_K_MINMAX else Int32(0),
                spec.params[t],
                grid_dim=(grid, 1, 1),
                block_dim=(elem_tpb, 1, 1),
            )
        _ = slot^
        sp += 1

    var root = stack.create_sub_buffer[DType.float32](0, cells)
    ctx.enqueue_function[gp_copy_kernel](
        output.unsafe_ptr(),
        root.unsafe_ptr(),
        Int32(cells),
        grid_dim=(grid, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    _ = root^
    if pre:
        # the scaled copies are this call's own: drain before they go
        ctx.synchronize()
    _ = xs^
    _ = ys^
    trace.record_device(ctx, tag, output, cells)


def gp_predictive_variance(
    ctx: DeviceContext,
    mut var_out: DeviceBuffer[DType.float32],
    mut std_out: DeviceBuffer[DType.float32],
    mut clamped: DeviceBuffer[DType.int32],
    mut v: DeviceBuffer[DType.float32],
    n_train: Int,
    n_star: Int,
    kss: Float32,
    mut trace: IdentityTrace,
    elem_tpb: Int = GP_ELEM_TPB,
    sabotage: Int = GP_SAB_NONE,
) raises:
    """`gp_variance_kernel`, launched. Records `gp.var`, `gp.clamped` and
    `gp.std`, in that order, so a divergence lands on the stage that moved
    rather than on the answer.

    `v` is `n_train x n_star` row-major: the SAME buffer and the SAME
    orientation `trsm_lower` wrote its solution into, so nothing is
    transposed between the solve and the fold.
    """
    if n_train <= 0 or n_star <= 0:
        raise Error(
            "gp_predictive_variance: n_train and n_star must be positive,"
            " got "
            + String(n_train)
            + ", "
            + String(n_star)
        )
    if elem_tpb <= 0:
        raise Error("gp_predictive_variance: elem_tpb must be positive")
    if len(v) < n_train * n_star:
        raise Error(
            "gp_predictive_variance: the solve buffer holds "
            + String(len(v))
            + " floats, "
            + String(n_train)
            + " x "
            + String(n_star)
            + " needs "
            + String(n_train * n_star)
        )
    var grid = (n_star + elem_tpb - 1) // elem_tpb
    if gp_sabotage_touches_variance(sabotage):
        ctx.enqueue_function[sabotage_variance_kernel](
            var_out.unsafe_ptr(),
            std_out.unsafe_ptr(),
            clamped.unsafe_ptr(),
            v.unsafe_ptr(),
            Int32(n_train),
            Int32(n_star),
            kss,
            Int32(sabotage),
            grid_dim=(grid, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
    else:
        comptime if GP_IDN_VAR_SEG:
            ctx.enqueue_function[gp_variance_seg_kernel](
                var_out.unsafe_ptr(),
                std_out.unsafe_ptr(),
                clamped.unsafe_ptr(),
                v.unsafe_ptr(),
                Int32(n_train),
                Int32(n_star),
                kss,
                grid_dim=((n_star + GP_VAR_PTS - 1) // GP_VAR_PTS, 1, 1),
                block_dim=(GP_VAR_PTS, GP_VAR_SEGS, 1),
            )
        else:
            ctx.enqueue_function[gp_variance_kernel](
                var_out.unsafe_ptr(),
                std_out.unsafe_ptr(),
                clamped.unsafe_ptr(),
                v.unsafe_ptr(),
                Int32(n_train),
                Int32(n_star),
                kss,
                grid_dim=((n_star + elem_tpb - 1) // elem_tpb, 1, 1),
                block_dim=(elem_tpb, 1, 1),
            )
    trace.record_device(ctx, "gp.var", var_out, n_star)
    trace.record_device(ctx, "gp.clamped", clamped, n_star)
    trace.record_device(ctx, "gp.std", std_out, n_star)


@fieldwise_init
struct GPRowShard(Movable):
    var ctx: DeviceContext
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var ls: DeviceBuffer[DType.float32]
    var output: DeviceBuffer[DType.float32]
    var stack: DeviceBuffer[DType.float32]
    var first: Int
    var rows: Int

    def __deinit__(deinit self):
        _ = self.x^
        _ = self.y^
        _ = self.ls^
        _ = self.output^
        _ = self.stack^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^


def _gp_rows(ctx: DeviceContext, mut output: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32], mut y: DeviceBuffer[DType.float32],
    mut ls: DeviceBuffer[DType.float32], m: Int, n: Int, d: Int,
    spec: GPKernelSpec, is_self: Bool, tpb: Int, count: Int,
) raises:
    """Disjoint covariance rows with original expression and feature order.

    WhiteKernel's structural diagonal uses the original global row index.
    The Cholesky/solve/likelihood and predictive variance remain on the root.
    Full covariance and root expression workspace still have to fit there.

    THE NEGATIVE CONTROL. `-D MOJOLEARN_GP_PARALLEL_SABOTAGE=1` makes every
    owner above rank 0 read its covariance rows one row early. `active` is
    `min(count, m)`, so `first >= 1` whenever `rank >= 1`; `rows`, the shard
    allocations, the global row index handed to `gp_kernel_matrix` and the
    write-back offset are all unchanged, so nothing but the coordinates
    measured moves. It is a `comptime if`, so no production bit can move, and
    it is INERT AT ONE DEVICE, which is what makes a moved `par-gp` cell
    attributable to the define rather than to the second device. Owed a
    two-device column (`MOJOLEARN_PAR_DEVICES=0,1`); no host binding restates
    this driver, and `parallel_gaussian_process`'s CPU route is the CLASS
    shards of `par-gpc-fit`, not these row shards.
    """
    ctx.synchronize()
    var active = min(count, m)
    var shards = List[GPRowShard]()
    var seen = List[Int]()  # the device of each rank so far (driver_device_ctx_on)
    for rank in range(active):
        var first = m * rank // active
        var rows = m * (rank + 1) // active - first
        var source = first
        comptime if is_defined["MOJOLEARN_GP_PARALLEL_SABOTAGE"]():
            # Check-only arm: later owners read their covariance rows one row
            # early. `rows` and `shard.first` (the global row index WhiteKernel's
            # structural diagonal uses, and the write-back offset) are unchanged,
            # so no length and no validation moves.
            if rank > 0:
                source = first - 1
        var device = driver_device_ctx_on(device_plan_device(rank), seen)
        var xv = x.create_sub_buffer[DType.float32](source * d, rows * d)
        var yv = y.create_sub_buffer[DType.float32](0, n * d)
        var local_x = peer_clone(ctx, device, xv)
        var local_y = peer_clone(ctx, device, yv)
        var local_ls = peer_clone(ctx, device, ls)
        var out = device.enqueue_create_buffer[DType.float32](rows * n)
        var stack = device.enqueue_create_buffer[DType.float32](gp_kernel_stack_floats(rows, n))
        device.synchronize()
        shards.append(GPRowShard(device^, local_x^, local_y^, local_ls^, out^, stack^, first, rows))
    # These calls enqueue only; no trace or synchronization joins one device
    # before the other device's original expression kernels are submitted.
    for rank in range(active):
        ref shard = shards[rank]
        var trace = IdentityTrace.disabled()
        gp_kernel_matrix(shard.ctx, shard.output, shard.x, shard.y, shard.ls, shard.stack,
                         shard.rows, n, d, spec, is_self, trace, "parallel.gp",
                         tpb, GP_SAB_NONE, False, shard.first)
    for rank in range(active):
        ref shard = shards[rank]
        var destination = output.create_sub_buffer[DType.float32](shard.first * n, shard.rows * n)
        shard.output.enqueue_copy_to(destination)
        shard.ctx.synchronize()
    ctx.synchronize()
    _ = shards^  # the copies above run on the root's queue: past its wait
