# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""cuML's `KernelDensity`: the six log-kernels, their norms, the logsumexp.

Reference: `python/cuml/cuml/neighbors/kernel_density.py` (cuML
`00094f7`, the 25.08 Python layer: `*_log_kernel` at `:43-99`,
`logVn`/`logSn`/`norm_log_probabilities` at `:112-141`,
`logsumexp_kernel` at `:144-156`, `KernelDensity.fit` at `:220-262`,
`KernelDensity.score_samples` at `:264-363`). Five
numbered departures: DEVIATIONS 600-602 (below), 603 (`logsumexp_kernel`)
and 604 (the refusals above `kde_float32_min`).

WHY THE 25.08 PYTHON FILE AND NOT THE 26.08 C++
------------------------------------------------
The brief names cuML v26.08's `cpp/src/kde/kde.cu`. That file is 83 lines
and does ONE thing: it casts the enums and calls
`cuvs::distance::kde(...)` (`kde.cu:45-55`); the Cython
`kernel_density.pyx` (26.08) validates and forwards. The algorithm itself
lives in cuVS 26.08, and the cuVS checkout this tree is pinned to
(`CONTRIBUTING.md` (Algorithms and references): `upstream/cuvs` at `94c2819`, 25.08) predates it
and has no `kde`. The 25.08 cuML Python file above IS the algorithm the
26.08 fused kernel was written to reproduce -- the same six log-kernels
with the same `FLOAT_MIN` sentinel, the same normalization, the same
per-row logsumexp -- and is the version read symbol by symbol here.
`kde/impl/kde.mojo` carries the 26.08 entry's shape (enum values,
signature, `sum_weights` passed in) over this algorithm. When cuVS 26.08
is cloned the fused kernel is the next implementation; `kde/NOT_IMPLEMENTED.tsv` names it.

THE SIX LOG-KERNELS, WITH THE REFERENCE CUPY SEMANTICS
----------------------------------------------------------
The reference kernels are `cp.fuse` elementwise functions over a float32 distance
matrix with Python-float `h`. Three things about them are not obvious and
are kept ON PURPOSE (sklearn's `_binary_tree.pxi:377-414` differs on all
three, and sklearn is the oracle for SEMANTICS, not bits):

1. **The sentinel is `np.finfo(float32).min`, not `-inf`.** `tophat`,
   `epanechnikov`, `linear`, `cosine` write `-3.4028235e38` outside the
   support (`:55`, `:66`, `:85`, `:96`), sklearn writes `NEG_INF`. A query
   outside every training point's support therefore scores about
   `-3.4e38`, not `-inf`. Same sign, both "zero density".
2. **A bool-times-float product, so a kernel that is 1 inside the support
   stores `-0.0`, not `+0.0`.** `tophat` is `(x >= h) * FLOAT_MIN`, and
   for `x < h` that is `0.0 * (-3.4e38) = -0.0` under IEEE. The row max
   below therefore sees `-0.0`. IDENTITY_PATHS row 13 asks how `-0.0` and
   `+0.0` are ordered; the answer is in `logsumexp_kernel`'s docstring,
   and `kde/checks/kde_check.mojo::check_kde_zero_sign_cannot_leak`
   proves it cannot reach the output.
3. **`log(0)` is avoided by `maximum(z, 1e-30)`** (`:62`, `:81`, `:92`),
   and the support test is applied AFTER the log as another bool product:
   `y = (x < h) * log(z); y += (x >= h) * FLOAT_MIN`. For `x >= h` that is
   `(+/-0.0) + FLOAT_MIN = FLOAT_MIN` exactly; for `x < h` it is `log(z) +
   (-0.0) = log(z)`. The branches below are that product, resolved.

The whole thing is FLOAT32 (DEVIATION 600, below): their numba
`logsumexp_kernel` accumulates `sum = 0.0` in float64 and writes a float64
`log_probabilities`; Metal has no float64 on the device, so this implementation is
float32 end to end and the Float64 host reference in
`kde/checks/kde_oracle.mojo` measures what that costs.

============ DEVIATION 600 (2026-08-23): FLOAT32 END TO END ============
REFERENCE: `distances` is float32 (cuML casts the inputs, `fit:248`), the
log-kernels are float32, but `logsumexp_kernel` (`:144-156`) sums
`math.exp(float32)` into a float64 `sum`, `log_probabilities` is
`cp.zeros(n)` = float64, and the two normalizations (`:343`, `:356`) are
float64 host scalars subtracted from it.
HERE: float32 throughout -- the exp sum, the `log(sum) + max`, the two
subtractions -- because this library's device target set has no float64
(`mojolearn hardware limits`: Apple has none on device) and one source
serves every vendor. MEASURED: `check_kde_oracle_vs_float64` prints the
largest |float32 - float64| over the fixture per kernel and metric; the
gate is a tolerance, and the Float64 reference is sklearn's `-inf`
formulation, not theirs. Where their sentinel (`-3.4e38`) stands in for
`-inf` the Float64 reference is `-inf` and the comparison is skipped by
name.

============ DEVIATION 601 (2026-08-23): THE NORMALIZATION CONSTANT UNDER
============ IDENTICAL IS A FLOAT32 CONSTRUCTION, NOT A HOST libm CALL ====
REFERENCE: `norm_log_probabilities` (`:112-141`) is host float64 through
`np.log` and `math.lgamma`.
HERE, FAST: the same formulas, host float64 through `std.math.log`, cast
to float32 once (`log_kernel_norm_fast`). `lgamma` is NOT `std.math.lgamma`:
that is an external call into the platform libm, and a shipped binding may
import no platform math (packaging/portable_math/wheel.py refused the 0.8.19
macOS FAST `_mojolearn_estimators.so` for exactly this import, 2026-09-25).
Every `lgamma` argument here is an integer or a half-integer; FAST takes the
product's one float64 log-gamma (core/special_d64.mojo `sd_gammaln`,
`_lgamma_half_fast`): no libm, float64 precision.
HERE, IDENTICAL: a host libm's `log` and `lgamma` are not one arithmetic
across hosts (IDENTITY_PATHS row 18's class: cross-vendor is cross-HOST).
So under IDENTICAL the constant is built from `identical_log` over float32,
every `a*b+c` an `identical_mul_add`, and `lgamma` is the product's one
float64 log-gamma (`sd_gammaln`: binary64 words, the same bits on every
host), rounded once to float32 (`_lgamma_half_identical`; lane w530-t1,
2026-12-20: it was the float32 sum of logs of the Gamma recurrence, about
`d/2` roundings; the HAND-OFF that asked for a portable float64 log-gamma
is done). MEASURED by `check_kde_log_norm_closed_form`, which prints
|IDENTICAL - float64 closed form| per kernel and `d` and asserts a
tolerance. What is purchased is that the constant is the same bits on
every host.
"""
from std.math import log, pi, sqrt
from std.memory import bitcast
from kde.kde_power_words import kde_is_power_metric
from core.d64_words import D64_HALF, dv, dmul, dfrom_int
from core.special_d64 import sd_gammaln, sd_round_f32  # lane w530-t1: the one float64 log-gamma
from core.accelerator_target import TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU

# TOMBSTONE: MOJOLEARN_C52_PAIR_ROWS (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel (non-owner; owner expdel2-07-base); code recoverable at c48de5dbfd.
# Restore: git apply experiments/removed/MOJOLEARN_C52_PAIR_ROWS.expdel2-19-kernel.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_KDE_DIRECT_DISTANCE (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel (non-owner; owner expdel2-05-base); code recoverable at 8ea09dd4a4.
# Restore: git apply experiments/removed/MOJOLEARN_KDE_DIRECT_DISTANCE.expdel2-19-kernel.patch; record in docs/TOMBSTONES.md.
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation

from max.gpu.host import DeviceBuffer, DeviceContext
from kde.impl.chunk_workspace import KdeChunkWorkspace
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from core.device_fold import host_sum_f32_fixed
from core.identity_trace import IdentityTrace
from kde.impl.distance.distance import pairwise_distance
from kde.impl.distance.distance_ops import (
    DIST_COSINE_EXPANDED,
    DIST_L1,
    DIST_L2_EXPANDED,
    DIST_L2_SQRT_UNEXPANDED,
    DIST_L2_UNEXPANDED,
    DIST_LINF,
    DIST_LP_UNEXPANDED,
    PAIRWISE_ELEM_TPB,
)
from neighbors.impl.distance.detail.distance_ops import (
    cosine_zero_norm_row,
    cosine_zero_norm_row_ptr,
    validate_metric_arg,
)
# lane w530-t5 (2026-12-20): every row kernel's term exp(v - max) and its finish max + log(s) are core/lse_line.mojo's
# (lse_exp, lse_finish: the same statements, so no word moves); the loops, chunks and fold orders stay this file's.
from core.lse_line import lse_exp, lse_finish
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    ftz,
    ftz_simd,
    identical_cos,
    identical_exp,
    identical_log,
    identical_mul_add,
    identical_mul_add_simd,
    identical_sqrt,
)
from neighbors.impl.distance.detail.distance_cells import l2_unexp_core_simd  # the one distance body (audit w530-t3a)

# ---------------------------------------------------------------------------
# `VALID_KERNELS` (`kernel_density.py:31-38`) with the 26.08 enum's values
# (`cuml/neighbors/kde.hpp:17-24`: Gaussian 0 ... Cosine 5).
# ---------------------------------------------------------------------------
comptime KDE_KERNEL_GAUSSIAN = 0
comptime KDE_KERNEL_TOPHAT = 1
comptime KDE_KERNEL_EPANECHNIKOV = 2
comptime KDE_KERNEL_EXPONENTIAL = 3
comptime KDE_KERNEL_LINEAR = 4
comptime KDE_KERNEL_COSINE = 5
comptime KDE_N_KERNELS = 6

#: `np.finfo(np.float32).min` = -3.4028234663852886e+38, bits 0xFF7FFFFF.
comptime KDE_FLOAT32_MIN_BITS: UInt32 = 0xFF7FFFFF
#: The `1e-30` floor under the log (`:62`, `:81`, `:92`), as float32.
comptime KDE_LOG_FLOOR = Float32(1e-30)

# ============ DEVIATION 604 (2026-08-23): INPUTS WHOSE FLOAT32 ARITHMETIC IS
# ============ NaN ARE REFUSED BY NAME BEFORE ANY LAUNCH ==================
# REFERENCE: `fit`/`score_samples` (`:220-363`) validate `bandwidth > 0`, the
# kernel and metric names, `sample_weight.min() > 0` and its length; the
# data is `input_to_cuml_array` with no finiteness check, so a NaN or an
# infinity in X, a subnormal or infinite weight, a bandwidth whose square
# underflows, or a row norm that overflows in the expanded `sqeuclidean`
# identity all flow to the device and come back as NaN (or, for the
# subnormals, as a column-dependent value: `log(1e-40)` is -92 where
# denormals are kept and -inf where they flush).
# HERE: REFUSED BY NAME on the host before a buffer is uploaded. The
# reason is IDENTITY_PATHS row 39's FACT 2: every stage of this estimator
# is recorded on the card (`kde.dists` ... `kde.scores`) and a COMPUTED
# NaN carries the vendor's payload, so it can never be allowed to reach a
# recorded stage; refusing the input is the guard that costs no bit on
# any legal input. scikit-learn (the semantics oracle) refuses non-finite
# X the same way (`validate_data`: "Input X contains NaN" / "infinity").
# The four rules, each naming the offending parameter and position:
#   (1) `X` / `X_query` finite (no NaN, no +-inf);
#   (2) `metric='sqeuclidean'` only: every |x| < 2^63 / sqrt(n_features),
#       so `||x||^2`, `||y||^2`, their sum and `2 x.y` stay below 2^128
#       and the expanded identity cannot form `inf - inf` (the unexpanded
#       metrics saturate to +inf and never NaN, so they carry no bound);
#   (3) `bandwidth >= 2^-63`, so `h*h` and `2*h*h` are normal float32;
#   (4) `sample_weight` normal and finite (>= 2^-126, < inf).
# MEASURED: `check_kde_nan_cannot_reach_a_stage` drives each rule and the
# `check_kde_refusals` table gained them. DEVIATION 603 (in
# `logsumexp_kernel`) covers the one NaN a legal finite input can still
# compute after these: a row whose every log-kernel is -inf.
# ==========================================================================
comptime KDE_MIN_BANDWIDTH = Float32(1.0842021724855044e-19)  # 2^-63
comptime KDE_FLOAT32_MIN_NORMAL = Float32(1.1754943508222875e-38)  # 2^-126
comptime KDE_INF_BITS: UInt32 = 0x7F800000

#: SCHEDULING. `KDE_ELEM_TPB` is the one-thread-per-cell width of the
#: elementwise kernels, `KDE_LSE_TPB` the one-thread-per-ROW width of the
#: logsumexp. Neither moves a bit; `kde_check` varies both.
comptime KDE_ELEM_TPB = PAIRWISE_ELEM_TPB
comptime KDE_LSE_TPB = 128


def kde_float32_min() -> Float32:
    return bitcast[DType.float32](KDE_FLOAT32_MIN_BITS)


def kde_inf() -> Float32:
    return bitcast[DType.float32](KDE_INF_BITS)


def kde_validate_data(
    x: List[Float32], n_rows: Int, n_features: Int, metric: Int, what: String
) raises:
    """DEVIATION 604, rules (1) and (2): `x` (row-major `n_rows x
    n_features`, named `what` in the message) must be finite, and under
    `sqeuclidean` every |value| must be below `2^63 / sqrt(n_features)`.
    Host-only; no device bit depends on it. A NaN is found by `v != v`.

    DEVIATION 553 (2026-09-01), rule (5), COSINE ONLY: no row may be all
    zeros. `cosine.cuh:86` divides by `||x|| * ||y||` with no guard, so a
    zero row makes the whole of that row's distances NaN, and a NaN then
    enters a top-k or a log-kernel where nothing looks at it again. The
    argument and the two different wrong answers the two selectors give
    are in `neighbors/impl/distance/detail/distance_ops.mojo`'s module
    docstring. Refusing is the correct behaviour for an undefined input,
    which is the one case a refusal is still right."""
    if len(x) != n_rows * n_features:
        raise Error(
            "kde: " + what + " has " + String(len(x)) + " values, expected "
            + String(n_rows * n_features)
        )
    if metric == DIST_COSINE_EXPANDED:
        var zr = cosine_zero_norm_row(x, n_rows, n_features)
        if zr >= 0:
            raise Error(
                "kde: metric='cosine' but " + what + " row " + String(zr)
                + " is all zeros; cosine distance divides by ||x|| and is"
                " undefined at the origin; drop the zero rows or use another metric"
            )
    var bound = Float32(0.0)
    var bounded = metric == DIST_L2_EXPANDED
    if bounded:
        # 2^63 / sqrt(d), formed in float64 on the host (a threshold, not
        # a certified value).
        bound = Float32(9.223372036854775808e18 / sqrt(Float64(n_features)))
    for i in range(n_rows * n_features):
        var v = x[i]
        if v != v or v == kde_inf() or v == -kde_inf():
            raise Error(
                "kde: " + what + " contains " + ("NaN" if v != v else "infinity")
                + " at row " + String(i // n_features) + ", column "
                + String(i % n_features) + "; remove or impute it first"
            )
        if bounded and abs(v) >= bound:
            raise Error(
                "kde: metric='sqeuclidean' needs |" + what + "| < 2^63/sqrt("
                + String(n_features) + ") so the expanded identity cannot form"
                " inf - inf; row " + String(i // n_features) + ", column "
                + String(i % n_features) + " is " + String(v)
                + "; rescale the data or use metric='euclidean'"
            )


# ---------------------------------------------------------------------------
# DEVIATION 2660 (2026-09-11): DEVIATION 604'S DATA RULES OVER THE CALLER'S
# MEMORY, BLOCK SCREENED
# ---------------------------------------------------------------------------
# REFERENCE: cuML's `fit` and `score_samples` read the caller's array in place
# (`input_to_cuml_array`); no host copy.
# OURS BEFORE: `kde_score_samples_binding` copied X and the queries into two
# `List`s (36 to 54 ms at 100,000 x 220 on the H100), then
# `kde_validate_data` walked every value with an early-exit loop that does
# not vectorize (39 ms), then `_upload` copied the List again into pinned
# memory.
# OURS NOW: `kde_validate_data_ptr` takes the caller's pointer. Blocks of
# `KDE_VALIDATE_W` values are screened with one mask each: an exponent field
# of all ones (exactly the values where `v != v or v == inf or v == -inf`),
# and under sqeuclidean `abs(v) >= bound`. The first block that screens
# positive, and the tail, run `kde_validate_data`'s own per-value loop from
# that block's first index, so the refusal names the same first value, in
# the same words, as before. Host-only, no device bit depends on it; the
# score bits are unchanged because the uploaded values are the caller's.
# The cosine zero-row rule (DEVIATION 553) runs first, as before, through
# `cosine_zero_norm_row_ptr`. The length rule is the caller's: the pointer
# entry runs after `kde_fit_validate` and the `n_query` check, so both
# dimensions are positive and the span is `n_rows * n_features` by
# construction. Gate: `kde/checks/kde_check.mojo::check_kde_host_ptr_equals_list`.
comptime KDE_VALIDATE_W = 16


def kde_validate_data_ptr(
    x: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    metric: Int,
    what: String,
) raises:
    """DEVIATION 2660: `kde_validate_data` over a host pointer, same rules,
    same first refusal, same message."""
    if n_rows <= 0 or n_features <= 0:
        raise Error(
            "kde: " + what + " must have positive dimensions, got "
            + String(n_rows) + " x " + String(n_features)
        )
    if metric == DIST_COSINE_EXPANDED:
        var zr = cosine_zero_norm_row_ptr(x, n_rows, n_features)
        if zr >= 0:
            raise Error(
                "kde: metric='cosine' but " + what + " row " + String(zr)
                + " is all zeros; cosine distance divides by ||x|| and is"
                " undefined at the origin; drop the zero rows or use another metric"
            )
    var bound = Float32(0.0)
    var bounded = metric == DIST_L2_EXPANDED
    if bounded:
        bound = Float32(9.223372036854775808e18 / sqrt(Float64(n_features)))
    var n = n_rows * n_features
    var expm = SIMD[DType.uint32, KDE_VALIDATE_W](UInt32(0x7F800000))
    var one = SIMD[DType.uint32, KDE_VALIDATE_W](UInt32(1))
    var zero = SIMD[DType.uint32, KDE_VALIDATE_W](UInt32(0))
    var boundv = SIMD[DType.float32, KDE_VALIDATE_W](bound)
    var i = 0
    var body = n - n % KDE_VALIDATE_W
    while i < body:
        var v = x.unsafe_load[width=KDE_VALIDATE_W](i)
        var hit = (bitcast[DType.uint32](v) & expm).eq(expm).select(one, zero).reduce_max()
        if bounded:
            hit = hit | abs(v).ge(boundv).select(one, zero).reduce_max()
        if hit != UInt32(0):
            break
        i += KDE_VALIDATE_W
    # The screened-positive block (if any) and the tail, value by value in
    # `kde_validate_data`'s order and words.
    while i < n:
        var v = x.unsafe_load(i)
        if v != v or v == kde_inf() or v == -kde_inf():
            raise Error(
                "kde: " + what + " contains " + ("NaN" if v != v else "infinity")
                + " at row " + String(i // n_features) + ", column "
                + String(i % n_features) + "; remove or impute it first"
            )
        if bounded and abs(v) >= bound:
            raise Error(
                "kde: metric='sqeuclidean' needs |" + what + "| < 2^63/sqrt("
                + String(n_features) + ") so the expanded identity cannot form"
                " inf - inf; row " + String(i // n_features) + ", column "
                + String(i % n_features) + " is " + String(v)
                + "; rescale the data or use metric='euclidean'"
            )
        i += 1


def kernel_from_name(name: String) raises -> Int:
    """`VALID_KERNELS`; anything else RAISES with the name
    (`KernelDensity.__init__:211-212`)."""
    if name == "gaussian":
        return KDE_KERNEL_GAUSSIAN
    if name == "tophat":
        return KDE_KERNEL_TOPHAT
    if name == "epanechnikov":
        return KDE_KERNEL_EPANECHNIKOV
    if name == "exponential":
        return KDE_KERNEL_EXPONENTIAL
    if name == "linear":
        return KDE_KERNEL_LINEAR
    if name == "cosine":
        return KDE_KERNEL_COSINE
    raise Error("invalid kernel: '" + name + "'")


def kernel_name(kernel: Int) -> String:
    if kernel == KDE_KERNEL_GAUSSIAN:
        return String("gaussian")
    if kernel == KDE_KERNEL_TOPHAT:
        return String("tophat")
    if kernel == KDE_KERNEL_EPANECHNIKOV:
        return String("epanechnikov")
    if kernel == KDE_KERNEL_EXPONENTIAL:
        return String("exponential")
    if kernel == KDE_KERNEL_LINEAR:
        return String("linear")
    if kernel == KDE_KERNEL_COSINE:
        return String("cosine")
    return String("?")


def metric_from_name(name: String) raises -> Int:
    """`cuml.metrics.pairwise_distances`'s dense table
    (`metrics/pairwise_distances.pyx:68-86`), the SIX implemented rows; every
    other row of THEIR table is refused BY NAME so a caller learns it is
    unimplemented rather than unknown.

    `cosine` (`:70`) and `minkowski` (`:78`) joined the table on
    2026-09-01. They were refused here with the words "is in cuML's
    pairwise_distances table but is NOT IMPLEMENTED"; that sentence is now
    false for those two and is deleted rather than annotated.
    """
    if name == "euclidean" or name == "l2":
        return DIST_L2_SQRT_UNEXPANDED
    if name == "sqeuclidean":
        return DIST_L2_EXPANDED
    if name == "l1" or name == "cityblock" or name == "manhattan":
        return DIST_L1
    if name == "chebyshev":
        return DIST_LINF
    if name == "cosine":
        return DIST_COSINE_EXPANDED
    if kde_is_power_metric(name):
        return DIST_LP_UNEXPANDED
    if (
        name == "canberra"
        or name == "hellinger"
        or name == "correlation"
        or name == "jensenshannon"
        or name == "hamming"
        or name == "kldivergence"
        or name == "russellrao"
        or name == "nan_euclidean"
    ):
        raise Error(
            "KernelDensity: metric='"
            + name
            + "' is not implemented; pass one of euclidean, l2, sqeuclidean, l1,"
            " cityblock, manhattan, chebyshev, cosine, minkowski"
        )
    raise Error("Unknown metric: " + name)


def metric_name(metric: Int) -> String:
    if metric == DIST_L2_SQRT_UNEXPANDED:
        return String("euclidean")
    if metric == DIST_L2_EXPANDED:
        return String("sqeuclidean")
    if metric == DIST_L1:
        return String("l1")
    if metric == DIST_LINF:
        return String("chebyshev")
    if metric == DIST_COSINE_EXPANDED:
        return String("cosine")
    if metric == DIST_LP_UNEXPANDED:
        return String("minkowski")
    return String("?")


# ---------------------------------------------------------------------------
# The log-kernels, `kernel_density.py:43-99`, scalar, float32. Shared by the
# device kernel below and (as a SECOND SPELLING, not an import) by
# `kde/checks/kde_oracle.mojo`.
# ---------------------------------------------------------------------------


@always_inline
def gaussian_log_kernel(x: Float32, h: Float32) -> Float32:
    """`:44-45`: `-(x * x) / (2 * h * h)`."""
    var xx = ftz(x * x)
    var hh2 = ftz(ftz(Float32(2.0) * h) * h)
    return ftz((-xx) / hh2)


@always_inline
def tophat_log_kernel(x: Float32, h: Float32) -> Float32:
    """`:48-55`: `(x >= h) * FLOAT_MIN`. `0.0 * FLOAT_MIN` is `-0.0`."""
    if x >= h:
        return kde_float32_min()
    return Float32(-0.0)


@always_inline
def epanechnikov_log_kernel(x: Float32, h: Float32) -> Float32:
    """`:59-73`: `z = maximum(1 - x*x/h_squared, 1e-30); y = (x < h) *
    log(z); y += (x >= h) * FLOAT_MIN`, with `h_squared = h * h` formed
    outside the fused kernel (their cupy workaround, `:68-73`)."""
    if x >= h:
        return kde_float32_min()
    var h_squared = ftz(h * h)
    var z = ftz(Float32(1.0) - ftz(ftz(x * x) / h_squared))
    if z < KDE_LOG_FLOOR:
        z = KDE_LOG_FLOOR
    return ftz(identical_log(z))


@always_inline
def exponential_log_kernel(x: Float32, h: Float32) -> Float32:
    """`:76-78`: `-x / h`."""
    return ftz((-x) / h)


@always_inline
def linear_log_kernel(x: Float32, h: Float32) -> Float32:
    """`:81-88`: `z = maximum(1 - x/h, 1e-30)`, then the bool products."""
    if x >= h:
        return kde_float32_min()
    var z = ftz(Float32(1.0) - ftz(x / h))
    if z < KDE_LOG_FLOOR:
        z = KDE_LOG_FLOOR
    return ftz(identical_log(z))


@always_inline
def cosine_log_kernel(x: Float32, h: Float32) -> Float32:
    """`:91-99`: `z = maximum(cos(0.5 * pi * x / h), 1e-30)`, then the
    bool products. `0.5 * np.pi` is a host float64 (1.5707963267948966)
    that the fused kernel takes as float32: 0x3FC90FDB."""
    if x >= h:
        return kde_float32_min()
    var half_pi = Float32(1.5707963267948966)
    var arg = ftz(ftz(half_pi * x) / h)
    var z = ftz(identical_cos(arg))
    if z < KDE_LOG_FLOOR:
        z = KDE_LOG_FLOOR
    return ftz(identical_log(z))


@always_inline
def compute_log_kernel(x: Float32, h: Float32, kernel: Int) -> Float32:
    """`log_probability_kernels_[kernel](distances, h)` (`:102-109`),
    one cell. An unknown kernel value writes NaN (the host raises before
    any launch; this is the device's refusal)."""
    if kernel == KDE_KERNEL_GAUSSIAN:
        return gaussian_log_kernel(x, h)
    if kernel == KDE_KERNEL_TOPHAT:
        return tophat_log_kernel(x, h)
    if kernel == KDE_KERNEL_EPANECHNIKOV:
        return epanechnikov_log_kernel(x, h)
    if kernel == KDE_KERNEL_EXPONENTIAL:
        return exponential_log_kernel(x, h)
    if kernel == KDE_KERNEL_LINEAR:
        return linear_log_kernel(x, h)
    if kernel == KDE_KERNEL_COSINE:
        return cosine_log_kernel(x, h)
    return bitcast[DType.float32](UInt32(0x7FC00000))


# THE EDGE OF A COMPACT KERNEL'S SUPPORT IS TOLD BY THE SQUARES (lane w1040), the one boundary rule of every radius
# search here (`rbc_cmp_bound`): tophat, epanechnikov, linear and cosine are zero from distance h on (scikit-learn: a
# row counts when its distance is LESS than h, so a row at exactly h does not), and a euclidean distance is less than h
# when its float32 square is less than the float32 square of h. The rounded root cannot say it: a square just below
# h * h can have h itself as its root. So the root handed to the kernels, whose own test is `x >= h`, is put on the side
# its square is on: at most the float32 below h inside, at least h outside. h is at least 2^-63 (KDE_MIN_BANDWIDTH), so
# h * h is a normal number and so is the float32 below h.
@always_inline
def kde_support_distance(x: Float32, compared: Float32, bound: Float32, h: Float32, kernel: Int) -> Float32:
    """The distance `x` on the side of the bandwidth `h` that `compared < bound` says (the squares of the two for a
    euclidean distance). Unchanged for the gaussian and the exponential, which have no edge."""
    if kernel == KDE_KERNEL_GAUSSIAN or kernel == KDE_KERNEL_EXPONENTIAL:
        return x
    if compared < bound:
        return x if x < h else bitcast[DType.float32](bitcast[DType.uint32](h) - UInt32(1))
    return x if x >= h else h


@always_inline
def kde_euclidean_distance(d2: Float32, h: Float32, kernel: Int) -> Float32:
    """The euclidean distance a log-kernel takes, from its square: every IDENTICAL kernel's one root."""
    return kde_support_distance(ftz(identical_sqrt(d2)), d2, ftz(h * h), h, kernel)


# ---------------------------------------------------------------------------
# Kernel norms, `kernel_density.py:112-141`. Both arms return the scalar
# `factor + d * log(h)` that `norm_log_probabilities` SUBTRACTS (`:141`).
# ---------------------------------------------------------------------------


# ============ DEVIATION 602 (2026-08-23): THE COSINE KERNEL'S NORM IS WRONG
# ============ UPSTREAM FOR EVEN d, AND IS NOT IMPLEMENTED AS WRITTEN ============
# REFERENCE (`kernel_density.py:131-137`, copied from scikit-learn
# `_binary_tree.pxi:465-470`):
#
#     factor = 0; tmp = 2/pi
#     for k in range(1, d + 1, 2):
#         factor += tmp
#         tmp *= -(d - k) * (d - k - 1) * (2/pi)**2
#     factor = log(factor) + logSn(d - 1)
#
# which is meant to be `log(S_{d-1} * I_{d-1})` with `I_n = int_0^1 r^n
# cos(pi r / 2) dr`, the volume under the cosine kernel in d dimensions.
# Integrating by parts, `I_n = 2/pi - n(n-1)(2/pi)^2 I_{n-2}` for n >= 2,
# `I_0 = 2/pi`, and `I_1 = 2/pi - (2/pi)^2`. Their loop unrolls that
# recurrence and stops when `-(d-k)(d-k-1)` reaches 0, which is the
# `I_0 = 2/pi` base -- CORRECT for even n (odd d). For odd n (EVEN d) the
# chain should end at `I_1`, whose second term `-(2/pi)^2` the loop never
# adds: at d = 2 it returns log 4 for a true volume of `4 - 8/pi` (log
# 0.374, theirs 1.386, a density 2.75x too small); at d = 4 the truncated
# sum is NEGATIVE (-0.911) and `log` of it is NaN; at d = 6 it returns
# 5.517 for 0.114. Odd d agree to 1e-13.
#
# MEASURED 2026-08-23 by Simpson quadrature of `S_{d-1} I_{d-1}` against
# their loop, d = 1..6 (the table is in kde/README.md), and gated by
# `check_kde_log_norm_closed_form` at d = 2 (`log(4 - 8/pi) + 2 log h`)
# and d = 4 (`log(2 pi^2 (2/pi - 6(2/pi)^3 + 6(2/pi)^4)) + 4 log h`).
#
# HERE: `I_{d-1}` by its power series (see `_cosine_radial_integral_fast`
# for why not the corrected recurrence). ASSUME-OUR-CODE-IS-BROKEN's corollary is "do not implement their
# BUGS": a `cosine` KDE in 2 or 4 dimensions would otherwise be
# misnormalized or NaN by construction, and scikit-learn -- the oracle
# for semantics -- has the same defect, so agreement with it would be
# agreement about the wrong number. Consequence stated plainly: for EVEN
# d, `metric='euclidean', kernel='cosine'` here does NOT match
# `sklearn.neighbors.KernelDensity`; the difference is their bug and is
# the subject of a report owed to the reference maintainers (README, HAND-OFF).
# ==========================================================================


def _cosine_radial_integral_fast(n: Int) -> Float64:
    """`I_n = int_0^1 r^n cos(pi r/2) dr` as the series `sum_k (-1)^k a^k /
    ((2k)! (n + 2k + 1))`, `a = (pi/2)^2`, float64.

    THE SERIES AND NOT THE RECURRENCE, MEASURED: the by-parts recurrence
    `I_m = 2/pi - m(m-1)(2/pi)^2 I_{m-2}` is what the reference loop
    unrolls, and it CANCELS -- each step subtracts two terms near 0.6 to
    leave a result near 0.02 -- so in float32 it was off by 2.8e-3 at
    d = 9 (`check_kde_log_norm_closed_form` under IDENTICAL, 2026-08-23:
    got 4.09675, float64 4.09951). The series' terms fall like `a^k /
    (2k)!` from the first, so it loses nothing in either width; both arms
    use it so the two modes compute ONE formula."""
    var a = (Float64(pi) / 2.0) * (Float64(pi) / 2.0)
    var pw = 1.0
    var acc = 1.0 / Float64(n + 1)
    var k = 1
    while k <= 40:
        pw = pw * a / Float64((2 * k - 1) * (2 * k))
        var term = pw / Float64(n + 2 * k + 1)
        if k % 2 == 1:
            acc -= term
        else:
            acc += term
        if term < 1e-20:
            break
        k += 1
    return acc


def _cosine_radial_integral_identical(n: Int) -> Float32:
    """The same series over float32 through `ftz`; division is IEEE-correct
    on every column measured (IDENTITY_PATHS row 10), so this is one
    arithmetic everywhere. Stops when a term is below 2^-30 (every later
    term is smaller; 20 terms at most)."""
    var half_pi = Float32(1.5707963267948966)
    var a = ftz(half_pi * half_pi)
    var pw = Float32(1.0)
    var acc = ftz(Float32(1.0) / Float32(n + 1))
    var k = 1
    while k <= 20:
        pw = ftz(ftz(pw * a) / Float32((2 * k - 1) * (2 * k)))
        var term = ftz(pw / Float32(n + 2 * k + 1))
        if k % 2 == 1:
            acc = ftz(acc - term)
        else:
            acc = ftz(acc + term)
        if term < Float32(9.313225746154785e-10):
            break
        k += 1
    return acc


def log_kernel_norm_fast(kernel: Int, h: Float64, d: Int) raises -> Float32:
    """The reference float64 host arithmetic, `std.math.log` for `np.log` and
    the float64 Gamma recurrence for `math.lgamma` (`_lgamma_half_fast`), in
    the same order; cast to float32 once at the end."""
    var dd = Float64(d)
    var factor: Float64
    if kernel == KDE_KERNEL_GAUSSIAN:
        factor = 0.5 * dd * log(2.0 * Float64(pi))
    elif kernel == KDE_KERNEL_TOPHAT:
        factor = _log_vn_fast(d)
    elif kernel == KDE_KERNEL_EPANECHNIKOV:
        factor = _log_vn_fast(d) + log(2.0 / (dd + 2.0))
    elif kernel == KDE_KERNEL_EXPONENTIAL:
        factor = _log_sn_fast(d - 1) + _lgamma_half_fast(2 * d)
    elif kernel == KDE_KERNEL_LINEAR:
        factor = _log_vn_fast(d) - log(dd + 1.0)
    elif kernel == KDE_KERNEL_COSINE:
        # DEVIATION 602: NOT their loop (`:131-136`), which is wrong for
        # even d. The radial integral by its series; see the block above
        # `_cosine_radial_integral_fast`.
        factor = log(_cosine_radial_integral_fast(d - 1)) + _log_sn_fast(d - 1)
    else:
        raise Error("Unsupported kernel.")
    return Float32(factor + dd * log(h))


def _log_vn_fast(n: Int) -> Float64:
    """`logVn(n) = 0.5 * n * log(pi) - lgamma(0.5 * n + 1)` (`:112-113`)."""
    return 0.5 * Float64(n) * log(Float64(pi)) - _lgamma_half_fast(n + 2)


def _lgamma_half_fast(two_x: Int) -> Float64:
    """`lgamma(two_x / 2)` for `two_x >= 1` in float64: the product's one float64 log-gamma (core/special_d64.mojo
    `sd_gammaln`, the public `special.gammaln` body; no libm). Lane w530-t1 (2026-12-20): was the ascending float64
    sum of `std.math.log` over the Gamma recurrence, a second log-gamma of its own."""
    return dv(sd_gammaln(dmul(dfrom_int(two_x), D64_HALF)))


def _log_sn_fast(n: Int) -> Float64:
    """`logSn(n) = log(2 * pi) + logVn(n - 1)` (`:116-117`)."""
    return log(2.0 * Float64(pi)) + _log_vn_fast(n - 1)


def _lgamma_half_identical(two_x: Int) -> Float32:
    """`lgamma(two_x / 2)` for `two_x >= 1`: the product's one float64 log-gamma (core/special_d64.mojo `sd_gammaln`,
    the same bits on every host), rounded once to float32. Lane w530-t1 (2026-12-20; the HAND-OFF in the module note:
    a portable float64 log-gamma now exists): was the ascending float32 sum of `identical_log` over the Gamma
    recurrence (DEVIATION 601), about d/2 float32 roundings; the constant now carries float64 precision to its one
    rounding. Bits change for KernelDensity's exponential, tophat, Epanechnikov, linear and cosine normalizations."""
    return sd_round_f32(sd_gammaln(dmul(dfrom_int(two_x), D64_HALF)))


def _log_vn_identical(n: Int) -> Float32:
    """`0.5 * n * log(pi) - lgamma(0.5 * n + 1)`: the product and the
    subtraction as ONE `identical_mul_add`; `lgamma` at `(n + 2) / 2`."""
    var lg = _lgamma_half_identical(n + 2)
    return ftz(
        identical_mul_add(
            Float32(0.5) * Float32(n), identical_log(Float32(pi)), -lg
        )
    )


def _log_sn_identical(n: Int) -> Float32:
    return ftz(
        identical_log(ftz(Float32(2.0) * Float32(pi))) + _log_vn_identical(n - 1)
    )


def log_kernel_norm_identical(kernel: Int, h: Float32, d: Int) raises -> Float32:
    """DEVIATION 601: the same formulas over float32 through the portable
    helpers, every `a*b+c` an `identical_mul_add`, the cosine loop's
    products in their order."""
    var d32 = Float32(d)
    var factor: Float32
    if kernel == KDE_KERNEL_GAUSSIAN:
        factor = ftz(
            ftz(Float32(0.5) * d32) * identical_log(ftz(Float32(2.0) * Float32(pi)))
        )
    elif kernel == KDE_KERNEL_TOPHAT:
        factor = _log_vn_identical(d)
    elif kernel == KDE_KERNEL_EPANECHNIKOV:
        factor = ftz(
            _log_vn_identical(d)
            + identical_log(ftz(Float32(2.0) / ftz(d32 + Float32(2.0))))
        )
    elif kernel == KDE_KERNEL_EXPONENTIAL:
        factor = ftz(_log_sn_identical(d - 1) + _lgamma_half_identical(2 * d))
    elif kernel == KDE_KERNEL_LINEAR:
        factor = ftz(
            _log_vn_identical(d) - identical_log(ftz(d32 + Float32(1.0)))
        )
    elif kernel == KDE_KERNEL_COSINE:
        # DEVIATION 602, the float32 arm of the same series.
        factor = ftz(
            identical_log(_cosine_radial_integral_identical(d - 1))
            + _log_sn_identical(d - 1)
        )
    else:
        raise Error("Unsupported kernel.")
    return ftz(identical_mul_add(d32, identical_log(h), factor))


def log_kernel_norm(kernel: Int, h: Float32, d: Int) raises -> Float32:
    """The mode dispatch: FAST is theirs (float64 host libm, cast once),
    IDENTICAL is DEVIATION 601's construction."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        return log_kernel_norm_identical(kernel, h, d)
    return log_kernel_norm_fast(kernel, Float64(h), d)


# ---------------------------------------------------------------------------
# The device kernels of `score_samples`, `:264-363`, one per cupy/numba
# step they run.
# ---------------------------------------------------------------------------


def log_kernel_matrix_kernel(
    logk: MutPointer[Float32, MutAnyOrigin],
    dist: MutPointer[Float32, MutAnyOrigin],
    cells_in: Int32,
    h: Float32,
    kernel_in: Int32,
    squared: Int32,
):
    """`distances = log_probability_kernels_[self.kernel](distances, h)`
    (`:331-334`): the fused elementwise kernel, one thread per cell, no
    cross-thread combination anywhere. `logk` is a separate buffer so the
    card can hold both the distances and their log-kernels (their `cp.fuse`
    returns a new array too). `squared` 1: `dist` holds euclidean distances'
    squares (the edge of a kernel's support is told by them) and leaves
    holding the distances, which the card records."""
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx >= Int(cells_in):
        return
    var x = ftz(dist.unsafe_load(idx))
    if squared != Int32(0):
        dist.unsafe_store(idx, ftz(identical_sqrt(x)))
        x = kde_euclidean_distance(x, h, Int(kernel_in))
    logk.unsafe_store(idx, compute_log_kernel(x, h, Int(kernel_in)))


def log_weights_kernel(
    logw: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`cp.log(self.sample_weight_)` (`:338`), on the device as theirs is."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        logw.unsafe_store(i, ftz(identical_log(ftz(w.unsafe_load(i)))))


def add_log_weights_kernel(
    logk: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    cells_in: Int32,
    n_train_in: Int32,
):
    """`distances += cp.log(self.sample_weight_)` (`:338`): the row-broadcast
    in-place add, one thread per cell."""
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx >= Int(cells_in):
        return
    var j = idx % Int(n_train_in)
    logk.unsafe_store(
        idx, ftz(logk.unsafe_load(idx) + logw.unsafe_load(j))
    )


def logsumexp_kernel(
    logk: MutPointer[Float32, MutAnyOrigin],
    lse: MutPointer[Float32, MutAnyOrigin],
    rowmax: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
):
    """`logsumexp_kernel` (`:144-156`), their numba kernel line for line:
    ONE THREAD PER QUERY ROW, the max then the sum, each a serial ascending
    walk over `j`.

    THIS IS THE FIXED-ORDER REDUCTION. The order is `j = 0, 1, ..., n_train
    - 1`, a pure function of `n_train` alone: not of the block size, the
    grid, the lane width, or which other queries share the launch. There is
    no block fold, no warp primitive and no atomic to pin because their
    kernel has none; the brief's alternative (a `pinned_block_sum` tree plus
    a cross-block fold) was not taken because it is a different summation
    order from the one the reference ships and COPY-DO-NOT-IMPROVE decides it.
    `rowmax` is this lane's addition for the card (`kde.rowmax`); their
    kernel keeps `max_exp` in a register.

    ROW 13, STATED: the max is their strict `>` from `distances[i, 0]`, so
    among EQUAL values the FIRST in ascending `j` survives; `-0.0` and
    `+0.0` compare equal, so which zero survives is decided by position,
    which is fixed, so it is deterministic -- and it CANNOT reach the
    output bits: `exp(v - max)` with `v`, `max` in {-0.0, +0.0} is
    `exp(+/-0.0) = 1.0` exactly, and `log(sum) + max` differs between the
    two zeros only if `log(sum)` is itself a zero, i.e. `sum == 1`, where
    `identical_log(1.0)` is `+0.0` and `+0.0 + (-0.0) = +0.0 + (+0.0) =
    +0.0`. `check_kde_zero_sign_cannot_leak` measures both facts.

    ROW 12: `exp` and `log` through `identical_exp`/`identical_log`.
    ROW 10: the partial sum and the result stored through `ftz`. `exp` of
    the `FLOAT_MIN - max` gap underflows to exactly `0.0`.

    ROW 39 (2026-08-23, the signed-zero audit): `rowmax` is a RECORDED
    stage, so the sign bit of a zero max IS certified, and the fold below
    is the one place in this lane a `+0.0` and a `-0.0` could be the two
    candidates. It is NOT a hardware `max` (whose answer on (+0, -0) is
    the vendor's: -0 on Apple, +0 on NVIDIA/AMD): it is their strict `>`
    from `j = 0`, so on a tie the LOWER index survives -- decided by
    position in a serial walk, the same answer on every vendor, and a NaN
    candidate (`>` false both ways) never displaces a non-NaN seed.
    Reachability: no LEGAL row mixes the two zeros at all. Unweighted,
    gaussian/exponential/tophat produce only `-0.0` (`-(+0)/h2`, `-0/h`,
    `0 * FLOAT_MIN`; a negative subnormal flushes to `-0.0`, never `+0.0`)
    and epanechnikov/linear/cosine only `+0.0` (`identical_log(1.0)`,
    gated `+0.0`; `log(z)` for `z < 1` is at least 2^-24 in magnitude, never
    a zero). Weighted, every cell is `logk + log(w)`: `-0.0 + (+0.0)` is
    `+0.0`, a nonzero `log(w)` is at least 2^-24 in magnitude, and a
    difference of two floats that large is zero or at least 2^-47 (never a
    subnormal), so a weighted row's zeros are all `+0.0`. The positional
    rule is therefore never exercised by real input; `kde/checks/
    kde_check.mojo::check_kde_row39_signed_zero_rowmax` PLANTS mixed rows
    into this kernel (both orders) and asserts the lower-index zero's bits.

    ============ DEVIATION 603 (2026-08-23): A ROW OF ALL -inf IS -inf, NOT
    ============ NaN ====================================================
    REFERENCE (`logsumexp_kernel:144-156`): `max_exp = -inf` when every cell
    is `-inf` (gaussian/exponential with `x*x/(2 h^2)` or `x/h`
    overflowed -- legal finite input, e.g. h = 2^-62 and points 3 apart),
    then `math.exp(-inf - (-inf))` = `exp(NaN)` = NaN, so `log(sum) + max`
    is NaN and the score is NaN. scikit-learn (the semantics oracle)
    folds the same row with `logaddexp`, whose `(-inf, -inf)` is `-inf`.
    HERE: `if max_exp == -inf: lse = -inf` before the sum -- the value
    the mathematics and sklearn give. WHY: IDENTITY_PATHS row 39's FACT
    2 -- a COMPUTED NaN carries the vendor's payload (Apple 0x7fc00000,
    NVIDIA 0x7fffffff, AMD 0xffc00000) and can never sit in a certified
    stage; `kde.logsumexp` and `kde.scores` are certified. MEASURED:
    `check_kde_nan_cannot_reach_a_stage` plants the row and asserts
    `0xFF800000` at both stages on the device and the oracle, and the
    sabotage (guard dropped) is recorded in the README. The mixed row
    (some `-inf`, a finite max) needed no change: `exp(-inf - max)` is
    `+0.0`. Every other NaN a legal input could compute is REFUSED BY
    NAME before any launch (DEVIATION 604, `kde_fit_validate` /
    `kde_validate_data`).
    ======================================================================
    """
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    if i >= n_query:
        return
    var base = i * n_train
    var max_exp = logk.unsafe_load(base)
    for j in range(1, n_train):
        var v = logk.unsafe_load(base + j)
        # ROW 39: strict `>`, lower index wins a tie; NOT a hardware max.
        if v > max_exp:
            max_exp = v
    rowmax.unsafe_store(i, max_exp)
    # DEVIATION 603: every cell -inf -> the log-sum-exp is -inf.
    if max_exp == bitcast[DType.float32](UInt32(0xFF800000)):
        lse.unsafe_store(i, max_exp)
        return
    var s = Float32(0.0)
    for j in range(0, n_train):
        s = ftz(s + lse_exp(logk.unsafe_load(base + j), max_exp))
    lse.unsafe_store(i, lse_finish(max_exp, s))


def normalize_scores_kernel(
    scores: MutPointer[Float32, MutAnyOrigin],
    lse: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    log_sum_weights: Float32,
    norm: Float32,
):
    """`log_probabilities -= np.log(sum_weights)` (`:343`) then
    `log_probabilities - (factor + d * np.log(h))` (`:141`): two cupy
    elementwise ops, two roundings, in that order, one thread per row."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_query_in):
        return
    var a = ftz(lse.unsafe_load(i) - log_sum_weights)
    scores.unsafe_store(i, ftz(a - norm))


# ---------------------------------------------------------------------------
# The host flow: `fit`'s validation and `score_samples`'s sequence.
# ---------------------------------------------------------------------------


def kde_fit_validate(
    n_train: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    weights: List[Float32],
    has_weights: Bool,
) raises:
    """`KernelDensity.__init__:211-214` and `fit:240-252`: `bandwidth > 0`,
    a valid kernel, a valid metric, `sample_weight.min() > 0` when given
    and its length `n_train`. Every refusal names the parameter. Plus
    DEVIATION 604's rules (3) and (4): `bandwidth >= 2^-63`, weights
    normal and finite; the data rules (1) and (2) are `kde_validate_data`."""
    if not (bandwidth > Float32(0.0)):
        raise Error("bandwidth must be positive")
    # DEVIATION 604: below 2^-63 the kernels' `h*h` and `2*h*h` underflow
    # float32 (to zero on an FTZ column), and `-(0)/0` at a coincident
    # query is NaN.
    if bandwidth < KDE_MIN_BANDWIDTH:
        raise Error(
            "bandwidth=" + String(bandwidth)
            + " is below 2^-63: h*h underflows float32; pass a larger bandwidth"
        )
    if kernel < 0 or kernel >= KDE_N_KERNELS:
        raise Error("invalid kernel: value " + String(kernel))
    if (
        metric != DIST_L2_SQRT_UNEXPANDED
        and metric != DIST_L2_EXPANDED
        and metric != DIST_L1
        and metric != DIST_LINF
        and metric != DIST_COSINE_EXPANDED
        and metric != DIST_LP_UNEXPANDED
    ):
        raise Error("kde: metric value " + String(metric) + " is not implemented")
    if n_train <= 0:
        raise Error("kde: X must have at least one row (n_train)")
    if n_features <= 0:
        raise Error("kde: X must have at least one column (n_features)")
    if has_weights:
        if len(weights) != n_train:
            raise Error(
                "sample_weight: expected "
                + String(n_train)
                + " values, got "
                + String(len(weights))
            )
        for i in range(n_train):
            if not (weights[i] >= KDE_FLOAT32_MIN_NORMAL) or weights[i] == kde_inf():
                kde_weight_refuse(i, weights[i])


def host_sum_weights(weights: List[Float32]) -> Float32:
    """`cp.sum(self.sample_weight_)` (`:348`): cupy's device tree, order
    cupy's. Ours is core/device_fold.mojo's fixed order, a function of
    `n_train` alone, on every column: `device_sum_f32_fixed` adds the
    weights of a fit that lie on the device (kde/resident_fit.mojo; lane
    w1132c), this the host's. (It was a serial ascending host fold, which
    no device adds in parallel.) Its `log` is taken by the caller through
    `identical_log`."""
    return host_sum_f32_fixed(weights, len(weights))


def kde_weight_refuse(i: Int, w: Float32) raises:
    """Why weight `i` of a fit, whose value `w` is no positive normal number, is refused: the one text of the host's scan
    (`kde_fit_validate`) and of the device's (kde/resident_fit.mojo `kde_device_weight_rules`)."""
    if not (w > Float32(0.0)):
        raise Error("sample_weight must have positive values")
    # DEVIATION 604: `log(w)` must be finite on every column. A
    # subnormal weight flushes to zero on an FTZ column (`log` is
    # -inf, a whole row can become -inf); an infinite one makes
    # `log(w) = inf` and `inf - inf = NaN` in the logsumexp.
    raise Error(
        "sample_weight[" + String(i) + "]=" + String(w)
        + " is subnormal or infinite: log(w) is not finite in"
        " float32; pass positive normal weights"
    )



# ---------------------------------------------------------------------------
# DEVIATION 2490 (2026-09-10): THE FUSED FAST SCORE PASS
# ---------------------------------------------------------------------------
# The staged path above materializes TWO `n_query x n_train` float32
# matrices (the distances, then the log-kernel values) and walks the second
# one twice from global memory, one thread per query. That is 16 bytes of
# device traffic per cell for arithmetic that needs none, and it caps the
# problem at the matrices' size (2 x 4 bytes x cells: 16k x 16k already
# holds 2 GB, 100k x 100k cannot be allocated at all). It is the shape
# the reference ships (`kernel_density.py:332-342`, cupy matrices between numba
# kernels), and IDENTICAL keeps it because the card certifies each stage
# (`kde.dists`, `kde.logk`, `kde.rowmax`) and its serial ascending fold.
#
# FAST takes ONE kernel instead. Each thread owns one query row; the block
# streams the training set through shared memory in tiles; per cell the
# thread forms the distance, the log-kernel value, the log-weight and folds
# it into an ONLINE log-sum-exp (running max `m`, running sum `s` of
# `exp(v - m)`, rescaled by `exp(m_old - m_new)` when the max moves).
# Nothing is written per cell. Memory is O(n_query + n_train). The
# per-query fold still walks `j` ascending, so a query's score does not
# depend on which other queries share the launch (the launch-invariance
# gate's case D) -- but the fold ORDER is not the two-pass serial one and
# the bits differ from the staged path, which is exactly what FAST may do
# and IDENTICAL may not (`checks/numerics.mojo`). This arm is taken ONLY
# when `GLOBAL_NUMERIC_MODE == NUMERIC_FAST` AND no identity trace is
# recording (a trace asks for the staged card, so it gets the stages).
#
# Semantics kept from the staged path: `-inf` cells (an overflowed
# gaussian/exponential exponent) fold to `-inf` when every cell is `-inf`
# (DEVIATION 603) and contribute `exp(-inf) = 0` otherwise; tophat's
# FLOAT_MIN "log zero" behaves as in the two-pass fold (a row of all
# FLOAT_MIN scores FLOAT_MIN, since `log(n) + FLOAT_MIN == FLOAT_MIN` in
# float32); cosine's zero-norm refusal happens on the host before any
# launch, as before. Gaussian over euclidean skips the sqrt: the kernel
# wants `x * x`, which IS the summed square.
#
# Scheduling constants. 128 queries per block. The train tile is
# `KDE_FUSED_TILE_FLOATS` floats of shared memory (12 KB) holding
# `rows = min(KDE_FUSED_TILE_FLOATS // d, KDE_FUSED_TILE_ROWS_MAX)` rows,
# plus `KDE_FUSED_TILE_ROWS_MAX` floats of log-weights (4 KB): 16 KB,
# inside Apple's 32 KB threadgroup limit with room for the compiler. A
# query row with `d <= KDE_FUSED_QREG` lives in registers (the feature
# loop is unrolled at compile time and predicated on `d`); wider rows are
# re-read from global memory per cell, which is correct and slower. When
# `d > KDE_FUSED_TILE_FLOATS` the tile cannot hold one row and the staged
# path runs instead.
comptime KDE_FUSED_TPB = 128
comptime KDE_FUSED_TILE_FLOATS = 3072
comptime KDE_FUSED_TILE_ROWS_MAX = 1024
comptime KDE_FUSED_QREG = 64


@always_inline
def _kde_fused_cell_distance[DPAD: Int, qo: MutOrigin, to: MutOrigin](  # device-helper: one cell distance inside the fused kde kernels
    qreg: MutPointer[Float32, qo],
    query: MutPointer[Float32, MutAnyOrigin],
    tile: MutPointer[Float32, to, address_space = AddressSpace.SHARED],
    qbase: Int,
    tb: Int,
    d: Int,
    metric: Int,
    metric_arg: Float32,
    mut tnorm: Float32,
) -> Float32:
    """The per-cell distance accumulator: summed squares (both L2 spellings),
    summed |diff| (L1), max |diff| (Linf), the dot product with the train
    row's summed squares in `tnorm` (cosine), or summed |diff|^p (Lp).
    `DPAD > 0` walks a compile-time-unrolled, zero-padded register row;
    `DPAD == 0` is the wide-row fallback that re-reads the query from global
    memory over the runtime `d`."""
    from std.math import exp, log

    var acc = Float32(0.0)
    comptime if DPAD > 0:
        if metric == DIST_L2_SQRT_UNEXPANDED or metric == DIST_L2_EXPANDED:
            comptime for f in range(DPAD):
                var diff = qreg.unsafe_load(f) - tile.unsafe_load(tb + f)
                acc += diff * diff
        elif metric == DIST_L1:
            comptime for f in range(DPAD):
                acc += abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
        elif metric == DIST_LINF:
            comptime for f in range(DPAD):
                var a = abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
                if a > acc:
                    acc = a
        elif metric == DIST_COSINE_EXPANDED:
            comptime for f in range(DPAD):
                var t = tile.unsafe_load(tb + f)
                acc += qreg.unsafe_load(f) * t
                tnorm += t * t
        else:
            comptime for f in range(DPAD):
                var a = abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
                if a > Float32(0.0):
                    acc += exp(metric_arg * log(a))
    else:
        if metric == DIST_L2_SQRT_UNEXPANDED or metric == DIST_L2_EXPANDED:
            for f in range(d):  # small-loop(d: features of one cell): per-thread device helper inside the fused kde kernels
                var diff = query.unsafe_load(qbase + f) - tile.unsafe_load(tb + f)
                acc += diff * diff
        elif metric == DIST_L1:
            for f in range(d):  # small-loop(d: features of one cell): per-thread device helper inside the fused kde kernels
                acc += abs(query.unsafe_load(qbase + f) - tile.unsafe_load(tb + f))
        elif metric == DIST_LINF:
            for f in range(d):  # small-loop(d: features of one cell): per-thread device helper inside the fused kde kernels
                var a = abs(query.unsafe_load(qbase + f) - tile.unsafe_load(tb + f))
                if a > acc:
                    acc = a
        elif metric == DIST_COSINE_EXPANDED:
            for f in range(d):  # small-loop(d: features of one cell): per-thread device helper inside the fused kde kernels
                var t = tile.unsafe_load(tb + f)
                acc += query.unsafe_load(qbase + f) * t
                tnorm += t * t
        else:
            for f in range(d):  # small-loop(d: features of one cell): per-thread device helper inside the fused kde kernels
                var a = abs(query.unsafe_load(qbase + f) - tile.unsafe_load(tb + f))
                if a > Float32(0.0):
                    acc += exp(metric_arg * log(a))
    return acc


def kde_fused_logsumexp_kernel[DPAD: Int](
    lse: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
    metric_arg: Float32,
):
    """DEVIATION 2490: distance + log-kernel + log-weight + online
    log-sum-exp in one pass, one thread per query, train tiles in shared
    memory. FAST only; see the block comment above.

    `DPAD` is the feature count rounded up to a multiple of 4 when
    `d <= KDE_FUSED_QREG` (the query row sits in `DPAD` registers, the tile
    rows are stored at stride `DPAD` with zero padding, and the feature
    loop is unrolled with no predicate), or 0 for the wide-row fallback
    (tile stride `d`, runtime feature loop, query re-read from global
    memory). A zero pad lane contributes `0 - 0` to every metric, so it
    changes no distance."""
    from std.math import exp, log, sqrt
    comptime IN_REGS = DPAD > 0

    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric = Int(metric_in)
    var tid = Int(thread_idx.x)
    var q = Int(block_idx.x) * KDE_FUSED_TPB + tid
    var active = q < n_query

    var tile = stack_allocation[
        KDE_FUSED_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var tile_w = stack_allocation[
        KDE_FUSED_TILE_ROWS_MAX,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var qreg = stack_allocation[
        DPAD if IN_REGS else 1, Scalar[DType.float32]
    ]()

    # Tile row stride and rows per tile.
    var dp: Int
    comptime if IN_REGS:
        dp = DPAD
    else:
        dp = d
    var rows = KDE_FUSED_TILE_FLOATS // dp
    if rows > KDE_FUSED_TILE_ROWS_MAX:
        rows = KDE_FUSED_TILE_ROWS_MAX

    # The query row, once. Inactive threads hold zeros and never store.
    var qbase = q * d
    var qnorm = Float32(0.0)
    comptime if IN_REGS:
        comptime for f in range(DPAD):
            var v = Float32(0.0)
            if active and f < d:
                v = query.unsafe_load(qbase + f)
            qreg.unsafe_store(f, v)
            qnorm += v * v
    else:
        if active:
            for f in range(d):
                var v = query.unsafe_load(qbase + f)
                qnorm += v * v
    qnorm = sqrt(qnorm)

    var neg_inv_2h2 = Float32(-1.0) / (Float32(2.0) * bandwidth * bandwidth)
    var one_over_p = Float32(1.0) / metric_arg
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var m = neg_inf
    var s = Float32(0.0)

    var t0 = 0
    while t0 < n_train:
        var rows_here = n_train - t0
        if rows_here > rows:
            rows_here = rows
        barrier()
        var total = rows_here * dp
        var idx = tid
        while idx < total:
            var v = Float32(0.0)
            comptime if IN_REGS:
                var r = idx // DPAD
                var f = idx - r * DPAD
                if f < d:
                    v = train.unsafe_load((t0 + r) * d + f)
            else:
                v = train.unsafe_load(t0 * d + idx)
            tile.unsafe_store(idx, v)
            idx += KDE_FUSED_TPB
        if has_weights:
            idx = tid
            while idx < rows_here:
                tile_w.unsafe_store(idx, logw.unsafe_load(t0 + idx))
                idx += KDE_FUSED_TPB
        barrier()
        if active:
            for j in range(rows_here):
                var tnorm = Float32(0.0)
                var acc = _kde_fused_cell_distance[DPAD](
                    qreg, query, tile, qbase, j * dp, d, metric, metric_arg, tnorm
                )
                # The log-kernel value of this cell.
                var v: Float32
                if kernel == KDE_KERNEL_GAUSSIAN and metric == DIST_L2_SQRT_UNEXPANDED:
                    v = acc * neg_inv_2h2
                else:
                    var x: Float32
                    if metric == DIST_L2_SQRT_UNEXPANDED:
                        x = kde_support_distance(sqrt(acc), acc, bandwidth * bandwidth, bandwidth, kernel)
                    elif metric == DIST_COSINE_EXPANDED:
                        x = Float32(1.0) - acc / (qnorm * sqrt(tnorm))
                    elif metric == DIST_LP_UNEXPANDED:
                        x = Float32(0.0)
                        if acc > Float32(0.0):
                            x = exp(one_over_p * log(acc))
                    else:
                        x = acc
                    v = compute_log_kernel(x, bandwidth, kernel)
                if has_weights:
                    v = v + tile_w.unsafe_load(j)

                # Online log-sum-exp. Natural base on purpose: a base-2
                # rescale of the FLOAT_MIN "log zero" overflows to -inf and
                # a row of all-out-of-range cells would score -inf instead of
                # the FLOAT_MIN sentinel the staged path and cuML give.
                if v > m:
                    s = s * exp(m - v) + Float32(1.0)
                    m = v
                elif v == m:
                    s += Float32(1.0)
                else:
                    s += exp(v - m)
        t0 += rows
    if active:
        if m == neg_inf:
            lse.unsafe_store(q, neg_inf)
        else:
            lse.unsafe_store(q, log(s) + m)



comptime KDE_FUSED_WIDE_ROWS = KDE_FUSED_TILE_FLOATS // (KDE_FUSED_QREG + 1)


def kde_fused_wide_kernel(
    lse: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
    metric_arg: Float32,
):
    """DEVIATION 2490's wide-row arm, `d > KDE_FUSED_QREG`. Same fold as
    `kde_fused_logsumexp_kernel`, but the feature axis is walked in chunks
    of `KDE_FUSED_QREG` registers OUTSIDE the row loop: one chunk of the
    query row is loaded, every tile row's partial distance is advanced in a
    per-row accumulator, then the next chunk. Every metric here is a fold
    over features (sum, max, or dot with a norm), so the chunk order
    changes only the association. Tile rows per pass are
    `KDE_FUSED_TILE_FLOATS // d` (at most `KDE_FUSED_WIDE_ROWS`), which is
    also the accumulator count."""
    from std.math import exp, log, sqrt
    comptime Q = KDE_FUSED_QREG

    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric = Int(metric_in)
    var tid = Int(thread_idx.x)
    var q = Int(block_idx.x) * KDE_FUSED_TPB + tid
    var active = q < n_query

    var tile = stack_allocation[
        KDE_FUSED_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var tile_w = stack_allocation[
        KDE_FUSED_WIDE_ROWS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var qreg = stack_allocation[Q, Scalar[DType.float32]]()
    var acc = stack_allocation[KDE_FUSED_WIDE_ROWS, Scalar[DType.float32]]()
    var tn = stack_allocation[KDE_FUSED_WIDE_ROWS, Scalar[DType.float32]]()

    var rows = KDE_FUSED_TILE_FLOATS // d
    if rows > KDE_FUSED_WIDE_ROWS:
        rows = KDE_FUSED_WIDE_ROWS
    var qbase = q * d
    var qnorm = Float32(0.0)
    if active:
        for f in range(d):
            var v = query.unsafe_load(qbase + f)
            qnorm += v * v
    qnorm = sqrt(qnorm)

    var neg_inv_2h2 = Float32(-1.0) / (Float32(2.0) * bandwidth * bandwidth)
    var one_over_p = Float32(1.0) / metric_arg
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var m = neg_inf
    var s = Float32(0.0)
    var is_l2 = metric == DIST_L2_SQRT_UNEXPANDED or metric == DIST_L2_EXPANDED

    var t0 = 0
    while t0 < n_train:
        var rows_here = n_train - t0
        if rows_here > rows:
            rows_here = rows
        barrier()
        var total = rows_here * d
        var idx = tid
        while idx < total:
            tile.unsafe_store(idx, train.unsafe_load(t0 * d + idx))
            idx += KDE_FUSED_TPB
        if has_weights:
            idx = tid
            while idx < rows_here:
                tile_w.unsafe_store(idx, logw.unsafe_load(t0 + idx))
                idx += KDE_FUSED_TPB
        barrier()
        if active:
            for j in range(rows_here):
                acc.unsafe_store(j, Float32(0.0))
                tn.unsafe_store(j, Float32(0.0))
            var c0 = 0
            while c0 < d:
                var width = d - c0
                if width > Q:
                    width = Q
                comptime for f in range(Q):
                    var v = Float32(0.0)
                    if f < width:
                        v = query.unsafe_load(qbase + c0 + f)
                    qreg.unsafe_store(f, v)
                for j in range(rows_here):
                    var tb = j * d + c0
                    var a = acc.unsafe_load(j)
                    if is_l2:
                        comptime for f in range(Q):
                            if f < width:
                                var diff = qreg.unsafe_load(f) - tile.unsafe_load(tb + f)
                                a += diff * diff
                    elif metric == DIST_L1:
                        comptime for f in range(Q):
                            if f < width:
                                a += abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
                    elif metric == DIST_LINF:
                        comptime for f in range(Q):
                            if f < width:
                                var x = abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
                                if x > a:
                                    a = x
                    elif metric == DIST_COSINE_EXPANDED:
                        var t2 = tn.unsafe_load(j)
                        comptime for f in range(Q):
                            if f < width:
                                var t = tile.unsafe_load(tb + f)
                                a += qreg.unsafe_load(f) * t
                                t2 += t * t
                        tn.unsafe_store(j, t2)
                    else:
                        comptime for f in range(Q):
                            if f < width:
                                var x = abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
                                if x > Float32(0.0):
                                    a += exp(metric_arg * log(x))
                    acc.unsafe_store(j, a)
                c0 += Q
            for j in range(rows_here):
                var a = acc.unsafe_load(j)
                var v: Float32
                if kernel == KDE_KERNEL_GAUSSIAN and metric == DIST_L2_SQRT_UNEXPANDED:
                    v = a * neg_inv_2h2
                else:
                    var x: Float32
                    if metric == DIST_L2_SQRT_UNEXPANDED:
                        x = kde_support_distance(sqrt(a), a, bandwidth * bandwidth, bandwidth, kernel)
                    elif metric == DIST_COSINE_EXPANDED:
                        x = Float32(1.0) - a / (qnorm * sqrt(tn.unsafe_load(j)))
                    elif metric == DIST_LP_UNEXPANDED:
                        x = Float32(0.0)
                        if a > Float32(0.0):
                            x = exp(one_over_p * log(a))
                    else:
                        x = a
                    v = compute_log_kernel(x, bandwidth, kernel)
                if has_weights:
                    v = v + tile_w.unsafe_load(j)
                if v > m:
                    s = s * exp(m - v) + Float32(1.0)
                    m = v
                elif v == m:
                    s += Float32(1.0)
                else:
                    s += exp(v - m)
        t0 += rows
    if active:
        if m == neg_inf:
            lse.unsafe_store(q, neg_inf)
        else:
            lse.unsafe_store(q, log(s) + m)


def _kde_fused_launch[DPAD: Int](
    ctx: DeviceContext,
    mut lse: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut train: DeviceBuffer[DType.float32],
    mut logw: DeviceBuffer[DType.float32],
    n_query: Int,
    n_train: Int,
    n_features: Int,
    has_weights: Bool,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    metric_arg: Float32,
) raises:
    comptime if DPAD == 0:
        ctx.enqueue_function[kde_fused_wide_kernel](
            lse.unsafe_ptr(),
            query.unsafe_ptr(),
            train.unsafe_ptr(),
            logw.unsafe_ptr(),
            Int32(n_query),
            Int32(n_train),
            Int32(n_features),
            Int32(1 if has_weights else 0),
            bandwidth,
            Int32(kernel),
            Int32(metric),
            metric_arg,
            grid_dim=((n_query + KDE_FUSED_TPB - 1) // KDE_FUSED_TPB, 1, 1),
            block_dim=(KDE_FUSED_TPB, 1, 1),
        )
        return
    ctx.enqueue_function[kde_fused_logsumexp_kernel[DPAD]](
        lse.unsafe_ptr(),
        query.unsafe_ptr(),
        train.unsafe_ptr(),
        logw.unsafe_ptr(),
        Int32(n_query),
        Int32(n_train),
        Int32(n_features),
        Int32(1 if has_weights else 0),
        bandwidth,
        Int32(kernel),
        Int32(metric),
        metric_arg,
        grid_dim=((n_query + KDE_FUSED_TPB - 1) // KDE_FUSED_TPB, 1, 1),
        block_dim=(KDE_FUSED_TPB, 1, 1),
    )


def _kde_score_samples_fused(
    ctx: DeviceContext,
    mut train: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    sum_weights: Float32,
    n_train: Int,
    n_query: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    metric_arg: Float32,
    mut scores: DeviceBuffer[DType.float32],
    elem_tpb: Int,
) raises:
    """DEVIATION 2490's host side: log-weights (if any), the fused pass,
    the normalization. Two or three launches, one drain."""
    if n_train <= 0 or n_features <= 0:
        raise Error(
            "kde: n_train and n_features must be positive, got "
            + String(n_train) + ", " + String(n_features)
        )
    # DEVIATION 552: Minkowski's p refused by value before any launch; the
    # staged path does this inside `pairwise_distance`, which the fused
    # pass does not call.
    validate_metric_arg(metric, metric_arg)
    if kde_fast_slices_on():
        # MOJOLEARN_KDE_FAST_SLICES=1 (lane/apple-fast-core, 2026-10-02):
        # the train rows split over `grid.y`, see `kde_fused_slice_kernel`.
        _kde_score_samples_fused_sliced(
            ctx, train, query, weights, has_weights, sum_weights,
            n_train, n_query, n_features, bandwidth, kernel, metric,
            metric_arg, scores, elem_tpb,
        )
        return
    var lse = ctx.enqueue_create_buffer[DType.float32](n_query)
    var logw: DeviceBuffer[DType.float32]
    if has_weights:
        logw = ctx.enqueue_create_buffer[DType.float32](n_train)
        ctx.enqueue_function[log_weights_kernel](
            logw.unsafe_ptr(),
            weights.unsafe_ptr(),
            Int32(n_train),
            grid_dim=((n_train + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
    else:
        logw = ctx.enqueue_create_buffer[DType.float32](1)
    # The register row: d rounded up to a multiple of 4, up to KDE_FUSED_QREG.
    var dpad = ((n_features + 3) // 4) * 4
    if dpad == 4:
        _kde_fused_launch[4](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 8:
        _kde_fused_launch[8](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 12:
        _kde_fused_launch[12](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 16:
        _kde_fused_launch[16](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 20:
        _kde_fused_launch[20](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 24:
        _kde_fused_launch[24](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 28:
        _kde_fused_launch[28](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 32:
        _kde_fused_launch[32](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 36:
        _kde_fused_launch[36](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 40:
        _kde_fused_launch[40](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 44:
        _kde_fused_launch[44](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 48:
        _kde_fused_launch[48](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 52:
        _kde_fused_launch[52](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 56:
        _kde_fused_launch[56](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 60:
        _kde_fused_launch[60](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 64:
        _kde_fused_launch[64](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    else:
        _kde_fused_launch[0](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    var log_sw = ftz(identical_log(sum_weights))
    var norm = log_kernel_norm(kernel, bandwidth, n_features)
    ctx.enqueue_function[normalize_scores_kernel](
        scores.unsafe_ptr(),
        lse.unsafe_ptr(),
        Int32(n_query),
        log_sw,
        norm,
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    ctx.synchronize()
    _ = lse^
    _ = logw^


# ---------------------------------------------------------------------------
# DEVIATION 2625 (2026-09-11): THE TILED IDENTICAL SCORE PASS, SAME BITS
# ---------------------------------------------------------------------------
# REFERENCE (cuVS 26.08 `cpp/src/distance/kde.cu:335-441`, `kde_tiled_kernel`):
# one thread per query, the training rows cooperatively loaded into shared
# memory in tiles of `feat_tile x CELL_TILE` (64 x 64), a per-train-row
# accumulator in registers that persists across the feature tiles, and a 2D
# grid (query blocks x train chunks, `:594-603`) so a small query count
# still fills the GPU; the log-kernel is folded into an online log-sum-exp
# and a reduce kernel merges the per-chunk partials (`:447-473`).
#
# OURS BEFORE (the staged path below): the distance matrix one thread per
# CELL, each thread re-reading its query row and its train row from global
# memory (`2 x d` loads per cell: 440 per cell on Istella-S, 176 GB of
# global traffic for 100,000 x 2,000), then a second matrix for the
# log-kernel, then one thread per query ROW walking 100,000 cells twice with
# `identical_exp` in the inner loop, so the busiest stage ran on
# `n_query / lse_tpb` blocks (16 on the lane's shape).
#
# OURS NOW, under IDENTICAL with no identity trace recording and one of the
# three unexpanded metrics (euclidean, l1, chebyshev):
#   1. `kde_tiled_logk_kernel`: THEIR tile geometry and 2D grid, but every
#      cell's arithmetic is the staged path's, operation for operation:
#      `l2_unexp_core` / `l1_core` / `linf_core` over the features in
#      ascending order (the feature tiles are walked in order and a cell's
#      accumulator persists across them), `identical_sqrt` for euclidean,
#      `compute_log_kernel(ftz(dist))`, `ftz(logk + logw[j])` when weighted.
#      `ftz` of a training value moves from the use to the tile load; `ftz`
#      is idempotent, so no bit moves. The log-kernel is WRITTEN to the
#      `n_query x n_train` matrix (the distance matrix is never allocated)
#      and each (query, chunk) thread keeps the chunk's max by strict `>`
#      from `-inf`. DEVIATION 2626 (2026-09-11): the 64 accumulators of a
#      cell tile are one `SIMD[float32, 64]` value in registers, advanced
#      a whole tile row per feature (`ftz_simd`, `identical_mul_add_simd`,
#      lane-wise `abs` and a strict `>` select); each lane is its scalar
#      core operation for operation, so the matrix is unchanged.
#   2. `kde_rowmax_reduce_kernel`: the chunk maxima folded in ascending
#      chunk order by strict `>`. The staged fold is strict `>` from
#      `logk[0]` over ascending `j`; both return the value AND the bits of
#      the first index that attains the maximum (the only case where two
#      equal values have different bits is -0.0/+0.0, row 39, and the first
#      one still wins), and a seed of `-inf` is replaced by any cell that is
#      not `-inf`, so the two folds agree on every input, including the
#      all-`-inf` row of DEVIATION 603.
#   3. `kde_lse_terms_kernel`: `ftz(identical_exp(ftz(logk - rowmax)))` per
#      cell, in place, one thread per cell (the staged inner term, moved out
#      of the serial loop; it depends on nothing but its own cell and the
#      row's max).
#   4. `kde_lse_serial_sum_kernel`: `s = ftz(s + term)` over ascending `j`,
#      then `ftz(identical_log(s) + max)`: the staged sum in the staged
#      order. DEVIATION 603's `-inf` row is checked first, as before.
# Nothing here is a new summation order: the only sum is the serial one.
# The grid, the block width and the chunk length are SCHEDULING and move no
# bit; `kde/checks/kde_check.mojo::check_kde_tiled_equals_staged` asserts
# tiled == staged bit for bit over 6 kernels x 3 metrics x weighted and
# unweighted x shapes that straddle every tile and chunk edge, under two
# schedules. The staged path still runs whenever a trace records (the card
# certifies `kde.dists`), for cosine, sqeuclidean and minkowski, and under
# FAST (DEVIATION 2490), whose codegen contraction is not
# pinned and so could differ between two loop shapes.
# MEASURED: `kde/checks/kde_stage_profile.mojo` and the lane's race on the
# H100; numbers in `kde/README.md` and `bench/OPPONENT_REFERENCE.md`.
comptime KDE_TILED_FEAT = 64
comptime KDE_TILED_CELL = 64
comptime KDE_TILED_TILE_FLOATS = KDE_TILED_FEAT * KDE_TILED_CELL
# DEVIATION 2626 also sets the tiled pass's DEFAULT SCHEDULE from the sweep
# in `kde/checks/kde_stage_profile.mojo` (H100, pod ur95zh3h9qbx2p, 3
# repetitions after a warm-up, 100,000 fit rows x 2,000 queries). Chunks of
# 256 train rows beat 1,024 on both shapes (d = 220: 36.5 against 41.1 ms;
# d = 11: 26.7 against 27.3 ms) and 4,096 loses on both; a 128-thread query
# block beats 256 at d = 220 (36.5 against 38.9 ms) and ties it at d = 11.
# More, shorter chunks give the 2D grid more blocks to fill the GPU with and
# keep each thread's `logk` writes closer together. A block width and a chunk
# length are SCHEDULING: the gate asserts the same bits across schedules
# (`check_kde_tiled_equals_staged` runs q_tpb 32 with 100-row chunks beside
# the defaults) and the profile hashed nine of them equal on both shapes.
comptime KDE_TILED_Q_TPB = 128
comptime KDE_TILED_CHUNK_ROWS = 256


def kde_identical_tiled_applies(metric: Int, trace_enabled: Bool) -> Bool:
    """DEVIATION 2625's dispatch rule, one definition for the entry and the
    gate that proves the entry reaches the tiled pass."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        if trace_enabled:
            return False
        return (
            metric == DIST_L2_SQRT_UNEXPANDED
            or metric == DIST_L1
            or metric == DIST_LINF
        )
    return False


def kde_tiled_logk_kernel(
    logk: MutPointer[Float32, MutAnyOrigin],
    part_max: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    n_chunks_in: Int32,
    chunk_rows_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
    store_logk_in: Int32,
    trans_in: Int32,
):
    """DEVIATION 2625, step 1. Grid x: query blocks of `block_dim.x`
    threads; grid y: train chunks of `chunk_rows_in` rows. Writes
    `logk[q * n_train + j]` for the chunk's `j` and `part_max[q * n_chunks
    + chunk]`.

    DEVIATION 2690: `store_logk_in == 0` elides the `logk` write and keeps
    everything else -- the same cells in the same order through the same
    arithmetic, the same strict `>` fold into the same `part_max`. That is
    the fused pass's row-max pass, and `logk` may then be any one-float
    buffer. The row max it writes is therefore the tiled path's own, which
    is what lets the fused sum below reproduce the staged bits."""
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var n_chunks = Int(n_chunks_in)
    var chunk_rows = Int(chunk_rows_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric = Int(metric_in)
    var store_logk = Int(store_logk_in) != 0
    # DEVIATION 2691: 1 writes the cell at `j * n_query + q` (train-major),
    # 0 at `q * n_train + j` (the query-major layout cuML's matrix has).
    var trans = Int(trans_in) != 0
    var tpb = Int(block_dim.x)
    var tid = Int(thread_idx.x)
    var q = Int(block_idx.x) * tpb + tid
    var chunk = Int(block_idx.y)
    var valid = q < n_query and chunk < n_chunks
    var j_begin = chunk * chunk_rows
    var j_end = j_begin + chunk_rows
    if j_end > n_train:
        j_end = n_train

    var tile = stack_allocation[
        KDE_TILED_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()

    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var m = neg_inf
    var qbase = q * d
    var obase = q * n_train

    var j_base = j_begin
    while j_base < j_end:
        var cells = j_end - j_base
        if cells > KDE_TILED_CELL:
            cells = KDE_TILED_CELL
        # DEVIATION 2626: the cell tile's accumulators as ONE SIMD value in
        # registers, lane c = cell c. Every lane runs the scalar core's
        # operations in the scalar core's order (see the block comment
        # above `KDE_TILED_FEAT`); lanes past `cells` fold the tile's zero
        # padding and are never read.
        var acc = SIMD[DType.float32, KDE_TILED_CELL](0.0)
        var f0 = 0
        while f0 < d:
            var feats = d - f0
            if feats > KDE_TILED_FEAT:
                feats = KDE_TILED_FEAT
            # Cooperative load, slot = feat * CELL + cell (their layout).
            barrier()
            var idx = tid
            while idx < KDE_TILED_TILE_FLOATS:
                var feat = idx // KDE_TILED_CELL
                var cell = idx - feat * KDE_TILED_CELL
                var v = Float32(0.0)
                if cell < cells and feat < feats:
                    v = ftz(train.unsafe_load((j_base + cell) * d + f0 + feat))
                tile.unsafe_store(idx, v)
                idx += tpb
            barrier()
            if valid:
                # DEVIATION 2626: one tile row (64 train values of feature
                # `f0 + feat`) against the query value, lane by lane:
                #   euclidean  `l2_unexp_core`: diff = ftz(q - t);
                #              acc = ftz(identical_mul_add(diff, diff, acc))
                #   l1         `l1_core`: acc = ftz(acc + abs(ftz(q - t)))
                #   chebyshev  `linf_core`: diff = abs(ftz(q - t));
                #              acc = diff > acc ? diff : acc (row 39, strict)
                # `ftz_simd` is `ftz` on each lane and
                # `identical_mul_add_simd` is one `fma` per lane, so each
                # lane is bit for bit the scalar core it replaces.
                if metric == DIST_L2_SQRT_UNEXPANDED:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, KDE_TILED_CELL](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=KDE_TILED_CELL](feat * KDE_TILED_CELL)
                        acc = l2_unexp_core_simd[KDE_TILED_CELL](acc, qv, row)  # the one distance body (audit w530-t3a)
                elif metric == DIST_L1:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, KDE_TILED_CELL](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=KDE_TILED_CELL](feat * KDE_TILED_CELL)
                        acc = ftz_simd[KDE_TILED_CELL](
                            acc + abs(ftz_simd[KDE_TILED_CELL](qv - row))
                        )
                else:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, KDE_TILED_CELL](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=KDE_TILED_CELL](feat * KDE_TILED_CELL)
                        var diff = abs(ftz_simd[KDE_TILED_CELL](qv - row))
                        acc = diff.gt(acc).select(diff, acc)
            f0 += KDE_TILED_FEAT
        if valid:
            for c in range(cells):
                var dist = acc[c]
                if metric == DIST_L2_SQRT_UNEXPANDED:
                    # `pairwise_unexpanded_kernel`'s epilog.
                    dist = kde_euclidean_distance(dist, bandwidth, kernel)
                # `log_kernel_matrix_kernel`'s cell.
                var v = compute_log_kernel(ftz(dist), bandwidth, kernel)
                if has_weights:
                    # `add_log_weights_kernel`'s cell.
                    v = ftz(v + logw.unsafe_load(j_base + c))
                if store_logk:
                    if trans:
                        logk.unsafe_store((j_base + c) * n_query + q, v)
                    else:
                        logk.unsafe_store(obase + j_base + c, v)
                # Row 39: strict `>`, the first index attaining the max wins.
                if v > m:
                    m = v
        j_base += KDE_TILED_CELL
    if valid:
        part_max.unsafe_store(q * n_chunks + chunk, m)


def kde_rowmax_reduce_kernel(
    rowmax: MutPointer[Float32, MutAnyOrigin],
    part_max: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_chunks_in: Int32,
):
    """DEVIATION 2625, step 2: the chunk maxima in ascending chunk order,
    strict `>` (row 39), one thread per query."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_query_in):
        return
    var n_chunks = Int(n_chunks_in)
    var base = i * n_chunks
    var m = part_max.unsafe_load(base)
    for b in range(1, n_chunks):
        var v = part_max.unsafe_load(base + b)
        if v > m:
            m = v
    rowmax.unsafe_store(i, m)


def kde_lse_terms_kernel(
    logk: MutPointer[Float32, MutAnyOrigin],
    rowmax: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    trans_in: Int32,
):
    """DEVIATION 2625, step 3: `logsumexp_kernel`'s term
    `ftz(identical_exp(ftz(logk - max)))`, in place, one thread per cell.
    A row whose max is `-inf` (DEVIATION 603) is left untouched: step 4
    never reads it.

    DEVIATION 2691: the cell's own value does not depend on the layout, only
    on WHICH query owns it, so the layout changes one index -- `idx //
    n_train` query-major, `idx % n_query` train-major."""
    var n_train = Int(n_train_in)
    var n_query = Int(n_query_in)
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx >= n_query * n_train:
        return
    var qi = idx // n_train
    if Int(trans_in) != 0:
        qi = idx % n_query
    var mx = rowmax.unsafe_load(qi)
    if mx == bitcast[DType.float32](UInt32(0xFF800000)):
        return
    logk.unsafe_store(idx, lse_exp(logk.unsafe_load(idx), mx))


def kde_lse_serial_sum_kernel(
    terms: MutPointer[Float32, MutAnyOrigin],
    rowmax: MutPointer[Float32, MutAnyOrigin],
    lse: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    trans_in: Int32,
):
    """DEVIATION 2625, step 4: `logsumexp_kernel`'s serial ascending sum and
    its `log(sum) + max`, one thread per query, DEVIATION 603 first.

    ============ DEVIATION 2691 (2026-09-12): THE TRAIN-MAJOR READ IS
    ============ SLOWER, MEASURED, AND IS THEREFORE OFF ==================
    THE ARGUMENT THAT FAILED. The fold is one thread per query walking
    `j = 0 .. n_train - 1`. In the query-major layout the 32 threads of a
    warp read 32 addresses `n_train * 4` bytes apart, which reads as the
    textbook uncoalesced access, and the profile charges this kernel 9.5 ms
    of a 36.9 ms device entry. Train-major (`j * n_query + q`) puts cell `j`
    of every query side by side, so a warp reading one `j` reads 128
    contiguous bytes -- "obviously" the coalesced form.
    WHAT THE MEASUREMENT SAID (H100, pod ndscc544rcf8ek, both profile
    shapes, `kde/checks/kde_stage_profile.mojo`): the fold goes from 9.48 ms
    to 37.74 ms, and the whole tiled entry from 36.9 ms to 64.1 ms at
    d = 220 and 26.9 ms to 52.5 ms at d = 11. FOUR TIMES WORSE, not better.
    The coalescing argument counts transactions per warp-step and misses
    what each layout does to a THREAD's stream: query-major gives every
    thread one long sequential run, so a single 128-byte line serves 32 of
    its iterations and the whole matrix is read as 2,000 streaming rows.
    Train-major gives each thread an `n_query * 4` byte stride, so the same
    line is touched for 4 bytes and dropped, and 2,000 strided streams
    thrash where 2,000 sequential ones streamed.
    The layout is kept as a parameter, defaulting OFF, because a refuted
    idea with a number on it is worth more than one that was never tried.
    IT MOVES NO BIT either way: the ORDER each thread sums in is untouched
    -- still ascending `j`, still `ftz(s + t)`, still left-associated -- and
    so is every term's value; only the address changes, which is why
    `check_kde_tiled_equals_staged` holds both layouts to the staged bits.
    ======================================================================"""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n_query = Int(n_query_in)
    if i >= n_query:
        return
    var n_train = Int(n_train_in)
    var mx = rowmax.unsafe_load(i)
    if mx == bitcast[DType.float32](UInt32(0xFF800000)):
        lse.unsafe_store(i, mx)
        return
    var base = i * n_train
    var s = Float32(0.0)
    if Int(trans_in) != 0:
        for j in range(n_train):
            s = ftz(s + terms.unsafe_load(j * n_query + i))
    else:
        for j in range(n_train):
            s = ftz(s + terms.unsafe_load(base + j))
    lse.unsafe_store(i, lse_finish(mx, s))


# ===========================================================================
# lane/gap-classical-nv (2026-10-02): steps 3 and 4 in ONE kernel, one BLOCK
# per query. `kde_lse_terms_kernel` read and rewrote the whole 800 MB matrix
# and `kde_lse_serial_sum_kernel` then put 2,000 threads (16 blocks on a
# 142-SM L40S) on 100,000-step chains reading it again. Here a block's
# threads compute a tile of the query's terms (the terms kernel's exact
# expression, coalesced reads, nothing written back) into shared memory
# while thread 0 folds the PREVIOUS tile with `ftz(s + t)` in ascending `j`
# (double buffered, one barrier per tile). The owner sees `t_0 .. t_{n-1}`
# in the serial kernel's order, so `lse` is that kernel's, bit for bit.
# The two kernels stay for the profile checks (kde_stage_profile, kde_dist_attribution).
# ===========================================================================
# TOMBSTONE: MOJOLEARN_KDE_BLOCK_SUM_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 8b543e49e0.
# Restore: git apply experiments/removed/MOJOLEARN_KDE_BLOCK_SUM_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime KDE_BLOCK_SUM removed; always True, nothing read it.)
comptime KDE_BLOCK_SUM_TPB = 256
comptime KDE_BLOCK_SUM_TILE = 1024


def kde_lse_block_sum_kernel(
    logk: MutPointer[Float32, MutAnyOrigin],
    rowmax: MutPointer[Float32, MutAnyOrigin],
    lse: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    trans_in: Int32,
):
    """Steps 3 + 4 for query `block_idx.x`; `block_dim == KDE_BLOCK_SUM_TPB`."""
    var q = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var trans = Int(trans_in) != 0
    if q >= n_query:
        return
    var mx = rowmax.unsafe_load(q)
    if mx == bitcast[DType.float32](UInt32(0xFF800000)):
        # block-uniform: no thread reaches a barrier below
        if tid == 0:
            lse.unsafe_store(q, mx)
        return
    comptime T = KDE_BLOCK_SUM_TILE
    var sh = stack_allocation[
        2 * T, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var n_tiles = (n_train + T - 1) // T
    var s = Float32(0.0)
    for r in range(n_tiles + 1):
        if r < n_tiles:
            var j0 = r * T
            var buf = (r % 2) * T
            var i = tid
            while i < T:
                var j = j0 + i
                if j < n_train:
                    var idx = j * n_query + q if trans else q * n_train + j
                    sh[unsafe_offset=buf + i] = lse_exp(logk.unsafe_load(idx), mx)
                i += KDE_BLOCK_SUM_TPB
        if r >= 1 and tid == 0:
            var pb = ((r - 1) % 2) * T
            var cnt = n_train - (r - 1) * T
            if cnt > T:
                cnt = T
            for i in range(cnt):
                s = ftz(s + sh[unsafe_offset=pb + i])
        barrier()
    if tid == 0:
        lse.unsafe_store(q, lse_finish(mx, s))


def kde_score_samples_tiled_identical(
    ctx: DeviceContext,
    mut train: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    sum_weights: Float32,
    n_train: Int,
    n_query: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    mut scores: DeviceBuffer[DType.float32],
    elem_tpb: Int = KDE_ELEM_TPB,
    lse_tpb: Int = KDE_LSE_TPB,
    q_tpb: Int = KDE_TILED_Q_TPB,
    chunk_rows_in: Int = KDE_TILED_CHUNK_ROWS,
    transposed: Bool = False,
) raises:
    """DEVIATION 2625's host side: log-weights (if any), the tiled
    log-kernel matrix, the row max, the terms, the serial sum, the staged
    normalization. Five or six launches, one drain. `q_tpb` and
    `chunk_rows_in` are scheduling, here so the gate can vary them.

    `transposed` is DEVIATION 2691's train-major layout, and it DEFAULTS
    OFF because it was MEASURED SLOWER (the fold goes 9.5 ms to 37.7 ms; see
    that deviation's note on `kde_lse_serial_sum_kernel`). The default is
    the query-major layout, cuML's own and this lane's before. The
    parameter stays so the gate can hold both layouts to the same bits and
    the profile can time them against each other in one process."""
    if n_query <= 0 or n_train <= 0 or n_features <= 0:
        raise Error(
            "kde: n_query, n_train and n_features must be positive, got "
            + String(n_query) + ", " + String(n_train) + ", " + String(n_features)
        )
    if (
        metric != DIST_L2_SQRT_UNEXPANDED
        and metric != DIST_L1
        and metric != DIST_LINF
    ):
        raise Error(
            "kde: the tiled pass takes euclidean, l1 or"
            " chebyshev; metric value " + String(metric)
        )
    if elem_tpb <= 0 or lse_tpb <= 0 or q_tpb <= 0 or chunk_rows_in <= 0:
        raise Error("kde: block widths and the chunk length must be positive")
    if q_tpb > KDE_TILED_TILE_FLOATS:
        raise Error("kde: q_tpb must not exceed the tile (" + String(KDE_TILED_TILE_FLOATS) + ")")
    validate_metric_arg(metric, Float32(2.0))
    # Grid y stays inside every vendor's 65,535 limit.
    var chunk_rows = chunk_rows_in
    var min_rows = (n_train + 32767) // 32768
    if chunk_rows < min_rows:
        chunk_rows = min_rows
    var n_chunks = (n_train + chunk_rows - 1) // chunk_rows
    var cells = n_query * n_train

    var logw: DeviceBuffer[DType.float32]
    if has_weights:
        logw = ctx.enqueue_create_buffer[DType.float32](n_train)
        ctx.enqueue_function[log_weights_kernel](
            logw.unsafe_ptr(),
            weights.unsafe_ptr(),
            Int32(n_train),
            grid_dim=((n_train + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
    else:
        logw = ctx.enqueue_create_buffer[DType.float32](1)
    var logk = ctx.enqueue_create_buffer[DType.float32](cells)
    var part = ctx.enqueue_create_buffer[DType.float32](n_query * n_chunks)
    var rowmax = ctx.enqueue_create_buffer[DType.float32](n_query)
    var lse = ctx.enqueue_create_buffer[DType.float32](n_query)
    ctx.enqueue_function[kde_tiled_logk_kernel](
        logk.unsafe_ptr(),
        part.unsafe_ptr(),
        query.unsafe_ptr(),
        train.unsafe_ptr(),
        logw.unsafe_ptr(),
        Int32(n_query),
        Int32(n_train),
        Int32(n_features),
        Int32(n_chunks),
        Int32(chunk_rows),
        Int32(1 if has_weights else 0),
        bandwidth,
        Int32(kernel),
        Int32(metric),
        Int32(1),
        Int32(1 if transposed else 0),
        grid_dim=((n_query + q_tpb - 1) // q_tpb, n_chunks, 1),
        block_dim=(q_tpb, 1, 1),
    )
    # box-run-2-kde (2026-10-05): under the chunked log-sum-exp (IDENTICAL
    # default, KDE_IDN_CHUNK_LSE) these three metrics fold in
    # `kde_chunk_rows_for(n_train)` chunks on every route: the entry, the
    # staged/trace pass and the host column. This pass then folds its
    # stored matrix in those same chunks (the staged pass's two kernels,
    # layout-aware), so a q_tpb / chunk_rows_in schedule or the layout
    # never moves a bit and the pass agrees with the entry and the host.
    # `chunk_rows_in` stays the max-pass grid only. With
    # FAST the serial
    # fold below runs, the staged pass's and the host's serial fold.
    if kde_chunk_lse_metric_applies(metric):
        var lse_rows = kde_chunk_rows_for(n_train)
        var lse_chunks = (n_train + lse_rows - 1) // lse_rows
        var cpart = ctx.enqueue_create_buffer[DType.float32](n_query * lse_chunks)
        var cpsum = ctx.enqueue_create_buffer[DType.float32](n_query * lse_chunks)
        ctx.enqueue_function[kde_chunk_lse_matrix_kernel](
            cpart.unsafe_ptr(),
            cpsum.unsafe_ptr(),
            logk.unsafe_ptr(),
            Int32(n_query),
            Int32(n_train),
            Int32(lse_chunks),
            Int32(lse_rows),
            Int32(1 if transposed else 0),
            grid_dim=((n_query + lse_tpb - 1) // lse_tpb, lse_chunks, 1),
            block_dim=(lse_tpb, 1, 1),
        )
        ctx.enqueue_function[kde_chunk_lse_reduce_rowmax_kernel](
            lse.unsafe_ptr(),
            rowmax.unsafe_ptr(),
            cpart.unsafe_ptr(),
            cpsum.unsafe_ptr(),
            Int32(n_query),
            Int32(lse_chunks),
            grid_dim=((n_query + lse_tpb - 1) // lse_tpb, 1, 1),
            block_dim=(lse_tpb, 1, 1),
        )
        var c_log_sw = ftz(identical_log(sum_weights))
        var c_norm = log_kernel_norm(kernel, bandwidth, n_features)
        ctx.enqueue_function[normalize_scores_kernel](
            scores.unsafe_ptr(),
            lse.unsafe_ptr(),
            Int32(n_query),
            c_log_sw,
            c_norm,
            grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
        ctx.synchronize()
        _ = cpart^
        _ = cpsum^
        _ = logk^
        _ = part^
        _ = rowmax^
        _ = lse^
        _ = logw^
        return
    ctx.enqueue_function[kde_rowmax_reduce_kernel](
        rowmax.unsafe_ptr(),
        part.unsafe_ptr(),
        Int32(n_query),
        Int32(n_chunks),
        grid_dim=((n_query + lse_tpb - 1) // lse_tpb, 1, 1),
        block_dim=(lse_tpb, 1, 1),
    )
    ctx.enqueue_function[kde_lse_block_sum_kernel](
        logk.unsafe_ptr(),
        rowmax.unsafe_ptr(),
        lse.unsafe_ptr(),
        Int32(n_query),
        Int32(n_train),
        Int32(1 if transposed else 0),
        grid_dim=(n_query, 1, 1),
        block_dim=(KDE_BLOCK_SUM_TPB, 1, 1),
    )
    var log_sw = ftz(identical_log(sum_weights))
    var norm = log_kernel_norm(kernel, bandwidth, n_features)
    ctx.enqueue_function[normalize_scores_kernel](
        scores.unsafe_ptr(),
        lse.unsafe_ptr(),
        Int32(n_query),
        log_sw,
        norm,
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    ctx.synchronize()
    _ = logk^
    _ = part^
    _ = rowmax^
    _ = lse^
    _ = logw^


# ===========================================================================
# DEVIATION 2690 (2026-09-12): THE LOG-KERNEL MATRIX IS NEVER WRITTEN, AND
# THE SUMMATION ORDER IS STILL THE STAGED PATH'S
# ===========================================================================
# DEVIATION 2625 kept cuML's shape: an `n_query x n_train` log-kernel matrix
# in device memory, read twice more (the terms in place, then the serial
# fold). At the classical lane's KDE block that matrix is 2,000 x 100,000
# floats = 800 MB, and the traffic, not the arithmetic, is what the profile
# measures: the cells are written by one thread per query, so a warp's 32
# stores land 400 KB apart and neither the write nor the fold's re-read
# coalesces. cuML never materializes it.
#
# WHY IT COULD NOT SIMPLY BE FUSED. The fold is
# `s = ftz(s + term_j)` for `j = 0 .. n_train - 1`, left-associated, and
# under IDENTICAL that order IS the answer: reassociating it (a block tree,
# a warp fold, an atomic) changes the bits, which is why
# `logsumexp_kernel`'s docstring refuses the tree and why the FAST fused
# pass (DEVIATION 2490) is FAST-only -- its online rescaling is a different
# summation. A dependent chain of `n_train` adds also cannot be split, so
# ONE thread must own each query's sum. One thread per query is 2,000
# threads on a 132-SM card, which is why a naive fusion is far slower than
# the matrix it saves.
#
# WHAT THIS DEVIATION DOES. It splits the two jobs that were welded
# together. The EXPENSIVE job (a cell's distance, log-kernel, log-weight and
# `exp`) is per-cell and thread-independent, so it is spread over `H`
# HELPER threads per query. The ORDER-BOUND job (the adds) stays in ONE
# owner thread per query, which reads the helpers' terms out of shared
# memory in ascending `j` and folds them with the staged `ftz(s + t)`. Per
# 64-row tile the helpers compute 64 terms in parallel, the block
# synchronizes, and the owner folds those 64 in order -- so the accumulator
# sees exactly `t_0, t_1, ... t_{n_train-1}`, the order
# `kde_lse_serial_sum_kernel` defines, and the bits are that kernel's.
# Two passes over the data replace three passes over an 800 MB matrix:
#   1. `kde_tiled_logk_kernel` with `store_logk = 0` -- the row max only,
#      chunked over grid y exactly as today, so `part_max` and the
#      `kde_rowmax_reduce_kernel` fold are unchanged code on unchanged
#      values;
#   2. `kde_fused_sum_kernel` -- recomputes each cell and folds it.
#
# ===========================================================================
# THE VERDICT IS THAT THIS IS SLOWER, AND IT IS THEREFORE OPT-IN
# (`fused_only`), NOT THE DEFAULT.
# ===========================================================================
# H100, pod ndscc544rcf8ek, `kde/checks/kde_stage_profile.mojo`, 100,000 fit
# rows x 2,000 queries, the whole device entry, best of a 13-point schedule
# sweep against the tiled matrix pass it would replace:
#
#   | shape   | tiled matrix | fused, default | fused, best schedule |
#   | d = 220 |    36.9 ms   |    109.8 ms    |  91.1 ms (k2, 512)   |
#   | d = 11  |    26.9 ms   |     22.7 ms    |  21.3 ms (k2, 512)   |
#
# WHY, and it is not the arithmetic: the two passes do the same per-cell
# work, but they cannot have the same GRID. The max pass chunks the train
# rows across grid y (391 chunks x 16 query blocks = 6,256 blocks at the
# lane's shape), because a max may be folded from chunk maxima. The sum pass
# CANNOT be chunked that way -- the fold is a dependent chain over all of
# `j`, so every one of a query's terms must reach ONE thread -- which costs
# it the grid-y dimension and leaves 125 blocks to fill 132 SMs. Measured
# alone, that sum pass is 84.6 ms at d = 220 against the 36.9 ms that the
# matrix write (26.5, of which only ~1.5 is the store), the terms kernel
# (0.9) and the serial fold (9.5) cost together. The 800 MB round trip is
# real but it is CHEAPER than the parallelism the fold gives up for it, at
# this query count. It is the narrow shape (d = 11), where per-cell epilog
# dominates and the matrix traffic is the same, that comes closest.
# WHEN IT WOULD WIN: the sum pass's parallelism is `n_query * H`, so its
# deficit shrinks as `n_query` grows. At 2,000 queries it loses; a caller
# scoring hundreds of thousands of queries is the case to re-measure, and
# that is what `fused_only` is for. THE FAST TIER ALREADY FUSES
# (DEVIATION 2490) and is unaffected by any of this.
#
# SCHEDULING, NOT ARITHMETIC. `K` (cells per helper, so `H = 64 / K`
# helpers per query) and the block width are a schedule: they change which
# thread computes a term, never a term's value and never the fold's order.
# `check_kde_tiled_equals_staged` runs two of them against the staged path
# and `kde/checks/kde_stage_profile.mojo` hashes a sweep of them equal.
comptime KDE_FUSED_ID_MAXQ = 64
comptime KDE_FUSED_ID_K = 4
comptime KDE_FUSED_ID_TPB = 256


def kde_fused_sum_kernel[K: Int](
    lse: MutPointer[Float32, MutAnyOrigin],
    rowmax: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
):
    """DEVIATION 2690, pass 2: every cell of a query's row recomputed and
    folded in ascending `j`, with no matrix anywhere.

    `K` cells per thread, so `H = 64 / K` threads share one query and
    `block_dim.x / H` queries share a block. Thread `tid` takes query slot
    `ql = tid // H` and cells `h * K .. h * K + K - 1` of each 64-row tile,
    `h = tid - ql * H`. The per-cell arithmetic is
    `kde_tiled_logk_kernel`'s, lane for lane (see the block comment above
    `KDE_TILED_FEAT`); the term is `kde_lse_terms_kernel`'s
    `ftz(identical_exp(ftz(logk - max)))`; the fold and the epilog are
    `kde_lse_serial_sum_kernel`'s `ftz(s + t)` and
    `ftz(identical_log(s) + max)`, including DEVIATION 603's all--inf row.

    THE BARRIERS ARE BLOCK-WIDE AND UNCONDITIONAL. Every thread runs the
    same tile loop and the same feature loop (their trip counts are
    `n_train` and `d`, never a thread's own data), so a thread whose query
    is past the end still reaches each `barrier()`. The owner's fold sits
    between the barrier that follows the helpers' term writes and the next
    tile's first barrier, so no helper can overwrite a term the owner has
    not read. This is the AMD lesson of DEVIATION 2600 (a peeled block that
    skipped a block-wide sync was correct on 32-lane hardware and wrong on
    64): the sync is not conditional on anything."""
    comptime H = KDE_TILED_CELL // K
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric = Int(metric_in)
    var tpb = Int(block_dim.x)
    var tid = Int(thread_idx.x)
    var qpb = tpb // H
    var ql = tid // H
    var h = tid - ql * H
    var q = Int(block_idx.x) * qpb + ql
    var valid = q < n_query

    var tile = stack_allocation[
        KDE_TILED_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var terms = stack_allocation[
        KDE_FUSED_ID_MAXQ * KDE_TILED_CELL,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()

    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var mx = neg_inf
    if valid:
        mx = rowmax.unsafe_load(q)
    # DEVIATION 603: a row whose max is -inf is -inf, and its terms are
    # never summed (`kde_lse_serial_sum_kernel` returns before the fold).
    var dead = mx == neg_inf
    var s = Float32(0.0)
    var qbase = q * d
    var tbase = ql * KDE_TILED_CELL + h * K

    var j_base = 0
    while j_base < n_train:
        var cells = n_train - j_base
        if cells > KDE_TILED_CELL:
            cells = KDE_TILED_CELL
        var acc = SIMD[DType.float32, K](0.0)
        var f0 = 0
        while f0 < d:
            var feats = d - f0
            if feats > KDE_TILED_FEAT:
                feats = KDE_TILED_FEAT
            # Cooperative load, slot = feat * CELL + cell (their layout).
            barrier()
            var idx = tid
            while idx < KDE_TILED_TILE_FLOATS:
                var feat = idx // KDE_TILED_CELL
                var cell = idx - feat * KDE_TILED_CELL
                var v = Float32(0.0)
                if cell < cells and feat < feats:
                    v = ftz(train.unsafe_load((j_base + cell) * d + f0 + feat))
                tile.unsafe_store(idx, v)
                idx += tpb
            barrier()
            if valid:
                # DEVIATION 2626's cores, over this thread's K cells.
                if metric == DIST_L2_SQRT_UNEXPANDED:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, K](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=K](feat * KDE_TILED_CELL + h * K)
                        acc = l2_unexp_core_simd[K](acc, qv, row)  # the one distance body (audit w530-t3a)
                elif metric == DIST_L1:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, K](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=K](feat * KDE_TILED_CELL + h * K)
                        acc = ftz_simd[K](acc + abs(ftz_simd[K](qv - row)))
                else:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, K](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=K](feat * KDE_TILED_CELL + h * K)
                        var diff = abs(ftz_simd[K](qv - row))
                        acc = diff.gt(acc).select(diff, acc)
            f0 += KDE_TILED_FEAT
        # The helpers' terms, `kde_tiled_logk_kernel`'s epilog followed by
        # `kde_lse_terms_kernel`'s cell.
        if valid:
            comptime for c in range(K):
                var jj = h * K + c
                var t = Float32(0.0)
                if jj < cells and not dead:
                    var dist = acc[c]
                    if metric == DIST_L2_SQRT_UNEXPANDED:
                        dist = kde_euclidean_distance(dist, bandwidth, kernel)
                    var v = compute_log_kernel(ftz(dist), bandwidth, kernel)
                    if has_weights:
                        v = ftz(v + logw.unsafe_load(j_base + jj))
                    t = lse_exp(v, mx)
                terms.unsafe_store(tbase + c, t)
        barrier()
        # THE ORDER-BOUND STEP: one thread, ascending j, the staged add.
        if valid and h == 0 and not dead:
            var fold_base = ql * KDE_TILED_CELL
            for c in range(cells):
                s = ftz(s + terms.unsafe_load(fold_base + c))
        j_base += KDE_TILED_CELL
    if valid and h == 0:
        if dead:
            lse.unsafe_store(q, mx)
        else:
            lse.unsafe_store(q, lse_finish(mx, s))


def _launch_fused_sum[K: Int](
    ctx: DeviceContext,
    mut lse: DeviceBuffer[DType.float32],
    mut rowmax: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut train: DeviceBuffer[DType.float32],
    mut logw: DeviceBuffer[DType.float32],
    n_query: Int,
    n_train: Int,
    n_features: Int,
    has_weights: Bool,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    grid: Int,
    tpb: Int,
) raises:
    """One `K` of DEVIATION 2690's pass 2, so the dispatch below is a line
    per schedule rather than a copy of the argument list per schedule."""
    ctx.enqueue_function[kde_fused_sum_kernel[K]](
        lse.unsafe_ptr(),
        rowmax.unsafe_ptr(),
        query.unsafe_ptr(),
        train.unsafe_ptr(),
        logw.unsafe_ptr(),
        Int32(n_query),
        Int32(n_train),
        Int32(n_features),
        Int32(1 if has_weights else 0),
        bandwidth,
        Int32(kernel),
        Int32(metric),
        grid_dim=(grid, 1, 1),
        block_dim=(tpb, 1, 1),
    )


def kde_score_samples_fused_identical(
    ctx: DeviceContext,
    mut train: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    sum_weights: Float32,
    n_train: Int,
    n_query: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    mut scores: DeviceBuffer[DType.float32],
    elem_tpb: Int = KDE_ELEM_TPB,
    lse_tpb: Int = KDE_LSE_TPB,
    q_tpb: Int = KDE_TILED_Q_TPB,
    chunk_rows_in: Int = KDE_TILED_CHUNK_ROWS,
    k_cells: Int = KDE_FUSED_ID_K,
    sum_tpb: Int = KDE_FUSED_ID_TPB,
) raises:
    """DEVIATION 2690's host side: the row-max pass (the tiled kernel with
    its `logk` write elided), the chunk-max fold, the fused sum, the staged
    normalization. Four or five launches, one drain, and NO
    `n_query x n_train` buffer. `q_tpb` / `chunk_rows_in` schedule the max
    pass and `k_cells` / `sum_tpb` the sum pass; all four are scheduling,
    here so the gate and the profile can vary them."""
    if n_query <= 0 or n_train <= 0 or n_features <= 0:
        raise Error(
            "kde: n_query, n_train and n_features must be positive, got "
            + String(n_query) + ", " + String(n_train) + ", " + String(n_features)
        )
    if (
        metric != DIST_L2_SQRT_UNEXPANDED
        and metric != DIST_L1
        and metric != DIST_LINF
    ):
        raise Error(
            "kde: the fused pass takes euclidean, l1 or"
            " chebyshev; metric value " + String(metric)
        )
    if elem_tpb <= 0 or lse_tpb <= 0 or q_tpb <= 0 or chunk_rows_in <= 0 or sum_tpb <= 0:
        raise Error("kde: block widths and the chunk length must be positive")
    if q_tpb > KDE_TILED_TILE_FLOATS:
        raise Error("kde: q_tpb must not exceed the tile (" + String(KDE_TILED_TILE_FLOATS) + ")")
    if (
        k_cells != 1 and k_cells != 2 and k_cells != 4
        and k_cells != 8 and k_cells != 16 and k_cells != 32
    ):
        raise Error(
            "kde: the fused pass's k_cells must be 1, 2, 4, 8, 16 or 32, got "
            + String(k_cells)
        )
    var helpers = KDE_TILED_CELL // k_cells
    if sum_tpb % helpers != 0:
        raise Error(
            "kde: the sum block width (" + String(sum_tpb) + ") must be a multiple of"
            " the " + String(helpers) + " helpers a query takes at k_cells " + String(k_cells)
        )
    var qpb = sum_tpb // helpers
    if qpb > KDE_FUSED_ID_MAXQ:
        raise Error(
            "kde: that schedule puts " + String(qpb) + " queries in a block and the"
            " shared term tile holds " + String(KDE_FUSED_ID_MAXQ)
        )
    validate_metric_arg(metric, Float32(2.0))
    # box-run-2-kde (2026-10-05): under the chunked log-sum-exp (IDENTICAL
    # default, KDE_IDN_CHUNK_LSE) the owner thread's serial chain below is
    # not the version's fold. The matrix-free pass for the chunked fold IS
    # `kde_score_samples_chunk_lse_identical` (the entry's own route), so
    # this opt-in arm takes it: one parallel pass over (query, chunk), no
    # serial per-query chain, and the entry's, the staged pass's and the
    # host column's bits. `k_cells` / `sum_tpb` / `chunk_rows_in` schedule
    # only the serial-fold arm and are validated above either way. With
    # FAST the fused
    # serial fold below runs.
    if kde_chunk_lse_metric_applies(metric):
        kde_score_samples_chunk_lse_identical(
            ctx, train, query, weights, has_weights, sum_weights,
            n_train, n_query, n_features, bandwidth, kernel, metric, scores,
            elem_tpb, lse_tpb, q_tpb,
        )
        return
    # Grid y stays inside every vendor's 65,535 limit.
    var chunk_rows = chunk_rows_in
    var min_rows = (n_train + 32767) // 32768
    if chunk_rows < min_rows:
        chunk_rows = min_rows
    var n_chunks = (n_train + chunk_rows - 1) // chunk_rows

    var logw: DeviceBuffer[DType.float32]
    if has_weights:
        logw = ctx.enqueue_create_buffer[DType.float32](n_train)
        ctx.enqueue_function[log_weights_kernel](
            logw.unsafe_ptr(),
            weights.unsafe_ptr(),
            Int32(n_train),
            grid_dim=((n_train + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
    else:
        logw = ctx.enqueue_create_buffer[DType.float32](1)
    # The matrix that is not written. One float, so the kernel has a legal
    # pointer to ignore.
    var nologk = ctx.enqueue_create_buffer[DType.float32](1)
    var part = ctx.enqueue_create_buffer[DType.float32](n_query * n_chunks)
    var rowmax = ctx.enqueue_create_buffer[DType.float32](n_query)
    var lse = ctx.enqueue_create_buffer[DType.float32](n_query)
    ctx.enqueue_function[kde_tiled_logk_kernel](
        nologk.unsafe_ptr(),
        part.unsafe_ptr(),
        query.unsafe_ptr(),
        train.unsafe_ptr(),
        logw.unsafe_ptr(),
        Int32(n_query),
        Int32(n_train),
        Int32(n_features),
        Int32(n_chunks),
        Int32(chunk_rows),
        Int32(1 if has_weights else 0),
        bandwidth,
        Int32(kernel),
        Int32(metric),
        Int32(0),
        Int32(0),
        grid_dim=((n_query + q_tpb - 1) // q_tpb, n_chunks, 1),
        block_dim=(q_tpb, 1, 1),
    )
    ctx.enqueue_function[kde_rowmax_reduce_kernel](
        rowmax.unsafe_ptr(),
        part.unsafe_ptr(),
        Int32(n_query),
        Int32(n_chunks),
        grid_dim=((n_query + lse_tpb - 1) // lse_tpb, 1, 1),
        block_dim=(lse_tpb, 1, 1),
    )
    var grid = (n_query + qpb - 1) // qpb
    if k_cells == 1:
        _launch_fused_sum[1](ctx, lse, rowmax, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, grid, sum_tpb)
    elif k_cells == 2:
        _launch_fused_sum[2](ctx, lse, rowmax, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, grid, sum_tpb)
    elif k_cells == 4:
        _launch_fused_sum[4](ctx, lse, rowmax, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, grid, sum_tpb)
    elif k_cells == 8:
        _launch_fused_sum[8](ctx, lse, rowmax, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, grid, sum_tpb)
    elif k_cells == 16:
        _launch_fused_sum[16](ctx, lse, rowmax, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, grid, sum_tpb)
    else:
        _launch_fused_sum[32](ctx, lse, rowmax, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, grid, sum_tpb)
    var log_sw = ftz(identical_log(sum_weights))
    var norm = log_kernel_norm(kernel, bandwidth, n_features)
    ctx.enqueue_function[normalize_scores_kernel](
        scores.unsafe_ptr(),
        lse.unsafe_ptr(),
        Int32(n_query),
        log_sw,
        norm,
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    ctx.synchronize()
    _ = nologk^
    _ = part^
    _ = rowmax^
    _ = lse^
    _ = logw^


# ===========================================================================
# lane/apple-fast-kde2 (2026-10-03): THE 2D REGISTER-TILED FAST PASS ON APPLE
# ===========================================================================
# Cause (docs/apple-fast/notes/kde2.md@d1c4050591): DEVIATION 2490's fused pass is ONE
# THREAD PER QUERY over EVERY train row, `grid = ceil(n_query / 128)`: 16
# threadgroups on the board's 2,000 queries, each thread a serial chain of
# `n_train x d` FMAs (22 M on istella), and `d > KDE_FUSED_QREG` takes the
# wide arm that re-reads the query row from global memory per 13-row tile and
# keeps its accumulators in thread-private memory. istella FAST 1,539 ms
# against IDENTICAL 181 ms (M3 Ultra, board 0834).
#
# Here (FAST + Apple only, the default at every d): a block of
# KDE2_TPB threads owns KDE2_QT queries x KDE2_TT_ROWS train rows per step,
# each thread KDE2_QM x KDE2_TM cells in registers (the GEMM shape); both
# tiles are staged KDE2_FT features at a time, feature-major with a one-word
# pad so the fill and the inner loop are bank-conflict free; the train rows
# are chunked over `grid.y` so about KDE2_TARGET_BLOCKS blocks run; each
# thread folds its cells into an online log-sum-exp `(m, s)` per query, the
# KDE2_TT train groups of a block merge through threadgroup memory, and
# `kde2_merge_kernel` folds the per-chunk pairs (`lse = M + log(sum s_c *
# exp(m_c - M))`). The per-cell arithmetic is the fused kernel's; only the
# fold association changes, which FAST may do. Every other build compiles
# main's code unchanged: nothing below is reachable unless `_KDE2_FAST_APPLE`.
#
# The sibling defines compose on top of it (each also turns it on):
comptime _KDE2_FAST_APPLE = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
)
# TOMBSTONE: MOJOLEARN_KDE2_ALL (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: every kde2 define at once; istella no gain over DIMTILE alone (-0.6%), includes SAMPLE_FUSED (taxi +354%).
# Restore: git apply experiments/removed/MOJOLEARN_KDE2_ALL.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_KDE_LSE_FUSED (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: the kde2 chunk merge and the score normalization in one launch (kde2_merge_kernel[True], no lse buffer); with DIMTILE no istella gain, taxi jitter-dominated (kde2-lse-*).
# Restore: git apply experiments/removed/MOJOLEARN_KDE_LSE_FUSED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_KDE_NORM_FUSED (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: euclidean kde2 cells as |q|^2 + |t|^2 - 2 q.t (one FMA per feature, row norms precomputed); with DIMTILE no istella gain, taxi jitter-dominated (kde2-norm-*).
# Restore: git apply experiments/removed/MOJOLEARN_KDE_NORM_FUSED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_KDE_KERNEL_VARIANTS (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: the kde2 tile kernel instantiated per metric (and gaussian x euclidean) at compile time; with DIMTILE no istella gain, taxi jitter-dominated (kde2-variants-*).
# Restore: git apply experiments/removed/MOJOLEARN_KDE_KERNEL_VARIANTS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_KDE_SAMPLE_FUSED (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: the resident kde score enqueued with its download behind it and ONE drain per call (kde2_score_samples_fast_apple_to_host); taxi +354% (old base), no istella gain over DIMTILE.
# Restore: git apply experiments/removed/MOJOLEARN_KDE_SAMPLE_FUSED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_KDE_DIMTILE (force-on define, EXP:344 DROP; a no-op since the tile pass became the FAST + Apple
# default at every d, 2026-10-04) deleted 2026-12-03 by lane/purge-classical; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_KDE_DIMTILE.purge-classical.patch; record in docs/TOMBSTONES.md.
#: FAST + Apple DEFAULT since lane/apple-fast-batchv (2026-10-03) for
#: every n_features since 2026-10-04: M3 A/B vs main batchv-kde-dimtile-istella3
#: kde istella (d = 220) 137.2 -> 69.2 ms, mean_log_likelihood -222.27058 both;
#: taxi (d = 11) 9.0 -> 17.8 ms (the old gate kept main's fused pass). Quality
#: (tools/batchv_quality.sh, M2): score_samples within 9e-8 of the output scale.
# TOMBSTONE: MOJOLEARN_KDE_DIMTILE_OFF (old path, EXP:343 DROP; the FAST + Apple tile pass is the default) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 82d4e4de40.
# Restore: git apply experiments/removed/MOJOLEARN_KDE_DIMTILE_OFF.patch; record in docs/TOMBSTONES.md.
comptime KDE2_DIMTILE = _KDE2_FAST_APPLE
# TOMBSTONE: MOJOLEARN_LEGACY_NARROW_KDE_DIMTILE (old benchmark-tuned n_features > 32 gate, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 531563873b.
# Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_KDE_DIMTILE.patch; record in docs/TOMBSTONES.md.

#: Threads per block, and the thread grid over (queries, train rows).
comptime KDE2_TPB = 128
comptime KDE2_TQ = 16
comptime KDE2_TT = 8
#: Cells per thread: KDE2_QM queries (stride KDE2_TQ) x KDE2_TM train rows
#: (stride KDE2_TT), so a simdgroup's loads of one feature are consecutive.
# TOMBSTONE: MOJOLEARN_AFCL_G13 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at ab962d7d76.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_G13.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_G13: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
comptime KDE2_QM = 4
comptime KDE2_TM = 8
comptime KDE2_QT = KDE2_TQ * KDE2_QM
comptime KDE2_TT_ROWS = KDE2_TT * KDE2_TM
#: Features staged per chunk; the padded feature-major strides.
comptime KDE2_FT = 32
comptime KDE2_QS = KDE2_QT + 1
comptime KDE2_TS = KDE2_TT_ROWS + 1
#: Threadgroup memory of the tile kernel, in floats, and the Apple page limit.
comptime KDE2_SHARED_FLOATS = (
    KDE2_FT * KDE2_QS + KDE2_FT * KDE2_TS + 2 * KDE2_TT * KDE2_QT + KDE2_TT_ROWS
)
comptime KDE2_SHARED_LIMIT_BYTES = 32768
#: Blocks the chunking aims for (80 cores on the M3 Ultra) and the grid.y cap.
comptime KDE2_TARGET_BLOCKS = 2048
comptime KDE2_MAX_CHUNKS = 1024


def kde2_row_sqnorm_kernel(
    out_ptr: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    d_in: Int32,
):
    """One thread per row: the row's summed squares (cosine's norms, and
    the NORMED kernel's `|x|^2`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_rows_in):
        return
    var d = Int(d_in)
    var base = i * d
    var acc = Float32(0.0)
    for f in range(d):
        var v = x.unsafe_load(base + f)
        acc += v * v
    out_ptr.unsafe_store(i, acc)


@always_inline
def _kde2_cell_update[METRIC: Int, NORMED: Bool](
    mut a: Float32, qv: Float32, tv: Float32, p: Float32
):
    """One feature of one cell: summed squares or the dot (NORMED) for the
    two L2 spellings, summed |diff| (L1), max |diff| (Linf), the dot
    (cosine), summed |diff|^p (Lp)."""
    from std.math import exp, log

    comptime if METRIC == DIST_L2_SQRT_UNEXPANDED or METRIC == DIST_L2_EXPANDED:
        comptime if NORMED:
            a += qv * tv
        else:
            var diff = qv - tv
            a += diff * diff
    elif METRIC == DIST_L1:
        a += abs(qv - tv)
    elif METRIC == DIST_LINF:
        var x = abs(qv - tv)
        if x > a:
            a = x
    elif METRIC == DIST_COSINE_EXPANDED:
        a += qv * tv
    else:
        var x = abs(qv - tv)
        if x > Float32(0.0):
            a += exp(p * log(x))


@always_inline
def _kde2_feature_loop[
    METRIC: Int, NORMED: Bool, ao: MutOrigin, qo: MutOrigin, to: MutOrigin
](
    acc: MutPointer[Float32, ao],
    qs: MutPointer[Float32, qo, address_space = AddressSpace.SHARED],
    ts: MutPointer[Float32, to, address_space = AddressSpace.SHARED],
    fw: Int,
    tq: Int,
    tt: Int,
    p: Float32,
):
    """The chunk's features over the thread's KDE2_QM x KDE2_TM cells:
    KDE2_QM + KDE2_TM threadgroup loads per feature for KDE2_QM * KDE2_TM
    updates, every accumulator a register (compile-time indexed)."""
    var qv = stack_allocation[KDE2_QM, Scalar[DType.float32]]()
    var tv = stack_allocation[KDE2_TM, Scalar[DType.float32]]()
    for f in range(fw):
        var qb = f * KDE2_QS + tq
        var tb = f * KDE2_TS + tt
        comptime for i in range(KDE2_QM):
            qv.unsafe_store(i, qs.unsafe_load(qb + i * KDE2_TQ))
        comptime for j in range(KDE2_TM):
            tv.unsafe_store(j, ts.unsafe_load(tb + j * KDE2_TT))
        comptime for i in range(KDE2_QM):
            comptime for j in range(KDE2_TM):
                var a = acc.unsafe_load(i * KDE2_TM + j)
                _kde2_cell_update[METRIC, NORMED](
                    a, qv.unsafe_load(i), tv.unsafe_load(j), p
                )
                acc.unsafe_store(i * KDE2_TM + j, a)


def kde2_dimtile_kernel[METRIC_C: Int, GAUSS_C: Int, NORMED: Bool](
    part_m: MutPointer[Float32, MutAnyOrigin],
    part_s: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    qnorm: MutPointer[Float32, MutAnyOrigin],
    tnorm: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    chunk_rows_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
    metric_arg: Float32,
):
    """Block (x, y): queries `[x * KDE2_QT, +KDE2_QT)` against train rows
    `[y * chunk_rows, +chunk_rows)`, KDE2_TT_ROWS rows per step, KDE2_FT
    features per staged chunk. Writes the running `(m, s)` of each query over
    the chunk at `part_*[y * n_query + q]`.

    `METRIC_C < 0` reads the metric at run time (the one instantiation
    launched since KERNEL_VARIANTS was deleted); `METRIC_C >= 0` fixes it at
    compile time. `GAUSS_C` the same for the gaussian x euclidean epilog (`v = acc * -1/(2 h^2)`, no
    sqrt). `NORMED` (launched False since KDE_NORM_FUSED was deleted) accumulates the dot for the L2 spellings
    and expands with the row norms in the epilog. `logw` is read only when
    weighted, `qnorm`/`tnorm` only for cosine or NORMED L2; the caller
    passes any live buffer otherwise."""
    from std.math import exp, log, sqrt

    comptime assert KDE2_SHARED_FLOATS * 4 <= KDE2_SHARED_LIMIT_BYTES, (
        "kde2: the tile kernel's threadgroup page exceeds Apple's limit"
    )
    comptime assert KDE2_TQ * KDE2_TT == KDE2_TPB, "kde2: thread grid"
    comptime assert KDE2_TT_ROWS <= KDE2_TPB, "kde2: log-weight fill"
    comptime assert KDE2_QT <= KDE2_TPB, "kde2: merge fill"
    comptime RUNTIME_METRIC = METRIC_C < 0

    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric: Int
    comptime if RUNTIME_METRIC:
        metric = Int(metric_in)
    else:
        metric = METRIC_C
    var gauss_l2: Bool
    comptime if GAUSS_C < 0:
        gauss_l2 = kernel == KDE_KERNEL_GAUSSIAN and metric == DIST_L2_SQRT_UNEXPANDED
    else:
        gauss_l2 = GAUSS_C == 1
    var is_l2 = metric == DIST_L2_SQRT_UNEXPANDED or metric == DIST_L2_EXPANDED
    var use_norms = metric == DIST_COSINE_EXPANDED
    comptime if NORMED:
        if is_l2:
            use_norms = True

    var tid = Int(thread_idx.x)
    var tq = tid % KDE2_TQ
    var tt = tid // KDE2_TQ
    var q0 = Int(block_idx.x) * KDE2_QT
    var chunk = Int(block_idx.y)
    var chunk_rows = Int(chunk_rows_in)
    var t_lo = chunk * chunk_rows
    var t_hi = t_lo + chunk_rows
    if t_hi > n_train:
        t_hi = n_train

    var qs = stack_allocation[
        KDE2_FT * KDE2_QS, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var ts = stack_allocation[
        KDE2_FT * KDE2_TS, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var tile_w = stack_allocation[
        KDE2_TT_ROWS, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var red_m = stack_allocation[
        KDE2_TT * KDE2_QT, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var red_s = stack_allocation[
        KDE2_TT * KDE2_QT, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var acc = stack_allocation[KDE2_QM * KDE2_TM, Scalar[DType.float32]]()
    var m = stack_allocation[KDE2_QM, Scalar[DType.float32]]()
    var s = stack_allocation[KDE2_QM, Scalar[DType.float32]]()
    var qn = stack_allocation[KDE2_QM, Scalar[DType.float32]]()
    var tn = stack_allocation[KDE2_TM, Scalar[DType.float32]]()

    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    comptime for i in range(KDE2_QM):
        m.unsafe_store(i, neg_inf)
        s.unsafe_store(i, Float32(0.0))
        var qi = q0 + tq + i * KDE2_TQ
        var qnv = Float32(0.0)
        if use_norms and qi < n_query:
            qnv = qnorm.unsafe_load(qi)
            if metric == DIST_COSINE_EXPANDED:
                qnv = sqrt(qnv)
        qn.unsafe_store(i, qnv)
    var neg_inv_2h2 = Float32(-1.0) / (Float32(2.0) * bandwidth * bandwidth)
    var one_over_p = Float32(1.0) / metric_arg

    var t0 = t_lo
    while t0 < t_hi:
        var rows_here = t_hi - t0
        if rows_here > KDE2_TT_ROWS:
            rows_here = KDE2_TT_ROWS
        comptime for c in range(KDE2_QM * KDE2_TM):
            acc.unsafe_store(c, Float32(0.0))
        comptime for j in range(KDE2_TM):
            var r = tt + j * KDE2_TT
            var tnv = Float32(0.0)
            if use_norms and r < rows_here:
                tnv = tnorm.unsafe_load(t0 + r)
                if metric == DIST_COSINE_EXPANDED:
                    tnv = sqrt(tnv)
            tn.unsafe_store(j, tnv)
        var f0 = 0
        while f0 < d:
            var fw = d - f0
            if fw > KDE2_FT:
                fw = KDE2_FT
            barrier()
            var idx = tid
            while idx < KDE2_QT * KDE2_FT:
                var r = idx // KDE2_FT
                var f = idx - r * KDE2_FT
                var v = Float32(0.0)
                var qi = q0 + r
                if f < fw and qi < n_query:
                    v = query.unsafe_load(qi * d + f0 + f)
                qs.unsafe_store(f * KDE2_QS + r, v)
                idx += KDE2_TPB
            idx = tid
            while idx < KDE2_TT_ROWS * KDE2_FT:
                var r = idx // KDE2_FT
                var f = idx - r * KDE2_FT
                var v = Float32(0.0)
                if f < fw and r < rows_here:
                    v = train.unsafe_load((t0 + r) * d + f0 + f)
                ts.unsafe_store(f * KDE2_TS + r, v)
                idx += KDE2_TPB
            if f0 == 0 and has_weights and tid < rows_here:
                tile_w.unsafe_store(tid, logw.unsafe_load(t0 + tid))
            barrier()
            comptime if RUNTIME_METRIC:
                if is_l2:
                    _kde2_feature_loop[DIST_L2_SQRT_UNEXPANDED, NORMED](
                        acc, qs, ts, fw, tq, tt, metric_arg
                    )
                elif metric == DIST_L1:
                    _kde2_feature_loop[DIST_L1, False](acc, qs, ts, fw, tq, tt, metric_arg)
                elif metric == DIST_LINF:
                    _kde2_feature_loop[DIST_LINF, False](acc, qs, ts, fw, tq, tt, metric_arg)
                elif metric == DIST_COSINE_EXPANDED:
                    _kde2_feature_loop[DIST_COSINE_EXPANDED, False](
                        acc, qs, ts, fw, tq, tt, metric_arg
                    )
                else:
                    _kde2_feature_loop[DIST_LP_UNEXPANDED, False](
                        acc, qs, ts, fw, tq, tt, metric_arg
                    )
            else:
                _kde2_feature_loop[METRIC_C, NORMED](acc, qs, ts, fw, tq, tt, metric_arg)
            f0 += KDE2_FT
        # The epilog: log-kernel, log-weight and the online log-sum-exp of
        # every valid cell, the fused kernel's per-cell arithmetic.
        comptime for i in range(KDE2_QM):
            var mi = m.unsafe_load(i)
            var si = s.unsafe_load(i)
            var qni = qn.unsafe_load(i)
            comptime for j in range(KDE2_TM):
                var r = tt + j * KDE2_TT
                if r < rows_here:
                    var a = acc.unsafe_load(i * KDE2_TM + j)
                    comptime if NORMED:
                        if is_l2:
                            a = qni + tn.unsafe_load(j) - Float32(2.0) * a
                            if a < Float32(0.0):
                                a = Float32(0.0)
                    var v: Float32
                    if gauss_l2:
                        v = a * neg_inv_2h2
                    else:
                        var x: Float32
                        if metric == DIST_L2_SQRT_UNEXPANDED:
                            x = kde_support_distance(sqrt(a), a, bandwidth * bandwidth, bandwidth, kernel)
                        elif metric == DIST_COSINE_EXPANDED:
                            x = Float32(1.0) - a / (qni * tn.unsafe_load(j))
                        elif metric == DIST_LP_UNEXPANDED:
                            x = Float32(0.0)
                            if a > Float32(0.0):
                                x = exp(one_over_p * log(a))
                        else:
                            x = a
                        v = compute_log_kernel(x, bandwidth, kernel)
                    if has_weights:
                        v = v + tile_w.unsafe_load(r)
                    if v > mi:
                        si = si * exp(mi - v) + Float32(1.0)
                        mi = v
                    elif v == mi:
                        si += Float32(1.0)
                    else:
                        si += exp(v - mi)
            m.unsafe_store(i, mi)
            s.unsafe_store(i, si)
        t0 += KDE2_TT_ROWS
    # The block's KDE2_TT train groups merged per query, then the chunk's
    # partial written by the first KDE2_QT threads.
    barrier()
    comptime for i in range(KDE2_QM):
        red_m.unsafe_store(tt * KDE2_QT + tq + i * KDE2_TQ, m.unsafe_load(i))
        red_s.unsafe_store(tt * KDE2_QT + tq + i * KDE2_TQ, s.unsafe_load(i))
    barrier()
    if tid < KDE2_QT:
        var q = q0 + tid
        if q < n_query:
            var big = neg_inf
            comptime for g in range(KDE2_TT):
                var mv = red_m.unsafe_load(g * KDE2_QT + tid)
                if mv > big:
                    big = mv
            var tot = Float32(0.0)
            if big != neg_inf:
                comptime for g in range(KDE2_TT):
                    var mv = red_m.unsafe_load(g * KDE2_QT + tid)
                    if mv != neg_inf:
                        tot += red_s.unsafe_load(g * KDE2_QT + tid) * exp(mv - big)
            part_m.unsafe_store(chunk * n_query + q, big)
            part_s.unsafe_store(chunk * n_query + q, tot)


def kde2_merge_kernel[FINISH: Bool](
    out_ptr: MutPointer[Float32, MutAnyOrigin],
    part_m: MutPointer[Float32, MutAnyOrigin],
    part_s: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_chunks_in: Int32,
    log_sum_weights: Float32,
    norm: Float32,
):
    """One thread per query: `lse = M + log(sum_c s_c * exp(m_c - M))`, `M`
    the largest chunk maximum, `-inf` when every chunk is `-inf` (DEVIATION
    603). `FINISH` (LSE_FUSED) also applies `normalize_scores_kernel`'s two
    subtractions and writes the score."""
    from std.math import exp, log

    var n_query = Int(n_query_in)
    var n_chunks = Int(n_chunks_in)
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= n_query:
        return
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var big = neg_inf
    for c in range(n_chunks):
        var mv = part_m.unsafe_load(c * n_query + q)
        if mv > big:
            big = mv
    var lse = neg_inf
    if big != neg_inf:
        var tot = Float32(0.0)
        for c in range(n_chunks):
            var mv = part_m.unsafe_load(c * n_query + q)
            if mv != neg_inf:
                tot += part_s.unsafe_load(c * n_query + q) * exp(mv - big)
        lse = log(tot) + big
    comptime if FINISH:
        var a = ftz(lse - log_sum_weights)
        out_ptr.unsafe_store(q, ftz(a - norm))
    else:
        out_ptr.unsafe_store(q, lse)


def _kde2_launch_tile[METRIC_C: Int, GAUSS_C: Int](
    ctx: DeviceContext,
    mut part_m: DeviceBuffer[DType.float32],
    mut part_s: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut train: DeviceBuffer[DType.float32],
    logw_p: MutPointer[Float32, MutAnyOrigin],
    qn_p: MutPointer[Float32, MutAnyOrigin],
    tn_p: MutPointer[Float32, MutAnyOrigin],
    n_query: Int,
    n_train: Int,
    n_features: Int,
    chunk_rows: Int,
    n_qblocks: Int,
    n_chunks: Int,
    has_weights: Bool,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    metric_arg: Float32,
) raises:
    ctx.enqueue_function[kde2_dimtile_kernel[METRIC_C, GAUSS_C, False]](
        part_m.unsafe_ptr(),
        part_s.unsafe_ptr(),
        query.unsafe_ptr(),
        train.unsafe_ptr(),
        logw_p,
        qn_p,
        tn_p,
        Int32(n_query),
        Int32(n_train),
        Int32(n_features),
        Int32(chunk_rows),
        Int32(1 if has_weights else 0),
        bandwidth,
        Int32(kernel),
        Int32(metric),
        metric_arg,
        grid_dim=(n_qblocks, n_chunks, 1),
        block_dim=(KDE2_TPB, 1, 1),
    )


def _kde2_launch_main_fused(
    ctx: DeviceContext,
    mut lse: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut train: DeviceBuffer[DType.float32],
    mut logw: DeviceBuffer[DType.float32],
    n_query: Int,
    n_train: Int,
    n_features: Int,
    has_weights: Bool,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    metric_arg: Float32,
) raises:
    """`_kde_score_samples_fused`'s DPAD dispatch, for SAMPLE_FUSED without
    DIMTILE: main's fused kernels enqueued without the drain."""
    var dpad = ((n_features + 3) // 4) * 4
    if dpad == 4:
        _kde_fused_launch[4](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 8:
        _kde_fused_launch[8](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 12:
        _kde_fused_launch[12](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 16:
        _kde_fused_launch[16](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 20:
        _kde_fused_launch[20](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 24:
        _kde_fused_launch[24](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 28:
        _kde_fused_launch[28](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 32:
        _kde_fused_launch[32](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 36:
        _kde_fused_launch[36](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 40:
        _kde_fused_launch[40](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 44:
        _kde_fused_launch[44](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 48:
        _kde_fused_launch[48](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 52:
        _kde_fused_launch[52](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 56:
        _kde_fused_launch[56](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 60:
        _kde_fused_launch[60](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    elif dpad == 64:
        _kde_fused_launch[64](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)
    else:
        _kde_fused_launch[0](ctx, lse, query, train, logw, n_query, n_train, n_features, has_weights, bandwidth, kernel, metric, metric_arg)


def _kde2_enqueue(
    ctx: DeviceContext,
    mut train: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    sum_weights: Float32,
    n_train: Int,
    n_query: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    metric_arg: Float32,
    mut scores: DeviceBuffer[DType.float32],
    elem_tpb: Int,
    mut keep: List[DeviceBuffer[DType.float32]],
) raises:
    """Enqueue the FAST + Apple score: log-weights (if any), the tile pass
    (DIMTILE) or main's fused pass, the merge, the normalization. No drain:
    every scratch buffer is parked in `keep`, which the caller drops after
    its own synchronize. Unweighted scores read no log-weight buffer at all
    (the weights buffer's pointer is passed and never read)."""
    if n_train <= 0 or n_features <= 0:
        raise Error(
            "kde: n_train and n_features must be positive, got "
            + String(n_train) + ", " + String(n_features)
        )
    validate_metric_arg(metric, metric_arg)
    var logw_p: MutPointer[Float32, MutAnyOrigin] = weights.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if has_weights:
        var logw = ctx.enqueue_create_buffer[DType.float32](n_train)
        ctx.enqueue_function[log_weights_kernel](
            logw.unsafe_ptr(),
            weights.unsafe_ptr(),
            Int32(n_train),
            grid_dim=((n_train + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
        logw_p = logw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        keep.append(logw^)
    var log_sw = ftz(identical_log(sum_weights))
    var norm = log_kernel_norm(kernel, bandwidth, n_features)
    comptime if not KDE2_DIMTILE:
        # SAMPLE_FUSED alone: main's fused kernels, enqueued without the drain.
        var lse = ctx.enqueue_create_buffer[DType.float32](n_query)
        if has_weights:
            _kde2_launch_main_fused(
                ctx, lse, query, train, keep[len(keep) - 1], n_query, n_train, n_features,
                has_weights, bandwidth, kernel, metric, metric_arg,
            )
        else:
            _kde2_launch_main_fused(
                ctx, lse, query, train, weights, n_query, n_train, n_features,
                has_weights, bandwidth, kernel, metric, metric_arg,
            )
        ctx.enqueue_function[normalize_scores_kernel](
            scores.unsafe_ptr(),
            lse.unsafe_ptr(),
            Int32(n_query),
            log_sw,
            norm,
            grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
        keep.append(lse^)
        return
    # The chunking: about KDE2_TARGET_BLOCKS blocks, whole steps per chunk.
    var n_qblocks = (n_query + KDE2_QT - 1) // KDE2_QT
    var max_chunks = (n_train + KDE2_TT_ROWS - 1) // KDE2_TT_ROWS
    var n_chunks = KDE2_TARGET_BLOCKS // n_qblocks
    if n_chunks < 1:
        n_chunks = 1
    if n_chunks > KDE2_MAX_CHUNKS:
        n_chunks = KDE2_MAX_CHUNKS
    if n_chunks > max_chunks:
        n_chunks = max_chunks
    var steps_per_chunk = (max_chunks + n_chunks - 1) // n_chunks
    var chunk_rows = steps_per_chunk * KDE2_TT_ROWS
    n_chunks = (n_train + chunk_rows - 1) // chunk_rows
    var part_m = ctx.enqueue_create_buffer[DType.float32](n_chunks * n_query)
    var part_s = ctx.enqueue_create_buffer[DType.float32](n_chunks * n_query)
    # Row norms: cosine only.
    # TOMBSTONE: MOJOLEARN_KDE_NORM_FUSED (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
    # Tried: the L2 spellings' row norms here (NORMED tile kernel).
    # Restore: git apply experiments/removed/MOJOLEARN_KDE_NORM_FUSED.patch; record in docs/TOMBSTONES.md.
    var need_norms = metric == DIST_COSINE_EXPANDED
    var qn_p: MutPointer[Float32, MutAnyOrigin] = query.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tn_p: MutPointer[Float32, MutAnyOrigin] = train.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if need_norms:
        var qn = ctx.enqueue_create_buffer[DType.float32](n_query)
        var tn = ctx.enqueue_create_buffer[DType.float32](n_train)
        ctx.enqueue_function[kde2_row_sqnorm_kernel](
            qn.unsafe_ptr(),
            query.unsafe_ptr(),
            Int32(n_query),
            Int32(n_features),
            grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
        ctx.enqueue_function[kde2_row_sqnorm_kernel](
            tn.unsafe_ptr(),
            train.unsafe_ptr(),
            Int32(n_train),
            Int32(n_features),
            grid_dim=((n_train + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
        qn_p = qn.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        tn_p = tn.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        keep.append(qn^)
        keep.append(tn^)
    # TOMBSTONE: MOJOLEARN_KDE_KERNEL_VARIANTS (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
    # Tried: the per-metric _kde2_launch_tile instantiations here; the run-time-metric [-1, -1] instantiation stays.
    # Restore: git apply experiments/removed/MOJOLEARN_KDE_KERNEL_VARIANTS.patch; record in docs/TOMBSTONES.md.
    _kde2_launch_tile[-1, -1](ctx, part_m, part_s, query, train, logw_p, qn_p, tn_p, n_query, n_train, n_features, chunk_rows, n_qblocks, n_chunks, has_weights, bandwidth, kernel, metric, metric_arg)
    # TOMBSTONE: MOJOLEARN_KDE_LSE_FUSED (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
    # Tried: kde2_merge_kernel[True] (merge + normalization fused) here.
    # Restore: git apply experiments/removed/MOJOLEARN_KDE_LSE_FUSED.patch; record in docs/TOMBSTONES.md.
    var lse = ctx.enqueue_create_buffer[DType.float32](n_query)
    ctx.enqueue_function[kde2_merge_kernel[False]](
        lse.unsafe_ptr(),
        part_m.unsafe_ptr(),
        part_s.unsafe_ptr(),
        Int32(n_query),
        Int32(n_chunks),
        Float32(0.0),
        Float32(0.0),
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    ctx.enqueue_function[normalize_scores_kernel](
        scores.unsafe_ptr(),
        lse.unsafe_ptr(),
        Int32(n_query),
        log_sw,
        norm,
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    keep.append(lse^)
    keep.append(part_m^)
    keep.append(part_s^)


def kde2_score_samples_fast_apple(
    ctx: DeviceContext,
    mut train: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    sum_weights: Float32,
    n_train: Int,
    n_query: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    metric_arg: Float32,
    mut scores: DeviceBuffer[DType.float32],
    elem_tpb: Int,
) raises:
    """`kde_score_samples_device`'s FAST + Apple entry under DIMTILE: the
    enqueue above, one drain, the scratch freed after it."""
    var keep = List[DeviceBuffer[DType.float32]]()
    _kde2_enqueue(
        ctx, train, query, weights, has_weights, sum_weights, n_train, n_query,
        n_features, bandwidth, kernel, metric, metric_arg, scores, elem_tpb, keep,
    )
    ctx.synchronize()
    _ = keep^


# TOMBSTONE: MOJOLEARN_KDE_SAMPLE_FUSED (DROP) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: kde2_score_samples_fast_apple_to_host (one drain for score + download).
# Restore: git apply experiments/removed/MOJOLEARN_KDE_SAMPLE_FUSED.patch; record in docs/TOMBSTONES.md.


# ===========================================================================
# lane/fam-neighbors (2026-10-04): THE IDENTICAL LOG-SUM-EXP AS CHUNK
# PARTIALS, ONE PASS, NO MATRIX, NO PER-QUERY CHAIN OVER n_train.
# The tiled pass above wrote the n_query x n_train log-kernel matrix (800 MB
# at the board shape) and then one owner thread per query folded n_train
# terms in order. The owner's rule since 2026-10-02 is that a fold order may
# change when every column changes with it, so the order here is the grid's:
#   1. `kde_chunk_lse_kernel`, grid (query blocks, train chunks) exactly as
#      `kde_tiled_logk_kernel`: a thread owns one (query, chunk) and carries
#      the pair (m, s) over the chunk's cells in ascending j, where m is the
#      running strict-`>` max and s = sum exp(v - m). A new max rescales:
#      s = fma(s, exp(m_old - v), 1); otherwise s += exp(v - m). A `-inf`
#      cell adds nothing. One `exp` per cell, as the terms kernel paid.
#   2. `kde_chunk_lse_reduce_kernel`, one thread per query: M = the chunk
#      maxima's strict-`>` max (the tiled path's row max, bit for bit), then
#      S = fma(s_c, exp(m_c - M), S) over the chunks ascending, and
#      lse = log(S) + M. DEVIATION 603 holds: an all `-inf` row is `-inf`.
# The chunk length is `kde_chunk_rows_for` (256 rows, raised only to keep
# grid y under 32,768), a function of n_train alone, so the host column
# (`kde/host/kde_oracle.mojo` `_kde_lse_row_chunked`) folds the same chunks
# in the same order with the same seam calls. Accuracy: a float32 sum of at
# most 256 terms per chunk and n_train / 256 chunk terms, against one chain
# of n_train terms before. Bits change for euclidean, l1 and chebyshev KDE
# scores on NVIDIA, AMD, Apple and the host column together. The staged
# path keeps its serial fold for the other metrics; for these three it
# folds the stored matrix in the same chunks (`kde_chunk_lse_matrix_kernel`,
# lane/review-fixes), so a trace recording never changes the bits. The
# explicit tiled matrix pass folds its matrix in the same chunks and the
# opt-in fused pass (`fused_only`) takes this chunked pass (box-run-2-kde),
# so every route gives one set of bits. FAST keeps the tiled matrix pass.
# ===========================================================================
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, no A/B recorded beside the defaults) deleted 2026-11-15 by lane/expdel2-19-kernel (non-owner; owner expdel2-37-series) in this file; code recoverable at d55d80a7d4.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-19-kernel.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_KDE_CHUNK_LSE_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 9dcc758292.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KDE_CHUNK_LSE_OFF.patch; record in docs/TOMBSTONES.md.
comptime KDE_IDN_CHUNK_LSE = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


def kde_chunk_rows_for(n_train: Int, chunk_rows_in: Int = KDE_TILED_CHUNK_ROWS) -> Int:
    """The train chunk length of the tiled grid: `chunk_rows_in`, raised so
    grid y stays inside every vendor's limit. The device drivers and the
    host column's chunked fold share this one definition."""
    # Grow only for the portable grid-y limit, a function of total rows
    # independent of the device vendor.
    var chunk_rows = chunk_rows_in
    var min_rows = (n_train + 32767) // 32768
    if chunk_rows < min_rows:
        chunk_rows = min_rows
    return chunk_rows


def kde_chunk_lse_metric_applies(metric: Int) -> Bool:
    """The metrics whose IDENTICAL scores take the chunked fold (the tiled
    pass's three); the host column asks the same question."""
    comptime if KDE_IDN_CHUNK_LSE:
        return (
            metric == DIST_L2_SQRT_UNEXPANDED
            or metric == DIST_L1
            or metric == DIST_LINF
        )
    return False


def kde_chunk_lse_kernel(
    part_max: MutPointer[Float32, MutAnyOrigin],
    part_sum: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    n_chunks_in: Int32,
    chunk_rows_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
):
    """Step 1 above. `kde_tiled_logk_kernel`'s grid, staging and cell
    arithmetic; instead of storing the cell it folds it into the chunk's
    (m, s) and writes `part_max` / `part_sum[q * n_chunks + chunk]`."""
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var n_chunks = Int(n_chunks_in)
    var chunk_rows = Int(chunk_rows_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric = Int(metric_in)
    var tpb = Int(block_dim.x)
    var tid = Int(thread_idx.x)
    var q = Int(block_idx.x) * tpb + tid
    var chunk = Int(block_idx.y)
    var valid = q < n_query and chunk < n_chunks
    var j_begin = chunk * chunk_rows
    var j_end = j_begin + chunk_rows
    if j_end > n_train:
        j_end = n_train

    var tile = stack_allocation[
        KDE_TILED_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()

    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var m = neg_inf
    var s = Float32(0.0)
    var qbase = q * d

    var j_base = j_begin
    while j_base < j_end:
        var cells = j_end - j_base
        if cells > KDE_TILED_CELL:
            cells = KDE_TILED_CELL
        var acc = SIMD[DType.float32, KDE_TILED_CELL](0.0)
        var f0 = 0
        while f0 < d:
            var feats = d - f0
            if feats > KDE_TILED_FEAT:
                feats = KDE_TILED_FEAT
            barrier()
            var idx = tid
            while idx < KDE_TILED_TILE_FLOATS:
                var feat = idx // KDE_TILED_CELL
                var cell = idx - feat * KDE_TILED_CELL
                var v = Float32(0.0)
                if cell < cells and feat < feats:
                    v = ftz(train.unsafe_load((j_base + cell) * d + f0 + feat))
                tile.unsafe_store(idx, v)
                idx += tpb
            barrier()
            if valid:
                if metric == DIST_L2_SQRT_UNEXPANDED:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, KDE_TILED_CELL](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=KDE_TILED_CELL](feat * KDE_TILED_CELL)
                        acc = l2_unexp_core_simd[KDE_TILED_CELL](acc, qv, row)  # the one distance body (audit w530-t3a)
                elif metric == DIST_L1:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, KDE_TILED_CELL](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=KDE_TILED_CELL](feat * KDE_TILED_CELL)
                        acc = ftz_simd[KDE_TILED_CELL](
                            acc + abs(ftz_simd[KDE_TILED_CELL](qv - row))
                        )
                else:
                    for feat in range(feats):
                        var qv = SIMD[DType.float32, KDE_TILED_CELL](
                            ftz(query.unsafe_load(qbase + f0 + feat))
                        )
                        var row = tile.unsafe_load[width=KDE_TILED_CELL](feat * KDE_TILED_CELL)
                        var diff = abs(ftz_simd[KDE_TILED_CELL](qv - row))
                        acc = diff.gt(acc).select(diff, acc)
            f0 += KDE_TILED_FEAT
        if valid:
            for c in range(cells):
                var dist = acc[c]
                if metric == DIST_L2_SQRT_UNEXPANDED:
                    dist = kde_euclidean_distance(dist, bandwidth, kernel)
                var v = compute_log_kernel(ftz(dist), bandwidth, kernel)
                if has_weights:
                    v = ftz(v + logw.unsafe_load(j_base + c))
                if v > m:
                    if m == neg_inf:
                        s = Float32(1.0)
                    else:
                        s = ftz(identical_mul_add(s, lse_exp(m, v), Float32(1.0)))
                    m = v
                elif v != neg_inf:
                    s = ftz(s + lse_exp(v, m))
        j_base += KDE_TILED_CELL
    if valid:
        part_max.unsafe_store(q * n_chunks + chunk, m)
        part_sum.unsafe_store(q * n_chunks + chunk, s)


# ===========================================================================
# IDN_KDE_QTILE (lane/kde-qtile, 2026-10-11; ideas-all-gaps D1, default OFF,
# `-D MOJOLEARN_IDN_KDE_QTILE`). Structural reason: `kde_chunk_lse_kernel`
# gives each thread ONE query and stages a 64-feature x 64-train tile with
# lanes along the train axis (every staging load strides by d words), so each
# shared train word serves one query and the global loads are uncoalesced.
# This body gives each thread KDE_QT_Q = 4 queries (one staged train word
# serves 4 queries), stages KDE_QT_CELL = 16 train rows x up to KDE_QT_FEAT =
# 256 features with consecutive lanes along the feature axis (a row of d
# contiguous words: coalesced), and stages only the `cells x feats` words the
# call needs (no zero padding above d; a cost rule over every d, not a board
# shape). Expected (ideas file D1): kde istella NV 28 -> ~9 ms, taxi 21 -> ~6.
# BITS: UNCHANGED. Each (query, train) pair folds its features in ascending
# order with the same per-feature step as the default body, and each query
# folds its chunk's cells in ascending j into the same (m, s) pair, so the
# partial planes are word-for-word the default's on every vendor and the host
# column needs no change. (The idea's part (c), log K straight from d^2, moves
# bits on the four device distance sites and the host oracle's three; it is
# left for a separate define, not folded into this one.)
# ===========================================================================
#: PROMOTED to the IDENTICAL default 2026-10-11 (lane/w2-decide-algos, same-box A/B on main c8ef6c66d,
#: one run per arm, NV L40S / AMD MI325X, digests NV==AMD): kde taxi 0.343 (NV 0.300, AMD 0.387), kde
#: istella 1.239 (NV 1.231, AMD 1.246): REGRESSION +24% on istella on both vendors, kept by the average
#: rule (avg 0.791); same bits; runs v0123/a1705 vs A v0122/a1704.
# TOMBSTONE: MOJOLEARN_IDN_KDE_QTILE_OFF (old path; EXP:2059 KEEP by average, the cost rule below keeps the old body where it wins) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 4bf6c39024.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KDE_QTILE_OFF.patch; record in docs/TOMBSTONES.md.
comptime KDE_IDN_QTILE = KDE_IDN_CHUNK_LSE
comptime KDE_QT_Q = 4
comptime KDE_QT_CELL = 16
comptime KDE_QT_FEAT = 256
comptime KDE_QT_TILE_FLOATS = KDE_QT_CELL * KDE_QT_FEAT
# Lane restore-iforest-kde (2026-11-13, history audit row 5): the promotion
# above kept a measured +24% loss on istella on BOTH vendors (B/A NV 1.231,
# AMD 1.246; record measurement of candidate 4c2340386abc: NV istella fit
# 27.70 ms at 0.8.55 -> 34.47 ms). 0.8.55's pass (kde_chunk_lse_kernel)
# is the measured winner there, so the query-tile pass now runs only where
# its cost model wins. COST RULE (no dataset or dimension target): per
# (query, train) pair and feature, the default body reads the query word
# once per 64-cell train tile and stages train once per 128 queries
# (3d/128 words); the query-tile body reads it once per 16-cell tile and
# stages train once per 512 queries (33d/512 words). Both grow linearly
# in d, so the query-tile body only wins while its re-read query rows hit
# the per-SM/CU L1: the 4 query rows of every thread in a block,
# q_tpb * KDE_QT_Q * d * 4 bytes, against the smaller vendor L1 that votes
# (32 KiB vector L1 per CU on MI300X/MI325X; the L40S has more). Past that
# every 16-cell tile re-fetches 4 rows per thread from L2, 4x the default
# body's query traffic, which is the istella loss; under it the coalesced
# staging and the 4x train reuse are the taxi gain (B/A NV 0.300, AMD
# 0.387). At the default q_tpb = 128 the rule takes the query tile for
# d <= 16 and the default body above on AMD, d <= 56 on NVIDIA (the budget
# note at KDE_QT_QUERY_CACHE_BYTES), covering every neighbouring width.
# The A/B of the rule against the promoted every-d form (`-D
# MOJOLEARN_IDN_KDE_QTILE_FORCE`, B) ran on 2026-11-24 (nvc-ab-20261124T095727Z-92fd9f,
# NVIDIA L40S, job nvc1-0002): the rule won, kde istella fit 28.16 -> 34.70 ms
# under the every-d form (1.23), taxi 5.49 -> 5.54 (1.01). Same bits either way
# (see the BITS note above): both bodies write the same partial planes word for word.
# TOMBSTONE: MOJOLEARN_IDN_KDE_QTILE_FORCE (unmeasured opt-in arm, EXP:2398 PENDING) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 0ba472a9c7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KDE_QTILE_FORCE.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_IDN_KDE_QTILE_FORCE (LOSER: 2 cells median 1.12, kde istella fit 28.16 -> 34.70 ms; A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_KDE_QTILE_FORCE.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
# THE BUDGET IS THE VENDOR'S L1, NOT ONE NUMBER (lane flag-knn-kde-fit,
# 2026-11-15; owed driver rk-kde-qtile-widths, whose row says "a loss at 24
# or 48 moves the 32 KiB budget"). Same-box L40S, host 590b12deb83b,
# measurement of fcc934a37c, KernelDensity fit+score_samples n=200000
# q=20000, rule (32 KiB everywhere) vs 0.8.66 (query tile at every width):
# d=12 117 vs 119 ms, d=16 128 vs 121, d=24 395 vs 143 (2.76x slower),
# d=48 462 vs 258 (1.79x slower), d=512 1417 vs 2084 (faster); board kde
# istella (d=220) 29.27 vs 34.94 ms (faster). So on NVIDIA the query tile
# still wins at 48 and loses by 220: the 32 KiB budget is MI300X/MI325X's
# vector L1 per CU and is far below NVIDIA's. NVIDIA (Ampere/Ada/Hopper) has
# 128 KiB of unified L1/shared memory per SM; the query-tile body stages
# KDE_QT_TILE_FLOATS words (16 KiB) of it as shared memory, leaving
# 112 KiB of L1 for the block's re-read query rows: at q_tpb = 128 that is
# d <= 56, covering every measured NVIDIA win (12..48) and none of its losses
# (220, 512). AMD keeps 32 KiB (its measured istella loss; its widths driver
# is owed). Same bits on every vendor and width (both bodies write the same
# partial planes word for word, see the BITS note above).
comptime KDE_QT_QUERY_CACHE_BYTES = (128 * 1024 - KDE_QT_TILE_FLOATS * 4) if TARGET_HAS_NVIDIA_GPU else 32 * 1024


@always_inline
def kde_qtile_applies(n_features: Int, q_tpb: Int) -> Bool:
    """True when the query-tile pass is the cheaper one for this width and
    block (the cost rule above)."""
    return q_tpb * KDE_QT_Q * n_features * 4 <= KDE_QT_QUERY_CACHE_BYTES


@always_inline
def _kde_qt_step(
    acc: SIMD[DType.float32, KDE_QT_CELL],
    qs: Float32,
    row: SIMD[DType.float32, KDE_QT_CELL],
    metric: Int,
) -> SIMD[DType.float32, KDE_QT_CELL]:
    """One feature step of one (query, 16 cells) accumulator: the default
    body's step for each metric, spelled once."""
    var qv = SIMD[DType.float32, KDE_QT_CELL](ftz(qs))
    if metric == DIST_L2_SQRT_UNEXPANDED:
        return l2_unexp_core_simd[KDE_QT_CELL](acc, qv, row)  # the one distance body (audit w530-t3a)
    elif metric == DIST_L1:
        return ftz_simd[KDE_QT_CELL](acc + abs(ftz_simd[KDE_QT_CELL](qv - row)))
    var diff = abs(ftz_simd[KDE_QT_CELL](qv - row))
    return diff.gt(acc).select(diff, acc)


@always_inline
def _kde_qt_cell(
    dist_in: Float32,
    w_log: Float32,
    has_weights: Bool,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
) -> Float32:
    """The default body's per-cell epilogue: sqrt for euclidean, the
    log-kernel, the log weight."""
    var dist = dist_in
    if metric == DIST_L2_SQRT_UNEXPANDED:
        dist = kde_euclidean_distance(dist, bandwidth, kernel)
    var v = compute_log_kernel(ftz(dist), bandwidth, kernel)
    if has_weights:
        v = ftz(v + w_log)
    return v


@always_inline
def _kde_qt_lse(mut m: Float32, mut s: Float32, v: Float32):
    """The default body's (m, s) update for one cell (rescale on a new
    strict max)."""
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    if v > m:
        if m == neg_inf:
            s = Float32(1.0)
        else:
            s = ftz(identical_mul_add(s, lse_exp(m, v), Float32(1.0)))
        m = v
    elif v != neg_inf:
        s = ftz(s + lse_exp(v, m))


def kde_chunk_lse_qtile_kernel(
    part_max: MutPointer[Float32, MutAnyOrigin],
    part_sum: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    n_chunks_in: Int32,
    chunk_rows_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
):
    """`kde_chunk_lse_kernel` with 4 queries per thread (block x covers
    `block_dim.x * KDE_QT_Q` queries: thread t owns q0 + t + k * tpb) and a
    coalesced 16-row train tile. Same partial planes, same bits."""
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var n_chunks = Int(n_chunks_in)
    var chunk_rows = Int(chunk_rows_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric = Int(metric_in)
    var tpb = Int(block_dim.x)
    var tid = Int(thread_idx.x)
    var qblock = Int(block_idx.x) * tpb * KDE_QT_Q + tid
    var q0 = qblock
    var q1 = qblock + tpb
    var q2 = qblock + 2 * tpb
    var q3 = qblock + 3 * tpb
    var chunk = Int(block_idx.y)
    var in_chunk = chunk < n_chunks
    var v0 = in_chunk and q0 < n_query
    var v1 = in_chunk and q1 < n_query
    var v2 = in_chunk and q2 < n_query
    var v3 = in_chunk and q3 < n_query
    # Invalid slots read query row 0 (always present) and never store.
    var b0 = q0 * d if v0 else 0
    var b1 = q1 * d if v1 else 0
    var b2 = q2 * d if v2 else 0
    var b3 = q3 * d if v3 else 0
    var any_valid = v0 or v1 or v2 or v3
    var j_begin = chunk * chunk_rows
    var j_end = j_begin + chunk_rows
    if j_end > n_train:
        j_end = n_train

    var tile = stack_allocation[
        KDE_QT_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()

    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var m0 = neg_inf
    var m1 = neg_inf
    var m2 = neg_inf
    var m3 = neg_inf
    var s0 = Float32(0.0)
    var s1 = Float32(0.0)
    var s2 = Float32(0.0)
    var s3 = Float32(0.0)

    var j_base = j_begin
    while j_base < j_end:
        var cells = j_end - j_base
        if cells > KDE_QT_CELL:
            cells = KDE_QT_CELL
        var a0 = SIMD[DType.float32, KDE_QT_CELL](0.0)
        var a1 = SIMD[DType.float32, KDE_QT_CELL](0.0)
        var a2 = SIMD[DType.float32, KDE_QT_CELL](0.0)
        var a3 = SIMD[DType.float32, KDE_QT_CELL](0.0)
        var f0 = 0
        while f0 < d:
            var feats = d - f0
            if feats > KDE_QT_FEAT:
                feats = KDE_QT_FEAT
            barrier()
            # Coalesced staging: consecutive lanes walk one row's features.
            var words = cells * feats
            var idx = tid
            while idx < words:
                var cell = idx // feats
                var feat = idx - cell * feats
                tile.unsafe_store(
                    feat * KDE_QT_CELL + cell,
                    ftz(train.unsafe_load((j_base + cell) * d + f0 + feat)),
                )
                idx += tpb
            barrier()
            if any_valid:
                for feat in range(feats):
                    var row = tile.unsafe_load[width=KDE_QT_CELL](feat * KDE_QT_CELL)
                    var fo = f0 + feat
                    a0 = _kde_qt_step(a0, query.unsafe_load(b0 + fo), row, metric)
                    a1 = _kde_qt_step(a1, query.unsafe_load(b1 + fo), row, metric)
                    a2 = _kde_qt_step(a2, query.unsafe_load(b2 + fo), row, metric)
                    a3 = _kde_qt_step(a3, query.unsafe_load(b3 + fo), row, metric)
            f0 += KDE_QT_FEAT
        # Each query folds its cells in ascending c, as the default body.
        for c in range(cells):
            var wl = logw.unsafe_load(j_base + c) if has_weights else Float32(0.0)
            if v0:
                _kde_qt_lse(m0, s0, _kde_qt_cell(a0[c], wl, has_weights, bandwidth, kernel, metric))
            if v1:
                _kde_qt_lse(m1, s1, _kde_qt_cell(a1[c], wl, has_weights, bandwidth, kernel, metric))
            if v2:
                _kde_qt_lse(m2, s2, _kde_qt_cell(a2[c], wl, has_weights, bandwidth, kernel, metric))
            if v3:
                _kde_qt_lse(m3, s3, _kde_qt_cell(a3[c], wl, has_weights, bandwidth, kernel, metric))
        j_base += KDE_QT_CELL
    if v0:
        part_max.unsafe_store(q0 * n_chunks + chunk, m0)
        part_sum.unsafe_store(q0 * n_chunks + chunk, s0)
    if v1:
        part_max.unsafe_store(q1 * n_chunks + chunk, m1)
        part_sum.unsafe_store(q1 * n_chunks + chunk, s1)
    if v2:
        part_max.unsafe_store(q2 * n_chunks + chunk, m2)
        part_sum.unsafe_store(q2 * n_chunks + chunk, s2)
    if v3:
        part_max.unsafe_store(q3 * n_chunks + chunk, m3)
        part_sum.unsafe_store(q3 * n_chunks + chunk, s3)


def kde_chunk_lse_reduce_kernel(
    lse: MutPointer[Float32, MutAnyOrigin],
    part_max: MutPointer[Float32, MutAnyOrigin],
    part_sum: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_chunks_in: Int32,
):
    """Step 2 above, one thread per query."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_query_in):
        return
    var n_chunks = Int(n_chunks_in)
    var base = i * n_chunks
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var mx = part_max.unsafe_load(base)
    for b in range(1, n_chunks):
        var v = part_max.unsafe_load(base + b)
        if v > mx:
            mx = v
    if mx == neg_inf:
        lse.unsafe_store(i, mx)
        return
    var s = Float32(0.0)
    for b in range(n_chunks):
        var mc = part_max.unsafe_load(base + b)
        if mc != neg_inf:
            s = ftz(identical_mul_add(part_sum.unsafe_load(base + b), lse_exp(mc, mx), s))
    lse.unsafe_store(i, lse_finish(mx, s))


# lane/review-fixes (2026-10-04): THE STAGED PASS FOLDS THE SAME CHUNKS.
# With a trace recording (or `staged_only`) the device takes the staged
# pass, which builds the n_query x n_train log-kernel matrix; for the three
# chunked metrics its log-sum-exp must be the chunked fold above, because
# the host oracle and host column (`_kde_lse_row_chunked`) fold those
# metrics in chunks whether or not a trace is on. These two kernels run
# steps 1 and 2 over the stored matrix: the same chunks
# (`kde_chunk_rows_for(n_train)`), the same (m, s) update in ascending j,
# the same chunk-ascending reduce, so recording a trace never changes the
# arithmetic. The cell values are the tiled pass's bit for bit (the gate
# `check_kde_tiled_equals_staged`), so traced and untraced scores agree.
def kde_chunk_lse_matrix_kernel(
    part_max: MutPointer[Float32, MutAnyOrigin],
    part_sum: MutPointer[Float32, MutAnyOrigin],
    logk: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    n_chunks_in: Int32,
    chunk_rows_in: Int32,
    trans_in: Int32,
):
    """Step 1 over a stored log-kernel matrix: grid (query blocks, chunks),
    one thread per (query, chunk). `trans_in` 0 reads the query-major cell
    `q * n_train + j` (the staged matrix, the tiled default), 1 the
    train-major cell `j * n_query + q` (DEVIATION 2691's layout); the fold
    is the same either way."""
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var n_chunks = Int(n_chunks_in)
    var chunk_rows = Int(chunk_rows_in)
    var trans = Int(trans_in) != 0
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var chunk = Int(block_idx.y)
    if q >= n_query or chunk >= n_chunks:
        return
    var j_begin = chunk * chunk_rows
    var j_end = j_begin + chunk_rows
    if j_end > n_train:
        j_end = n_train
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var m = neg_inf
    var s = Float32(0.0)
    var row = q * n_train
    for j in range(j_begin, j_end):
        var v = logk.unsafe_load(j * n_query + q) if trans else logk.unsafe_load(row + j)
        if v > m:
            if m == neg_inf:
                s = Float32(1.0)
            else:
                s = ftz(identical_mul_add(s, lse_exp(m, v), Float32(1.0)))
            m = v
        elif v != neg_inf:
            s = ftz(s + lse_exp(v, m))
    part_max.unsafe_store(q * n_chunks + chunk, m)
    part_sum.unsafe_store(q * n_chunks + chunk, s)


def kde_chunk_lse_reduce_rowmax_kernel(
    lse: MutPointer[Float32, MutAnyOrigin],
    rowmax: MutPointer[Float32, MutAnyOrigin],
    part_max: MutPointer[Float32, MutAnyOrigin],
    part_sum: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_chunks_in: Int32,
):
    """Step 2 with the row max stored for the card (`kde.rowmax`): the
    chunk maxima's strict-`>` max, as `_kde_lse_row_chunked` returns it."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_query_in):
        return
    var n_chunks = Int(n_chunks_in)
    var base = i * n_chunks
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var mx = part_max.unsafe_load(base)
    for b in range(1, n_chunks):
        var v = part_max.unsafe_load(base + b)
        if v > mx:
            mx = v
    rowmax.unsafe_store(i, mx)
    if mx == neg_inf:
        lse.unsafe_store(i, mx)
        return
    var s = Float32(0.0)
    for b in range(n_chunks):
        var mc = part_max.unsafe_load(base + b)
        if mc != neg_inf:
            s = ftz(identical_mul_add(part_sum.unsafe_load(base + b), lse_exp(mc, mx), s))
    lse.unsafe_store(i, lse_finish(mx, s))


def kde_score_samples_chunk_lse_reused(
    ctx: DeviceContext,mut train: DeviceBuffer[DType.float32],mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],has_weights: Bool,sum_weights: Float32,
    n_train: Int,n_query: Int,n_features: Int,bandwidth: Float32,kernel: Int,metric: Int,
    mut scores: DeviceBuffer[DType.float32],mut pool: KdeChunkWorkspace,key: UInt64,
    elem_tpb: Int=KDE_ELEM_TPB,lse_tpb: Int=KDE_LSE_TPB,q_tpb: Int=KDE_TILED_Q_TPB,
) raises -> Bool:
    # Released-GIL scoring calls can share a resident fit. Only one owns
    # its scratch; overlapping callers use the unchanged temporary path.
    if not pool.try_lease():return False
    var admitted=False
    try:
        admitted=_kde_score_samples_chunk_lse_reused_locked(ctx,train,query,weights,has_weights,sum_weights,
            n_train,n_query,n_features,bandwidth,kernel,metric,scores,pool,key,elem_tpb,lse_tpb,q_tpb)
    except e:
        pool.release_lease()
        raise e
    pool.release_lease()
    return admitted


def _kde_score_samples_chunk_lse_reused_locked(
    ctx: DeviceContext,mut train: DeviceBuffer[DType.float32],mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],has_weights: Bool,sum_weights: Float32,
    n_train: Int,n_query: Int,n_features: Int,bandwidth: Float32,kernel: Int,metric: Int,
    mut scores: DeviceBuffer[DType.float32],mut pool: KdeChunkWorkspace,key: UInt64,
    elem_tpb: Int=KDE_ELEM_TPB,lse_tpb: Int=KDE_LSE_TPB,q_tpb: Int=KDE_TILED_Q_TPB,
) raises -> Bool:
    """Same production kernels/fold with bounded caller-owned partial planes.

    False admits the unchanged temporary-buffer path for an oversized call;
    a source-key mismatch is a refusal. Log weights and partials are always
    overwritten. This preserves the original completion contract: one drain
    after the score kernels, with growth/invalidation frees charged separately.
    """
    if not kde_chunk_lse_metric_applies(metric):return False
    if pool.source_key==UInt64(0):pool.bind(ctx,key,n_train,n_features)
    if pool.n_train!=n_train or pool.n_features!=n_features:raise Error("KDE retained fit descriptor differs")
    if elem_tpb<1 or lse_tpb<1 or q_tpb<1 or q_tpb>KDE_TILED_TILE_FLOATS:raise Error("invalid KDE retained launch geometry")
    if len(train)<n_train*n_features or len(query)<n_query*n_features or len(scores)<n_query or (has_weights and len(weights)<n_train):raise Error("KDE retained caller buffers too small")
    var chunk_rows=kde_chunk_rows_for(n_train)
    var n_chunks=(n_train+chunk_rows-1)//chunk_rows
    if not pool.prepare(ctx,key,n_query,n_chunks,has_weights):return False
    pool.begin()
    ref sc=pool.scratch.value()
    if has_weights:
        ctx.enqueue_function[log_weights_kernel](sc.logw.unsafe_ptr(),weights.unsafe_ptr(),Int32(n_train),
            grid_dim=((n_train+elem_tpb-1)//elem_tpb,1,1),block_dim=(elem_tpb,1,1))
    var qtile=False
    comptime if KDE_IDN_QTILE:
        qtile=kde_qtile_applies(n_features,q_tpb)
    if qtile:
        # IDN_KDE_QTILE: 4 queries per thread, same partial planes (see the kernel);
        # only where the cost rule (kde_qtile_applies) says it wins.
        var qt_span=q_tpb*KDE_QT_Q
        ctx.enqueue_function[kde_chunk_lse_qtile_kernel](sc.part.unsafe_ptr(),sc.psum.unsafe_ptr(),query.unsafe_ptr(),train.unsafe_ptr(),
            sc.logw.unsafe_ptr(),Int32(n_query),Int32(n_train),Int32(n_features),Int32(n_chunks),Int32(chunk_rows),
            Int32(1 if has_weights else 0),bandwidth,Int32(kernel),Int32(metric),
            grid_dim=((n_query+qt_span-1)//qt_span,n_chunks,1),block_dim=(q_tpb,1,1))
    else:
        ctx.enqueue_function[kde_chunk_lse_kernel](sc.part.unsafe_ptr(),sc.psum.unsafe_ptr(),query.unsafe_ptr(),train.unsafe_ptr(),
            sc.logw.unsafe_ptr(),Int32(n_query),Int32(n_train),Int32(n_features),Int32(n_chunks),Int32(chunk_rows),
            Int32(1 if has_weights else 0),bandwidth,Int32(kernel),Int32(metric),
            grid_dim=((n_query+q_tpb-1)//q_tpb,n_chunks,1),block_dim=(q_tpb,1,1))
    ctx.enqueue_function[kde_chunk_lse_reduce_kernel](sc.lse.unsafe_ptr(),sc.part.unsafe_ptr(),sc.psum.unsafe_ptr(),Int32(n_query),Int32(n_chunks),
        grid_dim=((n_query+lse_tpb-1)//lse_tpb,1,1),block_dim=(lse_tpb,1,1))
    var log_sw=ftz(identical_log(sum_weights));var norm=log_kernel_norm(kernel,bandwidth,n_features)
    ctx.enqueue_function[normalize_scores_kernel](scores.unsafe_ptr(),sc.lse.unsafe_ptr(),Int32(n_query),log_sw,norm,
        grid_dim=((n_query+elem_tpb-1)//elem_tpb,1,1),block_dim=(elem_tpb,1,1))
    pool.complete(ctx)
    return True


def kde_score_samples_chunk_lse_identical(
    ctx: DeviceContext,
    mut train: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    sum_weights: Float32,
    n_train: Int,
    n_query: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    mut scores: DeviceBuffer[DType.float32],
    elem_tpb: Int = KDE_ELEM_TPB,
    lse_tpb: Int = KDE_LSE_TPB,
    q_tpb: Int = KDE_TILED_Q_TPB,
) raises:
    """The chunked log-sum-exp's host side: three or four launches, one
    drain, two `n_query x n_chunks` partial buffers and no matrix."""
    if n_query <= 0 or n_train <= 0 or n_features <= 0:
        raise Error(
            "kde: n_query, n_train and n_features must be positive, got "
            + String(n_query) + ", " + String(n_train) + ", " + String(n_features)
        )
    if (
        metric != DIST_L2_SQRT_UNEXPANDED
        and metric != DIST_L1
        and metric != DIST_LINF
    ):
        raise Error(
            "kde: the chunked pass takes euclidean, l1 or chebyshev; metric value "
            + String(metric)
        )
    if elem_tpb <= 0 or lse_tpb <= 0 or q_tpb <= 0:
        raise Error("kde: block widths must be positive")
    if q_tpb > KDE_TILED_TILE_FLOATS:
        raise Error("kde: q_tpb must not exceed the tile (" + String(KDE_TILED_TILE_FLOATS) + ")")
    validate_metric_arg(metric, Float32(2.0))
    var chunk_rows = kde_chunk_rows_for(n_train)
    var n_chunks = (n_train + chunk_rows - 1) // chunk_rows

    var logw: DeviceBuffer[DType.float32]
    if has_weights:
        logw = ctx.enqueue_create_buffer[DType.float32](n_train)
        ctx.enqueue_function[log_weights_kernel](
            logw.unsafe_ptr(),
            weights.unsafe_ptr(),
            Int32(n_train),
            grid_dim=((n_train + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
    else:
        logw = ctx.enqueue_create_buffer[DType.float32](1)
    var part = ctx.enqueue_create_buffer[DType.float32](n_query * n_chunks)
    var psum = ctx.enqueue_create_buffer[DType.float32](n_query * n_chunks)
    var lse = ctx.enqueue_create_buffer[DType.float32](n_query)
    var qtile = False
    comptime if KDE_IDN_QTILE:
        qtile = kde_qtile_applies(n_features, q_tpb)
    if qtile:
        # IDN_KDE_QTILE: 4 queries per thread, same partial planes (see the kernel);
        # only where the cost rule (kde_qtile_applies) says it wins.
        ctx.enqueue_function[kde_chunk_lse_qtile_kernel](
            part.unsafe_ptr(),
            psum.unsafe_ptr(),
            query.unsafe_ptr(),
            train.unsafe_ptr(),
            logw.unsafe_ptr(),
            Int32(n_query),
            Int32(n_train),
            Int32(n_features),
            Int32(n_chunks),
            Int32(chunk_rows),
            Int32(1 if has_weights else 0),
            bandwidth,
            Int32(kernel),
            Int32(metric),
            grid_dim=((n_query + q_tpb * KDE_QT_Q - 1) // (q_tpb * KDE_QT_Q), n_chunks, 1),
            block_dim=(q_tpb, 1, 1),
        )
    else:
        ctx.enqueue_function[kde_chunk_lse_kernel](
            part.unsafe_ptr(),
            psum.unsafe_ptr(),
            query.unsafe_ptr(),
            train.unsafe_ptr(),
            logw.unsafe_ptr(),
            Int32(n_query),
            Int32(n_train),
            Int32(n_features),
            Int32(n_chunks),
            Int32(chunk_rows),
            Int32(1 if has_weights else 0),
            bandwidth,
            Int32(kernel),
            Int32(metric),
            grid_dim=((n_query + q_tpb - 1) // q_tpb, n_chunks, 1),
            block_dim=(q_tpb, 1, 1),
        )
    ctx.enqueue_function[kde_chunk_lse_reduce_kernel](
        lse.unsafe_ptr(),
        part.unsafe_ptr(),
        psum.unsafe_ptr(),
        Int32(n_query),
        Int32(n_chunks),
        grid_dim=((n_query + lse_tpb - 1) // lse_tpb, 1, 1),
        block_dim=(lse_tpb, 1, 1),
    )
    var log_sw = ftz(identical_log(sum_weights))
    var norm = log_kernel_norm(kernel, bandwidth, n_features)
    ctx.enqueue_function[normalize_scores_kernel](
        scores.unsafe_ptr(),
        lse.unsafe_ptr(),
        Int32(n_query),
        log_sw,
        norm,
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    ctx.synchronize()
    _ = part^
    _ = psum^
    _ = lse^
    _ = logw^


def kde_score_samples_device(
    ctx: DeviceContext,
    mut train: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    sum_weights: Float32,
    n_train: Int,
    n_query: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    mut scores: DeviceBuffer[DType.float32],
    mut trace: IdentityTrace,
    elem_tpb: Int = KDE_ELEM_TPB,
    lse_tpb: Int = KDE_LSE_TPB,
    metric_arg: Float32 = Float32(2.0),
    staged_only: Bool = False,
    fused_only: Bool = False,
) raises:
    """`score_samples` (`:264-363`), stage by stage, with the card.

    `weights` is read only when `has_weights`; pass any buffer otherwise.
    `sum_weights` is `cp.sum(self.sample_weight_)` or `n_train` (`:347-351`),
    computed by the caller (`host_sum_weights`). `scores` holds `n_query`
    float32 log-densities on return. `elem_tpb` / `lse_tpb` are scheduling
    widths (see the `KDE_*_TPB` note), here so the gates can vary them.
    `staged_only` forces the staged path (the gates' reference for the
    fused FAST pass and the tiled IDENTICAL pass).
    """
    if n_query <= 0:
        raise Error("kde: X must have at least one row (n_query)")
    if elem_tpb <= 0 or lse_tpb <= 0:
        raise Error("kde: block widths must be positive")
    # DEVIATION 2625: IDENTICAL with no trace recording takes the tiled
    # pass for the three unexpanded metrics; the same bits as below.
    # DEVIATION 2691: with the matrix train-major. DEVIATION 2690's fused
    # pass, which writes no matrix at all, is MEASURABLY SLOWER here and is
    # an opt-in arm (`fused_only`), not the default; the numbers and the
    # reason are in the block comment above `KDE_FUSED_ID_MAXQ`.
    if (not staged_only) and kde_identical_tiled_applies(metric, trace.enabled):
        if fused_only:
            kde_score_samples_fused_identical(
                ctx, train, query, weights, has_weights, sum_weights,
                n_train, n_query, n_features, bandwidth, kernel, metric, scores,
                elem_tpb, lse_tpb,
            )
        else:
            # lane/fam-neighbors: the chunked log-sum-exp is the IDENTICAL
            # default (KDE_IDN_CHUNK_LSE above); FAST takes the tiled pass.
            comptime if KDE_IDN_CHUNK_LSE:
                kde_score_samples_chunk_lse_identical(
                    ctx, train, query, weights, has_weights, sum_weights,
                    n_train, n_query, n_features, bandwidth, kernel, metric, scores,
                    elem_tpb, lse_tpb,
                )
            else:
                kde_score_samples_tiled_identical(
                    ctx, train, query, weights, has_weights, sum_weights,
                    n_train, n_query, n_features, bandwidth, kernel, metric, scores,
                    elem_tpb, lse_tpb,
                )
        return
    # DEVIATION 2490: FAST with no trace recording takes the fused pass.
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST:
        # lane/apple-fast-kde2: FAST + Apple takes the 2D tile pass (any d);
        # every other build skips this block.
        comptime if KDE2_DIMTILE:
            if (not staged_only) and not trace.enabled:
                kde2_score_samples_fast_apple(
                    ctx, train, query, weights, has_weights, sum_weights,
                    n_train, n_query, n_features, bandwidth, kernel, metric,
                    metric_arg, scores, elem_tpb,
                )
                return
        if (not staged_only) and not trace.enabled and n_features <= KDE_FUSED_TILE_FLOATS:
            _kde_score_samples_fused(
                ctx, train, query, weights, has_weights, sum_weights,
                n_train, n_query, n_features, bandwidth, kernel, metric,
                metric_arg, scores, elem_tpb,
            )
            return
    var cells = n_query * n_train

    # distances = pairwise_distances(X, self.X_, metric=self.metric)  (:332-340)
    var dist = ctx.enqueue_create_buffer[DType.float32](cells)
    var logk = ctx.enqueue_create_buffer[DType.float32](cells)
    var lse = ctx.enqueue_create_buffer[DType.float32](n_query)
    var rowmax = ctx.enqueue_create_buffer[DType.float32](n_query)
    ctx.synchronize()
    # euclidean distances come as their squares; the next launch roots them (lane w1040)
    var squared = metric == DIST_L2_SQRT_UNEXPANDED
    pairwise_distance(
        ctx, dist, query, train, n_query, n_train, n_features, DIST_L2_UNEXPANDED if squared else metric,
        metric_arg, elem_tpb,
    )
    ctx.synchronize()

    # distances = log_probability_kernels_[self.kernel](distances, h)  (:331-334)
    var elem_grid = (cells + elem_tpb - 1) // elem_tpb
    ctx.enqueue_function[log_kernel_matrix_kernel](
        logk.unsafe_ptr(),
        dist.unsafe_ptr(),
        Int32(cells),
        bandwidth,
        Int32(kernel),
        Int32(1) if squared else Int32(0),
        grid_dim=(elem_grid, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    trace.record_device[DType.float32](ctx, "kde.dists", dist, cells)
    # if self.sample_weight_ is not None: distances += cp.log(self.sample_weight_)  (:337-338)
    if has_weights:
        var logw = ctx.enqueue_create_buffer[DType.float32](n_train)
        ctx.enqueue_function[log_weights_kernel](
            logw.unsafe_ptr(),
            weights.unsafe_ptr(),
            Int32(n_train),
            grid_dim=((n_train + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
        ctx.enqueue_function[add_log_weights_kernel](
            logk.unsafe_ptr(),
            logw.unsafe_ptr(),
            Int32(cells),
            Int32(n_train),
            grid_dim=(elem_grid, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
        ctx.synchronize()
        _ = logw^
    ctx.synchronize()
    trace.record_device[DType.float32](ctx, "kde.logk", logk, cells)

    # logsumexp_kernel.forall(log_probabilities.size)(distances, log_probabilities)  (:340-342)
    # lane/review-fixes: the chunked metrics fold in chunks here too, the
    # host oracle's route (`kde_chunk_lse_metric_applies`), trace or not.
    if kde_chunk_lse_metric_applies(metric) and n_train > 0:
        var chunk_rows = kde_chunk_rows_for(n_train)
        var n_chunks = (n_train + chunk_rows - 1) // chunk_rows
        var part = ctx.enqueue_create_buffer[DType.float32](n_query * n_chunks)
        var psum = ctx.enqueue_create_buffer[DType.float32](n_query * n_chunks)
        ctx.enqueue_function[kde_chunk_lse_matrix_kernel](
            part.unsafe_ptr(),
            psum.unsafe_ptr(),
            logk.unsafe_ptr(),
            Int32(n_query),
            Int32(n_train),
            Int32(n_chunks),
            Int32(chunk_rows),
            Int32(0),
            grid_dim=((n_query + lse_tpb - 1) // lse_tpb, n_chunks, 1),
            block_dim=(lse_tpb, 1, 1),
        )
        ctx.enqueue_function[kde_chunk_lse_reduce_rowmax_kernel](
            lse.unsafe_ptr(),
            rowmax.unsafe_ptr(),
            part.unsafe_ptr(),
            psum.unsafe_ptr(),
            Int32(n_query),
            Int32(n_chunks),
            grid_dim=((n_query + lse_tpb - 1) // lse_tpb, 1, 1),
            block_dim=(lse_tpb, 1, 1),
        )
        ctx.synchronize()
        _ = part^
        _ = psum^
    else:
        ctx.enqueue_function[logsumexp_kernel](
            logk.unsafe_ptr(),
            lse.unsafe_ptr(),
            rowmax.unsafe_ptr(),
            Int32(n_query),
            Int32(n_train),
            grid_dim=((n_query + lse_tpb - 1) // lse_tpb, 1, 1),
            block_dim=(lse_tpb, 1, 1),
        )
    ctx.synchronize()
    trace.record_device[DType.float32](ctx, "kde.rowmax", rowmax, n_query)
    trace.record_device[DType.float32](ctx, "kde.logsumexp", lse, n_query)

    # log_probabilities -= np.log(sum_weights)  (:343-351)
    # log_probabilities = norm_log_probabilities(..., self.kernel, h, dimension)  (:353-361)
    var log_sw = ftz(identical_log(sum_weights))
    var norm = log_kernel_norm(kernel, bandwidth, n_features)
    trace.record_scalar_f32("kde.logsw", log_sw)
    trace.record_scalar_f32("kde.lognorm", norm)
    ctx.enqueue_function[normalize_scores_kernel](
        scores.unsafe_ptr(),
        lse.unsafe_ptr(),
        Int32(n_query),
        log_sw,
        norm,
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    ctx.synchronize()
    trace.record_device[DType.float32](ctx, "kde.scores", scores, n_query)
    _ = dist^
    _ = logk^
    _ = lse^
    _ = rowmax^


# ---------------------------------------------------------------------------
# MOJOLEARN_KDE_FAST_SLICES=1 (lane/apple-fast-core, 2026-10-02): THE FUSED
# FAST PASS SPLIT OVER THE TRAIN ROWS
# ---------------------------------------------------------------------------
# Cause: `kde_fused_logsumexp_kernel` / `kde_fused_wide_kernel` are ONE
# THREAD PER QUERY over EVERY train row (`_kde_fused_launch`,
# `grid_dim=((n_query + 127) // 128, 1, 1)`): the board's KDE block is 2,000
# queries x 100,000 fit rows, so 16 blocks of 128 threads each walk 100,000
# rows serially while the rest of the M3 Ultra idles. Here the train rows
# are cut into `slices` contiguous ranges along `grid.y` (about
# KDE_SLICE_TARGET_BLOCKS blocks in all); each (query, slice) thread runs
# the SAME online log-sum-exp over its range and writes its running
# `(m, s)` pair, and `kde_slice_merge_kernel` folds the pairs per query:
# `lse = M + log(sum_slice s_slice * exp(m_slice - M))`, `M = max m_slice`.
# The per-cell arithmetic is the fused kernel's; only the fold association
# changes, which FAST may do. FAST + Apple only; the two slice kernels are
# the two fused kernels with slice bounds and partial outputs.
# DEFAULT ON (FAST + Apple) since the M3 A/B core-kde-slices-istella: kde
# 1,519 -> 141 ms, mean_log_likelihood -222.3 same. The old -D
# MOJOLEARN_KDE_FAST_SLICES name is accepted and changes nothing.
# TOMBSTONE: MOJOLEARN_KDE_FAST_SLICES_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at 6af1055b8a.
# Restore: git apply experiments/removed/MOJOLEARN_KDE_FAST_SLICES_OFF.patch; record in docs/TOMBSTONES.md.
comptime KDE_SLICE_TARGET_BLOCKS = 1024
comptime KDE_SLICE_MAX = 256


def kde_fast_slices_on() -> Bool:
    comptime if not (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU):
        return False
    else:
        return True


def kde_fused_slice_kernel[DPAD: Int](
    part_m: MutPointer[Float32, MutAnyOrigin],
    part_s: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
    metric_arg: Float32,
    slice_rows_in: Int32,
):
    """`kde_fused_logsumexp_kernel` over train rows `[block_idx.y *
    slice_rows, +slice_rows)`, writing the running `(m, s)` of each query
    at `part_*[block_idx.y * n_query + q]` instead of the final lse."""
    from std.math import exp, log, sqrt
    comptime IN_REGS = DPAD > 0
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric = Int(metric_in)
    var tid = Int(thread_idx.x)
    var q = Int(block_idx.x) * KDE_FUSED_TPB + tid
    var active = q < n_query
    var sl = Int(block_idx.y)
    var t_lo = sl * Int(slice_rows_in)
    var t_hi = t_lo + Int(slice_rows_in)
    if t_hi > n_train:
        t_hi = n_train
    var tile = stack_allocation[
        KDE_FUSED_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var tile_w = stack_allocation[
        KDE_FUSED_TILE_ROWS_MAX,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var qreg = stack_allocation[
        DPAD if IN_REGS else 1, Scalar[DType.float32]
    ]()
    var dp: Int
    comptime if IN_REGS:
        dp = DPAD
    else:
        dp = d
    var rows = KDE_FUSED_TILE_FLOATS // dp
    if rows > KDE_FUSED_TILE_ROWS_MAX:
        rows = KDE_FUSED_TILE_ROWS_MAX
    var qbase = q * d
    var qnorm = Float32(0.0)
    comptime if IN_REGS:
        comptime for f in range(DPAD):
            var v = Float32(0.0)
            if active and f < d:
                v = query.unsafe_load(qbase + f)
            qreg.unsafe_store(f, v)
            qnorm += v * v
    else:
        if active:
            for f in range(d):
                var v = query.unsafe_load(qbase + f)
                qnorm += v * v
    qnorm = sqrt(qnorm)
    var neg_inv_2h2 = Float32(-1.0) / (Float32(2.0) * bandwidth * bandwidth)
    var one_over_p = Float32(1.0) / metric_arg
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var m = neg_inf
    var s = Float32(0.0)
    var t0 = t_lo
    while t0 < t_hi:
        var rows_here = t_hi - t0
        if rows_here > rows:
            rows_here = rows
        barrier()
        var total = rows_here * dp
        var idx = tid
        while idx < total:
            var v = Float32(0.0)
            comptime if IN_REGS:
                var r = idx // DPAD
                var f = idx - r * DPAD
                if f < d:
                    v = train.unsafe_load((t0 + r) * d + f)
            else:
                v = train.unsafe_load(t0 * d + idx)
            tile.unsafe_store(idx, v)
            idx += KDE_FUSED_TPB
        if has_weights:
            idx = tid
            while idx < rows_here:
                tile_w.unsafe_store(idx, logw.unsafe_load(t0 + idx))
                idx += KDE_FUSED_TPB
        barrier()
        if active:
            for j in range(rows_here):
                var tnorm = Float32(0.0)
                var acc = _kde_fused_cell_distance[DPAD](
                    qreg, query, tile, qbase, j * dp, d, metric, metric_arg, tnorm
                )
                var v: Float32
                if kernel == KDE_KERNEL_GAUSSIAN and metric == DIST_L2_SQRT_UNEXPANDED:
                    v = acc * neg_inv_2h2
                else:
                    var x: Float32
                    if metric == DIST_L2_SQRT_UNEXPANDED:
                        x = kde_support_distance(sqrt(acc), acc, bandwidth * bandwidth, bandwidth, kernel)
                    elif metric == DIST_COSINE_EXPANDED:
                        x = Float32(1.0) - acc / (qnorm * sqrt(tnorm))
                    elif metric == DIST_LP_UNEXPANDED:
                        x = Float32(0.0)
                        if acc > Float32(0.0):
                            x = exp(one_over_p * log(acc))
                    else:
                        x = acc
                    v = compute_log_kernel(x, bandwidth, kernel)
                if has_weights:
                    v = v + tile_w.unsafe_load(j)
                if v > m:
                    s = s * exp(m - v) + Float32(1.0)
                    m = v
                elif v == m:
                    s += Float32(1.0)
                else:
                    s += exp(v - m)
        t0 += rows
    if active:
        part_m.unsafe_store(sl * n_query + q, m)
        part_s.unsafe_store(sl * n_query + q, s)


def kde_fused_wide_slice_kernel(
    part_m: MutPointer[Float32, MutAnyOrigin],
    part_s: MutPointer[Float32, MutAnyOrigin],
    query: MutPointer[Float32, MutAnyOrigin],
    train: MutPointer[Float32, MutAnyOrigin],
    logw: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_train_in: Int32,
    d_in: Int32,
    has_weights_in: Int32,
    bandwidth: Float32,
    kernel_in: Int32,
    metric_in: Int32,
    metric_arg: Float32,
    slice_rows_in: Int32,
):
    """`kde_fused_wide_kernel` (`d > KDE_FUSED_QREG`) over one train slice,
    partial `(m, s)` out; see `kde_fused_slice_kernel`."""
    from std.math import exp, log, sqrt
    comptime Q = KDE_FUSED_QREG
    var n_query = Int(n_query_in)
    var n_train = Int(n_train_in)
    var d = Int(d_in)
    var has_weights = Int(has_weights_in) != 0
    var kernel = Int(kernel_in)
    var metric = Int(metric_in)
    var tid = Int(thread_idx.x)
    var q = Int(block_idx.x) * KDE_FUSED_TPB + tid
    var active = q < n_query
    var sl = Int(block_idx.y)
    var t_lo = sl * Int(slice_rows_in)
    var t_hi = t_lo + Int(slice_rows_in)
    if t_hi > n_train:
        t_hi = n_train
    var tile = stack_allocation[
        KDE_FUSED_TILE_FLOATS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var tile_w = stack_allocation[
        KDE_FUSED_WIDE_ROWS,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var qreg = stack_allocation[Q, Scalar[DType.float32]]()
    var acc = stack_allocation[KDE_FUSED_WIDE_ROWS, Scalar[DType.float32]]()
    var tn = stack_allocation[KDE_FUSED_WIDE_ROWS, Scalar[DType.float32]]()
    var rows = KDE_FUSED_TILE_FLOATS // d
    if rows > KDE_FUSED_WIDE_ROWS:
        rows = KDE_FUSED_WIDE_ROWS
    var qbase = q * d
    var qnorm = Float32(0.0)
    if active:
        for f in range(d):
            var v = query.unsafe_load(qbase + f)
            qnorm += v * v
    qnorm = sqrt(qnorm)
    var neg_inv_2h2 = Float32(-1.0) / (Float32(2.0) * bandwidth * bandwidth)
    var one_over_p = Float32(1.0) / metric_arg
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var m = neg_inf
    var s = Float32(0.0)
    var is_l2 = metric == DIST_L2_SQRT_UNEXPANDED or metric == DIST_L2_EXPANDED
    var t0 = t_lo
    while t0 < t_hi:
        var rows_here = t_hi - t0
        if rows_here > rows:
            rows_here = rows
        barrier()
        var total = rows_here * d
        var idx = tid
        while idx < total:
            tile.unsafe_store(idx, train.unsafe_load(t0 * d + idx))
            idx += KDE_FUSED_TPB
        if has_weights:
            idx = tid
            while idx < rows_here:
                tile_w.unsafe_store(idx, logw.unsafe_load(t0 + idx))
                idx += KDE_FUSED_TPB
        barrier()
        if active:
            for j in range(rows_here):
                acc.unsafe_store(j, Float32(0.0))
                tn.unsafe_store(j, Float32(0.0))
            var c0 = 0
            while c0 < d:
                var width = d - c0
                if width > Q:
                    width = Q
                comptime for f in range(Q):
                    var v = Float32(0.0)
                    if f < width:
                        v = query.unsafe_load(qbase + c0 + f)
                    qreg.unsafe_store(f, v)
                for j in range(rows_here):
                    var tb = j * d + c0
                    var a = acc.unsafe_load(j)
                    if is_l2:
                        comptime for f in range(Q):
                            if f < width:
                                var diff = qreg.unsafe_load(f) - tile.unsafe_load(tb + f)
                                a += diff * diff
                    elif metric == DIST_L1:
                        comptime for f in range(Q):
                            if f < width:
                                a += abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
                    elif metric == DIST_LINF:
                        comptime for f in range(Q):
                            if f < width:
                                var x = abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
                                if x > a:
                                    a = x
                    elif metric == DIST_COSINE_EXPANDED:
                        var t2 = tn.unsafe_load(j)
                        comptime for f in range(Q):
                            if f < width:
                                var t = tile.unsafe_load(tb + f)
                                a += qreg.unsafe_load(f) * t
                                t2 += t * t
                        tn.unsafe_store(j, t2)
                    else:
                        comptime for f in range(Q):
                            if f < width:
                                var x = abs(qreg.unsafe_load(f) - tile.unsafe_load(tb + f))
                                if x > Float32(0.0):
                                    a += exp(metric_arg * log(x))
                    acc.unsafe_store(j, a)
                c0 += Q
            for j in range(rows_here):
                var a = acc.unsafe_load(j)
                var v: Float32
                if kernel == KDE_KERNEL_GAUSSIAN and metric == DIST_L2_SQRT_UNEXPANDED:
                    v = a * neg_inv_2h2
                else:
                    var x: Float32
                    if metric == DIST_L2_SQRT_UNEXPANDED:
                        x = kde_support_distance(sqrt(a), a, bandwidth * bandwidth, bandwidth, kernel)
                    elif metric == DIST_COSINE_EXPANDED:
                        x = Float32(1.0) - a / (qnorm * sqrt(tn.unsafe_load(j)))
                    elif metric == DIST_LP_UNEXPANDED:
                        x = Float32(0.0)
                        if a > Float32(0.0):
                            x = exp(one_over_p * log(a))
                    else:
                        x = a
                    v = compute_log_kernel(x, bandwidth, kernel)
                if has_weights:
                    v = v + tile_w.unsafe_load(j)
                if v > m:
                    s = s * exp(m - v) + Float32(1.0)
                    m = v
                elif v == m:
                    s += Float32(1.0)
                else:
                    s += exp(v - m)
        t0 += rows
    if active:
        part_m.unsafe_store(sl * n_query + q, m)
        part_s.unsafe_store(sl * n_query + q, s)


def kde_slice_merge_kernel(
    lse: MutPointer[Float32, MutAnyOrigin],
    part_m: MutPointer[Float32, MutAnyOrigin],
    part_s: MutPointer[Float32, MutAnyOrigin],
    n_query_in: Int32,
    n_slices_in: Int32,
):
    """One thread per query: `lse = M + log(sum_slice s * exp(m - M))`,
    `M` the largest slice maximum; `-inf` when every slice is `-inf`."""
    from std.math import exp, log
    var n_query = Int(n_query_in)
    var n_slices = Int(n_slices_in)
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= n_query:
        return
    var neg_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var big = neg_inf
    for sl in range(n_slices):
        var mv = part_m.unsafe_load(sl * n_query + q)
        if mv > big:
            big = mv
    if big == neg_inf:
        lse.unsafe_store(q, neg_inf)
        return
    var tot = Float32(0.0)
    for sl in range(n_slices):
        var mv = part_m.unsafe_load(sl * n_query + q)
        if mv != neg_inf:
            tot += part_s.unsafe_load(sl * n_query + q) * exp(mv - big)
    lse.unsafe_store(q, log(tot) + big)


def _kde_score_samples_fused_sliced(
    ctx: DeviceContext,
    mut train: DeviceBuffer[DType.float32],
    mut query: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    sum_weights: Float32,
    n_train: Int,
    n_query: Int,
    n_features: Int,
    bandwidth: Float32,
    kernel: Int,
    metric: Int,
    metric_arg: Float32,
    mut scores: DeviceBuffer[DType.float32],
    elem_tpb: Int,
) raises:
    """`_kde_score_samples_fused` with the train rows sliced over `grid.y`:
    log-weights (if any), the slice pass, the merge, the normalization."""
    var qblocks = (n_query + KDE_FUSED_TPB - 1) // KDE_FUSED_TPB
    var slices = KDE_SLICE_TARGET_BLOCKS // qblocks
    if slices < 1:
        slices = 1
    if slices > KDE_SLICE_MAX:
        slices = KDE_SLICE_MAX
    if slices > n_train:
        slices = n_train
    var slice_rows = (n_train + slices - 1) // slices
    slices = (n_train + slice_rows - 1) // slice_rows
    var part_m = ctx.enqueue_create_buffer[DType.float32](slices * n_query)
    var part_s = ctx.enqueue_create_buffer[DType.float32](slices * n_query)
    var lse = ctx.enqueue_create_buffer[DType.float32](n_query)
    var logw: DeviceBuffer[DType.float32]
    if has_weights:
        logw = ctx.enqueue_create_buffer[DType.float32](n_train)
        ctx.enqueue_function[log_weights_kernel](
            logw.unsafe_ptr(),
            weights.unsafe_ptr(),
            Int32(n_train),
            grid_dim=((n_train + elem_tpb - 1) // elem_tpb, 1, 1),
            block_dim=(elem_tpb, 1, 1),
        )
    else:
        logw = ctx.enqueue_create_buffer[DType.float32](1)
    var dpad = ((n_features + 3) // 4) * 4
    var launched = False
    comptime for DP in [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]:
        if dpad == DP:
            launched = True
            ctx.enqueue_function[kde_fused_slice_kernel[DP]](
                part_m.unsafe_ptr(),
                part_s.unsafe_ptr(),
                query.unsafe_ptr(),
                train.unsafe_ptr(),
                logw.unsafe_ptr(),
                Int32(n_query),
                Int32(n_train),
                Int32(n_features),
                Int32(1 if has_weights else 0),
                bandwidth,
                Int32(kernel),
                Int32(metric),
                metric_arg,
                Int32(slice_rows),
                grid_dim=(qblocks, slices, 1),
                block_dim=(KDE_FUSED_TPB, 1, 1),
            )
    if not launched:
        ctx.enqueue_function[kde_fused_wide_slice_kernel](
            part_m.unsafe_ptr(),
            part_s.unsafe_ptr(),
            query.unsafe_ptr(),
            train.unsafe_ptr(),
            logw.unsafe_ptr(),
            Int32(n_query),
            Int32(n_train),
            Int32(n_features),
            Int32(1 if has_weights else 0),
            bandwidth,
            Int32(kernel),
            Int32(metric),
            metric_arg,
            Int32(slice_rows),
            grid_dim=(qblocks, slices, 1),
            block_dim=(KDE_FUSED_TPB, 1, 1),
        )
    ctx.enqueue_function[kde_slice_merge_kernel](
        lse.unsafe_ptr(),
        part_m.unsafe_ptr(),
        part_s.unsafe_ptr(),
        Int32(n_query),
        Int32(slices),
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    var log_sw = ftz(identical_log(sum_weights))
    var norm = log_kernel_norm(kernel, bandwidth, n_features)
    ctx.enqueue_function[normalize_scores_kernel](
        scores.unsafe_ptr(),
        lse.unsafe_ptr(),
        Int32(n_query),
        log_sw,
        norm,
        grid_dim=((n_query + elem_tpb - 1) // elem_tpb, 1, 1),
        block_dim=(elem_tpb, 1, 1),
    )
    ctx.synchronize()
    _ = part_m^
    _ = part_s^
    _ = lse^
    _ = logw^
