# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE PAIRWISE KERNEL BODY (lane w530-t4, 2026-12-20; AGENTS.md "One body per operation", "What we compute and
is useful, we expose"; ~/mojolearn-evidence/briefs-20261220b/w522-expose-result.md task T4).

Every kernel value between two rows that the core computes (scikit-learn's metrics.pairwise kernels: linear,
polynomial, sigmoid, rbf, laplacian, cosine, chi2, additive chi2) is written HERE ONCE, as `@always_inline` functions
of typed values, with no launch, no allocation and no Python, so it inlines into every caller:

  * the public functions `metrics.pairwise_kernels` and `metrics.pairwise.linear_kernel`, `polynomial_kernel`,
    `sigmoid_kernel`, `rbf_kernel`, `laplacian_kernel`, `cosine_similarity`, `additive_chi2_kernel`, `chi2_kernel`
    (spatial/distance_fn_entry.mojo, the host column and the device kernels: `pair_kernel`);
  * KernelRidge, Nystroem and the kernel approximations' kernel matrices (kernel_methods/checks/kernel_matrix.mojo
    `km_kernel_matrix`, its host column kernel_methods/host/km_host_oracle.mojo `kmh_kernel_matrix`);
  * SVC, SVR and OneClassSVM's kernel rows (svm/impl/distance/kernel_matrices.mojo `kernel_op` and its epilogues,
    svm/impl/idn_update_f.mojo, the host column svm/host/smo_oracle.mojo);
  * the x_neighbors kernel items (KernelPCA, SVGP, the kernel operations: x_neighbors/items.mojo `kernel_item`, the
    SVGP tile's epilogue in x_neighbors/iter_device.mojo);
  * the Gaussian process' RBF cell at one lane (gaussian_process/gp_stationary_cells.mojo `gp_rbf_cell`) and the
    spectral estimators' kernel affinities (spectral/impl/kernel_affinity_device.mojo).
The per-site record of what moved here: ~/mojolearn-evidence/w530-t4/converted_sites.tsv.

BUILT ON THE DISTANCE BODY (neighbors/impl/distance/detail/distance_cells.mojo, lane w530-t3): a kernel that is a
function of a distance calls that body for the distance and holds only its own epilogue here. rbf is
exp(-gamma * `sqeuclidean_rows`), laplacian exp(-gamma * `cityblock_rows`), the cosine similarity is
`cosine_similarity_rows` (the fold and quotient the cosine distances use), the inner product of linear, polynomial and
sigmoid is `inner_product_core`'s chain.

THE CONTRACTED FORMS ARE ANOTHER OPERATION. The estimators' RBF over a GEMM-shaped inner product (||x||^2 + ||y||^2 -
2 x.y: svm `kernel_op`'s expansion, svm/impl/idn_update_f.mojo, the identical fused RBF tile) and their linear,
polynomial, sigmoid and cosine kernels at more than 64 features (the pinned GEMM profile's fold, not one chain) are a
different formula or a different fold, fast because they contract through the tuned GEMM (AGENTS.md "One body per
operation", the exception); they keep their contraction and call the EPILOGUES below on its words
(`exp_kernel_cell`, `poly_epilogue_cell`, `tanh_epilogue_cell`, distance_cells.mojo `cosine_similarity_finish`), so
the kernel's own arithmetic is still written once.

THE NUMERIC CONTRACT (identical): every loaded operand `ftz`'d, every fold over the features ascending from +0, every
product `identical_mul` (pinned) or one `identical_mul_add` (one rounding) as each function states, every exponential
`identical_exp`, every hyperbolic tangent `identical_tanh`, every quotient `identical_div`, every power the ascending
repeated product (a whole degree up to PK_MAX_INT_DEGREE) or `identical_pow`. The same statements on the host column
and every device, so the same words.

NOTHING PER CELL THAT THE INLINE COPIES DID NOT PAY (audit w530-t4a, AGENTS.md "No refactor adds cost on a hot path"):
an epilogue flushes nothing its callers already hold flushed. `exp_kernel_cell` takes `neg_gamma` as the caller holds
it (a kernel argument or a per-call value, flushed ONCE by the caller where its old code flushed it, never per cell)
and `d` already flushed (every distance and chain word below is); the polynomial and sigmoid epilogues flush the dot
only when DOT_FLUSHED is False (a word read back from a GEMM buffer), not after this file's own flushed chain. The
SVM's RBF epilogue keeps the plain product it was verified with (`exp_kernel_cell[PINNED=False]`: the product's only
consumer is the flush, so no codegen can contract it either way, and the SMO kernel row's instruction sequence is the
one it had).

THE KIND CODES (`PK_*`) are the request words of the public entry and of the x_neighbors kernel operations (their
values were x_neighbors/items.mojo's K_* codes, which this file replaced). The estimators keep the SVM enumeration
(svm/impl/svm_parameter.mojo KERNEL_*, kernel_methods/checks/kernel_matrix.mojo KM_KERNEL_*): another word layout,
the same cells. No GPU import: the CPU bindings import this file.
"""
from checks.numerics import (
    ftz,
    identical_div,
    identical_exp,
    identical_mul,
    identical_mul_add,
    identical_mul_add_simd,
    identical_pow,
    identical_tanh,
)
from core.host_simd_identical import expf_v, ftz_v
from neighbors.impl.distance.detail.distance_cells import (
    DPtr,
    inner_product_core,
    sqeuclidean_rows,
    cityblock_rows,
    cosine_similarity_rows,
)

# ---------------------------------------------------------------------------------------------- the kind codes
comptime PK_LINEAR = 0
comptime PK_POLYNOMIAL = 1
comptime PK_RBF = 2
comptime PK_SIGMOID = 3
comptime PK_LAPLACIAN = 4
comptime PK_COSINE = 5
comptime PK_CHI2 = 6
comptime PK_ADDITIVE_CHI2 = 7
#: the public polynomial_kernel at a degree that is not a whole number at most PK_MAX_INT_DEGREE (scikit-learn's
#: degree is any real >= 1): the power is `identical_pow` (`poly_real_cell`); never an estimator's kind
comptime PK_POLYNOMIAL_REAL = 8
comptime PK_KIND_COUNT = 9

#: The largest whole degree the polynomial power unrolls into repeated products (DEVIATION 1663: exact for an exact
#: base, its own pinned rounding sequence otherwise). The estimators refuse a larger degree (KM_MAX_DEGREE is this
#: value); the public function takes it through `poly_real_cell`.
comptime PK_MAX_INT_DEGREE = 32


# ---------------------------------------------------------------------------------------------- the inner product
@always_inline
def kernel_dot_rows(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int) -> Float32:
    """<x, y> as ONE chain over the features ascending from +0.0, each step distance_cells.mojo `inner_product_core`
    (ftz(fma(x_f, y_f, acc)), the operands flushed): the linear kernel, and the inner product the polynomial and
    sigmoid epilogues read (KM_IDN_DOT_CELL's dot)."""
    var acc = Float32(0.0)
    for f in range(k):  # one cell's features
        acc = inner_product_core(acc, ftz(x.unsafe_load(xo + f)), ftz(y.unsafe_load(yo + f)))
    return acc


# ---------------------------------------------------------------------------------------------- the epilogues
@always_inline
def poly_epilogue_cell[DOT_FLUSHED: Bool = False](dot: Float32, gain: Float32, offset: Float32, degree: Int) -> Float32:
    """`pow(gain * dot + offset, degree)` (`polynomial_kernel_nopad`, `kernel_matrices.cu:27-34`; scikit-learn's K *=
    gamma; K += coef0; K **= degree): t = ftz(fma(gain, ftz(dot), offset)), then DEVIATION 1663's ascending repeated
    product from exactly 1.0 (so `degree == 0` is 1.0, as `pow(x, 0)`). DOT_FLUSHED: the caller's dot is already a
    flushed word (`kernel_dot_rows`), so its flush is skipped (the same word, one operation less per cell)."""
    var x = dot
    comptime if not DOT_FLUSHED:
        x = ftz(dot)
    var t = ftz(identical_mul_add(gain, x, offset))
    var acc = Float32(1.0)
    for _ in range(degree):  # small-loop(the polynomial degree)
        acc = ftz(identical_mul(acc, t))
    return acc


@always_inline
def poly_real_cell(dot: Float32, gain: Float32, offset: Float32, degree: Float32, whole: Bool, odd: Bool) -> Float32:
    """The polynomial kernel at a real degree (the public polynomial_kernel's degree that is not a whole number at
    most PK_MAX_INT_DEGREE): t as `poly_epilogue_cell`, then ftz(identical_pow(t, degree)). NumPy's power of a negative
    base: NaN at a degree that is not whole (identical_pow's NaN), and at a whole degree (`whole`, decided once per
    call) |t|^degree with the sign of t^degree (`odd`). Its only caller passes `kernel_dot_rows`' flushed dot."""
    var t = ftz(identical_mul_add(gain, dot, offset))
    if whole and t < Float32(0):
        var r = ftz(identical_pow(-t, degree))
        if odd:
            return -r
        return r
    return ftz(identical_pow(t, degree))


@always_inline
def tanh_epilogue_cell[DOT_FLUSHED: Bool = False](dot: Float32, gain: Float32, offset: Float32) -> Float32:
    """`tanh(gain * dot + offset)` (`tanh_kernel_nopad`, `kernel_matrices.cu:66-72`; scikit-learn's sigmoid_kernel):
    ftz(identical_tanh(ftz(fma(gain, ftz(dot), offset)))); DOT_FLUSHED as `poly_epilogue_cell`."""
    var x = dot
    comptime if not DOT_FLUSHED:
        x = ftz(dot)
    var t = ftz(identical_mul_add(gain, x, offset))
    return ftz(identical_tanh(t))


@always_inline
def exp_kernel_cell[PINNED: Bool = True](neg_gamma: Float32, d: Float32) -> Float32:
    """exp(-gamma * d) from a distance d and the caller's `neg_gamma = -gamma`: ftz(identical_exp(ftz(identical_mul(
    neg_gamma, d)))). The epilogue of the rbf (d the squared euclidean distance), laplacian (d the L1 distance) and chi2
    (d the chi-squared sum) kernels and of the Gaussian process' RBF (neg_gamma -0.5, d the scaled squared distance).
    Nothing is flushed per cell: `d` is a flushed word at every caller, and `neg_gamma` is flushed ONCE by the callers
    whose inline copy flushed it (the public functions at admission, spectral's affinity before its launch), passed as
    held elsewhere, as their inline copies multiplied it. PINNED=False is the SVM's verified plain product (the
    product feeds only the flush, so it is the same word; the SMO kernel row keeps its instruction sequence)."""
    comptime if PINNED:
        return ftz(identical_exp(ftz(identical_mul(neg_gamma, d))))
    return ftz(identical_exp(ftz(neg_gamma * d)))


# ---------------------------------------------------------------------------------------------- the host lane twins
# HOST ONLY (core/host_simd_identical.mojo's `ftz_v` / `expf_v` are the host's vector spellings of `ftz` /
# `portable_expf`, measured equal on every float32 word): the host columns' register blocks (svm/host/smo_oracle.mojo
# `_kernel_cells_v`, the Gaussian process' host cells at w > 1) call these, so a lane computes exactly the scalar
# epilogue's word. A lone product has one rounding in either spelling. Never called from a kernel.


@always_inline
def exp_kernel_cell_v[w: Int](neg_gamma: Float32, d: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`exp_kernel_cell` lane by lane (the same contract: `d` flushed, `neg_gamma` as the caller holds it)."""
    return ftz_v[w](expf_v[w](ftz_v[w](SIMD[DType.float32, w](neg_gamma) * d)))


@always_inline
def poly_epilogue_cell_v[w: Int](
    dot: SIMD[DType.float32, w], gain: Float32, offset: Float32, degree: Int
) -> SIMD[DType.float32, w]:
    """`poly_epilogue_cell` lane by lane."""
    var t = ftz_v[w](identical_mul_add_simd[w](
        SIMD[DType.float32, w](gain), ftz_v[w](dot), SIMD[DType.float32, w](offset)
    ))
    var acc = SIMD[DType.float32, w](1.0)
    for _ in range(degree):  # small-loop(the polynomial degree)
        acc = ftz_v[w](acc * t)
    return acc


@always_inline
def tanh_epilogue_cell_v[w: Int](dot: SIMD[DType.float32, w], gain: Float32, offset: Float32) -> SIMD[DType.float32, w]:
    """`tanh_epilogue_cell` lane by lane (the tangent per lane: identical_tanh has no vector spelling)."""
    var t = ftz_v[w](identical_mul_add_simd[w](
        SIMD[DType.float32, w](gain), ftz_v[w](dot), SIMD[DType.float32, w](offset)
    ))
    var out = t
    comptime for l in range(w):
        out[l] = ftz(identical_tanh(t[l]))
    return out


# ---------------------------------------------------------------------------------------------- the row cells
@always_inline
def km_dot_cell(a: DPtr, a_off: Int, b: DPtr, b_off: Int, k: Int, gain: Float32, offset: Float32,
                degree: Int, poly: Bool) -> Float32:
    """KM_IDN_DOT_CELL's cell: `kernel_dot_rows`, then the polynomial or tanh epilogue (the chain is already flushed,
    so their input flush is skipped: DOT_FLUSHED)."""
    var dot = kernel_dot_rows(a, a_off, b, b_off, k)
    if poly:
        return poly_epilogue_cell[True](dot, gain, offset, degree)
    return tanh_epilogue_cell[True](dot, gain, offset)


@always_inline
def chi2_sum_rows(a: DPtr, a_off: Int, b: DPtr, b_off: Int, k: Int) -> Float32:
    """scikit-learn's `_chi2_kernel_fast` sum: res = sum_c (x - y)^2 / (x + y) over the features where x + y != 0,
    ascending from +0, every operation rounded once: s = ftz(x + y), t = ftz(x - y), res = ftz(res + ftz(t * t / s))
    with the pinned product and quotient."""
    var acc = Float32(0)
    for c in range(k):  # one cell's features
        var x = ftz(a.unsafe_load(a_off + c))
        var y = ftz(b.unsafe_load(b_off + c))
        var s = ftz(x + y)
        if s != Float32(0.0):
            var d = ftz(x - y)
            acc = ftz(acc + ftz(identical_div(ftz(identical_mul(d, d)), s)))
    return acc


@always_inline
def km_chi2_cell(a: DPtr, a_off: Int, b: DPtr, b_off: Int, k: Int, gain: Float32, exp_it: Bool) -> Float32:
    """The chi2 kernels' cell: `chi2` is exp(gain * res) with gain = -gamma (`exp_kernel_cell`; scikit-learn's K =
    -res; K *= gamma; exp(K)), `additive_chi2` is -res (`chi2_sum_rows`)."""
    var acc = chi2_sum_rows(a, a_off, b, b_off, k)
    if exp_it:
        return exp_kernel_cell(gain, acc)
    return -acc


@always_inline
def rbf_rows_cell(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, neg_gamma: Float32) -> Float32:
    """scikit-learn's rbf_kernel of two rows: `exp_kernel_cell` of distance_cells.mojo `sqeuclidean_rows` (the squared
    distance by difference: no cancellation, so K(x, x) is exactly 1)."""
    return exp_kernel_cell(neg_gamma, sqeuclidean_rows(x, xo, y, yo, k))


@always_inline
def laplacian_rows_cell(x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, neg_gamma: Float32) -> Float32:
    """scikit-learn's laplacian_kernel of two rows: `exp_kernel_cell` of distance_cells.mojo `cityblock_rows`."""
    return exp_kernel_cell(neg_gamma, cityblock_rows[False](x, xo, y, yo, k, x))


# ---------------------------------------------------------------------------------------------- the public dispatcher
@always_inline
def pair_kernel[KIND: Int](
    x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int,
    gamma: Float32, coef0: Float32, degree: Int, degree_f: Float32, whole: Bool, odd: Bool,
) -> Float32:
    """The kernel value of two rows for KIND (a compile-time code: one kernel per kind, never a run-time choice among
    formulas inside a kernel, AGENTS.md part 6). `gamma` and `coef0` are scikit-learn's (the default gamma, 1 /
    n_features, resolved once per call by the caller), `degree` the polynomial's whole degree (PK_POLYNOMIAL),
    `degree_f`, `whole` and `odd` its real degree (PK_POLYNOMIAL_REAL)."""
    comptime if KIND == PK_LINEAR:
        return kernel_dot_rows(x, xo, y, yo, k)
    elif KIND == PK_POLYNOMIAL:
        return poly_epilogue_cell[True](kernel_dot_rows(x, xo, y, yo, k), gamma, coef0, degree)
    elif KIND == PK_POLYNOMIAL_REAL:
        return poly_real_cell(kernel_dot_rows(x, xo, y, yo, k), gamma, coef0, degree_f, whole, odd)
    elif KIND == PK_SIGMOID:
        return tanh_epilogue_cell[True](kernel_dot_rows(x, xo, y, yo, k), gamma, coef0)
    elif KIND == PK_RBF:
        return rbf_rows_cell(x, xo, y, yo, k, -gamma)
    elif KIND == PK_LAPLACIAN:
        return laplacian_rows_cell(x, xo, y, yo, k, -gamma)
    elif KIND == PK_COSINE:
        return cosine_similarity_rows(x, xo, y, yo, k)
    elif KIND == PK_CHI2:
        return km_chi2_cell(x, xo, y, yo, k, -gamma, True)
    else:
        # PK_ADDITIVE_CHI2
        return km_chi2_cell(x, xo, y, yo, k, Float32(0), False)


@always_inline
def pair_kernel_kind(
    kind: Int, x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, gamma: Float32, coef0: Float32, degree: Int
) -> Float32:
    """`pair_kernel` at a kind read at run time (the x_neighbors kernel operations take the kind as a request word;
    PK_POLYNOMIAL_REAL is the public entry's only and never reaches here): the same cells."""
    if kind == PK_LINEAR:
        return pair_kernel[PK_LINEAR](x, xo, y, yo, k, gamma, coef0, degree, Float32(0), False, False)
    elif kind == PK_POLYNOMIAL:
        return pair_kernel[PK_POLYNOMIAL](x, xo, y, yo, k, gamma, coef0, degree, Float32(0), False, False)
    elif kind == PK_SIGMOID:
        return pair_kernel[PK_SIGMOID](x, xo, y, yo, k, gamma, coef0, degree, Float32(0), False, False)
    elif kind == PK_RBF:
        return pair_kernel[PK_RBF](x, xo, y, yo, k, gamma, coef0, degree, Float32(0), False, False)
    elif kind == PK_LAPLACIAN:
        return pair_kernel[PK_LAPLACIAN](x, xo, y, yo, k, gamma, coef0, degree, Float32(0), False, False)
    elif kind == PK_COSINE:
        return pair_kernel[PK_COSINE](x, xo, y, yo, k, gamma, coef0, degree, Float32(0), False, False)
    elif kind == PK_CHI2:
        return pair_kernel[PK_CHI2](x, xo, y, yo, k, gamma, coef0, degree, Float32(0), False, False)
    return pair_kernel[PK_ADDITIVE_CHI2](x, xo, y, yo, k, gamma, coef0, degree, Float32(0), False, False)
