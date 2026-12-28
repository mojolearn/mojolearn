# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PCA and TruncatedSVD of a sparse (CSR) X without forming the dense n x d
matrix or the centred matrix (lane sc-sparse-pca-1, 2026-11-28).

The algorithm is the dense randomized drivers' (x_decomp/pca_randomized.mojo
`pca_randomized_fit_run`, x_decomp/tsvd_owner.mojo `tsvd_randomized_fit_run`:
scikit-learn's `randomized_svd`, Halko et al.: a Philox Gaussian sketch of
n_components + n_oversamples columns, n_iter power iterations each
re-orthonormalized, the exact small SVD of the projected matrix, svd_flip)
through THE SAME BODY (`randomized_core_body`, SPARSE True), its three
products taken on the CSR:

  C q   = X q - 1 (mean q)          (row-parallel CSR product)
  C^T q = X^T q - mean^T (1^T q)    (the same product on the CSC form,
                                    built once per fit)

with C = X - 1 mean for PCA and C = X for TruncatedSVD. The column means
and the centred column sums of squares (the explained-variance totals) come
from one pass over the CSC form. Then each driver finishes exactly as its
dense twin: the same sign rule, variances, ratios and noise variance.

IDENTICAL: the products and moments are the fixed folds of
x_decomp/csr_cells.mojo (each output one thread's fold over its row's
entries in storage order, FOLD_BLOCK blocks), the sketch is the Philox
stream of the dense drivers (stream 30, kind 1, the seed mod 2^32), every
other step is a kit step the dense drivers take. The host column runs the
same cells, so the same words on every vendor and on the host. The sparse
and the dense paths are different algorithms in their fold order: their
results agree to a tolerance, not bit for bit
(x_decomp/checks/csr_pca_check.mojo).

The values' finite test is the upload's own (`device_tested`) on a GPU
binding and the parallel host scan on the host binding: a NaN or an
infinity anywhere in the stored values refuses the fit before any work."""
from std.memory import unsafe_memcpy
from core.host_finite_scan import host_finite_status
from x_decomp.pca_oracle import host_eig_and_truncate
from x_decomp.tsvd_native_api import TSVDFitRequest, TSVDFitResult
from core.tsvd_csr_api import (
    TSVD_CSR_CENTER, TSVD_CSR_COV, TSVD_CSR_IDX, TSVD_CSR_MEAN, TSVD_CSR_NNZ, TSVD_CSR_NOISE, TSVD_CSR_PROJECT,
    TSVD_CSR_PROJECTION, TSVD_CSR_PTR, TSVD_CSR_VAL,
)
from x_decomp.cells import F32Ptr
from x_decomp.descriptor_schema import RSVD_NORMALIZER_AUTO
from x_decomp.exec_trait import Exec
from x_decomp.pca_randomized import CsrOperand, RDev, RKit, csr_apply, randomized_core_body

# x_decomp/cells.mojo op codes (`_OP` in _expansion_decomp.py), as the dense drivers name them
comptime _OP_SUB = 1
comptime _OP_MUL = 2
comptime _OP_DIV = 3
comptime _OP_SQ = 8
comptime _OP_SCALE = 14
comptime _OP_SQDIFF = 21


def _csr_open[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], ptr: Int, idx: Int, val: Int, rows: Int, nnz: Int, test: Bool
) raises -> Tuple[Int, Int, Int, Int32]:
    """The CSR's three arrays as kit matrices (the caller's words, read in
    place, never written) and, with `test`, the values' finite status word."""
    var p = kit.add(ptr, -1, rows + 1, 1)
    var ix = kit.add(idx, -1, nnz, 1)
    var v = kit.add(val, -1, nnz, 1)
    var flagged = Int32(0)
    if test:
        comptime if RES:
            flagged = kit.device_tested(v)
        else:
            if nnz > 0:
                flagged = host_finite_status(val, nnz)
    return (p, ix, v, flagged)


def _csr_project[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], op: CsrOperand, components: Int, rows: Int, count: Int, dst: Int
) raises:
    """dst (rows x count) = C W^T for the kit's components W (count x d):
    X W^T - 1 (mean W^T), never the centred matrix."""
    var wt = kit.transpose(components)
    var z = csr_apply(kit, op, wt, False)
    kit.copy_out(z, F32Ptr(unsafe_from_address=dst), rows * count)


def csr_randomized_fit_run[E: Exec, D: RDev, RES: Bool](
    ptr: Int, idx: Int, val: Int, rows: Int, cols: Int, nnz: Int, center: Bool,
    components_out: F32Ptr, mean_out: Int, variance_out: F32Ptr, ratio_out: F32Ptr, singular_out: F32Ptr,
    projection_out: Int, components: Int, oversamples: Int, iterations: Int, auto_iterations: Bool, seed: Int,
    finite_word: Int, normalizer: Int = RSVD_NORMALIZER_AUTO,
) raises -> Float64:
    """The randomized fit of the rows x cols CSR (ptr / idx / val, nnz
    entries). `center` True: PCA (`pca_randomized_fit_run`'s five arrays,
    the column means at `mean_out`, the noise variance returned); False:
    TruncatedSVD (`tsvd_randomized_fit_run`'s four arrays). A nonzero
    `projection_out` receives the fitted projection (rows x components:
    C components^T). `finite_word` (nonzero): the host address of the
    values' finite status word; a flagged X stops the fit, nothing written."""
    if rows < 2 or cols < 2:
        raise Error("randomized PCA needs at least two rows and two features")
    if center:
        if components < 1 or components >= min(rows, cols):
            raise Error("svd_solver='randomized' needs n_components < min(n_samples, n_features)")
        if mean_out == 0:
            raise Error("x_decomp: the sparse PCA fit needs its mean output")
    elif components < 1 or components > min(rows, cols):
        raise Error("n_components must be in [1, min(n_samples, n_features)]")
    if oversamples < 0:
        raise Error("n_oversamples must be nonnegative")
    var power = iterations
    if auto_iterations:
        # scikit-learn's `randomized_svd` default, by the problem's size ratio (not a dimension threshold)
        power = 7 if Float64(components) < 0.1 * Float64(min(rows, cols)) else 4
    var kit = RKit[E, D, RES]()
    try:
        var opened = _csr_open(kit, ptr, idx, val, rows, nnz, finite_word != 0)
        if finite_word != 0:
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] = opened[3]
            if opened[3] != 0:
                kit.close()
                return 0.0
        var p = opened[0]
        var ix = opened[1]
        var v = opened[2]
        # one pass over the CSC form: the column sums (then the means) and the centred sums of squares
        var csc = kit.csr_transpose(p, ix, v, rows, cols)
        var sums = kit.csr_segment_sums(csc[0], csc[2], cols)
        var mean = kit.ew(_OP_SCALE, sums, scalar=1.0 / Float64(rows))
        var css = kit.csr_segment_css(csc[0], csc[2], mean, cols, rows)
        var op = CsrOperand(rows, cols, p, ix, v, csc[0], csc[1], csc[2], mean if center else -1)
        var noise_value = Float64(0)
        if center:
            # `pca_randomized_fit_run`'s steps from here, the total of the centred squares from the moments
            var total = kit.total_matrix(css)
            total = kit.ew(_OP_SCALE, total, scalar=1.0 / Float64(rows - 1))
            var decomposed = randomized_core_body[E, D, RES, True](kit, -1, op, components, oversamples, power,
                                                                   seed, rows < cols, normalizer)
            var u = decomposed[0]
            var s = decomposed[1]
            var vt = decomposed[2]
            var signs = kit.absmax_signs(vt, False)
            vt = kit.ew(_OP_MUL, vt, signs)
            var signst = kit.transpose(signs)
            u = kit.ew(_OP_MUL, u, signst)
            var squared = kit.ew(_OP_SQ, s)
            var variance = kit.ew(_OP_SCALE, squared, scalar=1.0 / Float64(rows - 1))
            var ratio = kit.ew(_OP_DIV, variance, total)
            var explained = kit.total_matrix(variance)
            var noise = kit.ew(_OP_SUB, total, explained)
            noise = kit.ew(_OP_SCALE, noise, scalar=1.0 / Float64(min(rows, cols) - components))
            kit.copy_out(vt, components_out, components * cols)
            kit.copy_out(mean, F32Ptr(unsafe_from_address=mean_out), cols)
            kit.copy_out(s, singular_out, components)
            kit.copy_out(variance, variance_out, components)
            kit.copy_out(ratio, ratio_out, components)
            if projection_out != 0:
                _csr_project(kit, op, vt, rows, components, projection_out)
            noise_value = kit.word(noise)
        else:
            # `tsvd_randomized_fit_run`'s steps from here: full = total(column variances, ddof 0)
            var data_variance = kit.ew(_OP_SCALE, css, scalar=1.0 / Float64(rows))
            var full_value = kit.total(data_variance)
            var decomposed = randomized_core_body[E, D, RES, True](kit, -1, op, components, oversamples, power,
                                                                   seed, rows < cols, normalizer)
            var u = decomposed[0]
            var s = decomposed[1]
            var vt = decomposed[2]
            var signs = kit.absmax_signs(vt, False)
            vt = kit.ew(_OP_MUL, vt, signs)
            var signst = kit.transpose(signs)
            u = kit.ew(_OP_MUL, u, signst)
            var xt = kit.ew(_OP_MUL, u, s)
            var xt_sums = kit.sum(xt, True)
            var xt_rows = kit.r(xt)
            var xt_mean = kit.ew(_OP_SCALE, xt_sums, scalar=1.0 / Float64(xt_rows))
            var spread = kit.ew(_OP_SQDIFF, xt, xt_mean)
            var spread_sums = kit.sum(spread, True)
            var variance = kit.ew(_OP_SCALE, spread_sums, scalar=1.0 / Float64(rows))
            var full = kit.constant(Float32(full_value))
            var ratio = kit.ew(_OP_DIV, variance, full)
            kit.copy_out(vt, components_out, components * cols)
            kit.copy_out(s, singular_out, components)
            kit.copy_out(variance, variance_out, components)
            kit.copy_out(ratio, ratio_out, components)
            if projection_out != 0:
                _csr_project(kit, op, vt, rows, components, projection_out)
        kit.close()
        return noise_value
    except error:
        kit.close()
        raise error^


def csr_cov_fit_run[E: Exec, D: RDev, RES: Bool](
    ptr: Int, idx: Int, val: Int, rows: Int, cols: Int, nnz: Int, components_out: F32Ptr, mean_out: Int,
    variance_out: F32Ptr, ratio_out: F32Ptr, singular_out: F32Ptr, projection_out: Int, components: Int,
    finite_word: Int,
) raises -> Float64:
    """PCA's EXACT sparse fit (the orchestrator's addition of 2026-11-28): the
    centred covariance C = (X - 1 mean)^T (X - 1 mean) / (n - 1) accumulated
    from centred sums only (audit-9: the centred products of the stored
    pairs, their centred values and counts, the implicit zeros' terms) of
    the CSR and its CSC form (x_decomp/csr_cells.mojo `csr_gram_block_cell`,
    `csr_cov_cell`: fixed row blocks, each Gram entry one fold over its
    block's rows ascending, the blocks added in ascending order), never the
    dense or the centred matrix; then THE dense covariance solver's
    eigen-solve, sign rule and truncation (`eig_and_truncate` on a GPU
    binding through `RDev.cov_eig_into`, `host_eig_and_truncate` on the
    host, the pair the dense covariance arm uses). Writes the dense arm's
    five arrays at `components` (the column means at `mean_out`), the
    projection when `projection_out` is nonzero; returns the noise variance.
    `finite_word`: as `csr_randomized_fit_run`'s."""
    if cols < 1:
        raise Error("Parameter n_cols: number of columns cannot be less than one")
    if rows <= 1:
        raise Error("Parameter n_rows: number of rows cannot be less than two")
    if components <= 0:
        raise Error("Parameter n_components: number of components cannot be less than one")
    if components > cols:
        raise Error("n_components cannot exceed n_cols")
    if mean_out == 0:
        raise Error("x_decomp: the sparse PCA fit needs its mean output")
    var kit = RKit[E, D, RES]()
    try:
        var opened = _csr_open(kit, ptr, idx, val, rows, nnz, finite_word != 0)
        if finite_word != 0:
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] = opened[3]
            if opened[3] != 0:
                kit.close()
                return 0.0
        var p = opened[0]
        var ix = opened[1]
        var v = opened[2]
        var csc = kit.csr_transpose(p, ix, v, rows, cols)
        var sums = kit.csr_segment_sums(csc[0], csc[2], cols)
        var mean = kit.ew(_OP_SCALE, sums, scalar=1.0 / Float64(rows))
        var cov = kit.csr_covariance(csc[0], csc[1], csc[2], p, ix, v, mean, rows, cols)
        var noise: Float64
        comptime if RES:
            noise = D.cov_eig_into(kit.device(cov), cols, components, rows - 1, components_out, variance_out,
                                   ratio_out, singular_out)
        else:
            var words = List[Float32](length=cols * cols, fill=Float32(0))
            unsafe_memcpy(dest=F32Ptr(unsafe_from_address=Int(words.unsafe_ptr())), src=kit.ptr(cov), count=cols * cols)
            var result = host_eig_and_truncate(words, cols, components, rows - 1)
            for i in range(components * cols):  # driver-loop: over the fitted components' host words (the publish)
                components_out.unsafe_store(i, Float32(result.components[i]))
            for i in range(components):  # driver-loop: over the fitted components (the publish)
                variance_out.unsafe_store(i, Float32(result.explained_var[i]))
                ratio_out.unsafe_store(i, Float32(result.explained_var_ratio[i]))
                singular_out.unsafe_store(i, Float32(result.singular_vals[i]))
            noise = result.noise_var
        kit.copy_out(mean, F32Ptr(unsafe_from_address=mean_out), cols)
        if projection_out != 0:
            var op = CsrOperand(rows, cols, p, ix, v, csc[0], csc[1], csc[2], mean)
            var w = kit.add(Int(components_out), -1, components, cols)
            _csr_project(kit, op, w, rows, components, projection_out)
        kit.close()
        return noise
    except error:
        kit.close()
        raise error^


def csr_project_run[E: Exec, D: RDev, RES: Bool](
    ptr: Int, idx: Int, val: Int, rows: Int, cols: Int, nnz: Int, components_in: Int, mean_in: Int, dst: Int,
    count: Int, finite_word: Int,
) raises:
    """`transform` of the rows x cols CSR: dst (rows x count) = X W^T, minus
    1 (mean W^T) when `mean_in` is nonzero (PCA), W the fitted components
    (count x cols) at `components_in`. `finite_word`: as the fit's."""
    if rows < 1 or cols < 1 or count < 1:
        raise Error("x_decomp: the sparse projection needs positive rows, features and components")
    if components_in == 0 or dst == 0:
        raise Error("x_decomp: null float32 buffer address")
    var kit = RKit[E, D, RES]()
    try:
        var opened = _csr_open(kit, ptr, idx, val, rows, nnz, finite_word != 0)
        if finite_word != 0:
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] = opened[3]
            if opened[3] != 0:
                kit.close()
                return
        var w = kit.add(components_in, -1, count, cols)
        var mean = kit.add(mean_in, -1, 1, cols) if mean_in != 0 else -1
        var op = CsrOperand(rows, cols, opened[0], opened[1], opened[2], -1, -1, -1, mean)
        _csr_project(kit, op, w, rows, count, dst)
        kit.close()
    except error:
        kit.close()
        raise error^


def tsvd_csr_fit[E: Exec, D: RDev, RES: Bool](r: TSVDFitRequest) raises -> TSVDFitResult:
    """The two CSR routes of the TruncatedSVD ABI (core/tsvd_native_api.mojo
    TSVD_CSR_FIT, TSVD_CSR_PROJECT): `r.source` is the CSR block."""
    if r.source == 0:
        raise Error("x_decomp: missing CSR block")
    if r.rows < 0 or r.rows > 2147483647 or r.features < 0 or r.features > 2147483647 or r.count < 0:
        raise Error("x_decomp: dimension out of range")
    var block = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=r.source)
    var ptr = block[unsafe_offset=TSVD_CSR_PTR]
    var idx = block[unsafe_offset=TSVD_CSR_IDX]
    var val = block[unsafe_offset=TSVD_CSR_VAL]
    var nnz = block[unsafe_offset=TSVD_CSR_NNZ]
    var center = block[unsafe_offset=TSVD_CSR_CENTER] != 0
    var mean = block[unsafe_offset=TSVD_CSR_MEAN]
    var projection = block[unsafe_offset=TSVD_CSR_PROJECTION]
    var noise_out = block[unsafe_offset=TSVD_CSR_NOISE]
    if ptr == 0 or idx == 0 or val == 0:
        raise Error("x_decomp: null CSR buffer address")
    if nnz < 0 or nnz > 2147483647:
        raise Error("x_decomp: the CSR entry count is out of range")
    var word = List[Int32](length=1, fill=0)
    var word_address = Int(word.unsafe_ptr()) if r.test_finite else 0
    if r.route == TSVD_CSR_PROJECT:
        csr_project_run[E, D, RES](ptr, idx, val, r.rows, r.features, nnz, r.components, mean, projection,
                                   r.count, word_address)
        return TSVDFitResult(Int(word[0]), 0)
    if r.components == 0 or r.singular == 0 or r.variance == 0 or r.ratio == 0:
        raise Error("x_decomp: null float32 buffer address")
    if r.route == TSVD_CSR_COV:
        var exact = csr_cov_fit_run[E, D, RES](ptr, idx, val, r.rows, r.features, nnz,
            F32Ptr(unsafe_from_address=r.components), mean, F32Ptr(unsafe_from_address=r.variance),
            F32Ptr(unsafe_from_address=r.ratio), F32Ptr(unsafe_from_address=r.singular), projection, r.count,
            word_address)
        if noise_out != 0:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=noise_out)[] = exact
        return TSVDFitResult(Int(word[0]), 0)
    var noise = csr_randomized_fit_run[E, D, RES](ptr, idx, val, r.rows, r.features, nnz, center,
        F32Ptr(unsafe_from_address=r.components), mean, F32Ptr(unsafe_from_address=r.variance),
        F32Ptr(unsafe_from_address=r.ratio), F32Ptr(unsafe_from_address=r.singular), projection, r.count,
        r.oversamples, r.iterations, r.auto_iterations, r.seed, word_address, r.normalizer)
    if noise_out != 0:
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=noise_out)[] = noise
    return TSVDFitResult(Int(word[0]), 0)
