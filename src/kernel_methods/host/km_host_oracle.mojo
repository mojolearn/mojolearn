# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""KernelRidge, Nystroem and RBFSampler on the HOST: the one-shot entries of
`kernel_methods/estimator.mojo` restated without a device (CPU training for
the workstream D estimators, 2026-09-15).

WHAT THIS IS. `kernel_ridge_fit_host`, `nystroem_fit_host`,
`rbf_sampler_fit_host` and their predict and transform run their arithmetic
in device kernels. This file is a SECOND spelling of the driver, in the
driver's order, with no `DeviceContext`, no trace and no launch geometry, so
the kernel_methods CPU host binding serves the three estimators on a
CPU-only install. Every stage names the device line it mirrors:

    the kernel matrix       kernel_methods/checks/kernel_matrix.mojo::
                            km_kernel_matrix at LINEAR and RBF (plus polynomial,
                            sigmoid and ascending L1 Laplacian epilogues): the squared row
                            norms (svm row_norm_l2sq_kernel, an ascending
                            ftz(identical_mul_add(v, v, acc)) chain), the
                            product at OP_NT through the gemm profile's
                            normative answer, then svm
                            rbf_kernel_expanded_kernel's epilogue in its
                            association
    the ridge               kernel_ridge.mojo::add_ridge_diag_kernel,
                            ftz(ftz(K_ii) + alpha)
    potrf and potrs         cholesky/host/chol_oracle.mojo::
                            chol_host_factor_lower and chol_host_solve (the
                            gp host binding's factorization, without the
                            door's validation), at jitter +0.0, which
                            is DEVIATION 1660's state: the ridge is already in
                            the matrix
    the KRR prediction      identical_gemm_into at OP_NN, `K(X, X_fit) . dual`
    the basis rows          random_features.mojo::km_basis_indices, CALLED
                            (a host pass on the device path too)
    the Jacobi              decomposition/host/pca_oracle.mojo::
                            host_jacobi_eigh at JACOBI_SWEEPS and JACOBI_TOL,
                            the PCA host lane's replay of jacobi_eigh_kernel
    the sign flip           pca_oracle.mojo::host_sign_flip (sign_flip_kernel)
    the order and the clip  estimator.mojo::_eigen_order_f32,
                            _singular_value_f32 and _eigen_clip_f32, restated
    U / sqrt(S)             estimator.mojo::scale_columns_kernel,
                            identical_div per cell
    the normalization       identical_gemm_into at OP_NT with the column
                            signed Q when an eigenvalue is negative
    the Nystroem embedding  the cross kernel, then OP_NT against the
                            normalization (DEVIATION 1674's transpose)
    the random features     random_features.mojo::km_random_weights_host and
                            km_random_offsets_host: the SAME scalar functions
                            random_weights_kernel and random_offsets_kernel
                            call per cell, so the draws are integer arithmetic
                            into one pinned transform on both sides
    the RBF feature map     identical_gemm_into at OP_NN, then
                            feature_map_epilogue_kernel's add, cos, multiply

WHAT IS REFUSED, BY NAME, AS ON THE DEVICE: non-finite or mis-shaped inputs,
a non-positive gamma where the kernel reads one, a NaN or negative alpha, an
unconverged Jacobi, n_components above n_samples or above KM_MAX_BASIS_POOL
rows, and a non-positive gamma or n_components for the sampler. Polynomial
degree is passed through and bounded to the same 0..32 interval as the device.
"""

from std.memory import bitcast
from std.sys.compile import is_defined

from core.host_parallel import host_parallelize
from kernel_methods.epilogue_cells import (
    krr_inverse_value, krr_penalty_groups, krr_target_singular, krr_weight_cell, rbf_proj_chain, rbf_feature_cell,
)
# the one pairwise kernel body (lane w530-t4): every kernel cell and epilogue of the host column
from kernel_methods.kernel_cells import (
    km_chi2_cell, km_dot_cell, exp_kernel_cell, laplacian_rows_cell, poly_epilogue_cell, tanh_epilogue_cell,
)
from neighbors.impl.distance.detail.distance_cells import cosine_similarity_rows, cosine_similarity_roots

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.numerics import (
    ftz,
    identical_cos,
    identical_div,
    identical_exp,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
    identical_tanh,
)
from core.host_predict_threads import (
    host_list_ptr,
    host_predict_chunk,
    host_predict_task_count_work,
)
from cholesky.host.chol_oracle import chol_host_factor_lower, chol_host_solve
from x_decomp.pca_oracle import (
    JACOBI_SWEEPS,
    JACOBI_TOL,
    host_jacobi_eigh,
    host_sign_flip,
)
from gemm.host.identical_gemm import OP_NN, OP_NT, OP_TN, gemm_oracle
from x_decomp.rr import RR_EIGH_SWEEPS, host_eigh_rr
from x_decomp.eigh_scale import host_es_scale, host_es_unscale_diag
from gemm.host_gemm_simd import host_gemm_identical
from kernel_methods.checks.random_features import (
    km_basis_indices,
    km_feature_scale,
    km_random_offsets_host,
    km_random_weights_host,
    km_weight_sigma,
)

#: `KM_KERNEL_*` (`kernel_methods/checks/kernel_matrix.mojo`), which are
#: svm's `KERNEL_*` codes plus the lane's laplacian at 5.
comptime KMH_KERNEL_LINEAR = 0
comptime KMH_KERNEL_POLYNOMIAL = 1
comptime KMH_KERNEL_RBF = 2
comptime KMH_KERNEL_SIGMOID = 3
comptime KMH_KERNEL_PRECOMPUTED = 4
comptime KMH_KERNEL_LAPLACIAN = 5
comptime KMH_KERNEL_COSINE = 6
comptime KMH_KERNEL_CHI2 = 7
comptime KMH_KERNEL_ADDITIVE_CHI2 = 8
# Same bound as impl/distance/kernel_matrices.mojo, without importing GPU code.
comptime KMH_MAX_DEGREE = 32


def kmh_kernel_name(kernel: Int) -> String:
    """`km_kernel_name`."""
    if kernel == KMH_KERNEL_LINEAR:
        return String("linear")
    if kernel == KMH_KERNEL_POLYNOMIAL:
        return String("polynomial")
    if kernel == KMH_KERNEL_RBF:
        return String("rbf")
    if kernel == KMH_KERNEL_SIGMOID:
        return String("sigmoid")
    if kernel == KMH_KERNEL_PRECOMPUTED:
        return String("precomputed")
    if kernel == KMH_KERNEL_LAPLACIAN:
        return String("laplacian")
    if kernel == KMH_KERNEL_COSINE:
        return String("cosine")
    if kernel == KMH_KERNEL_CHI2:
        return String("chi2")
    if kernel == KMH_KERNEL_ADDITIVE_CHI2:
        return String("additive_chi2")
    return String("unknown")


def kmh_validate_matrix(
    values: List[Float32], n_rows: Int, n_cols: Int, what: String
) raises:
    """`km_validate_matrix`: shape and finiteness, by name, with the
    offending flat index (DEVIATION 1686)."""
    if n_rows <= 0 or n_cols <= 0:
        raise Error(
            what
            + ": need positive dimensions, got "
            + String(n_rows)
            + " x "
            + String(n_cols)
        )
    if len(values) != n_rows * n_cols:
        raise Error(
            what
            + " holds "
            + String(len(values))
            + " floats, "
            + String(n_rows)
            + " x "
            + String(n_cols)
            + " needs "
            + String(n_rows * n_cols)
        )
    for i in range(len(values)):
        var v = values[i]
        if v != v:
            raise Error(
                what + ": NaN at flat index " + String(i)
                + "; remove or impute it first"
            )
        if v > Float32(3.4028234663852886e38) or v < Float32(
            -3.4028234663852886e38
        ):
            raise Error(
                what + ": infinity at flat index " + String(i)
                + "; remove or impute it first"
            )


def kmh_validate_kernel(
    kernel: Int, degree: Int, gamma: Float64, coef0: Float64, what: String
) raises:
    """The device's five kernel kinds and polynomial degree contract."""
    if kernel == KMH_KERNEL_PRECOMPUTED:
        raise Error(what + ": kernel='precomputed' is not accepted here; pass X and a"
                    + " kernel name")
    if kernel < 0 or kernel > KMH_KERNEL_ADDITIVE_CHI2:
        raise Error(what + ": unknown kernel value " + String(kernel))
    if kernel == KMH_KERNEL_POLYNOMIAL:
        if degree < 0 or degree > KMH_MAX_DEGREE:
            raise Error(what + ": polynomial degree must be between 0 and " + String(KMH_MAX_DEGREE))
    if gamma != gamma:
        raise Error(what + ": gamma is NaN")
    if coef0 != coef0:
        raise Error(what + ": coef0 is NaN")
    if kernel != KMH_KERNEL_LINEAR and kernel != KMH_KERNEL_COSINE and kernel != KMH_KERNEL_ADDITIVE_CHI2 and not (gamma > 0.0):
        raise Error(
            what
            + ": the " + kmh_kernel_name(kernel) + " kernel needs a POSITIVE gamma; got a value that is"
            " not greater than zero"
        )


# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, no A/B recorded beside the defaults) deleted 2026-11-15 by lane/expdel2-19-kernel (non-owner; owner expdel2-37-series) in this file; code recoverable at d55d80a7d4.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-19-kernel.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_KM_RBF_CELL_D16 (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 0e42489093.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KM_RBF_CELL_D16.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_KM_RBF_CELL (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 0ade8f67d9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KM_RBF_CELL.patch; record in docs/TOMBSTONES.md.

#: fix-kg1-kernel (audit B11): the host column of
#: `kernel_methods/checks/kernel_matrix.mojo::KM_IDN_DOT_CELL` (ON by
#: default), the same gate and the same feature bound.
# TOMBSTONE: MOJOLEARN_IDN_KM_DOT_CELL_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 16e283c44f.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KM_DOT_CELL_OFF.patch; record in docs/TOMBSTONES.md.
comptime KMH_DOT_CELL = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
# TOMBSTONE: MOJOLEARN_IDN_KM_DOT_CELL_D16 (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at b1d14459cf.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KM_DOT_CELL_D16.patch; record in docs/TOMBSTONES.md.
comptime KMH_DOT_CELL_MAX_D = 64


def kmh_row_norms(x: List[Float32], n_rows: Int, k: Int) -> List[Float32]:
    """`svm row_norm_l2sq_kernel`: one ascending chain per row, the rows across the host's cores."""
    var norms = List[Float32](length=n_rows, fill=Float32(0.0))
    var dst = host_list_ptr(norms)

    def _norm(i: Int) {imm x, imm dst, imm k}:
        var acc = Float32(0.0)
        for c in range(k):
            var v = ftz(x[i * k + c])
            acc = ftz(identical_mul_add(v, v, acc))
        dst.unsafe_store(i, ftz(acc))

    host_parallelize(_norm, n_rows, 2 * n_rows * k)
    return norms^


#: The host column of kernel_methods/checks/kernel_matrix.mojo KM_COSINE_CELL (audit w530-t4a; ON by default, the
#: one pairwise kernel body's cosine similarity): `-D MOJOLEARN_KM_COSINE_CELL_OFF` takes the replaced route on this
#: column as the device takes it (`_kmh_cosine_rows` on both operands, then the pinned GEMM), the owed A/B's B arm.
comptime KMH_COSINE_CELL = not is_defined["MOJOLEARN_KM_COSINE_CELL_OFF"]()


def _kmh_cosine_rows(x: List[Float32], rows: Int, k: Int) -> List[Float32]:
    """`cosine_rows_kernel` (KMH_COSINE_CELL's B arm): each row over its l2 norm, a zero row as is."""
    var norms = kmh_row_norms(x, rows, k)
    var out = List[Float32](capacity=rows * k)
    for r in range(rows):
        var q = ftz(norms[r])
        for c in range(k):
            var v = ftz(x[r * k + c])
            if q == Float32(0.0):
                out.append(v)
            else:
                out.append(ftz(identical_div(v, ftz(identical_sqrt(q)))))
    return out^


def kmh_kernel_matrix(
    kernel: Int,
    degree: Int,
    gamma: Float64,
    coef0: Float64,
    a: List[Float32],
    b: List[Float32],
    m: Int,
    n: Int,
    k: Int,
) raises -> List[Float32]:
    """Replay the five device kernels, preserving each cell's operation order.

    Polynomial/tanh mirror impl/distance/kernel_matrices.mojo; Laplacian
    mirrors the ascending L1 chain and checks/kernel_matrix.mojo epilogue.
    """
    kmh_validate_kernel(kernel, degree, gamma, coef0, "kernel matrix")
    if kernel == KMH_KERNEL_LAPLACIAN:
        var out = List[Float32](length=m * n, fill=Float32(0.0))
        var op = host_list_ptr(out)
        var lap = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a.unsafe_ptr()))
        var lbp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
        var gain = Float32(-gamma)
        var tasks = host_predict_task_count_work(m, m * n * (2 * k + 32))
        var chunk = host_predict_chunk(m, tasks)

        def _rows(task: Int) {imm lap, imm lbp, imm m, imm n, imm k, imm gain, imm chunk, imm op}:
            var lo = task * chunk
            var hi = min(lo + chunk, m)
            for i in range(lo, hi):
                for j in range(n):
                    # the device cell's body (`laplacian_rows_cell`, lane w530-t4; the same statements)
                    op.unsafe_store(i * n + j, laplacian_rows_cell(lap, i * k, lbp, j * k, k, gain))

        if tasks == 1:
            _rows(0)
        else:
            host_parallelize(_rows, tasks)
        _ = len(a)  # `lap` / `lbp` read them through the tasks
        _ = len(b)
        return out^
    if kernel == KMH_KERNEL_CHI2 or kernel == KMH_KERNEL_ADDITIVE_CHI2:
        # the device chi2 kernel's body (`km_chi2_cell`), rows across the host's cores
        var out = List[Float32](length=m * n, fill=Float32(0.0))
        var op = host_list_ptr(out)
        var ap = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a.unsafe_ptr()))
        var bp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
        var gain = Float32(-gamma)
        var exp_it = kernel == KMH_KERNEL_CHI2
        var tasks = host_predict_task_count_work(m, m * n * (2 * k + 32))
        var chunk = host_predict_chunk(m, tasks)

        def _chi2_rows(task: Int) {imm ap, imm bp, imm m, imm n, imm k, imm gain, imm exp_it, imm chunk, imm op}:
            var lo = task * chunk
            var hi = min(lo + chunk, m)
            for i in range(lo, hi):
                for j in range(n):
                    op.unsafe_store(i * n + j, km_chi2_cell(ap, i * k, bp, j * k, k, gain, exp_it))

        if tasks == 1:
            _chi2_rows(0)
        else:
            host_parallelize(_chi2_rows, tasks)
        _ = len(a)  # `ap` / `bp` read them through the tasks
        _ = len(b)
        return out^
    if kernel == KMH_KERNEL_COSINE:
        # the device route (kernel_matrix.mojo, lane w530-t4): in IDENTICAL at k <= KMH_DOT_CELL_MAX_D the body's
        # cosine similarity cell by cell (`cosine_similarity_rows`), otherwise the pinned GEMM of the raw rows and
        # the body's similarity over the root row norms, taken once per row (`cosine_similarity_roots`; audit
        # w530-t4a). KMH_COSINE_CELL off: the replaced route, normalize then the pinned GEMM (the owed A/B's B arm).
        comptime if not KMH_COSINE_CELL:
            return gemm_oracle(_kmh_cosine_rows(a, m, k), _kmh_cosine_rows(b, n, k), OP_NT, m, n, k)
        comptime if KMH_DOT_CELL:
            if k <= KMH_DOT_CELL_MAX_D:
                var outc = List[Float32](length=m * n, fill=Float32(0.0))
                var opc = host_list_ptr(outc)
                var apc = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a.unsafe_ptr()))
                var bpc = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))
                var tasks_c = host_predict_task_count_work(m, 4 * m * n * k)
                var chunk_c = host_predict_chunk(m, tasks_c)

                def _cos_rows(task: Int) {imm apc, imm bpc, imm m, imm n, imm k, imm chunk_c, imm opc}:
                    var lo = task * chunk_c
                    var hi = min(lo + chunk_c, m)
                    for i in range(lo, hi):
                        for j in range(n):
                            opc.unsafe_store(i * n + j, cosine_similarity_rows(apc, i * k, bpc, j * k, k))

                if tasks_c == 1:
                    _cos_rows(0)
                else:
                    host_parallelize(_cos_rows, tasks_c)
                _ = len(a)  # `apc` / `bpc` read them through the tasks
                _ = len(b)
                return outc^
        var cdot = host_gemm_identical(a, b, OP_NT, m, n, k)
        var cna = kmh_row_norms(a, m, k)
        var cnb = kmh_row_norms(b, n, k)
        var ocp = host_list_ptr(cdot)
        var nap = host_list_ptr(cna)
        var nbp = host_list_ptr(cnb)

        def _cos_roots(t: Int) {imm nap, imm nbp, imm m}:
            # `cosine_roots_kernel`: each squared row norm replaced by its root, once per row
            if t < m:
                nap.unsafe_store(t, ftz(identical_sqrt(nap.unsafe_load(t))))
            else:
                nbp.unsafe_store(t - m, ftz(identical_sqrt(nbp.unsafe_load(t - m))))

        host_parallelize(_cos_roots, m + n, m + n)

        def _cos_epilogue(i: Int) {imm ocp, imm nap, imm nbp, imm n}:
            # `cosine_epilogue_kernel`'s cells of row i
            for j in range(n):
                ocp.unsafe_store(i * n + j, cosine_similarity_roots(ocp.unsafe_load(i * n + j), nap.unsafe_load(i),
                                                                    nbp.unsafe_load(j)))

        host_parallelize(_cos_epilogue, m, 8 * m * n)
        _ = len(cna)  # `nap` / `nbp` read them through the tasks
        _ = len(cnb)
        return cdot^
    comptime if KMH_DOT_CELL:
        if (
            kernel == KMH_KERNEL_POLYNOMIAL or kernel == KMH_KERNEL_SIGMOID
        ) and k <= KMH_DOT_CELL_MAX_D:
            # the device dot-cell kernel's body (`km_dot_cell`), cell by cell
            var outd = List[Float32](length=m * n, fill=Float32(0.0))
            var opd = host_list_ptr(outd)
            var gain_d = Float32(gamma)
            var offset_d = Float32(coef0)
            var poly_d = kernel == KMH_KERNEL_POLYNOMIAL
            var tasks_d = host_predict_task_count_work(m, 2 * m * n * (k + 16))
            var chunk_d = host_predict_chunk(m, tasks_d)

            var apd = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a.unsafe_ptr()))
            var bpd = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))

            def _dot_rows(task: Int) {imm apd, imm bpd, imm m, imm n, imm k, imm gain_d, imm offset_d, imm degree, imm poly_d, imm chunk_d, imm opd}:
                var lo = task * chunk_d
                var hi = min(lo + chunk_d, m)
                for i in range(lo, hi):
                    for j in range(n):
                        opd.unsafe_store(i * n + j, km_dot_cell(apd, i * k, bpd, j * k, k, gain_d, offset_d, degree, poly_d))

            if tasks_d == 1:
                _dot_rows(0)
            else:
                host_parallelize(_dot_rows, tasks_d)
            return outd^
    var dot = host_gemm_identical(a, b, OP_NT, m, n, k)
    if kernel == KMH_KERNEL_LINEAR:
        return dot^
    if kernel == KMH_KERNEL_RBF:
        var na = kmh_row_norms(a, m, k)
        var nb = kmh_row_norms(b, n, k)
        var neg_gain = -Float32(gamma)
        var rdp = host_list_ptr(dot)
        var nap = host_list_ptr(na)
        var nbp = host_list_ptr(nb)

        def _rbf_rows(i: Int) {imm rdp, imm nap, imm nbp, imm n, imm neg_gain}:
            # rows across the host's cores (audit w530-t4a; the cells are independent)
            for j in range(n):
                var t = i * n + j
                # svm rbf_kernel_expanded_kernel's expanded squared distance, then the one pairwise kernel body's
                # epilogue (lane w530-t4; the same statements)
                var s = ftz(
                    ftz(ftz(nap.unsafe_load(i)) + ftz(nbp.unsafe_load(j))) - ftz(Float32(2.0) * ftz(rdp.unsafe_load(t)))
                )
                rdp.unsafe_store(t, exp_kernel_cell[False](neg_gain, s))

        host_parallelize(_rbf_rows, m, 32 * m * n)  # (an exponential a cell, counted as the laplacian's above)
        _ = len(na)  # `nap` / `nbp` read them through the tasks
        _ = len(nb)
        return dot^
    var gain = Float32(gamma)
    var offset = Float32(coef0)
    var sigmoid = kernel == KMH_KERNEL_SIGMOID
    var edp = host_list_ptr(dot)

    def _epilogue_rows(i: Int) {imm edp, imm n, imm gain, imm offset, imm degree, imm sigmoid}:
        # the device epilogue kernels' bodies (lane w530-t4; the same statements), rows across the host's cores
        for j in range(n):
            var t = i * n + j
            if sigmoid:
                edp.unsafe_store(t, tanh_epilogue_cell(edp.unsafe_load(t), gain, offset))
            else:
                edp.unsafe_store(t, poly_epilogue_cell(edp.unsafe_load(t), gain, offset, degree))

    host_parallelize(_epilogue_rows, m, m * n * (32 if sigmoid else 4 + 2 * degree))
    return dot^


# ===========================================================================
# KernelRidge
# ===========================================================================


def _kmh_eigh(mut raw: List[Float32], mut vecs: List[Float32], q: Int, who: String) raises -> Int:
    """`estimator.mojo::_nystroem_device_eigh`: the eigendecomposition of the q x q `raw`, whose diagonal becomes the
    eigenvalues; `vecs` the sign-flipped eigenvectors, vector c in COLUMN c. Returns the sweeps. `who`: the refusal's
    first words."""
    # the device's power-of-two range scale (x_decomp/eigh_scale.mojo),
    # the diagonal unscaled after the solve
    var fac = host_es_scale(raw, q)
    var sweeps = 0
    comptime if KMH_NYS_RR:
        # `_nystroem_rr_eigh_idn`: the round-robin rounds, test and budget
        vecs = List[Float32](length=q * q, fill=Float32(0.0))
        var rr = host_eigh_rr(raw, vecs, q, RR_EIGH_SWEEPS, Float32(JACOBI_TOL))
        if not rr[0]:
            raise Error(
                who + ": the device Jacobi did not converge in "
                + String(RR_EIGH_SWEEPS)
                + " sweeps at n_components = "
                + String(q)
            )
        host_sign_flip(vecs, q)
        sweeps = rr[1]
    else:
        var jac = host_jacobi_eigh(raw, q, JACOBI_SWEEPS, Float32(JACOBI_TOL))
        vecs = jac.vectors.copy()
        host_sign_flip(vecs, q)
        if not jac.converged:
            raise Error(
                who + ": the device Jacobi did not converge in "
                + String(JACOBI_SWEEPS)
                + " sweeps at n_components = "
                + String(q)
                + "; ||offdiag(A)||_F / ||A||_F is still "
                + String(jac.rel)
                + " against a tolerance of "
                + String(JACOBI_TOL)
            )
        sweeps = jac.executed
    host_es_unscale_diag(raw, q, fac)
    return sweeps


def _kmh_least_squares(k: List[Float32], y: List[Float32], n: Int, t: Int) raises -> List[Float32]:
    """`estimator.mojo::_krr_least_squares`: Q diag(1 / lambda) Q^T y of the ridged matrix `k`, the eigenvalues that are
    0 beside the largest left out (`krr_inverse_value`)."""
    var a = k.copy()
    var q = List[Float32]()
    _ = _kmh_eigh(a, q, n, String("KernelRidge: the least-squares solution of a singular kernel matrix"))
    var top = Float32(0.0)
    for c in range(n):
        top = max(top, _kmh_singular_value(a[c * n + c]))
    var inverse = List[Float32](capacity=n)
    for c in range(n):
        inverse.append(krr_inverse_value(a[c * n + c], top, n))
    var part = kmh_scale_rows(host_gemm_identical(q, y, OP_TN, n, t, n), inverse, n, t)
    return host_gemm_identical(q, part, OP_NN, n, t, n)


def _kmh_solve_each(
    var k: List[Float32], y: List[Float32], n: Int, t: Int, alphas: List[Float32]
) raises -> List[Float32]:
    """`estimator.mojo::_krr_solve_each`: one penalty a target, K + alpha_c I factored and solved for column c; the
    targets of one penalty share its factorization."""
    var groups = krr_penalty_groups(alphas)
    var diagonal = List[Float32](capacity=n)
    for i in range(n):
        diagonal.append(ftz(k[i * n + i]))
    var dual = List[Float32](length=n * t, fill=Float32(0.0))
    for g in range(len(groups)):  # one factorization a penalty (its own loops are the parallel ones)
        var held = len(groups[g])
        var penalty = alphas[groups[g][0]]
        var columns = List[Float32](length=n * held, fill=Float32(0.0))
        for i in range(n):
            k[i * n + i] = ftz(diagonal[i] + penalty)
        for j in range(held):
            var c = groups[g][j]
            for i in range(n):
                columns[i * held + j] = y[i * t + c]
        var f = chol_host_factor_lower(k, n, Float32(0.0))
        if f.info != 0:
            raise krr_target_singular()
        var solved = chol_host_solve(f, columns, held)
        for j in range(held):
            var c = groups[g][j]
            for i in range(n):
                dual[i * t + c] = solved[i * held + j]
    return dual^


def kmh_kernel_ridge_fit(
    x: List[Float32],
    y: List[Float32],
    n: Int,
    d: Int,
    t: Int,
    kernel: Int,
    degree: Int,
    gamma: Float64,
    coef0: Float64,
    alpha: Float32,
    sw: List[Float32],
    mut info: Int,
    alphas: List[Float32],
) raises -> List[Float32]:
    """`kernel_ridge_fit_host`: form `K` (or take it, kernel='precomputed'),
    weight it (`sw`, the per-row sqrt(sample_weight) factors, empty when
    unweighted), ridge it, factor it, solve it. Returns `dual_coef_`,
    `n x t` row-major; `info` not 0: the matrix did not factor, and the
    answer is its least-squares solution (DEVIATION 1662). `alphas`: empty, or
    one penalty a target (`alpha` is then not read)."""
    kmh_validate_matrix(x, n, d, "kernel_ridge X")
    kmh_validate_matrix(y, n, t, "kernel_ridge y")
    var precomputed = kernel == KMH_KERNEL_PRECOMPUTED
    if precomputed:
        if d != n:
            raise Error(
                "kernel_ridge_fit_host: kernel='precomputed' needs a square"
                " kernel matrix, got " + String(n) + " x " + String(d)
            )
    else:
        kmh_validate_kernel(kernel, degree, gamma, coef0, "kernel_ridge")
    var weighted = len(sw) > 0
    if weighted:
        if len(sw) != n:
            raise Error(
                "kernel_ridge_fit_host: sample weight factors hold "
                + String(len(sw)) + " values, X has " + String(n) + " rows"
            )
        for i in range(n):
            if not (sw[i] >= Float32(0.0)) or sw[i] > Float32(3.4028234663852886e38):
                raise Error(
                    "kernel_ridge_fit_host: sample weight factor " + String(i)
                    + " is negative or not finite; refused by name"
                )
    var each = len(alphas) > 0
    if not each and alpha != alpha:
        raise Error("kernel_ridge_fit_host: alpha is NaN; refused by name")
    if not each and alpha < Float32(0.0):
        raise Error(
            "kernel_ridge_fit_host: alpha must be non-negative, got a"
            " negative value. scikit-learn's own parameter constraint is"
            " Interval(Real, 0, None, closed='left'). Pass alpha >= 0."
        )
    var k = x.copy() if precomputed else kmh_kernel_matrix(kernel, degree, gamma, coef0, x, x, n, n, d)
    if weighted:
        # the device weight kernel's body (`krr_weight_cell`), rows across the host's cores
        var weighed = host_list_ptr(k)

        def _weigh(i: Int) {imm weighed, imm sw, imm n}:
            for j in range(n):
                weighed.unsafe_store(i * n + j, krr_weight_cell(weighed.unsafe_load(i * n + j), sw[i], sw[j]))

        host_parallelize(_weigh, n, 4 * n * n)
    if each:
        info = 0
        var duals = _kmh_solve_each(k^, kmh_scale_rows(y, sw, n, t) if weighted else y.copy(), n, t, alphas)
        if weighted:
            return kmh_scale_rows(duals, sw, n, t)
        return duals^
    # add_ridge_diag_kernel
    for i in range(n):
        var dv = ftz(k[i * n + i])
        k[i * n + i] = ftz(dv + alpha)
    # potrf_lower at the pinned width with no jitter of its own
    # (kernel_ridge_alpha_is_the_ridge) and no validation, as the device
    # solve calls it; the host factorization's ridge step at +0.0 leaves
    # every positive diagonal entry's bits as they are.
    var f = chol_host_factor_lower(k, n, Float32(0.0))
    info = f.info
    var target = kmh_scale_rows(y, sw, n, t) if weighted else y.copy()
    var dual = chol_host_solve(f, target, t) if info == 0 else _kmh_least_squares(k, target, n, t)
    _ = f^
    if weighted:
        return kmh_scale_rows(dual, sw, n, t)
    return dual^


def kmh_scale_rows(v: List[Float32], sw: List[Float32], n: Int, t: Int) -> List[Float32]:
    """`krr_scale_rows`: `ftz(ftz(v) * ftz(s_i))`, one rounding per cell."""
    var out = List[Float32](capacity=n * t)
    for i in range(n):
        var si = ftz(sw[i])
        for c in range(t):
            out.append(ftz(ftz(v[i * t + c]) * si))
    return out^


def kmh_kernel_ridge_predict(
    x_fit: List[Float32],
    dual: List[Float32],
    n: Int,
    d: Int,
    t: Int,
    kernel: Int,
    degree: Int,
    gamma: Float64,
    coef0: Float64,
    x_new: List[Float32],
    q: Int,
) raises -> List[Float32]:
    """`kernel_ridge_predict_host`: `K(X, X_fit) . dual` at OP_NN
    (DEVIATION 1680). `q x t` row-major."""
    kmh_validate_matrix(x_new, q, d, "predict X")
    if kernel == KMH_KERNEL_PRECOMPUTED:
        # X IS the q x n cross-kernel matrix.
        if d != n:
            raise Error("kernel_ridge predict: kernel='precomputed' needs X with n_samples columns")
        return gemm_oracle(x_new, dual, OP_NN, q, t, n)
    kmh_validate_kernel(kernel, degree, gamma, coef0, "kernel_ridge")
    var k = kmh_kernel_matrix(kernel, degree, gamma, coef0, x_new, x_fit, q, n, d)
    return host_gemm_identical(k, dual, OP_NN, q, t, n)


# ===========================================================================
# Nystroem
# ===========================================================================


@fieldwise_init
struct KmhNystroem(Movable):
    """`NystroemModel`'s arrays and sweep count."""

    var components: List[Float32]
    var indices: List[Int32]
    var normalization: List[Float32]
    var eigenvalues: List[Float32]
    var eigenvectors: List[Float32]
    var sweeps: Int


#: fam-kernel-gp (2026-10-04): the host column of
#: `kernel_methods/estimator.mojo::NYS_IDN_RR_EIGH`, the same gate.
# TOMBSTONE: MOJOLEARN_IDN_NYS_RR_EIGH_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 0e594fa5e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NYS_RR_EIGH_OFF.patch; record in docs/TOMBSTONES.md.
comptime KMH_NYS_RR = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL

#: fam-kernel-gp (2026-10-04): the host column of
#: `kernel_methods/estimator.mojo::RBF_IDN_FUSED`, the same gate and
#: the same feature bound (`kernel_methods/rbf_fused.mojo::RBF_FUSED_MAX_D`).
# TOMBSTONE: MOJOLEARN_IDN_RBF_FUSED_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at f2f200fc1b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RBF_FUSED_OFF.patch; record in docs/TOMBSTONES.md.
comptime KMH_RBF_FUSED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime KMH_RBF_FUSED_MAX_D = 64


def _kmh_singular_value(lam: Float32) -> Float32:
    """`estimator.mojo::_singular_value_f32`: `|lambda|` by bits."""
    return bitcast[DType.float32](
        bitcast[DType.uint32](lam) & UInt32(0x7FFFFFFF)
    )


def _kmh_eigen_order(values: List[Float32], q: Int) -> List[Int]:
    """`estimator.mojo::_eigen_order_f32`: a selection sort,
    value descending, the lower index kept on a tie."""
    var used = List[Bool]()
    for _ in range(q):
        used.append(False)
    var order = List[Int]()
    for _ in range(q):
        var best = -1
        for c in range(q):
            if used[c]:
                continue
            if best < 0:
                best = c
                continue
            if values[c] > values[best]:
                best = c
        used[best] = True
        order.append(best)
    return order^


def _kmh_columns(a: List[Float32], cols: List[Int32], q: Int, back: Bool) -> List[Float32]:
    """`estimator.mojo::nys_columns_kernel`: the columns of a q x q matrix in the basis rows' order, or out of it.
    The rows across the host's cores."""
    var moved = List[Float32](length=q * q, fill=Float32(0.0))
    var dst = host_list_ptr(moved)

    def _row(i: Int) {imm a, imm cols, imm dst, imm q, imm back}:
        for j in range(q):
            var c = Int(cols[j])
            if back:
                dst.unsafe_store(i * q + c, a[i * q + j])
            else:
                dst.unsafe_store(i * q + j, a[i * q + c])

    host_parallelize(_row, q, q * q)
    return moved^


def kmh_nystroem_fit(
    x: List[Float32],
    n: Int,
    d: Int,
    kernel: Int,
    degree: Int,
    gamma: Float64,
    coef0: Float64,
    q: Int,
    seed: UInt64,
) raises -> KmhNystroem:
    """`nystroem_fit_host`, step for step."""
    kmh_validate_matrix(x, n, d, "nystroem X")
    var given = kernel == KMH_KERNEL_PRECOMPUTED
    if not given:
        kmh_validate_kernel(kernel, degree, gamma, coef0, "nystroem")
    elif d != n or q != n:
        # `nys_validate_kernel`, scikit-learn's words
        raise Error("ValueError: Precomputed metric requires shape (n_queries, n_indexed). Got (" + String(q) + ", "
            + String(d) + ") for " + String(q) + " indexed.")

    var basis = km_basis_indices(seed, n, q)
    var comp = List[Float32]()
    for c in range(q):
        var srow = Int(basis[c])
        for f in range(d):
            comp.append(x[srow * d + f])

    var raw = _kmh_columns(comp, basis, q, False) if given else (
        kmh_kernel_matrix(kernel, degree, gamma, coef0, comp, comp, q, q, d))
    var vecs = List[Float32]()
    var sweeps = _kmh_eigh(raw, vecs, q, String("nystroem_fit_host"))

    var values_raw = List[Float32]()
    var mags = List[Float32]()
    for c in range(q):
        values_raw.append(raw[c * q + c])
        mags.append(_kmh_singular_value(raw[c * q + c]))
    var order = _kmh_eigen_order(mags, q)

    var clip = Float32(1e-12)
    var values = List[Float32]()
    var sqrt_s = List[Float32]()
    var any_negative = False
    var vecs_ord = List[Float32](length=q * q, fill=Float32(0.0))
    var vt_ord = List[Float32](length=q * q, fill=Float32(0.0))
    for c in range(q):
        var src = order[c]
        var s = mags[src]
        if s < clip:
            s = clip
        values.append(s)
        sqrt_s.append(ftz(identical_sqrt(s)))
        var negative = values_raw[src] < Float32(0.0)
        if negative:
            any_negative = True
        for f in range(q):
            var e = vecs[f * q + src]
            vecs_ord[f * q + c] = e
            vt_ord[f * q + c] = -e if negative else e

    # scale_columns_kernel: a divide per cell, never a reciprocal.
    var z = List[Float32](length=q * q, fill=Float32(0.0))
    for tcell in range(q * q):
        var kcol = tcell % q
        z[tcell] = ftz(identical_div(ftz(vecs_ord[tcell]), ftz(sqrt_s[kcol])))

    var norm: List[Float32]
    if any_negative:
        norm = host_gemm_identical(z, vt_ord, OP_NT, q, q, q)
    else:
        norm = host_gemm_identical(z, vecs_ord, OP_NT, q, q, q)
    if given:
        norm = _kmh_columns(norm, basis, q, True)

    _ = raw^
    return KmhNystroem(comp^, basis^, norm^, values^, vecs_ord^, sweeps)


def kmh_nystroem_transform(
    components: List[Float32],
    normalization: List[Float32],
    q: Int,
    d: Int,
    kernel: Int,
    degree: Int,
    gamma: Float64,
    coef0: Float64,
    x: List[Float32],
    m: Int,
) raises -> List[Float32]:
    """`nystroem_transform_host`: `K(X, components) @ normalization.T`
    (DEVIATION 1674). `m x q` row-major."""
    kmh_validate_matrix(x, m, d, "nystroem transform X")
    if kernel == KMH_KERNEL_PRECOMPUTED:  # X is the kernel with the fitted rows (d == q)
        return host_gemm_identical(x, normalization, OP_NT, m, q, q)
    kmh_validate_kernel(kernel, degree, gamma, coef0, "nystroem")
    var k = kmh_kernel_matrix(kernel, degree, gamma, coef0, x, components, m, q, d)
    return host_gemm_identical(k, normalization, OP_NT, m, q, q)


# ===========================================================================
# RBFSampler
# ===========================================================================


@fieldwise_init
struct KmhRBFSampler(Movable):
    var weights: List[Float32]
    var offset: List[Float32]
    var sigma: Float32
    var scale: Float32


def kmh_rbf_sampler_fit(
    d: Int, q: Int, gamma: Float32, seed: UInt64
) raises -> KmhRBFSampler:
    """`rbf_sampler_fit_host`: the draws depend on `n_features`,
    `n_components` and the seed alone."""
    if d <= 0:
        raise Error(
            "rbf_sampler_fit_host: n_features must be positive, got "
            + String(d)
        )
    if q <= 0:
        raise Error(
            "rbf_sampler_fit_host: n_components must be positive, got "
            + String(q)
            + ". scikit-learn's constraint is Interval(Integral, 1, None,"
            " closed='left')."
        )
    if gamma != gamma or not (gamma > Float32(0.0)):
        raise Error(
            "rbf_sampler_fit_host: gamma must be POSITIVE; got a value that"
            " is not greater than zero. Pass gamma > 0."
        )
    var sigma = km_weight_sigma(gamma)
    var scale = km_feature_scale(q)
    var w = km_random_weights_host(seed, d, q, sigma)
    var b = km_random_offsets_host(seed, q)
    return KmhRBFSampler(w^, b^, sigma, scale)


def kmh_rbf_sampler_transform(
    weights: List[Float32],
    offset: List[Float32],
    d: Int,
    q: Int,
    scale: Float32,
    x: List[Float32],
    m: Int,
) raises -> List[Float32]:
    """`rbf_sampler_transform_host`: the dot at OP_NN, then
    `feature_map_epilogue_kernel`'s add, cos and multiply in their order."""
    kmh_validate_matrix(x, m, d, "rbf_sampler transform X")
    var p = List[Float32]()
    var chain = False
    comptime if KMH_RBF_FUSED:
        chain = d <= KMH_RBF_FUSED_MAX_D
    if chain:
        # the device fused kernels' body (`rbf_proj_chain`): one chain per
        # cell over the features ascending
        p = List[Float32](length=m * q, fill=Float32(0.0))
        var pp = host_list_ptr(p)
        var tasks = host_predict_task_count_work(m, 2 * m * q * d)
        var chunk = host_predict_chunk(m, tasks)

        var xp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x.unsafe_ptr()))
        var wp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(weights.unsafe_ptr()))

        def _proj_rows(task: Int) {imm xp, imm wp, imm m, imm q, imm d, imm chunk, imm pp}:
            var lo = task * chunk
            var hi = min(lo + chunk, m)
            for i in range(lo, hi):
                for jc in range(q):
                    pp.unsafe_store(i * q + jc, rbf_proj_chain(xp, i * d, wp, jc, q, d))

        if tasks == 1:
            _proj_rows(0)
        else:
            host_parallelize(_proj_rows, tasks)
    else:
        p = host_gemm_identical(x, weights, OP_NN, m, q, d)
    var cells = host_list_ptr(p)

    def _feature_rows(i: Int) {imm cells, imm offset, imm q, imm scale}:
        # the device epilogue's body, rows across the host's cores
        for j in range(q):
            cells.unsafe_store(i * q + j, rbf_feature_cell(cells.unsafe_load(i * q + j), offset[j], scale))

    host_parallelize(_feature_rows, m, 32 * m * q)  # (a cosine a cell)
    return p^
