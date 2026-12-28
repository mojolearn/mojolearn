# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""`PCA(svd_solver='full')` TRAINING on the host, for a box with no GPU (the
pca-full-whiten lane, 2026-09-14): the R-SVD of the centered data, the
Householder QR and the one-sided Jacobi as the device path runs them.

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu` or a `DeviceContext`,
and no GPU binding imports this file. Every arithmetic statement is a
`checks/numerics.mojo` leaf (`ftz`, `identical_mul_add`, `identical_sqrt`,
`identical_div`) or a plain IEEE float32 operation the device kernel also
performs unpinned, spelled a SECOND time from the device kernels named
below, in their order. The pieces the covariance arm already restated
(the column mean, the halving tree, the rotation `(c, s)`, the rotation
update pair, the sign flip and the Float64 tail) are imported from
`decomposition/host/pca_oracle.mojo`, because the device arm imports the
same kernels from the covariance arm.

WHAT IS RESTATED, AND WHERE THE ORIGINAL IS:

  `host_qr_panel_slice`    `qr_panel_kernel`, `core/householder_qr.mojo:288`,
                           one block (one row slice `b`). The slice bounds
                           `(b * m) // n_slices .. ((b + 1) * m) // n_slices`.
                           Per column `j`: the norm partials, lane `t` adding
                           rows `j + t, j + t + QR_TPB, ...` through
                           `ftz(identical_mul_add(v, v, acc))`, folded by the
                           unflushed halving tree (`fold_and_broadcast`,
                           `halving_block_sum[QR_TPB]`); `normx =
                           ftz(identical_sqrt(sigma))`; a zero `normx` stores
                           `R_jj = 0` and applies nothing (DEVIATION 588);
                           otherwise the reflector's three scalars
                           (`qr_reflector_r`, `qr_reflector_u1`,
                           `qr_reflector_tau`), the packed `w` rows `j + 1 ..`
                           divided by `u1` through `identical_div`, and per
                           trailing column `c` the dot partials starting at
                           row `j + 1 + t`, the fold, `total = ftz(ajc +
                           tail)`, `td = ftz(tau * total)`, the head
                           `ftz(ajc - td)` and the rows `ftz(identical_mul_add(
                           -td, w, cur))`. Then the upper triangle copied from
                           the slice's leading rows (zero past `ms`) and the
                           strict lower triangle zeroed.
  `host_qr_factor`         `qr_factor`, `:431`, one device:
                           `qr_slice_count(n_rows, n_cols)` slices (a pure
                           function of the shape, DEVIATION 589), each slice's
                           `R` into its `n x n` tile, then the SAME panel on
                           the stacked `(ns * n) x n` tiles as one slice. One
                           slice factors `x` straight into `R`.
                           `MOJOLEARN_QR_DEVICE_COUNT` above 1 moves each
                           slice to a device and keeps its rows and lanes
                           (`qr_parallel_panels`), so the bits do not depend
                           on it and it is not restated.
  `host_one_sided_jacobi_svd`
                           `one_sided_jacobi_svd_kernel`, `decomposition/impl/
                           linalg/detail/svd_full.mojo:179`, the tall arm
                           (`wide_rotation = False`): `W = I`; per sweep, per
                           pair `p < q`, the three Gram partials over rows
                           `t, t + SVD_TPB, ...` folded by the halving tree
                           (`SVD_TPB = JACOBI_TPB`), the relative test
                           `|apq| > ftz(tol * ftz(sqrt(app) * sqrt(aqq)))`,
                           the rotation of the columns of `R` and of `W`; a
                           sweep with no rotation converges; the singular
                           values are the flushed roots of the folded column
                           norms of the rotated `R`.
  `_host_wide_basis`       `_pca_wide_basis`, `svd_full.mojo` (DEVIATION 593,
                           `n_rows < n_cols`): the transposed single-panel
                           QR, the Jacobi of `R'` with `wide_rotation` at 64
                           sweeps and 1e-6, and the stored reflectors
                           applied to its basis in reverse order. No range
                           scale, as the device takes none there.
  `host_pca_fit_full`      `pca_fit_full`, `svd_full.mojo:417`:
                           `pca_full_validate`, `column_mean_kernel`, the
                           unfused `shift_columns_kernel` at `sign = -1`, the
                           QR and the SVD of `R` (or the wide route) with the
                           convergence refusal in its words,
                           `sign_flip_kernel` on the right basis,
                           `diag[i] = S_i^2 / (n_rows - 1)` in Float64 and the
                           shared tail at `singular_scale = n_rows - 1`.

THE NEGATIVE CONTROL. `-D MOJOLEARN_HOST_SABOTAGE=1` (read here through
`PCA_ORACLE_HOST_SABOTAGE`, the estimators family's one define) folds every
QR trailing-column dot product's lane partials SERIALLY DESCENDING instead of
through the halving tree, a different association for every column with more
than one live lane, so `R`, and every output after it, moves in its last
bits.

The restatement is a prediction until measured. The CPU column of the
core verify (tools/ops/core_verify_column.sh, lanes core/schema/verify_lanes*.json;
the old tools/identity_break.py lane `pca-full-whiten` is at 838ad63a2e) is the
measurement.
"""
from checks.numerics import ftz, identical_div, identical_mul_add, identical_sqrt
from core.host_parallel import host_parallelize
from x_decomp.cells import F32Ptr, svd_rotation_significant
from x_decomp.eigh_scale import host_es_scale_ptr, host_es_unscale
from x_decomp.pca_oracle import (
    JACOBI_SWEEPS,
    JACOBI_TOL,
    JACOBI_TPB,
    PCA_ORACLE_HOST_SABOTAGE,
    PCAHostFit,
    _rot_add,
    _rot_sub,
    host_column_mean,
    host_column_mean_launch,
    host_halving_sum,
    host_jacobi_rotation_cs,
    host_order_truncate_spectrum,
    host_pca_validate,
    host_shift_columns,
    host_sign_flip,
)


#: `QR_TPB`, `QR_MAX_SLICES` and `QR_SLICE_ROWS_PER_COL`
#: (`core/householder_qr.mojo:175-183`), restated because that file imports
#: the GPU. The first is the fold width (a flat numeric constant there, not a
#: matrix row); the other two decide the slice count from the shape alone.
comptime QR_TPB = 32
comptime QR_MAX_SLICES = 64
comptime QR_SLICE_ROWS_PER_COL = 4

#: `SVD_TPB = JACOBI_TPB` (`svd_full.mojo:176`), the same fold width as the
#: covariance arm's eigensolver, read from the kernel matrix there and here.
comptime SVD_TPB = JACOBI_TPB


def host_qr_slice_count(n_rows: Int, n_cols: Int) -> Int:
    """`qr_slice_count`: halve from QR_MAX_SLICES while a slice would hold
    fewer than QR_SLICE_ROWS_PER_COL rows per column."""
    var s = QR_MAX_SLICES
    while s > 1 and n_rows < s * (QR_SLICE_ROWS_PER_COL * n_cols):
        s //= 2
    return s


def _qr_fold(partials: List[Float32], sabotage: Bool) -> Float32:
    """`fold_and_broadcast[QR_TPB]`: the unflushed halving tree. The
    sabotage arm (dot products only) adds the lanes serially descending."""
    if sabotage:
        var acc = Float32(0.0)
        for tt in range(len(partials)):
            acc = acc + partials[len(partials) - 1 - tt]
        return acc
    return host_halving_sum(partials)


def host_qr_panel_slice(
    mut a: List[Float32],
    mut r_out: List[Float32],
    m: Int,
    n: Int,
    n_slices: Int,
    b: Int,
):
    """`qr_panel_kernel` for block `b`; `a` is `m x n` row major and is
    factored in place, `r_out` receives the slice's `R` at `b * n * n`."""
    var rb = (b * m) // n_slices
    var re = ((b + 1) * m) // n_slices
    var ms = re - rb
    var rbase = b * n * n

    for j in range(n):
        var norm_partials = List[Float32](length=QR_TPB, fill=Float32(0.0))
        for t in range(QR_TPB):
            var acc = Float32(0.0)
            var i = j + t
            while i < ms:
                var v = ftz(a[(rb + i) * n + j])
                acc = ftz(identical_mul_add(v, v, acc))
                i += QR_TPB
            norm_partials[t] = acc
        var sigma = host_halving_sum(norm_partials)
        var normx = ftz(identical_sqrt(sigma))
        var ajj = ftz(a[(rb + j) * n + j])

        if normx == Float32(0.0):
            r_out[rbase + j * n + j] = Float32(0.0)
        else:
            # `qr_reflector_r`, `qr_reflector_u1`, `qr_reflector_tau`.
            var s = Float32(-1.0) if ajj >= Float32(0.0) else Float32(1.0)
            var r_jj = ftz(s * normx)
            var u1 = ftz(ajj - r_jj)
            var tau = ftz(identical_div(ftz(ftz(-s) * u1), normx))
            r_out[rbase + j * n + j] = r_jj

            for i2 in range(j + 1, ms):
                var cur = ftz(a[(rb + i2) * n + j])
                a[(rb + i2) * n + j] = ftz(identical_div(cur, u1))

            for c in range(j + 1, n):
                var dot_partials = List[Float32](length=QR_TPB, fill=Float32(0.0))
                for t in range(QR_TPB):
                    var dacc = Float32(0.0)
                    var i3 = j + 1 + t
                    while i3 < ms:
                        var w = ftz(a[(rb + i3) * n + j])
                        var x = ftz(a[(rb + i3) * n + c])
                        dacc = ftz(identical_mul_add(w, x, dacc))
                        i3 += QR_TPB
                    dot_partials[t] = dacc
                var tail = _qr_fold(dot_partials, PCA_ORACLE_HOST_SABOTAGE)
                var ajc = ftz(a[(rb + j) * n + c])
                var total = ftz(ajc + tail)
                var td = ftz(tau * total)
                a[(rb + j) * n + c] = ftz(ajc - td)
                for i4 in range(j + 1, ms):
                    var w2 = ftz(a[(rb + i4) * n + j])
                    var cur2 = ftz(a[(rb + i4) * n + c])
                    a[(rb + i4) * n + c] = ftz(identical_mul_add(-td, w2, cur2))

    for t in range(n * n):
        var rr = t // n
        var cc = t - rr * n
        if cc > rr:
            if rr < ms:
                r_out[rbase + t] = ftz(a[(rb + rr) * n + cc])
            else:
                r_out[rbase + t] = Float32(0.0)
        elif cc < rr:
            r_out[rbase + t] = Float32(0.0)


def host_qr_factor(mut a: List[Float32], n_rows: Int, n_cols: Int) raises -> List[Float32]:
    """`qr_factor` on one device: `R` (`n_cols x n_cols`, row major) of the
    tall `a`, which is destroyed."""
    if n_rows < n_cols:
        raise Error(
            "qr_factor needs at least as many rows as columns, got "
            + String(n_rows)
            + " x "
            + String(n_cols)
            + ". A wide matrix is not factored here; pass its transpose, whose QR factorization is the"
            " LQ factorization of the matrix"
        )
    var ns = host_qr_slice_count(n_rows, n_cols)
    var nn = n_cols * n_cols
    var r = List[Float32](length=nn, fill=Float32(0.0))
    if ns == 1:
        host_qr_panel_slice(a, r, n_rows, n_cols, 1, 0)
        return r^
    var scratch = List[Float32](length=ns * nn, fill=Float32(0.0))
    for b in range(ns):
        host_qr_panel_slice(a, scratch, n_rows, n_cols, ns, b)
    host_qr_panel_slice(scratch, r, ns * n_cols, n_cols, 1, 0)
    return r^


@fieldwise_init
struct OneSidedJacobiHostResult(Movable):
    """What `one_sided_jacobi_svd_kernel` leaves: the right basis (vector
    `i` in COLUMN `i`), the unordered singular values and the info slots."""

    var v: List[Float32]
    var s: List[Float32]
    var converged: Bool
    var executed: Int
    var last_rots: Int


def _svd_fold_partials(
    r: List[Float32], n: Int, p: Int, q: Int,
) -> SIMD[DType.float32, 4]:
    """The three Gram folds of columns `p` and `q` (`app`, `aqq`, `apq`)."""
    var lp = List[Float32](length=SVD_TPB, fill=Float32(0.0))
    var lq = List[Float32](length=SVD_TPB, fill=Float32(0.0))
    var lpq = List[Float32](length=SVD_TPB, fill=Float32(0.0))
    for t in range(SVD_TPB):
        var ap = Float32(0.0)
        var aq = Float32(0.0)
        var apq = Float32(0.0)
        var i = t
        while i < n:
            var xp = ftz(r[i * n + p])
            var xq = ftz(r[i * n + q])
            ap = ftz(identical_mul_add(xp, xp, ap))
            aq = ftz(identical_mul_add(xq, xq, aq))
            apq = ftz(identical_mul_add(xp, xq, apq))
            i += SVD_TPB
        lp[t] = ap
        lq[t] = aq
        lpq[t] = apq
    return SIMD[DType.float32, 4](
        host_halving_sum(lp), host_halving_sum(lq), host_halving_sum(lpq), Float32(0.0)
    )


def host_one_sided_jacobi_svd[skip_insignificant: Bool = False, wide_rotation: Bool = False](
    mut r: List[Float32], n: Int, max_sweeps: Int, tol: Float32,
) -> OneSidedJacobiHostResult:
    """`one_sided_jacobi_svd_kernel[wide_rotation, skip_insignificant]`
    replayed serially; `r` is consumed (its columns end as `U * S`)."""
    var v = List[Float32](length=n * n, fill=Float32(0.0))
    for i in range(n):
        v[i * n + i] = Float32(1.0)

    var executed = 0
    var converged = False
    var last_rots = 0
    for _sweep in range(max_sweeps):
        var rots = 0
        for p in range(n):
            for q in range(p + 1, n):
                var g = _svd_fold_partials(r, n, p, q)
                var app = g[0]
                var aqq = g[1]
                var apq = g[2]
                var np_ = ftz(identical_sqrt(app))
                var nq_ = ftz(identical_sqrt(aqq))
                var thresh = ftz(tol * ftz(np_ * nq_))
                var rotate = abs(apq) > thresh
                comptime if wide_rotation:  # (a column whose squared norm is flushed to 0 defines no angle)
                    rotate = rotate and np_ != Float32(0.0) and nq_ != Float32(0.0)
                comptime if skip_insignificant:
                    # the device kernel's switch (svd_full.mojo,
                    # fix-svdvals-jacobi 2026-11-08): the same test on the
                    # same pinned folds, so the host column keeps its bits
                    rotate = rotate and svd_rotation_significant(app, aqq)
                if rotate:
                    rots += 1
                    var cs = host_jacobi_rotation_cs(app, aqq, apq)
                    comptime if wide_rotation:  # (theta's square would overflow: its limit, as the device takes)
                        var delta = ftz(aqq - app)
                        if abs(delta) > abs(apq) * Float32(2e10):
                            cs = SIMD[DType.float32, 2](Float32(1.0), ftz(identical_div(apq, delta)))
                    var c = cs[0]
                    var s = cs[1]
                    for k in range(n):
                        var rkp = ftz(r[k * n + p])
                        var rkq = ftz(r[k * n + q])
                        r[k * n + p] = _rot_sub(c, rkp, s, rkq)
                        r[k * n + q] = _rot_add(s, rkp, c, rkq)
                    for k in range(n):
                        var vkp = ftz(v[k * n + p])
                        var vkq = ftz(v[k * n + q])
                        v[k * n + p] = _rot_sub(c, vkp, s, vkq)
                        v[k * n + q] = _rot_add(s, vkp, c, vkq)
        executed += 1
        last_rots = rots
        if rots == 0:
            converged = True
            break

    var sv = List[Float32](length=n, fill=Float32(0.0))
    for j in range(n):
        var partials = List[Float32](length=SVD_TPB, fill=Float32(0.0))
        for t in range(SVD_TPB):
            var acc = Float32(0.0)
            var i2 = t
            while i2 < n:
                var vv = ftz(r[i2 * n + j])
                acc = ftz(identical_mul_add(vv, vv, acc))
                i2 += SVD_TPB
            partials[t] = acc
        sv[j] = ftz(identical_sqrt(host_halving_sum(partials)))
    return OneSidedJacobiHostResult(v^, sv^, converged, executed, last_rots)


def host_pca_full_validate(n_rows: Int, n_cols: Int, n_components: Int) raises:
    """`pca_full_validate`."""
    if n_cols <= 1:
        raise Error("Parameter n_cols: number of columns cannot be less than two")
    host_pca_validate(n_rows, n_cols, n_components)
    if n_rows < n_cols and n_components > n_rows:
        raise Error("full SVD n_components cannot exceed min(n_samples, n_features)")


def _converged_or_refuse(svd: OneSidedJacobiHostResult, n: Int, sweeps: Int, tol: Float32) raises:
    """`svd_of_r`'s refusal, in its words."""
    if svd.converged:
        return
    raise Error(
        "the one-sided Jacobi SVD did not converge in "
        + String(sweeps)
        + " sweeps at n_cols = "
        + String(n)
        + ": the last sweep still performed "
        + String(Float32(svd.last_rots))
        + " rotations against a tolerance of "
        + String(tol)
        + ". The remedy is more sweeps, the same one cuSOLVER's syevj"
        " has. An unconverged decomposition is not returned as if it"
        " were one; check the input for NaN or infinity."
    )


def _host_transpose(a: List[Float32], rows: Int, cols: Int) -> List[Float32]:
    """`_wide_transpose_kernel`: `rows x cols` as `cols x rows`."""
    var turned = List[Float32](length=rows * cols, fill=Float32(0.0))
    for t in range(rows * cols):
        turned[(t % cols) * rows + t // cols] = a[t]
    return turned^


def _host_apply_q(packed: List[Float32], r: List[Float32], mut basis: List[Float32], m: Int, n: Int):
    """`_wide_apply_q_kernel`: the reflectors `packed` holds (`n x m`), the last one first, applied to each column of the
    `n x m` `basis`. The columns are independent, one task each."""
    var b = basis.unsafe_ptr()

    def column(c: Int) {imm packed, imm r, imm b, imm m, imm n}:
        var partials = List[Float32](length=QR_TPB, fill=Float32(0.0))
        var own = List[Float32](length=n, fill=Float32(0.0))
        for row in range(n):
            own[row] = b[unsafe_offset=row * m + c]
        for jj in range(m):
            var j = m - 1 - jj
            var rjj = r[j * m + j]
            if rjj == Float32(0.0):
                continue
            # `qr_reflector_u1`, `qr_reflector_tau`
            var ajj = ftz(packed[j * m + j])
            var u1 = ftz(ajj - rjj)
            var s = Float32(-1.0) if ajj >= Float32(0.0) else Float32(1.0)
            var tau = ftz(identical_div(ftz(ftz(-s) * u1), abs(rjj)))
            for t in range(QR_TPB):
                var acc = Float32(0.0)
                var row = j + 1 + t
                while row < n:
                    acc = ftz(identical_mul_add(packed[row * m + j], own[row], acc))
                    row += QR_TPB
                partials[t] = acc
            var head = own[j]
            var td = ftz(tau * ftz(head + host_halving_sum(partials)))
            own[j] = ftz(head - td)
            for row in range(j + 1, n):
                own[row] = ftz(identical_mul_add(-td, packed[row * m + j], own[row]))
        for row in range(n):
            b[unsafe_offset=row * m + c] = own[row]

    host_parallelize(column, m, 4 * m * m * n)
    _ = len(basis)  # written through its pointer above


def _host_wide_basis(centered: List[Float32], m: Int, n: Int, mut singular: List[Float32]) raises -> List[Float32]:
    """`_pca_wide_basis`: the right singular vectors of a wide `m x n` matrix, `n x m` (vector `i` in column `i`; the
    device's basis has `n - m` more columns, which nothing reads), and its `m` singular values. The transpose is factored
    in one panel, X' = Q R, and R' = U S V' gives X = U S (Q V)'."""
    var packed = _host_transpose(centered, m, n)
    var r = List[Float32](length=m * m, fill=Float32(0.0))
    host_qr_panel_slice(packed, r, n, m, 1, 0)
    var turned = _host_transpose(r, m, m)
    var svd = host_one_sided_jacobi_svd[wide_rotation=True](turned, m, 64, Float32(1e-6))
    _converged_or_refuse(svd, m, 64, Float32(1e-6))
    var basis = List[Float32](length=n * m, fill=Float32(0.0))
    for i in range(m * m):  # `_wide_seed_kernel`
        basis[i] = svd.v[i]
    _host_apply_q(packed, r, basis, m, n)
    singular = svd.s.copy()
    return basis^


def host_pca_fit_full(
    x: List[Float32], n_rows: Int, n_cols: Int, n_components: Int,
) raises -> PCAHostFit:
    """`pca_fit_full` without the DeviceContext."""
    host_pca_full_validate(n_rows, n_cols, n_components)
    var mu = host_column_mean_launch(x, n_rows, n_cols)
    var centered = host_shift_columns(x, mu, n_rows, n_cols, Float32(-1.0))
    var count = min(n_rows, n_cols)  # the singular values, and the basis' columns
    var vecs32: List[Float32]
    var singular = List[Float32]()
    if n_rows < n_cols:
        vecs32 = _host_wide_basis(centered, n_rows, n_cols, singular)
    else:
        # the device's power-of-two range scale (x_decomp/eigh_scale.mojo)
        var fac = host_es_scale_ptr(F32Ptr(unsafe_from_address=Int(centered.unsafe_ptr())), n_rows * n_cols)
        var r = host_qr_factor(centered, n_rows, n_cols)
        var svd = host_one_sided_jacobi_svd(r, n_cols, JACOBI_SWEEPS, Float32(JACOBI_TOL))
        host_es_unscale(svd.s, fac)
        _converged_or_refuse(svd, n_cols, JACOBI_SWEEPS, Float32(JACOBI_TOL))
        singular = svd.s.copy()
        vecs32 = svd.v.copy()
    host_sign_flip(vecs32, n_cols, count)
    var denom = Float64(n_rows - 1)
    var diag = List[Float64]()
    for i in range(count):
        var sv = Float64(singular[i])
        diag.append(sv * sv / denom)
    var vecs = List[Float64]()
    for i in range(n_cols * count):
        vecs.append(Float64(vecs32[i]))
    var result = host_order_truncate_spectrum(
        diag, vecs, n_cols, n_components, n_rows - 1, count
    )
    return PCAHostFit(result^, mu^)
