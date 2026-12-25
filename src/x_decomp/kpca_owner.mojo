# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`KernelPCA.fit`'s decomp-kit half as ONE native operation (lane
mca2-decomp-a, 2026-10-22): the steps `_expansion_neighbors.
_kpca_resident_center` (the FAST Apple resident kernel and centering),
`_expansion_decomp._lanczos_top` (the top-k Lanczos route), the dense
eigendecomposition, `_kpca_clamp_count` and the svd_flip(u, None) signs,
sequenced from Python with the decomp kit, on `RKit`
(x_decomp/decomp_owner_kit.mojo): the same entries' typed bodies (the
Lanczos steps `x_decomp_dev_lanczos` / `x_decomp_lanczos`), operands,
streams, float32 scalars and the Ritz test's binary64 comparisons, resident
where the Python kit was. The kernel matrix's x_neighbors steps stay the
caller's (bindings/kpca_native.mojo), on the entries the shell called."""
from std.math import sqrt
from std.memory import unsafe_memcpy

from x_decomp.cells import F32Ptr
from x_decomp.moves import MOVE_REV_COLS
from x_decomp.moves import MOVE_TAKE_COLS  # lane w749a: the randomized solver's column order
from x_decomp.exec_trait import Exec
from x_decomp.select_ops import reduce_run
from x_decomp.select_ops import SEL_MAX  # lane w749a: the randomized solver's largest and most negative eigenvalue
from x_decomp.pca_randomized import RDev, RKit
from x_decomp.pca_randomized import pca_randomized_core  # lane w749a: eigen_solver='randomized'
from x_decomp.decomp_owner_kit import (
    DecompDev, OP_ADD, OP_ADDS, OP_EXP, OP_GTS, OP_MAXS, OP_MUL, OP_SCALE, OP_SUB, kit_eigh, kit_place_strided,
    kit_rand, kit_rows,
)

from x_decomp.lanczos_step import LZ_TOP_MAX_BASIS, lz_top_cap, lz_top_tol, lz_top_width  # tol and max_iter

#: `_LANCZOS_DEV_MAX_FLOATS`
comptime _LANCZOS_DEV_MAX_FLOATS = 1 << 26
#: the start vector's seed, stream and kind (`k.rand(n, 1, 0x1A2C05, 91, 0)`)
comptime _LZ_SEED = 0x1A2C05
comptime _LZ_STREAM = 91
#: `_SEL_MAXABS`
comptime _SEL_MAXABS = 0


def _cols_desc[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], a: Int, high: Int, count: Int) raises -> Int:
    """`A.take_cols(range(high, high - count, -1))`: the REV_COLS move
    (x_decomp/moves.mojo), on the device for a resident matrix, else on
    the host, with no index list (lane n9b-device-svd-qr: the index was
    built on the host and uploaded every call). Copies only."""
    var rows = kit.r(a)
    var cols = kit.c(a)
    if count <= 0:
        return kit.zeros(rows, 0)
    if high - count + 1 < 0 or high >= cols:
        raise Error("x_decomp: KernelPCA descending columns out of range")
    var one = kit.unused_operand()
    return kit.move(a, one, rows, count, MOVE_REV_COLS, rows * count, count, cols, 0, 0, high, rows * cols,
                    rows * count, 1, kit.mats[a].dev >= 0)


def _reduce_word[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], a: Int, op: Int) raises -> Float64:
    """`k.word(k.reduce(A, op))`."""
    var n = kit.r(a) * kit.c(a)
    if n == 0:
        raise Error("x_decomp: reduce of an empty matrix")
    comptime if RES:
        var out = kit.device_output(1, 1)
        var da = kit.device(a)
        D.reduce(da, kit.mats[out].dev, n, op)
        return kit.word(out)
    var out = kit.zeros(1, 1)
    reduce_run(kit.ptr(a), kit.ptr(out), n, op)
    return kit.word(out)


def _lanczos_top[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    mut kit: RKit[E, D, RES], a: Int, nc: Int, tol: Float64 = 0.0, max_iter: Int = 0
) raises -> Tuple[Bool, Int, Int]:
    """`_lanczos_top(k, A, nc)`: (found, values 1 x nc, vectors n x nc). `tol`, `max_iter`: eigsh's (0: its default
    and None), x_decomp/lanczos_step.mojo `lz_top_tol` and `lz_top_cap`."""
    var n = kit.r(a)
    var cap = lz_top_cap(n, nc, max_iter)
    var small = lz_top_tol(tol)
    if (cap + 1) * n > _LANCZOS_DEV_MAX_FLOATS:
        return (False, -1, -1)
    var drawn = kit_rand(kit, n, 1, _LZ_SEED, _LZ_STREAM, 0)
    var q = kit.ew(OP_ADDS, drawn, scalar=-0.5)
    var qq = kit.mm(q, q, ta=True)
    var norm = kit.word(qq)
    q = kit.ew(OP_SCALE, q, scalar=1.0 / sqrt(norm))
    var ab = List[Float32](length=2 * cap, fill=Float32(0))
    var pab = F32Ptr(unsafe_from_address=Int(ab.unsafe_ptr()))
    var basis: Int
    var abd = -1
    var aid = -1
    comptime if RES:
        basis = kit.device_output(cap + 1, n)
        abd = kit.device_output(1, 2 * cap)
        aid = kit.device(a)
    else:
        basis = kit.zeros(cap + 1, n)
    var q_row = kit.add(kit.mats[q].host, kit.mats[q].dev, 1, n)
    _ = kit_place_strided(kit, basis, q_row, 1, 0)
    var betas = List[Float64]()
    var width = lz_top_width(n, nc)
    var j = 0
    var stop = False
    var th = -1
    var y = -1
    var top = 0
    while True:  # driver-loop: over the basis doublings (at most log2 of LZ_TOP_MAX_BASIS)
        if j < width and not stop:
            # `_lanczos_batch`: steps j .. width-1, then their scalars to the first stop
            comptime if RES:
                X.lanczos_dev(aid, kit.mats[basis].dev, kit.mats[abd].dev, n, j, width, cap)
                D.download(kit.mats[abd].dev, pab, 2 * cap)
            else:
                X.lanczos_host(kit.ptr(a), kit.ptr(basis), pab, n, j, width, cap)
            var reached = width
            for jj in range(j, width):  # driver-loop: over the batch's Lanczos steps (at most LZ_TOP_MAX_BASIS)
                var bv = Float64(ab[cap + jj])
                betas.append(bv)
                # a zero beta is a breakdown the step already took (the next row
                # is the breakdown vector, T decouples); only an exhausted
                # basis (LZ_EXHAUSTED, x_decomp/lanczos_step.mojo) or n
                # steps stop (lane nf-leftovers, 2026-12-02; before: a stop
                # at beta <= 1e-30 max(1, |alpha|))
                if bv < 0.0 or jj + 1 == n:
                    reached = jj + 1
                    stop = True
                    break
            j = reached
        # TOMBSTONE: the host assembly of T (j x j host words of the alphas
        # and betas) and its dense `kit_eigh` deleted 2026-11-09 by lane
        # n9-decomp-eigh-families; code recoverable at the lane's base
        # origin/integ/pre-0867-w2 (f59d913b0b). Restore: git apply experiments/removed/N9_RESIDENT_EIGH.patch
        # The projected solve is the executor op `eigh_op_tridiag` on the
        # alphas / betas the Lanczos step wrote (resident: abd, w and z stay
        # on the device), the host column `eigh_op_tridiag_host` on ab: one
        # algorithm on every column; T's words are the float32 alphas and
        # betas as before.
        comptime if RES:
            th = kit.device_output(1, j)
            y = kit.device_output(j, j)
            X.eigh_tridiag_dev(kit.mats[abd].dev, kit.mats[th].dev, kit.mats[y].dev, j, cap)
        else:
            th = kit.zeros(1, j)
            y = kit.zeros(j, j)
            X.eigh_tridiag_host(pab, kit.ptr(th), kit.ptr(y), j, cap)
        top = min(nc, j)
        if top < nc:
            return (False, -1, -1)
        var th_top = _cols_desc(kit, th, j - 1, top)
        var big = _reduce_word(kit, th_top, _SEL_MAXABS)
        if big == 0.0:
            big = 1.0
        var last = kit_rows(kit, y, j - 1, j)
        var last_top = _cols_desc(kit, last, j - 1, top)
        var scaled = kit.ew(OP_SCALE, last_top, scalar=betas[j - 1])
        var res = _reduce_word(kit, scaled, _SEL_MAXABS)
        if stop or res <= small * big:
            break
        if width >= cap:
            return (False, -1, -1)
        width = min(n, min(2 * width, LZ_TOP_MAX_BASIS))
    var yt = _cols_desc(kit, y, j - 1, top)
    var qm: Int
    if kit.mats[basis].dev >= 0:
        qm = kit.add(0, kit.mats[basis].dev, j, n)
    else:
        qm = kit.add(kit.mats[basis].host, -1, j, n)
    var v = kit.mm(qm, yt, ta=True)
    var values = _cols_desc(kit, th, j - 1, top)
    _ = ab^
    return (True, values, v)


def _clamp_count[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], w: Int) raises -> Tuple[Int, Int]:
    """`_kpca_clamp_count(kit, w)`: (w clamped at 0, the positive count)."""
    var wc = kit.ew(OP_MAXS, w, scalar=0.0)
    var flags = kit.ew(OP_GTS, wc, scalar=0.0)
    var npos = Int(kit.total(flags))
    return (wc, npos)


def kpca_eig_run[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    kc: F32Ptr, x: F32Ptr, resident: Bool, n: Int, d: Int, gamma: Float64, requested: Int, lanczos: Bool,
    remove_zero_eig: Bool, values_out: F32Ptr, vectors_out: F32Ptr, cols_out: F32Ptr, all_out: F32Ptr,
) raises -> Int:
    """KernelPCA.fit's centered kernel to its kept eigenpairs. `resident`:
    the RBF kernel of X (n x d) built and centered on the device (cols_out
    n, all_out 1 written); else kc is the centered kernel (n x n).
    requested: n_components (-1: None); `lanczos`: the top-k route first.
    Writes the kept eigenvalues and the n x kept eigenvectors; returns kept."""
    var kit = RKit[E, D, RES]()
    try:
        var kcm: Int
        if resident:
            # `_kpca_resident_center` (rbf): X uploaded once
            var xm = kit.add(Int(x), -1, n, d)
            var dx = kit.device(xm)
            var sq = kit.device_output(n, n)
            X.sqdist(dx, dx, kit.mats[sq].dev, n, n, d)
            var scaled = kit.ew(OP_SCALE, sq, scalar=-gamma)
            var k = kit.ew(OP_EXP, scaled)
            var colsum = kit.sum(k, True)
            var cols = kit.ew(OP_SCALE, colsum, scalar=1.0 / Float64(n))
            var rowsum = kit.sum(cols, False)
            var all_ = kit.ew(OP_SCALE, rowsum, scalar=1.0 / Float64(n))
            var colv = kit.add(0, kit.mats[cols].dev, n, 1)
            var a1 = kit.ew(OP_SUB, k, cols)
            var a2 = kit.ew(OP_SUB, a1, colv)
            kcm = kit.ew(OP_ADD, a2, all_)
            kit.copy_out(cols, cols_out, n)
            kit.copy_out(all_, all_out, 1)
        else:
            kcm = kit.add(Int(kc), -1, n, n)
        var c = 0 if requested < 0 else requested
        if lanczos:
            var found = _lanczos_top[E, D, RES, X](kit, kcm, c)
            if found[0]:
                var vectors = found[2]
                var signs = kit.absmax_signs(vectors, True)
                vectors = kit.ew(OP_MUL, vectors, signs)
                var clamped = _clamp_count(kit, found[1])
                var vals = clamped[0]
                var nv = kit.r(vals) * kit.c(vals)
                var kept = clamped[1] if remove_zero_eig else nv
                if kept < nv:
                    vectors = kit.columns(vectors, 0, kept)
                    vals = kit.columns(vals, 0, kept)
                kit.copy_out(vals, values_out, kept)
                kit.copy_out(vectors, vectors_out, n * kept)
                kit.close()
                return kept
        # the dense eigendecomposition: descending, equal values higher index first
        c = n if requested < 0 else min(n, requested)
        var eig = kit_eigh[E, D, RES, X](kit, kcm)
        var kept = c
        var vals = kit.zeros(1, 0)
        if c:
            var top = _cols_desc(kit, eig[0], n - 1, c)
            var clamped = _clamp_count(kit, top)
            vals = clamped[0]
            if requested < 0 or remove_zero_eig:
                kept = clamped[1]
            if kept < c:
                vals = kit.columns(vals, 0, kept)
        var vecs = _cols_desc(kit, eig[1], n - 1, kept)
        if kept:
            var signs = kit.absmax_signs(vecs, True)
            vecs = kit.ew(OP_MUL, vecs, signs)
        kit.copy_out(vals, values_out, kept)
        kit.copy_out(vecs, vectors_out, n * kept)
        kit.close()
        return kept
    except error:
        kit.close()
        raise error^


#: scikit-learn's randomized_svd oversampling (`_randomized_eigsh`: n_oversamples=10)
comptime _RAND_OVERSAMPLES = 10
#: scikit-learn `_check_psd_eigenvalues`' float32 limits for a significant negative eigenvalue
comptime _NEG_RATIO = 5e-3
comptime _NEG_VALUE = 1e-6


def kpca_randomized_iterations(iterated_power: Int, components: Int, n: Int) -> Int:
    """`iterated_power` as scikit-learn's randomized_svd reads it: a number is the count; 'auto' (negative here) is
    7 when n_components < 0.1 * n, else 4."""
    if iterated_power >= 0:
        return iterated_power
    return 7 if 10 * components < n else 4


def kpca_eig_solver_run[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    kc: F32Ptr, n: Int, requested: Int, solver_arpack: Bool, iterated_power: Int, seed: Int,
    remove_zero_eig: Bool, values_out: F32Ptr, vectors_out: F32Ptr, tol: Float64, max_iter: Int,
) raises -> Int:
    """KernelPCA.fit's centered kernel kc (n x n) to its kept eigenpairs by a NAMED solver (lane w749a; AGENTS.md
    part 2 "A name runs what it names"). Both run on the decomposition kit `kpca_eig_run` uses: the same
    products, reductions and moves, resident on a GPU column.

    `solver_arpack` (eigen_solver='arpack'): `_lanczos_top`, the Lanczos iteration with the dense solve of its
    small tridiagonal problem and the Ritz test, which is what ARPACK's symmetric driver runs (scipy's
    eigsh(which='LA')). It never answers from the dense eigensolver: when the basis limit is reached before the
    Ritz test passes it raises, as ARPACK raises ArpackNoConvergence.

    Otherwise (eigen_solver='randomized'): scikit-learn's `_randomized_eigsh(selection='module')`: the randomized
    range finder `pca_randomized_core` (x_decomp/pca_randomized.mojo: 10 oversamples, `iterated_power` power
    iterations, the draws of `seed`) gives U, S, Vt of kc; an eigenvalue is S_i times the sign of (Vt U)_ii. A
    significant negative eigenvalue is refused in scikit-learn's words; the others are clamped at zero and the
    positive ones kept first, in their descending order (scikit-learn sorts them).

    The tail is `kpca_eig_run`'s: the eigenvectors' signs (the largest entry of a column positive), the clamp,
    remove_zero_eig or n_components=None dropping the zero eigenvalues. Returns kept."""
    var kit = RKit[E, D, RES]()
    try:
        var kcm = kit.add(Int(kc), -1, n, n)
        var c = n if requested < 0 else min(n, requested)
        if c == 0:
            kit.close()
            return 0
        var vectors: Int
        var vals: Int
        var npos: Int
        if solver_arpack:
            var found = _lanczos_top[E, D, RES, X](kit, kcm, c, tol, max_iter)
            if not found[0]:
                raise Error("RuntimeError: mojolearn KernelPCA: eigen_solver='arpack' did not converge for "
                    + String(c) + " components of " + String(n) + " samples within "
                    + (String("max_iter=") + String(max_iter) if max_iter > 0 else String("its Lanczos basis limit"))
                    + "; pass eigen_solver='dense' or 'randomized', or a larger tol")
            vectors = found[2]
            var clamped = _clamp_count(kit, found[1])
            vals = clamped[0]
            npos = clamped[1]
        else:
            var iterations = kpca_randomized_iterations(iterated_power, c, n)
            var usv = pca_randomized_core(kit, kcm, c, _RAND_OVERSAMPLES, iterations, seed)
            # diag(Vt U): the column sums of U * Vt^T (n x c), 1 x c
            var vt_t = kit.transpose(usv[2])
            var products = kit.ew(OP_MUL, usv[0], vt_t)
            var diagonal = kit.sum(products, True)
            var diagonal_signs = kit.signs(diagonal)
            var signed = kit.ew(OP_MUL, usv[1], diagonal_signs)
            var negated = kit.ew(OP_SCALE, signed, scalar=-1.0)
            var worst = _reduce_word(kit, negated, SEL_MAX)
            var largest = _reduce_word(kit, signed, SEL_MAX)
            if largest < 0.0:
                # scikit-learn `_check_psd_eigenvalues`, its first refusal: the largest-magnitude eigenvalues
                # (selection='module') are all negative
                raise Error("ValueError: All eigenvalues are negative (maximum is " + String(largest) + "). Either "
                    + "the matrix is not PSD, or there was an issue while computing the eigendecomposition of the "
                    + "matrix.")
            if worst > _NEG_RATIO * largest and worst > _NEG_VALUE:
                raise Error("ValueError: There are significant negative eigenvalues (" + String(worst / largest)
                    + " of the maximum positive). Either the matrix is not PSD, or there was an issue while "
                    + "computing the eigendecomposition of the matrix.")
            var clamped = _clamp_count(kit, signed)
            npos = clamped[1]
            # the positive eigenvalues first, in the order S gave them (descending): the stable order of the
            # zero flags, applied to the values and to the eigenvectors' columns
            var positive = kit.ew(OP_GTS, clamped[0], scalar=0.0)
            var not_positive = kit.ew(OP_SCALE, positive, scalar=-1.0)
            var zero_flag = kit.ew(OP_ADDS, not_positive, scalar=1.0)
            var order = kit.order_small(zero_flag)
            vals = kit.move(clamped[0], order, 1, c, MOVE_TAKE_COLS, c, c, c, 0, 0, 0, c, c, c, RES)
            vectors = kit.move(usv[0], order, n, c, MOVE_TAKE_COLS, n * c, c, c, 0, 0, 0, n * c, n * c, c, RES)
        var signs = kit.absmax_signs(vectors, True)
        vectors = kit.ew(OP_MUL, vectors, signs)
        var kept = npos if (requested < 0 or remove_zero_eig) else c
        if kept < c:
            vectors = kit.columns(vectors, 0, kept)
            vals = kit.columns(vals, 0, kept)
        kit.copy_out(vals, values_out, kept)
        kit.copy_out(vectors, vectors_out, n * kept)
        kit.close()
        return kept
    except error:
        kit.close()
        raise error^
