# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`FastICA.fit` / `fit_transform` / `transform` / `inverse_transform` as ONE
native operation each (lane mca2-decomp-a, 2026-10-22): the steps
`_expansion_decomp.FastICA._fit`, `_solve`, `transform` and
`inverse_transform` sequenced from Python with the decomp kit, on `RKit`
(x_decomp/decomp_owner_kit.mojo): the same entries' typed bodies, operands,
broadcast modes, float32 scalars and binary64 scalar arithmetic, the
fixed-point iteration the binding's `x_decomp_ica_solve` runs
(`DecompDev.ica_solve`, its host or GPU body)."""
from std.math import sqrt

from x_decomp.cells import F32Ptr
from x_decomp.exec_trait import Exec
from core.fit_loop_clock import FitLoop
from x_decomp.pca_randomized import RDev, RKit
from x_decomp.decomp_owner_kit import (
    DecompDev, OP_ADD, OP_DIV, OP_MAXS, OP_MUL, OP_SCALE, OP_SQDIFF, OP_SQRT, OP_SUB,
    kit_colmean, kit_eigh, kit_eigh_desc, kit_pinv_rows, kit_rand, kit_reversed_columns, kit_rows,
)

#: `_F32_EPS * 10`: the eigenvalue floor before the whitening's sqrt
comptime _EV_FLOOR = 1.1920928955078125e-07 * 10
#: `k.rand(nc, nc, seed, 20, 1)`: the initial unmixing matrix's stream and kind
comptime _WINIT_STREAM = 20
comptime _WINIT_KIND = 1
#: whiten_solver (lane w768): scikit-learn's two words. 'eigh', the eigenproblem of the centred X^T X, is what every
#: fit ran before and the word 0 a caller who sends no option gets; 'svd' the singular value decomposition of the
#: centred X itself.
comptime ICA_WHITEN_EIGH = 0
comptime ICA_WHITEN_SVD = 1
#: float32's smallest normal number: a kept singular value below it has no finite reciprocal (`_whiten_svd`)
comptime _F32_TINY = 1.1754943508222875e-38


def _entry_word[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], a: Int, index: Int) raises -> Float64:
    """The value at `index` of a 1 x k matrix, one word down."""
    var column = kit.transpose(a)
    var one = kit_rows(kit, column, index, index + 1)
    return kit.word(one)


def _whiten_svd[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], xc: Int, nc: Int) raises -> Tuple[Int, Int]:
    """whiten_solver='svd': (u, d) of the centred X^T = u diag(d) v^T, u n_features x k with the left singular vectors
    in columns and d 1 x k descending, k = min(n, d): the one-sided Jacobi decomposition of the tall one of X and X^T
    (`RKit.tall_svd`: no Gram matrix is formed, so a small singular value keeps the digits squaring it would lose).
    With at least as many rows as features u is the decomposition's own orthogonal matrix; with fewer it is X^T v / d.
    The caller divides by d as it is, as scikit-learn does (sklearn/decomposition/_fastica.py `K = (u / d).T`: no floor
    under this word, unlike 'eigh'). One of the `nc` kept values being 0 (a constant feature kept as a component)
    leaves infinities, which scikit-learn's fit refuses in its first decorrelation (SciPy's eigh, "array must not
    contain infs or NaNs"): refused here in those words, before the iteration. A 0 among the values not kept is never
    used. The kit's own steps, once per fit (audit w768a)."""
    var tall = kit.c(xc) <= kit.r(xc)
    var a = xc
    if not tall:
        a = kit.transpose(xc)
    var raw = kit.tall_svd(a)
    if nc >= 1:
        var least = _entry_word(kit, raw[0], nc - 1)  # the least kept value (they descend): one word, once per fit
        if not (least >= Float64(_F32_TINY)):
            raise Error("ValueError: array must not contain infs or NaNs: FastICA with whiten_solver='svd' divides by "
                + "the singular values of the centered X, and value " + String(nc) + " of the " + String(nc)
                + " kept is 0; pass a smaller n_components, or whiten_solver='eigh', which raises it to a floor")
    if tall:
        return (kit.transpose(raw[1]), raw[0])
    var projected = kit.mm(a, raw[1], tb=True)
    return (kit.ew(OP_DIV, projected, raw[0]), raw[0])


def ica_fit_run[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    x: F32Ptr, n: Int, d: Int, nc: Int, whiten: Int, winit: F32Ptr, has_winit: Bool, seed: Int,
    algo: Int, fun: Int, max_iter: Int, alpha: Float64, tol: Float64, project: Bool,
    components_out: F32Ptr, mixing_out: F32Ptr, whitening_out: F32Ptr, mean_out: F32Ptr, sources_out: F32Ptr,
    loop_word: Int = 0, x_dev: Int = -1, unmixing_word: Int = 0, history: Int = 0,
    whiten_solver: Int = ICA_WHITEN_EIGH, floored_word: Int = 0,
) raises -> Int:
    """`_fit(X, project)`. whiten: 0 False, 1 'unit-variance', 2
    'arbitrary-variance'. Writes components (nc x d, or the unmixing matrix
    without whitening), mixing (its pseudo-inverse), whitening (nc x d; `whiten_solver` says by which
    decomposition, ICA_WHITEN_*) and mean (d) when whitening, and with
    `project` the sources (n x nc). `unmixing_word` (lane w520-s3a): when nonzero,
    the host address of nc x nc float32 words receiving W, the unmixing matrix the solve ends with (after the
    unit-variance rescale; scikit-learn's `_unmixing`, which `fastica` returns): the matrix the components are made
    from, copied once, no extra pass.
    Returns n_iter_. `loop_word`: when nonzero, the host address of one Int
    that receives the fixed-point loop's nanoseconds (`fit_loop_`). `floored_word` (audit w768a): when nonzero, the
    host address of one Int that receives 1 when 'eigh' raised an eigenvalue to its floor (scikit-learn's
    `degenerate_idx`, any of all the features' values, kept or not), which its caller tells the user."""
    # `x_dev` (lane vdf-scope-neural3): X's resident pool id (a fold the XDecomp member took on the device; the
    # caller owns it, not this kit's ledger), -1: the host X. Every kit step is on the device on a GPU binding
    # either way (RKit), so the route and the bits are the host-X route's.
    if x_dev >= 0 and not RES:
        raise Error("x_decomp: a resident X needs a GPU binding")
    var kit = RKit[E, D, RES]()
    try:
        var m = kit.add(Int(x) if x_dev < 0 else 0, x_dev, n, d)
        var xc: Int
        var x1: Int
        var k_mat = -1
        var mean = -1
        if whiten != 0:
            mean = kit_colmean(kit, m)
            xc = kit.ew(OP_SUB, m, mean)
            var u: Int
            var sv: Int
            if whiten_solver == ICA_WHITEN_SVD:  # one compare a fit (lane w768)
                var usv = _whiten_svd(kit, xc, nc)
                u = usv[0]
                sv = usv[1]
            else:
                var gram = kit.mm(xc, xc, ta=True)
                # lane n9-decomp-eigh-families: descending and resident (no w / V round trip)
                var eig = kit_eigh_desc[E, D, RES, X](kit, gram)
                if floored_word != 0:
                    # the least of the descending eigenvalues, one word, once per fit
                    var least = _entry_word(kit, eig[0], kit.c(eig[0]) - 1)
                    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=floored_word)[] = Int(least < _EV_FLOOR)
                var ev = kit.ew(OP_MAXS, eig[0], scalar=_EV_FLOOR)
                sv = kit.ew(OP_SQRT, ev)
                u = eig[1]
            var first = kit_rows(kit, u, 0, 1)
            var signs = kit.signs(first)
            u = kit.ew(OP_MUL, u, signs)
            var scaled = kit.ew(OP_DIV, u, sv)
            var scaled_t = kit.transpose(scaled)
            k_mat = kit_rows(kit, scaled_t, 0, nc)
            var projected = kit.mm(k_mat, xc, tb=True)
            x1 = kit.ew(OP_SCALE, projected, scalar=sqrt(Float64(n)))
        else:
            xc = m
            x1 = kit.transpose(m)
        var w_init: Int
        if not has_winit:
            w_init = kit_rand(kit, nc, nc, seed, _WINIT_STREAM, _WINIT_KIND)
        else:
            w_init = kit.add(Int(winit), -1, nc, nc)
        # `_solve`: W = Winit.copy(), solved in place on X1's host words
        var w = kit.copy_host(w_init)
        var loop = FitLoop.empty()
        # `history` (lane w530-t11b, store_history): the member's FitHistory, 0 none (the solve's old statements)
        var it = X.ica_solve(kit.ptr(x1), kit.ptr(w), nc, kit.r(x1), kit.c(x1), algo, fun, max_iter, alpha, tol, loop,
                             history)
        if loop_word != 0:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=loop_word)[] = loop.loop_ns
        var s: Int
        var comp: Int
        if whiten != 0:
            var wk = kit.mm(w, k_mat)
            s = kit.mm(xc, wk, tb=True)
            if whiten == 1:
                var smean = kit_colmean(kit, s)
                var spread = kit.ew(OP_SQDIFF, s, smean)
                var sums = kit.sum(spread, True)
                var var_ = kit.ew(OP_SCALE, sums, scalar=1.0 / Float64(n))
                var std = kit.ew(OP_SQRT, var_)
                s = kit.ew(OP_DIV, s, std)
                var std_t = kit.transpose(std)
                w = kit.ew(OP_DIV, w, std_t)
            comp = kit.mm(w, k_mat)
            kit.copy_out(k_mat, whitening_out, nc * d)
            kit.copy_out(mean, mean_out, d)
        else:
            s = kit.mm(m, w, tb=True)
            comp = w
        var comp_count = kit.r(comp) * kit.c(comp)
        kit.copy_out(comp, components_out, comp_count)
        if unmixing_word != 0:
            # lane w520-s3a: W itself (scikit-learn's `_unmixing`), the nc x nc matrix `comp` is W K of (W without
            # whitening), copied once
            kit.copy_out(w, F32Ptr(unsafe_from_address=unmixing_word), nc * nc)
        var mixing = kit_pinv_rows[E, D, RES, X](kit, comp)
        var mixing_count = kit.r(mixing) * kit.c(mixing)
        kit.copy_out(mixing, mixing_out, mixing_count)
        if project:
            var s_count = kit.r(s) * kit.c(s)
            kit.copy_out(s, sources_out, s_count)
        kit.close()
        return it
    except error:
        kit.close()
        raise error^


def ica_project_run[E: Exec, D: RDev, RES: Bool](
    x: F32Ptr, n: Int, width: Int, inverse: Bool, matrix: F32Ptr, rows: Int, mean: F32Ptr, whiten: Bool,
    out_buf: F32Ptr, x_dev: Int = -1,
) raises:
    """transform: (X - mean_) components_^T (rows x width components); or
    inverse_transform: X mixing_^T (+ mean_), mixing_ rows x width."""
    # `x_dev` (lane vdf-scope-neural3): X's resident pool id (a fold the XDecomp member took on the device; the
    # caller owns it, not this kit's ledger), -1: the host X. Every kit step is on the device on a GPU binding
    # either way (RKit), so the route and the bits are the host-X route's.
    if x_dev >= 0 and not RES:
        raise Error("x_decomp: a resident X needs a GPU binding")
    var kit = RKit[E, D, RES]()
    try:
        var m = kit.add(Int(x) if x_dev < 0 else 0, x_dev, n, width)
        var b = kit.add(Int(matrix), -1, rows, width)
        var y: Int
        if not inverse:
            if whiten:
                var mu = kit.add(Int(mean), -1, 1, width)
                m = kit.ew(OP_SUB, m, mu)
            y = kit.mm(m, b, tb=True)
        else:
            y = kit.mm(m, b, tb=True)
            if whiten:
                var mu = kit.add(Int(mean), -1, 1, rows)
                y = kit.ew(OP_ADD, y, mu)
        var y_count = kit.r(y) * kit.c(y)
        kit.copy_out(y, out_buf, y_count)
        kit.close()
    except error:
        kit.close()
        raise error^
