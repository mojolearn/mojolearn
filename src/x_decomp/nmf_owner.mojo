# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`NMF.fit_transform` / `fit` / `transform` as ONE native operation each
(lane mca2-decomp-a, 2026-10-22): the steps `_expansion_decomp.NMF._validate`
(the negativity count), `_init` (with `_thin_svd`), `_fit_transform`,
`_solve` and `_err` sequenced from Python with the decomp kit, on `RKit`
(x_decomp/decomp_owner_kit.mojo): the same entries' typed bodies, operands,
broadcast modes, float32 scalars, Philox streams and the same binary64
scalar arithmetic CPython performed (xmean / nc, the regularization the
caller passes, the loss sums), the solver loops the binding's
`x_decomp_nmf_solve` / `x_decomp_nmf_nndsvd` run (`DecompDev`)."""
from std.math import sqrt

from x_decomp.cells import F32Ptr, OP_ADD
from x_decomp.exec_trait import Exec
from checks.numerics import identical_mul64
from x_decomp.nmf import NMF_ZEROS, NmfArgs
from core.fit_loop_clock import FitLoop
from x_decomp.pca_randomized import RDev, RKit
from x_decomp.decomp_owner_kit import (
    DecompDev, OP_ABS, OP_ADDS, OP_DIV, OP_EXP, OP_GTS, OP_LOGS, OP_MAXS, OP_MUL, OP_SCALE, OP_SELECT, OP_SQDIFF, OP_SQRT,
    kit_rand, kit_rows,
)

#: the init codes the caller passes (x_decomp/nmf_words.mojo: moved unchanged, split-stack-linalg 2026-12-08)
from x_decomp.nmf_words import (
    NMF_INIT_RANDOM, NMF_INIT_NNDSVD, NMF_INIT_NNDSVDA, NMF_INIT_NNDSVDAR, NMF_INIT_GIVEN, NMF_TRANSFORM,
)
#: `_F32_EPS` and the smallest normal float32 (`_err`'s floors)
comptime _F32_EPS = 1.1920928955078125e-07
comptime _F32_TINY = 1.1754943508222875e-38


def _scaled_total[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], a: Int, scale: Float64) raises -> Float64:
    """`k.ew("scale", k.total(A), s=scale).s[0]`."""
    var total_value = kit.total(a)
    var total = kit.constant(Float32(total_value))
    var scaled = kit.ew(OP_SCALE, total, scalar=scale)
    return kit.word(scaled)


def _any_negative[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], m: Int) raises -> Bool:
    """`_any_negative(M)`: the count of x < 0 (as -x > 0) through the cells."""
    if kit.r(m) * kit.c(m) == 0:
        return False
    var negated = kit.ew(OP_SCALE, m, scalar=-1.0)
    var flags = kit.ew(OP_GTS, negated, scalar=0.0)
    return kit.total(flags) > 0


def _check_start[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], a: Int, name: String) raises:
    """scikit-learn's `_check_init` of a given W or H (NMF's and MiniBatchNMF's), its shape being the member's to
    check: no negative value, not all zeros."""
    if _any_negative(kit, a):
        raise Error("ValueError: Negative values in data passed to NMF (input " + name + ")")
    if kit.total(a) == 0:
        raise Error("ValueError: Array passed to NMF (input " + name + ") is full of zeros.")


def _nonfinite_or_negative[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], m: Int) raises -> Int:
    """X's finite test and `_any_negative` in the one total the negativity
    count reads anyway (lane a8d-device-x-decomp-manifold): the count of
    x < 0 plus x * 0, which is 0 for a finite word and NaN for a NaN or an
    infinity, so the total is NaN exactly when X is not finite (-> 1), else
    the count (-> 2 when positive, 0 otherwise). Two more cells over X, no
    host scan and no extra synchronisation."""
    if kit.r(m) * kit.c(m) == 0:
        return 0
    var negated = kit.ew(OP_SCALE, m, scalar=-1.0)
    var flags = kit.ew(OP_GTS, negated, scalar=0.0)
    var zeroed = kit.ew(OP_SCALE, m, scalar=0.0)
    var tagged = kit.ew(OP_ADD, flags, zeroed)
    var total = kit.total(tagged)
    if total != total:
        return 1
    return 2 if total > 0 else 0


def _thin_svd[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], x: Int, nc: Int, u_based: Bool
) raises -> Tuple[Int, Int, Int]:
    """`_thin_svd(k, X, nc, u_based)`: (U, S, Vt) with svd_flip's signs."""
    var n = kit.r(x)
    var d = kit.c(x)
    var u: Int
    var s: Int
    var vt: Int
    if d <= n:
        var raw = kit.tall_svd(x)
        s = kit.columns(raw[0], 0, nc)
        vt = kit_rows(kit, raw[1], 0, nc)
        var xv = kit.mm(x, vt, tb=True)
        u = kit.ew(OP_DIV, xv, s)
    else:
        var xt = kit.transpose(x)
        var raw = kit.tall_svd(xt)
        s = kit.columns(raw[0], 0, nc)
        var ut = kit_rows(kit, raw[1], 0, nc)
        u = kit.transpose(ut)
        var ux = kit.mm(u, x, ta=True)
        var st = kit.transpose(s)
        vt = kit.ew(OP_DIV, ux, st)
    if u_based:
        var sg = kit.absmax_signs(u, True)
        u = kit.ew(OP_MUL, u, sg)
        var sgt = kit.transpose(sg)
        vt = kit.ew(OP_MUL, vt, sgt)
    else:
        var sg = kit.absmax_signs(vt, False)
        var sgt = kit.transpose(sg)
        u = kit.ew(OP_MUL, u, sgt)
        vt = kit.ew(OP_MUL, vt, sg)
    return (u, s, vt)


def _random_abs[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], rows: Int, cols: Int, seed: Int, stream: Int, scale: Float64
) raises -> Int:
    # k.ew("scale", k.ew("abs", k.rand(rows, cols, seed, stream, 1)), s=scale)
    var drawn = kit_rand(kit, rows, cols, seed, stream, 1)
    var absolute = kit.ew(OP_ABS, drawn)
    return kit.ew(OP_SCALE, absolute, scalar=scale)


def _init[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    mut kit: RKit[E, D, RES], m: Int, nc: Int, init: Int, seed: Int
) raises -> Tuple[Int, Int]:
    """`NMF._init(k, M, nc, init)`: (W n x nc, H nc x d)."""
    var n = kit.r(m)
    var d = kit.c(m)
    var xmean = _scaled_total(kit, m, 1.0 / Float64(n * d))
    if init == NMF_INIT_RANDOM:
        var avg = sqrt(xmean / Float64(nc))
        var h = _random_abs(kit, nc, d, seed, 10, avg)
        var w = _random_abs(kit, n, nc, seed, 11, avg)
        return (w, h)
    var svd = _thin_svd(kit, m, nc, n >= d)
    var u = svd[0]
    var s = svd[1]
    var vt = svd[2]
    var w = kit.zeros(n, nc)
    var h = kit.zeros(nc, d)
    var r = kit.r(s) * kit.c(s)
    _ = X.nmf_nndsvd(kit.ptr(u), kit.ptr(s), kit.ptr(vt), kit.ptr(w), kit.ptr(h), n, d, r, nc)
    _ = vt  # keep the Python object alive through the native call above
    _ = u  # keep the Python object alive through the native call above
    var z = kit.zeros(1, 1)
    var lo: Float64 = 1e-6
    var hi: Float64 = 1e-13
    var floor = lo - hi
    w = kit.ew(OP_SELECT, w, w, z, scalar=floor)
    h = kit.ew(OP_SELECT, h, h, z, scalar=floor)
    if init == NMF_INIT_NNDSVDA:
        var fill_w = kit.constant(Float32(xmean))
        w = kit.ew(OP_SELECT, w, w, fill_w, scalar=0.0)
        var fill_h = kit.constant(Float32(xmean))
        h = kit.ew(OP_SELECT, h, h, fill_h, scalar=0.0)
    elif init == NMF_INIT_NNDSVDAR:
        var spread = abs(xmean) / 100.0
        var rw = _random_abs(kit, n, nc, seed, 12, spread)
        var rh = _random_abs(kit, nc, d, seed, 13, spread)
        w = kit.ew(OP_SELECT, w, w, rw, scalar=0.0)
        h = kit.ew(OP_SELECT, h, h, rh, scalar=0.0)
    return (w, h)


def _pow_pos[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], a: Int, p: Float64) raises -> Int:
    """x_decomp/nmf.mojo `nmf_pow_pos` on this kit: a^p for an a clamped above 0."""
    var logs = kit.ew(OP_LOGS, a, scalar=_F32_TINY)
    var scaled = kit.ew(OP_SCALE, logs, scalar=p)
    return kit.ew(OP_EXP, scaled)


def _err_beta[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], m: Int, product: Int, wh: Int, keep: Int, beta: Float64
) raises -> Float64:
    """`_err` of a beta that has no name: x_decomp/nmf.mojo `_beta_words`' three sums, combined in binary64 as the
    named losses' are (`product` W H, `wh` it clamped at EPSILON, `keep` X > EPSILON)."""
    var kept = kit.ew(OP_MUL, m, keep)
    var powered = _pow_pos(kit, kept, beta)
    powered = kit.ew(OP_SELECT, kept, powered, kept, scalar=0.0)
    var own = kit.total(powered)
    var weights = _pow_pos(kit, wh, beta - 1.0)
    var crossed = kit.ew(OP_MUL, kept, weights)
    var cross = kit.total(crossed)
    var whole = _pow_pos(kit, product, beta)
    whole = kit.ew(OP_SELECT, product, whole, product, scalar=0.0)
    var fitted = kit.total(whole)
    # the two products pinned: a bare one could fuse into the sum on one host architecture and not on another
    var res = own - identical_mul64(beta, cross) + identical_mul64(beta - 1.0, fitted)
    res = res / identical_mul64(beta, beta - 1.0)
    return sqrt(2.0 * res) if res > 0 else 0.0


def _any_zero[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], m: Int) raises -> Bool:
    """Whether a non-negative X holds a zero: the count of x > 0 less one per word, below 0 exactly then."""
    if kit.r(m) * kit.c(m) == 0:
        return False
    var positive = kit.ew(OP_GTS, m, scalar=0.0)
    var short = kit.ew(OP_ADDS, positive, scalar=-1.0)
    return kit.total(short) < 0


def _err[E: Exec, D: RDev, RES: Bool](mut kit: RKit[E, D, RES], m: Int, w: Int, h: Int, beta: Float64) raises -> Float64:
    """`NMF._err`: the beta-divergence reconstruction error."""
    if beta == 2.0:
        var wh = kit.mm(w, h)
        var spread = kit.ew(OP_SQDIFF, m, wh)
        var total_value = kit.total(spread)
        var total = kit.constant(Float32(total_value))
        var root = kit.ew(OP_SQRT, total)
        return kit.word(root)
    var product = kit.mm(w, h)
    var wh = kit.ew(OP_MAXS, product, scalar=_F32_EPS)
    var keep = kit.ew(OP_GTS, m, scalar=_F32_EPS)
    if beta != 1.0 and beta != 0.0:
        return _err_beta(kit, m, product, wh, keep, beta)
    var ratio = kit.ew(OP_DIV, m, wh)
    var res: Float64
    if beta == 1.0:
        var cw = kit.sum(w, True)
        var rh = kit.sum(h, False)
        var cross = kit.mm(cw, rh)
        var sum_wh = kit.word(cross)
        var logs = kit.ew(OP_LOGS, ratio, scalar=_F32_TINY)
        var weighted = kit.ew(OP_MUL, m, logs)
        var kept = kit.ew(OP_MUL, weighted, keep)
        var xlog = kit.total(kept)
        var mk = kit.ew(OP_MUL, m, keep)
        var xs = kit.total(mk)
        res = xlog + sum_wh - xs
    else:
        var dk = kit.ew(OP_MUL, ratio, keep)
        var dsum = kit.total(dk)
        var logs = kit.ew(OP_LOGS, ratio, scalar=_F32_TINY)
        var lk = kit.ew(OP_MUL, logs, keep)
        var lsum = kit.total(lk)
        res = dsum - Float64(kit.r(m) * kit.c(m)) - lsum
    return sqrt(2.0 * res) if res > 0 else 0.0


def nmf_run[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    x: F32Ptr, n: Int, d: Int, nc: Int, init: Int, w_in: F32Ptr, h_in: F32Ptr, seed: Int, solver: Int,
    a: NmfArgs, w_out: F32Ptr, h_out: F32Ptr, finite_word: Int = 0, loop_word: Int = 0, x_dev: Int = -1,
) raises -> Tuple[Int, Float64]:
    """One NMF operation on x (n x d): `init` NMF_INIT_* (fit_transform,
    H updated, the reconstruction error returned) or NMF_TRANSFORM (H =
    h_in fixed). W (n x nc) and H (nc x d) written; returns (n_iter_, err).
    `finite_word` (lane a8d): when nonzero, the host address of one Int32
    that receives X's finite status word, taken in the negativity total
    (`_nonfinite_or_negative`); a flagged X stops the operation there
    (nothing written, (0, 0.0) returned; the door refuses). `loop_word`:
    when nonzero, the host address of one Int that receives the solver
    loop's nanoseconds (core/fit_loop_clock.mojo; the fit's `fit_loop_`).
    `x_dev` (lane vdf-scope-neural4): X's resident pool id (a fold the XDecomp
    member took on the device; the caller owns it, not this kit's ledger), -1:
    the host X at x.

    THE SOLVE READS X WHERE IT IS (lane vdf-scope-neural4). On a GPU binding the
    negativity test already leaves X on the device (the kit's first cell uploads
    a host X once); the solver then reads that device X in place
    (`DecompDev.nmf_solve_pool`). Before, `kit.ptr(m)` downloaded X back to the
    host and the device solver uploaded it again, so a resident X made two
    copies and a host X three. Same cells on the same words, so the same bits
    as the host column (which solves on X's host words as before)."""
    if x_dev >= 0 and not RES:
        raise Error("x_decomp: a resident X needs a GPU binding")
    var kit = RKit[E, D, RES]()
    try:
        var m = kit.add(Int(x) if x_dev < 0 else 0, x_dev, n, d)
        if finite_word != 0:
            var verdict = _nonfinite_or_negative(kit, m)
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] = Int32(1 if verdict == 1 else 0)
            if verdict == 1:
                kit.close()
                return (0, 0.0)
            if verdict == 2:
                raise Error("Negative values in data passed to NMF (input X)")
        elif _any_negative(kit, m):
            raise Error("Negative values in data passed to NMF (input X)")
        if a.beta <= 0.0 and _any_zero(kit, m):
            raise Error(NMF_ZEROS)
        var w: Int
        var h: Int
        if init == NMF_INIT_GIVEN:
            w = kit.add(Int(w_in), -1, n, nc)
            h = kit.add(Int(h_in), -1, nc, d)
            _check_start(kit, h, "H")
            _check_start(kit, w, "W")
        elif init == NMF_TRANSFORM:
            h = kit.add(Int(h_in), -1, nc, d)
            if solver == 1:
                var xmean = _scaled_total(kit, m, 1.0 / Float64(n * d))
                # k.const(sqrt(xmean / nc), n, nc): every word the float32
                # start (0 + start is exact), filled by one cell
                var start = Float64(Float32(sqrt(xmean / Float64(nc))))
                var blank = kit.zeros(n, nc)
                w = kit.ew(OP_ADDS, blank, scalar=start)
            else:
                w = kit.zeros(n, nc)
        else:
            var started = _init[E, D, RES, X](kit, m, nc, init, seed)
            w = started[0]
            h = started[1]
        # `_solve`: host copies of W and H solved in place, on X where it is
        # (the device X on a GPU binding, else X's host words)
        var x_resident = False
        var w_dev = -1
        comptime if RES:
            x_resident = kit.mats[m].dev >= 0 and n * d > 0
            # lane w1042: W asked into a hand-off slot (a negative `w_out`) is solved in this kit's own device matrix,
            # which the error below and `copy_out` then read: neither its start nor its answer comes to the host
            if Int(w_out) < 0 and x_resident:
                w_dev = kit.device(w)
        var ws = w if w_dev >= 0 else kit.copy_host(w)
        var hs = kit.copy_host(h)
        var loop = FitLoop.empty()
        var it: Int
        if w_dev >= 0:
            var x_dev = kit.mats[m].dev
            var unread = kit.zeros(1, 1)
            it = X.nmf_solve_pool(x_dev, kit.ptr(unread), kit.ptr(hs), n, d, nc, solver, a, loop, w_dev)
        elif x_resident:
            # the pool id read first: `kit.ptr` borrows the kit mutably in the same call
            var x_dev = kit.mats[m].dev
            it = X.nmf_solve_pool(x_dev, kit.ptr(ws), kit.ptr(hs), n, d, nc, solver, a, loop, -1)
        else:
            it = X.nmf_solve(kit.ptr(m), kit.ptr(ws), kit.ptr(hs), n, d, nc, solver, a, loop)
        if loop_word != 0:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=loop_word)[] = loop.loop_ns
        var err = Float64(0.0)
        if init != NMF_TRANSFORM:
            err = _err(kit, m, ws, hs, a.beta)
        kit.copy_out(ws, w_out, n * nc)
        kit.copy_out(hs, h_out, nc * d)
        kit.close()
        return (it, err)
    except error:
        kit.close()
        raise error^


def nmf_inverse_run[E: Exec, D: RDev, RES: Bool](
    w: F32Ptr, n: Int, nc: Int, h: F32Ptr, d: Int, out_buf: F32Ptr, w_dev: Int = -1,
) raises:
    """`inverse_transform`: W components_ (n x d). `w_dev`: W's resident pool
    id (read in place, the caller's), -1: the host W at w."""
    if w_dev >= 0 and not RES:
        raise Error("x_decomp: a resident X needs a GPU binding")
    var kit = RKit[E, D, RES]()
    try:
        var wm = kit.add(Int(w) if w_dev < 0 else 0, w_dev, n, nc)
        var hm = kit.add(Int(h), -1, nc, d)
        var y = kit.mm(wm, hm)
        kit.copy_out(y, out_buf, n * d)
        kit.close()
    except error:
        kit.close()
        raise error^
