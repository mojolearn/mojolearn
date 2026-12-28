# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Dictionary learning's loops in Mojo (lane py-runtime-b, 2026-10-05):
`_expansion_decomp._dict_learning` and MiniBatchDictionaryLearning.fit's
step loop, with `_sparse_encode` (lasso_lars, lasso_cd, lars, omp,
threshold), `_update_dict`, `_resample_atom` and `_cost`, statement for
statement on `Kit[E]`: the same cells, row solvers, draws (40 + 2c,
41 + 2c), broadcast modes and float32 scalars, and Python's float64 cost,
forgetting factor and convergence tests in the same order. So the IDENTICAL
words are the Python driver's; x_decomp/dictl_dev.mojo is the same driver
text on DKit (with the FAST fused atom update where Python took it)."""
from std.math import sqrt
from checks.numerics import identical_mul64
from x_decomp.cells import F32Ptr, mul
from x_decomp.exec_trait import Exec
from x_decomp.kit import (
    Kit, Mat, OP_ABS, OP_ADD, OP_DIV, OP_MAXS, OP_SCALE, OP_SOFT, OP_SQ, OP_SQDIFF, OP_SQRT, OP_SUB, mat_from,
)

#: `_SPARSE_ALGOS` codes
comptime ENC_LASSO_LARS = 0
comptime ENC_LASSO_CD = 1
comptime ENC_LARS = 2
comptime ENC_OMP = 3
comptime ENC_THRESHOLD = 4


struct DlArgs(Copyable, Movable):
    var algo: Int
    var alpha: Float64
    var max_iter: Int
    var tol: Float64
    var enc_iter: Int
    var pos_dict: Bool
    var pos_code: Bool
    var seed: Int
    var nnz: Int
    var max_no_imp: Int

    def __init__(out self, algo: Int, alpha: Float64, max_iter: Int, tol: Float64, enc_iter: Int, pos_dict: Bool,
                 pos_code: Bool, seed: Int, nnz: Int, max_no_imp: Int):
        self.algo = algo
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.enc_iter = enc_iter
        self.pos_dict = pos_dict
        self.pos_code = pos_code
        self.seed = seed
        self.nnz = nnz
        self.max_no_imp = max_no_imp


def _enc_nnz(m: Int, kc: Int, nnz: Int) -> Int:
    """`n_nonzero_coefs or min(max(m / 10, 1), kc)`, then int()."""
    if nnz >= 0:
        return nnz
    var t = Float64(m) / 10
    if 1.0 > t:
        t = 1.0
    if Float64(kc) < t:
        t = Float64(kc)
    return Int(t)


# ---- driver (the same text on DKit in x_decomp/dictl_dev.mojo)
def sparse_encode[E: Exec](mut k: Kit[E], X: Mat, D: Mat, algo: Int, alpha: Float64, nnz: Int, init: Mat,
                           has_init: Bool, max_iter: Int, positive: Bool) raises -> Mat:
    """`_sparse_encode` (alpha given)."""
    var n = X.r
    var m = X.c
    var kc = D.r
    if algo == ENC_LARS:
        return k.lars_rows(k.mm(D, D, False, True), k.mm(X, D, False, True), m, _enc_nnz(m, kc, nnz))
    var Q = k.mm(X, D, False, True)
    if algo == ENC_THRESHOLD:
        var code = k.ew1(OP_SOFT, Q, alpha)
        if positive:
            return k.ew1(OP_MAXS, code, 0.0)
        return code^
    var G = k.mm(D, D, False, True)
    if algo == ENC_OMP:
        return k.omp_rows(G, Q, _enc_nnz(m, kc, nnz))
    var W = k.copy(init) if (algo == ENC_LASSO_CD and has_init) else k.zeros(n, kc)
    k.lasso_rows(G, Q, W, alpha, max_iter, 1e-8, positive)
    return W^


def resample_atom[E: Exec](mut k: Kit[E], Y: Mat, seed: Int, c: Int) raises -> Mat:
    """`_resample_atom`."""
    var u = k.word(k.rand(1, 1, seed, 40 + 2 * c, 0))
    var idx = min(Int(u * Float64(Y.r)), Y.r - 1)
    var row = k.rows(Y, idx, idx + 1)
    var mean = k.ew1(OP_SCALE, k.total(row), 1.0 / Float64(row.c))
    var std = k.word(k.ew1(OP_SQRT, k.ew1(OP_SCALE, k.total(k.ew2(OP_SQDIFF, row, mean)), 1.0 / Float64(row.c)), 0.0))
    # lane n10-dictl-arima-loops (2026-11-09): the scale is ONE float32
    # product, mul(0.01f, std or 1), as the device's resample kernel takes it
    # (x_decomp/dictl_resample.mojo; no float64 on Apple GPUs); it was the
    # float64 product rounded to float32 (bits of a resampled atom only)
    var sel = Float32(std) if std != 0.0 else Float32(1.0)
    var noise = k.ew1(OP_SCALE, k.rand(1, row.c, seed, 41 + 2 * c, 1), Float64(mul(Float32(0.01), sel)))
    return k.ew2(OP_ADD, row, noise)


def update_dict[E: Exec](mut k: Kit[E], D: Mat, Y: Mat, code: Mat, A: Mat, B: Mat, positive: Bool, seed: Int,
                         mut counter: Int, mut code_out: Mat, mut zeroed: Bool) raises -> Mat:
    """`_update_dict(k, D, Y, code, A, B, positive, seed, counter)`: the new
    D returned; when an atom is resampled, code_out is code with its column
    zeroed (zeroed set)."""
    var nc = D.r
    var dg = k.diag(A)
    var used = k.count_gt(dg, 1e-6)
    zeroed = False
    if not positive and D.r * D.c > 0 and used == nc:
        var Dn = k.zeros(0, 0)
        if k.dict_fused(D, A, B, Dn):
            return Dn^
    var Dm = k.copy(D)
    for j in range(nc):  # small-loop(nc: atoms): sklearn's atom order, each a chain of kit cells
        var ajj = k.cols(dg, j, j + 1)
        var row: Mat
        if used == nc or k.word(ajj) > 1e-6:
            var upd = k.ew2(OP_SUB, k.vec_t(k.cols(B, j, j + 1)), k.mm(k.rows(A, j, j + 1), Dm, False, False))
            row = k.ew2(OP_ADD, k.rows(Dm, j, j + 1), k.ew2(OP_DIV, upd, ajj))
        else:
            row = resample_atom(k, Y, seed, counter)
            counter += 1
            if not zeroed:
                code_out = k.copy(code)
                zeroed = True
            k.fill0(code_out, j, code_out.c, code_out.r)
        if positive:
            row = k.ew1(OP_MAXS, row, 0.0)
        var nrm = k.ew1(OP_SQRT, k.total(k.ew1(OP_SQ, row, 0.0)), 0.0)
        row = k.ew2(OP_DIV, row, k.ew1(OP_MAXS, nrm, 1.0))
        k.place_row(Dm, row, j)
    return Dm^


def cost[E: Exec](mut k: Kit[E], X: Mat, code: Mat, D: Mat, alpha: Float64) raises -> Float64:
    """`_cost`."""
    var r = k.word(k.total(k.ew2(OP_SQDIFF, X, k.mm(code, D, False, False))))
    var l1 = k.word(k.total(k.ew1(OP_ABS, code, 0.0)))
    # pinned products (contraction census, lane w95-census-a): sklearn's `0.5 * r + alpha * l1`, two roundings
    # then the add on every column; dictl_dev.mojo spells its cost words the same way
    return identical_mul64(0.5, r) + identical_mul64(alpha, l1)


def dict_learning_loop[E: Exec](mut k: Kit[E], X: Mat, mut code: Mat, mut D: Mat, a: DlArgs,
                                mut errors: List[Float64]) raises -> Int:
    """`_dict_learning`'s loop: code and D replaced, errors appended; returns ii."""
    var counter = 0
    var ii = 0
    for i in range(1, a.max_iter + 1):
        ii = i
        code = sparse_encode(k, X, D, a.algo, a.alpha, a.nnz, code, True, a.enc_iter, a.pos_code)
        var A = k.mm(code, code, True, False)
        var B = k.mm(X, code, True, False)
        var code2 = k.zeros(0, 0)
        var zeroed = False
        D = update_dict(k, D, X, code, A, B, a.pos_dict, a.seed, counter, code2, zeroed)
        if zeroed:
            code = code2^
        errors.append(cost(k, X, code, D, a.alpha))
        var ne = len(errors)
        if ne > 1 and errors[ne - 2] - errors[ne - 1] < a.tol * errors[ne - 1]:
            break
    return ii


def minibatch_step[E: Exec](mut k: Kit[E], Xb: Mat, D: Mat, mut A: Mat, mut B: Mat, a: DlArgs, st: Int,
                            mut counter: Int, mut code: Mat) raises -> Mat:
    """ONE BODY of a mini-batch step (scikit-learn's `MiniBatchDictionaryLearning._minibatch_step`; lane w520-s3,
    2026-12-20: moved out of `minibatch_loop` so `partial_fit` runs the same statements): the batch Xb coded on D
    (`code` receives it), the inner statistics A (nc x nc) and B (m x nc) forgotten by step `st`'s factor and
    updated in place (`_update_inner_stats`, the batch size Xb's rows), then the new D returned (`_update_dict`,
    `counter` the resample count, advanced when an atom is resampled). The caller keeps D: the loop's cost and its
    dictionary change read it."""
    var b_n = Xb.r
    var none = k.zeros(0, 0)
    code = sparse_encode(k, Xb, D, a.algo, a.alpha, -1, none, False, a.enc_iter, a.pos_code)
    var theta = (st + 1) * b_n if st < b_n - 1 else b_n * b_n + st + 1 - b_n
    var beta = Float64(theta + 1 - b_n) / Float64(theta + 1)
    A = k.ew2(OP_ADD, k.ew1(OP_SCALE, A, beta), k.ew1(OP_SCALE, k.mm(code, code, True, False), 1.0 / Float64(b_n)))
    B = k.ew2(OP_ADD, k.ew1(OP_SCALE, B, beta), k.ew1(OP_SCALE, k.mm(Xb, code, True, False), 1.0 / Float64(b_n)))
    var code2 = k.zeros(0, 0)
    var zeroed = False
    return update_dict(k, D, Xb, code, A, B, a.pos_dict, a.seed, counter, code2, zeroed)


def minibatch_loop[E: Exec](mut k: Kit[E], Xt: Mat, mut D: Mat, mut A: Mat, mut B: Mat, mut counter: Int,
                            a: DlArgs, bs: Int, n_steps: Int) raises -> Int:
    """MiniBatchDictionaryLearning.fit's step loop over Xt (the shuffled
    rows): D replaced; A (nc x nc), B (m x nc) and `counter` the inner statistics and the resample count the caller
    starts (zeros and 0 for a fit) and keeps (scikit-learn's `_A`, `_B`, which `partial_fit` continues from).
    Returns the number of steps taken (step + 1)."""
    var n = Xt.r
    var m = Xt.c
    var nc = D.r
    var nb = n // bs + (1 if n % bs != 0 else 0)
    var ewa = 0.0
    var have_ewa = False
    var ewa_min = 0.0
    var have_min = False
    var no_imp = 0
    var step = -1
    for st in range(n_steps):
        step = st
        var bi = st % nb
        var a0 = bi * bs
        var b0 = min(a0 + bs, n)
        var Xb = k.rows(Xt, a0, b0)
        var b_n = Xb.r
        var old = k.copy(D)
        var code = k.zeros(0, 0)
        D = minibatch_step(k, Xb, old, A, B, a, st, counter, code)
        var c = cost(k, Xb, code, old, a.alpha) / Float64(b_n)
        var s1 = st + 1
        var lim = Float64(n) / Float64(b_n)
        if not (lim < 100.0):
            lim = 100.0
        if Float64(s1) <= lim:
            continue
        if not have_ewa:
            ewa = c
            have_ewa = True
        else:
            var al = Float64(b_n) / Float64(n + 1)
            if 1.0 < al:
                al = 1.0
            ewa = identical_mul64(ewa, 1 - al) + identical_mul64(c, al)
        var diff = sqrt(k.word(k.total(k.ew2(OP_SQDIFF, D, old)))) / Float64(nc)
        if a.tol > 0 and diff <= a.tol:
            break
        if not have_min or ewa < ewa_min:
            no_imp = 0
            ewa_min = ewa
            have_min = True
        else:
            no_imp += 1
        if a.max_no_imp >= 0 and no_imp >= a.max_no_imp:
            break
    _ = m
    return step + 1
# ---- end driver


def dict_learning_run[E: Exec](
    px: F32Ptr, pc: F32Ptr, pd: F32Ptr, pe: MutPointer[Float64, MutUntrackedOrigin], n: Int, m: Int, nc: Int, a: DlArgs,
    mut ne: Int,
) raises -> Int:
    """x (n x m); code (n x nc) and d (nc x m) the starts, replaced; pe
    (max_iter float64) the costs. Returns ii; ne takes the errors written."""
    if nc < 1 or n * m > 2147483647 or n * nc > 2147483647 or nc * m > 2147483647:
        raise Error("x_decomp: dict learning shape out of range")
    var k = Kit[E]()
    var C = mat_from(pc, n, nc)
    var D = mat_from(pd, nc, m)
    var el = List[Float64]()
    var ii = dict_learning_loop(k, mat_from(px, n, m), C, D, a, el)
    for i in range(n * nc):
        pc.unsafe_store(i, C.d[i])
    for i in range(nc * m):
        pd.unsafe_store(i, D.d[i])
    ne = len(el)
    for i in range(ne):
        pe.unsafe_store(i, el[i])
    return ii


def minibatch_run[E: Exec](
    px: F32Ptr, pd: F32Ptr, pa: Int, pb: Int, pcounter: Int, n: Int, m: Int, nc: Int, bs: Int, n_steps: Int,
    a: DlArgs,
) raises -> Int:
    """x (n x m) the (shuffled) rows; d (nc x m) the start, replaced; the inner statistics the fit ends with
    written to pa (nc x nc float32), pb (m x nc float32) and the resample count to the int64 word pcounter (each
    skipped when its address is 0: MiniBatchSparsePCA keeps none). Returns the steps taken."""
    if nc < 1 or bs < 1 or n * m > 2147483647 or nc * m > 2147483647:
        raise Error("x_decomp: minibatch dict shape out of range")
    var k = Kit[E]()
    var D = mat_from(pd, nc, m)
    var A = k.zeros(nc, nc)
    var B = k.zeros(m, nc)
    var counter = 0
    var steps = minibatch_loop(k, mat_from(px, n, m), D, A, B, counter, a, bs, n_steps)
    for i in range(nc * m):
        pd.unsafe_store(i, D.d[i])
    _minibatch_stats_out(A, B, counter, pa, pb, pcounter, nc, m)
    return steps


def _minibatch_stats_out(A: Mat, B: Mat, counter: Int, pa: Int, pb: Int, pcounter: Int, nc: Int, m: Int):
    """The inner statistics and the resample count into the caller's words (an address 0 skips that one)."""
    if pa != 0:
        var dst = F32Ptr(unsafe_from_address=pa)
        for i in range(nc * nc):
            dst.unsafe_store(i, A.d[i])
    if pb != 0:
        var dst = F32Ptr(unsafe_from_address=pb)
        for i in range(m * nc):
            dst.unsafe_store(i, B.d[i])
    if pcounter != 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pcounter)[unsafe_offset=0] = counter


def minibatch_partial_run[E: Exec](
    px: F32Ptr, pd: F32Ptr, pa: F32Ptr, pb: F32Ptr, pcounter: Int, n: Int, m: Int, nc: Int, step: Int, a: DlArgs,
) raises -> Int:
    """MiniBatchDictionaryLearning.partial_fit's one step (lane w520-s3, 2026-12-20; scikit-learn's `partial_fit`:
    `_minibatch_step(X, dictionary, random_state, self.n_steps_)`): x (n x m) the whole batch, in order; d (nc x m),
    a (nc x nc), b (m x nc) the dictionary and the inner statistics, read and replaced; the int64 word pcounter the
    resample count, read and advanced; `step` the steps taken before (n_steps_). The same statements as a fit's step
    (`minibatch_step`). Returns 1."""
    if nc < 1 or n < 1 or n * m > 2147483647 or nc * m > 2147483647 or m * nc > 2147483647:
        raise Error("x_decomp: minibatch dict shape out of range")
    var k = Kit[E]()
    var D = mat_from(pd, nc, m)
    var A = mat_from(pa, nc, nc)
    var B = mat_from(pb, m, nc)
    var counter = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pcounter)[unsafe_offset=0]
    var code = k.zeros(0, 0)
    var Dn = minibatch_step(k, mat_from(px, n, m), D, A, B, a, step, counter, code)
    for i in range(nc * m):
        pd.unsafe_store(i, Dn.d[i])
    _minibatch_stats_out(A, B, counter, Int(pa), Int(pb), pcounter, nc, m)
    return 1
