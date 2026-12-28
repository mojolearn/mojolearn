# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SGDClassifier's and SGDRegressor's fit on the host column (the CPU-only install and the host binding,
bindings/_mojolearn_x_linear_host.mojo, through x_linear/dispatch_host.mojo
`fit_dispatch`).

lane debt-host-call (2026-10-21): these functions moved here verbatim out of
x_linear/sgd.mojo, which the device binding imports, because their row passes
run on the host thread pool (`par_rows`, x_linear/ops.mojo) and no
GPU-reachable module calls host threads (the x_linear/isotonic_host.mojo
precedent). The device binding runs this fit on its grid driver
(x_linear/device.mojo `fit_device`, `_sgd_mb_grid` and `_sgd_ps_grid`); the statements here are unchanged,
so the host column's bits are unchanged.
"""
from x_linear.ops_host import par_rows
from x_decomp.ops import FP, IP, fill, i2f, ld, ldi, shuffle, st, fs
from x_linear.team import Team, team_at
from x_linear.sgd import (
    mb_sub_size,
    mb_subs,
    sgd_batch,
    sgd_mb_on,
    sgd_mb_one,
    sgd_one,
    sgd_start_of,
    SgdStart,
    SgdExt,
    sgd_ext_off,
    sgd_val_den_t,
    SGD_IP_WARM,
    SGD_IP_T0,
    SGD_IP_EPOCH_BASE,
    SGD_IP_HISTORY,
    SGD_IP_AVG,
    SGD_IP_AVG_U,
    SGD_IP_VAL,
)
from x_linear.sgd_loop_words import sgd_loop_store, sgd_history_word, sgd_avg_word
from core.fit_loop_clock import fit_loop_start, fit_loop_stop


@fieldwise_init
struct _SgdProblem(Copyable, Movable):
    """One problem's call words (lane w698: the variant dispatch below takes them as one value; addresses as Int, a
    struct field holds no AnyOrigin pointer). Built once per problem."""
    var x: Int
    var ys: Int
    var n: Int
    var d: Int
    var loss: Int
    var penalty: Int
    var alpha: Float32
    var l1r: Float32
    var lr: Int
    var eta0: Float32
    var power_t: Float32
    var eps: Float32
    var fit_intercept: Bool
    var max_iter: Int
    var tol: Float32
    var nic: Int
    var do_shuffle: Bool
    var seed: UInt64
    var one_class: Bool
    var res: Int
    var c: Int
    var problems: Int
    var q: Int
    var idx: Int
    var swp: Int
    var has_sw: Bool
    var wpos: Float32
    var wneg: Float32
    var has_cw: Bool
    var batch: Int
    var bsum: Bool
    var start: SgdStart
    var ext: SgdExt
    var hist: Int


def _sgd_problem[HIST: Bool, AVG: Bool, ES: Bool](a: _SgdProblem) -> Int:
    """Problem c on the host: the minibatch form when a batch is set (`sgd_mb_one`, its scratch built here once a
    problem), else the per-sample fit (`sgd_one`); the variants the caller chose once per fit. Epochs run, -1 on a
    non-finite weight."""
    var x = FP(unsafe_from_address=a.x)
    var ys = FP(unsafe_from_address=a.ys)
    var res = FP(unsafe_from_address=a.res)
    var swp = FP(unsafe_from_address=a.swp)
    var idx = IP(unsafe_from_address=a.idx)
    if sgd_mb_on(a.batch, 0, a.lr):
        # lane/neural-pass103: the minibatch form
        # TOMBSTONE: MOJOLEARN_SGD_PERC_AVG (loser) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at 8b2e35c54e.
        # Restore: git apply experiments/removed/MOJOLEARN_SGD_PERC_AVG.patch; record in docs/TOMBSTONES.md.
        var sl = List[Float32](length=2 * a.batch + (a.d + 2) * mb_subs(a.batch, mb_sub_size(a.batch)),
                               fill=Float32(0))
        var ep = sgd_mb_one[HIST, AVG, ES](
            x, ys, a.n, a.d, a.loss, a.penalty, a.alpha, a.l1r, a.lr, a.eta0, a.power_t, a.eps,
            a.fit_intercept, a.max_iter, a.tol, a.nic, a.do_shuffle, a.seed, res, a.c * a.d, res,
            a.problems * a.d + a.c, idx, swp, a.has_sw, a.wpos, a.wneg, a.has_cw, a.batch,
            FP(unsafe_from_address=Int(sl.unsafe_ptr())), a.start, a.ext, a.one_class, a.bsum, a.hist,
        )
        _ = sl^
        return ep
    return sgd_one[HIST, AVG, ES](
        x, ys, a.n, a.d, a.loss, a.penalty, a.alpha, a.l1r, a.lr, a.eta0, a.power_t, a.eps,
        a.fit_intercept, a.max_iter, a.tol, a.nic, a.do_shuffle, a.seed, a.one_class,
        res, a.c * a.d, res, a.problems * a.d + a.c, FP(unsafe_from_address=a.q), idx,
        swp, a.has_sw, a.wpos, a.wneg, a.has_cw, a.start, a.ext, a.hist,
    )


def _sgd_problem_avg_es[HIST: Bool](a: _SgdProblem, avg: Bool, es: Bool) -> Int:
    """The AVG / ES variant of problem c (lane w698): two compares once a problem; the default (neither) is the
    instantiation whose statements the fit ran before."""
    if avg:
        if es:
            return _sgd_problem[HIST, True, True](a)
        return _sgd_problem[HIST, True, False](a)
    if es:
        return _sgd_problem[HIST, False, True](a)
    return _sgd_problem[HIST, False, False](a)


def sgd_fit(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP, iw: IP):
    """ip: [n_classes, loss, penalty, lr, fit_intercept, max_iter, n_iter_no_change,
    shuffle, seed_lo, seed_hi, sample_weight, class_weight]; with
    sample_weight y = labels n | weights n; with class_weight fp carries
    [.., pos weight per problem (P), neg weight per problem (P)]; n_classes 0 = regression, 1 = one-class,
    2 = binary (positive class = label 1), K > 2 = one-vs-rest.
    fp: [alpha, l1_ratio, eta0, power_t, epsilon, tol].
    y: labels as 0..K-1 (classification) or targets. res: coef (P*d),
    intercept (P; for k == 1 the one-class offset_ = 1 - intercept,
    lane/neural-pass139), n_iter (1), status (1: 0 ok, -1 non-finite), the
    epoch loop's time (2 words, x_linear/sgd_loop_words.mojo).
    The host binding's fit (cpu-gpu-cleanup w2-linear: the device's warp
    and thread forms, which ran a problem on one warp / one thread, are
    deleted; the device runs `_sgd_mb_grid` / `_sgd_ps_grid`).
    Host form (lane linear-cpu): fw: per problem n (targets) + d (q), then P
    (epochs run); iw: per problem n (order); the problems run as independent
    units (par_rows). Lane w698: ip[18..20] the average and early stopping
    (x_linear/sgd.mojo AVERAGED SGD AND EARLY STOPPING): res then also holds
    the average block, y the order words behind the start words."""
    var k = ldi(ip, 0)
    var loss = ldi(ip, 1)
    var penalty = ldi(ip, 2)
    var lr = ldi(ip, 3)
    var fit_intercept = ldi(ip, 4) != 0
    var max_iter = ldi(ip, 5)
    var nic = ldi(ip, 6)
    var do_shuffle = ldi(ip, 7) != 0
    var seed = (UInt64(UInt32(ip.unsafe_load(9))) << 32) | UInt64(UInt32(ip.unsafe_load(8)))
    var alpha = ld(fp, 0)
    var l1r = ld(fp, 1)
    var eta0 = ld(fp, 2)
    var power_t = ld(fp, 3)
    var eps = ld(fp, 4)
    var tol = ld(fp, 5)
    var has_sw = ldi(ip, 10) != 0
    var has_cw = ldi(ip, 11) != 0
    # ip[12] (lane/neural-pass103): the minibatch size, 0 the per-sample fit
    # (fix-l1-linear: negative is "auto", `sgd_batch`)
    var batch = sgd_batch(Int(ldi(ip, 12)), Int(k), n)
    # ip[13] (lane/neural-pass132): the per-sample-equivalent batch step (`mb_step`)
    var bsum = ldi(ip, 13) != 0
    var swp = y.unsafe_offset(n)
    var problems = k if k > 2 else 1
    # THE WARM START (x_linear/sgd.mojo; lane w520-s1): ip[14..16], the start
    # words behind the targets and weights (the caller pads a 14-word request,
    # x_linear/x_linear_host_impl.mojo); read once per fit
    var warm = ldi(ip, SGD_IP_WARM) != 0
    var t0 = Int(ldi(ip, SGD_IP_T0))
    var epoch_base = Int(ldi(ip, SGD_IP_EPOCH_BASE))
    var start_block = Int(y.unsafe_offset(n * (2 if has_sw else 1))) if warm else 0
    # THE FIT HISTORY (lane w530-t11, store_history): ip[17]; problem c's block of 1 + max_iter result words
    # (x_linear/sgd_loop_words.mojo); read once per fit, the HIST variant chosen once per problem
    var keep = ldi(ip, SGD_IP_HISTORY) != 0
    var hist_base = Int(res.unsafe_offset(sgd_history_word(problems, d))) if keep else 0
    # AVERAGED SGD AND EARLY STOPPING (lane w698, x_linear/sgd.mojo): ip[18..20], read once per fit; the variant
    # chosen once per problem. The average block of the result words (x_linear/sgd_loop_words.mojo `sgd_avg_word`)
    # holds problem c's running averages during the fit: its d weights at avg_base + 4 c d, its intercept at
    # avg_base + 4 (P d + c), its started word at avg_base + 4 (P d + P + c); a warm start with the average (a
    # partial_fit) seeds the averages from the start words' second half [averaged coef (P x d) | averaged intercept (P)] behind the first.
    var avg_a = Int(ldi(ip, SGD_IP_AVG))
    var avg_u = max(Int(ldi(ip, SGD_IP_AVG_U)), 1)
    var n_val = Int(ldi(ip, SGD_IP_VAL))
    var avg_on = avg_a > 0
    var es_on = n_val > 0
    var avg_base = Int(res.unsafe_offset(sgd_avg_word(problems, d, max_iter if keep else 0))) if avg_on else 0
    var start_words = (problems * d + problems) * (2 if avg_on else 1) if warm else 0
    var avg_start = start_block + 4 * (problems * d + problems) if (warm and avg_on) else 0
    # the order words [training rows | held-out rows] (Int32 bit patterns) behind the start words
    var order = Int(y.unsafe_offset(n * (2 if has_sw else 1)).unsafe_offset(start_words)) if es_on else 0
    var n_tr = n - n_val
    # the score's denominator, once a fit (the held-out rows and their weights are every problem's; a regressor's
    # targets are y): `sgd_val_den_t` on a team of one, the device's block fold's words
    var val_den = Float32(1)
    var den_terms = List[Float32](length=max(n_val, 1), fill=Float32(0))
    if es_on:
        val_den = sgd_val_den_t(team_at(0, 1, FP(unsafe_from_address=Int(den_terms.unsafe_ptr())), 0, 0, 0), y, swp,
            has_sw, IP(unsafe_from_address=order), n_tr, n_val, k == 0,
            FP(unsafe_from_address=Int(den_terms.unsafe_ptr())), FP(unsafe_from_address=Int(den_terms.unsafe_ptr())))
    _ = len(den_terms)
    var epr = fw.unsafe_offset(problems * (n + d))  # the host's epochs run per problem
    # one-vs-rest problems are independent (their own targets, q, order and
    # result slots): the host may run them at once (lane linear-cpu)

    def run_problems(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm k, imm fw, imm iw, imm res, imm problems,
                                        imm loss, imm penalty, imm alpha, imm l1r, imm lr, imm eta0, imm power_t,
                                        imm eps, imm fit_intercept, imm max_iter, imm tol, imm nic, imm do_shuffle,
                                        imm seed, imm swp, imm has_sw, imm has_cw, imm fp, imm epr, imm batch, imm bsum,
                                        imm warm, imm t0, imm epoch_base, imm start_block, imm keep, imm hist_base,
                                        imm avg_on, imm avg_a, imm avg_u, imm avg_base, imm avg_start, imm es_on,
                                        imm order, imm n_tr, imm n_val, imm val_den}:
        for c in range(lo, hi):
            var hist = hist_base + 4 * c * (1 + max_iter)  # problem c's history block (0: none kept)
            var start = sgd_start_of(warm, start_block, problems, d, c, t0, epoch_base)
            var ys = fw.unsafe_offset(c * (n + d))
            var q = ys.unsafe_offset(n)
            var idx = iw.unsafe_offset(c * n)
            for i in range(n):
                var v = ld(y, i)
                if k == 0:
                    st(ys, i, v)
                elif k == 1:
                    st(ys, i, Float32(1))
                elif k == 2:
                    st(ys, i, Float32(1) if v == Float32(1) else Float32(-1))
                else:
                    st(ys, i, Float32(1) if v == i2f(c) else Float32(-1))
            # lane w698: problem c's average words and score scratch (once a problem; neither asked: none)
            var ext = sgd_ext_off()
            var terms = List[Float32](length=max(n_val, 1) if es_on else 1, fill=Float32(0))
            if avg_on or es_on:
                var avg_w = avg_base + 4 * c * d if avg_on else 0
                var avg_b = avg_base + 4 * (problems * d + c) if avg_on else 0
                if avg_on and avg_start != 0:
                    var src = FP(unsafe_from_address=avg_start)
                    var aw = FP(unsafe_from_address=avg_w)
                    for j in range(d):  # small-loop(the problem's d start averages, once a problem)
                        st(aw, j, ld(src, c * d + j))
                    var v = ld(src, problems * d + c)
                    # (SGDOneClassSVM's start word is its averaged offset_ o: the averaged intercept 1 - o)
                    st(FP(unsafe_from_address=avg_b), 0, fs(Float32(1), v) if k == 1 else v)
                ext = SgdExt(avg_w, avg_b, avg_b + 4 * problems, avg_a, avg_u, order, n_tr if es_on else n, n_val,
                             Int(terms.unsafe_ptr()), val_den, k == 0)
            var a = _SgdProblem(
                Int(x), Int(ys), n, d, loss, penalty, alpha, l1r, lr, eta0, power_t, eps, fit_intercept, max_iter,
                tol, nic, do_shuffle, seed + UInt64(1000003) * UInt64(c), k == 1, Int(res), c, problems, Int(q),
                Int(idx), Int(swp), has_sw, ld(fp, 6 + c) if has_cw else Float32(1),
                ld(fp, 6 + problems + c) if has_cw else Float32(1), has_cw, batch, bsum, start^, ext^, hist,
            )
            var ep: Int
            if keep:
                ep = _sgd_problem_avg_es[True](a, avg_on, es_on)
            else:
                ep = _sgd_problem_avg_es[False](a, avg_on, es_on)
            _ = len(terms)  # the score's scratch, read through ext.terms by the call above
            st(epr, c, i2f(ep))

    # fit_loop_ (lane alm-linear): the epoch loops of every problem, two clock
    # reads around them and nothing inside; the host has no device to wait on
    var loop_start = fit_loop_start()
    par_rows(run_problems, problems, 1, work=4 * problems * max_iter * n * (d + 8))
    var loop = fit_loop_stop(loop_start, 0)
    if not t.lead():
        return
    var max_epochs = 0
    var status = 0
    for c in range(problems):
        var ep = Int(ld(epr, c))
        if ep < 0:
            status = -1
        elif ep > max_epochs:
            max_epochs = ep
    st(res, problems * d + problems, i2f(max_epochs))
    st(res, problems * d + problems + 1, i2f(status))
    sgd_loop_store(res, problems, d, loop)
