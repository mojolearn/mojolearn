# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed host entries of `bindings/_mojolearn_x_linear_host.mojo`.

The binding unpacks Python object arguments and calls one function here; the
input checks, target preparation, fit dispatch and decision loops live here
with no Python import, moved word for word (lane thin-core, 2026-10-21: a
pure move, no bit change)."""
from core.classical_identical_controls.linear_controls import ENETCV_FOLD_BLOCKS
from x_linear.enetcv_blocks import fb_host_words
from x_decomp.ops import FP, IP, c1_code_targets_row
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.host_finite_scan import host_all_finite_f32
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from glm.py2mojo_rows import ROWS_HUBER_OUT, ROWS_LRCV_PROBA, ROWS_SGD_PROBA, rows_one
from std.memory import bitcast, unsafe_memcpy
from x_linear.dispatch_host import fit_dispatch
from x_linear.dispatch import decision_one, decision_code_row, team_rows, team_own, ALGO_ISOTONIC, ALGO_LOGCV, ALGO_RIDGE, isotonic_abi_check
from x_linear.dispatch import ALGO_GLM, ALGO_SGD, ALGO_LARS
from x_linear.dispatch import ALGO_HUBER  # lane w659: the Huber fit's warm word
# lane w749a: the GLM request's solver word and the L-BFGS fit's float work words
from x_linear.glm_lbfgs import GLM_IP_WORDS, GLM_IP_SOLVER, GLM_SOLVER_LBFGS
from x_linear.glm_lbfgs_host import glm_lbfgs_host_words
from x_linear.sgd import SGD_IP_WORDS
from x_linear.lars import LARS_IP_WORDS  # lane w550-a3: lars_fit's flags and sample-count words
from x_linear.lars import lars_jitter_row, LARS_FP_JITTER, LARS_IP_SEED  # lane w706: jitter's noise on y
from x_linear.isotonic import ISO_IP_WORDS  # lane w550-a3a: the isotonic fit's ordered word
from x_linear.ridge import RIDGE_IP_WORDS  # RidgeCV / RidgeClassifierCV store_cv_results' word
from x_linear.cd import ECV_IP_WORDS  # lane w612: enetcv_fit's path and coef_init words (ip[8], ip[9])
from x_linear.dispatch import ALGO_ENETCV
from x_linear.dispatch import ALGO_QUANTILE_LP  # lane w747a: QuantileRegressor by its linear program
from x_linear.quantile_lp_host import quantile_lp_fit_host
# lane w550-a3a: XL_OP_RESIDUE / XL_OP_HITS / XL_OP_CODED_XTY on the CPU column (the device kernels' bodies)
from x_linear.path_sums import residue_cell, residue_sum_part, hits_part, hits_blocks, coded_xty_part, path_sum_blocks
# lane w708b: the weighted hits (accuracy_score's one body of its weighted sums)
from x_linear.path_sums import hits_match
from x_metrics.common import sti as sti_word
from x_metrics.tail import ld64, st64
from x_metrics.wsum import WSUM_BLOCK, wsum_blocks, wsum_fold_at, wsum_fold_units, wsum_leaf_at
from x_linear.tops import fold_parts
from x_linear.dispatch import LINK_IDENTITY
from x_linear.dispatch import ALGO_BAYES, ALGO_ARD
from x_linear.bayes import BAYES_EIGH_REFUSAL, bayes_posterior_cell, ard_posterior_cell, ard_kept_count, ard_std_row, bayes_factor_std_row
from x_linear.bayes_words import bayes_out_words, ard_out_words, BAYES_FP_WORDS, ARD_FP_WORDS
from x_linear.glm_ydom import XLIN_GLM_DEV_YDOM, GLM_YDOM_REFUSED, glm_ydom_host
from x_linear.logcv import LCV_IP_WORDS, logcv_fold_ids, lcv_caller_folds
from x_linear.isotonic_host import isotonic_fit_host
from x_linear.team import team_work, solo


def _fp(addr: Int) raises -> FP:
    if addr == 0:
        raise Error("x_linear: null float32 buffer address")
    return FP(unsafe_from_address=addr)


def _finite(p: FP, count: Int, name: String) raises:
    """The input check both columns run before a fit: NaN or infinity is refused by name."""
    # parallel: the one host finite scan (was a serial `v == v and |v| <= FLT_MAX`
    # walk: the same verdict as the exponent-bits test, NaN and both infinities)
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(p)), count):
        raise Error(String("mojolearn: ", name, " contains NaN or infinity"))


def _posterior_host(a: Int, d: Int, n_out: Int, fi: Bool, fw: FP, iw: IP, res: FP):
    """BayesianRidge's / ARDRegression's posterior words after the fit
    (x_linear/bayes.mojo `bayes_posterior_cell` / `ard_posterior_cell`),
    when the request holds them (x_linear/bayes_words.mojo). The cells are
    independent: split across the host's workers, the words the device's
    block writes."""
    var cells = 0
    var dk = 0
    if a == ALGO_BAYES and n_out >= bayes_out_words(d):
        cells = d * d + 2 * d
    elif a == ALGO_ARD and n_out >= ard_out_words(d):
        dk = ard_kept_count(iw, d)
        cells = 1 + d + dk * dk
    if cells == 0:
        return
    var bayes = a == ALGO_BAYES
    var tasks = host_predict_task_count_work(cells, cells)
    var chunk = host_predict_chunk(cells, tasks)

    def task(worker: Int) {imm chunk, imm cells, imm bayes, imm fw, imm iw, imm res, imm d, imm dk, imm fi}:
        for c in range(worker * chunk, min(cells, (worker + 1) * chunk)):
            if bayes:
                bayes_posterior_cell(fw, res, d, fi, c)
            else:
                ard_posterior_cell(fw, iw, res, d, dk, fi, c)

    host_parallelize(task, tasks)


def x_linear_fit_host(
    a: Int, x_addr: Int, y_addr: Int, dims: List[Int],
    mut ipl: List[Int32], mut fpl: List[Float32], out_addr: Int,
) raises -> Int:
    """The host fit: `dims` = [n, d, n_x, n_y, n_out, n_fw, n_iw, n_ip, n_fp];
    `ipl`/`fpl` hold the n_ip / n_fp parameter words. Returns n_out."""
    var n = dims[0]
    var d = dims[1]
    var n_out = dims[4]
    var n_fw = dims[5]
    var n_iw = dims[6]
    var n_ip = dims[7]
    var n_fp = dims[8]
    if n <= 0 or d < 0 or n_out <= 0:
        raise Error("x_linear: positive dimensions required")
    isotonic_abi_check(a, n, dims[3], n_out, n_fw, n_iw, n_ip)
    if a == ALGO_SGD:
        # THE WARM START's words (x_linear/sgd.mojo, lane w520-s1): a 14-word
        # request (the checks' callers) is a cold start; the history word and
        # lane w698's average and early-stopping words (ip[18..20]) pad to 0,
        # none asked; once per fit
        while len(ipl) < SGD_IP_WORDS:  # small-loop(at most the seven padding words)
            ipl.append(Int32(0))
    if a == ALGO_GLM or a == ALGO_HUBER:
        # THE WARM START's word (lane w659: x_linear/glm_host.mojo ip[4], x_linear/huber_host.mojo ip[3]; the start's
        # words follow the three float words): a shorter request (the checks' callers) is a cold start; once per fit
        # lane w749a: the GLM request's solver word follows (x_linear/glm_lbfgs.mojo GLM_IP_SOLVER, which
        # x_linear/glm_host.mojo glm_fit reads): a shorter request is Newton-Cholesky (word 0), as before
        var warm_words = GLM_IP_WORDS if a == ALGO_GLM else 4
        while len(ipl) < warm_words:  # small-loop(at most the warm word and the solver word)
            ipl.append(Int32(0))
        if a == ALGO_GLM and Int(ipl[GLM_IP_SOLVER]) == GLM_SOLVER_LBFGS:
            # the L-BFGS fit's float work (its minimizer's vectors and the objective's row and block words), in
            # place of the Newton fit's that the request was sized for; one compare a fit
            n_fw = max(n_fw, glm_lbfgs_host_words(n, d))
    if a == ALGO_LARS:
        # the path capacity word (x_linear/lars.mojo ip[4], lane w520-s1a) and the flags and sample-count words (ip[5],
        # ip[6], lane w550-a3): a shorter request (the checks' callers) asks for no path and no flag; once per fit
        while len(ipl) < LARS_IP_WORDS:  # small-loop(at most the three padding words)
            ipl.append(Int32(0))
    if a == ALGO_RIDGE:
        # ip[4] the codes request, ip[5] RIDGE_IP_STORE (x_linear/ridge.mojo, store_cv_results): a shorter request
        # (Ridge's four words, RidgeClassifier's five) keeps no per-sample errors; ip[6] RIDGE_IP_PER_TARGET (lane
        # w708): a shorter request chooses one alpha for every target; n_ip (read below) is unchanged; once per fit
        while len(ipl) < RIDGE_IP_WORDS:  # small-loop(at most three padding words)
            ipl.append(Int32(0))
    if a == ALGO_ISOTONIC:
        # ip[4] ISO_IP_ORDERED (x_linear/isotonic.mojo, lane w550-a3a: isotonic_regression's ordered fit): a 4-word
        # request (IsotonicRegression's) sorts by x as before; once per fit
        while len(ipl) < ISO_IP_WORDS:  # small-loop(at most the one ordered word)
            ipl.append(Int32(0))
    if a == ALGO_LOGCV:
        # ip[7], keep coefs_paths_ (x_linear/logcv_host.mojo, lane w520-s1a): a shorter request keeps none; n_ip (the
        # caller's count, which `lcv_caller_folds` reads) is unchanged; ip[8], no final fit (lane w706, refit=False);
        # ip[9], keep the iteration counts (lane w708); ip[10], the elastic-net ratios (lane w999); ip[11], the solver
        # (lane w1289); once per fit
        while len(ipl) < LCV_IP_WORDS:  # small-loop(at most seven words)
            ipl.append(Int32(0))
    if a == ALGO_ENETCV and len(ipl) != ECV_IP_WORDS:
        # ip[8] ECV_IP_PATH and ip[9] ECV_IP_COEF_INIT (x_linear/cd.mojo, lane w550-a3: enet_path / lasso_path), which
        # `enetcv_fit` reads unconditionally: the count is ONE definition (cd.mojo ECV_IP_WORDS) that every caller
        # sends whole (the member, lasso_path / enet_path, the checks), and another count is refused here in words
        # (lane w612a: lane w612 padded a short request with zeros, which hid the caller that sent eight; before that
        # the fit read two words past the caller's list); once per fit
        raise Error("RuntimeError: mojolearn core: the ElasticNetCV request has " + String(len(ipl))
                    + " int words; enetcv_fit reads " + String(ECV_IP_WORDS))
    if a == ALGO_BAYES or a == ALGO_ARD:
        # the compute_score flag word (x_linear/bayes_words.mojo, lane w520-s1a): a shorter request scores nothing
        var words = BAYES_FP_WORDS if a == ALGO_BAYES else ARD_FP_WORDS
        while len(fpl) < words:  # small-loop(at most the one flag word)
            fpl.append(Float32(0))
    comptime if ENETCV_FOLD_BLOCKS:
        if a == 9 and n_ip >= 4:
            n_fw += fb_host_words(d, Int(ipl[3]))
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at e7b27dab14.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
    var fw = List[Float32](length=max(n_fw, 1), fill=Float32(0))
    var iw = List[Int32](length=max(n_iw, 1), fill=Int32(0))
    var bufs = team_rows(a, IP(unsafe_from_address=Int(ipl.unsafe_ptr())))
    var own = team_own(a, d)
    var tw = List[Float32](length=team_work(n, bufs, own), fill=Float32(0))
    var x = _fp(x_addr)
    var y = _fp(y_addr)
    var out = _fp(out_addr)
    _finite(x, dims[2], "X")
    _finite(y, dims[3], "y")
    for i in range(n_out):
        out.unsafe_store(i, Float32(0))
    # lane fam2-linear: the GLM targets' range, the device grid's rule
    # (x_linear/glm_ydom.mojo); a refused fit returns -1 in the converged word
    comptime if XLIN_GLM_DEV_YDOM:
        if a == ALGO_GLM and n_fp > 0 and n_out >= d + 3 and glm_ydom_host(y, n, fpl[0]):
            out.unsafe_store(d + 2, GLM_YDOM_REFUSED)
            return n_out
    # LogisticRegressionCV: the caller's fold ids are zeros; its StratifiedKFold
    # ids are built here from the labels (cgr-linear), into a copy of y
    var ycopy = List[Float32]()
    if a == ALGO_LOGCV:
        var ny = dims[3]
        ycopy = List[Float32](length=max(ny, 1), fill=Float32(0))
        unsafe_memcpy(dest=ycopy.unsafe_ptr(), src=y, count=ny)
        y = FP(unsafe_from_address=Int(ycopy.unsafe_ptr()))
        # an explicit cv's fold ids came in y (ip[6] = 1): kept as sent
        if not lcv_caller_folds(n_ip, Int(ipl[6]) if n_ip > 6 else 0):
            logcv_fold_ids(y, n, IP(unsafe_from_address=Int(ipl.unsafe_ptr())))
    # RidgeClassifier: ip[4] == 1 means y holds the n int32 class codes (then
    # the n weights when ip[3]); the +-1 targets by the device kernel's body
    # (`c1_code_targets_row`), the weights after them
    if a == ALGO_RIDGE and n_ip > 4 and Int(ipl[4]) == 1:
        var t_c = Int(ipl[0])
        var has_sw = Int(ipl[3]) != 0
        ycopy = List[Float32](length=n * t_c + (n if has_sw else 0), fill=Float32(0))
        var yi = IP(unsafe_from_address=Int(y))
        var yc = FP(unsafe_from_address=Int(ycopy.unsafe_ptr()))

        def coded(i: Int) {imm yi, imm yc, imm t_c}:
            c1_code_targets_row(yi, i, t_c, yc)

        host_items(coded, n, 2 * n * t_c)
        if has_sw:
            unsafe_memcpy(dest=ycopy.unsafe_ptr().unsafe_offset(n * t_c), src=y.unsafe_offset(n), count=n)
        y = FP(unsafe_from_address=Int(ycopy.unsafe_ptr()))
    if a == ALGO_LARS and n_fp > LARS_FP_JITTER and fpl[LARS_FP_JITTER] > 0:  # (0: a request with eps only)
        # lane w706: `jitter`, the device's kernel body (x_linear/lars.mojo `lars_jitter_row`) over a copy of the
        # caller's targets, the rows split across the host's workers; once per fit that asks for it
        # (dims[3]: the targets and, lane w850, a given Gram matrix and X'y after them)
        ycopy = List[Float32](unsafe_uninit_length=dims[3])
        unsafe_memcpy(dest=ycopy.unsafe_ptr(), src=y, count=dims[3])
        y = FP(unsafe_from_address=Int(ycopy.unsafe_ptr()))
        var bound = fpl[LARS_FP_JITTER]
        var seed = ipl[LARS_IP_SEED].cast[DType.uint32]()
        var tasks = host_predict_task_count_work(n, 64 * n)  # a counter-based draw of ten rounds a row
        var chunk = host_predict_chunk(n, tasks)

        def noise(worker: Int) {imm chunk, imm n, imm y, imm bound, imm seed}:
            for i in range(worker * chunk, min(n, (worker + 1) * chunk)):
                lars_jitter_row(y, i, bound, seed)

        host_parallelize(noise, tasks)
    if a == ALGO_ISOTONIC:
        isotonic_fit_host(
            x, y, n, d,
            IP(unsafe_from_address=Int(ipl.unsafe_ptr())), FP(unsafe_from_address=Int(fpl.unsafe_ptr())),
            out, FP(unsafe_from_address=Int(fw.unsafe_ptr())), IP(unsafe_from_address=Int(iw.unsafe_ptr())),
        )
    elif a == ALGO_QUANTILE_LP:
        # lane w747a: QuantileRegressor by its linear program (the solver words that name methods of scipy's linprog)
        quantile_lp_fit_host(x, y, n, d, ipl, fpl, out)
    else:
        fit_dispatch(
            solo(FP(unsafe_from_address=Int(tw.unsafe_ptr())), n, bufs, own), a, x, y, n, d,
            IP(unsafe_from_address=Int(ipl.unsafe_ptr())), FP(unsafe_from_address=Int(fpl.unsafe_ptr())),
            out, FP(unsafe_from_address=Int(fw.unsafe_ptr())), IP(unsafe_from_address=Int(iw.unsafe_ptr())),
        )
    # BayesianRidge's unconverged eigendecomposition (x_linear/bayes_host.mojo
    # `bayes_ridge_fit` sets iw[0]): refused as on every device column
    var bayes_refused = a == ALGO_BAYES and Int(iw[0]) != 0
    if not bayes_refused:
        _posterior_host(a, d, n_out, n_ip > 1 and Int(ipl[1]) != 0, FP(unsafe_from_address=Int(fw.unsafe_ptr())),
                        IP(unsafe_from_address=Int(iw.unsafe_ptr())), out)
    _ = fw^
    _ = iw^
    _ = tw^
    _ = ycopy^
    if bayes_refused:
        raise Error(BAYES_EIGH_REFUSAL)
    return n_out


def x_linear_bayes_std_host(x_addr: Int, s_addr: Int, ev_addr: Int, offset_addr: Int, cols_addr: Int, n: Int,
                            d: Int, dk: Int, form: Int, alpha: Float64, lam: Float64, out_addr: Int) raises -> Int:
    """XL_OP_BAYES_STD on the CPU column: each row's predictive standard
    deviation, from BayesianRidge's factor (`form` 1: V at `s_addr`, ev at
    `ev_addr`; x_linear/bayes.mojo `bayes_factor_std_row`) or ARDRegression's
    sigma_ (`form` 0: dk x dk at `s_addr`, the kept columns at `cols_addr`;
    `ard_std_row`), the rows split across the host's workers (each row its
    own chain: the device's words)."""
    if n < 0 or d < 0 or dk < 0 or dk > d or (form == 1 and dk != d):
        raise Error("x_linear bayes std: n >= 0 and 0 <= dk <= d required (dk = d for the factor)")
    if n == 0:
        return 0
    var x = _fp(x_addr)
    var dst = _fp(out_addr)
    var offset = _fp(offset_addr) if d > 0 else dst
    var s = _fp(s_addr) if dk > 0 else dst
    var ev = _fp(ev_addr) if form == 1 and d > 0 else dst
    var has_cols = cols_addr != 0
    var cols = IP(unsafe_from_address=cols_addr if has_cols else out_addr)
    var alpha32 = Float32(alpha)
    var lam32 = Float32(lam)
    var factor = form == 1
    var tasks = host_predict_task_count_work(n, n * max(dk * dk, 1))
    var chunk = host_predict_chunk(n, tasks)

    def task(worker: Int) {imm chunk, imm n, imm x, imm d, imm s, imm ev, imm dk, imm offset, imm cols, imm has_cols,
                           imm alpha32, imm lam32, imm factor, imm dst}:
        for i in range(worker * chunk, min(n, (worker + 1) * chunk)):
            if factor:
                dst.unsafe_store(i, bayes_factor_std_row(x, i, d, s, ev, offset, alpha32, lam32))
            else:
                dst.unsafe_store(i, ard_std_row(x, i, d, s, dk, offset, cols, has_cols, alpha32))

    host_parallelize(task, tasks)
    return n


# lane w550-a3a: the row sums of x_linear/path_sums.mojo on the CPU column, the bodies the device kernels run
# (x_linear/device.mojo `residue_device`, `hits_device`, `coded_xty_device`), split across the host's workers by row
# block (each partial its own fixed chain), the partials folded ascending: the device's words.


def x_linear_residue_host(x_addr: Int, wb_addr: Int, y_addr: Int, n: Int, d: Int, k: Int, out_addr: Int) raises -> Int:
    """XL_OP_RESIDUE on the CPU column: the n x k residue table (`residue_cell`, rows split across the workers), the
    2k sums' block partials (`residue_sum_part`, one task a (sum, block)), each sum's partials folded ascending
    (`fold_parts`). Returns 2k."""
    if n < 0 or d < 0 or k <= 0:
        raise Error("x_linear residue sums: n >= 0, d >= 0 and k > 0 required")
    var x = _fp(x_addr)
    var wb = _fp(wb_addr)
    var y = _fp(y_addr) if n > 0 else wb
    var dst = _fp(out_addr)
    var cells = 2 * k
    var nb = path_sum_blocks(n)
    var table = List[Float32](length=max(n * k, 1), fill=Float32(0))
    var parts = List[Float32](length=cells * nb, fill=Float32(0))
    var r = FP(unsafe_from_address=Int(table.unsafe_ptr()))
    var pp = FP(unsafe_from_address=Int(parts.unsafe_ptr()))
    if n > 0:
        var tasks = host_predict_task_count_work(n, n * k * max(d, 1))
        var chunk = host_predict_chunk(n, tasks)

        def rows(worker: Int) {imm chunk, imm n, imm x, imm wb, imm y, imm d, imm k, imm r}:
            for i in range(worker * chunk, min(n, (worker + 1) * chunk)):  # this worker's rows
                for t in range(k):  # small-loop(the call's path steps)
                    r.unsafe_store(i * k + t, residue_cell(x, wb, y, i, d, t))

        host_parallelize(rows, tasks)

    def sums(unit: Int) {imm r, imm n, imm k, imm nb, imm pp}:
        pp.unsafe_store(unit, residue_sum_part(r, n, k, unit % nb, unit // nb))

    host_parallelize(sums, cells * nb, 2 * cells * n)
    for c in range(cells):  # small-loop(the 2k sums: each its partials' fold)
        dst.unsafe_store(c, fold_parts(pp, c * nb, nb))
    _ = table^
    _ = parts^
    return cells


def _hits_weights_host(s: FP, truth: FP, n: Int, k: Int, strict: Int, below: Int, above: Int, sums: FP):
    """The weighted hits of the n x k decision block `s` (x_linear/device.mojo `hits_weighted_device`'s three stages,
    the same bodies): each row's match word (`hits_match`), the leaves' two soft binary64 sums (`wsum_leaf_at`; the
    leaves split across the workers, each writing its own rows' match words first), then the tree fold in order. The
    caller's block holds n + 4 `wsum_blocks(n)` words after the decision block: the match words, then the leaves'
    slots. The matched rows' weight and the total weight (four words) into `sums`."""
    var nb = wsum_blocks(n)
    var m_at = n * k
    var s_at = m_at + n
    var labels = max(k, max(below, above) + 1)
    var tasks = host_predict_task_count_work(nb, n * (2 * k + 64))  # a row: its code, then two binary64 sums in integers
    var chunk = host_predict_chunk(nb, tasks)

    def leaves(worker: Int) {imm chunk, imm nb, imm n, imm s, imm truth, imm k, imm strict, imm below, imm above,
                             imm m_at, imm s_at, imm labels}:
        for b in range(worker * chunk, min(nb, (worker + 1) * chunk)):  # this worker's leaves
            for i in range(b * WSUM_BLOCK, min(n, (b + 1) * WSUM_BLOCK)):  # the leaf's rows
                sti_word(s, m_at + i, hits_match(s, truth, i, k, strict, below, above))
            wsum_leaf_at(b, s, m_at, truth, n, s, s_at, n, labels)

    host_parallelize(leaves, tasks)
    var stride = 1
    while stride < nb:  # driver-loop: over the levels of the leaves' tree fold (n / 256 additions in all)
        for t in range(wsum_fold_units(nb, stride)):  # small-loop(the level's slots)
            wsum_fold_at(t, s, s_at, stride, nb)
        stride *= 2
    st64(sums, 0, ld64(s, s_at))
    st64(sums, 2, ld64(s, s_at + 2))


def x_linear_hits_host(x_addr: Int, wb_addr: Int, truth_addr: Int, n: Int, d: Int, k: Int, strict: Int, below: Int,
                       above: Int, sums_addr: Int = 0) raises -> Int:
    """XL_OP_HITS on the CPU column: the n x k decision block (`decision_one`, rows split across the workers), then
    each HITS_BLOCK block's count of rows whose code equals the truth code (`hits_part`), the counts added. Returns
    the count (an integer: no order moves it). `sums_addr` (lane w708b; 0: none): the weighted form
    (`_hits_weights_host`), `truth` then [codes n | weights n]; returns n."""
    if n < 0 or d < 0 or k <= 0:
        raise Error("x_linear hits: n >= 0, d >= 0 and k > 0 required")
    if n == 0:
        return 0
    var x = _fp(x_addr)
    var wb = _fp(wb_addr)
    var truth = IP(unsafe_from_address=truth_addr)
    var block = List[Float32](length=n * k + (n + 4 * wsum_blocks(n) if sums_addr != 0 else 0), fill=Float32(0))
    var s = FP(unsafe_from_address=Int(block.unsafe_ptr()))
    var tasks = host_predict_task_count_work(n, n * k * max(d, 1))
    var chunk = host_predict_chunk(n, tasks)

    def scores(worker: Int) {imm chunk, imm n, imm x, imm wb, imm d, imm k, imm s}:
        for t in range(worker * chunk * k, min(n, (worker + 1) * chunk) * k):  # this worker's rows' cells
            s.unsafe_store(t, decision_one(x, t // k, d, wb, t % k, LINK_IDENTITY))

    host_parallelize(scores, tasks)
    if sums_addr != 0:
        _hits_weights_host(s, _fp(truth_addr), n, k, strict, below, above, _fp(sums_addr))
        _ = block^
        return n
    var nb = hits_blocks(n)
    var counts = List[Int](length=nb, fill=0)
    var cp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))

    def count(b: Int) {imm s, imm truth, imm n, imm k, imm strict, imm below, imm above, imm cp}:
        cp[unsafe_offset=b] = hits_part(s, truth, n, k, strict, below, above, b)

    host_parallelize(count, nb, 4 * n * k)
    var total = 0
    for b in range(nb):  # small-loop(the blocks' integer counts)
        total += counts[b]
    _ = block^
    return total


def x_linear_coded_xty_host(x_addr: Int, codes_addr: Int, n: Int, d: Int, cols: Int, shift: Int,
                            out_addr: Int) raises -> Int:
    """XL_OP_CODED_XTY on the CPU column: each (cell, block) partial (`coded_xty_part`) a task, each cell's partials
    folded ascending. Returns cols * d."""
    if n < 0 or d < 0 or cols <= 0:
        raise Error("x_linear coded X'y: n >= 0, d >= 0 and cols > 0 required")
    var cells = cols * d
    if cells == 0:
        return 0
    var x = _fp(x_addr) if n > 0 else _fp(out_addr)
    var codes = IP(unsafe_from_address=codes_addr if n > 0 else out_addr)
    var dst = _fp(out_addr)
    var nb = path_sum_blocks(n)
    var parts = List[Float32](length=cells * nb, fill=Float32(0))
    var pp = FP(unsafe_from_address=Int(parts.unsafe_ptr()))

    def part(unit: Int) {imm x, imm codes, imm n, imm d, imm shift, imm nb, imm pp}:
        pp.unsafe_store(unit, coded_xty_part(x, codes, n, d, shift, unit // nb, unit % nb))

    host_parallelize(part, cells * nb, 2 * cells * n)
    for c in range(cells):  # small-loop(the cells: each its partials' fold)
        dst.unsafe_store(c, fold_parts(pp, c * nb, nb))
    _ = parts^
    return cells


def x_linear_decision_host(
    x_addr: Int, wb_addr: Int, n: Int, d: Int, k: Int, link: Int, out_addr: Int
) raises -> Int:
    """n x k decision cells (`decision_one`) into out, rows split across the workers (a cell is a function of its own row
    and the block, so the split moves no bit). Returns n * k."""
    if n < 0 or d < 0 or k <= 0:
        raise Error("x_linear: positive dimensions required")
    var x = _fp(x_addr)
    var wb = _fp(wb_addr)
    var out = _fp(out_addr)

    def rows(i: Int) {imm x, imm wb, imm out, imm d, imm k, imm link}:
        for c in range(k):  # small-loop(one row's decision rows)
            out.unsafe_store(i * k + c, decision_one(x, i, d, wb, c, link))

    host_items(rows, n, n * k * (2 * d + (4 if link == LINK_IDENTITY else 32)))
    return n * k


def x_linear_decision_rows_host(
    x_addr: Int, wb_addr: Int, n: Int, d: Int, k: Int, link: Int, rows_mode: Int, out_addr: Int,
) raises -> Int:
    """The GPU binding's `x_linear_decision_rows` on the host: the
    `decision_one` cells, then `py2mojo_rows`' `rows_one` per row (mode
    ROWS_SGD_PROBA or ROWS_LRCV_PROBA, float32 out n x max(k, 2)), rows
    split across host tasks (no reduction crosses rows, so the split moves
    no bit). Returns n."""
    # ne2-g-linear (N362): the host column of decision_rows_device.
    if n < 0 or d < 0 or k <= 0:
        raise Error("x_linear: positive dimensions required")
    if rows_mode != ROWS_SGD_PROBA and rows_mode != ROWS_LRCV_PROBA:
        raise Error("x_linear_decision_rows: rows mode must be SGD_PROBA or LRCV_PROBA")
    if n == 0:
        return 0
    var x = _fp(x_addr)
    var wb = _fp(wb_addr)
    var out = _fp(out_addr)
    var s = List[Float32](length=max(n * k, 1), fill=Float32(0))
    var sp = s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var u64 = List[UInt64](length=1, fill=UInt64(0))
    var u64p = u64.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var u8 = List[UInt8](length=1, fill=UInt8(0))
    var u8p = u8.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var t = max(1, min(host_predict_task_count_work(n, n * k * (2 * d + 64)), n))
    var chunk = host_predict_chunk(n, t)

    def _rows(c: Int) {imm x, imm wb, imm out, imm sp, imm u64p, imm u8p, imm chunk, imm n, imm d, imm k, imm link, imm rows_mode}:
        var lo = c * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):
            for j in range(k):
                sp.unsafe_store(i * k + j, decision_one(x, i, d, wb, j, link))
            rows_one(rows_mode, sp, u64p, k, i, out, u64p, sp, UInt64(0), u8p)

    if t == 1:
        _rows(0)
    else:
        host_parallelize(_rows, t)
    _ = s^
    _ = u64^
    _ = u8^
    return n


def x_linear_decision_huber_out_host(
    x_addr: Int, wb_addr: Int, n: Int, d: Int, link: Int, y_addr: Int, thr: Float64, flags_addr: Int,
) raises -> Int:
    """The GPU binding's `x_linear_decision_huber_out` on the host: each
    row's `decision_one` prediction, then `rows_one` ROWS_HUBER_OUT on it,
    rows split across host tasks. Returns n."""
    # ne2-g-linear (N302): the host column of decision_huber_out_device.
    if n < 0 or d < 0:
        raise Error("x_linear: positive dimensions required")
    if n == 0:
        return 0
    if flags_addr == 0:
        raise Error("x_linear: null flag buffer address")
    var x = _fp(x_addr)
    var wb = _fp(wb_addr)
    var y = _fp(y_addr)
    var flags = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=flags_addr)
    var p = List[Float32](length=n, fill=Float32(0))
    var pp = p.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var u64 = List[UInt64](length=1, fill=UInt64(0))
    var u64p = u64.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var scal = bitcast[DType.uint64](thr)
    var t = max(1, min(host_predict_task_count_work(n, n * (2 * d + 32)), n))
    var chunk = host_predict_chunk(n, t)

    def _rows(c: Int) {imm x, imm wb, imm y, imm flags, imm pp, imm u64p, imm scal, imm chunk, imm n, imm d, imm link}:
        var lo = c * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):
            pp.unsafe_store(i, decision_one(x, i, d, wb, 0, link))
            rows_one(ROWS_HUBER_OUT, y, u64p, 1, i, pp, u64p, pp, scal, flags)

    if t == 1:
        _rows(0)
    else:
        host_parallelize(_rows, t)
    _ = p^
    _ = u64^
    return n


def x_linear_block_codes_host(s_addr: Int, n: Int, k: Int, strict: Int, below: Int, above: Int,
                              out_addr: Int) raises -> Int:
    """XL_OP_BLOCK_CODES on the CPU column (lane w708c): each row's code of the n x k decision block at `s_addr`
    (`decision_code_row`, the device kernel's body), the rows split across the workers. Returns n."""
    if n < 0 or k <= 0:
        raise Error("x_linear block codes: n >= 0 and k > 0 required")
    if n == 0:
        return 0
    var s = _fp(s_addr)
    var codes = IP(unsafe_from_address=out_addr)
    var tasks = host_predict_task_count_work(n, n * k)
    var chunk = host_predict_chunk(n, tasks)

    def rows(worker: Int) {imm chunk, imm n, imm s, imm codes, imm k, imm strict, imm below, imm above}:
        for i in range(worker * chunk, min(n, (worker + 1) * chunk)):  # this worker's rows
            codes.unsafe_store(i, decision_code_row(s, i, k, strict, below, above))

    host_parallelize(rows, tasks)
    return n


def x_linear_decision_codes_host(
    x_addr: Int, wb_addr: Int, n: Int, d: Int, k: Int, link: Int,
    strict: Int, below: Int, above: Int, out_addr: Int,
) raises -> Int:
    """The same `decision_one` cells, then `decision_code_row` per row, rows split across the workers. Returns n."""
    if n < 0 or d < 0 or k <= 0:
        raise Error("x_linear: positive dimensions required")
    var x = _fp(x_addr)
    var wb = _fp(wb_addr)
    var out = IP(unsafe_from_address=out_addr)
    var s = List[Float32](length=max(n * k, 1), fill=Float32(0))
    var sp = s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def rows(i: Int) {imm x, imm wb, imm out, imm sp, imm d, imm k, imm link, imm strict, imm below, imm above}:
        for c in range(k):  # small-loop(one row's decision rows)
            sp.unsafe_store(i * k + c, decision_one(x, i, d, wb, c, link))
        out.unsafe_store(i, decision_code_row(sp, i, k, strict, below, above))

    host_items(rows, n, n * k * (2 * d + (4 if link == LINK_IDENTITY else 32)))
    _ = s^
    return n
