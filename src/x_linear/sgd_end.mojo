# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SGD's epoch end on the device (lane cgr4-device-optim, 2026-10-03).

Before this lane every epoch brought the weights home (d words a problem)
and the host ran sgd_one's / sgd_mb_one's epoch-end statements: the
floating-point overflow check over the weights, the mean objective with
the penalty, the no-improvement count, the adaptive rate and the stop.
Here one block a problem runs them on the device, from a stop state
double-buffered by epoch parity (the kernel reads parity `par`, writes
1 - par: a Metal witness rerun is idempotent), and writes the next epoch's
rate where the epoch kernels read it. Per epoch the host reads two words
(mini-batch: stop, failed) or one (per-sample: the live problem count).
The finite check is an OR over the weights (order-free); the mini-batch
penalty is `mb_penalty_t`, the vfold order the host column folds too.

State words, mini-batch (one problem): parity p at 4p: best, no-improve
(bits), eta, 0; flags at 8: stop, failed.
Per-sample (P problems): parity p, problem c at (p P + c) * SGD_END_ST:
best, no-improve (bits), eta, active (bits), epochs (bits), failed (bits).

Lane n3b-sgd-on-program-fit (2026-11-09): the epochs run as the executor's
bounded device loop (autograd/program_loop_device.mojo `bounded_device_loop`,
the device loop Program.fit runs on): every epoch kernel takes the loop's
gate (`gate[0]`, the register block's done word, core/step_gate.mojo) and
does nothing once it is set, and the stop is a criterion kernel here
(`sgd_flags_crit_kernel`, `sgd_live_crit_kernel`) instead of words the host
read after every epoch. A gated kernel still writes its witness word, so a
Metal witness check over an epoch past the stop passes.
"""
from max.gpu import block_idx, block_dim, thread_idx
from std.memory import bitcast, stack_allocation
from std.atomic import Atomic
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from x_decomp.ops import FP, IP, ld, st, ldi, sti, fa, fs, fm, fd, fabs, i2f, perm_at, perm_key
from x_linear.team import team_at, team_barrier
from x_linear.sgd import (
    mb_penalty_t, ws_mul, oc_offset, LR_ADAPTIVE, sgd_val_score_t, sgd_es_patience, sgd_val_pred, sgd_val_term,
    sgd_val_den_t, _sgd_target,
)
from x_linear.vfold import vscratch
from x_linear.witness import witness_end
from core.step_gate import STEP_DONE, STEP_FAIL, STEP_ITER, STEP_STOP_ITER

comptime SGD_END_TPB = 256
comptime SGD_END_ST = 6
comptime SGD_MB_FLAGS = 8
comptime SGD_MB_WORDS = 10


@always_inline
def _bits(v: Int) -> Float32:
    return bitcast[DType.float32](Int32(v))


@always_inline
def _int(v: Float32) -> Int:
    return Int(bitcast[DType.int32](v))


@always_inline
def _ok(v: Float32) -> Bool:
    return v == v and fabs(v) < Float32(3.0e38)


@always_inline
def _sgd_mb_end_body[HIST: Bool, ES: Bool](
    w: FP, bias: FP, obj: FP, stt: FP, cf: FP, parts: FP, d: Int32, n: Int32, alpha: Float32, l1r: Float32,
    penalty: Int32, tol: Float32, nic: Int32, lr: Int32, need_obj: Int32, one_class: Int32, par: Int32,
    gate: IP, act: IP, wf: IP, woff: Int32, nonce: Int32, hist: FP, epoch: Int32,
    term: FP, vsc: FP, vden: FP, n_val: Int32, regression: Int32,
):
    """One block: sgd_mb_one's epoch end, the body of `sgd_mb_end_kernel`
    (no early stopping) and `sgd_mb_end_es_kernel`, whose launches differ
    in the ES words alone. cf[4] gets the next epoch's rate.
    Nothing runs once the loop is done (`gate[0]`) or the problem stopped
    (`act[0] == 0`, the one-vs-rest problems' activity word); neither is
    written here, so a witness rerun is idempotent. `HIST` (lane w530-t11,
    store_history; a compile-time variant, chosen once per fit): the
    problem's history block at `hist` ([count | values], x_linear/
    sgd_loop_words.mojo) records `epoch`'s mean objective, the host's
    `sgd_history_keep` words; the default variant never reads `hist`.
    `ES` (lane w698, early stopping; compile time, once per fit): the test
    (need_obj: tol not None) runs on the epoch's held-out score, its n_val
    terms in `term` (`sgd_mb_val_kernel`, launched before) folded by the
    block (`sgd_val_score_t`, scratch `vsc` of vscratch(n_val) words, the
    denominator vden[0]), with scikit-learn's rule (`sgd_es_patience`), the
    host's `sgd_mb_one` ES statements; HIST records the score. The default
    variant never reads term, vsc, vden, n_val or regression."""
    if ldi(gate, 0) != 0 or ldi(act, 0) == 0:
        witness_end(wf, woff, nonce)
        return
    var tid = Int(thread_idx.x)
    var t = team_at(tid, Int(block_dim.x), parts, 0, 0, 0)
    var dd = Int(d)
    var bad = stack_allocation[1, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    if tid == 0:
        bad[unsafe_offset=0] = 0
    barrier()
    for j in range(tid, dd, Int(block_dim.x)):
        if not _ok(ld(w, j)):
            bad[unsafe_offset=0] = 1
    barrier()
    var a = 4 * Int(par)
    var bo = 4 * (1 - Int(par))
    var best = ld(stt, a)
    var no_improve = _int(ld(stt, a + 1))
    var eta = ld(stt, a + 2)
    var b = ld(bias, 0)
    var stop = 0
    var failed = 0
    var kept = Float32(0)
    var keep = False
    if not (_ok(b) and bad[unsafe_offset=0] == 0):
        failed = 1
        stop = 1
    elif need_obj != 0:
        comptime if ES:
            # early stopping (lane w698): every thread folds the held-out terms (uniform: need_obj and bad[0] are)
            var score = sgd_val_score_t(t, term, Int(n_val), ld(vden, 0), regression != 0, vsc)
            comptime if HIST:
                kept = score
                keep = True
            var pat = sgd_es_patience(score, best, no_improve, tol)
            best = pat[0]
            no_improve = pat[1]
        else:
            var pen = mb_penalty_t(t, w, 0, dd, alpha, l1r, Int(penalty), parts)
            var mean_obj = fa(fd(ld(obj, 0), i2f(Int(n))), pen)
            if one_class != 0:
                mean_obj = fa(mean_obj, fm(alpha, b))
            comptime if HIST:
                kept = mean_obj
                keep = True
            if mean_obj > fs(best, tol):
                no_improve += 1
            else:
                no_improve = 0
            if mean_obj < best:
                best = mean_obj
        if no_improve >= Int(nic):
            if Int(lr) == LR_ADAPTIVE and eta > Float32(1e-6):
                eta = fd(eta, Float32(5))
                no_improve = 0
            else:
                stop = 1
    if tid == 0:
        st(stt, bo, best)
        st(stt, bo + 1, _bits(no_improve))
        st(stt, bo + 2, eta)
        st(cf, 4, eta)
        st(stt, SGD_MB_FLAGS, Float32(stop))
        st(stt, SGD_MB_FLAGS + 1, Float32(failed))
        comptime if HIST:
            if keep:
                st(hist, 1 + Int(epoch), kept)  # store_history (lane w530-t11)
                st(hist, 0, i2f(Int(epoch) + 1))
    witness_end(wf, woff, nonce)


def sgd_mb_end_kernel[HIST: Bool = False](
    w: FP, bias: FP, obj: FP, stt: FP, cf: FP, parts: FP, d: Int32, n: Int32, alpha: Float32, l1r: Float32,
    penalty: Int32, tol: Float32, nic: Int32, lr: Int32, need_obj: Int32, one_class: Int32, par: Int32,
    gate: IP, act: IP, wf: IP, woff: Int32, nonce: Int32, hist: FP, epoch: Int32,
):
    """The epoch end of a fit without early stopping (`_sgd_mb_end_body`): the stopping test on the mean objective."""
    # (the ES words: placeholders the [HIST, False] body never reads)
    _sgd_mb_end_body[HIST, False](
        w, bias, obj, stt, cf, parts, d, n, alpha, l1r, penalty, tol, nic, lr, need_obj, one_class, par, gate, act, wf,
        woff, nonce, hist, epoch, obj, obj, obj, Int32(0), Int32(0),
    )


def sgd_mb_end_es_kernel[HIST: Bool = False](
    w: FP, bias: FP, obj: FP, stt: FP, cf: FP, parts: FP, d: Int32, n: Int32, alpha: Float32, l1r: Float32,
    penalty: Int32, tol: Float32, nic: Int32, lr: Int32, need_obj: Int32, one_class: Int32, par: Int32,
    gate: IP, act: IP, wf: IP, woff: Int32, nonce: Int32, hist: FP, epoch: Int32,
    term: FP, vsc: FP, vden: FP, n_val: Int32, regression: Int32,
):
    """The epoch end of an early-stopped fit (`_sgd_mb_end_body`, lane w698): the test on the held-out score."""
    _sgd_mb_end_body[HIST, True](
        w, bias, obj, stt, cf, parts, d, n, alpha, l1r, penalty, tol, nic, lr, need_obj, one_class, par, gate, act, wf,
        woff, nonce, hist, epoch, term, vsc, vden, n_val, regression,
    )


def sgd_mb_res_kernel(w: FP, bias: FP, res: FP, c: Int32, d: Int32, problems: Int32, one_class: Int32,
                      failed: Int32):
    """Problem c's result words: coef row c, the intercept (one-class: the
    offset 1 - intercept); zeros on a non-finite fit. one_class 2: the
    intercept is the float-float (bias[0], bias[1]) of the one-class
    minibatch (x_linear/sgd.mojo SGD_OC_MB_IMPLICIT), the offset `oc_offset`."""
    var j = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var cc = Int(c)
    if j < dd:
        st(res, cc * dd + j, Float32(0) if failed != 0 else ld(w, j))
    elif j == dd:
        var b = ld(bias, 0)
        var v: Float32
        if failed != 0:
            v = Float32(0)
        elif one_class == 2:
            v = oc_offset(b, ld(bias, 1))
        elif one_class != 0:
            v = fs(Float32(1), b)
        else:
            v = b
        st(res, Int(problems) * dd + cc, v)


@always_inline
def _sgd_ps_end_body[HIST: Bool, ES: Bool](
    w: FP, ps: FP, act: IP, pf: FP, stt: FP, live: IP, d: Int32, n: Int32, problems: Int32, tol: Float32,
    nic: Int32, lr: Int32, need_obj: Int32, par: Int32, epoch: Int32, ps_st: Int32,
    gate: IP, wf: IP, woff: Int32, nonce: Int32, hist: FP, hist_stride: Int32,
    term: FP, vsc: FP, vden: FP, n_val: Int32, regression: Int32,
):
    """Block c: sgd_one's epoch end for problem c, the body of
    `sgd_ps_end_kernel` (no early stopping) and `sgd_ps_end_es_kernel`,
    whose launches differ in the ES words alone. pf[3c] gets its next rate,
    act[c] its activity; a live problem adds one to live[0]. Nothing runs
    once the loop is done (`gate[0]`): the state stays at the stopping
    epoch's parity. `HIST` (lane w530-t11, store_history; compile time):
    problem c's history block at `hist + c * hist_stride` records `epoch`'s
    mean objective when the stopping test runs (need_obj), the host's
    `sgd_history_keep` words; the default variant never reads `hist`.
    `ES` (lane w698, early stopping; compile time): the test runs on
    problem c's held-out score, its n_val terms at term + c n_val
    (`sgd_ps_val_kernel`, launched before) folded by the block in its
    scratch vsc + c vscratch(n_val) (`sgd_val_score_t`, denominator
    vden[0]), with `sgd_es_patience`: the host's `sgd_one` ES statements;
    HIST records the score. The default variant reads none of them."""
    if ldi(gate, 0) != 0:
        witness_end(wf, woff, nonce)
        return
    var tid = Int(thread_idx.x)
    var c = Int(block_idx.x)
    var dd = Int(d)
    var pp = Int(problems)
    var sst = Int(ps_st)
    var a = (Int(par) * pp + c) * SGD_END_ST
    var bo = ((1 - Int(par)) * pp + c) * SGD_END_ST
    var active = _int(ld(stt, a + 3))
    var bad = stack_allocation[1, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    if tid == 0:
        bad[unsafe_offset=0] = 0
    barrier()
    if active != 0:
        var hi = ld(ps, sst * c + 4)
        var lo = ld(ps, sst * c + 5)
        for j in range(tid, dd, Int(block_dim.x)):
            if not _ok(ws_mul(ld(w, c * dd + j), hi, lo)):
                bad[unsafe_offset=0] = 1
    barrier()
    var best = ld(stt, a)
    var no_imp = _int(ld(stt, a + 1))
    var eta = ld(stt, a + 2)
    var epochs = _int(ld(stt, a + 4))
    var failed = _int(ld(stt, a + 5))
    var kept = Float32(0)
    var keep = False
    if active != 0:
        epochs = Int(epoch) + 1
        if not (_ok(ld(ps, sst * c)) and bad[unsafe_offset=0] == 0):
            failed = 1
            active = 0
        else:
            comptime if ES:
                # early stopping (lane w698): the block folds problem c's held-out terms (uniform: active, the
                # finite word and need_obj are the block's); tol None (need_obj 0) never counts
                if need_obj != 0:
                    var nv = Int(n_val)
                    var vt = team_at(tid, Int(block_dim.x), vsc, 0, 0, 0)
                    var score = sgd_val_score_t(vt, term.unsafe_offset(c * nv), nv, ld(vden, 0), regression != 0,
                                                vsc.unsafe_offset(c * vscratch(nv)))
                    comptime if HIST:
                        kept = score
                        keep = True
                    var pat = sgd_es_patience(score, best, no_imp, tol)
                    best = pat[0]
                    no_imp = pat[1]
            else:
                var mean_obj = fd(ld(ps, sst * c + 2), i2f(Int(n)))
                comptime if HIST:
                    kept = mean_obj
                    keep = need_obj != 0
                if need_obj != 0 and mean_obj > fs(best, tol):
                    no_imp += 1
                else:
                    no_imp = 0
                if mean_obj < best:
                    best = mean_obj
            if no_imp >= Int(nic):
                if Int(lr) == LR_ADAPTIVE and eta > Float32(1e-6):
                    eta = fd(eta, Float32(5))
                    no_imp = 0
                else:
                    active = 0
    if tid == 0:
        st(stt, bo, best)
        st(stt, bo + 1, _bits(no_imp))
        st(stt, bo + 2, eta)
        st(stt, bo + 3, _bits(active))
        st(stt, bo + 4, _bits(epochs))
        st(stt, bo + 5, _bits(failed))
        st(pf, 3 * c, eta)
        act.unsafe_store(c, Int32(active))
        if active != 0:
            _ = Atomic[Int32].fetch_add(live, Int32(1))
        comptime if HIST:
            if keep:
                var block = c * Int(hist_stride)  # store_history (lane w530-t11)
                st(hist, block + 1 + Int(epoch), kept)
                st(hist, block, i2f(Int(epoch) + 1))
    witness_end(wf, woff, nonce)


def sgd_ps_end_kernel[HIST: Bool = False](
    w: FP, ps: FP, act: IP, pf: FP, stt: FP, live: IP, d: Int32, n: Int32, problems: Int32, tol: Float32,
    nic: Int32, lr: Int32, need_obj: Int32, par: Int32, epoch: Int32, ps_st: Int32,
    gate: IP, wf: IP, woff: Int32, nonce: Int32, hist: FP, hist_stride: Int32,
):
    """The epoch end of a fit without early stopping (`_sgd_ps_end_body`): the stopping test on the mean objective."""
    # (the ES words: placeholders the [HIST, False] body never reads)
    _sgd_ps_end_body[HIST, False](
        w, ps, act, pf, stt, live, d, n, problems, tol, nic, lr, need_obj, par, epoch, ps_st, gate, wf, woff, nonce,
        hist, hist_stride, ps, ps, ps, Int32(0), Int32(0),
    )


def sgd_ps_end_es_kernel[HIST: Bool = False](
    w: FP, ps: FP, act: IP, pf: FP, stt: FP, live: IP, d: Int32, n: Int32, problems: Int32, tol: Float32,
    nic: Int32, lr: Int32, need_obj: Int32, par: Int32, epoch: Int32, ps_st: Int32,
    gate: IP, wf: IP, woff: Int32, nonce: Int32, hist: FP, hist_stride: Int32,
    term: FP, vsc: FP, vden: FP, n_val: Int32, regression: Int32,
):
    """The epoch end of an early-stopped fit (`_sgd_ps_end_body`, lane w698): the test on the held-out scores."""
    _sgd_ps_end_body[HIST, True](
        w, ps, act, pf, stt, live, d, n, problems, tol, nic, lr, need_obj, par, epoch, ps_st, gate, wf, woff, nonce,
        hist, hist_stride, term, vsc, vden, n_val, regression,
    )


def sgd_ps_res_kernel(w: FP, ps: FP, stt: FP, res: FP, d: Int32, problems: Int32, one_class: Int32, par: Int32,
                      ps_st: Int32):
    """The result words from the final state (parity par): coef = wscale * v,
    the intercept (one-class: `oc_offset`), zeros for a failed problem; the
    epochs maximum and the status by thread 0 over the P problems."""
    var q = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var pp = Int(problems)
    var sst = Int(ps_st)
    if q < pp * dd:
        var c = q // dd
        var f = _int(ld(stt, (Int(par) * pp + c) * SGD_END_ST + 5))
        st(res, q, Float32(0) if f != 0 else ws_mul(ld(w, q), ld(ps, sst * c + 4), ld(ps, sst * c + 5)))
    elif q < pp * dd + pp:
        var c = q - pp * dd
        var f = _int(ld(stt, (Int(par) * pp + c) * SGD_END_ST + 5))
        var v = Float32(0)
        if f == 0:
            v = oc_offset(ld(ps, sst * c), ld(ps, sst * c + 3)) if one_class != 0 else ld(ps, sst * c)
        st(res, q, v)
    elif q == pp * dd + pp:
        var mx = 0
        var status = 0
        for c in range(pp):
            var base = (Int(par) * pp + c) * SGD_END_ST
            if _int(ld(stt, base + 5)) != 0:
                status = -1
            else:
                mx = max(mx, _int(ld(stt, base + 4)))
        st(res, q, i2f(mx))
        st(res, q + 1, i2f(status))


# ------------------------------------------------ the epoch order and the targets on the device
def sgd_ys_kernel(y: FP, ys: FP, idx: IP, n: Int32, k: Int32, c: Int32, one_class: Int32):
    """Problem c's +-1 targets (sgd_fit's statements) and the identity order,
    a thread a row."""
    var i = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
    if i < Int(n):
        var v: Float32
        if one_class != 0:
            v = Float32(1)  # sgd_fit's one-class target (y is not read)
        else:
            var yv = ld(y, i)
            if Int(k) == 0:
                v = yv
            elif Int(k) == 2:
                v = Float32(1) if yv == Float32(1) else Float32(-1)
            else:
                v = Float32(1) if yv == i2f(Int(c)) else Float32(-1)
        st(ys, i, v)
        idx.unsafe_store(i, Int32(i))


def sgd_iota_kernel(idx: IP, n: Int32, problems: Int32):
    """Every problem's identity order: idx[c n + i] = i."""
    var q = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if q < nn * Int(problems):
        idx.unsafe_store(q, Int32(q % nn))


def sgd_perm_kernel(idx: IP, n: Int32, seed_lo: Int32, seed_hi: Int32, epoch: Int32, c0: Int32, problems: Int32,
                    gate: IP):
    """The epoch order of problems c0 .. c0 + problems - 1 (seed + 1000003 c),
    a thread a row: `perm_at` (x_linear/ops.mojo, DEVIATION 5004 revised),
    the host column's `perm_fill` order. Nothing once the loop is done."""
    if ldi(gate, 0) != 0:
        return
    var q = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if q < nn * Int(problems):
        var cl = q // nn
        var i = q - cl * nn
        var seed = (UInt64(UInt32(seed_hi)) << 32) | UInt64(UInt32(seed_lo))
        var sc = seed + UInt64(1000003) * UInt64(Int(c0) + cl)
        idx.unsafe_store(q, Int32(perm_at(i, nn, perm_key(sc, Int(epoch)))))


# ------------------------------------------------ averaged SGD and early stopping on the device (lane w698)
# x_linear/sgd.mojo AVERAGED SGD AND EARLY STOPPING. The fits that ask for either take the three-launch minibatch
# form and the block per-sample form (x_linear/device.mojo `_SgdMbEpochs`, `_SgdPsEpochs`); these kernels are theirs
# alone, the default fit launches none of them.
def sgd_perm_es_kernel(idx: IP, order: IP, n_tr: Int32, stride: Int32, seed_lo: Int32, seed_hi: Int32, epoch: Int32,
                       c0: Int32, problems: Int32, shuffled: Int32, gate: IP):
    """Early stopping's epoch order of problems c0 .. c0 + problems - 1, a thread a position: idx[cl stride + r] =
    order[perm_at(r, n_tr, key)] (shuffled; the key of `sgd_perm_kernel`) or order[r] (the training rows ascending),
    the host's `sgd_order_fill`. Nothing once the loop is done; idempotent (a witness rerun writes the same words)."""
    if ldi(gate, 0) != 0:
        return
    var q = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
    var nt = Int(n_tr)
    if q < nt * Int(problems):
        var cl = q // nt
        var r = q - cl * nt
        var pos = r
        if shuffled != 0:
            var seed = (UInt64(UInt32(seed_hi)) << 32) | UInt64(UInt32(seed_lo))
            var sc = seed + UInt64(1000003) * UInt64(Int(c0) + cl)
            pos = perm_at(r, nt, perm_key(sc, Int(epoch)))
        idx.unsafe_store(cl * Int(stride) + r, order.unsafe_load(pos))


def sgd_val_den_kernel(lab: FP, swp: FP, order: IP, n_tr: Int32, n_val: Int32, has_sw: Int32, regression: Int32,
                       term: FP, vsc: FP, vden: FP, wf: IP, woff: Int32, nonce: Int32):
    """The validation score's denominator once a fit, one block: `sgd_val_den_t` (the host's statements; `lab` the
    targets of a regressor) into vden[0]."""
    var tid = Int(thread_idx.x)
    var t = team_at(tid, Int(block_dim.x), vsc, 0, 0, 0)
    var den = sgd_val_den_t(t, lab, swp, has_sw != 0, order, Int(n_tr), Int(n_val), regression != 0, term, vsc)
    if tid == 0:
        st(vden, 0, den)
    witness_end(wf, woff, nonce)


def sgd_mb_val_kernel(x: FP, ys: FP, swp: FP, order: IP, w: FP, bias: FP, term: FP, n_tr: Int32, n_val: Int32,
                      d: Int32, has_sw: Int32, regression: Int32, gate: IP, wf: IP, woff: Int32, nonce: Int32):
    """The minibatch epoch's held-out terms, a thread a held-out row: `sgd_val_pred` at the epoch's weights (wscale
    (1, 0)) and `sgd_val_term` against the problem's target ys[i], the host's `sgd_val_score_host` rows. Nothing
    once the loop is done."""
    if ldi(gate, 0) == 0:
        var r = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
        if r < Int(n_val):
            var i = Int(order.unsafe_load(Int(n_tr) + r))
            var p = sgd_val_pred(x, i, Int(d), w, 0, Float32(1), Float32(0), ld(bias, 0))
            st(term, r, sgd_val_term(p, ld(ys, i), ld(swp, i) if has_sw != 0 else Float32(1), regression != 0))
    witness_end(wf, woff, nonce)


def sgd_ps_val_kernel(x: FP, lab: FP, swp: FP, order: IP, w: FP, ps: FP, act: IP, term: FP, n_tr: Int32,
                      n_val: Int32, d: Int32, problems: Int32, k: Int32, has_sw: Int32, regression: Int32,
                      ps_st: Int32, gate: IP, wf: IP, woff: Int32, nonce: Int32):
    """The per-sample epoch's held-out terms of every live problem, a thread a (problem, held-out row): problem c's
    v times its wscale (ps[sst c + 4], ps[sst c + 5]) plus its intercept (ps[sst c]) (`sgd_val_pred`), against its
    target `_sgd_target(k, c, lab[i])`, into term[c n_val + r]. Nothing for a stopped problem or once the loop is
    done."""
    if ldi(gate, 0) == 0:
        var q = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
        var nv = Int(n_val)
        var dd = Int(d)
        var sst = Int(ps_st)
        if q < nv * Int(problems):
            var c = q // nv
            var r = q - c * nv
            if ldi(act, c) != 0:
                var i = Int(order.unsafe_load(Int(n_tr) + r))
                var p = sgd_val_pred(x, i, dd, w, c * dd, ld(ps, sst * c + 4), ld(ps, sst * c + 5), ld(ps, sst * c))
                var y = _sgd_target(Int(k), c, ld(lab, i))
                st(term, q, sgd_val_term(p, y, ld(swp, i) if has_sw != 0 else Float32(1), regression != 0))
    witness_end(wf, woff, nonce)


def sgd_avg_res_kernel(avg: FP, avg_b: FP, res: FP, at: Int32, c0: Int32, pc: Int32, d: Int32, problems: Int32,
                       one_class: Int32, pt: IP, u_end: Int32, avg_a: Int32):
    """The average block of the result words (x_linear/sgd_loop_words.mojo `sgd_avg_word`, [P x d | P | P] at `at`) for
    problems c0 .. c0 + pc - 1 from the running averages (avg: pc x d weights, avg_b: pc intercepts), a thread a
    word; SGDOneClassSVM's intercept word is its offset_ = 1 - the averaged intercept (the host's words). The started
    word is 1 when the problem's next sample count (u_end >= 0: the minibatch driver's; else the per-sample kernel's own
    pt[cl]) is past the average's start avg_a."""
    var q = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var np = Int(pc)
    if q < np * dd:
        var cl = q // dd
        st(res, Int(at) + (Int(c0) + cl) * dd + (q - cl * dd), ld(avg, q))
    elif q < np * dd + np:
        var cl = q - np * dd
        var v = ld(avg_b, cl)
        st(res, Int(at) + Int(problems) * dd + Int(c0) + cl, fs(Float32(1), v) if one_class != 0 else v)
    elif q < np * dd + 2 * np:
        var cl = q - np * dd - np
        var u = Int(u_end) if u_end >= 0 else Int(ldi(pt, cl))
        st(res, Int(at) + Int(problems) * dd + Int(problems) + Int(c0) + cl, i2f(1 if u > Int(avg_a) else 0))


# ------------------------------------------------ the epoch loop's activity words and criteria
def sgd_mb_ovr_act_kernel(
    stt: FP, act: IP, epw: IP, live: IP, problems: Int32, epoch: Int32, gate: IP, wf: IP, woff: Int32,
    nonce: Int32,
):
    """The one-vs-rest epoch's activity, one thread a problem (SGD_END_TPB a
    block), after every problem's `sgd_mb_end_kernel`: a problem that ran
    this epoch records it (epw[c] = epoch + 1, the host loop's epoch count)
    and stops on its stop or failed word (act[c] = 0), else adds one to
    live[0]. The caller zeroes live[0] first, in the same witness unit (a
    rerun recounts the same problems). Nothing once the loop is done."""
    if ldi(gate, 0) == 0:
        var c = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
        if c < Int(problems) and ldi(act, c) != 0:
            sti(epw, c, Int(epoch) + 1)
            var o = c * SGD_MB_WORDS + SGD_MB_FLAGS
            if ld(stt, o) != Float32(0) or ld(stt, o + 1) != Float32(0):
                sti(act, c, 0)
            else:
                _ = Atomic[Int32].fetch_add(live, Int32(1))
    witness_end(wf, woff, nonce)


def sgd_mb_ovr_res_kernel(w: FP, bias: FP, stt: FP, epw: IP, res: FP, d: Int32, problems: Int32):
    """The one-vs-rest minibatch fit's result words on the device, one thread
    a word: coef row c and intercept c (`sgd_mb_res_kernel`'s, zeros for a
    problem whose failed word is set), then the epochs maximum over the
    problems that did not fail and the status (-1 when one failed) by one
    thread, as `sgd_ps_res_kernel` writes them."""
    var q = Int(block_idx.x) * SGD_END_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var pp = Int(problems)
    if q < pp * dd:
        var c = q // dd
        var failed = ld(stt, c * SGD_MB_WORDS + SGD_MB_FLAGS + 1) != Float32(0)
        st(res, q, Float32(0) if failed else ld(w, q))
    elif q < pp * dd + pp:
        var c = q - pp * dd
        var failed = ld(stt, c * SGD_MB_WORDS + SGD_MB_FLAGS + 1) != Float32(0)
        st(res, q, Float32(0) if failed else ld(bias, c))
    elif q == pp * dd + pp:
        var mx = 0
        var status = 0
        for c in range(pp):
            if ld(stt, c * SGD_MB_WORDS + SGD_MB_FLAGS + 1) != Float32(0):
                status = -1
            else:
                mx = max(mx, ldi(epw, c))
        st(res, q, i2f(mx))
        st(res, q + 1, i2f(status))


def sgd_flags_crit_kernel(words: IP, flags: FP, it: Int32):
    """The minibatch loop's criterion, one thread, after the epoch end:
    while the loop runs it stores the iteration (`it`, 1-based) and, when
    the epoch end raised its stop or failed word (flags[0], flags[1]), the
    stopping iteration and the done word; failed also lands in STEP_FAIL
    (code 1). Once done it changes nothing."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    if ldi(words, STEP_DONE) != 0:
        return
    sti(words, STEP_ITER, Int(it))
    var failed = ld(flags, 1) != Float32(0)
    if failed or ld(flags, 0) != Float32(0):
        if failed:
            sti(words, STEP_FAIL, 1)
        sti(words, STEP_STOP_ITER, Int(it))
        sti(words, STEP_DONE, 1)


def sgd_live_crit_kernel(words: IP, live: IP, it: Int32):
    """The one-vs-rest and per-sample loops' criterion, one thread: done
    when no problem is live (live[0] == 0) after epoch `it`. Once done it
    changes nothing."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    if ldi(words, STEP_DONE) != 0:
        return
    sti(words, STEP_ITER, Int(it))
    if ldi(live, 0) == 0:
        sti(words, STEP_STOP_ITER, Int(it))
        sti(words, STEP_DONE, 1)
