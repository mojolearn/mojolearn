# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of the x_linear operations table
(core/linear_entry_table_ext.mojo) and the native bodies the GPU binding's
Python exports (bindings/_mojolearn_x_linear.mojo) share with it.

Each body is the former Python export's body after its arguments were
unpacked: the same checks, the same kernels and the same words. The table
entry is called with the GIL already released by its caller; the Python
exports release it around the same bodies.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_zero import enqueue_fill
from model_selection.msel_device_x import msel_fold_entry_context, msel_device_x_f32
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_linear.linear_entry_table_ext import (
    XL_OP_FLAGS, XL_OP_FIT, XL_OP_FIT_FOLD, XL_OP_DECISION, XL_OP_DECISION_CODES,
    XL_OP_DECISION_ROWS, XL_OP_HUBER_OUT, XL_OP_CLASS_PREP, XL_OP_SPEARMAN,
    XL_OP_BEST_ALPHA, XL_OP_BAYES_STD, XL_HAS_FIT_FOLD, XL_HAS_SLOT_X, XL_FIT_HEADER, XL_FOLD_HEADER,
    xl_ops_check_spans, xl_ops_int32, xl_ops_float32,
)
from x_linear.class_prep_device import class_prep_device
from x_linear.device import (
    fit_device, ridge_resident, decision_device, decision_codes_device, decision_rows_device,
    decision_huber_out_device, SGD_IDN_DEV_FINITE, linear_ctx, bayes_std_device,
)
# lane w550-a3a: the row sums of the cross-validated forms on the device (x_linear/path_sums.mojo bodies)
from x_linear.linear_entry_table_ext import XL_OP_RESIDUE, XL_OP_HITS, XL_OP_CODED_XTY
from x_linear.linear_entry_table_ext import XL_SPEARMAN_A_SUMS, XL_SPEARMAN_ADDRESSES_SUMS  # lane w611a
from x_linear.device import residue_device, hits_device, coded_xty_device
from x_linear.linear_entry_table_ext import XL_HITS_A_SUMS, XL_HITS_ADDRESSES_WEIGHTED  # lane w708b
from x_linear.device import hits_weighted_device
# lane w708c: the leave-one-out predictions kept on the device, and the codes of a decision block
from x_linear.linear_entry_table_ext import XL_OP_BLOCK_CODES, XL_FIT_A_KEPT, XL_FIT_ADDRESSES_KEPT
from x_linear.device import block_codes_device, _ridge_device
from x_linear.linear_entry_table_ext import XL_OP_DEVIANCE
from x_linear.deviance_device import deviance_device
from x_linear.linear_entry_table_ext import XL_OP_FOLD_IDS  # lane w1090f: a stratified cv's folds of codes in a slot
from x_linear.logcv_grid import lcv_fold_ids_slot
from x_linear.dispatch import isotonic_abi_check, ALGO_SGD, ALGO_RIDGE
from x_linear.finite_device import XLIN_IDN_DEV_FINITE
from x_decomp.ops import FP, IP
from x_linear.ridgecv import ridge_best_alpha
from x_linear.spearman_device import spearman_sign_device
from x_linear.x_linear_input_impl import x_linear_finite_device


def _fp(addr: Int) raises -> FP:
    if addr == 0:
        raise Error("x_linear: null float32 buffer address")
    return FP(unsafe_from_address=addr)


def xl_fit_device_run(a: Int, x_addr: Int, y_addr: Int, n: Int, d: Int, n_x: Int, n_y: Int, n_out: Int,
                      n_fw: Int, n_iw: Int, ipl: List[Int32], fpl: List[Float32], out_addr: Int,
                      kept: Int = 0) raises -> Int:
    """`x_linear_fit`: one fit route into the flat float32 result. `kept` (lane w708c; 0: none): the fold X word of the
    slot that keeps Ridge's leave-one-out predictions (x_linear/ridge_grid.mojo `ridge_fit_grid`)."""
    if n <= 0 or d < 0 or n_out <= 0:
        raise Error("x_linear: positive dimensions required")
    isotonic_abi_check(a, n, n_y, n_out, n_fw, n_iw, len(ipl))
    var x = _fp(x_addr)
    var y = _fp(y_addr)
    var out = _fp(out_addr)
    # lane/idn-sgd-multiblock: the SGD grids test the uploaded words on the
    # device (x_linear/device.mojo SGD_IDN_DEV_FINITE; the same error)
    # lane/fam-linear: every other route does the same on the X it uploads
    # (x_linear/finite_device.mojo XLIN_IDN_DEV_FINITE; the same error)
    # The fallback finite scans (builds without the device-side checks) are
    # native device work over host pointers, before the fit, with the same
    # refusals.
    var host_scan = not ((SGD_IDN_DEV_FINITE and a == ALGO_SGD) or (XLIN_IDN_DEV_FINITE and a != ALGO_SGD))
    # THE FOLD X WORD (core/fold_x_device.mojo): a build whose grids test X
    # where they upload it reads the slot there; a FAST build's scan tests a
    # fold slot on the device (`x_linear_finite_device`, lane vdf-scope-linear3).
    if host_scan:
        x_linear_finite_device(x, n_x, "X")
        x_linear_finite_device(y, n_y, "y")
    if kept != 0:
        if a != ALGO_RIDGE or d <= 0 or kept > 0:
            raise Error("x_linear: only a Ridge fit keeps its leave-one-out predictions, in a device slot")
        _ridge_device(linear_ctx(), x, n_x, y, n_y, n, d, ipl, fpl, n_out, out, kept)
        return n_out
    fit_device(a, x, n_x, y, n_y, n, d, ipl, fpl, n_out, n_fw, n_iw, out)
    return n_out


def xl_fit_fold_device_run(a: Int, base_id: Int, base_rows: Int, index_id: Int, y_addr: Int, n: Int, d: Int,
                           n_x: Int, n_y: Int, n_out: Int, ipl: List[Int32], fpl: List[Float32],
                           out_addr: Int) raises -> Tuple[Int, Int]:
    """`x_linear_fit_fold` (lane a8c-device-x-linear-prep-rfe; IDENTICAL GPU
    builds): the Ridge fit over a model-selection fold resident on the device,
    gathered straight into the fit's X buffer with the finite and range tests
    in the same pass. Returns (finite word, range word); a nonzero word means
    the result is not to be read and the door refuses."""
    if a != ALGO_RIDGE:
        raise Error("x_linear_fit_fold: only the Ridge fit (algo 8) reads a device fold; algo " + String(a))
    if n <= 0 or d <= 0 or n_out <= 0:
        raise Error("x_linear: positive dimensions required")
    if n_x != n * d:
        raise Error("x_linear_fit_fold: dims[2] must be n * d (the fold's X words)")
    var y = _fp(y_addr)
    var out = _fp(out_addr)
    var ctx = msel_fold_entry_context()
    var dx = ctx.enqueue_create_buffer[DType.float32](n * d)
    var dst = ctx.enqueue_create_buffer[DType.int32](2)
    enqueue_fill[DType.int32](ctx, dst, Int32(0))
    msel_device_x_f32(ctx, base_id, base_rows, d, index_id, n, dx, dst.unsafe_ptr(), 0)
    var words = ctx.enqueue_create_host_buffer[DType.int32](2)
    ctx.enqueue_copy(dst_buf=words, src_buf=dst)
    # the gather tested X (n_x_test 0); y is tested by the fit as before.
    # ridge_resident synchronizes once at its end, which delivers words.
    ridge_resident(ctx.copy(), dx, 0, y, n_y, n, d, ipl, fpl, n_out, out)
    var finite = Int(words.unsafe_ptr().unsafe_load(0))
    var in_range = Int(words.unsafe_ptr().unsafe_load(1))
    _ = words^
    _ = dst^
    _ = dx^
    return (finite, in_range)


def xl_decision_device_run(x_addr: Int, wb_addr: Int, n: Int, d: Int, k: Int, link: Int, out_addr: Int,
                           status: Int) raises -> Int:
    if n < 0 or d < 0 or k <= 0:
        raise Error("x_linear: positive dimensions required")
    decision_device(_fp(x_addr), _fp(wb_addr), n, d, k, link, _fp(out_addr), status)
    return n * k


def xl_decision_codes_device_run(x_addr: Int, wb_addr: Int, n: Int, d: Int, k: Int, link: Int, strict: Int,
                                 below: Int, above: Int, out_addr: Int, status: Int) raises -> Int:
    if n < 0 or d < 0 or k <= 0:
        raise Error("x_linear: positive dimensions required")
    decision_codes_device(_fp(x_addr), _fp(wb_addr), n, d, k, link, strict, below, above,
                          IP(unsafe_from_address=out_addr), status)
    return n


def xl_decision_rows_device_run(x_addr: Int, wb_addr: Int, n: Int, d: Int, k: Int, link: Int, rows_mode: Int,
                                out_addr: Int, status: Int) raises -> Int:
    if n < 0 or d < 0 or k <= 0:
        raise Error("x_linear: positive dimensions required")
    decision_rows_device(_fp(x_addr), _fp(wb_addr), n, d, k, link, rows_mode, _fp(out_addr), status)
    return n


def xl_huber_out_device_run(x_addr: Int, wb_addr: Int, n: Int, d: Int, link: Int, y_addr: Int, thr: Float64,
                            flags_addr: Int) raises -> Int:
    if n < 0 or d < 0:
        raise Error("x_linear: positive dimensions required")
    var y = _fp(y_addr)
    var x = _fp(x_addr)
    var wb = _fp(wb_addr)
    if flags_addr == 0:
        raise Error("x_linear: null flag buffer address")
    var flags = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=flags_addr)
    decision_huber_out_device(x, wb, n, d, link, y, thr, flags)
    return n


def xl_class_prep_device_run(ca: Int, sa: Int, wa: Int, oa: Int, n: Int, k: Int, balanced: Bool,
                             weighted: Bool) raises -> Int:
    """Class counts, 'balanced' class weights and per-row class weights on
    the device (x_linear/class_prep.mojo). Returns the largest unweighted
    class count."""
    if n <= 0 or k < 1 or ca == 0 or wa == 0:
        raise Error("x_linear class prep: n > 0, k > 0, codes and class weights required")
    if weighted and sa == 0:
        raise Error("x_linear class prep: weighted counts need sample weights")
    return class_prep_device(
        linear_ctx(), IP(unsafe_from_address=ca), FP(unsafe_from_address=sa if sa != 0 else wa), sa != 0,
        FP(unsafe_from_address=wa), n, k, balanced, weighted, FP(unsafe_from_address=oa if oa != 0 else wa),
        oa != 0)


def xl_bayes_std_device_run(x_addr: Int, s_addr: Int, ev_addr: Int, offset_addr: Int, cols_addr: Int, n: Int,
                            d: Int, dk: Int, form: Int, alpha: Float64, lam: Float64, out_addr: Int) raises -> Int:
    """BayesianRidge (`form` 1: its factor) / ARDRegression (`form` 0: its
    sigma_) predict(return_std=True): the rows' standard deviations
    (x_linear/device.mojo `bayes_std_device`)."""
    if n < 0 or d < 0 or dk < 0 or dk > d or (form == 1 and dk != d):
        raise Error("x_linear bayes std: n >= 0 and 0 <= dk <= d required (dk = d for the factor)")
    if n == 0:
        return 0
    var dst = _fp(out_addr)
    bayes_std_device(_fp(x_addr), _fp(s_addr) if dk > 0 else dst, _fp(ev_addr) if form == 1 and d > 0 else dst,
                     _fp(offset_addr) if d > 0 else dst, cols_addr, n, d, dk, form, Float32(alpha), Float32(lam), dst)
    return n


def xl_residue_device_run(x_addr: Int, wb_addr: Int, y_addr: Int, n: Int, d: Int, k: Int, out_addr: Int) raises -> Int:
    """XL_OP_RESIDUE (lane w550-a3a): the 2k residue sums of a block of path steps (x_linear/device.mojo
    `residue_device`; X and y host words or fold X words)."""
    if n < 0 or d < 0 or k <= 0 or x_addr == 0 or (n > 0 and y_addr == 0):
        raise Error("x_linear residue sums: n >= 0, d >= 0, k > 0 and the X and y words required")
    residue_device(FP(unsafe_from_address=x_addr), _fp(wb_addr), FP(unsafe_from_address=y_addr if n > 0 else wb_addr),
                   n, d, k, _fp(out_addr))
    return 2 * k


def xl_spearman_device_run(xa: Int, ya: Int, n: Int, sums: Int) raises -> Int:
    """The exact sign of rho; with `sums` (a third address, lane w550-a3a) also the six words of S_xy, S_xx, S_yy."""
    if n <= 0 or xa == 0 or ya == 0:
        raise Error("x_linear spearman: n > 0 and two buffers required")
    return spearman_sign_device(linear_ctx(), FP(unsafe_from_address=xa), FP(unsafe_from_address=ya), n, sums)


def xl_best_alpha_run(scores_addr: Int, n: Int) raises -> Int:
    """RidgeCV's best alpha index over the n mean CV scores; -1 if all NaN."""
    if n <= 0:
        return -1
    return ridge_best_alpha(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scores_addr), n)


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def x_linear_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _x_linear_ops_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _x_linear_ops_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        xl_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if operation == XL_OP_FLAGS:
            # XL_HAS_SLOT_X (lane vdf-scope-linear2): every fit route of an
            # IDENTICAL build tests the words it uploads on the device
            # (SGD_IDN_DEV_FINITE, XLIN_IDN_DEV_FINITE), so the fold slot's
            # words get the same refusal; the decisions read X through
            # `fold_x_fill` too. A FAST build's scan tests a fold slot on the
            # device (x_linear/x_linear_input_impl.mojo, lane vdf-scope-linear3),
            # so it reads the word as well.
            comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
                r[] = XL_HAS_FIT_FOLD | XL_HAS_SLOT_X
            else:
                r[] = XL_HAS_SLOT_X
        elif operation == XL_OP_FIT:
            var ipl = xl_ops_int32(pp, XL_FIT_HEADER, p[unsafe_offset=8])
            var fpl = xl_ops_float32(ff, p[unsafe_offset=9])
            r[] = xl_fit_device_run(p[unsafe_offset=0], a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], ipl, fpl, a[unsafe_offset=2],
                                    a[unsafe_offset=XL_FIT_A_KEPT] if na == XL_FIT_ADDRESSES_KEPT else 0)
        elif operation == XL_OP_FIT_FOLD:
            # lane a8c: the fold store is the IDENTICAL base binding's, so only
            # an IDENTICAL GPU build reads a device fold (XL_HAS_FIT_FOLD).
            comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
                var ipl = xl_ops_int32(pp, XL_FOLD_HEADER, p[unsafe_offset=11])
                var fpl = xl_ops_float32(ff, p[unsafe_offset=12])
                var words = xl_fit_fold_device_run(p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=0], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8],
                                                   ipl, fpl, a[unsafe_offset=1])
                var w = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=2])
                w[unsafe_offset=0] = words[0]
                w[unsafe_offset=1] = words[1]
                r[] = p[unsafe_offset=8]
            else:
                raise Error("x_linear_fit_fold: only an identical GPU build reads a device fold")
        elif operation == XL_OP_DECISION:
            r[] = xl_decision_device_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=2], p[unsafe_offset=4])
        elif operation == XL_OP_DECISION_CODES:
            r[] = xl_decision_codes_device_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], a[unsafe_offset=2], p[unsafe_offset=7])
        elif operation == XL_OP_DECISION_ROWS:
            r[] = xl_decision_rows_device_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], a[unsafe_offset=2], p[unsafe_offset=5])
        elif operation == XL_OP_HUBER_OUT:
            r[] = xl_huber_out_device_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=2], f[unsafe_offset=0], a[unsafe_offset=3])
        elif operation == XL_OP_CLASS_PREP:
            r[] = xl_class_prep_device_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0, p[unsafe_offset=3] != 0)
        elif operation == XL_OP_SPEARMAN:
            r[] = xl_spearman_device_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0],
                                         a[unsafe_offset=XL_SPEARMAN_A_SUMS] if na == XL_SPEARMAN_ADDRESSES_SUMS else 0)
        elif operation == XL_OP_BAYES_STD:
            r[] = xl_bayes_std_device_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], f[unsafe_offset=0], f[unsafe_offset=1], a[unsafe_offset=5])
        elif operation == XL_OP_RESIDUE:
            r[] = xl_residue_device_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=3])
        elif operation == XL_OP_HITS:
            if p[unsafe_offset=0] < 0 or p[unsafe_offset=1] < 0 or p[unsafe_offset=2] <= 0 or a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0 or (p[unsafe_offset=0] > 0 and a[unsafe_offset=2] == 0):
                raise Error("x_linear hits: n >= 0, d >= 0, k > 0 and the X, block and truth words required")
            if na == XL_HITS_ADDRESSES_WEIGHTED and p[unsafe_offset=0] > 0:
                r[] = hits_weighted_device(_fp(a[unsafe_offset=0]), _fp(a[unsafe_offset=1]), a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6],
                                           _fp(a[unsafe_offset=XL_HITS_A_SUMS]))
            else:
                r[] = hits_device(_fp(a[unsafe_offset=0]), _fp(a[unsafe_offset=1]), a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6])
        elif operation == XL_OP_CODED_XTY:
            if p[unsafe_offset=0] < 0 or p[unsafe_offset=1] < 0 or p[unsafe_offset=2] <= 0 or a[unsafe_offset=2] == 0 or (p[unsafe_offset=0] > 0 and (a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0)):
                raise Error("x_linear coded X'y: n >= 0, d >= 0, cols > 0 and the X, codes and out words required")
            coded_xty_device(FP(unsafe_from_address=a[unsafe_offset=0]), a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], _fp(a[unsafe_offset=2]))
            r[] = p[unsafe_offset=2] * p[unsafe_offset=1]
        elif operation == XL_OP_BLOCK_CODES:
            if p[unsafe_offset=0] < 0 or p[unsafe_offset=1] <= 0:
                raise Error("x_linear block codes: n >= 0 and k > 0 required")
            block_codes_device(_fp(a[unsafe_offset=0]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], IP(unsafe_from_address=a[unsafe_offset=1]))
            r[] = p[unsafe_offset=0]
        elif operation == XL_OP_DEVIANCE:
            if p[unsafe_offset=0] < 1 or p[unsafe_offset=1] < 0 or a[unsafe_offset=2] == 0:
                raise Error("x_linear deviance: n >= 1, d >= 0 and the X, block, y and sums words required")
            deviance_device(_fp(a[unsafe_offset=0]), _fp(a[unsafe_offset=1]), a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0, p[unsafe_offset=3],
                            f[unsafe_offset=0], _fp(a[unsafe_offset=4]))
            r[] = p[unsafe_offset=0]
        elif operation == XL_OP_FOLD_IDS:
            if p[unsafe_offset=0] < 1 or p[unsafe_offset=1] < 1 or p[unsafe_offset=2] < 2 or a[unsafe_offset=0] == 0 or a[unsafe_offset=1] >= 0:
                raise Error("x_linear fold ids: n >= 1, k >= 1, folds >= 2, the codes' words and a slot for the ids required")
            lcv_fold_ids_slot(linear_ctx(), a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
            r[] = p[unsafe_offset=0]
        else:
            r[] = xl_best_alpha_run(a[unsafe_offset=0], p[unsafe_offset=0])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct XLinearOpsDeviceAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(x_linear_ops_device_v1)


comptime _OPS_SLOT = "MojolearnXLinearOpsDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXLinearOpsDeviceFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime XLINEAR_OPS_DEVICE_API = SharedSlot[XLinearOpsDeviceAPI, _OPS_SLOT]
