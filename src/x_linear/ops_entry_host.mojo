# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column of the x_linear operations table
(core/linear_entry_table_ext.mojo) and the native bodies the CPU binding's
Python exports (bindings/_mojolearn_x_linear_host.mojo) share with it.

The same x_linear/ source as before (`x_linear_fit_host`, the decision
hosts, `class_prep_host`, `spearman_sign_host`); the table entry is called
with the GIL already released by its caller.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_finite_scan import host_all_finite_f32
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_linear.linear_entry_table_ext import (
    XL_OP_FLAGS, XL_OP_FIT, XL_OP_FIT_FOLD, XL_OP_DECISION, XL_OP_DECISION_CODES,
    XL_OP_DECISION_ROWS, XL_OP_HUBER_OUT, XL_OP_CLASS_PREP, XL_OP_SPEARMAN, XL_OP_BAYES_STD,
    XL_FIT_HEADER, xl_ops_check_spans, xl_ops_int32, xl_ops_float32,
)
from x_linear.class_prep import class_prep_host
from x_decomp.ops import FP, IP
from x_linear.ridgecv import ridge_best_alpha
from x_linear.spearman import spearman_sign_host
from x_linear.x_linear_host_impl import (
    x_linear_fit_host, x_linear_decision_host, x_linear_decision_codes_host, x_linear_decision_rows_host,
    x_linear_decision_huber_out_host, x_linear_bayes_std_host,
)
# lane w550-a3a: the row sums of the cross-validated forms (x_linear/path_sums.mojo bodies)
from x_linear.linear_entry_table_ext import XL_OP_RESIDUE, XL_OP_HITS, XL_OP_CODED_XTY
from x_linear.linear_entry_table_ext import XL_SPEARMAN_A_SUMS, XL_SPEARMAN_ADDRESSES_SUMS  # lane w611a
from x_linear.linear_entry_table_ext import XL_HITS_A_SUMS, XL_HITS_ADDRESSES_WEIGHTED  # lane w708b
from x_linear.x_linear_host_impl import x_linear_residue_host, x_linear_hits_host, x_linear_coded_xty_host
# lane w708c: the codes of a decision block
from x_linear.linear_entry_table_ext import XL_OP_BLOCK_CODES, XL_FIT_ADDRESSES_KEPT
from x_linear.x_linear_host_impl import x_linear_block_codes_host
from x_linear.linear_entry_table_ext import XL_OP_DEVIANCE
from x_linear.deviance_host import deviance_host
from x_linear.linear_entry_table_ext import XL_OP_FOLD_IDS  # lane w1090f
from x_linear.logcv import logcv_fold_ids


def xl_x_status_host(xa: Int, count: Int, status: Int):
    """The deferred finite test of X on the CPU column (lane a1b; the
    status word of core/admitted_finite_status.mojo, by the parallel SIMD
    scan of core/host_finite_scan.mojo, without that module's device
    import): the word at host address `status` (0: the door tested X)."""
    if status != 0:
        var finite = count <= 0 or host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=xa), count)
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=status)[unsafe_offset=0] = Int32(0) if finite else Int32(1)


def xl_class_prep_host_run(ca: Int, sa: Int, wa: Int, oa: Int, n: Int, k: Int, balanced: Bool,
                           weighted: Bool) raises -> Int:
    """The GPU column's class prep on the CPU (x_linear/class_prep.mojo):
    the same contract, the same words."""
    if n <= 0 or k < 1 or ca == 0 or wa == 0:
        raise Error("x_linear class prep: n > 0, k > 0, codes and class weights required")
    if weighted and sa == 0:
        raise Error("x_linear class prep: weighted counts need sample weights")
    return class_prep_host(
        IP(unsafe_from_address=ca), FP(unsafe_from_address=sa if sa != 0 else wa), sa != 0,
        FP(unsafe_from_address=wa), n, k, balanced, weighted, FP(unsafe_from_address=oa if oa != 0 else wa),
        oa != 0)


def xl_spearman_host_run(xa: Int, ya: Int, n: Int, sums: Int) raises -> Int:
    """The exact sign of rho; with `sums` (a third address, lane w550-a3a) also the six words of S_xy, S_xx, S_yy."""
    if n <= 0 or xa == 0 or ya == 0:
        raise Error("x_linear spearman: n > 0 and two buffers required")
    return spearman_sign_host(FP(unsafe_from_address=xa), FP(unsafe_from_address=ya), n, sums)


def xl_best_alpha_host_run(scores_addr: Int, n: Int) -> Int:
    """RidgeCV's best alpha index over the n mean CV scores; -1 if all NaN."""
    if n <= 0:
        return -1
    return ridge_best_alpha(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scores_addr), n)


def xl_fold_ids_host_run(codes: Int, dst: Int, n: Int, k: Int, folds: Int) raises -> Int:
    """XL_OP_FOLD_IDS on the CPU column: each row's int32 fold at `dst`, by the host's fold body (x_linear/logcv.mojo
    `logcv_fold_ids`; serial by nature: a row's fold is its rank in its class, in row order)."""
    if n < 1 or k < 1 or folds < 2 or codes == 0 or dst == 0:
        raise Error("x_linear fold ids: n >= 1, k >= 1, folds >= 2 and the codes' and the ids' words required")
    var source = IP(unsafe_from_address=codes)
    var ids = IP(unsafe_from_address=dst)
    var words = List[Float32](length=2 * n, fill=0.0)
    for i in range(n):  # the codes as the body's float32 labels (index bookkeeping, once a call)
        words[i] = Float32(source[unsafe_offset=i])
    var ip: List[Int32] = [Int32(0), Int32(0), Int32(k), Int32(0), Int32(folds)]
    logcv_fold_ids(FP(unsafe_from_address=Int(words.unsafe_ptr())), n, IP(unsafe_from_address=Int(ip.unsafe_ptr())))
    for i in range(n):  # and its folds as int32 words
        ids[unsafe_offset=i] = Int32(Int(words[n + i]))
    _ = len(ip)
    return n


def x_linear_ops_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        xl_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if na > 0 and a[unsafe_offset=0] < 0:
            # THE FOLD X WORD (core/fold_x_device.mojo) names a device slot;
            # the host column reads host X only (XL_HAS_SLOT_X is not set here).
            raise Error("x_linear ops: the host column reads no device fold X word")
        if operation == XL_OP_FLAGS:
            # The CPU column has no device fold store.
            r[] = 0
        elif operation == XL_OP_FIT:
            if na == XL_FIT_ADDRESSES_KEPT:
                raise Error("x_linear ops: the host column keeps no fit words on a device")
            var dims: List[Int] = [p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9]]
            var ipl = xl_ops_int32(pp, XL_FIT_HEADER, p[unsafe_offset=8])
            var fpl = xl_ops_float32(ff, p[unsafe_offset=9])
            r[] = x_linear_fit_host(p[unsafe_offset=0], a[unsafe_offset=0], a[unsafe_offset=1], dims, ipl, fpl, a[unsafe_offset=2])
            _ = dims^
            _ = ipl^
            _ = fpl^
        elif operation == XL_OP_FIT_FOLD:
            raise Error("x_linear_fit_fold: only an identical GPU build reads a device fold")
        elif operation == XL_OP_DECISION:
            xl_x_status_host(a[unsafe_offset=0], p[unsafe_offset=0] * p[unsafe_offset=1], p[unsafe_offset=4])
            r[] = x_linear_decision_host(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=2])
        elif operation == XL_OP_DECISION_CODES:
            xl_x_status_host(a[unsafe_offset=0], p[unsafe_offset=0] * p[unsafe_offset=1], p[unsafe_offset=7])
            r[] = x_linear_decision_codes_host(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], p[unsafe_offset=6], a[unsafe_offset=2])
        elif operation == XL_OP_DECISION_ROWS:
            xl_x_status_host(a[unsafe_offset=0], p[unsafe_offset=0] * p[unsafe_offset=1], p[unsafe_offset=5])
            r[] = x_linear_decision_rows_host(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], a[unsafe_offset=2])
        elif operation == XL_OP_HUBER_OUT:
            r[] = x_linear_decision_huber_out_host(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=2], f[unsafe_offset=0], a[unsafe_offset=3])
        elif operation == XL_OP_CLASS_PREP:
            r[] = xl_class_prep_host_run(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0, p[unsafe_offset=3] != 0)
        elif operation == XL_OP_SPEARMAN:
            r[] = xl_spearman_host_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0],
                                       a[unsafe_offset=XL_SPEARMAN_A_SUMS] if na == XL_SPEARMAN_ADDRESSES_SUMS else 0)
        elif operation == XL_OP_BAYES_STD:
            r[] = x_linear_bayes_std_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], f[unsafe_offset=0], f[unsafe_offset=1], a[unsafe_offset=5])
        elif operation == XL_OP_RESIDUE:
            r[] = x_linear_residue_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=3])
        elif operation == XL_OP_HITS:
            xl_x_status_host(a[unsafe_offset=0], p[unsafe_offset=0] * p[unsafe_offset=1], p[unsafe_offset=6])
            r[] = x_linear_hits_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5],
                                     a[unsafe_offset=XL_HITS_A_SUMS] if na == XL_HITS_ADDRESSES_WEIGHTED else 0)
        elif operation == XL_OP_CODED_XTY:
            r[] = x_linear_coded_xty_host(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=2])
        elif operation == XL_OP_BLOCK_CODES:
            r[] = x_linear_block_codes_host(a[unsafe_offset=0], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], a[unsafe_offset=1])
        elif operation == XL_OP_DEVIANCE:
            if p[unsafe_offset=0] < 1 or p[unsafe_offset=1] < 0 or a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0 or a[unsafe_offset=2] == 0 or a[unsafe_offset=4] == 0:
                raise Error("x_linear deviance: n >= 1, d >= 0 and the X, block, y and sums words required")
            xl_x_status_host(a[unsafe_offset=0], p[unsafe_offset=0] * p[unsafe_offset=1], p[unsafe_offset=3])
            deviance_host(FP(unsafe_from_address=a[unsafe_offset=0]), FP(unsafe_from_address=a[unsafe_offset=1]), FP(unsafe_from_address=a[unsafe_offset=2]), a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1],
                          p[unsafe_offset=2] != 0, f[unsafe_offset=0], FP(unsafe_from_address=a[unsafe_offset=4]))
            r[] = p[unsafe_offset=0]
        elif operation == XL_OP_FOLD_IDS:
            r[] = xl_fold_ids_host_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
        else:
            r[] = xl_best_alpha_host_run(a[unsafe_offset=0], p[unsafe_offset=0])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct XLinearOpsHostAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(x_linear_ops_host_v1)


comptime _OPS_SLOT = "MojolearnXLinearOpsHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXLinearOpsHostFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime XLINEAR_OPS_HOST_API = SharedSlot[XLinearOpsHostAPI, _OPS_SLOT]
