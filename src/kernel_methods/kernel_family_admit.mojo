# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INPUT ADMISSION OF THE KERNEL FAMILIES (lane fam1-b, 2026-12-06): KernelSvm (MEMBER_FAMILY_KERNEL_SVM,
svm/kernel_svm_member.mojo: SVC, SVR) and KernelRidge (MEMBER_FAMILY_KERNEL_RIDGE,
kernel_methods/kernel_ridge_member.mojo). Every check here is one the Python door makes BEFORE its member call and
the member does not make (or makes in other words), with the door's words and in the door's order, so a caller with
no Python (the C library, R, the Mojo API) is refused as Python refuses. Python-free.

NOT here, because the member already makes the check on every path with the door's words: KernelSvm's class count,
the precomputed square, gamma='scale''s cell count (svm/kernel_svm_member.mojo :663, :670, :719); KernelRidge's X
scan, chi2 sign, precomputed square and y rows (kernel_ridge_member.mojo, MEMBER_CAN_TEST_ROWS); KernelApprox's X
scan, chi2 sign and n_components (kernel_methods/kernel_approx_member.mojo, MEMBER_CAN_TEST_ROWS); the Gp members'
X / y scans and y rows (gaussian_process/gp_member.mojo :505, :595). Those families need no function here.

The Python doors keep their own copies for now (fam1-common.md: bindings/ is not edited in this pass). Who calls
these: core/member_host_surface.mojo `member_host_admit` / `member_host_admit_weights` dispatch to
`kernel_family_host_admit` / `kernel_family_admit_weights` for families 6 and 7 (a shared-file edit listed in
fam1-b-RESULT.md; this lane edits no shared file).

THE DOORS' ORDER:
  SVC (bindings/kernel_svm_member_public_door.mojo:788 `ksvm_public_fit`): X's shape; the labels (1-D, the class
      count: the member); "mojolearn SVC: y has m entries, X has n rows" (:837); the precomputed square (the
      member); the host X scan (bindings/svc_kernel_rows_unpack.mojo:68 `_svm_x_scan`: "Input X contains NaN or
      infinity (SVC)." through core/admitted_refusals.mojo `admitted_finite_refuse`); the sample weights
      (bindings/admitted_family_door.mojo:470 `admit_family_weights`, allow_negative False: non-finite, negative,
      all zero, in that order). The C path's class codes are checked in range (C path only: the Python door
      encodes the labels itself; the forest's words of core/member_host_surface.mojo).
  SVR (same door): "Input y contains NaN or infinity (SVR)." (:843), "mojolearn SVR: y has m entries, X has n
      rows" (:846), the X scan, the weights.
  queries (SVC / SVR predict, decision_function, predict_proba, score): the X scan of the host route
      (`_ksvm_query_x`; a GPU route's resident entry tests X and answers its status words with the same text).
  KernelRidge (bindings/kernel_methods_boundary_unpack.mojo:331 `km_krr_fit_unpack`): y finite
      ("ValueError: Input y contains NaN or infinity", bindings/kernel_public_lifecycle_pyapi_unpack.mojo:139
      `kernel_public_finite`: the member's own y test says "... (KernelRidge)."), then y's rows (the member's
      `km_check_targets`, same words), ..., the sample weights as SVC's.

Cost (AGENTS.md "Care"): each scan is one pass split over the host's cores (core/host_finite_scan.mojo,
core/admitted_weights.mojo, core/admitted_ids.mojo), once per public call, where the Python door makes the same
pass on the host route. On a GPU column a KernelSvm QUERY's X is tested inside the device entry, as the Python door
does (lane PASS2-WIRE: core/member_host_surface.mojo `member_host_x_deferred_kernel_svm` skips the host scan here; a
precomputed kernel keeps it). Nothing runs inside a member's loop.
"""
from core.abi.abi_core import MemberMatrix, MEMBER_OP_FIT
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_families import MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE
from core.host_finite_scan import host_all_finite_f32
from core.admitted_refusals import admitted_finite_refuse
from core.admitted_ids import admitted_codes_in_range
from core.admitted_weights import admitted_weight_status, WEIGHTS_NONFINITE, WEIGHTS_NEGATIVE, WEIGHTS_ALL_ZERO
from core.admitted_weights import WEIGHTS_WORDS_NONFINITE, WEIGHTS_WORDS_NEGATIVE, WEIGHTS_WORDS_ZERO
from neighbors.fp_run import fp_shape_check, fp_admit_run, FpRows
from x_neighbors.fp_cells import FP_TANIMOTO, FP_MINMAX
from core.abi.abi_core import MemberPlan
from neighbors.neighbors_native_driver import XnDriver
from core.device_work_lock import DeviceWorkHold

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: The kinds (svm/kernel_svm_member.mojo KINDS; kernel_methods/kernel_ridge_member.mojo KIND).
comptime KERNEL_SVM_SVC = 0
comptime KERNEL_SVM_SVR = 1
# lane w732: NuSVC admits as SVC, NuSVR (3) as SVR
comptime KERNEL_SVM_NU_SVC = 2

#: bindings/admitted_family_door.mojo FAMILY_NONFINITE_WEIGHTS / FAMILY_NEGATIVE_WEIGHTS / FAMILY_ZERO_WEIGHTS, the
#: words `admit_family_weights` raises (the same bytes; core/member_host_surface.mojo writes the first two too).
#: (lane w1090c: the texts themselves are core/admitted_weights.mojo's, which weights admitted in a device slot say too)
comptime KERNEL_WEIGHTS_NONFINITE: StaticString = WEIGHTS_WORDS_NONFINITE
comptime KERNEL_WEIGHTS_NEGATIVE: StaticString = WEIGHTS_WORDS_NEGATIVE
comptime KERNEL_WEIGHTS_ZERO: StaticString = WEIGHTS_WORDS_ZERO

# lane split-seams-b: KERNEL_RIDGE_Y_TESTED, KERNEL_SVM_FP_ADMITTED, the fingerprint kernel codes,
# `kernel_family_fit_flags` and `kernel_svm_fingerprint` live in core/kernel_admit_words.mojo (the shared door reads them
# without compiling this admission), imported back for this module's callers
from core.kernel_admit_words import (
    KERNEL_RIDGE_Y_TESTED, KERNEL_SVM_FP_ADMITTED, KERNEL_SVM_FP_TANIMOTO_CODE, KERNEL_SVM_FP_MINMAX_CODE,
    kernel_family_fit_flags, kernel_svm_fingerprint,
)


# TOMBSTONE-NOTE (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C30): `kernel_family_estimator` is
# gone: a state made by name carries its schema estimator (core/member_schema_state.mojo); recoverable at the parent
# of the commit that removed it.


def _finite_f32(view: MemberMatrix) -> Bool:
    """True when a dense host float32 view holds only finite words (one parallel pass); another view: True (the
    member's own view refusal speaks for it)."""
    if not view.dense_host(MEMBER_F32):
        return True
    return host_all_finite_f32(_F32P(unsafe_from_address=view.data), view.rows * view.cols)


def kernel_svm_admit_fit(kind: Int, x: MemberMatrix, y: MemberMatrix, classes: Int, est: String,
                         scan_x: Bool = True) raises:
    """A KernelSvm fit's y and X, in `ksvm_public_fit`'s order (module note): SVC its rows (and the C path's codes
    in range), SVR its finite test and rows; then X's host scan (`scan_x` False: a fingerprint fit, whose rows the
    member admits; lane M-SVM)."""
    var n = x.rows
    if kind == KERNEL_SVM_SVC or kind == KERNEL_SVM_NU_SVC:
        if y.given() and y.rows != n:
            raise Error("mojolearn " + est + ": y has " + String(y.rows) + " entries, X has " + String(n) + " rows")
        if (y.dense_host(MEMBER_I32) and classes > 0
                and not admitted_codes_in_range(y.data, y.rows * y.cols, 0, classes)):
            raise Error("ValueError: y holds a class code outside 0 .. " + String(classes - 1)
                + " (the C API takes the labels encoded as codes; " + est + ")")
    else:
        if y.given() and y.cols > 1:
            # audit deleted-doors-audit: the deleted door's refusal first (old bindings/kernel_svm_member_public_door
            # .mojo:841-842 `_as_targets`); the member answered "X and y have different numbers of rows" (a wrong
            # reason). An (n, 1) y is one column here (the C view keeps no rank); one compare per fit
            raise Error("ValueError: mojolearn " + est + ": y must be 1-D, got 2-D shape (" + String(y.rows) + ", "
                + String(y.cols) + ")")
        if not _finite_f32(y):
            raise Error("Input y contains NaN or infinity (" + est + ").")
        if y.given() and y.rows != n:
            raise Error("mojolearn " + est + ": y has " + String(y.rows) + " entries, X has " + String(n) + " rows")
    if scan_x and not _finite_f32(x):
        admitted_finite_refuse(1, est)


def kernel_ridge_admit_fit(x: MemberMatrix, y: MemberMatrix) raises:
    """A KernelRidge fit's y finite test in the door's words (`kernel_public_finite`), before the member's y rows
    and X tests (the member makes those in the door's words). The only scan of y on the C path: the wiring sets
    `kernel_family_fit_flags` (KERNEL_RIDGE_Y_TESTED) on the FIT call, and the member then skips its own y scan."""
    if not _finite_f32(y):
        raise Error("ValueError: Input y contains NaN or infinity")


def kernel_family_admit_weights(weights: MemberMatrix) raises:
    """The sample weights as `admit_family_weights(..., allow_negative=False)` admits them: non-finite, then
    negative, then all zero (core/admitted_weights.mojo `admitted_weight_status`: one parallel pass). Not given
    (rows 0): nothing. Their length against X is the member's (`_weights`: "sample_weight and X have different
    numbers of rows")."""
    if not weights.given():
        return
    var status = 0
    if weights.dense_host(MEMBER_F32):
        status = admitted_weight_status[DType.float32](_F32P(unsafe_from_address=weights.data), weights.rows, False)
    elif weights.dense_host(MEMBER_F64):
        status = admitted_weight_status[DType.float64](_F64P(unsafe_from_address=weights.data), weights.rows, False)
    else:
        return  # another view: the member's own view refusal
    if status == WEIGHTS_NONFINITE:
        raise Error(String(KERNEL_WEIGHTS_NONFINITE))
    if status == WEIGHTS_NEGATIVE:
        raise Error(String(KERNEL_WEIGHTS_NEGATIVE))
    if status == WEIGHTS_ALL_ZERO:
        raise Error(String(KERNEL_WEIGHTS_ZERO))


def kernel_family_host_admit(family: Int, kind: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                             classes: Int, est: String) raises:
    """`member_host_admit` for families 6 and 7 (module note). A fit: the family's y and X checks; any other
    operation of KernelSvm: X's host scan (KernelRidge's member tests its queries itself)."""
    kernel_family_host_admit_x(family, kind, operation, x, y, classes, est, False)


def kernel_family_host_admit_x(family: Int, kind: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                               classes: Int, est: String, x_tested_by_member: Bool) raises:
    """`kernel_family_host_admit` with `x_tested_by_member` (lane M-SVM): True when X's finite scan is not the
    door's here (a fingerprint-kernel SVC / SVR, `kernel_svm_fingerprint`: X is fingerprint rows, admitted by the
    member as the Python door admits them, the MinMax counts' own words), so a fit makes the y checks only. False:
    `kernel_family_host_admit`, unchanged. (A KernelSvm QUERY with its X tested elsewhere is skipped whole by the
    caller, core/member_host_surface.mojo `member_host_admit`.)"""
    if family == MEMBER_FAMILY_KERNEL_SVM:
        if operation == MEMBER_OP_FIT:
            kernel_svm_admit_fit(kind, x, y, classes, est, not x_tested_by_member)
        elif not x_tested_by_member and not _finite_f32(x):
            admitted_finite_refuse(1, est)
    elif family == MEMBER_FAMILY_KERNEL_RIDGE and operation == MEMBER_OP_FIT:
        kernel_ridge_admit_fit(x, y)


# (the fingerprint codes and `kernel_svm_fingerprint`: core/kernel_admit_words.mojo, imported above)


def kernel_svm_fp_admit_shape(x: MemberMatrix, est: String) raises:
    """The X-shape admission of fingerprint rows, in the Python door's words (bindings/fingerprint_input_unpack.mojo
    `fp_input` -> neighbors/fp_run.mojo `fp_shape_check`: "ValueError: SVC: X must be a non-empty 2-D array, got
    shape (n, w)"), in place of the generic empty-X refusal (`member_host_admit_shape`). Once per public call."""
    fp_shape_check(est, x.rows if x.given() else 0, x.cols if x.given() else 0, "X")


# KERNEL_SVM_FP_ADMITTED: core/kernel_admit_words.mojo (imported above)


def kernel_svm_fp_admit_fit(plan: MemberPlan, settings: List[Float64], x: MemberMatrix, est: String) raises -> Int:
    """THE FIT ADMISSION OF FINGERPRINT ROWS in the Python door's order (lane audit-p3-m-svm;
    bindings/kernel_svm_member_public_door.mojo `ksvm_public_fit` :806-822): X's shape (`kernel_svm_fp_admit_shape`),
    then the MinMax counts (`fp_admit_run`: "ValueError: SVR: X must hold finite non-negative counts for the MinMax
    index") on the route's x_neighbors table (route.fourth, the table the member's Gram matrix runs on), BEFORE the
    labels, y's rows and the weights; the C path checked the counts in the member, after y (a fit with both faults
    was refused for y, Python refuses the counts). Returns the FIT flags the caller ORs into the call:
    KERNEL_SVM_FP_ADMITTED when the counts were checked here (the member then checks nothing again), else 0 (Tanimoto:
    packed bits need no check; a view the member refuses in its own words; a route without the table). The one table
    call holds the device-work lock of the state's member entry for its own duration (no device work outside the
    lock). Once per C fit of a fingerprint SVC / SVR; called only when `kernel_svm_fp_metric` names one."""
    kernel_svm_fp_admit_shape(x, est)
    var metric = kernel_svm_fp_metric(plan.family, settings)
    if metric != FP_MINMAX or not x.dense_host(MEMBER_F32) or not plan.route.has_fourth:
        return 0
    var hold = DeviceWorkHold(plan.member.work)
    fp_admit_run(XnDriver(plan.route.fourth.call), FpRows(x.data, x.data, x.rows, x.rows, x.cols, metric), est)
    hold.give()
    return KERNEL_SVM_FP_ADMITTED


def kernel_svm_fp_metric(family: Int, settings: List[Float64]) -> Int:
    """The fingerprint metric word (x_neighbors/fp_cells.mojo FP_TANIMOTO / FP_MINMAX) of a KernelSvm state's NEW
    words (`settings`), -1 for any other kernel, family or state not made by name. Two compares."""
    if family != MEMBER_FAMILY_KERNEL_SVM or len(settings) < 2:
        return -1
    var code = Int(settings[1])
    if code == KERNEL_SVM_FP_TANIMOTO_CODE:
        return FP_TANIMOTO
    if code == KERNEL_SVM_FP_MINMAX_CODE:
        return FP_MINMAX
    return -1
