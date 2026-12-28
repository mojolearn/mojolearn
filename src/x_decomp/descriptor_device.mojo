# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The x_decomp kernel-call table of the GPU binding (x_decomp/descriptor_schema.mojo):
# one `abi("C")` dispatch function, exported by bindings/_mojolearn_x_decomp.mojo
# as the capsule `x_decomp_native_api_v1`. Address operations run on DevExec
# (the same executor `ew_py[DevExec]` etc. use); resident operations call the
# typed entries of x_decomp/resident.mojo that the `dev_*_py` doors of
# providers/python/x_decomp_resident_pyapi.mojo call, with the same checks.
# No numeric change: the same kernels, the same operands, the same order.
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from x_decomp.cells import F32Ptr
from x_decomp.device import DevExec
from x_decomp.resident import (
    pool_alloc, pool_free, dev_upload_run, dev_download_run, dev_ew_run, dev_gemm_run,
    dev_svd_run, dev_orth_diag_run,
    dev_colsum_run, dev_rowsum_run, dev_sqdist_run, dev_move_run, dev_upload_finite_run,
    dev_rand_run, dev_absmax_run, dev_lu_run, dev_lu_aux_run, dev_code_rows_run, dev_eigh_to_run,
    IDN_LU_RESIDENT, IDN_CODE_RESIDENT, IDN_EIGH_RESIDENT, IDN_SVD_RESIDENT,
)
from x_decomp.select_dev import (
    dev_reduce_run, dev_order_f_run, dev_argmin_all_run, dev_select_smallest_run, dev_order_small_run,
)
from x_decomp.resident_qr import dev_geqrf_run, dev_orgqr_run, dev_triu_run
from x_decomp.resident_train import (
    dev_from_train_run, dev_to_train_run, dev_tsqr_r_run, dev_tsqr_q_run, dev_finite_run, dev_r_signs_run,
    dev_lu_gesv_run,
)
from x_decomp.s_linalg_fast import LU_RESIDENT_ENTRIES, dev_lu_factor_in_run, dev_lu_solve_in_run
from x_decomp.qfix import LU_QFIX, TSVD_QFIX
from x_decomp.s_linalg_fast import s_flags_run
from x_decomp.descriptor_ops import xd_address_op, xd_is_address_op, xd_f32, xd_float, xd_i32
from x_decomp.descriptor_schema import (
    XD_ABI_NAME, XD_MODE, XD_CAPABILITIES, XD_CAP_HOST, XD_CAP_RESIDENT, XD_CAP_DEV_SVD, XD_DEV_ORDER_SMALL,
    XD_DEV_ALLOC, XD_DEV_FREE, XD_DEV_UPLOAD, XD_DEV_DOWNLOAD, XD_DEV_EW, XD_DEV_GEMM,
    XD_DEV_COLSUM, XD_DEV_ROWSUM, XD_DEV_SQDIST, XD_DEV_MOVE, XD_DEV_ISO_GATHER_MIN, XD_DEV_UPLOAD_FINITE,
    XD_CELL_ADD, XD_CELL_MIN, XD_MV_TAKE_ROWS, XD_MV_TAKE_COLS,
    XD_DEV_REDUCE, XD_DEV_ORDER, XD_DEV_SVD, XD_DEV_ORTH_DIAG, XD_VENDOR, xd_vendor_code,
    XD_LU_RESID, XD_S_FLAGS, XD_QFIX_FLAGS, XD_DEV_RAND, XD_DEV_ABSMAX, XD_DEV_LU, XD_DEV_LU_AUX,
    XD_DEV_CODE_ROWS, XD_DEV_EIGH_TO, XD_DEV_ARGMIN_ALL, XD_DEV_SELECT_SMALLEST,
    XD_DEV_GEQRF, XD_DEV_ORGQR, XD_DEV_TRIU,
    XD_DEV_FROM_TRAIN, XD_DEV_TO_TRAIN, XD_DEV_TSQR_R, XD_DEV_TSQR_Q,
    XD_DEV_FINITE, XD_DEV_R_SIGNS, XD_DEV_LU_GESV, XD_DEV_LU_FACTOR_IN, XD_DEV_LU_SOLVE_IN,
    XD_RBM_PHASE, xd_validate_call, xd_dim,
)
from x_decomp.rbm_device import rbm_phase_device
from x_decomp.descriptor_owner_ops import xd_is_owner_op
from x_decomp.descriptor_owner_device import xd_owner_device_op
from x_decomp.descriptor_factor_ops import xd_is_factor_op, xd_factor_op
from x_decomp.pca_randomized_dev import DevRDev
from x_decomp.decomp_owner_dev import DevDecomp
from x_decomp.descriptor_mani_device import xd_mani_device_op
from x_decomp.descriptor_mani_schema import xd_is_mani_op, XD_CAP_DEV_LU, XD_CAP_DEV_EIGH, XD_CAP_LLE_ORDERED
from gemm.afn_apple_gate import AFN_GEMM_APPLE
from core.shared_slot import SharedSlot


# `xd_iso_gather_min` and `xd_resident_op` moved unchanged to x_decomp/descriptor_resident.mojo (lane
# untangle-loads-2, 2026-12-02), shared with LinearRegression's TSQR table (x_decomp/tsqr_descriptor_device.mojo).
from x_decomp.descriptor_resident import xd_resident_op


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def x_decomp_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _x_decomp_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _x_decomp_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                       ff: Int, nf: Int, result: Int, context: Int,
                       sink: NativeDescriptorError) abi("C") -> Int:
    try:
        xd_validate_call(operation, na, np, nf, result)
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var answer = 0
        if operation == XD_MODE:
            answer = GLOBAL_NUMERIC_MODE
        elif operation == XD_VENDOR:
            answer = xd_vendor_code(String(COMPILED_VENDOR))
        elif operation == XD_CAPABILITIES:
            answer = XD_CAP_HOST | XD_CAP_RESIDENT
            comptime if IDN_SVD_RESIDENT:
                answer |= XD_CAP_DEV_SVD
            # lane entangled-mkit: the entries the manifold kit probed by name
            comptime if IDN_LU_RESIDENT:
                answer |= XD_CAP_DEV_LU
            comptime if IDN_EIGH_RESIDENT:
                answer |= XD_CAP_DEV_EIGH
            comptime if AFN_GEMM_APPLE:
                answer |= XD_CAP_LLE_ORDERED
        elif xd_is_address_op(operation):
            answer = xd_address_op[DevExec](operation, a, p, ff)
        elif xd_is_owner_op(operation):
            answer = xd_owner_device_op(operation, a, p, ff)
        elif xd_is_factor_op(operation):
            answer = xd_factor_op[DevExec, DevRDev, True, DevDecomp](operation, a, p, ff)
        elif xd_is_mani_op(operation):
            answer = xd_mani_device_op(operation, a, p, ff)
        elif operation == XD_RBM_PHASE:
            answer = rbm_phase_device(p, ff)
        else:
            answer = xd_resident_op[True](operation, p, ff, a)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = answer
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct XDecompDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(XD_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(x_decomp_device_v1)


# The extension image owns the table and name borrowed by PyCapsule. A named
# global is process-wide, so the name carries the image's numeric mode (as
# x_neighbors/device_ops.mojo names its context): the identical and fast
# images loaded together must each export their own dispatch function.
comptime _X_DECOMP_DEVICE_API_NAME = "MojolearnXDecompDeviceAPIIdenticalv1V1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXDecompDeviceAPIFastv1V1"
comptime X_DECOMP_DEVICE_API = SharedSlot[XDecompDeviceAPI, _X_DECOMP_DEVICE_API_NAME]
