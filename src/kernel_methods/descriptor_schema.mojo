# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Fixed private ABI metadata shared by provider admission and native engine.
comptime KERNEL_METHOD_OPERATIONS = 20


# Operation ids (the by-name lookup `kernel_method_operation` is gone: the door
# names an operation by its id, kernel_methods/native_call_run.mojo `KM_OP_*`):
# 0 kernel_ridge_fit, 1 kernel_ridge_predict, 2 kernel_ridge_fit_ptr,
# 3 kernel_ridge_predict_ptr, 4 kernel_ridge_resident_prepare,
# 5 kernel_ridge_resident_release, 6 kernel_ridge_predict_resident,
# 7 nystroem_fit_transform_ptr, 8 nystroem_fit, 9 nystroem_fit_ptr,
# 10 nystroem_transform, 11 rbf_sampler_fit, 12 rbf_sampler_transform;
# 13 to 16 are the metadata words and the scale-gamma limbs; 17
# rbf_sampler_fit_transform_resident (KM_FAST_RBF_RESIDENT builds only, flag
# word bit 8; lane typed-core-L2, wave 4b: the RBFSampler member's fit_output,
# the request the `fast` door handed its list entry); 18
# kernel_ridge_resident_rows (lane w1090f; a GPU column: a resident fit's
# X_fit_ into host words, [handle, out], for a state that kept no other copy);
# 19 kernel_ridge_predict_members (lane w1448; a GPU column: operation 6 for
# several fits over one handle's rows).


def kernel_method_scalar_mask(operation: Int) raises -> Tuple[Int, Int]:
    if operation == 0:
        return (8, 224)
    if operation == 1:
        return (10, 224)
    if operation == 2:
        return (8, 224)
    if operation == 3:
        return (10, 96)
    if operation == 4:
        return (3, 0)
    if operation == 5:
        return (0, 0)
    if operation == 6 or operation == 19:
        return (10, 96)
    if operation == 7:
        return (8, 48)
    if operation == 8:
        return (8, 48)
    if operation == 9:
        return (8, 48)
    if operation == 10:
        return (9, 48)
    if operation == 11:
        return (4, 4)
    if operation == 12:
        return (7, 52)
    if operation == 17:
        return (5, 4)
    if operation == 18:
        return (0, 0)
    raise Error("kernel methods provider: unknown operation schema")
