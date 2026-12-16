# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The chi2 kernels' negative-input refusal text, in a module that imports nothing (typed-core audit L5, 2026-12-04).

The device fold checks (kernel_methods/estimator.mojo `krr_chi2_fold_check`, `nys_chi2_fold_check`) and the host
check `km_check_nonnegative` below (KernelRidge, Nystroem, KernelPCA) raise the same words. A module importing nothing,
so the device module's import closure stays what it was and the cluster family may name it as a kernel family leaf
(tools/ops/layering.json).
"""


def km_chi2_refuse(where: String) raises:
    raise Error("mojolearn " + where + ": X contains negative values (the chi2 kernels need x >= 0)")


def km_check_nonnegative(minimum: Float64, where: String) raises:
    """The chi2 refusal of a negative minimum (KernelRidge, Nystroem, and KernelPCA's pre-image map in the cluster
    family: this module imports nothing, so it is the kernel family's leaf the cluster family may name; moved here
    unchanged from kernel_methods/km_door_run.mojo, w12-audit)."""
    if minimum < 0.0:
        km_chi2_refuse(where)
