# SPDX-License-Identifier: Apache-2.0
"""The chi2 kernels' negative-input refusal text, in a module that imports nothing (typed-core audit L5, 2026-12-04).

The device fold checks (kernel_methods/estimator.mojo `krr_chi2_fold_check`, `nys_chi2_fold_check`) and the RUN
(kernel_methods/km_door_run.mojo `km_check_nonnegative`) raise the same words. km_door_run imports the host call
plumbing (core/native_descriptor_call.mojo and its closure); the device module imports this file instead, so its
import closure stays what it was before the refactor.
"""


def km_chi2_refuse(where: String) raises:
    raise Error("mojolearn " + where + ": X contains negative values (the chi2 kernels need x >= 0)")
