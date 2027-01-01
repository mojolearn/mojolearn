# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IGNORED y's CHECKS (lane w6-core, 2026-12-12), ONE body for every estimator whose fit takes a y scikit-learn
ignores but validates: the manifold kinds and TSNE (x_decomp/decomp_families_host_admit.mojo `manifold_ignored_y`,
where this body was written first by old-python-core r2 F14 and lane nf-pa) and the KERNEL_APPROX family's Nystroem /
RBFSampler (kernel_methods/member_admit_kernel.mojo; nf-pb left: the old package checked their ignored y). Moved here so
two units call one body (the decomposition unit and the kernel unit each compile this light core file; it holds no
state).

  ignored_y_check(rows, y, est)   y AS GIVEN (the schema's "y:batch[n,c]?", any dtype): a complex y refused as the
                                  admission refuses one; a float32 / float64 y holding NaN or infinity refused
                                  ("Input y contains NaN or infinity (<Est>)."; an integer, float16 or TEXT y is not
                                  scanned); then a y whose length is not X's rows ("Found input variables with
                                  inconsistent numbers of samples")

Once per fit given y: one parallel finite scan of its words (core/host_finite_scan.mojo); nothing for a fit without y."""
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_C64, MEMBER_C128


def ignored_y_check(rows: Int, y: MemberMatrix, est: String) raises:
    """The module note's checks of a supplied y (the caller has made sure it is a fit given y)."""
    var code = y.dtype & 255
    var count = y.rows * max(y.cols, 1)
    if code == MEMBER_C64 or code == MEMBER_C128:
        # lane nf-pa: a complex y is refused as the old door's float conversion refused it, in the admission's words
        # (core/admission_array.mojo "Complex data not supported")
        raise Error("ValueError: Complex data not supported: y holds "
            + (String("complex64") if code == MEMBER_C64 else String("complex128")) + " values (" + est + ")")
    if count > 0 and y.data != 0 and (code == MEMBER_F32 or code == MEMBER_F64):
        var finite = (host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y.data), count)
                      if code == MEMBER_F32
                      else host_all_finite_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=y.data),
                                               count))
        if not finite:
            raise Error("Input y contains NaN or infinity (" + est + ").")
    if y.rows != rows:
        raise Error("Found input variables with inconsistent numbers of samples: [" + String(rows) + ", "
            + String(y.rows) + "]")
