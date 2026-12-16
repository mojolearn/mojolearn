# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""glm/seam_qn_scores.mojo IN A SPLIT BUILD (lane untangle3, 2026-12-09; staged over it by tools/ops/capi_split.py,
overlay "glm/seam_qn_scores.mojo", for the front and every unit): the same name and signature. The weight buffer is
created HERE, in the caller's image, on the caller's context, with the size `qn_scores_resident` gives it (the fitted
coefficients: `(n_features + intercept) * n_targets` float32 words); then one call of the linear unit
(capi/split/unit_linear.mojo answers SEAM_QN_SCORES_RESIDENT with glm/qn_infer.mojo `qn_scores_into`: the upload and the
decision launch) with the context and the four buffers BY ADDRESS. The buffer returned was made in this image: no
device buffer crosses an image boundary. Once per fitted nuisance model (the single form's note). Imports no linear
module."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_LINEAR
from core.seam_ids_meta import SEAM_QN_SCORES_RESIDENT


def seam_qn_scores_resident(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mut scores: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_features: Int,
    fit_intercept: Bool,
    n_targets: Int,
) raises -> DeviceBuffer[DType.float32]:
    # the size glm/qn_infer.mojo `qn_scores_resident` allocates (its first statement), on the caller's context
    var n_param = (n_features + (1 if fit_intercept else 0)) * n_targets
    var w = ctx.enqueue_create_buffer[DType.float32](n_param)
    var addresses: List[Int] = [Int(UnsafePointer(to=ctx)), Int(UnsafePointer(to=x)), Int(coef_ptr),
        Int(UnsafePointer(to=scores)), Int(UnsafePointer(to=w))]
    var ints: List[Int] = [n_rows, n_features, 1 if fit_intercept else 0, n_targets]
    _ = split_unit_seam(SPLIT_UNIT_LINEAR, SEAM_QN_SCORES_RESIDENT, addresses, ints^)
    # named again after the call: the unit read them through their addresses
    _ = ctx
    _ = x
    _ = scores
    return w^
