# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR FAMILY'S DEVICE DECISION, HANDED OUT (lane untangle3, 2026-12-09; untangle2-meta-AUDIT.md section I,
O9). The causal family's device nuisances (causal/device.mojo `dev_scores`, causal/device_dr.mojo `_scores`) score a
fitted logistic model on rows already on the device: glm/qn_infer.mojo `qn_scores_resident` on the caller's
DeviceContext and buffers, its uploaded weight buffer kept by the caller until its next synchronize.

In the single library the function here is that call, inlined (@always_inline: the same statement the caller made,
nothing added). A split build stages capi/split/front/glm/seam_qn_scores.mojo over this file: the same name and
signature; the weight buffer is CREATED IN THE CALLER'S IMAGE (on the caller's context, the size the coefficients have)
and the linear unit (capi/split/unit_linear.mojo answers SEAM_QN_SCORES_RESIDENT) fills it and enqueues the decision
(glm/qn_infer.mojo `qn_scores_into`: the same upload and launch, in the same order) with every buffer BY ADDRESS. No
device buffer is moved across an image boundary, the QN kernels stay compiled in, and launched by, the linear unit.

COST (Care): once per fitted nuisance model (causal/device_dr.mojo: a driver loop over the 3k fold models, per base
estimator) or per propensity predict; nothing per row. Ids: core/seam_ids_meta.mojo (544).
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_meta import SEAM_QN_SCORES_RESIDENT
from glm.qn_infer import qn_scores_resident


@always_inline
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
    """glm/qn_infer.mojo `qn_scores_resident` (the caller keeps the returned weight buffer until its synchronize)."""
    return qn_scores_resident(ctx, x, coef_ptr, scores, n_rows, n_features, fit_intercept, n_targets)
