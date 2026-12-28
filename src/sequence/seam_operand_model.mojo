# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REDUCED-FORMAT MODEL TABLES' ENTRIES, AS A FAMILY ASKS FOR THEM (lane w951, 2026-12-26, FP8; lane w970,
2026-12-27, every operand format): the model descriptor entry that serves the multi-layer perceptron's fit and predict
with one reduced operand format (sequence/operand_model_host_dispatch.mojo, sequence/operand_model_device_dispatch.mojo
`fp8_model_native_v1` and its siblings; core/seam_ids_operandsnn.mojo OPERANDSNN_ENTRY_* names them). In the single library it is
the direct name, inlined (@always_inline: a function pointer, no call added). A split build stages
capi/split/front/sequence/seam_operand_model.mojo over this file: the same name, asking the reduced-format model unit
(capi/split/unit_operandsnn.mojo; SEAM_OPERANDSNN_ENTRY) for the entry's address, so the unit that holds the member
(training/mlp_member.mojo, unit nnmodels) compiles no reduced-format file and an edit of one does not rebuild it.

COST: asked once a fit or predict call of a model built with a reduced operand format (never by a float32 model, whose
member does not reach this line): at most five compares of the entry's number here, then the call goes through the
entry exactly as it goes through the float32 table's. The getter picks the library's column at compile time, as
autograd/seam_nnrt_entries.mojo's do."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# the seam words: imported here so a split build's stage (tools/ops/capi_split.py: the closure of the single forms)
# carries the module the split form and the unit root read
from core.seam_ids_operandsnn import (
    SEAM_OPERANDSNN_ENTRY, OPERANDSNN_ENTRY_COUNT, OPERANDSNN_ENTRY_MLP_BF16, OPERANDSNN_ENTRY_MLP_F16, OPERANDSNN_ENTRY_MLP_FP4,
    OPERANDSNN_ENTRY_MLP_INT15, OPERANDSNN_ENTRY_MLP_INT8, OPERANDSNN_ENTRY_MLP_MODEL,
)
from sequence.operand_model_host_dispatch import (
    fp8_model_native_v1 as _fp8_model_host_v1, bf16_model_native_v1 as _bf16_model_host_v1,
    f16_model_native_v1 as _f16_model_host_v1, fp4_model_native_v1 as _fp4_model_host_v1,
    int8_model_native_v1 as _int8_model_host_v1, int15_model_native_v1 as _int15_model_host_v1,
)
from sequence.operand_model_device_dispatch import (
    fp8_model_native_v1 as _fp8_model_device_v1, bf16_model_native_v1 as _bf16_model_device_v1,
    f16_model_native_v1 as _f16_model_device_v1, fp4_model_native_v1 as _fp4_model_device_v1,
    int8_model_native_v1 as _int8_model_device_v1, int15_model_native_v1 as _int15_model_device_v1,
)


@always_inline
def operandsnn_entry_mlp_model(which: Int) raises -> NativeDescriptorCall:
    """The reduced-format model table `which` (core/seam_ids_operandsnn.mojo OPERANDSNN_ENTRY_*: the operand format's word less
    one) of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if which == OPERANDSNN_ENTRY_MLP_MODEL:
            return _fp8_model_host_v1
        if which == OPERANDSNN_ENTRY_MLP_BF16:
            return _bf16_model_host_v1
        if which == OPERANDSNN_ENTRY_MLP_F16:
            return _f16_model_host_v1
        if which == OPERANDSNN_ENTRY_MLP_FP4:
            return _fp4_model_host_v1
        if which == OPERANDSNN_ENTRY_MLP_INT8:
            return _int8_model_host_v1
        if which == OPERANDSNN_ENTRY_MLP_INT15:
            return _int15_model_host_v1
    else:
        if which == OPERANDSNN_ENTRY_MLP_MODEL:
            return _fp8_model_device_v1
        if which == OPERANDSNN_ENTRY_MLP_BF16:
            return _bf16_model_device_v1
        if which == OPERANDSNN_ENTRY_MLP_F16:
            return _f16_model_device_v1
        if which == OPERANDSNN_ENTRY_MLP_FP4:
            return _fp4_model_device_v1
        if which == OPERANDSNN_ENTRY_MLP_INT8:
            return _int8_model_device_v1
        if which == OPERANDSNN_ENTRY_MLP_INT15:
            return _int15_model_device_v1
    raise Error("RuntimeError: mojolearn core: no reduced-format model entry " + String(which))
