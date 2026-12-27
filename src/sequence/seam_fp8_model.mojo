# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FP8 MODEL TABLE'S ENTRY, AS A FAMILY ASKS FOR IT (lane w951, 2026-12-26): the model descriptor entry that serves
the multi-layer perceptron's fit and predict with FP8 operands (sequence/fp8_model_host_dispatch.mojo,
sequence/fp8_model_device_dispatch.mojo `fp8_model_native_v1`). In the single library it is the direct name, inlined
(@always_inline: a function pointer, no call added). A split build stages
capi/split/front/sequence/seam_fp8_model.mojo over this file: the same name, asking the FP8 model unit
(capi/split/unit_fpeightnn.mojo; SEAM_FP8NN_ENTRY) for the entry's address, so the unit that holds the member
(training/mlp_member.mojo, unit nnmodels) compiles no FP8 file and an edit of one does not rebuild it.

COST: asked once a fit or predict call of a model built with operand_format='fp8' (never by a float32 model, whose
member does not reach this line); the call then goes through the entry exactly as it goes through the float32 table's.
The getter picks the library's column at compile time, as autograd/seam_nnrt_entries.mojo's do."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# the seam words: imported here so a split build's stage (tools/ops/capi_split.py: the closure of the single forms)
# carries the module the split form and the unit root read
from core.seam_ids_fp8nn import SEAM_FP8NN_ENTRY, FP8NN_ENTRY_COUNT
from sequence.fp8_model_host_dispatch import fp8_model_native_v1 as _fp8_model_host_v1
from sequence.fp8_model_device_dispatch import fp8_model_native_v1 as _fp8_model_device_v1


@always_inline
def fp8nn_entry_mlp_model() raises -> NativeDescriptorCall:
    """The FP8 model table of the column (`fp8_model_native_v1`)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _fp8_model_host_v1
    else:
        return _fp8_model_device_v1
