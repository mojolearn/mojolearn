# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REDUCED-FORMAT MODEL UNIT'S SEAM WORDS (lane w951, 2026-12-26; seam ids 800-809): the numbers a family unit's call
into the reduced-format model unit (capi/split/unit_operandsnn.mojo) carries through `core/split_unit.mojo` SPLIT_OP_SEAM. Constants only, no
import: the single form (sequence/seam_operand_model.mojo), its split form (capi/split/front/sequence/seam_operand_model.mojo)
and the unit root import it; it is never overlaid.

THE RULE (core/seam_ids_nnrt.mojo): a family's COARSE call into another unit is a seam, resolved once per that coarse
operation. Here: the model table's entry, asked by the multi-layer perceptron's member once a fit or predict call of a
model built with a reduced operand format (one acquire load after the first); every launch of that fit or predict then runs
inside the unit, through no seam."""

# ---- the seam (ints[0] of SPLIT_OP_SEAM)

#: The unit's entry: ints[1] one of the OPERANDSNN_ENTRY_* words below, addresses[0] an Int the unit sets to the entry's code
#: address.
comptime SEAM_OPERANDSNN_ENTRY = 800

# ---- the entries (ints[1] of SEAM_OPERANDSNN_ENTRY): each the column's entry (host on the CPU library, device on a GPU one)

#: sequence/operand_model_host_dispatch.mojo / sequence/operand_model_device_dispatch.mojo `fp8_model_native_v1`
comptime OPERANDSNN_ENTRY_MLP_MODEL = 0
# lane w970 (2026-12-27): one entry an operand format of the multi-layer perceptron, in the order of the member's operand
# word less one (training/mlp_member.mojo MLP_OPERAND_*; sequence/operand_mlp_step.mojo OPERAND_FORMAT_*): the same two
# files' `bf16_model_native_v1`, `f16_model_native_v1`, `fp4_model_native_v1`, `int8_model_native_v1`,
# `int15_model_native_v1`. Asked as entry 0 is: once a fit or predict call of a model built with that operand format.
comptime OPERANDSNN_ENTRY_MLP_BF16 = 1
comptime OPERANDSNN_ENTRY_MLP_F16 = 2
comptime OPERANDSNN_ENTRY_MLP_FP4 = 3
comptime OPERANDSNN_ENTRY_MLP_INT8 = 4
comptime OPERANDSNN_ENTRY_MLP_INT15 = 5
#: the count of the entries above (the split form's table has this many words a section)
comptime OPERANDSNN_ENTRY_COUNT = 6
