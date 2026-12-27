# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FP8 MODEL UNIT'S SEAM WORDS (lane w951, 2026-12-26; seam ids 800-809): the numbers a family unit's call into the
FP8 model unit (capi/split/unit_fpeightnn.mojo) carries through `core/split_unit.mojo` SPLIT_OP_SEAM. Constants only, no
import: the single form (sequence/seam_fp8_model.mojo), its split form (capi/split/front/sequence/seam_fp8_model.mojo)
and the unit root import it; it is never overlaid.

THE RULE (core/seam_ids_nnrt.mojo): a family's COARSE call into another unit is a seam, resolved once per that coarse
operation. Here: the model table's entry, asked by the multi-layer perceptron's member once a fit or predict call of a
model built with operand_format='fp8' (one acquire load after the first); every launch of that fit or predict then runs
inside the unit, through no seam."""

# ---- the seam (ints[0] of SPLIT_OP_SEAM)

#: The unit's entry: ints[1] one of the FP8NN_ENTRY_* words below, addresses[0] an Int the unit sets to the entry's code
#: address.
comptime SEAM_FP8NN_ENTRY = 800

# ---- the entries (ints[1] of SEAM_FP8NN_ENTRY): each the column's entry (host on the CPU library, device on a GPU one)

#: sequence/fp8_model_host_dispatch.mojo / sequence/fp8_model_device_dispatch.mojo `fp8_model_native_v1`
comptime FP8NN_ENTRY_MLP_MODEL = 0
#: the count of the entries above (the split form's table has this many words a section)
comptime FP8NN_ENTRY_COUNT = 1
