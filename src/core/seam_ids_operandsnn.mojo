# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPERAND-FORMAT MODEL UNITS' SEAM WORDS (lane w951, 2026-12-26; seam ids 800-809): the numbers a family unit's call
into a unit that holds an operand format's model table carries through `core/split_unit.mojo` SPLIT_OP_SEAM: the reduced
formats' unit (capi/split/unit_operandsnn.mojo) and the binary64 form's (capi/split/unit_doublesnn.mojo; lane w972).
Constants only, no import: the single form (sequence/seam_operand_model.mojo), its split form
(capi/split/front/sequence/seam_operand_model.mojo) and the two unit roots import it; it is never overlaid.

THE RULE (core/seam_ids_nnrt.mojo): a family's COARSE call into another unit is a seam, resolved once per that coarse
operation. Here: the model table's entry of one operand format, asked by the multi-layer perceptron's member once a fit
or predict call of a model built with that format (one acquire load after the first); every launch of that fit or
predict then runs inside the unit, through no seam.

NO WORD A FORMAT (lane w972, 2026-12-27): an entry is named by its format's WORD (core/operand_formats.mojo, the one
table), and which unit answers a word is that table's `operand_format_unit`. The six OPERANDSNN_ENTRY_* constants and
their count, which a new format had to extend, are gone."""

# ---- the seams (ints[0] of SPLIT_OP_SEAM); ints[1] the operand format's word, addresses[0] an Int the unit sets to the
# entry's code address (the column's entry: host on the CPU library, device on a GPU one)

#: The reduced formats' unit's entry of a word (sequence/operand_model_entries.mojo `operand_model_entry`).
comptime SEAM_OPERANDSNN_ENTRY = 800
#: The binary64 unit's entry of a word (sequence/f64_model_entries.mojo `f64_model_entry`).
comptime SEAM_DOUBLESNN_ENTRY = 801
