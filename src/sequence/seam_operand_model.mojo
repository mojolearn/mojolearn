# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPERAND FORMAT'S MODEL TABLE ENTRY, AS A FAMILY ASKS FOR IT (lane w951, 2026-12-26, FP8; lane w970, 2026-12-27,
every reduced format; lane w972, 2026-12-27: the binary64 form, and the formats from their one table): the model
descriptor entry that serves the multi-layer perceptron's fit and predict with the operand format whose word is given
(core/operand_formats.mojo; sequence/operand_model_entries.mojo `operand_model_native_v1[word]` for a reduced format,
sequence/f64_model_entries.mojo `f64_model_native_v1[word]` for a binary64 one). In the single library it is the direct
name, inlined (@always_inline: a function pointer, no call added). A split build stages
capi/split/front/sequence/seam_operand_model.mojo over this file: the same name, asking the unit that holds the word's
table (capi/split/unit_operandsnn.mojo; capi/split/unit_doublesnn.mojo) for the entry's address, so the unit that holds
the member (training/mlp_member.mojo, unit nnmodels) compiles no operand-format file and an edit of one does not rebuild
it.

NO LINE A FORMAT: the entries are written by `comptime for` over the table's rows; a new format is a row there.

COST: asked once a fit or predict call of a model built with an operand format other than 'float32' (never by a float32
model, whose member does not reach this line): at most one compare a format here, then the call goes through the entry
exactly as it goes through the float32 table's."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.operand_formats import OPERAND_FORMAT_LAST, OPERAND_UNIT_DOUBLES, operand_format_unit
# the seam words: imported here so a split build's stage (tools/ops/capi_split.py: the closure of the single forms)
# carries the module the split form and the unit roots read
from core.seam_ids_operandsnn import SEAM_DOUBLESNN_ENTRY, SEAM_OPERANDSNN_ENTRY
from sequence.f64_model_entries import f64_model_native_v1
from sequence.operand_model_entries import operand_model_native_v1


@always_inline
def operand_format_entry_mlp_model(word: Int) raises -> NativeDescriptorCall:
    """The model table of the operand format whose word is `word` (1 .. OPERAND_FORMAT_LAST: every format but
    'float32', whose table is the route's own), on this library's column."""
    comptime for format in range(1, OPERAND_FORMAT_LAST + 1):
        if word == format:
            comptime if operand_format_unit(format) == OPERAND_UNIT_DOUBLES:
                return f64_model_native_v1[format]
            else:
                return operand_model_native_v1[format]
    raise Error("RuntimeError: mojolearn core: no model entry for operand format word " + String(word))
