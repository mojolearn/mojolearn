# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""sequence/seam_operand_model.mojo IN A SPLIT BUILD (lane w951, 2026-12-26; staged over it by tools/ops/capi_split.py, the
"overlay"): the same name, asking the unit that holds an operand format's model table for the entry's code address
instead of naming the table: the reduced formats' unit (capi/split/unit_operandsnn.mojo answers SEAM_OPERANDSNN_ENTRY) or
the binary64 form's (capi/split/unit_doublesnn.mojo answers SEAM_DOUBLESNN_ENTRY; lane w972), whichever the word's row of
core/operand_formats.mojo names. So the unit that holds the multi-layer perceptron's member (nnmodels) compiles no
operand-format file. Asked once a fit or predict call of a model built with an operand format other than 'float32'; the
unit is opened at its first use and kept (core/split_unit.mojo), its entry's address is kept here per section
(afterwards one acquire load), and the member then calls the entry as the single library does: nothing is added per
launch. A float32 model never reaches this file, so it opens neither unit; a model of one unit's formats never opens the
other. Imports no family or stack module (capi/split/front/autograd/seam_nnrt_entries.mojo's form): the formats' table
and the seam words are leaves of the shared floor."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.operand_formats import OPERAND_FORMAT_LAST, OPERAND_UNIT_DOUBLES, operand_format_unit
from core.seam_ids_operandsnn import SEAM_DOUBLESNN_ENTRY, SEAM_OPERANDSNN_ENTRY
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_DOUBLESNN, SPLIT_UNIT_OPERANDSNN

#: the words a section holds: one a format's word, 0 .. OPERAND_FORMAT_LAST (word 0, 'float32', is never asked)
comptime _WORDS = OPERAND_FORMAT_LAST + 1


struct SplitOperandFormatEntries(Defaultable, Movable):
    """The operand-format model units' entry addresses per section (core/split_unit.mojo SPLIT_SECTION):
    `entries[section * (OPERAND_FORMAT_LAST + 1) + word]`, 0 until the first answer (written with a release store, read
    with an acquire load; two first askers store the same address). The units are never closed, so an address stays
    valid. The length follows the formats' table (lane w972: no count to keep beside it)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * _WORDS, fill=Int64(0))


# (a new name with the table's own length: the six-word store "MojolearnSplitOperandsnnEntriesV1" of lanes w951 / w970
# is no longer made)
comptime _ENTRIES = SharedSlot[SplitOperandFormatEntries, "MojolearnSplitOperandFormatEntriesV1", 1]


def _operand_format_entry(word: Int) raises -> NativeDescriptorCall:
    """The entry of operand format `word` on this library's column: its address from the word's unit at its first use on
    this section, kept in `SplitOperandFormatEntries` (afterwards one acquire load), as the thin C function type
    (core/split_unit.mojo `_entry_of`'s form)."""
    if word < 1 or word > OPERAND_FORMAT_LAST:
        raise Error("RuntimeError: mojolearn core: no model entry for operand format word " + String(word))
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(
        SPLIT_SECTION * _WORDS + word)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if address == 0:
        var addresses: List[Int] = [Int(Pointer(to=address))]
        # which unit holds the word's table: the formats' one table says (once a section a format)
        if operand_format_unit(word) == OPERAND_UNIT_DOUBLES:
            var ints: List[Int] = [word]
            _ = split_unit_seam(SPLIT_UNIT_DOUBLESNN, SEAM_DOUBLESNN_ENTRY, addresses, ints^)
        else:
            var ints: List[Int] = [word]
            _ = split_unit_seam(SPLIT_UNIT_OPERANDSNN, SEAM_OPERANDSNN_ENTRY, addresses, ints^)
        if address == 0:
            raise Error("RuntimeError: mojolearn core: no unit answered the model entry of operand format word "
                + String(word))
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(address))
    var held = address
    var entry = Pointer(to=held).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = held
    return entry


def operand_format_entry_mlp_model(word: Int) raises -> NativeDescriptorCall:
    """The model table of the operand format whose word is `word`, as the single form answers it."""
    return _operand_format_entry(word)
