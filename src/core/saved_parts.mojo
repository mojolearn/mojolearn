# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SAVED PARTS (lane w776, 2026-12-23): how a member whose state is more than its settings, and that no fit made (a
neural block and its weights, a decode state and session, an optimizer's moments, a causal language model, a byte language
model trainer, a cross-vendor BatchFeed / Worker), hands its WHOLE state to a save (core/member_meta_archive.mojo THE
STATES NO FIT MADE). Its state blob held its settings alone, so the loaded state had none of it and nothing said so.

  EXPORT of MEMBER_BLOCK_SAVED + i   part i of the state (0 .. out_cols - 1; `call.out_cols` the part count), a host view
      the state owns until its next part 0, MEMBER_SAVED_RELEASE or free. Part 0 is asked first and gathers what the
      others need (a device state comes down once, there). Text is MEMBER_U8 bytes, each value NUL-ended (`saved_texts`).
      `call.block` is left as asked: the part is imported under that name.
  EXPORT of MEMBER_BLOCK_SAVED with MEMBER_SAVED_ASK   `call.out_cols` 1 when the state holds more than its settings,
      else 0; nothing gathered. Asked once more right after a load, when `call.dst` (texts) says in words what no file holds
      and the caller gives again (a connection to a Coordinator); no `dst`: everything was restored.
  EXPORT of MEMBER_BLOCK_SAVED with MEMBER_SAVED_RELEASE   the save is over: copies made for it are dropped.
  IMPORT of MEMBER_BLOCK_SAVED + i   part i (borrowed for the call: copied in), in order, none left out and none twice (the
      load refuses a file whose parts are not 0, 1, 2 ...), the last with MEMBER_IMPORT_DONE, which checks the whole and
      takes it; the state was made by name from the saved settings, or by
  NEW with MEMBER_NEW_BLANK   an empty state of the kind in word 0, filled by the import (a state a method answered:
      `allocate_state`, `CausalLM.load`, `block`: it has no settings to be made from). It is never called before that.

A CROSS_VENDOR or NN_LAYER state made by name for its parts is told so with MEMBER_NEW_LOADED (core/member_host_door.mojo
`_new_made`): a Worker then makes no trainer of its own and a layer draws no weights, which the parts bring.
A state that has a file of its own instead (a GraphIR, a filled SingleCellData) RAISES at MEMBER_SAVED_ASK, naming it: a
save never writes less than the state without saying so.

WHICH FAMILIES (`member_saves_parts`, `member_saves_whole`): asked by the archive (core/member_meta_archive.mojo), by a
clone (core/member_state_ops.mojo) and by a session that is given such a state as a value (autograd/member_node.mojo): its
settings are not the whole of it.

A part is a view or an owned copy of a view through core/member_walk.mojo (`walk_view_*`, `walk_take_*`) and the byte and
text forms below: no member reads an address for it. The words come from a file: a member checks every count and size it
uses at MEMBER_IMPORT_DONE, in words. No state here. Cost: nothing on a step, a decode or a forward; once per part per save or
load (one view, or one copy).
"""
from core.member_abi import MemberCall, MemberMatrix, MEMBER_BLOCK_FAMILY, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_families import (
    MEMBER_FAMILY_CROSS_VENDOR, MEMBER_FAMILY_LM_BYTE, MEMBER_FAMILY_LM_CAUSAL, MEMBER_FAMILY_NN_BLOCK,
    MEMBER_FAMILY_NN_GENERATOR, MEMBER_FAMILY_NN_LAYER, MEMBER_FAMILY_NN_OPTIM, MEMBER_FAMILY_NN_SCHEDULE,
    MEMBER_FAMILY_NN_SEQUENTIAL, MEMBER_FAMILY_NN_SESSION, MEMBER_FAMILY_RANDSTREAM,
)
from core.member_family_single_cell_data import MEMBER_FAMILY_SINGLE_CELL_DATA
from core.member_walk import _take, _view

#: the first part's block name (the parts follow it), above every family's own names and MEMBER_BLOCK_HELD; the two
#: export flags and the NEW flag
comptime MEMBER_BLOCK_SAVED = MEMBER_BLOCK_FAMILY + 16384
comptime MEMBER_SAVED_ASK = 4194304  # 2^22
comptime MEMBER_SAVED_RELEASE = 8388608  # 2^23
comptime MEMBER_NEW_BLANK = 16777216  # 2^24 (above MEMBER_NEW_LOADED)


def member_saves_parts(family: Int) -> Bool:
    """A family whose member hands its whole state as parts, or refuses in words the one it cannot hand (module note;
    lane w776). A few compares."""
    return (family == MEMBER_FAMILY_NN_BLOCK or family == MEMBER_FAMILY_NN_OPTIM or family == MEMBER_FAMILY_LM_CAUSAL
            or family == MEMBER_FAMILY_LM_BYTE or family == MEMBER_FAMILY_CROSS_VENDOR or family == MEMBER_FAMILY_NN_LAYER
            or family == MEMBER_FAMILY_NN_SCHEDULE or family == MEMBER_FAMILY_NN_GENERATOR
            or family == MEMBER_FAMILY_NN_SESSION or family == MEMBER_FAMILY_RANDSTREAM
            or family == MEMBER_FAMILY_SINGLE_CELL_DATA)


def member_saves_whole(family: Int) -> Bool:
    """A family whose states may hold more than their settings with no fit having run (core/member_meta_archive.mojo THE
    STATES NO FIT MADE): saved with their member's state whenever they do. A few compares."""
    return member_saves_parts(family) or family == MEMBER_FAMILY_NN_SEQUENTIAL


#: where a state blob holds the C interface version and the schema of the library that wrote it (core/member_meta_archive.mojo
#: `meta_state_bytes`: 16 bytes of tag, then the format's version, the length and the checksum, eight bytes each)
comptime _BLOB_ABI_AT = 40
comptime _BLOB_SCHEMA_AT = 48


def saved_blob_versions(bytes: List[UInt8], mut abi: Int, mut schema: Int) -> Bool:
    """The C interface version and the schema word a state blob says it was written with, read and not judged; False for
    bytes too short to say it (its load refuses them in its own words). Sixteen bytes, once per state of a program file."""
    if len(bytes) < _BLOB_SCHEMA_AT + 8:
        return False
    abi = 0
    schema = 0
    for b in range(8):  # small-loop(two words' bytes)
        abi |= Int(bytes[_BLOB_ABI_AT + b]) << (8 * b)
        schema |= Int(bytes[_BLOB_SCHEMA_AT + b]) << (8 * b)
    return True


@always_inline
def saved_part(call: MemberCall) -> Int:
    """The part a call's block names, -1 for any other block."""
    return call.block - MEMBER_BLOCK_SAVED if call.block >= MEMBER_BLOCK_SAVED else -1


def saved_part_refused(owner: String, part: Int, count: Int) -> Error:
    """The refusal of an EXPORT of a part the state does not have now (a caller may ask any block by its number; a save asks
    part 0 first, which gathers what the others need)."""
    return Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved " + owner + " state has " + String(count) + " parts now, not part " + String(part)
        + " (part 0 is asked first)")


def saved_row_i64(values: List[Int64]) -> MemberMatrix:
    """`values` as one row; empty: the empty block."""
    return _view[DType.int64](values, 1, len(values), MEMBER_I64)


def saved_row_u8(values: List[UInt8]) -> MemberMatrix:
    return _view[DType.uint8](values, 1, len(values), MEMBER_U8)


def saved_take_u8(x: MemberMatrix, owner: String, what: String) raises -> List[UInt8]:
    """One imported byte part, copied once."""
    return _take[DType.uint8](x, MEMBER_U8, -1, owner, what, "uint8")


def saved_row_u64(values: List[UInt64]) -> MemberMatrix:
    """64-bit words (a float64 pair's bits, a seed) as one MEMBER_I64 row of the same bits."""
    return _view[DType.uint64](values, 1, len(values), MEMBER_I64)


def saved_take_u64(x: MemberMatrix, owner: String, what: String, count: Int = -1) raises -> List[UInt64]:
    return _take[DType.uint64](x, MEMBER_I64, count, owner, what, "int64")


def saved_row_u32(values: List[UInt32]) -> MemberMatrix:
    """32-bit words (a table of a point sequence) as one MEMBER_I32 row of the same bits."""
    return _view[DType.uint32](values, 1, len(values), MEMBER_I32)


def saved_take_u32(x: MemberMatrix, owner: String, what: String, count: Int = -1) raises -> List[UInt32]:
    return _take[DType.uint32](x, MEMBER_I32, count, owner, what, "int32")


def saved_texts(texts: List[String]) -> List[UInt8]:
    """`texts` one after another, each with a NUL after it."""
    var bytes = List[UInt8]()
    for i in range(len(texts)):  # small-loop(the texts of one part: a plan, a few settings, the tensors' names)
        var view = texts[i].as_bytes()
        for k in range(len(view)):  # small-loop(one text's bytes)
            bytes.append(view[k])
        bytes.append(UInt8(0))
    return bytes^


def saved_take_texts(x: MemberMatrix, owner: String, what: String) raises -> List[String]:
    """The texts of `saved_texts`; bytes after the last NUL are refused in words."""
    var bytes = saved_take_u8(x, owner, what)
    var texts = List[String]()
    var one = List[UInt8]()
    for k in range(len(bytes)):  # small-loop(the part's bytes, once per load)
        if bytes[k] != 0:
            one.append(bytes[k])
            continue
        texts.append(String(from_utf8=Span(one)))
        one.clear()
    if len(one) > 0:
        raise saved_damaged(owner, what)
    return texts^


def saved_texts_count(bytes: List[UInt8]) -> Int:
    """How many NUL-ended texts `bytes` are; -1 when bytes follow the last NUL (a reader would run past them). One pass over
    a few short texts, once per text part of a load."""
    var found = 0
    for k in range(len(bytes)):  # small-loop(the part's bytes, once per load)
        found += 1 if bytes[k] == 0 else 0
    return found if len(bytes) == 0 or bytes[len(bytes) - 1] == 0 else -1


def saved_damaged(owner: String, what: String) -> Error:
    """THE ONE REFUSAL of saved parts that do not fit together."""
    return Error("ValueError: mojolearn: the saved " + owner + " does not hold together: " + what
        + " (a damaged or hostile file)")
