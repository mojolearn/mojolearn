# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE'S ONE RULE FOR TEXT (Andrew, 2026-12-14: "validate once at admission"): a text is checked as valid UTF-8
(Unicode table 3-7: no overlong form, no surrogate, nothing past U+10FFFF) ONCE, where it first enters the core, so
every text the core keeps, and therefore every text it answers, is valid and no answer is scanned again:

  a caller's name or setting text (capi `_c_text`, a TREE's TEXT node with its length, a block array's name)
        each maximal invalid subpart replaced by U+FFFD (`text_admitted`): a name or a setting the parameter reads
        as text, which no comparison of classes depends on
  a caller's TEXT labels (core/member_labels.mojo `_text_table`: fit, score, restore)
        refused in words naming the label (`text_utf8_first_invalid`): replacing would merge distinct labels
  a list of str given to SingleCellData.set (formats/single_cell_data.mojo `_text_list`)
        refused in words naming the slot and key; the same pass finds the values' end (`text_utf8_values_end`)
  a table's text cell (core/admission_table.mojo `_cells`)
        read as TABLE_CELL_BAD_TEXT, refused in that cell's words, as Python's str that cannot be encoded
  a model file's path and source tensor names (sequence/model_file_dispatch.mojo `_file_text`)
        refused in words (core/packed_rows.mojo `_text_here` reads the library's own compiled-in tables, which are
        valid by construction, and is not checked)
  a file kept whole as text, or whose every byte the reader parses (`text_of_file`: config.json, which the model
  keeps and answers; a rank table, whose every line is a number and hex digits)
        refused in words naming the file and the byte: one read of the file's bytes where the file enters
  a file of which the reader keeps only some texts and discards the rest (`text_of_file_replaced`: a tree model's
  JSON or text, of which the objective, the feature names and the class labels are kept; a control stream, whose
  comments may be in any encoding)
        never refused for a byte the reader discards: each maximal invalid subpart replaced by U+FFFD, as a caller's
        text is, so the text is valid; the texts kept from a file that held such a byte are then refused when one of
        them holds a replaced byte (xtrees/tree_import.mojo `_kept_texts_check`: a replacement could merge two
        labels), and a control stream's bytes outside a comment must be ASCII by the reader's own refusal
  a JSON document's strings and member names (core/native_json_value.mojo `_json_text`: a safetensors header, a
  tokenizer's JSON, a weights index)
        refused at the string's place in the document; a string of ASCII bytes is not read a second time
  a file's text elements answered as a TEXT field (formats/hdf5_data.mojo `h5_text_bytes`), a generation
  checkpoint's text (transformer/causal_lm_core.mojo `text`)
        refused in words naming the file and the element, or the field
  already checked by their own reader: ONNX strings (core/onnx_proto.mojo, strict or replaced), and every text made
  with the standard library's checking constructor `String(from_utf8=...)` (HDF5 and NetCDF names and attributes,
  the archive readers, the transport header)

A text the core creates (its words, a number's spelling, a name of its own) is valid by construction. A byte string
(MOJOLEARN_TREE_BYTES, a BYTES value) is bytes, never checked as text. Was: every TEXT field of every RESULT scanned at
`result_mint` on every call (predict with text labels rescanned them each time), every TEXT attribute read and every
get_param_tree text."""


@always_inline
def _utf8_step(src: Int, i: Int, n: Int) -> Int:
    """The byte length of the valid UTF-8 sequence starting at byte `i` of the `n` bytes at `src`, else minus the
    length of its maximal invalid subpart (at least 1)."""
    var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
    var b0 = Int(p[unsafe_offset=i])
    if b0 < 0x80:
        return 1
    var need = 0
    var lo = 0x80
    var hi = 0xBF
    if b0 >= 0xC2 and b0 <= 0xDF:
        need = 1
    elif b0 == 0xE0:
        need = 2
        lo = 0xA0
    elif (b0 >= 0xE1 and b0 <= 0xEC) or b0 == 0xEE or b0 == 0xEF:
        need = 2
    elif b0 == 0xED:
        need = 2
        hi = 0x9F
    elif b0 == 0xF0:
        need = 3
        lo = 0x90
    elif b0 >= 0xF1 and b0 <= 0xF3:
        need = 3
    elif b0 == 0xF4:
        need = 3
        hi = 0x8F
    else:
        return -1
    for k in range(1, need + 1):  # small-loop(the continuation bytes of one sequence: at most 3)
        if i + k >= n:
            return -k
        var b = Int(p[unsafe_offset=i + k])
        if b < (lo if k == 1 else 0x80) or b > (hi if k == 1 else 0xBF):
            return -k
    return need + 1


def text_utf8_first_invalid(src: Int, n: Int) -> Int:
    """The byte offset of the first byte of the `n` bytes at `src` that does not begin a valid UTF-8 sequence, -1 when
    they are all valid. One read of the bytes, nothing written. Once per text, where it enters the core."""
    var i = 0
    while i < n:  # small-loop(one text's bytes)
        var step = _utf8_step(src, i, n)
        if step < 0:
            return i
        i += step
    return -1


def text_utf8_values_end(src: Int, count: Int, limit: Int, mut bad: Int) -> Int:
    """THE TEXT ARRAY READ (audit lane w669a): `count` NUL-ended values at `src` (each value's UTF-8 then one NUL, back
    to back: a TEXT array as every adapter packs a list of str) found and checked as UTF-8 in ONE pass. Answers the
    byte count of the values (every NUL included), or -1 when the bytes end (at `limit`, >= 0 for a rank-2 [values,
    bytes] array; -1 unbounded) before `count` values. `bad` is the offset of the first byte that does not begin a
    valid UTF-8 sequence (the pass stops there and answers it), else -1. A NUL is never a continuation byte, so an
    unbounded read never passes the last value's NUL. Serial by nature: value k starts after value k - 1's NUL, and a
    rank-1 TEXT array carries no byte count. Was (lane w669): one pass to find the end, then a second to check it."""
    var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
    var bound = limit if limit >= 0 else Int.MAX
    var at = 0
    var seen = 0
    bad = -1
    while seen < count:  # small-loop(the values' bytes, one read)
        if at >= bound:
            return -1
        var b = Int(p[unsafe_offset=at])
        if b == 0:
            seen += 1
            at += 1
        elif b < 0x80:
            at += 1
        else:
            var step = _utf8_step(src, at, bound)
            if step < 0:
                bad = at
                return at
            at += step
    return at


def text_utf8_valid(mut data: List[UInt8]):
    """`data` made valid UTF-8: each maximal invalid subpart replaced by U+FFFD (EF BF BD), the replacement Python's
    errors="replace" and Rust's from_utf8_lossy make; a NUL is valid and kept. One read; a copy only when a byte is
    invalid."""
    var n = len(data)
    var src = Int(data.unsafe_ptr())
    var i = text_utf8_first_invalid(src, n)
    if i < 0:
        return
    var fixed = List[UInt8](capacity=n + 8)
    for k in range(i):  # small-loop(the valid prefix, copied once)
        fixed.append(data[k])
    while i < n:  # small-loop(the rest of the text's bytes)
        var step = _utf8_step(src, i, n)
        if step > 0:
            for k in range(step):  # small-loop(one sequence: at most 4 bytes)
                fixed.append(data[i + k])
            i += step
        else:
            fixed.append(UInt8(0xEF))
            fixed.append(UInt8(0xBF))
            fixed.append(UInt8(0xBD))
            i -= step
    _ = len(data)  # read through `src` above
    data = fixed^


def text_of_file(bytes: List[UInt8], path: String, what: String) raises -> String:
    """A file's bytes as the text the core keeps: checked as valid UTF-8 once, here, where the file enters, and refused
    in words naming the file (`path`), what it is (`what`: "the model file") and the first byte that is not text.
    One read of the bytes and one copy (the String); the refusal's words are built only on the refusal."""
    var n = len(bytes)
    var bad = text_utf8_first_invalid(Int(bytes.unsafe_ptr()), n)
    if bad >= 0:
        raise Error("ValueError: " + path + ": " + what + " is not valid UTF-8 text (its byte " + String(bad) + ")")
    var result = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)  # named again after the copy (AGENTS.md part 6)
    return result^


def text_of_file_replaced(var bytes: List[UInt8], mut first_bad: Int) -> String:
    """A file's bytes as text, for a reader that keeps only some of the file's texts: never refused here. `first_bad`
    becomes the offset, in the file, of its first byte that is not UTF-8 text, -1 when the file is valid (then the
    bytes are kept as they stand: one read and one copy, as `text_of_file`). Only a file that holds such a byte is
    read a second time, each maximal invalid subpart replaced by U+FFFD (`text_utf8_valid`); the reader then refuses
    the texts it keeps that hold a replaced byte (`text_holds_replacement`), once, after its parse."""
    first_bad = text_utf8_first_invalid(Int(bytes.unsafe_ptr()), len(bytes))
    if first_bad >= 0:
        text_utf8_valid(bytes)
    var result = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)  # named again after the copy (AGENTS.md part 6)
    return result^


def text_holds_replacement(text: String) -> Bool:
    """Whether `text` holds U+FFFD (the bytes EF BF BD). Asked only of the few texts kept from a file that
    `text_of_file_replaced` found a byte that is not text in; never asked for a valid file."""
    var view = text.as_bytes()
    var n = len(view)
    var i = 0
    while i + 2 < n:  # small-loop(one kept text's bytes)
        if view[i] == UInt8(0xEF) and view[i + 1] == UInt8(0xBF) and view[i + 2] == UInt8(0xBD):
            return True
        i += 1
    return False


def text_admitted(var bytes: List[UInt8]) -> String:
    """A caller's name or setting text as the core keeps it: `bytes` made valid UTF-8 (`text_utf8_valid`), then the
    String. Once per text, where it enters the core."""
    text_utf8_valid(bytes)
    var result = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)  # named again after the copy (AGENTS.md part 6)
    return result^
