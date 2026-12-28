# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TEXT FUNCTIONS' ENTRY (lane w550-a17, 2026-12-20): table `mojolearn.feature_extraction.text.v1`, the public
functions `feature_extraction.text.strip_accents_unicode`, `strip_accents_ascii`, `strip_tags` and
`utils.murmurhash3_32` (core/schema/functions/feature_extraction_text.json, utils_murmurhash.json), over the bodies the
vectorizers use (tokenizer/text_features.mojo, core/murmur3.mojo): one body each.

  op 0 strip_accents_unicode   addresses [0] the text's UTF-8 bytes, [1] the output; ints [0] the text's byte count,
  op 1 strip_accents_ascii     [1] the output's capacity. The answer is ONE JSON string (the result text, ASCII with
  op 2 strip_tags              \\u escapes: core/native_json_value.mojo `json_escape_into`); the result word its bytes
  op 3 murmurhash3_32          addresses [0] a text key's bytes (0 for an int key), [1] the output (one int64); ints
                               [0] the key's byte count (-1: an int key), [1] the int key, [2] seed, [3] positive (0/1)
  op 4 column_selection        the names a compose.make_column_selector picks (lane w818): tokenizer/column_selector.mojo
                               states its request; the result word is the RESULT it mints

Host code (strings and one integer hash): the same entry on every column and mode. No state. Once per call; the
bodies' own loops only.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_ran import function_ran_on_cpu
from core.native_json_value import json_escape_into
from core.fn_entry_kit import FnIntPtr
from core.murmur3 import murmur3_x86_32, murmur3_int32, murmur3_signed
from tokenizer.column_selector import COLUMN_SELECTOR_ADDRESSES, COLUMN_SELECTOR_INTS, column_selection  # lane w818
from tokenizer.impl.unicode_steps import StepTables
from tokenizer.text_features import text_strip_accents_unicode, text_strip_accents_ascii, text_strip_tags

comptime TEXTFEAT_FN_ABI = "mojolearn.feature_extraction.text.v1"
comptime TEXTFEAT_FN_OPERATION_COUNT = 5
comptime TEXTFEAT_OP_COLUMNS = 4
comptime TEXTFEAT_OP_STRIP_UNICODE = 0
comptime TEXTFEAT_OP_STRIP_ASCII = 1
comptime TEXTFEAT_OP_STRIP_TAGS = 2
comptime TEXTFEAT_OP_MURMUR = 3
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _strings(operation: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Int:
    if na != 2 or np != 2 or aa == 0 or pp == 0:
        raise Error("RuntimeError: text function entry ABI: invalid request spans")
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var p = _I64P(unsafe_from_address=pp)
    var count = Int(p[unsafe_offset=0])
    var capacity = Int(p[unsafe_offset=1])
    if count < 0 or (count > 0 and a[unsafe_offset=0] == 0) or a[unsafe_offset=1] == 0 or capacity < 0:
        raise Error("RuntimeError: text function entry ABI: invalid text or output")
    var src = Span(unsafe_ptr=_U8P(unsafe_from_address=a[unsafe_offset=0]), length=count)
    var out: List[UInt8]
    if operation == TEXTFEAT_OP_STRIP_TAGS:
        out = text_strip_tags(src)
    else:
        var tables = StepTables()
        if operation == TEXTFEAT_OP_STRIP_UNICODE:
            out = text_strip_accents_unicode(tables, src)
        else:
            out = text_strip_accents_ascii(tables, src)
    var json = List[UInt8]()
    json_escape_into(json, String(StringSlice(unsafe_from_utf8=Span(out))))
    if len(json) > capacity:
        raise Error("ValueError: mojolearn core: the result text has " + String(len(json)) + " bytes, more than the "
            + "output bound " + String(capacity))
    var dst = _U8P(unsafe_from_address=a[unsafe_offset=1])
    for i in range(len(json)):  # small-loop(the answer's bytes, once per call)
        dst[unsafe_offset=i] = json[i]
    return len(json)


def _murmur(aa: Int, na: Int, pp: Int, np: Int) raises -> Int:
    """scikit-learn's `murmurhash3_32(key, seed=0, positive=False)` of an int key (its int32 bytes: a value outside
    int32 refused, as Cython's conversion refuses it) or a str / bytes key (its UTF-8 bytes)."""
    if na != 2 or np != 4 or aa == 0 or pp == 0:
        raise Error("RuntimeError: murmurhash3_32 entry ABI: invalid request spans")
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var p = _I64P(unsafe_from_address=pp)
    var length = Int(p[unsafe_offset=0])
    var seed = Int(p[unsafe_offset=2])
    if seed < 0 or seed > 4294967295:
        raise Error("OverflowError: can't convert negative value to unsigned int" if seed < 0 else
                    "OverflowError: value too large to convert to unsigned int")
    var h: UInt32
    if length < 0:
        var key = Int(p[unsafe_offset=1])
        if key < -2147483648 or key > 2147483647:
            raise Error("OverflowError: value too large to convert to int32_t")
        h = murmur3_int32(Int32(key), UInt32(seed))
    else:
        if length > 0 and a[unsafe_offset=0] == 0:
            raise Error("RuntimeError: murmurhash3_32 entry ABI: a text key without its bytes")
        h = murmur3_x86_32(a[unsafe_offset=0], length, UInt32(seed))
    var out = _I64P(unsafe_from_address=a[unsafe_offset=1])
    out[unsafe_offset=0] = Int64(Int(h)) if p[unsafe_offset=3] != 0 else Int64(murmur3_signed(h))
    return 1


def textfeat_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The text functions' entry (TEXTFEAT_FN_ABI; module note). The result word: the answer's element count."""
    try:
        var n: Int
        if operation >= TEXTFEAT_OP_STRIP_UNICODE and operation <= TEXTFEAT_OP_STRIP_TAGS:
            n = _strings(operation, aa, na, pp, np)
        elif operation == TEXTFEAT_OP_MURMUR:
            n = function_ran_on_cpu(_murmur(aa, na, pp, np))  # (lane w930: a hash of host bytes: core/host_ran.mojo)
        elif operation == TEXTFEAT_OP_COLUMNS:
            if na != COLUMN_SELECTOR_ADDRESSES or np != COLUMN_SELECTOR_INTS or aa == 0 or pp == 0:
                raise Error("RuntimeError: make_column_selector entry ABI: invalid request spans")
            n = column_selection(FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp))
        else:
            raise Error("RuntimeError: text function entry: unknown operation " + String(operation))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = n
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
