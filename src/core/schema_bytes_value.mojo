# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A BYTES VALUE FROM HEX TEXTS (lane lm1b, 2026-12-07): the core's SCHEMA_VALUE_BYTES (core/member_schema_types.mojo;
contract A3.3: a list of byte strings that may hold the NUL byte, `texts` the items' raw bytes, `exact` their lengths,
`integer` the count) made from one lower- or upper-case hex text per item, as a light verify fixture writes a token list
in core/schema/*.json (`{"bytes": ["00", "7468"]}`) and tools/ops/gen_verify_table.py writes it into
core/verify_table.mojo (lane lm1b RESULT WIRING W-V1). The same decoding as capi/mojolearn_core_capi.mojo's
MOJOLEARN_VALUE_BYTES read (each item's bytes into a String, its length beside it).

Once per verify lane construction; never on a product path. Serial by nature (a few hundred short items).
"""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BYTES


def _nibble(c: Int) raises -> Int:
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 97 and c <= 102:
        return c - 87
    if c >= 65 and c <= 70:
        return c - 55
    raise Error("RuntimeError: mojolearn core: a BYTES fixture item holds a character that is no hex digit")


def schema_bytes_value_text(var text: String) -> SchemaValue:
    """The BYTES value of one item, the bytes of `text` (lane w863: a checkpoint file a verify test wrote, handed to
    the constructor that reads its bytes)."""
    var sizes: List[Int64] = [Int64(text.byte_length())]
    var texts = List[String](capacity=1)
    texts.append(text^)
    var value = SchemaValue(SCHEMA_VALUE_BYTES, Float64(1), Int64(1), String(""))
    value.texts = texts^
    value.exact = sizes^
    return value^


def schema_bytes_value_hex(items: List[String]) raises -> SchemaValue:
    """The BYTES value of `items` (each an even-length hex text: its bytes)."""
    var n = len(items)
    var texts = List[String](capacity=n)
    var sizes = List[Int64](capacity=n)
    for k in range(n):  # small-loop(the fixture's items, once per lane construction)
        var hex = items[k].as_bytes()
        if len(hex) % 2 != 0:
            raise Error("RuntimeError: mojolearn core: a BYTES fixture item has an odd number of hex digits")
        var raw = List[UInt8](capacity=max(len(hex) // 2, 1))
        for i in range(len(hex) // 2):  # small-loop(the bytes of one item)
            raw.append(UInt8(_nibble(Int(hex[2 * i])) * 16 + _nibble(Int(hex[2 * i + 1]))))
        sizes.append(Int64(len(raw)))
        texts.append(String(StringSlice(unsafe_from_utf8=Span(raw))))
        _ = len(raw)
    var value = SchemaValue(SCHEMA_VALUE_BYTES, Float64(n), Int64(n), String(""))
    value.texts = texts^
    value.exact = sizes^
    return value^
