# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A text's code points from its UTF-8 bytes, as Python's str counts them. The one decode of the digest's str leaves
(core/runtime_digest_value.mojo, which imports it back under the name it had) and of a fit's TEXT classes said as numbers
(core/member_label_texts.mojo). A leaf: imports nothing, no state."""


def utf8_points_at(address: Int, n: Int) -> List[UInt32]:
    """The str's code points from its `n` UTF-8 bytes at `address` ('surrogatepass' sequences decode to their
    surrogate, as Python's str holds them). The adapter's bytes come from a str, so they are well formed. THE ONE
    DECODE of the structure walk's str leaves (`_code_points`) and of a TEXT array's values (`runtime_digest_texts`,
    read in place: audit lane w669a, was a copy of each value's bytes first)."""
    var raw = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var out = List[UInt32](capacity=n)
    var i = 0
    while i < n:  # small-loop(the bytes of one text)
        var c = Int(raw[unsafe_offset=i])
        if c < 0x80:
            out.append(UInt32(c))
            i += 1
            continue
        var extra = 1 if c < 0xE0 else (2 if c < 0xF0 else 3)
        var point = c & (0x1F if extra == 1 else (0x0F if extra == 2 else 0x07))
        for k in range(extra):  # small-loop(the continuation bytes of one code point)
            if i + 1 + k < n:
                point = (point << 6) | (Int(raw[unsafe_offset=i + 1 + k]) & 0x3F)
        out.append(UInt32(point))
        i += 1 + extra
    return out^
