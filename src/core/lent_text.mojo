# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A lent text as a String, and the order of two names: what the function entries read of a request's texts, once a
call. A leaf, no state."""
from core.native_string import unsafe_string_from_utf8_cstr


def lent_text(address: Int, length: Int) -> String:
    """A lent TEXT's bytes as a String (copied once; the caller's bytes are not NUL-ended)."""
    var bytes = List[UInt8](length=length + 1, fill=0)
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(length):  # small-loop(the bytes of one argument, once per call)
        bytes[i] = src[unsafe_offset=i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def text_before(a: String, b: String) -> Bool:
    """`a` sorts before `b` as Python sorts str keys (code point order = UTF-8 byte order)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    var n = min(len(x), len(y))
    for i in range(n):  # small-loop(the bytes of two names)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)
