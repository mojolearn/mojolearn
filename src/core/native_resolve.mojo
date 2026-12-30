# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A native entry's code address as one machine word (lane typed-core-L8, wave 3). ensemble/meta_admit.mojo compares two
members' entries by it."""
from core.native_descriptor_abi import NativeDescriptorCall


def native_resolve_word(call: NativeDescriptorCall) -> Int:
    """The thin C pointer of `call` as one machine word."""
    var word = Pointer(to=call).unsafe_bitcast[Int]()[unsafe_offset=0]
    _ = call
    return word
