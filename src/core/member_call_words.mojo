# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""How a member file reads a call's option words (the method's keywords, packed by its schema: MEMBER_FIT_OPTIONS on a
call that is not a fit) and its query (MEMBER_FAMILY_QUERY). One body for the member files that each held it (lane w1078,
2026-12-28); once a call, no state."""
from core.abi.abi_core import MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, MemberCall


@always_inline
def member_option_count(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Int:
    """The number of this call's option words, 0 when it carries none (every keyword at its default)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= 0:
        return 0
    return call[].param_count


@always_inline
def member_option_span(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Tuple[Int, Int]:
    """(address, count) of this call's option words, or (0, 0)."""
    var count = member_option_count(call)
    if count == 0:
        return (0, 0)
    return (call[].params, count)


@always_inline
def member_word(address: Int, count: Int, k: Int, default: Float64) -> Float64:
    """Word k of the `count` float64 words at `address`, else `default`."""
    if k < 0 or k >= count:
        return default
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=k]


@always_inline
def member_word_pair(address: Int, count: Int, k: Int) -> UInt64:
    """A split32 pair (low 32 bits at word k, high at k + 1) as its 64-bit word; a word not given is 0."""
    var low = UInt64(Int(member_word(address, count, k, 0.0))) & UInt64(0xFFFFFFFF)
    var high = UInt64(Int(member_word(address, count, k + 1, 0.0))) & UInt64(0xFFFFFFFF)
    return (high << 32) | low


@always_inline
def member_option(call: MutPointer[MemberCall, MutUntrackedOrigin], k: Int, default: Float64) -> Float64:
    """Option word k (k >= 0) of this call, else `default` (no keyword was given)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or k >= call[].param_count:
        return default
    return member_option_at(call, k)


@always_inline
def member_option_at(call: MutPointer[MemberCall, MutUntrackedOrigin], k: Int) -> Float64:
    """Option word k of a call the caller has counted (`member_option_count` > k): one read, what a loop over the words of
    an array option calls."""
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=k]


@always_inline
def member_option_int(call: MutPointer[MemberCall, MutUntrackedOrigin], k: Int, default: Int) -> Int:
    """Option word k as Python's int (the schema truncated it), else `default`."""
    if member_option_count(call) <= k:
        return default
    return Int(member_option_at(call, k))


@always_inline
def member_query(call: MutPointer[MemberCall, MutUntrackedOrigin], absent: Int = 0) -> Int:
    """The query of this call (MEMBER_FAMILY_QUERY: `call.block`), else `absent`."""
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        return absent
    return call[].block
