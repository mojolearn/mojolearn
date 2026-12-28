# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FUNCTION REQUEST'S WORDS (lane w520-s3a, 2026-12-20; moved out of core/fn_entry_kit.mojo unchanged): the two
readers every typed function entry uses on its packed int words, in a leaf that imports nothing of the library, so an
entry that needs only these (decomposition/forms_entry.mojo, x_cluster/cluster_fn_entry.mojo) does not compile the
kit's admission and cast closure into its unit.

  fn_given      a param's absent-value flag (the schema's `none_flag_word`: audit-p3-f3b SN5): True when the caller gave
                a value, False for None. Never an in-band sentinel.
  fn_word_int   an int word a union form wrote (both forms the reader may write: the plain integer, or a float64's bits;
                audit-p3-f3b `_word_int`)

CARE: one compare (and at most one bit cast) per word read; nothing allocated. State: none.
"""
from std.memory import bitcast

comptime FnWordPtr = MutPointer[Int, MutUntrackedOrigin]


@always_inline
def fn_given(q: FnWordPtr, flag_slot: Int) -> Bool:
    """A param's absent-value flag (the schema's `none_flag_word`, audit-p3-f3b SN5: the reader writes 1.0 when a
    value was given and 0.0 for None): nonzero for the float 1.0's bits and for an Int64 1 alike."""
    return q[unsafe_offset=flag_slot] != 0


@always_inline
def fn_word_int(q: FnWordPtr, slot: Int) -> Int:
    """An int word a union form wrote. The schema reader writes a form's word as the plain float64 of its value today
    and as the bits of its Int64 after F1's S4: an Int64 of magnitude below 2**52 is the integer itself (no normal
    float64's bits are; 0.0 is 0 either way), anything else is a float64's bits (audit-p3-f3b `_word_int`)."""
    var raw = q[unsafe_offset=slot]
    if raw > -4503599627370496 and raw < 4503599627370496:
        return raw
    return Int(bitcast[DType.float64](Int64(raw)))
