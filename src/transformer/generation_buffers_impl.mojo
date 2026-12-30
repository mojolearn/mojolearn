# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The token id conversion of a generation call (transformer/causal_lm_core.mojo).

`generation_ids_into` is one pass over the ids of one call (B x L token ids; it refuses at the first invalid id, by
flat index, before anything runs on them). It is not split across cores: the ids of a forward or a step are a few
thousand words, less than the cost of starting workers, and the first-invalid-index refusal is defined by the order.
"""

def generation_ids_into(
    addr: Int, item: Int, signed: Bool, b: Int, l: Int, column_major: Bool, vocab: Int,
    dst: MutPointer[Int32, MutUntrackedOrigin],
) raises:
    """Native little-endian integer ids (`item` bytes each, C order in the buffer) to int32,
    refusing any id outside [0, vocab) before conversion."""
    var bytes = Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=addr)
    for i in range(b * l):
        var source = (i // l) + (i % l) * b if column_major else i
        var raw = UInt64(0)
        for k in range(item):
            raw |= UInt64(bytes[unsafe_offset=source * item + k]) << UInt64(8 * k)
        var negative = signed and ((raw >> UInt64(8 * item - 1)) & UInt64(1)) == UInt64(1)
        if negative or raw >= UInt64(vocab):
            raise Error("generation: ids must be in [0, " + String(vocab) + "); invalid id at flat index " + String(i))
        dst[unsafe_offset=i] = Int32(Int(raw))
