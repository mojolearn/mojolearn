# SPDX-License-Identifier: Apache-2.0
"""Typed helpers of the user-objects door (RUN): the refusal word format, index reads from an
admitted int32/int64 buffer and the float integrality test."""


def _refusal(kind: String, message: String) -> Error:
    # the door raises it as `kind` (TypeError, ValueError, IndexError, OverflowError)
    return Error("__refuse__" + kind + ":" + message)


def _index_at(address: Int, k: Int, width: Int) -> Int:
    if width == 4:
        return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[k])
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[k])


def uo_group_counts(codes_address: Int, n: Int, mut counts: List[Int]):
    """`group_rows`' first pass (moved unchanged from the door by lane typed-core-L1, wave 6 FW-MISC): the
    number of rows of each code over the caller's n int32 codes (each in [0, len(counts)))."""
    var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_address)
    for i in range(n):  # native data loop (not a driver loop): counts over the caller's int32 code store
        counts[Int(cp[i])] += 1


def uo_group_scatter(codes_address: Int, n: Int, ptrs: List[Int], mut at: List[Int]):
    """`group_rows`' second pass (moved unchanged from the door): row i written, as an int64 word, at the next
    slot of its code's store (`ptrs[c]`, sized by `uo_group_counts`), rows increasing within each code."""
    var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_address)
    for i in range(n):  # native data loop (not a driver loop): row scatter over the caller's int32 code store
        var c = Int(cp[i])
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ptrs[c])[at[c]] = Int64(i)
        at[c] += 1


def _float_is_integer(x: Float64) -> Bool:
    # math.isfinite(x) and x.is_integer()
    if not (x - x == 0.0):
        return False
    if x >= 9007199254740992.0 or x <= -9007199254740992.0:
        return True  # every float this large is an integer
    return Float64(Int(x)) == x
