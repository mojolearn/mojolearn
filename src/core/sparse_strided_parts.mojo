# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE DESCRIPTOR WHOSE PARTS ARE DESCRIBED (lane core12, 2026-12-10; last-py N2: was python_capi `_sparse_in`'s
refusal "a sparse matrix's data are float32, float64, int32 or int64 and its indices int32 or int64, contiguous").

A caller sets MOJOLEARN_SPARSE_STRIDED_PARTS 16 in a mojolearn_sparse's flags and gives each of its three parts (data,
indices, pointers: words 4, 6, 8) as the address of a RANK-1 `mojolearn_strided` descriptor (their dtype words 5, 7, 9
unread). The core admits each part ONCE (core/admission_array.mojo `admission_array`: by pointer when it is a dense
vector of a dtype the sparse reader takes, else converted once: data into the core's reals, indices and pointers into
int64) and hands every sparse reader an ordinary COUNTED descriptor (core/sparse_counts.mojo: the parts' lengths from
their extents, so a short part is refused in the old words before it is read) with the flag cleared. A data part of
NULL stays NULL (a pattern matrix). Every reader downstream is unchanged.

Callers: capi `_strided_in` (a member call's sparse X) and core/function_call.mojo `_strided_views` (a function's
sparse array). One load and one AND for a descriptor without the flag; nothing per stored entry beyond a conversion."""
from core.admission_array import admission_array, ADMIT_ACCEPT_CORE_REALS
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.sparse_counts import SPARSE_COUNTED, SPARSE_COUNT_WORD

#: capi/mojolearn_core.h MOJOLEARN_SPARSE_STRIDED_PARTS (the flag, in the descriptor's word 10)
comptime SPARSE_STRIDED_PARTS = 16

comptime _SP_I64P = MutPointer[Int64, MutUntrackedOrigin]


def sparse_parts_described(address: Int) -> Bool:
    """The sparse descriptor at `address` gives its parts as strided descriptors (one load, one AND)."""
    if address == 0:
        return False
    return (Int(_SP_I64P(unsafe_from_address=address)[unsafe_offset=10]) & SPARSE_STRIDED_PARTS) != 0


def sparse_strided_parts(address: Int, arg: String, mut held: List[List[UInt64]]) raises -> Int:
    """The address of the plain COUNTED descriptor (fifteen words, kept in `held` with any converted part) that the
    flagged descriptor at `address` describes (module note). The caller keeps `held` alive past every read of the
    answer. Once per such sparse argument per call."""
    var w = _SP_I64P(unsafe_from_address=address)
    var plain = List[UInt64](length=SPARSE_COUNT_WORD + 3, fill=UInt64(0))
    var o = _SP_I64P(unsafe_from_address=Int(plain.unsafe_ptr()))
    for k in range(4):  # small-loop(layout, rows, cols, nnz)
        o[unsafe_offset=k] = w[unsafe_offset=k]
    var counts = List[Int](length=3, fill=0)  # the parts' element counts: data, indices, pointers
    var suffix: List[String] = [".data", ".indices", ".indptr"]
    var index_accept = (1 << MEMBER_I32) | (1 << MEMBER_I64)
    for p in range(3):  # small-loop(the descriptor's three parts)
        var desc = Int(w[unsafe_offset=4 + 2 * p])
        if desc == 0:
            continue  # (a NULL part stays NULL: a pattern matrix's data; the readers refuse a NULL index part)
        var part = List[UInt64]()
        var a = admission_array(desc, ADMIT_ACCEPT_CORE_REALS if p == 0 else index_accept, 1 << 1, arg + suffix[p],
                                p != 0, False, part)
        o[unsafe_offset=4 + 2 * p] = Int64(a.address)
        o[unsafe_offset=5 + 2 * p] = Int64(a.dtype)
        counts[p] = a.rows
        if a.copied:
            held.append(part^)  # (the List's heap words do not move when the outer list grows)
    o[unsafe_offset=10] = Int64((Int(w[unsafe_offset=10]) & ~SPARSE_STRIDED_PARTS) | SPARSE_COUNTED)
    o[unsafe_offset=11] = w[unsafe_offset=11]
    o[unsafe_offset=SPARSE_COUNT_WORD] = Int64(counts[2])
    o[unsafe_offset=SPARSE_COUNT_WORD + 1] = Int64(counts[1])
    o[unsafe_offset=SPARSE_COUNT_WORD + 2] = Int64(counts[0])
    var at = Int(plain.unsafe_ptr())
    held.append(plain^)
    return at
