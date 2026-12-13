# SPDX-License-Identifier: Apache-2.0
"""THE SPARSE DESCRIPTOR'S ARRAY COUNTS (lane old-python-core r2 F11; capi/mojolearn_core.h MOJOLEARN_SPARSE_COUNTED).
A caller that knows the lengths of the arrays it lends (an adapter over a language whose arrays carry their length:
Python, R, Julia) sets MOJOLEARN_SPARSE_COUNTED 8 in the descriptor's flags and appends three int64 words after the
twelve: the element counts of `pointers`, `indices` and `data`. The core then refuses a part shorter than the
descriptor's shape and nnz say, in the old Python CSR admission's words (origin/main bindings/decomp_csr_unpack.mojo
:109-110 "sparse pointer count differs from its shape", :124-125 "<est>: the CSR indices and data must hold indptr[-1]
entries"), before any word past their end is read. A descriptor without the flag is read as before (twelve words, the
lengths the caller's contract). One read of three words per sparse argument, once per public call; nothing per entry.
Every reader of a caller's descriptor calls it: core/sparse_admit.mojo `_desc_read`, core/member_csr_input.mojo
`member_csr_admit`, core/hierarchy_connectivity_plan.mojo `connectivity_descriptor`."""

#: The flag (MOJOLEARN_SPARSE_COUNTED; core/member_csr_input.mojo MEMBER_SPARSE_COUNTED restates it).
comptime SPARSE_COUNTED = 8
#: The word of the pointers' count; the indices' and the data's follow it.
comptime SPARSE_COUNT_WORD = 12

comptime _SC_I64P = MutPointer[Int64, MutUntrackedOrigin]


def sparse_counts_check(address: Int, est: String) raises:
    """Refuse a counted descriptor (flags & SPARSE_COUNTED) whose lent arrays are shorter than its shape and nnz say:
    CSR / CSC `pointers` must hold major + 1 words exactly, `indices` and `data` (when lent) at least nnz; COO's row,
    column and data arrays at least nnz. Nothing for a descriptor without the flag (one load and one AND)."""
    var w = _SC_I64P(unsafe_from_address=address)
    if (Int(w[10]) & SPARSE_COUNTED) == 0:
        return
    var layout = Int(w[0])
    var nnz = Int(w[3])
    var data = Int(w[4])
    var indices = Int(w[6])
    var pointers = Int(w[8])
    var pointer_count = Int(w[SPARSE_COUNT_WORD])
    var index_count = Int(w[SPARSE_COUNT_WORD + 1])
    var data_count = Int(w[SPARSE_COUNT_WORD + 2])
    if layout == 3:
        if ((pointers != 0 and pointer_count < nnz) or (indices != 0 and index_count < nnz)
                or (data != 0 and data_count < nnz)):
            raise Error("ValueError: " + est + ": the COO row, col and data must hold nnz entries")
        return
    var major = Int(w[1]) if layout == 1 else Int(w[2])
    if pointers != 0 and pointer_count != major + 1:
        raise Error("ValueError: sparse pointer count differs from its shape")
    if (indices != 0 and index_count < nnz) or (data != 0 and data_count < nnz):
        var noun = String("CSR") if layout == 1 else String("CSC")
        raise Error("ValueError: " + est + ": the " + noun + " indices and data must hold indptr[-1] entries")
