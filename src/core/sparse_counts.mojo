# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    if (Int(w[unsafe_offset=10]) & SPARSE_COUNTED) == 0:
        return
    var layout = Int(w[unsafe_offset=0])
    var nnz = Int(w[unsafe_offset=3])
    var data = Int(w[unsafe_offset=4])
    var indices = Int(w[unsafe_offset=6])
    var pointers = Int(w[unsafe_offset=8])
    var pointer_count = Int(w[unsafe_offset=SPARSE_COUNT_WORD])
    var index_count = Int(w[unsafe_offset=SPARSE_COUNT_WORD + 1])
    var data_count = Int(w[unsafe_offset=SPARSE_COUNT_WORD + 2])
    # The words name the counts given and the counts needed (the adapters that checked these lengths themselves said
    # them: R "the p slot does not hold <n> pointers", Go "a <r> x <c> CSR has <p> row pointers, <i> indices and <d>
    # values"), so the user loses nothing now that the core alone refuses. The words are built only on a refusal
    # (nothing per accepted call).
    if layout == 3:
        if ((pointers != 0 and pointer_count < nnz) or (indices != 0 and index_count < nnz)
                or (data != 0 and data_count < nnz)):
            var coo = String("ValueError: ") + est + ": the COO row, col and data must hold nnz entries (nnz "
            coo += String(nnz) + "; " + String(pointer_count) + " rows, " + String(index_count) + " cols"
            if data != 0:
                coo += ", " + String(data_count) + " values"
            raise Error(coo + " given)")
        _same_counts(pointers != 0 and indices != 0, pointer_count, index_count, est, "COO", "rows", "cols")
        _same_counts(indices != 0 and data != 0, index_count, data_count, est, "COO", "cols", "values")
        return
    var major = Int(w[unsafe_offset=1]) if layout == 1 else Int(w[unsafe_offset=2])
    if pointers != 0 and pointer_count != major + 1:
        var noun = String("CSR") if layout == 1 else String("CSC")
        var axis = String(" rows") if layout == 1 else String(" columns")
        raise Error("ValueError: sparse pointer count differs from its shape: " + est + "'s " + noun + " of "
            + String(major) + axis + " needs " + String(major + 1) + " pointers, " + String(pointer_count)
            + " given")
    if (indices != 0 and index_count < nnz) or (data != 0 and data_count < nnz):
        var noun = String("CSR") if layout == 1 else String("CSC")
        var words = String("ValueError: ") + est + ": the " + noun + " indices and data must hold indptr[-1] entries ("
        words += String(nnz) + "; " + String(index_count) + " indices"
        if data != 0:
            words += ", " + String(data_count) + " values"
        raise Error(words + " given)")
    _same_counts(indices != 0 and data != 0, index_count, data_count, est,
                 String("CSR") if layout == 1 else String("CSC"), "indices", "values")


def _same_counts(both: Bool, first: Int, second: Int, est: String, noun: String, first_name: String,
                 second_name: String) raises:
    """Refuse two lent parts of one sparse matrix whose counts differ: each stored entry is one word of each (SciPy's
    check_format "indices and data should have the same size", the Matrix package's validity of the i and x slots;
    the Go and Rust adapters refused a values slice longer than its indices before this check moved here). One
    compare when both are lent; the words are built only on a refusal."""
    if both and first != second:
        raise Error("ValueError: " + est + ": the " + noun + " " + first_name + " and " + second_name
            + " hold one word per stored entry (" + String(first) + " " + first_name + ", " + String(second) + " "
            + second_name + " given)")
