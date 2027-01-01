# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CSR X OF A MEMBER CALL (lane M-MANI, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.6 "sparse X" and
9.6 "sparse X: M-MANI with R1 and W1"; THE C FORM of docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1, audit lane
audit-p3-m-mani: the lane's own seven-word form with dtype 8 is replaced by the design's descriptor, so lanes SP1 / SP2
build on this form and redo nothing): the admission of a sparse X a caller with no Python hands the core, and the ONE
form a member reads it in. Python-free; the Python package's own CSR admission (bindings/umap_graph_input_unpack.mojo
`umap_graph_input`: scipy's csr_matrix / csr_array, or an (indptr, indices, data) tuple) admits the same three vectors
to the same three types, so the member body sees the same words from both.

THE C FORM (docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1; the header struct and constants are W1's file: SHARED NEED 1 of
~/mojolearn-evidence/briefs-20261206/audit-p3-m-mani-RESULT.md): `x_dtype` carries MOJOLEARN_LAYOUT_SPARSE (1024,
`MEMBER_LAYOUT_SPARSE` below); `x` is the address of one borrowed `mojolearn_sparse`, TWELVE int64 words [layout
(MOJOLEARN_SPARSE_CSR 1, _CSC 2, _COO 3), rows, cols, nnz, data address, data dtype (MOJOLEARN_DTYPE_F32 / _F64 /
_I32 / _I64), indices address, index dtype (_I32 / _I64), pointers address, pointer dtype (_I32 / _I64), flags
(MOJOLEARN_SPARSE_ONE_BASED 1, MOJOLEARN_SPARSE_CANONICAL 2), reserved 0]; the call's `rows` x `cols` repeat the
descriptor's shape (a mismatch is refused in words). Every array is borrowed for the call, as every other input.

THE PATH: the C library hands the view on as the caller gave it (capi/mojolearn_core_capi.mojo `_view`); the host door
passes a view whose dtype word carries MEMBER_LAYOUT_SPARSE through to the member unchanged (core/member_host_door.mojo
`member_host_cast`: SHARED NEED 2 of the audit RESULT, one bit test; without it the bit is masked off and the view is
read as float32 rows: the two shared needs land together). A member that takes a CSR X ADMITS it itself with
`member_csr_admit` and holds the returned `MemberCsr` through its kernels' calls (AGENTS.md part 6, "Mojo frees a
local at its last named use"); every other member refuses the dtype in its own words, as it refuses any dtype it does
not take. A member that takes it says so in its module docstring (core/manifold_member.mojo: UMAP's
metric='precomputed', `_fit_csr`). Lane sparse (2026-12-07): the core's one sparse admission (core/sparse_admit.mojo)
converts a CSC or COO X here (`_member_csr_converted`: grouped by row, repeated entries summed, structure checked
once), so the member reads the same `MemberCsr` words whatever layout the caller gave; a CSR caller's path is
unchanged. The host door (core/member_host_door.mojo, the method's C60 sparse rule) passes the descriptor to such a
member under the rule "kernel" with the form "descriptor".

THE ADMISSION (`member_csr_admit`), in the Python unpack's order (`admit_typed` of the offsets, the columns, the
values; then the member's square and row-count tests in its own words; then `member_csr_offsets_check`): the
descriptor read and refused in words (a CSC or COO layout converted first, above; a dtype outside the lists; a NULL array with stored entries; a shape differing from the call's); then
the three vectors in the three member types, BORROWED when the caller's already are (zero-based int64 offsets, int32
columns, float32 values: no copy), else converted once (int32 offsets widened, one-based ones shifted; int64 columns
narrowed, a column outside int32 refused in the unpack's `admit_typed` words, one-based ones shifted; float64 or
integer values cast by the Python door's float32 cast, `admitted_cast_f32`, which refuses a finite float64 outside
float32's range). Every row's own contents (offsets in order, columns in range, values) are checked by the member's
kernels, as on the Python path (the unpack's docstring: "every row is checked by the kernels"); the design's core
structure scan (C_LIBRARY_SPARSE_INPUT.md 2.2 step 2) is SP1's and runs before this when it lands.

COST: only a caller that hands a sparse X pays anything; a dense fit of a member that takes one pays one bit test
(`member_csr_given`). The conversions are split over the host's cores (`host_parallelize`); the offsets' two reads
are O(1). Once per public call.
"""
from core.abi.abi_core import MemberMatrix, MEMBER_HOME_HOST
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.sparse_admit import (
    sparse_desc_read, sparse_admit_csr32, sparse_data_item, sparse_data_kind, SPARSE_DATA_WORDS,
)
from core.sparse_counts import sparse_counts_check

#: The dtype-word bit of a sparse X (the C library's MOJOLEARN_LAYOUT_SPARSE, C_LIBRARY_SPARSE_INPUT.md 2.1: the free
#: bit 1024 beside MOJOLEARN_LAYOUT_COLUMN_MAJOR 256 and the array block's ARRAY_INOUT 512).
comptime MEMBER_LAYOUT_SPARSE = 1024
#: The descriptor's layouts and flags (C_LIBRARY_SPARSE_INPUT.md 2.1).
comptime MEMBER_SPARSE_CSR = 1
comptime MEMBER_SPARSE_CSC = 2
comptime MEMBER_SPARSE_COO = 3
comptime MEMBER_SPARSE_ONE_BASED = 1
comptime MEMBER_SPARSE_CANONICAL = 2
comptime MEMBER_SPARSE_DENSIFY = 4  # core/sparse_admit.mojo SPARSE_DENSIFY (lane core-admission)
#: the caller appends its arrays' counts after the twelve words (core/sparse_counts.mojo SPARSE_COUNTED; lane
#: old-python-core r2 F11)
comptime MEMBER_SPARSE_COUNTED = 8
comptime MEMBER_SPARSE_STRIDED_PARTS = 16  # core/sparse_strided_parts.mojo SPARSE_STRIDED_PARTS (lane core12): the parts may be strided descriptors
#: a flag of mojolearn_sparse_write, never of a descriptor (core/sparse_write.mojo, lane w712): zero values left out
comptime MEMBER_SPARSE_WRITE_NONZERO = 1
#: The descriptor's twelve int64 words and the admitted form's four Int words (`MemberCsr.words`: indptr int64,
#: indices int32, data float32 addresses, nnz).
comptime MEMBER_SPARSE_WORDS = 12
comptime MEMBER_CSR_WORDS = 4
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _INTP = MutPointer[Int, MutUntrackedOrigin]
comptime _I32_MAX = 2147483647
comptime _I32_MIN = -2147483648


struct MemberCsr(Movable):
    """An admitted CSR X: its shape and nnz, the converted vectors it holds (empty: the caller's are borrowed) and
    the four words a kernel reads (`words`: indptr int64, indices int32, data float32 addresses, nnz). Held by the
    admitting member through its kernels' calls."""

    var rows: Int
    var cols: Int
    var nnz: Int
    var indptr: List[Int64]
    var indices: List[Int32]
    var data: List[Float32]
    var words: List[Int]

    def __init__(out self):
        self.rows = 0
        self.cols = 0
        self.nnz = 0
        self.indptr = List[Int64]()
        self.indices = List[Int32]()
        self.data = List[Float32]()
        self.words = List[Int](length=MEMBER_CSR_WORDS, fill=0)


def member_csr_given(view: MemberMatrix) -> Bool:
    """`view` is a sparse X (its dtype word carries MEMBER_LAYOUT_SPARSE). One bit test."""
    return (view.dtype & MEMBER_LAYOUT_SPARSE) != 0


def member_csr_noun(est: String) -> String:
    """The noun the refusals give the CSR X: UMAP's Python unpack calls it "graph" (bindings/
    umap_graph_input_unpack.mojo), so a UMAP caller reads the Python words; any later member names "X"."""
    if est == "UMAP":
        return String("graph")
    return String("X")


def _offsets_into(src: Int, wide: Bool, count: Int, shift: Int, mut dst: List[Int64]):
    """`count` offsets (int64 when `wide`, else int32) less `shift` (1: one-based) into int64 `dst` (exact), split
    over the host's cores."""
    dst = List[Int64](unsafe_uninit_length=max(count, 1))
    if count <= 0:
        return
    var out_at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def _task(c: Int) {imm src, imm wide, imm shift, imm out_at, imm count, imm chunk}:
        var d = _I64P(unsafe_from_address=out_at)
        var lo = c * chunk
        var hi = min(lo + chunk, count)
        if wide:
            var s = _I64P(unsafe_from_address=src)
            for i in range(lo, hi):  # native input marshaling: this task's offsets
                d[unsafe_offset=i] = s[unsafe_offset=i] - Int64(shift)
        else:
            var s = _I32P(unsafe_from_address=src)
            for i in range(lo, hi):  # native input marshaling: this task's offsets
                d[unsafe_offset=i] = Int64(s[unsafe_offset=i]) - Int64(shift)

    host_parallelize(_task, tasks)


def _columns_into(src: Int, wide: Bool, count: Int, shift: Int, mut dst: List[Int32]) -> Bool:
    """`count` columns (int64 when `wide`, else int32) less `shift` into int32 `dst`, split over the host's cores;
    False when one lies outside int32 (the caller refuses it in words, as the Python unpack's `admit_typed` does)."""
    dst = List[Int32](unsafe_uninit_length=max(count, 1))
    if count <= 0:
        return True
    var out_at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var flags = List[Int](length=max(tasks, 1), fill=0)
    var flag_at = Int(flags.unsafe_ptr())

    def _task(c: Int) {imm src, imm wide, imm shift, imm out_at, imm count, imm chunk, imm flag_at}:
        var d = _I32P(unsafe_from_address=out_at)
        var f = _INTP(unsafe_from_address=flag_at)
        var lo = c * chunk
        var hi = min(lo + chunk, count)
        for i in range(lo, hi):  # native input marshaling: this task's columns
            var v = (Int(_I64P(unsafe_from_address=src)[unsafe_offset=i]) if wide else Int(_I32P(unsafe_from_address=src)[unsafe_offset=i])) - shift
            if v > _I32_MAX or v < _I32_MIN:
                f[unsafe_offset=c] = 1
                d[unsafe_offset=i] = Int32(0)
            else:
                d[unsafe_offset=i] = Int32(v)

    host_parallelize(_task, tasks)
    var ok = True
    for c in range(tasks):  # small-loop(the tasks' flags)
        if flags[c] != 0:
            ok = False
    _ = len(flags)  # written through flag_at above
    return ok


def member_csr_admit(view: MemberMatrix, est: String, pattern: Bool = False, read_values: Bool = True) raises -> MemberCsr:
    """The C form of `view` (module docstring) admitted into a `MemberCsr`: the descriptor's layout, flags, shape and
    dtypes refused in words, the three vectors borrowed or converted once. The offsets' first and last words are
    `member_csr_offsets_check`'s, after the member's own shape tests (the Python unpack's order). Once per public
    call.
    `pattern` (audit-p3-n-graph): a NULL data array is the design's pattern form (every stored entry weight 1), taken
    as the member's unweighted graph (words[2] 0): PageRank, Louvain and Leiden read Python's (indptr, indices, n)
    tuple so (bindings/neighbors_graph_native_door.mojo `_csr_lists`, vals None). `read_values` False: the member
    never reads the values (PAGA, PhenoGraph: the door's `_csr_of(A)` admits no data), so they are neither required,
    checked nor cast (words[2] 0). UMAP keeps both defaults (a distance graph needs its values)."""
    if view.data == 0 or view.home != MEMBER_HOME_HOST:
        raise Error("TypeError: mojolearn core C API: a sparse X is one host mojolearn_sparse descriptor (twelve int64 "
            + "words: layout, rows, cols, nnz, data, its dtype, indices, its dtype, pointers, their dtype, flags, 0)")
    var noun = member_csr_noun(est)
    var w = _I64P(unsafe_from_address=view.data)
    var layout = Int(w[unsafe_offset=0])
    if layout == MEMBER_SPARSE_CSC or layout == MEMBER_SPARSE_COO:
        # lane sparse (C_LIBRARY_SPARSE_INPUT.md 2.2, the core's one sparse admission): a CSC or COO matrix is grouped
        # by row with repeated (row, col) entries summed in stored order, the graph doors' `tocsr()` rule
        # (bindings/neighbors_graph_native_door.mojo:199-212, core/sparse_coo_csr_impl.mojo `sparse_coo_to_csr_summed`),
        # structure and bounds checked once (core/sparse_admit.mojo); then read as the CSR below (int32 offsets
        # widened once, columns and values taken as the conversion wrote them). Every caller of this admission (UMAP's
        # graph, the graph members and functions, spectral_embedding's affinity, rank_genes_groups' counts) reads a
        # matrix whose repeated entries add up
        return _member_csr_converted(view, est, pattern, read_values)
    if layout != MEMBER_SPARSE_CSR:
        raise Error("ValueError: mojolearn core C API: a sparse X's layout is MOJOLEARN_SPARSE_CSR 1, _CSC 2 or _COO 3 ("
            + String(layout) + " given)")
    var flags = Int(w[unsafe_offset=10])
    # lane core-admission (row 34): MOJOLEARN_SPARSE_DENSIFY 4 asks a dense copy only where the method takes dense X;
    # a member that reads the descriptor itself ignores it (and its limit word)
    var densify = (flags & MEMBER_SPARSE_DENSIFY) != 0
    if (flags & ~(MEMBER_SPARSE_ONE_BASED | MEMBER_SPARSE_CANONICAL | MEMBER_SPARSE_DENSIFY
            | MEMBER_SPARSE_COUNTED)) != 0 or (Int(w[unsafe_offset=11]) != 0 and not densify) or Int(w[unsafe_offset=11]) < 0:
        raise Error("ValueError: mojolearn core C API: a sparse X's flags are MOJOLEARN_SPARSE_ONE_BASED 1, "
            + "MOJOLEARN_SPARSE_CANONICAL 2, MOJOLEARN_SPARSE_DENSIFY 4 and MOJOLEARN_SPARSE_COUNTED 8, and its "
            + "twelfth word is 0 (with MOJOLEARN_SPARSE_DENSIFY: the densify limit, 0 the default)")
    var shift = 1 if (flags & MEMBER_SPARSE_ONE_BASED) != 0 else 0
    var rows = Int(w[unsafe_offset=1])
    var cols = Int(w[unsafe_offset=2])
    if rows != view.rows or cols != view.cols:
        raise Error("ValueError: mojolearn core C API: the sparse X descriptor is " + String(rows) + " x "
            + String(cols) + " but the call says " + String(view.rows) + " x " + String(view.cols))
    if rows < 0 or cols < 0:
        # the words of core/sparse_admit.mojo `_desc_read` (the Go and C++ adapters refused a negative extent
        # themselves before their sparse checks went to the core)
        raise Error("ValueError: mojolearn: negative dimension in the sparse X's shape (" + String(rows) + ", "
            + String(cols) + ")")
    var held = MemberCsr()
    held.rows = rows  # (no clamp: a negative extent is refused above)
    held.cols = cols
    var nnz = Int(w[unsafe_offset=3])
    if nnz < 0:
        raise Error("ValueError: " + est + " " + noun + " has a negative stored entry count")
    held.nnz = nnz
    var data_at = Int(w[unsafe_offset=4])
    var data_dtype = Int(w[unsafe_offset=5]) & 255
    var indices_at = Int(w[unsafe_offset=6])
    var indices_dtype = Int(w[unsafe_offset=7]) & 255
    var indptr_at = Int(w[unsafe_offset=8])
    var indptr_dtype = Int(w[unsafe_offset=9]) & 255
    if indptr_at == 0 or (nnz > 0 and indices_at == 0):
        raise Error("TypeError: mojolearn core C API: a CSR X names its pointers and indices arrays (NULL given)")
    # MOJOLEARN_SPARSE_COUNTED (lane old-python-core r2 F11): the lent arrays' counts, before any of their words is
    # read (core/sparse_counts.mojo); one AND without the flag
    sparse_counts_check(view.data, est)
    if not read_values or (pattern and data_at == 0):
        data_at = 0  # nothing read below: words[2] stays 0 (the unweighted / unread form)
    elif nnz > 0 and data_at == 0:
        # the design's pattern form (every stored value 1) is no distance graph
        raise Error("ValueError: " + est + " " + noun + " needs its stored values (data is NULL, a pattern matrix)")
    # the offsets, as the unpack admits them first: zero-based int64 borrowed; int32 widened, one-based shifted
    var offsets = indptr_at
    if indptr_dtype != MEMBER_I32 and indptr_dtype != MEMBER_I64:
        raise Error("TypeError: mojolearn core: " + est + " " + noun + " indptr is int32 or int64 (dtype "
            + String(indptr_dtype) + " given)")
    if indptr_dtype == MEMBER_I32 or shift != 0:
        _offsets_into(indptr_at, indptr_dtype == MEMBER_I64, held.rows + 1, shift, held.indptr)
        offsets = Int(held.indptr.unsafe_ptr())
    # the columns: zero-based int32 borrowed; int64 narrowed (a column outside int32 refused, the unpack's words)
    var columns = indices_at
    if indices_dtype != MEMBER_I32 and indices_dtype != MEMBER_I64:
        raise Error("TypeError: mojolearn core: " + est + " " + noun + " indices is int32 or int64 (dtype "
            + String(indices_dtype) + " given)")
    if indices_dtype == MEMBER_I64 or shift != 0:
        if not _columns_into(indices_at, indices_dtype == MEMBER_I64, nnz, shift, held.indices):
            raise Error("ValueError: mojolearn: " + noun + " indices holds an id outside int32")
        columns = Int(held.indices.unsafe_ptr())
    # the values: float32 borrowed; float64 / int32 / int64 cast once by the Python door's float32 cast (its float64
    # overflow refusal), nnz row tasks over the host's cores
    var values = data_at
    var item = 0
    var kind = CAST_KIND_FLOAT
    if data_at == 0:
        pass  # no values (`pattern` / `read_values`, or nnz 0 with a NULL data array): nothing to check or cast
    elif data_dtype == MEMBER_F64:
        item = 8
    elif data_dtype == MEMBER_I32:
        item = 4
        kind = CAST_KIND_SIGNED
    elif data_dtype == MEMBER_I64:
        item = 8
        kind = CAST_KIND_SIGNED
    elif data_dtype == MEMBER_F32:
        pass  # borrowed (the old order: a float32 caller pays the same compares as before)
    else:
        # lane w675a: the other widths a .h5ad file holds, which read_h5ad now serves as stored (formats/h5ad_read.mojo
        # THE WIDTHS; before it widened int8 / int16 / uint16 to int32, float16 to float32 and read uint64 as int64,
        # so such an X reached here in a word this list took): cast once to float32 by the same one cast, by the core's
        # one rule of a sparse X's data (core/sparse_admit.mojo sparse_data_item), after every older word
        item = sparse_data_item(data_dtype)
        kind = sparse_data_kind(data_dtype)
        if item == 0:
            raise Error("TypeError: mojolearn core: " + est + " " + noun + " data is a number of " + SPARSE_DATA_WORDS
                + " (dtype " + String(data_dtype) + " given)")
    if item > 0:
        held.data = List[Float32](unsafe_uninit_length=max(nnz, 1))
        if nnz > 0:
            _ = admitted_cast_f32(data_at, item, item, nnz, 1, item, kind,
                                  MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(held.data.unsafe_ptr())))
        values = Int(held.data.unsafe_ptr())
    held.words[0] = offsets
    held.words[1] = columns
    held.words[2] = values
    held.words[3] = nnz
    return held^


def _member_csr_converted(view: MemberMatrix, est: String, pattern: Bool, read_values: Bool) raises -> MemberCsr:
    """A CSC or COO X (`member_csr_admit`'s branch, lane sparse): the descriptor read (core/sparse_admit.mojo
    `sparse_desc_read`), the values' rule of the CSR path (`pattern`: a NULL data is the unweighted form; not
    `read_values`: nothing read), then ONE grouping by row with repeated entries summed (`sparse_admit_csr32`,
    split across the host's cores), its int32 offsets widened once into the member's int64 form. Once per public
    call; a CSR caller never comes here."""
    var d = sparse_desc_read(view.data, view.rows, view.cols, est)
    var values = read_values and not (pattern and d.data == 0)
    if values and d.nnz > 0 and d.data == 0:
        raise Error("ValueError: " + est + " " + member_csr_noun(est) + " needs its stored values (data is NULL, a "
            + "pattern matrix)")
    var conv = sparse_admit_csr32(d, est, values, False, True)
    var held = MemberCsr()
    held.rows = conv.rows
    held.cols = conv.cols
    held.nnz = conv.nnz
    _offsets_into(conv.block[0], False, conv.rows + 1, 0, held.indptr)
    swap(held.indices, conv.idx)  # an owned field leaves its aggregate by swap (AGENTS.md part 6), never `field^`
    swap(held.data, conv.val)
    held.words[0] = Int(held.indptr.unsafe_ptr())
    held.words[1] = Int(held.indices.unsafe_ptr())
    held.words[2] = Int(held.data.unsafe_ptr()) if values else 0
    held.words[3] = held.nnz
    return held^


def member_csr_offsets_check(held: MemberCsr, est: String) raises:
    """The offsets' first and last words against nnz (bindings/umap_graph_input_unpack.mojo :80-82, its words), after
    the member's square and row-count tests (the unpack's order). Two reads, once per public call."""
    var o = _I64P(unsafe_from_address=held.words[0])
    if Int(o[unsafe_offset=0]) != 0 or Int(o[unsafe_offset=held.rows]) != held.nnz:
        raise Error("ValueError: " + est + " " + member_csr_noun(est) + " offsets must start at 0 and end at the "
            + "stored entry count")
