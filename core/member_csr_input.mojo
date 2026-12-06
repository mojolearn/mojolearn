# SPDX-License-Identifier: Apache-2.0
"""THE CSR X OF A MEMBER CALL (lane M-MANI, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.6 "sparse X" and
9.6 "sparse X: M-MANI with R1 and W1"): the ONE admission of a sparse (CSR) X a caller with no Python hands the core,
and the ONE form a member reads it in. Python-free; the Python package's own CSR admission (bindings/
umap_graph_input_unpack.mojo `umap_graph_input`: scipy's csr_matrix / csr_array, or an (indptr, indices, data)
tuple) admits the same three vectors to the same three types, so the member body sees the same words from both.

THE C FORM (the C library's header, W1's file: SHARED NEED of lane M-MANI, ~/mojolearn-evidence/briefs-20261206/
p3-m-mani-RESULT.md): `x_dtype` MOJOLEARN_DTYPE_CSR (8, `MEMBER_CSR` below); `x` the address of SEVEN int64 words
[indptr address, indptr dtype (MOJOLEARN_DTYPE_I32 / _I64), indices address, indices dtype (_I32 / _I64), data
address, data dtype (_F32 / _F64), nnz]; `rows` x `cols` the matrix's shape. Every array is borrowed for the call
(as every other input). A word array, not a struct: every adapter language builds an int64 array.

THE MEMBER FORM (`member_csr_view`): a MemberMatrix of dtype `MEMBER_CSR` whose `data` is the address of FOUR Int
words [indptr (int64, rows + 1), indices (int32, nnz), data (float32, nnz), nnz] and whose rows x cols is the
shape; the four words and every array they name are held by the caller's `MemberCsr` through the member call (the
caller names it again after the call: AGENTS.md part 6, "Mojo frees a local at its last named use"). A member reads
them with `member_csr_read`. A member that takes a CSR X says so in its module docstring and refuses MEMBER_CSR in
every other operation in its own words (core/manifold_member.mojo: UMAP's metric='precomputed').

THE ADMISSION (`member_csr_admit`), in the Python unpack's order after its square / row-count tests (which are the
member's, in its own words): the three vectors in the three member types, BORROWED when the caller's already are
(int64 offsets, int32 columns, float32 values: no copy), else converted once (int32 offsets widened; int64 columns
narrowed, a column outside int32 refused in the unpack's `admit_typed` words; float64 values cast by the Python
door's float32 cast, `admitted_cast_f32`, which refuses a finite value outside float32's range); then the offsets'
first and last words against nnz (the unpack's words). Every row's own contents are checked by the member's kernels,
as on the Python path (the unpack's docstring: "every row is checked by the kernels").

COST: only a caller that hands a CSR X pays anything; a dense caller pays one dtype compare in the host door (the
SHARED NEED's two lines). The conversions are split over the host's cores (`host_parallelize`); the two offset
reads are O(1). Once per public call.
"""
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_HOME_HOST
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_FLOAT
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

#: The dtype word of a CSR X (the C library's MOJOLEARN_DTYPE_CSR; the next code after MOJOLEARN_DTYPE_BF16 7).
comptime MEMBER_CSR = 8
#: The C form's seven int64 words and the member form's four Int words (module docstring).
comptime MEMBER_CSR_C_WORDS = 7
comptime MEMBER_CSR_WORDS = 4
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _INTP = MutPointer[Int, MutUntrackedOrigin]
comptime _I32_MAX = 2147483647
comptime _I32_MIN = -2147483648


struct MemberCsr(Movable):
    """An admitted CSR X: its shape and nnz, the converted vectors it holds (empty: the caller's are borrowed) and
    the member form's four words. Held by the caller through the member call."""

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


@fieldwise_init
struct MemberCsrRead(Copyable, Movable):
    """The member form read back (`member_csr_read`): the three host addresses (int64 offsets, int32 columns,
    float32 values), nnz and the shape."""

    var indptr: Int
    var indices: Int
    var data: Int
    var nnz: Int
    var rows: Int
    var cols: Int


def member_csr_given(view: MemberMatrix) -> Bool:
    """`view` is a CSR X (its dtype word, the layout bits masked off). One compare."""
    return (view.dtype & 255) == MEMBER_CSR


def member_csr_noun(est: String) -> String:
    """The noun the refusals give the CSR X: UMAP's Python unpack calls it "graph" (bindings/
    umap_graph_input_unpack.mojo), so a UMAP caller reads the Python words; any later member names "X"."""
    if est == "UMAP":
        return String("graph")
    return String("X")


def _widen_offsets(src: Int, count: Int, mut dst: List[Int64]):
    """int32 offsets widened to int64 (exact), split over the host's cores."""
    dst = List[Int64](unsafe_uninit_length=max(count, 1))
    if count <= 0:
        return
    var out_at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def _task(c: Int) {imm src, imm out_at, imm count, imm chunk}:
        var s = _I32P(unsafe_from_address=src)
        var d = _I64P(unsafe_from_address=out_at)
        var lo = c * chunk
        var hi = min(lo + chunk, count)
        for i in range(lo, hi):  # native input marshaling: this task's offsets
            d[i] = Int64(s[i])

    host_parallelize(_task, tasks)


def _narrow_columns(src: Int, count: Int, mut dst: List[Int32]) -> Bool:
    """int64 columns narrowed to int32, split over the host's cores; False when one lies outside int32 (the caller
    refuses it in words, as the Python unpack's `admit_typed` does)."""
    dst = List[Int32](unsafe_uninit_length=max(count, 1))
    if count <= 0:
        return True
    var out_at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var flags = List[Int](length=max(tasks, 1), fill=0)
    var flag_at = Int(flags.unsafe_ptr())

    def _task(c: Int) {imm src, imm out_at, imm count, imm chunk, imm flag_at}:
        var s = _I64P(unsafe_from_address=src)
        var d = _I32P(unsafe_from_address=out_at)
        var f = _INTP(unsafe_from_address=flag_at)
        var lo = c * chunk
        var hi = min(lo + chunk, count)
        for i in range(lo, hi):  # native input marshaling: this task's columns
            var v = Int(s[i])
            if v > _I32_MAX or v < _I32_MIN:
                f[c] = 1
                d[i] = Int32(0)
            else:
                d[i] = Int32(v)

    host_parallelize(_task, tasks)
    var ok = True
    for c in range(tasks):  # small-loop(the tasks' flags)
        if flags[c] != 0:
            ok = False
    _ = len(flags)  # written through flag_at above
    return ok


def member_csr_admit(view: MemberMatrix, est: String) raises -> MemberCsr:
    """The C form of `view` (module docstring) admitted into a `MemberCsr`: its dtypes refused in words, the three
    vectors borrowed or converted once, the offsets' first and last words checked against nnz. `view.rows` x
    `view.cols` is the matrix's shape. Once per public call."""
    if view.data == 0 or view.home != MEMBER_HOME_HOST:
        raise Error("TypeError: mojolearn core: a CSR X is seven host int64 words (indptr, its dtype, indices, its "
            + "dtype, data, its dtype, nnz)")
    var noun = member_csr_noun(est)
    var c = _I64P(unsafe_from_address=view.data)
    var held = MemberCsr()
    held.rows = view.rows if view.rows > 0 else 0
    held.cols = view.cols if view.cols > 0 else 0
    var nnz = Int(c[6])
    if nnz < 0:
        raise Error("ValueError: " + est + " " + noun + " has a negative stored entry count")
    held.nnz = nnz
    var indptr_at = Int(c[0])
    var indptr_dtype = Int(c[1]) & 255
    var indices_at = Int(c[2])
    var indices_dtype = Int(c[3]) & 255
    var data_at = Int(c[4])
    var data_dtype = Int(c[5]) & 255
    if indptr_at == 0 or (nnz > 0 and (indices_at == 0 or data_at == 0)):
        raise Error("TypeError: mojolearn core: a CSR X names its indptr, indices and data arrays (NULL given)")
    # the offsets: int64 borrowed, int32 widened (exact)
    var offsets = indptr_at
    if indptr_dtype == MEMBER_I32:
        _widen_offsets(indptr_at, held.rows + 1, held.indptr)
        offsets = Int(held.indptr.unsafe_ptr())
    elif indptr_dtype != MEMBER_I64:
        raise Error("TypeError: mojolearn core: " + est + " " + noun + " indptr is int32 or int64 (dtype "
            + String(indptr_dtype) + " given)")
    # the columns: int32 borrowed, int64 narrowed (a column outside int32 refused, the unpack's words)
    var columns = indices_at
    if indices_dtype == MEMBER_I64:
        if not _narrow_columns(indices_at, nnz, held.indices):
            raise Error("ValueError: mojolearn: " + noun + " indices holds an id outside int32")
        columns = Int(held.indices.unsafe_ptr())
    elif indices_dtype != MEMBER_I32:
        raise Error("TypeError: mojolearn core: " + est + " " + noun + " indices is int32 or int64 (dtype "
            + String(indices_dtype) + " given)")
    # the values: float32 borrowed, float64 cast once by the Python door's cast (its overflow refusal)
    var values = data_at
    if data_dtype == MEMBER_F64:
        held.data = List[Float32](unsafe_uninit_length=max(nnz, 1))
        if nnz > 0:
            _ = admitted_cast_f32(data_at, 8, 8, nnz, 1, 8, CAST_KIND_FLOAT,
                                  MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(held.data.unsafe_ptr())))
        values = Int(held.data.unsafe_ptr())
    elif data_dtype != MEMBER_F32:
        raise Error("TypeError: mojolearn core: " + est + " " + noun + " data is float32 or float64 (dtype "
            + String(data_dtype) + " given)")
    # the offsets' first and last words (bindings/umap_graph_input_unpack.mojo :80-82, its words)
    var o = _I64P(unsafe_from_address=offsets)
    if Int(o[0]) != 0 or Int(o[held.rows]) != nnz:
        raise Error("ValueError: " + est + " " + noun + " offsets must start at 0 and end at the stored entry count")
    held.words[0] = offsets
    held.words[1] = columns
    held.words[2] = values
    held.words[3] = nnz
    return held^


def member_csr_view(csr: MemberCsr) -> MemberMatrix:
    """The member form of an admitted CSR X (module docstring): its four words by address, its shape. The caller
    holds `csr` through the member call."""
    return MemberMatrix(Int(csr.words.unsafe_ptr()), csr.rows, csr.cols, MEMBER_CSR)


def member_csr_read(view: MemberMatrix) raises -> MemberCsrRead:
    """A member's read of the member form: the three host addresses, nnz and the shape. Refused in words for a view
    that is not one."""
    if not member_csr_given(view) or view.data == 0:
        raise Error("member ABI: a CSR X is the four member words (indptr, indices, data, nnz) by address")
    var w = _INTP(unsafe_from_address=view.data)
    return MemberCsrRead(w[0], w[1], w[2], w[3], view.rows, view.cols)
