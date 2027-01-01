# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CORE'S ONE SPARSE ADMISSION (lane sparse, 2026-12-07; docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.2 steps 1-4, the
plan's lanes SP1 and SP2): what the core does with a caller's `mojolearn_sparse` descriptor (the C form of 2.1, the
twelve int64 words read by core/member_csr_input.mojo), once per public call, before any member loop. Python-free,
no device, no module state.

  sparse_desc_read      step 1: the twelve words read and refused in words (layout, flags, shape, dtypes, NULLs).
  sparse_admit_csr32    steps 2-3 KERNEL: the member form every CSR kernel of the core reads (int32 zero-based
                        offsets, int32 columns, float32 values; core/tsvd_csr_api.mojo's block, the count-data
                        kinds' block, NB's record): BORROWED when the caller's arrays already are, else ONE
                        conversion per array (int64 narrowed, one-based shifted, float64 / integer values cast by the
                        Python door's float32 cast); the structure checked ONCE (core/csr_structure_check.mojo, its
                        words); a CSC transposed by a stable counting sort (a canonical CSC gives a canonical CSR), a
                        COO (or, `sum_duplicates`, a CSC) grouped by row with repeated entries summed in stored order
                        (core/sparse_coo_csr_impl.mojo, the graph doors' `tocsr()` rule).
  sparse_densify        step 3 DENSIFY: the exact dense float32 X the Python door's `host_sparse_dense` gives
                        (bindings/host_sparse_native_door.mojo:440-560: densified in the data's own dtype, repeated
                        entries summed in stored order, then the ordinary float32 cast; "X is empty"; the Int32
                        indexing bound), split by major lines across the host's cores: each output word receives its
                        entries in stored order, so the words are the serial densify's (bits as the Python path).
  sparse_rows_canonical step 4: strictly ascending columns per row, scanned once and only when a rule needs it
                        (skipped for MOJOLEARN_SPARSE_CANONICAL and for a CSR the core's own summed grouping made).
  sparse_same_open / _close  a transform whose result has the input's structure (C60 "output": "same"): the member
                        writes nnz float32 values, the core puts them in the caller's dst descriptor in the caller's
                        order (a CSC input's values scattered back through the transposition's positions) and dtype,
                        and copies the input's structure into the dst's pointers / indices when it names them.
  sparse_refuse_text    2.5: scikit-learn's sentence for a method with no sparse rule.

COST (AGENTS.md "Care"): only a caller that hands a sparse X pays anything; every pass is split across the host's
cores with one word per task for its verdict; the conversion is the only copy and its bytes are the CSR's (never
rows x cols, except under DENSIFY, which is the Python path's own dense copy). Nothing here runs inside a member's
loop.

The constants restate core/member_csr_input.mojo's (that module imports this one, so this one imports it not)."""
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_sparse import MEMBER_X_FROM_SPARSE
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED
from core.member_dtypes import (
    MEMBER_F16, MEMBER_I8, MEMBER_I16, MEMBER_U8, MEMBER_U16, MEMBER_U32, MEMBER_U64, MEMBER_BOOL, member_dtype_bytes,
)
from core.fn_entry_kit import fn_cast_kind  # (lane w675a: the one kind rule of a member dtype)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.memory_room import memory_room
from core.csr_structure_check import csr_structure_code, csr_structure_words, CSR_STRUCTURE_OK
from core.decomp_csr_impl import csr_rows_ascending
from core.sparse_coo_csr_impl import sparse_csc_to_csr, sparse_coo_to_csr_of, sparse_coo_to_csr_summed, sparse_expand_major
from core.tsvd_csr_api import TSVD_CSR_WORDS
from core.sparse_counts import SPARSE_COUNTED, sparse_counts_check

#: The dtype-word bit of a sparse view (the C library's MOJOLEARN_LAYOUT_SPARSE; core/member_csr_input.mojo
#: MEMBER_LAYOUT_SPARSE).
comptime SPARSE_LAYOUT_BIT = 1024
comptime SPARSE_CSR = 1
comptime SPARSE_CSC = 2
comptime SPARSE_COO = 3
comptime SPARSE_ONE_BASED = 1
comptime SPARSE_CANONICAL = 2
#: lane core-admission (NOT_IN_CORE row 34; the C API's MOJOLEARN_SPARSE_DENSIFY): the caller asks the core to make the
#: matrix dense for a method that takes dense X only (R's single-cell functions densified a sparse assay themselves,
#: r/mojolearn/R/single_cell.R `.sce_cells_by_genes`). With it the descriptor's last word (reserved, 0 otherwise) is the
#: largest element count made dense (0: SPARSE_DENSIFY_LIMIT); core/member_host_sparse.mojo applies it.
comptime SPARSE_DENSIFY = 4
#: R's `mojolearn.densify_limit` default (5e7 elements)
comptime SPARSE_DENSIFY_LIMIT = 50000000
comptime SPARSE_DESC_WORDS = 12
#: The member block (MEMBER_X_CSR: [indptr, indices, data, nnz] then the TruncatedSVD route's four words, which the
#: decomposition member writes; the count-data kinds read the first four).
comptime SPARSE_BLOCK_WORDS = TSVD_CSR_WORDS
#: `SparseCsr32.canonical`: strictly ascending columns in every row known, not known yet, known not.
comptime SPARSE_CANONICAL_YES = 1
comptime SPARSE_CANONICAL_UNKNOWN = 0
comptime SPARSE_CANONICAL_NO = -1

comptime _I32_MAX = 2147483647
comptime _I32_MIN = -2147483648
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _WP = MutPointer[Int, MutUntrackedOrigin]


def _tasks(words: Int, most: Int) -> Int:
    """Host tasks for a pass over `words` words split in at most `most` units, eight scalar operations a word (its
    load, tests, store and index steps): the one grain rule."""
    return host_predict_task_count_work(most, 8 * words)


def sparse_refuse_text(est: String) -> String:
    """scikit-learn's refusal of a sparse X for a method with no sparse rule, word for word the Python package's
    (bindings/admitted_input_unpack.mojo `classical_refuse_sparse`)."""
    return ("TypeError: Sparse data was passed for X, but dense data is required. Use '.toarray()' to convert to a "
            + "dense numpy array. (" + est + " takes dense X only.)")


# A SPARSE MATRIX OF DISTANCES (audit w1099a): X under metric='precomputed' of DBSCAN, OPTICS and HDBSCAN is a graph of
# neighbours, as scikit-learn reads it: a pair the matrix does not store has no distance, which is no distance of 0, and a
# row's distance to itself is 0 where it is not stored. Its dense copy (`sparse_densify_distances`) holds
# SPARSE_NO_DISTANCE for such a pair, a finite word above every distance and above SPARSE_REACH, the largest radius those
# fits are given, so that no stage takes the pair for neighbours.
comptime SPARSE_NO_DISTANCE = Float32(3.4028234663852886e38)
comptime SPARSE_REACH = Float64(1.7014118346046923e38)  # 2^127


def sparse_distances_from(flags: Int) -> Bool:
    """Whether the X of a precomputed fit was a sparse matrix (core/member_host_sparse.mojo `_densify`). One bit test."""
    return (flags & MEMBER_X_FROM_SPARSE) != 0


def sparse_distances_least(address: Int, n: Int, est: String) raises -> Int:
    """The smallest number of distances a row of the n x n dense copy at `address` holds, the row's own among them (what
    scikit-learn counts before it asks a graph for its k nearest); a stored value that is not finite is refused, as
    scikit-learn refuses it. Rows across the host's cores, once per fit of a sparse matrix of distances."""
    var tasks = _tasks(n * n, n)
    var chunk = (n + tasks - 1) // tasks
    var least = List[Int](length=tasks, fill=n)
    var broken = List[Int](length=tasks, fill=0)
    var xp = _F32P(unsafe_from_address=address)

    def task(t: Int) {imm xp, imm n, imm chunk, mut least, mut broken}:
        for i in range(t * chunk, min(n, t * chunk + chunk)):  # this task's rows
            var held = 0
            for j in range(n):  # the row's words
                var v = xp.unsafe_load(i * n + j)
                if not (abs(v) <= SPARSE_NO_DISTANCE):
                    broken[t] = 1
                if v != SPARSE_NO_DISTANCE:
                    held += 1
            least[t] = min(least[t], held)

    host_parallelize(task, tasks)
    var fewest = n
    for t in range(tasks):  # small-loop(one word per task, at most the core count)
        if broken[t] != 0:
            raise Error("ValueError: Input X contains NaN or infinity (" + est + ").")
        fewest = min(fewest, least[t])
    return fewest


def sparse_distances_shown(mut words: List[Float32]):
    """Rows of the dense copy as a fit answers them (DBSCAN's components_): a pair without a distance is infinite. In
    place, across the host's cores, once per fit of a sparse matrix of distances."""
    var count = len(words)
    if count == 0:
        return
    var tasks = _tasks(count, count)
    var chunk = (count + tasks - 1) // tasks

    def task(t: Int) {mut words, imm count, imm chunk}:
        for i in range(t * chunk, min(count, t * chunk + chunk)):  # this task's words
            if words[i] == SPARSE_NO_DISTANCE:
                words[i] = Float32.MAX * Float32(2)  # infinity

    host_parallelize(task, tasks)


#: the values of a dense copy the machine is asked about (`sparse_densify`): 256 MB
comptime _DENSE_ASKED = 67108864


def _dense_text(est: String, rows: Int, cols: Int) -> String:
    """What a refused dense copy says of itself: the estimator, the shape and the size (float32, tenths of a GB)."""
    var tenths = (4 * rows * cols + 50000000) // 100000000
    return ("ValueError: " + est + " works on a dense X: its sparse X of " + String(rows) + " x " + String(cols)
            + " made dense is " + String(tenths // 10) + "." + String(tenths % 10) + " GB, and ")


def _bound_text(est: String) -> String:
    """The int32 bound of every CSR kernel (the PCA CSR door's words, bindings/decomp_csr_unpack.mojo:119-120)."""
    return ("ValueError: " + est + ": the sparse route indexes at most 2^31 - 1 stored entries and rows or columns "
            + "(int32 offsets)")


struct SparseDesc(Copyable, Movable):
    """The caller's descriptor, read once (`sparse_desc_read`): every field is the word of 2.1 (dtypes masked to the
    dtype code)."""

    var layout: Int
    var rows: Int
    var cols: Int
    var nnz: Int
    var data: Int
    var data_dtype: Int
    var indices: Int
    var index_dtype: Int
    var pointers: Int
    var pointer_dtype: Int
    var flags: Int
    var densify_limit: Int  # lane core-admission: SPARSE_DENSIFY's limit (word 11; SPARSE_DENSIFY_LIMIT when 0)

    def __init__(out self):
        self.layout = 0
        self.rows = 0
        self.cols = 0
        self.nnz = 0
        self.data = 0
        self.data_dtype = MEMBER_F32
        self.indices = 0
        self.index_dtype = MEMBER_I32
        self.pointers = 0
        self.pointer_dtype = MEMBER_I32
        self.flags = 0
        self.densify_limit = SPARSE_DENSIFY_LIMIT

    def shift(self) -> Int:
        """1 for a one-based descriptor (Julia, Fortran), else 0."""
        return 1 if (self.flags & SPARSE_ONE_BASED) != 0 else 0

    def pointer_count(self) -> Int:
        """The words of `pointers`: rows + 1 (CSR), cols + 1 (CSC), nnz row indices (COO)."""
        if self.layout == SPARSE_CSR:
            return self.rows + 1
        if self.layout == SPARSE_CSC:
            return self.cols + 1
        return self.nnz


def sparse_given(view: MemberMatrix) -> Bool:
    """`view` is a sparse descriptor (its dtype word carries the layout bit). One bit test."""
    return (view.dtype & SPARSE_LAYOUT_BIT) != 0


def sparse_desc_read(address: Int, rows: Int, cols: Int, est: String) raises -> SparseDesc:
    """Step 1: the descriptor at `address` read and refused in words; `rows` x `cols` the call's shape (a descriptor
    of another shape is refused). Twelve loads, once per public call."""
    return _desc_read(address, rows, cols, est, True)


def sparse_dst_desc_read(address: Int, rows: Int, cols: Int, est: String) raises -> SparseDesc:
    """A SAME output's dst descriptor (`sparse_same_open` / `_close`): as `sparse_desc_read`, except that its pointers
    and indices may be NULL (the caller keeps X's structure, which is the result's; lane rt-seq: the X reader refused
    them, so the documented values-only dst, smoke cfcc7709c5 sparse's CSC Log1pTransformer, could not be used)."""
    return _desc_read(address, rows, cols, est, False)


def _desc_read(address: Int, rows: Int, cols: Int, est: String, structure: Bool) raises -> SparseDesc:
    """The one body of `sparse_desc_read` (`structure` True: its pointers and indices are required) and
    `sparse_dst_desc_read` (False)."""
    if address == 0:
        raise Error("TypeError: mojolearn core C API: a sparse X is one host mojolearn_sparse descriptor (twelve int64 "
            + "words: layout, rows, cols, nnz, data, its dtype, indices, its dtype, pointers, their dtype, flags, 0)")
    var w = _I64P(unsafe_from_address=address)
    var d = SparseDesc()
    d.layout = Int(w[unsafe_offset=0])
    d.rows = Int(w[unsafe_offset=1])
    d.cols = Int(w[unsafe_offset=2])
    d.nnz = Int(w[unsafe_offset=3])
    d.data = Int(w[unsafe_offset=4])
    d.data_dtype = Int(w[unsafe_offset=5]) & 255
    d.indices = Int(w[unsafe_offset=6])
    d.index_dtype = Int(w[unsafe_offset=7]) & 255
    d.pointers = Int(w[unsafe_offset=8])
    d.pointer_dtype = Int(w[unsafe_offset=9]) & 255
    d.flags = Int(w[unsafe_offset=10])
    if d.layout != SPARSE_CSR and d.layout != SPARSE_CSC and d.layout != SPARSE_COO:
        raise Error("ValueError: mojolearn core C API: a sparse X's layout is MOJOLEARN_SPARSE_CSR 1, _CSC 2 or _COO 3 ("
            + String(d.layout) + " given)")
    var densify = (d.flags & SPARSE_DENSIFY) != 0
    if (d.flags & ~(SPARSE_ONE_BASED | SPARSE_CANONICAL | SPARSE_DENSIFY | SPARSE_COUNTED)) != 0 or (
            Int(w[unsafe_offset=11]) != 0 and not densify) or (Int(w[unsafe_offset=11]) < 0):
        raise Error("ValueError: mojolearn core C API: a sparse X's flags are MOJOLEARN_SPARSE_ONE_BASED 1, "
            + "MOJOLEARN_SPARSE_CANONICAL 2, MOJOLEARN_SPARSE_DENSIFY 4 and MOJOLEARN_SPARSE_COUNTED 8, and its "
            + "twelfth word is 0 (with MOJOLEARN_SPARSE_DENSIFY: the densify limit, 0 the default)")
    if densify and Int(w[unsafe_offset=11]) > 0:
        d.densify_limit = Int(w[unsafe_offset=11])
    if d.rows != rows or d.cols != cols:
        raise Error("ValueError: mojolearn core C API: the sparse X descriptor is " + String(d.rows) + " x "
            + String(d.cols) + " but the call says " + String(rows) + " x " + String(cols))
    if d.rows < 0 or d.cols < 0:
        raise Error("ValueError: mojolearn: negative dimension in the sparse X's shape (" + String(d.rows) + ", "
            + String(d.cols) + ")")
    if d.nnz < 0:
        raise Error("ValueError: " + est + " X has a negative stored entry count")
    if d.pointer_dtype != MEMBER_I32 and d.pointer_dtype != MEMBER_I64:
        raise Error("TypeError: mojolearn core: " + est + " X's pointers are int32 or int64 (dtype "
            + String(d.pointer_dtype) + " given)")
    if d.index_dtype != MEMBER_I32 and d.index_dtype != MEMBER_I64:
        raise Error("TypeError: mojolearn core: " + est + " X's indices are int32 or int64 (dtype "
            + String(d.index_dtype) + " given)")
    if d.data != 0 and sparse_data_item(d.data_dtype) == 0:
        raise Error("TypeError: mojolearn core: " + est + " X's data are numbers of " + SPARSE_DATA_WORDS + " (dtype "
            + String(d.data_dtype) + " given)")
    if structure and ((d.pointers == 0 and d.pointer_count() > 0) or (d.nnz > 0 and d.indices == 0)):
        raise Error("TypeError: mojolearn core C API: a sparse X names its pointers and indices arrays (NULL given)")
    # MOJOLEARN_SPARSE_COUNTED (lane old-python-core r2 F11): the lent arrays' counts against the shape and nnz, before
    # any word of them is read (core/sparse_counts.mojo); one AND without the flag
    sparse_counts_check(address, est)
    return d^


# ---- step 2: the index words, as int32 zero-based


def _index32_of[S: DType](src: Int, count: Int, shift: Int, dst: Int) -> Bool:
    """`count` words of type S at `src`, less `shift`, as int32 at `dst`; False when one lies outside int32. Split
    across the host's cores; each task writes its own words and one verdict word."""
    if count <= 0:
        return True
    var tasks = _tasks(count, count)
    var chunk = (count + tasks - 1) // tasks
    var bad = List[Int](length=tasks, fill=0)
    var bp = _WP(unsafe_from_address=Int(bad.unsafe_ptr()))
    var sp = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=src)
    var dp = _I32P(unsafe_from_address=dst)

    def task(t: Int) {imm sp, imm dp, imm bp, imm chunk, imm count, imm shift}:
        var flagged = 0
        for i in range(t * chunk, min(count, t * chunk + chunk)):  # this task's index words
            var v = Int(sp.unsafe_load(i)) - shift
            if v < _I32_MIN or v > _I32_MAX:
                flagged = 1
                v = 0
            dp.unsafe_store(i, Int32(v))
        bp.unsafe_store(t, flagged)

    host_parallelize(task, tasks)
    var ok = True
    for t in range(tasks):  # small-loop(one word per task, at most the core count)
        if bad[t] != 0:
            ok = False
    _ = len(bad)
    return ok


def _index_words(src: Int, dtype: Int, count: Int, shift: Int, mut held: List[Int32], est: String) raises -> Int:
    """The address of `count` int32 zero-based words for the caller's index array: the caller's own (BORROWED) when
    it is int32 and zero-based, else ONE conversion into `held`. An index outside int32 is refused in the bound's
    words."""
    if dtype == MEMBER_I32 and shift == 0:
        return src
    held = List[Int32](unsafe_uninit_length=max(count, 1))
    var ok = (_index32_of[DType.int64](src, count, shift, Int(held.unsafe_ptr())) if dtype == MEMBER_I64
              else _index32_of[DType.int32](src, count, shift, Int(held.unsafe_ptr())))
    if not ok:
        raise Error(_bound_text(est))
    return Int(held.unsafe_ptr())


@always_inline
def sparse_data_item(dtype: Int) -> Int:
    """The bytes of one stored value of a sparse X whose data are `dtype` (the one float32 cast's item), 0 for a dtype
    a sparse X's data never are. Lane w675a: besides float32 / float64 / int32 / int64 the widths a .h5ad file holds
    and read_h5ad serves as stored (formats/h5ad_read.mojo THE WIDTHS: before, the reader widened int8 / int16 /
    uint16 to int32, float16 to float32 and read uint64 as int64, so such an X reached here in a taken word), and
    numpy's other numbers. ONE rule for the CSR member admission (core/member_csr_input.mojo) and this module; once
    per public call, the old words first."""
    if dtype == MEMBER_F32 or dtype == MEMBER_I32:
        return 4
    if dtype == MEMBER_F64 or dtype == MEMBER_I64:
        return 8
    if (dtype == MEMBER_F16 or dtype == MEMBER_I16 or dtype == MEMBER_U16 or dtype == MEMBER_I8 or dtype == MEMBER_U8
            or dtype == MEMBER_BOOL or dtype == MEMBER_U32 or dtype == MEMBER_U64):
        return member_dtype_bytes(dtype)  # (THE ONE dtype table's width)
    return 0


@always_inline
def sparse_data_kind(dtype: Int) -> Int:
    """The float32 cast's kind for a sparse X's data of `dtype` (`sparse_data_item` > 0): THE ONE kind rule of a member
    dtype, core/fn_entry_kit.mojo `fn_cast_kind` (float64 FLOAT and int32 / int64 SIGNED, as this module had)."""
    return fn_cast_kind(dtype)


#: the refusal's list of the data dtypes `sparse_data_item` takes
comptime SPARSE_DATA_WORDS = "float16, float32, float64, int8, int16, int32, int64, uint8, uint16, uint32, uint64 or bool"


def _values_f32(d: SparseDesc, mut held: List[Float32]) raises -> Int:
    """The address of `d.nnz` float32 values: the caller's own (BORROWED) when float32; ones for the pattern form
    (data NULL: every stored value 1); else ONE cast by the Python door's float32 cast (`admitted_cast_f32`: its
    float64 overflow refusal), split across the host's cores."""
    var nnz = d.nnz
    if d.data == 0:
        held = List[Float32](length=max(nnz, 1), fill=1.0)
        return Int(held.unsafe_ptr())
    if d.data_dtype == MEMBER_F32:
        return d.data
    var item = sparse_data_item(d.data_dtype)  # (lane w675a: the one rule; float64 / int32 / int64 as before)
    var kind = sparse_data_kind(d.data_dtype)
    held = List[Float32](unsafe_uninit_length=max(nnz, 1))
    if nnz > 0:
        _ = admitted_cast_f32(d.data, item, item, nnz, 1, item, kind, _F32P(unsafe_from_address=Int(held.unsafe_ptr())))
    return Int(held.unsafe_ptr())


def _structure_text(code: Int, layout: Int, n_major: Int, n_minor: Int, nnz: Int, est: String) -> String:
    """The structure refusal in core/csr_structure_check.mojo's words (a CSC's named as CSC, its minor index a row)."""
    var words = csr_structure_words(code, n_major, n_minor, nnz)
    if layout == SPARSE_CSC:
        words = words.replace("CSR column index", "CSC row index").replace("CSR", "CSC")
    return "ValueError: " + est + ": " + words


def _coo_bounds_text(est: String, rows: Int, cols: Int) -> String:
    return ("ValueError: " + est + ": a COO row index lies outside [0, " + String(rows) + ") or a column index "
            + "outside [0, " + String(cols) + ")")


# ---- step 3 KERNEL: the member form


struct SparseCsr32(Movable):
    """An admitted CSR in the member form: `block` the SPARSE_BLOCK_WORDS words a CSR member reads ([indptr int32,
    indices int32, data float32 addresses, nnz], then four route words the decomposition member writes); the lists
    hold what the core converted (empty: the caller's arrays are borrowed); `pos` (a CSC input asked with positions)
    each CSR entry's position in the caller's order; `canonical` SPARSE_CANONICAL_*. Held by the host door through
    the member's call."""

    var rows: Int
    var cols: Int
    var nnz: Int
    var layout: Int
    var canonical: Int
    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]
    var pos: List[Int32]
    var block: List[Int]

    def __init__(out self):
        self.rows = 0
        self.cols = 0
        self.nnz = 0
        self.layout = SPARSE_CSR
        self.canonical = SPARSE_CANONICAL_UNKNOWN
        self.ptr = List[Int32]()
        self.idx = List[Int32]()
        self.val = List[Float32]()
        self.pos = List[Int32]()
        # lane audit-wire: empty until `sparse_admit_csr32` sizes it. The host door makes one blank holder per fit,
        # apply and score of EVERY state (core/member_host_sparse.mojo MemberSparseHeld); a sized block here was a
        # heap allocation per dense call that the old path never paid
        self.block = List[Int]()

    def positions(self) -> Bool:
        """The entries are not in the caller's order (a transposed CSC): `pos` maps them back."""
        return len(self.pos) > 0


def sparse_csr_desc(held: SparseCsr32) -> SparseDesc:
    """The admitted CSR described as a caller's matrix, its words borrowed from `held`: the structure of a result that keeps
    its input's where the input was a COO, as scikit-learn's check_array makes a CSR of one before it computes."""
    var d = SparseDesc()
    d.layout = SPARSE_CSR
    d.rows = held.rows
    d.cols = held.cols
    d.nnz = held.nnz
    d.pointers = held.block[0]
    d.indices = held.block[1]
    d.data = held.block[2]
    d.flags = SPARSE_CANONICAL
    return d^


def sparse_admit_csr32(d: SparseDesc, est: String, values: Bool, positions: Bool, sum_duplicates: Bool) raises -> SparseCsr32:
    """Steps 2-3 KERNEL (module docstring): `d` as the member's int32 / float32 CSR. `values`: the member reads the
    values (else the block's data word is 0 and nothing is cast). `positions`: keep a CSC input's entry positions
    (a "same" output; refused for a COO input, whose repeated entries are summed). `sum_duplicates`: a CSC is
    grouped with repeated (row, col) entries summed, as a COO always is (the graph doors' rule); else a CSC keeps
    them in stored order. Once per public call."""
    var held = SparseCsr32()
    held.block = List[Int](length=SPARSE_BLOCK_WORDS, fill=0)  # the member's words (blank holders carry none)
    held.rows = d.rows
    held.cols = d.cols
    held.nnz = d.nnz
    held.layout = d.layout
    if d.nnz > _I32_MAX or d.rows > _I32_MAX - 1 or d.cols > _I32_MAX - 1:
        raise Error(_bound_text(est))
    if positions and d.layout == SPARSE_COO:
        # (its answer is a CSR: `sparse_csr_desc`)
        raise Error("mojolearn: internal error (please report it): " + est + " asks for the places of a COO matrix' entries, "
            + "whose repeated ones are summed")
    var shift = d.shift()
    var p_held = List[Int32]()
    var i_held = List[Int32]()
    var v_held = List[Float32]()
    var pa = _index_words(d.pointers, d.pointer_dtype, d.pointer_count(), shift, p_held, est)
    var ia = _index_words(d.indices, d.index_dtype, d.nnz, shift, i_held, est)
    var va = _values_f32(d, v_held) if values else 0
    if d.layout != SPARSE_COO:
        var n_major = d.rows if d.layout == SPARSE_CSR else d.cols
        var n_minor = d.cols if d.layout == SPARSE_CSR else d.rows
        var code = csr_structure_code(pa, ia, n_major, n_minor, d.nnz)
        if code != CSR_STRUCTURE_OK:
            raise Error(_structure_text(code, d.layout, n_major, n_minor, d.nnz, est))
    var canonical_flag = (d.flags & SPARSE_CANONICAL) != 0
    if d.layout == SPARSE_CSR:
        held.ptr = p_held^
        held.idx = i_held^
        held.val = v_held^
        held.block[0] = pa
        held.block[1] = ia
        held.block[2] = va
        held.block[3] = d.nnz
        held.canonical = SPARSE_CANONICAL_YES if canonical_flag else SPARSE_CANONICAL_UNKNOWN
        return held^
    held.ptr = List[Int32](length=d.rows + 1, fill=0)
    if d.rows < 1 or d.cols < 1 or d.nnz == 0:
        # nothing stored (or no line to store it in): the zero offsets are the CSR; the grouping bodies refuse an
        # empty shape, so they are not called
        held.idx = List[Int32](length=1, fill=0)
        held.val = List[Float32](length=1, fill=0.0)
        held.nnz = 0
        held.block[0] = Int(held.ptr.unsafe_ptr())
        held.block[1] = Int(held.idx.unsafe_ptr())
        held.block[2] = Int(held.val.unsafe_ptr()) if values else 0
        held.canonical = SPARSE_CANONICAL_YES
        return held^
    held.idx = List[Int32](unsafe_uninit_length=d.nnz)
    if values:
        held.val = List[Float32](unsafe_uninit_length=d.nnz)
    if d.layout == SPARSE_CSC and not sum_duplicates:
        var status = 0
        if positions:
            held.pos = List[Int32](unsafe_uninit_length=d.nnz)
            status = sparse_csc_to_csr[True](d.rows, d.cols, d.nnz, pa, ia, va, Int(held.ptr.unsafe_ptr()),
                Int(held.idx.unsafe_ptr()), Int(held.val.unsafe_ptr()) if values else 0, Int(held.pos.unsafe_ptr()))
        else:
            status = sparse_csc_to_csr[False](d.rows, d.cols, d.nnz, pa, ia, va, Int(held.ptr.unsafe_ptr()),
                Int(held.idx.unsafe_ptr()), Int(held.val.unsafe_ptr()) if values else 0, 0)
        if status != 0:
            raise Error(_bound_text(est))
        held.canonical = SPARSE_CANONICAL_YES if canonical_flag else SPARSE_CANONICAL_UNKNOWN
    else:
        # a COO (rows at `pointers`, columns at `indices`), or a CSC summed: its (row, col) entries grouped by row,
        # repeated entries summed in stored order; the result's rows ascend strictly (canonical)
        var rows_at = pa
        var cols_at = ia
        var c_held = List[Int32]()
        if d.layout == SPARSE_CSC:
            c_held = List[Int32](unsafe_uninit_length=d.nnz)
            sparse_expand_major(d.cols, d.nnz, pa, Int(c_held.unsafe_ptr()))  # the column of every entry
            rows_at = ia
            cols_at = Int(c_held.unsafe_ptr())
        var kept = sparse_coo_to_csr_summed(d.rows, d.cols, d.nnz, rows_at, cols_at, va, Int(held.ptr.unsafe_ptr()),
            Int(held.idx.unsafe_ptr()), Int(held.val.unsafe_ptr()) if values else 0)
        _ = len(c_held)  # read through cols_at above
        if kept < 0:
            raise Error(_coo_bounds_text(est, d.rows, d.cols))
        held.nnz = kept
        held.canonical = SPARSE_CANONICAL_YES
    _ = len(p_held)  # read through pa / ia / va above
    _ = len(i_held)
    _ = len(v_held)
    held.block[0] = Int(held.ptr.unsafe_ptr())
    held.block[1] = Int(held.idx.unsafe_ptr())
    held.block[2] = Int(held.val.unsafe_ptr()) if values else 0
    held.block[3] = held.nnz
    return held^


struct SparseCoo32(Movable):
    """A sparse X as the COO triples a member reads under MEMBER_X_COO (core/member_abi.mojo: four Int words [int32
    rows, int32 columns, float32 values addresses, count]), in the caller's STORED order (a CSR row by row, a CSC
    column by column, a COO as given: SciPy's `tocoo()` order, which the Python doors read natively, so the member
    folds the entries in the order the Python path folds them). Repeated and stored-zero entries are kept, as
    there."""

    var rows_l: List[Int32]
    var cols_l: List[Int32]
    var vals_l: List[Float32]
    var block: List[Int]

    def __init__(out self):
        self.rows_l = List[Int32]()
        self.cols_l = List[Int32]()
        self.vals_l = List[Float32]()
        # lane audit-wire: empty until `sparse_coo_triples` sizes it (a blank holder per dense call allocated nothing
        # before the sparse lane; it must not now)
        self.block = List[Int]()


def sparse_coo_triples(d: SparseDesc, est: String) raises -> SparseCoo32:
    """Step 3 KERNEL, the COO form (`SparseCoo32`): the index arrays as int32 zero-based (borrowed or converted
    once), the structure of a CSR / CSC checked once and its major index expanded per entry (split across the host's
    cores), a COO's indices checked against the shape, the values float32 (borrowed, the pattern's ones, or cast
    once). Once per public call."""
    var held = SparseCoo32()
    held.block = List[Int](length=4, fill=0)  # the member's four words (blank holders carry none)
    if d.nnz > _I32_MAX or d.rows > _I32_MAX - 1 or d.cols > _I32_MAX - 1:
        raise Error(_bound_text(est))
    var shift = d.shift()
    var p_held = List[Int32]()
    var i_held = List[Int32]()
    var pa = _index_words(d.pointers, d.pointer_dtype, d.pointer_count(), shift, p_held, est)
    var ia = _index_words(d.indices, d.index_dtype, d.nnz, shift, i_held, est)
    var va = _values_f32(d, held.vals_l)
    if d.layout == SPARSE_COO:
        if not _coo_in_shape(pa, ia, d.nnz, d.rows, d.cols):
            raise Error(_coo_bounds_text(est, d.rows, d.cols))
        held.block[0] = pa
        held.block[1] = ia
        held.rows_l = p_held^
        held.cols_l = i_held^
    else:
        var n_major = d.rows if d.layout == SPARSE_CSR else d.cols
        var n_minor = d.cols if d.layout == SPARSE_CSR else d.rows
        var code = csr_structure_code(pa, ia, n_major, n_minor, d.nnz)
        if code != CSR_STRUCTURE_OK:
            raise Error(_structure_text(code, d.layout, n_major, n_minor, d.nnz, est))
        var major = List[Int32](unsafe_uninit_length=max(d.nnz, 1))
        if d.nnz > 0:
            sparse_expand_major(n_major, d.nnz, pa, Int(major.unsafe_ptr()))
        if d.layout == SPARSE_CSR:
            held.block[0] = Int(major.unsafe_ptr())
            held.block[1] = ia
            held.rows_l = major^
            held.cols_l = i_held^
        else:
            held.block[0] = ia
            held.block[1] = Int(major.unsafe_ptr())
            held.rows_l = i_held^
            held.cols_l = major^
        _ = p_held^  # read through pa during expansion
    held.block[2] = va
    held.block[3] = d.nnz
    return held^


def _coo_in_shape(rows_at: Int, cols_at: Int, count: Int, rows: Int, cols: Int) -> Bool:
    """Every (row, column) of `count` int32 entries lies in the shape; split across the host's cores, one verdict
    word per task."""
    if count <= 0:
        return True
    var tasks = _tasks(count, count)
    var chunk = (count + tasks - 1) // tasks
    var bad = List[Int](length=tasks, fill=0)
    var bp = _WP(unsafe_from_address=Int(bad.unsafe_ptr()))
    var rp = _I32P(unsafe_from_address=rows_at)
    var cp = _I32P(unsafe_from_address=cols_at)

    def task(t: Int) {imm rp, imm cp, imm bp, imm chunk, imm count, imm rows, imm cols}:
        var flagged = 0
        for e in range(t * chunk, min(count, t * chunk + chunk)):  # this task's entries
            var r = Int(rp.unsafe_load(e))
            var c = Int(cp.unsafe_load(e))
            if r < 0 or r >= rows or c < 0 or c >= cols:
                flagged = 1
        bp.unsafe_store(t, flagged)

    host_parallelize(task, tasks)
    var ok = True
    for t in range(tasks):  # small-loop(one word per task, at most the core count)
        if bad[t] != 0:
            ok = False
    _ = len(bad)
    return ok


def sparse_rows_canonical(mut held: SparseCsr32) -> Bool:
    """Step 4: every row's columns strictly ascend (no column stored twice; SciPy's canonical format). Known from the
    caller's MOJOLEARN_SPARSE_CANONICAL or the core's summed grouping, else ONE parallel scan
    (core/decomp_csr_impl.mojo `csr_rows_ascending`), its answer kept."""
    if held.canonical == SPARSE_CANONICAL_UNKNOWN:
        held.canonical = (SPARSE_CANONICAL_YES if csr_rows_ascending(held.block[0], held.block[1], held.rows)
                          else SPARSE_CANONICAL_NO)
    return held.canonical == SPARSE_CANONICAL_YES


def sparse_csr_descriptor(held: SparseCsr32, mut words: List[Int64]):
    """The twelve words of a CSR descriptor of `held` (int32 offsets and columns, float32 values or NULL, zero-based,
    canonical when known): what a member admitting the C form itself (core/member_csr_input.mojo
    `member_csr_admit`) reads of a matrix the core converted."""
    words = List[Int64](length=SPARSE_DESC_WORDS, fill=0)
    words[0] = Int64(SPARSE_CSR)
    words[1] = Int64(held.rows)
    words[2] = Int64(held.cols)
    words[3] = Int64(held.nnz)
    words[4] = Int64(held.block[2])
    words[5] = Int64(MEMBER_F32)
    words[6] = Int64(held.block[1])
    words[7] = Int64(MEMBER_I32)
    words[8] = Int64(held.block[0])
    words[9] = Int64(MEMBER_I32)
    words[10] = Int64(SPARSE_CANONICAL if held.canonical == SPARSE_CANONICAL_YES else 0)


# ---- step 3 DENSIFY


def _scatter[T: DType, BY_ROWS: Bool, POS: Bool](ptr: Int, minor: Int, pos: Int, vals: Int, n_major: Int, cols: Int,
                                                 dst: Int):
    """Add every stored value into the zeroed dense rows x `cols` matrix at `dst` (type T), in stored order:
    `BY_ROWS` the major lines are rows (CSR, a grouped COO), else columns (CSC); `POS`: entry k's value is at
    `pos[k]` (a grouped COO), else at k. Major lines split across the host's cores: a line writes only its own row
    (column) of the output, so no two tasks write one word and each word receives its entries in stored order."""
    var pp = _I32P(unsafe_from_address=ptr)
    var mp = _I32P(unsafe_from_address=minor)
    var qp = _I32P(unsafe_from_address=pos)
    var vp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=vals)
    var op = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst)
    var nnz = Int(pp.unsafe_load(n_major))
    var tasks = _tasks(n_major + nnz, n_major)
    var chunk = (n_major + tasks - 1) // tasks

    def task(t: Int) {imm pp, imm mp, imm qp, imm vp, imm op, imm chunk, imm n_major, imm cols}:
        for m in range(t * chunk, min(n_major, t * chunk + chunk)):  # this task's major lines
            for k in range(Int(pp.unsafe_load(m)), Int(pp.unsafe_load(m + 1))):  # the line's entries, stored order
                var at = 0
                comptime if BY_ROWS:
                    at = m * cols + Int(mp.unsafe_load(k))
                else:
                    at = Int(mp.unsafe_load(k)) * cols + m
                var src = k
                comptime if POS:
                    src = Int(qp.unsafe_load(k))
                op.unsafe_store(at, op.unsafe_load(at) + vp.unsafe_load(src))

    host_parallelize(task, tasks)


def _scatter_any[T: DType](layout: Int, ptr: Int, minor: Int, pos: Int, vals: Int, n_major: Int, cols: Int, dst: Int):
    """`_scatter` for the layout (a grouped COO reads its values through `pos`)."""
    if layout == SPARSE_CSC:
        _scatter[T, False, False](ptr, minor, 0, vals, n_major, cols, dst)
    elif layout == SPARSE_COO:
        _scatter[T, True, True](ptr, minor, pos, vals, n_major, cols, dst)
    else:
        _scatter[T, True, False](ptr, minor, 0, vals, n_major, cols, dst)


def sparse_densify(d: SparseDesc, est: String, mut held: List[Float32]) raises -> MemberMatrix:
    """Step 3 DENSIFY (module docstring): `d` as the exact dense row-major float32 X in `held` (sized here), the view
    the member reads. The pattern form (data NULL) stores 1 for every entry. Once per public call."""
    var rows = d.rows
    var cols = d.cols
    if rows < 1 or cols < 1:
        raise Error("ValueError: X is empty")
    if rows > _I32_MAX // cols:
        raise Error(_dense_text(est, rows, cols) + "X exceeds the native Int32 indexing bound (2147483647 values)")
    # audit w1092b: a copy that does not fit is refused, where the allocation would end the process (or the system would
    # when it is written); asked of the machine only for a copy whose filling outweighs three system calls by far
    if rows * cols >= _DENSE_ASKED and not memory_room(4 * rows * cols):
        raise Error(_dense_text(est, rows, cols) + "this machine has no room for it. Take fewer columns, or reduce them "
            + "first with an estimator that reads a sparse X as it is (TruncatedSVD)")
    if d.nnz > _I32_MAX:
        raise Error(_bound_text(est))
    var shift = d.shift()
    var p_held = List[Int32]()
    var i_held = List[Int32]()
    var pa = _index_words(d.pointers, d.pointer_dtype, d.pointer_count(), shift, p_held, est)
    var ia = _index_words(d.indices, d.index_dtype, d.nnz, shift, i_held, est)
    var n_major = rows if d.layout != SPARSE_CSC else cols
    var ptr = pa
    var minor = ia
    var g_ptr = List[Int32]()
    var g_col = List[Int32]()
    var g_pos = List[Int32]()
    if d.layout == SPARSE_COO:
        # grouped by row in stored order, repeated entries kept (their values are summed by the scatter below, in
        # stored order, through their source positions: the serial densify's order of additions)
        g_ptr = List[Int32](length=rows + 1, fill=0)
        g_col = List[Int32](unsafe_uninit_length=max(d.nnz, 1))
        g_pos = List[Int32](unsafe_uninit_length=max(d.nnz, 1))
        if d.nnz > 0 and sparse_coo_to_csr_of[True](rows, cols, d.nnz, pa, ia, 0, Int(g_ptr.unsafe_ptr()),
                Int(g_col.unsafe_ptr()), 0, Int(g_pos.unsafe_ptr())) != 0:
            raise Error(_coo_bounds_text(est, rows, cols))
        ptr = Int(g_ptr.unsafe_ptr())
        minor = Int(g_col.unsafe_ptr())
    else:
        var code = csr_structure_code(pa, ia, n_major, cols if d.layout == SPARSE_CSR else rows, d.nnz)
        if code != CSR_STRUCTURE_OK:
            raise Error(_structure_text(code, d.layout, n_major, cols if d.layout == SPARSE_CSR else rows, d.nnz, est))
    var pos = Int(g_pos.unsafe_ptr())
    var total = rows * cols
    if d.data == 0 or d.data_dtype == MEMBER_F32:
        held = List[Float32](length=total, fill=0.0)
        var ones = List[Float32]()
        var vals = d.data
        if d.data == 0:
            ones = List[Float32](length=max(d.nnz, 1), fill=1.0)
            vals = Int(ones.unsafe_ptr())
        _scatter_any[DType.float32](d.layout, ptr, minor, pos, vals, n_major, cols, Int(held.unsafe_ptr()))
        _ = len(ones)  # read through vals above
    else:
        # densified in the data's own dtype (the Python door's), then the ordinary float32 cast with its float64
        # overflow refusal, row tasks across the host's cores
        var item = sparse_data_item(d.data_dtype)  # (lane w675a: the one rule; float64 / int64 / int32 as before)
        var kind = sparse_data_kind(d.data_dtype)
        var wide = List[UInt8](length=total * item, fill=0)
        var at = Int(wide.unsafe_ptr())
        if d.data_dtype == MEMBER_F64:
            _scatter_any[DType.float64](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        elif d.data_dtype == MEMBER_I64:
            _scatter_any[DType.int64](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        elif d.data_dtype == MEMBER_I32:
            _scatter_any[DType.int32](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        # lane w675a: the other widths sparse_data_item takes, each densified in its own dtype too (the dtype chosen
        # once per call, after the old ones)
        elif d.data_dtype == MEMBER_F16:
            _scatter_any[DType.float16](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        elif d.data_dtype == MEMBER_I16:
            _scatter_any[DType.int16](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        elif d.data_dtype == MEMBER_U16:
            _scatter_any[DType.uint16](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        elif d.data_dtype == MEMBER_I8:
            _scatter_any[DType.int8](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        elif d.data_dtype == MEMBER_U32:
            _scatter_any[DType.uint32](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        elif d.data_dtype == MEMBER_U64:
            _scatter_any[DType.uint64](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        else:
            # uint8 and bool: one byte each (a bool entry repeated 256 times in one place would sum to 0 here, where
            # numpy's bool sum stays True: such a matrix is not what a caller stores)
            _scatter_any[DType.uint8](d.layout, ptr, minor, pos, d.data, n_major, cols, at)
        held = List[Float32](unsafe_uninit_length=total)
        _ = admitted_cast_f32(at, cols * item, item, rows, cols, item, kind,
                              _F32P(unsafe_from_address=Int(held.unsafe_ptr())))
        _ = len(wide)  # read through `at` above
    _ = len(p_held)  # read through ptr / minor above
    _ = len(i_held)
    _ = len(g_ptr)
    _ = len(g_col)
    _ = len(g_pos)
    return MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F32)


def sparse_densify_distances(d: SparseDesc, est: String, mut held: List[Float32]) raises -> MemberMatrix:
    """`sparse_densify` of a matrix of distances (A SPARSE MATRIX OF DISTANCES, above): SPARSE_NO_DISTANCE where nothing is
    stored, 0 there on the diagonal; a stored 0 stays a distance of 0. Which places are stored is the same scatter over
    the matrix' pattern. Rows across the host's cores, once per fit."""
    var view = sparse_densify(d, est, held)
    var pattern = d.copy()
    pattern.data = 0
    var stored = List[Float32]()
    _ = sparse_densify(pattern, est, stored)
    var rows = d.rows
    var cols = d.cols
    var tasks = _tasks(rows * cols, rows)
    var chunk = (rows + tasks - 1) // tasks

    def task(t: Int) {mut held, imm stored, imm rows, imm cols, imm chunk}:
        for i in range(t * chunk, min(rows, t * chunk + chunk)):  # this task's rows
            for j in range(cols):  # the row's words
                if stored[i * cols + j] == Float32(0.0):
                    held[i * cols + j] = Float32(0.0) if i == j else SPARSE_NO_DISTANCE

    host_parallelize(task, tasks)
    return view


# ---- C60 "output": "same": the result has the input's structure


def sparse_same_open(x: SparseDesc, held: SparseCsr32, dst_address: Int, est: String,
                     mut buffer: List[Float32]) raises -> MemberMatrix:
    """The member's dst of a transform whose result has X's structure: 1 x nnz float32 values in the CSR order the
    member writes. The caller's dst is a descriptor of X's layout and stored count whose data holds nnz float32 or
    float64 values (its pointers / indices NULL: the caller keeps X's structure, which is the result's; else they
    receive a copy of it). The caller's float32 data itself when the order and dtype agree (no copy), else `buffer`
    (sized here), written by `sparse_same_close`."""
    if dst_address == 0:
        raise Error("TypeError: mojolearn core C API: " + est + " of a sparse X returns a sparse matrix with the "
            + "structure of X: pass a mojolearn_sparse dst (MOJOLEARN_LAYOUT_SPARSE) whose data holds nnz values")
    var dst = sparse_dst_desc_read(dst_address, x.rows, x.cols, est)
    if dst.layout != x.layout or dst.nnz != x.nnz:
        raise Error("ValueError: mojolearn core C API: " + est + "'s sparse result has the layout and the "
            + String(x.nnz) + " stored entries of X (the dst descriptor says layout " + String(dst.layout) + ", "
            + String(dst.nnz) + " entries)")
    if dst.data == 0 or (dst.data_dtype != MEMBER_F32 and dst.data_dtype != MEMBER_F64):
        raise Error("TypeError: mojolearn core C API: " + est + "'s sparse result writes float32 or float64 values "
            + "(the dst descriptor's data)")
    if dst.data_dtype == MEMBER_F32 and not held.positions():
        return MemberMatrix(dst.data, 1, x.nnz, MEMBER_F32)
    buffer = List[Float32](unsafe_uninit_length=max(x.nnz, 1))
    return MemberMatrix(Int(buffer.unsafe_ptr()), 1, x.nnz, MEMBER_F32)


def _values_out[D: DType, POS: Bool](src: Int, pos: Int, count: Int, dst: Int):
    """`count` float32 values at `src` into `dst` (type D), entry k to `pos[k]` when `POS`; split across the host's
    cores (each entry has its own target)."""
    if count <= 0:
        return
    var sp = _F32P(unsafe_from_address=src)
    var qp = _I32P(unsafe_from_address=pos)
    var dp = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
    var tasks = _tasks(count, count)
    var chunk = (count + tasks - 1) // tasks

    def task(t: Int) {imm sp, imm qp, imm dp, imm chunk, imm count}:
        for k in range(t * chunk, min(count, t * chunk + chunk)):  # this task's stored values
            var at = k
            comptime if POS:
                at = Int(qp.unsafe_load(k))
            dp.unsafe_store(at, sp.unsafe_load(k).cast[D]())

    host_parallelize(task, tasks)


def _copy_index[S: DType, D: DType](src: Int, dst: Int, count: Int, delta: Int):
    """`count` index words of type S plus `delta` (a base change) as type D, split across the host's cores."""
    if count <= 0 or src == 0 or dst == 0:
        return
    var sp = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=src)
    var dp = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
    var tasks = _tasks(count, count)
    var chunk = (count + tasks - 1) // tasks

    def task(t: Int) {imm sp, imm dp, imm chunk, imm count, imm delta}:
        for i in range(t * chunk, min(count, t * chunk + chunk)):  # this task's index words
            dp.unsafe_store(i, Scalar[D](Int(sp.unsafe_load(i)) + delta))

    host_parallelize(task, tasks)


def _copy_index_any(src: Int, sdt: Int, dst: Int, ddt: Int, count: Int, delta: Int):
    if sdt == MEMBER_I64 and ddt == MEMBER_I64:
        _copy_index[DType.int64, DType.int64](src, dst, count, delta)
    elif sdt == MEMBER_I64:
        _copy_index[DType.int64, DType.int32](src, dst, count, delta)
    elif ddt == MEMBER_I64:
        _copy_index[DType.int32, DType.int64](src, dst, count, delta)
    else:
        _copy_index[DType.int32, DType.int32](src, dst, count, delta)


def sparse_same_close(x: SparseDesc, held: SparseCsr32, dst_address: Int, view: MemberMatrix, est: String) raises:
    """After the member wrote `view` (`sparse_same_open`): the values into the caller's dst in X's order and the
    dst's dtype (nothing when the member wrote the caller's float32 data itself), then X's structure into the dst's
    pointers and indices when it names them (their dtypes and base as the dst says). Once per call."""
    var dst = sparse_dst_desc_read(dst_address, x.rows, x.cols, est)
    if view.data != dst.data:
        var pos = Int(held.pos.unsafe_ptr()) if held.positions() else 0
        if dst.data_dtype == MEMBER_F64:
            if held.positions():
                _values_out[DType.float64, True](view.data, pos, x.nnz, dst.data)
            else:
                _values_out[DType.float64, False](view.data, 0, x.nnz, dst.data)
        else:
            _values_out[DType.float32, True](view.data, pos, x.nnz, dst.data)
    var delta = dst.shift() - x.shift()
    if dst.pointers != 0 and dst.pointers != x.pointers:
        _copy_index_any(x.pointers, x.pointer_dtype, dst.pointers, dst.pointer_dtype, x.pointer_count(), delta)
    if dst.indices != 0 and dst.indices != x.indices:
        _copy_index_any(x.indices, x.index_dtype, dst.indices, dst.index_dtype, x.nnz, delta)
