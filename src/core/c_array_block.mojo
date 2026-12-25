# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAY BLOCK OF A C CALL, BUILT INSIDE THE CORE (lane w884, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T8). The core's own callers of the exported C functions (core/verify_c.mojo `verify_c_function_call` and
`verify_c_call`) hand over arrays as every caller does (capi/mojolearn_core.h): per array a name, the address of its
elements or of its descriptor, a rank, the address of its extents and a dtype word. This is the ONE builder of those
lists. It replaces three: autograd/function_node.mojo `FnBlock` (a Session's function node), formats/single_cell_exec.mojo
`_Block` (the single-cell workflow) and core/verify_run.mojo `_CBlock` (the verify tests).

  add(key, address, dtype, dims)                an array the block names, its extents kept here
  add_described(key, words, dtype, dims)        the same for an array given by a descriptor (sparse), kept here
  lend(address, dtype, rank, shape)             an array whose extents the CALLER keeps alive (`shape` their address, 0
                                                none); positional unless the caller appends its name to `keys`
  lend_described(words, dtype, rank, shape)     the same for a descriptor (sparse, strided, a DLPack tensor), kept here
  lend_absent()                                 an optional array not given, in a positional block
  c_sparse_words(...), c_sparse_counted(...)    a sparse matrix's descriptor (`mojolearn_sparse`)

LIFETIME. `extents` and `descs` own what the addresses point at; a List's heap words do not move when the list that holds
it grows, nor when the block moves. The elements stay the caller's. The caller names the block again after the call
(`_ = len(block.extents)`, `_ = len(block.descs)`: AGENTS.md part 6).

CARE: once per array of a call; the loops run over one array's axes. An empty block allocates nothing. No state. It
imports nothing, so a unit that builds a block compiles no reader of one."""

#: capi/mojolearn_core.h MOJOLEARN_LAYOUT_SPARSE (core/member_csr_input.mojo MEMBER_LAYOUT_SPARSE), its layouts and the
#: descriptor's length, restated: this module stays a leaf
comptime C_LAYOUT_SPARSE = 1024
comptime C_SPARSE_CSR = 1
comptime C_SPARSE_CSC = 2
comptime C_SPARSE_COO = 3
comptime C_SPARSE_WORDS = 12
#: MOJOLEARN_SPARSE_COUNTED (core/sparse_counts.mojo): three more words, the parts' element counts
comptime C_SPARSE_COUNTED = 8
#: the descriptor's flags word
comptime _SPARSE_FLAGS_WORD = 10


struct CArrayBlock(Movable):
    """The arrays of one call, one entry per array in each list (module note)."""
    var keys: List[String]
    var datas: List[Int]
    var ranks: List[Int64]
    var shapes: List[Int]
    var dtypes: List[Int64]
    var extents: List[List[Int64]]
    var descs: List[List[Int64]]

    def __init__(out self):
        self.keys = List[String]()
        self.datas = List[Int]()
        self.ranks = List[Int64]()
        self.shapes = List[Int]()
        self.dtypes = List[Int64]()
        self.extents = List[List[Int64]]()
        self.descs = List[List[Int64]]()

    def add(mut self, key: String, address: Int, dtype: Int, dims: List[Int]):
        """One given array: `dims` its extents (none: a scalar). `address` 0: an array of no element, whose owner holds
        no byte. It goes with its extents' address, a valid one no entry reads through, because a NULL array means an
        array not given."""
        var e = List[Int64](capacity=max(len(dims), 1))
        for k in range(len(dims)):  # small-loop(one array's axes: at most 8)
            e.append(Int64(dims[k]))
        if len(dims) == 0:
            e.append(Int64(1))  # (a scalar's shape words are not read; an address the entry may take)
        self.keys.append(key.copy())
        self.extents.append(e^)
        var at = Int(self.extents[len(self.extents) - 1].unsafe_ptr())
        self.lend(address if address != 0 else at, dtype, len(dims), at)

    def add_described(mut self, key: String, var words: List[Int64], dtype: Int, dims: List[Int]):
        """One array given by its descriptor `words` (kept here), `dtype` the word that says which descriptor it is."""
        self.descs.append(words^)
        self.add(key, Int(self.descs[len(self.descs) - 1].unsafe_ptr()), dtype, dims)

    def lend(mut self, address: Int, dtype: Int, rank: Int, shape: Int):
        """One array whose extents lie at `shape`, the caller's (0: none to read)."""
        self.datas.append(address)
        self.ranks.append(Int64(rank))
        self.shapes.append(shape)
        self.dtypes.append(Int64(dtype))

    def lend_described(mut self, var words: List[Int64], dtype: Int, rank: Int, shape: Int):
        """One array given by its descriptor `words` (kept here), its extents the caller's."""
        self.descs.append(words^)
        self.lend(Int(self.descs[len(self.descs) - 1].unsafe_ptr()), dtype, rank, shape)

    def lend_absent(mut self):
        """An optional array that is not given: a NULL address of rank 0, float32's dtype word (0)."""
        self.lend(0, 0, 0, 0)


def c_sparse_words(layout: Int, rows: Int, cols: Int, nnz: Int, data: Int, data_dtype: Int, indices: Int,
                   index_dtype: Int, pointers: Int, pointer_dtype: Int) -> List[Int64]:
    """The twelve words of a `mojolearn_sparse` over three arrays the caller keeps (CSR: column indices and row
    pointers; CSC: row indices and column pointers; COO: columns and rows). `data` 0: every stored value is 1."""
    var w = List[Int64](length=C_SPARSE_WORDS, fill=Int64(0))
    w[0] = Int64(layout)
    w[1] = Int64(rows)
    w[2] = Int64(cols)
    w[3] = Int64(nnz)
    w[4] = Int64(data)
    w[5] = Int64(data_dtype)
    w[6] = Int64(indices)
    w[7] = Int64(index_dtype)
    w[8] = Int64(pointers)
    w[9] = Int64(pointer_dtype)
    return w^


def c_sparse_counted(mut words: List[Int64], pointers: Int, indices: Int, data: Int):
    """The descriptor told its parts' element counts, so the core refuses a part shorter than the shape and nnz say
    before it reads one."""
    words[_SPARSE_FLAGS_WORD] = words[_SPARSE_FLAGS_WORD] | Int64(C_SPARSE_COUNTED)
    words.append(Int64(pointers))
    words.append(Int64(indices))
    words.append(Int64(data))
