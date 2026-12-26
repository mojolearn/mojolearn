# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX WITH PARTS LENT ON THE DEVICE, FOR AN ADMISSION THAT READS THEM ON THE HOST (lane w923, 2026-12-25). An
array's "device_read" lends a dense array where it lies, and of a sparse one each part whose dtype it lists by itself
(autograd/ops_api.mojo `_function_lend_form`): the float32 values of a matrix, the int32 indices and pointers of a table of
neighbors. A step that orders the entries, sums the repeated ones or lays the matrix out dense on the host
(core/member_csr_input.mojo, core/sparse_admit.mojo) reads the matrix through this.

ONE BODY (lane w928): `_grouped` of x_prep/utils_fn_entry.mojo (lane w891), `SparseHome` of x_prep/prep_fn_entry.mojo,
`_sparse_home` of spectral/fn_entry.mojo and `_Home` of x_neighbors/graph_fn_entry.mojo (lane w911a, the general form, kept
here) each copied the descriptor and brought its parts home. A host matrix pays one bit test, once per call. No state."""
from core.device_lent import lent_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import fn_lent
from core.member_dtypes import member_dtype_bytes
from core.sparse_admit import SPARSE_COO, SPARSE_CSC, SPARSE_DESC_WORDS
from core.sparse_counts import SPARSE_COUNTED, SPARSE_COUNT_WORD


def sparse_values_lent(address: Int) -> Bool:
    """Whether the sparse descriptor at `address` (0: none) lends its values on the device."""
    return address != 0 and on_device(Int(fn_lent[DType.int64](address, 6)[5]))


struct HomeSparse(Movable):
    """A copy of a sparse descriptor (core/sparse_admit.mojo) that names, for each part lent on the device, its words brought
    to the host. Made empty: a host matrix has its own address."""
    var words: List[Int64]
    var values: List[Float32]
    var indices: List[Float32]
    var pointers: List[Float32]

    def __init__(out self):
        self.words = List[Int64]()
        self.values = List[Float32]()
        self.indices = List[Float32]()
        self.pointers = List[Float32]()

    def address_of(mut self, address: Int) raises -> Int:
        """The descriptor the admission reads for the one at `address`: itself, by one bit test, where no part is lent;
        else the copy's, read while this value is alive, each lent part home once."""
        if address == 0:
            return address
        var head = fn_lent[DType.int64](address, SPARSE_DESC_WORDS)
        if not on_device(Int(head[5] | head[7] | head[9])):
            return address
        # a session's matrix says how many elements each part holds (core/sparse_counts.mojo: three words more), which the
        # admission holds against its shape: each part's own count is brought home, never the shape's
        var counted = (Int(head[10]) & SPARSE_COUNTED) != 0
        var size = SPARSE_COUNT_WORD + 3 if counted else SPARSE_DESC_WORDS
        var whole = fn_lent[DType.int64](address, size)
        self.words = List[Int64](capacity=size)
        for k in range(size):  # small-loop(the descriptor's words)
            self.words.append(whole[k])
        var nnz = Int(head[3])
        var major = Int(head[2] if head[0] == Int64(SPARSE_CSC) else head[1])
        var starts = nnz if head[0] == Int64(SPARSE_COO) else major + 1
        self.values = self._home(4, Int(whole[SPARSE_COUNT_WORD + 2]) if counted else nnz)
        self.indices = self._home(6, Int(whole[SPARSE_COUNT_WORD + 1]) if counted else nnz)
        self.pointers = self._home(8, Int(whole[SPARSE_COUNT_WORD]) if counted else starts)
        return Int(self.words.unsafe_ptr())

    def _home(mut self, at: Int, count: Int) raises -> List[Float32]:
        """The part whose address is word `at`, its dtype the word after: `count` elements home as 4-byte words, and the two
        words of the copy; nothing for a part on the host."""
        var dtype = Int(self.words[at + 1])
        if not on_device(dtype):
            return List[Float32]()
        var home = lent_home(Int(self.words[at]), count * member_dtype_bytes(dtype) // 4)
        self.words[at] = Int64(Int(home.unsafe_ptr()))
        self.words[at + 1] = Int64(dtype & ~DEVICE_ARRAY_BIT)
        return home^
