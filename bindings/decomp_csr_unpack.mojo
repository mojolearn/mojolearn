# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of a SciPy CSR X for the sparse PCA / TruncatedSVD routes (lane
sc-sparse-pca-1, 2026-11-28), never densified.

The caller's exact `csr_matrix` / `csr_array` (bindings/host_sparse_native_door.mojo
`host_sparse_format` == "csr", which the door already read) contributes its
storage only, captured the way the densifying admission captures it (the
instance dictionary, one pinned buffer export per array, no SciPy method or
property, no finalizer). Its three arrays reach RUN as contiguous native
words: int32 offsets and columns and float32 values read IN PLACE when they
already are that, else one parallel native copy each (an int64 or strided
index buffer narrowed, a float64 or integer value buffer cast). The
structure is checked once here (core/csr_structure_check.mojo). The values
are not scanned here: the RUN entry tests them over its own upload.

`nnz` is `indptr[n_samples]` (scipy's own count); index and value buffers
longer than it are read up to it. Bounds: the entry count and both
dimensions fit int32 (the offsets are int32 words, as the other sparse
estimators' CSR admission)."""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_get, py_type, py_item
from bindings.classical_pandas_door import _pd_type_fields
from bindings.host_rest_keys_unpack import host_rest_keys
from bindings.host_sparse_native_door import (
    host_sparse_format, host_sparse_dense, _sparse_fields, _sparse_array, _sparse_indices, _SparseArraySnapshot,
)
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import AdmittedX, admit_x
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_UNSIGNED
from core.csr_structure_check import (
    csr_structure_code, csr_structure_words, CSR_STRUCTURE_OK, CSR_STRUCTURE_OFFSETS, CSR_STRUCTURE_COLUMN,
)
from core.decomp_csr_impl import csr_index_words
from core.host_sparse_impl import host_sparse_uint64_bound
from core.scaler_fit_impl import scaler_cast
from core.tsvd_csr_api import (
    TSVD_CSR_CENTER, TSVD_CSR_IDX, TSVD_CSR_MEAN, TSVD_CSR_NNZ, TSVD_CSR_NOISE, TSVD_CSR_PROJECTION, TSVD_CSR_PTR,
    TSVD_CSR_VAL, TSVD_CSR_WORDS,
)

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def decomp_admit_densified(source: PythonObject, format: String, context: PythonObject) raises -> AdmittedX:
    """`decomp_admit`'s sparse branch (bindings/decomp_inputs_unpack.mojo, the
    SAME statements: densify the SciPy container `format`, admit the dense
    array) for a door that read the format itself to choose its CSR route
    first. Its dense X then takes `admit_x_unrecorded` directly, the same one
    format read and one test `decomp_admit` made. Kept here, not in
    decomp_inputs_unpack.mojo, so that file's many importers keep their
    source closure; a change to either branch changes both."""
    var dense = host_sparse_dense(source, format, context)
    var array = admit_x(dense, 2, "X", context)
    var address = Int(py=classical_address(array))
    var borrowed = address == Int(py=classical_address(dense))
    var x = AdmittedX(array, source, address, Int(py=array.shape[0]), Int(py=array.shape[1]), 2, borrowed)
    _ = dense^
    return x^


struct DecompCsr(Movable):
    """One call's CSR X: dimensions, the three word addresses RUN reads, the
    pins of the caller's buffers and the native copies (empty when the
    caller's words are read in place), and the TSVD_CSR_WORDS block the CSR
    routes take."""

    var rows: Int
    var cols: Int
    var nnz: Int
    var ptr: Int
    var idx: Int
    var val: Int
    var owners: PythonObject
    var ptr_copy: List[Int32]
    var idx_copy: List[Int32]
    var val_copy: List[Float32]
    var block: List[Int]

    def __init__(out self, source: PythonObject, est: String, context: PythonObject) raises:
        """Admit the exact SciPy CSR `source` (the door read its format)."""
        var nk = host_rest_keys()
        var b = native_loaded_module("builtins")
        self.ptr_copy = List[Int32]()
        self.idx_copy = List[Int32]()
        self.val_copy = List[Float32]()
        self.block = List[Int](length=TSVD_CSR_WORDS, fill=0)
        if host_sparse_format(source) != "csr":
            raise Error("TypeError: " + est + ": the sparse route reads an exact SciPy CSR container")
        var mro = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, py_type(source))
        for i in range(len(mro)):  # driver-loop: refuse sparse finalizers before acquiring storage owners
            if py_get(_pd_type_fields(mro[i]), nk[].k___del__) is not None:
                raise Error("TypeError: sparse storage cannot use Python finalizers")
        var fields = py_call(py_item(py_type(Python.dict()).__dict__, nk[].k_copy), _sparse_fields(source))
        var shape = py_item(fields, nk[].k__shape)
        if py_type(shape) is not b.tuple or len(shape) != 2 or py_type(shape[0]) is not b.int or py_type(shape[1]) is not b.int:
            raise Error("sparse input must have a native two-dimensional shape")
        self.rows = Int(py=shape[0])
        self.cols = Int(py=shape[1])
        if self.rows < 1 or self.cols < 1:
            raise Error("X is empty")
        if self.rows > 2147483646 or self.cols > 2147483647:
            raise Error("ValueError: " + est + ": a sparse X's dimensions must fit int32")
        var data = _sparse_array(py_item(fields, nk[].k_data), 1, context)
        var pointers = _sparse_indices(py_item(fields, nk[].k_indptr), context)
        var indices = _sparse_indices(py_item(fields, nk[].k_indices), context)
        self.owners = Python.list(source, shape, fields, data.owner, pointers.owner, indices.owner)
        if pointers.count != self.rows + 1:
            raise Error("sparse pointer count differs from its shape")
        # the offsets: in place when native contiguous int32, else one narrowed copy
        if pointers.width == 4 and pointers.native and pointers.strides[0] == 4:
            self.ptr = pointers.address
        else:
            self.ptr_copy = List[Int32](length=self.rows + 1, fill=Int32(0))
            self.ptr = Int(self.ptr_copy.unsafe_ptr())
            if not csr_index_words(pointers.address, pointers.strides[0], pointers.width, pointers.native,
                                   self.rows + 1, self.ptr):
                raise Error("ValueError: " + est + ": the sparse route indexes at most 2^31 - 1 stored entries "
                            + "(int32 offsets)")
        self.nnz = Int(_I32P(unsafe_from_address=self.ptr).unsafe_load(self.rows))
        if self.nnz < 0:
            raise Error("ValueError: " + csr_structure_words(CSR_STRUCTURE_OFFSETS, self.rows, self.cols, 0))
        if indices.count < self.nnz or data.count < self.nnz:
            raise Error("ValueError: " + est + ": the CSR indices and data must hold indptr[-1] entries")
        if self.nnz == 0:
            # an all-zero X: one placeholder word gives both buffers a valid address (nothing reads it)
            self.idx_copy = List[Int32](length=1, fill=Int32(0))
            self.val_copy = List[Float32](length=1, fill=Float32(0))
            self.idx = Int(self.idx_copy.unsafe_ptr())
            self.val = Int(self.val_copy.unsafe_ptr())
        else:
            if indices.width == 4 and indices.native and indices.strides[0] == 4:
                self.idx = indices.address
            else:
                self.idx_copy = List[Int32](length=self.nnz, fill=Int32(0))
                self.idx = Int(self.idx_copy.unsafe_ptr())
                if not csr_index_words(indices.address, indices.strides[0], indices.width, indices.native,
                                       self.nnz, self.idx):
                    raise Error("ValueError: " + csr_structure_words(CSR_STRUCTURE_COLUMN, self.rows, self.cols,
                                                                     self.nnz))
            if data.kind == CAST_KIND_FLOAT and data.width == 4 and data.native and data.strides[0] == 4:
                self.val = data.address
            else:
                if data.kind == CAST_KIND_UNSIGNED and data.width == 8:
                    host_sparse_uint64_bound(data.address, 1, self.nnz, 0, data.strides[0], data.native)
                self.val_copy = List[Float32](length=self.nnz, fill=Float32(0))
                self.val = Int(self.val_copy.unsafe_ptr())
                scaler_cast(data.address, self.nnz * data.strides[0], data.strides[0], 1, self.nnz, data.width,
                            data.kind, data.native,
                            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.val))
        # THE STRUCTURE, ONCE, HERE (the kernels index the values and the columns by these words unchecked)
        var structure = csr_structure_code(self.ptr, self.idx, self.rows, self.cols, self.nnz)
        if structure != CSR_STRUCTURE_OK:
            raise Error("ValueError: " + csr_structure_words(structure, self.rows, self.cols, self.nnz))
        self.block[TSVD_CSR_PTR] = self.ptr
        self.block[TSVD_CSR_IDX] = self.idx
        self.block[TSVD_CSR_VAL] = self.val
        self.block[TSVD_CSR_NNZ] = self.nnz
        _ = data^
        _ = pointers^
        _ = indices^

    def request_block(mut self, center: Bool, mean: Int, projection: Int, noise: Int) -> Int:
        """The CSR block's address with the route's words set (it lives as
        long as this admission)."""
        self.block[TSVD_CSR_CENTER] = 1 if center else 0
        self.block[TSVD_CSR_MEAN] = mean
        self.block[TSVD_CSR_PROJECTION] = projection
        self.block[TSVD_CSR_NOISE] = noise
        return Int(self.block.unsafe_ptr())

    def copied(self) -> Bool:
        """The public `input_copied_` of a sparse fit: True when an array of
        the caller's CSR had to be converted (False: all three read in place)."""
        if len(self.ptr_copy) > 0:
            return True
        return self.nnz > 0 and (len(self.idx_copy) > 0 or len(self.val_copy) > 0)

    def keep_alive(self):
        """Name the pins and copies after the RUN call that reads them."""
        _ = self.owners
        _ = len(self.ptr_copy)
        _ = len(self.idx_copy)
        _ = len(self.val_copy)
        _ = len(self.block)
