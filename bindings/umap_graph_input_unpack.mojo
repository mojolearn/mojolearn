# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of the graph `UMAP.fit(X, graph=...)` takes (lane sc-umap-graph-1,
2026-11-28): an exact SciPy CSR container (csr_matrix or csr_array), read
from its stored buffers through its instance dictionary as the other graph
doors read it (bindings/host_sparse_native_door.mojo `_sparse_fields`: no
method of the container runs), or an `(indptr, indices, data)` tuple (the
form of `UMAP.graph_` and `mojolearn.neighbors_graph`). The three vectors are
admitted as C-order int64 offsets, int32 columns and float32 values
(`admit_typed`: borrowed when they already are, else one conversion, a value
outside the type refused). The square shape, the offsets' first and last
words and the vectors' lengths are checked here; every row is checked by the
kernels (umap/supplied_graph_cells.mojo, and the layout's own validation).
Only a fit given `graph=` reaches this file."""
from std.python import PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_get, py_type, py_contains
from bindings.host_sparse_native_door import host_sparse_format, _sparse_fields
from bindings.admitted_input_unpack import AdmittedBuf, admit_typed


struct UmapGraphInput(Movable):
    """The admitted n x n CSR graph: its sizes and the three pinned vectors
    (kept alive by this value through the native call)."""
    var n: Int
    var nnz: Int
    var indptr: AdmittedBuf
    var indices: AdmittedBuf
    var data: AdmittedBuf

    def __init__(out self, n: Int, nnz: Int, var indptr: AdmittedBuf, var indices: AdmittedBuf,
                 var data: AdmittedBuf):
        self.n = n
        self.nnz = nnz
        self.indptr = indptr^
        self.indices = indices^
        self.data = data^


def umap_graph_input(source: PythonObject, context: PythonObject) raises -> UmapGraphInput:
    """The graph argument (module docstring), refused by name when it is
    not a square CSR graph of at least two rows."""
    var b = native_loaded_module("builtins")
    var indptr_obj = PythonObject(None)
    var indices_obj = PythonObject(None)
    var data_obj = PythonObject(None)
    var rows = -1
    var cols = -1
    var format = host_sparse_format(source)
    if format == "csr":
        var fields = _sparse_fields(source)
        var shape = py_get(fields, PythonObject("_shape"))
        if (shape is None or py_type(shape) is not b.tuple or len(shape) != 2
                or not py_contains(fields, PythonObject("indptr")) or not py_contains(fields, PythonObject("indices"))
                or not py_contains(fields, PythonObject("data"))):
            raise Error("TypeError: UMAP graph: the CSR container's stored buffers are not readable")
        rows = Int(py=shape[0])
        cols = Int(py=shape[1])
        indptr_obj = py_get(fields, PythonObject("indptr"))
        indices_obj = py_get(fields, PythonObject("indices"))
        data_obj = py_get(fields, PythonObject("data"))
    elif py_type(source) is b.tuple and len(source) == 3:
        indptr_obj = source[0]
        indices_obj = source[1]
        data_obj = source[2]
    else:
        raise Error("TypeError: UMAP graph must be a SciPy CSR matrix (csr_matrix or csr_array) or an "
                    + "(indptr, indices, data) tuple; got " + String(py_type(source).__name__)
                    + " (convert another sparse format with .tocsr() first)")
    var ip = admit_typed(indptr_obj, "<i8", 1, "graph indptr", context)
    var ix = admit_typed(indices_obj, "<i4", 1, "graph indices", context)
    var dv = admit_typed(data_obj, "<f4", 1, "graph data", context)
    var n = ip.shape[0] - 1
    if rows >= 0 and (rows != cols or rows != n):
        raise Error("ValueError: UMAP graph must be square, n_samples x n_samples, with n_samples + 1 offsets; got "
                    + String(rows) + " x " + String(cols))
    if n < 2:
        raise Error("ValueError: UMAP graph needs at least 2 rows")
    var nnz = ix.shape[0]
    if dv.shape[0] != nnz:
        raise Error("ValueError: UMAP graph indices and data differ in length")
    var offsets = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ip.addr)
    if Int(offsets[0]) != 0 or Int(offsets[n]) != nnz:
        raise Error("ValueError: UMAP graph offsets must start at 0 and end at the stored entry count")
    return UmapGraphInput(n, nnz, ip^, ix^, dv^)
