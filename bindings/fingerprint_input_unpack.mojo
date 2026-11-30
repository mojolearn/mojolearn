# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of one fingerprint matrix (lanes chem-graph-1 and chem-graph-2,
2026-11-29), shared by the fingerprint functions
(bindings/fingerprint_native_door.mojo) and the k-NN estimators on the
fingerprint metrics (bindings/neighbors_fp_knn_door.mojo). Moved out of the
function door so the k-NN door imports only admission helpers it already
holds, not the function door's graph imports."""
from std.python import PythonObject
from bindings.classical_arrays_door import classical_kind
from bindings.admitted_input_unpack import AdmittedBuf, admit_typed, classical_view
from bindings.admitted_bytes_unpack import admit_word_bytes
from neighbors.fp_run import fp_shape_check
from x_neighbors.fp_cells import FP_MINMAX


struct FpInput(Movable):
    """One admitted fingerprint matrix: the buffer that holds it, its rows
    and its width (packed bytes per row for Tanimoto, features for MinMax)."""
    var buf: AdmittedBuf
    var rows: Int
    var width: Int
    # lane chem-graph-4: the admitted dtype ('<f4' counts, '<u1' packed bytes or
    # boolean rows, '<u4' / '<u8' / '<i4' ... integer words); "" where a caller
    # built the input itself. Read only by the SVM fingerprint fit's
    # support_vectors_ (bindings/svm_fp_kernel_door.mojo).
    var typestr: String

    def __init__(out self, var buf: AdmittedBuf, rows: Int, width: Int):
        self.buf = buf^
        self.rows = rows
        self.width = width
        self.typestr = String()

    def __init__(out self, var buf: AdmittedBuf, rows: Int, width: Int, typestr: String):
        self.buf = buf^
        self.rows = rows
        self.width = width
        self.typestr = typestr.copy()


def fp_input(source: PythonObject, metric: Int, caller: String, name: String,
              context: PythonObject) raises -> FpInput:
    """UNPACK of X or Y. Tanimoto keeps the caller's integer words as they
    are (their bytes are the packed bits; no value is converted), MinMax
    reads float32 counts."""
    var view = classical_view(source, context, name)
    if metric == FP_MINMAX:
        var counts = admit_typed(view, "<f4", 2, name, context)
        var n = counts.shape[0]
        var d = counts.shape[1]
        fp_shape_check(caller, n, d, name)
        return FpInput(counts^, n, d, String("<f4"))
    var kind = classical_kind(view, context)
    if kind != "u" and kind != "i":
        if kind == "b" and Int(py=view.itemsize) == 1:
            # lane chem-graph-2: boolean rows, one column per bit (scikit-learn's
            # metric='jaccard' input). A NumPy bool byte is 0 or 1, so the
            # popcounts of the bytes taken as packed words count exactly the
            # columns set in both / either: the same Tanimoto index, no packing
            # step. Reached only where integer words are not given.
            var flags = admit_typed(view, "<u1", 2, name, context)
            var nr = flags.shape[0]
            var nc = flags.shape[1]
            fp_shape_check(caller, nr, nc, name)
            return FpInput(flags^, nr, nc, String("<u1"))
        raise Error("TypeError: " + caller + ": " + name + " must hold bit-packed fingerprints as an integer "
                    "array (numpy.packbits(bits, axis=1) gives uint8 rows; uint32 or uint64 words also serve) "
                    "or boolean rows with one column per bit, got an array of kind '" + kind + "'")
    var item = Int(py=view.itemsize)
    var typestr = "<" + kind + String(item)
    if typestr == "<u8" or typestr == "<i2":
        # smoke-fix-pharm (2026-11-30): words no Array dtype holds (core/native_array_layout.mojo) are borrowed as
        # their bytes, the same packed bits (the popcount reads bytes; the row width below is in bytes either way)
        var raw = admit_word_bytes(view, name, context)
        var rn = raw.shape[0]
        var rb = raw.shape[1]
        fp_shape_check(caller, rn, rb, name)
        # the caller's own column count (words), as every other dtype reports it (n_features_in_, the query
        # width check of the k-NN lifecycle); the width below stays in bytes
        raw.shape[1] = rb // item
        return FpInput(raw^, rn, rb, typestr)
    var words = admit_typed(view, typestr, 2, name, context)
    var n = words.shape[0]
    var nb = words.shape[1] * item
    fp_shape_check(caller, n, nb, name)
    return FpInput(words^, n, nb, typestr)


