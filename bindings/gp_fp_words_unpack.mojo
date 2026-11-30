# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of bit-packed fingerprint words for the Gaussian process (lane
api-gaps-nn, 2026-11-29; audit-api OPEN 2).

`gp_fp_words_source(fields, source, context)` returns the X a GP admission
goes on with: `source` itself, unless `source` is an ndarray or a mojolearn
Array of UNSIGNED integer words AND every leaf of the model's kernel that
reads features is a `TanimotoKernel` (the tree's other nodes being constants,
white noise, sums and products). Then the words are the packed bits of the
fingerprints, as `tanimoto_similarity` and `SVC(kernel="tanimoto")` read them
(bindings/fingerprint_input_unpack.mojo), and the result is a new float32
C-order array with one 0 / 1 column per bit: byte `b` of a row gives columns
`8 b .. 8 b + 7`, most significant bit first (`numpy.unpackbits(.., axis=1)`
of the row's bytes in memory order), so a fit and a query on the same bytes
read the same columns whatever the word width.

Signed integer words stay counts (the continuous Tanimoto similarity), and a
kernel with any other feature-reading leaf (RBF, Matern, MinMax) reads
unsigned words as counts too, as before: only a Tanimoto-only tree, whose
similarity on packed words means their bits, unpacks.

Cost for every other caller: one exact-type test and, for an array, one
dtype kind read per public call (once, outside every loop); the kernel tree
is walked only for unsigned input. The unpack itself is one parallel pass
over the rows (row-independent, across the host's cores).
"""
from std.python import PythonObject
from bindings.classical_arrays_door import classical_is_array, classical_numpy, classical_kind, classical_address
from bindings.classical_keys_unpack import classical_keys
from bindings.admitted_input_unpack import admit_typed, classical_view
from bindings.admitted_bytes_unpack import admit_word_bytes
from bindings.family_common_pack import family_array
from bindings.archive_schema_native_door import _schema_kernel_layouts
from bindings.gp_kernel_public_native_door import gp_kernel_native_nodes
from bindings.gp_keys_unpack import gp_keys
from bindings.py_balanced import py_item, py_get, py_type, py_contains
from std.python import Python
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

# the GP_K_* node codes (gaussian_process/gp_binding_entries.mojo:194, mirrored in _gp_impl.py)
comptime _GP_K_CONST = 0
comptime _GP_K_WHITE = 1
comptime _GP_K_SUM = 4
comptime _GP_K_PROD = 5
comptime _GP_K_TANIMOTO = 6


def _gp_tanimoto_only(fields: PythonObject, context: PythonObject) raises -> Bool:
    """True when the model's kernel has a TanimotoKernel leaf and no other
    feature-reading leaf (only constants, white noise, sums and products
    beside it)."""
    var nk = gp_keys()
    # The constructor's `kernel` first (smoke2-trees-neighbors, 2026-11-30): the public fit admits X
    # (providers/python/gp_public_lifecycle_pyapi_door.mojo) before the fit owner's validation writes `_kernel`,
    # so a first fit on packed words read them as counts (n_features_in_ 16 for 128 bits, L40S smoke of
    # 79542eaaa0); a refit after set_params(kernel=...) reads the new tree, not the last fit's. None is the
    # default kernel (not Tanimoto-only); a load writes both fields (bindings/host_archive_native_door.mojo).
    # `_kernel` is read only when the constructor field is absent.
    var kernel = PythonObject(None)
    if py_contains(fields, nk[].k_kernel):
        kernel = py_get(fields, nk[].k_kernel)
    else:
        kernel = py_get(fields, nk[].k__kernel)
    if kernel is None:
        return False
    var table = py_item(context, nk[].k_family_gp_kernel_nodes)
    _schema_kernel_layouts(table)
    var nodes = gp_kernel_native_nodes(kernel, table)
    var tanimoto = False
    for i in range(len(nodes)):  # driver-loop: over the kernel tree's nodes (model structure)
        var kind = Int(py=nodes[i].kind)
        if kind == _GP_K_TANIMOTO:
            tanimoto = True
        elif kind != _GP_K_CONST and kind != _GP_K_WHITE and kind != _GP_K_SUM and kind != _GP_K_PROD:
            return False
    return tanimoto


def _gp_unpack_bits(src: Int, n: Int, nbytes: Int, dst: Int):
    """Row r's `nbytes` bytes at `src` as 8 * nbytes float32 0 / 1 values at
    `dst` (most significant bit first), rows split across the host's cores."""
    var width = 8 * nbytes
    var tasks = host_predict_task_count_work(n, n * width)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm src, imm dst, imm n, imm nbytes, imm width, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
        var out = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        for r in range(lo, hi):
            for b in range(nbytes):
                var v = Int(bytes[r * nbytes + b])
                var base = r * width + 8 * b
                for j in range(8):
                    out[base + j] = Float32((v >> (7 - j)) & 1)

    host_parallelize(_rows, tasks)


def gp_fp_words_source(fields: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """The X a GP admission goes on with (see the module note)."""
    var ck = classical_keys()
    var array = classical_is_array(source, context)
    if not array and not (classical_numpy(context) and py_type(source) is py_item(context, ck[].k_ndarray)):
        return source
    if classical_kind(source, context) != "u":
        return source
    if not _gp_tanimoto_only(fields, context):
        return source
    var view = classical_view(source, context, "X")
    var item = Int(py=view.itemsize)
    # smoke-fix-pharm (2026-11-30): uint64 words, which no Array dtype holds ("<u8 is not an Array dtype"), are
    # borrowed as their bytes (the bits are read byte by byte below either way)
    var words = admit_word_bytes(view, "X", context) if item == 8 else admit_typed(view, "<u" + String(item), 2, "X",
                                                                                    context)
    var n = words.shape[0]
    var nbytes = words.shape[1] if item == 8 else words.shape[1] * item
    var out = family_array(Python.tuple(n, 8 * nbytes), "<f4", context)
    if n > 0 and nbytes > 0:
        _gp_unpack_bits(words.addr, n, nbytes, Int(py=classical_address(out)))
    _ = words^  # the admitted words stay alive through the pass above
    return out
