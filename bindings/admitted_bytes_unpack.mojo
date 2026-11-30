# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of packed-bit words as their bytes (smoke-fix-pharm, 2026-11-30),
shared by the fingerprint functions and estimators
(bindings/fingerprint_input_unpack.mojo) and the Tanimoto-only Gaussian
process kernel (bindings/gp_fp_words_unpack.mojo). Kept out of the shared
admission module (bindings/admitted_input_unpack.mojo, rebuilt by 30
bindings) so only its two users rebuild."""
from std.python import PythonObject
from bindings.admitted_input_unpack import AdmittedBuf, AdmittedTypedPin, admit_view, _typed_borrow_array
from bindings.tensor_view import shape_text


def admit_word_bytes(source: PythonObject, name: String, context: PythonObject) raises -> AdmittedBuf:
    """A 2-D C-contiguous integer array as its bytes ('<u1', rows x columns
    * item size), borrowed with no conversion: words no Array dtype holds
    (uint64, int16; core/native_array_layout.mojo), whose bytes are the
    packed bits. The same borrow `admitted_typed_c` makes for a held dtype."""
    # uint64 words were refused by `admitted_width` ("<u8 is not an Array dtype", L40S smoke of 1a2b017793)
    # although the fingerprint functions document them
    var hold = AdmittedTypedPin()
    var v = admit_view(source, name, context, hold)
    if len(v.shape) != 2:
        raise Error("mojolearn: " + name + " must be 2-D, got " + String(len(v.shape)) + "-D shape "
                    + shape_text(v.shape))
    if v.count() == 0:
        var shape = shape_text(v.shape)
        raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 sample(s) (shape="
                    + shape + ") while a minimum of 1 is required.")
    if not v.c_contig:
        raise Error("TypeError: mojolearn: " + name + " holds " + String(v.itemsize) + "-byte integer words in a "
                    "strided layout; pass them C-contiguous (numpy.ascontiguousarray) or as numpy.packbits bytes")
    var b = v.copy()
    var byte_shape: List[Int] = [v.shape[0], v.shape[1] * v.itemsize]
    b.shape = byte_shape^
    b.strides = List[Int]()
    b.has_strides = False
    b.itemsize = 1
    b.fmt = String("B")
    b.dtype = String("<u1")
    b.is_array = False
    return _typed_borrow_array(b, hold^, String("<u1"), context)
