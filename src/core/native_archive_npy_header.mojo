# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The NPY v1.0 header and the npz member order of `mojolearn._serialize`'s
codec (`encode_npy`, `write_npy`, `write_npz`). Python-free.

Moved unchanged from the adapter bindings/archive_npz_door.mojo (lane FS2,
wave 6: `_npz_header`, `_npz_shape_text` and the `sort` of `_npz_write`): the
adapter keeps the admission of the caller's values and the file writes; the
bytes of the header and the order of the members are written here. The ZIP
writer's own header (`archive_prepare_member`, core/native_archive_write.mojo)
is C order only and refuses with its own words; this one carries the
`fortran_order` flag `write_npy` keeps for an F-order block and refuses with
`_serialize._header`'s words.
"""
from std.builtin.sort import sort
from core.native_archive_write import archive_uint


def npy_shape_text(shape: List[Int]) -> String:
    """repr(tuple(shape)): "()", "(3,)", "(3, 2)"."""
    var text = String("(")
    for i in range(len(shape)):  # driver-loop: over the member rank (metadata)
        if i:
            text += ", "
        text += String(shape[i])
    if len(shape) == 1:
        text += ","
    return text + ")"


def npy_header_v1(descr: String, fortran: Bool, shape: List[Int]) raises -> List[UInt8]:
    """The complete NPY v1.0 prefix `_serialize._header` wrote: magic,
    version, little-endian length, the dict and the 64-byte padding."""
    var text = ("{'descr': '" + descr + "', 'fortran_order': " + ("True" if fortran else "False")
                + ", 'shape': " + npy_shape_text(shape) + ", }")
    var body = text.as_bytes()
    var hlen = len(body) + 1
    var padlen = 64 - ((10 + hlen) % 64)
    var total = hlen + padlen
    if total >= 65536:
        raise Error("ValueError: mojolearn: npy header too long for format 1.0")
    var header = List[UInt8](capacity=10 + total)
    header.append(147)
    for byte in [78, 85, 77, 80, 89]:  # "NUMPY"
        header.append(UInt8(byte))
    header.append(1)
    header.append(0)
    archive_uint(header, UInt64(total), 2)
    for byte in body:
        header.append(byte)
    for _ in range(padlen):
        header.append(32)
    header.append(10)
    return header^


def npz_member_order(mut names: List[String]):
    """`write_npz`'s member order: the names sorted (String byte order)."""
    sort(names)
