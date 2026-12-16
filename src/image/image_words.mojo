# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The count checks of the table "mojolearn.image.v1" (lane image-resample, 2026-11-29), shared word for word by
the device table (image/image_native.mojo) and the host one (image/host/image_native.mojo). No GPU import."""
from image.image_plan import (
    IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER, IMG_OP_PIL, IMG_OP_AREA, IMG_OP_LABELS,
    IMG_OP_PIL_REDUCED, ZW_LEN, ZF_LEN, MW_LEN, SW_LEN, PW_LEN, PF_LEN, AW_LEN, LW_LEN, RW_LEN,
)

#: The most Float64 scalars one operation carries (Pillow's two box corners per axis).
comptime IMAGE_NATIVE_MAX_FLOATS = 16


def image_native_words(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Every operation's address, int and float counts, and no null address."""
    var na = 0
    var np = 0
    var nf = 0
    if op == IMG_OP_ZOOM:
        na = 2
        np = ZW_LEN
        nf = ZF_LEN
    elif op == IMG_OP_MAP_COORDINATES:
        na = 3
        np = MW_LEN
        nf = 1
    elif op == IMG_OP_SPLINE_FILTER:
        na = 2
        np = SW_LEN
        nf = 0
    elif op == IMG_OP_PIL:
        na = 2
        np = PW_LEN
        nf = PF_LEN
    elif op == IMG_OP_AREA:
        na = 2
        np = AW_LEN
        nf = 0
    elif op == IMG_OP_LABELS:
        na = 2
        np = LW_LEN
        nf = 0
    elif op == IMG_OP_PIL_REDUCED:
        na = 2
        np = RW_LEN
        nf = PF_LEN
    else:
        raise Error("image native ABI: unknown operation " + String(op))
    if len(a) != na or len(p) != np or len(f) != nf:
        raise Error("image native ABI: operation " + String(op) + " takes " + String(na) + " addresses, " + String(np)
                    + " ints and " + String(nf) + " floats, got " + String(len(a)) + ", " + String(len(p)) + " and "
                    + String(len(f)))
    for i in range(na):  # small-loop(at most three addresses)
        if a[i] == 0:
            raise Error("image native ABI: null address " + String(i))
