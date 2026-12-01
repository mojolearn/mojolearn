# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The count checks of the table "mojolearn.medimg.v1" (lane nf-medimg, 2026-12-01), shared word for word by the
device table (medimg/native.mojo) and the host one (medimg/host/native.mojo). No GPU import."""
from medimg.plan import (
    MI_OP_OVERLAP, MI_OP_SURFACE, OW_LEN, SW_LEN, SF_LEN,
)

#: The most Float64 scalars one operation carries.
comptime MEDIMG_NATIVE_MAX_FLOATS = 16


def medimg_native_words(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Every operation's address, int and float counts, and no null address."""
    var na = 0
    var np = 0
    var nf = 0
    if op == MI_OP_OVERLAP:
        na = 3
        np = OW_LEN
        nf = 0
    elif op == MI_OP_SURFACE:
        na = 3
        np = SW_LEN
        nf = SF_LEN
    else:
        raise Error("medimg native ABI: unknown operation " + String(op))
    if len(a) != na or len(p) != np or len(f) != nf:
        raise Error("medimg native ABI: operation " + String(op) + " takes " + String(na) + " addresses, "
                    + String(np) + " ints and " + String(nf) + " floats, got " + String(len(a)) + ", "
                    + String(len(p)) + " and " + String(len(f)))
    for i in range(na):  # small-loop(at most a few addresses)
        if a[i] == 0:
            raise Error("medimg native ABI: null address " + String(i))
