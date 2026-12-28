# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The count checks of the table "mojolearn.medimg.v1" (lane nf-medimg, 2026-12-01), shared word for word by the
device table (medimg/native.mojo) and the host one (medimg/host/native.mojo). No GPU import."""
from medimg.plan import (
    MI_OP_OVERLAP, MI_OP_SURFACE, MI_OP_LABEL, MI_OP_LABEL_MAX, MI_OP_BINCOUNT, MI_OP_LARGEST, MI_OP_FILL_HOLES,
    MI_OP_MORPH, OW_LEN, OW_MAPS_LEN, SW_LEN, SW_METRIC_LEN, SF_LEN, LW_LEN, LF_LEN, XW_LEN, BW_LEN, GW_LEN, HW_LEN, MW_LEN, MI_OP_REGISTER,
    MI_OP_DEMONS, MI_OP_AFFINE, MI_OP_WARP, MI_OP_COMPOSE, GR_LEN, GF_LEN, DW_LEN, DW_RANK, DF_LEN, AW_LEN, AF_LEN, CW_LEN,
    MI_OP_RATES, KW_LEN, RA_LEN, RA_HISTORY, MI_OP_LABEL_ANY, MI_OP_FILL_ANY,
)

#: The most Float64 scalars one operation carries.
comptime MEDIMG_NATIVE_MAX_FLOATS = 16


def medimg_native_words(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Every operation's address, int and float counts, and no null address."""
    var na = 0
    var np = 0
    var nf = 0
    var required = -1  # the addresses that may not be 0 (all of them unless an operation names fewer)
    if op == MI_OP_OVERLAP:
        na = 4
        np = OW_MAPS_LEN if len(p) == OW_MAPS_LEN else OW_LEN
        nf = 0
    elif op == MI_OP_SURFACE:
        na = 3
        np = SW_METRIC_LEN if len(p) == SW_METRIC_LEN else SW_LEN
        nf = SF_LEN
    elif op == MI_OP_LABEL:
        na = 2
        np = LW_LEN
        nf = LF_LEN
    elif op == MI_OP_LABEL_MAX:
        na = 1
        np = XW_LEN
        nf = 0
    elif op == MI_OP_BINCOUNT:
        na = 2
        np = BW_LEN
        nf = 0
    elif op == MI_OP_LARGEST:
        na = 2
        np = GW_LEN
        nf = 0
    elif op == MI_OP_FILL_HOLES:
        na = 2
        np = HW_LEN
        nf = 0
    elif op == MI_OP_MORPH:
        na = 2
        np = MW_LEN
        nf = 0
    elif op == MI_OP_REGISTER:
        na = RA_LEN
        np = GR_LEN
        nf = GF_LEN
        required = RA_HISTORY  # return_history's metric per step: 0 when not asked
    elif op == MI_OP_DEMONS:
        na = 4
        np = DW_LEN
        nf = p[DW_RANK] if len(p) == DW_LEN and len(f) > DF_LEN else DF_LEN
    elif op == MI_OP_AFFINE or op == MI_OP_WARP:
        na = 3
        np = AW_LEN
        nf = AF_LEN
    elif op == MI_OP_COMPOSE:
        na = 3
        np = CW_LEN
        nf = 0
    elif op == MI_OP_RATES:
        na = 2
        np = KW_LEN
        nf = 0
    elif op == MI_OP_LABEL_ANY or op == MI_OP_FILL_ANY:
        na = 2
        np = max(len(p), 2)  # as many as the array's rank and the structure make (image/ndi_label.mojo)
        nf = 0
    else:
        raise Error("medimg native ABI: unknown operation " + String(op))
    if len(a) != na or len(p) != np or len(f) != nf:
        raise Error("medimg native ABI: operation " + String(op) + " takes " + String(na) + " addresses, "
                    + String(np) + " ints and " + String(nf) + " floats, got " + String(len(a)) + ", "
                    + String(len(p)) + " and " + String(len(f)))
    if required < 0:
        required = na
    for i in range(required):  # small-loop(at most a few addresses): the optional trailing ones may be 0
        if a[i] == 0:
            raise Error("medimg native ABI: null address " + String(i))
