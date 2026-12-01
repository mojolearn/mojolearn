# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The medical imaging family's operations table "mojolearn.medimg.v1" (lane nf-medimg, 2026-12-01): the typed
words one operation carries, shared by the device table (medimg/native.mojo) and the host one
(medimg/host/native.mojo), so both columns read the same plan. No GPU import.

THE TABLE'S OPERATIONS (addresses, integer words, Float64 scalars). A "volume" below is one (batch, channel) slab of a
MONAI-style one-hot array (B, C, *spatial) of float32 words 0 and 1; the spatial lengths are padded at the FRONT to
three axes (a 2-D image is (1, H, W)), and `rank` (1..3) says how many of them are real.

    op  operation       addresses               ints                                              floats
    0   numeric mode    -                       -                                                 -
    1   overlap         y_pred, y, counts       B, C, c0, N                                       -
                        (Int64, 4 per volume:
                        tp, fp, tn, fn)
    2   surface         y_pred, y, result       B, C, c0, rank, d0, d1, d2, kind, directed,       s0, s1, s2,
                        (Float32, 1 per volume)  symmetric                                         percentile

c0 is the first channel read (0, or 1 for include_background=False); the volumes read are (b, c) for c in [c0, C),
in that order, G = B (C - c0) of them. `kind` 0 is the Hausdorff distance (the maximum, or the `percentile` when it
is not negative), 1 the average surface distance. s0..s2 are the voxel spacings of the padded axes (1 on a padding
axis). The operation returns 0.
"""
from medimg.body import MI_MAX_RANK

comptime MI_OP_NUMERIC_MODE = 0
comptime MI_OP_OVERLAP = 1
comptime MI_OP_SURFACE = 2
comptime MI_OPERATIONS = 3

comptime MEDIMG_NATIVE_ABI_NAME = "mojolearn.medimg.v1"

# op 1, overlap
comptime OW_B = 0
comptime OW_C = 1
comptime OW_C0 = 2
comptime OW_N = 3
comptime OW_LEN = 4

#: The count words of one volume, MONAI `get_confusion_matrix`'s order.
comptime OC_TP = 0
comptime OC_FP = 1
comptime OC_TN = 2
comptime OC_FN = 3
comptime OC_WORDS = 4

# op 2, surface distances
comptime SW_B = 0
comptime SW_C = 1
comptime SW_C0 = 2
comptime SW_RANK = 3
comptime SW_DIMS = 4  # MI_MAX_RANK lengths
comptime SW_KIND = SW_DIMS + MI_MAX_RANK
comptime SW_DIRECTED = SW_KIND + 1
comptime SW_SYMMETRIC = SW_KIND + 2
comptime SW_LEN = SW_KIND + 3
comptime SF_SPACING = 0  # MI_MAX_RANK spacings
comptime SF_PERCENTILE = MI_MAX_RANK
comptime SF_LEN = SF_PERCENTILE + 1

comptime MI_KIND_HAUSDORFF = 0
comptime MI_KIND_AVERAGE = 1


def mi_check_dims(rank: Int, d0: Int, d1: Int, d2: Int) raises:
    """The padded lengths of a volume: positive, padding axes of length 1."""
    if rank < 1 or rank > MI_MAX_RANK:
        raise Error("ValueError: medimg: the spatial rank must be 1 to " + String(MI_MAX_RANK) + ", got "
                    + String(rank))
    if d0 < 1 or d1 < 1 or d2 < 1:
        raise Error("ValueError: medimg: every spatial length must be positive")
    if rank < 3 and d0 != 1:
        raise Error("ValueError: medimg: a padding axis must have length 1")
    if rank < 2 and d1 != 1:
        raise Error("ValueError: medimg: a padding axis must have length 1")
