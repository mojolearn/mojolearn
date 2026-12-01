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

    3   label           image, labels (Int64    region words + background_set                      background
                        N) (returns the region count)
    4   label max       labels                  N                                                 -
                        (returns the largest label; refuses a negative or non-integral word)
    5   bincount        labels, sizes (Int64 K) N, K                                              -
    6   largest         image, mask (uint8 N)   region words + num_components                     -
    7   fill holes      image, mask (uint8 N)   region words                                      -
    8   morphology      image, mask (uint8 N)   region words + kind, iterations, border_value     -

The REGION WORDS: rank, d0, d1, d2, the neighbourhood's offset count and MI_MAX_OFFSETS offset codes
(medimg/region_body.mojo). Morphology kinds: 0 erosion, 1 dilation, 2 opening, 3 closing; iterations < 1 repeats
until nothing changes.

c0 is the first channel read (0, or 1 for include_background=False); the volumes read are (b, c) for c in [c0, C),
in that order, G = B (C - c0) of them. `kind` 0 is the Hausdorff distance (the maximum, or the `percentile` when it
is not negative), 1 the average surface distance. s0..s2 are the voxel spacings of the padded axes (1 on a padding
axis). The operation returns 0.
"""
from medimg.body import MI_MAX_RANK
from medimg.region_body import MI_MAX_OFFSETS

comptime MI_OP_NUMERIC_MODE = 0
comptime MI_OP_OVERLAP = 1
comptime MI_OP_SURFACE = 2
comptime MI_OP_LABEL = 3
comptime MI_OP_LABEL_MAX = 4
comptime MI_OP_BINCOUNT = 5
comptime MI_OP_LARGEST = 6
comptime MI_OP_FILL_HOLES = 7
comptime MI_OP_MORPH = 8
comptime MI_OPERATIONS = 9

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

# ops 3, 6, 7, 8: the region words
comptime RW_RANK = 0
comptime RW_DIMS = 1  # MI_MAX_RANK padded lengths
comptime RW_NOFF = RW_DIMS + MI_MAX_RANK
comptime RW_OFFS = RW_NOFF + 1  # MI_MAX_OFFSETS codes
comptime RW_COMMON = RW_OFFS + MI_MAX_OFFSETS
comptime RW_BACKGROUND_SET = RW_COMMON  # op 3
comptime LW_LEN = RW_COMMON + 1
comptime LF_BACKGROUND = 0
comptime LF_LEN = 1
comptime RW_NUM_COMPONENTS = RW_COMMON  # op 6
comptime GW_LEN = RW_COMMON + 1
comptime HW_LEN = RW_COMMON  # op 7
comptime RW_KIND = RW_COMMON  # op 8
comptime RW_ITERATIONS = RW_COMMON + 1
comptime RW_BORDER = RW_COMMON + 2
comptime MW_LEN = RW_COMMON + 3
# op 4, 5
comptime BW_N = 0
comptime BW_K = 1
comptime XW_LEN = 1
comptime BW_LEN = 2

comptime MI_MORPH_ERODE = 0
comptime MI_MORPH_DILATE = 1
comptime MI_MORPH_OPEN = 2
comptime MI_MORPH_CLOSE = 3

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
