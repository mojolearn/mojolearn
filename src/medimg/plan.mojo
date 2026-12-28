# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The medical imaging family's operations table "mojolearn.medimg.v1" (lane nf-medimg, 2026-12-01): the typed
words one operation carries, shared by the device table (medimg/native.mojo) and the host one
(medimg/host/native.mojo), so both columns read the same plan. No GPU import.

THE TABLE'S OPERATIONS (addresses, integer words, Float64 scalars). A "volume" below is one (batch, channel) slab of a
MONAI-style one-hot array (B, C, *spatial) of float32 words 0 and 1; the spatial lengths are padded at the FRONT to
three axes (a 2-D image is (1, H, W)), and `rank` (1..3) says how many of them are real.

    op  operation       addresses               ints                                              floats
    0   numeric mode    -                       -                                                 -
    1   overlap         y_pred, y, counts,      B, C, c0, N, finish code (MI_FIN_*)              -
                        metric (B x C words)
                        (Int64, 4 per volume:
                        tp, fp, tn, fn)
    2   surface         y_pred, y, result       B, C, c0, rank, d0, d1, d2, kind, directed,       s0, s1, s2,
                        (Float32, 1 per volume)  symmetric [, metric]                              percentile

    3   label           image, labels (Int64    region words + background_set (0, 1, or 2:         background
                        N; Int32 N for 2)       MI_LABEL_FEATURES, scipy.ndimage's label)
                        (returns the region count)
    4   label max       labels                  N                                                 -
                        (returns the largest label; refuses a negative or non-integral word)
    5   bincount        labels, sizes (Int64 K) N, K                                              -
    6   largest         image, mask (uint8 N)   region words + num_components                     -
    7   fill holes      image, mask (uint8 N)   region words                                      -
    8   morphology      image, mask (uint8 N)   region words + kind, iterations, border_value     -

    9   register        fixed, moving, initial  rank, fixed d0..d2, moving d0..d2, transform,     learning_rate,
                        parameters, result      metric, levels, iterations, shrink[MI_MAX_LEVELS]  sigma[MI_MAX_LEVELS]
                        (matrix rank^2 then
                        offset rank), metric
                        per level
    10  demons          fixed, moving, initial  rank, d0..d2, iterations, has_initial              sigma, or one an axis
                        field (or any address
                        when none), field
    11  affine          input, matrix and       rank, input d0..d2, output d0..d2, order, mode,    cval
                        offset, output          prefilter
    12  warp            input, field, output    rank, input d0..d2, output d0..d2, order, mode,    cval
                                                prefilter
(orders 0 and 1 gather in place; orders 2 to 5 hand the mapped coordinates to the image family's map_coordinates
operation, which runs the spline prefilter first)
    13  compose         first, second, output   rank, d0..d2                                      -
    14  rates           counts (Float32 4 per   rows, metric code (medimg/finish.mojo MI_CM_*)     -
                        row), result (Float32
                        1 per row)
    15  label, any      array, labels (int32)   image/ndi_label.mojo `ndi_label_words`            -
        dimensions
    16  fill holes, any image, mask (uint8 N)   image/ndi_label.mojo `ndi_fill_words`             -
        structure
(15 and 16 serve ndimage's calls that 3 and 7 do not hold: more than three dimensions, a structure of other lengths, an
origin, some of the axes; 15 returns the number of features)

The REGION WORDS: rank, d0, d1, d2, the neighbourhood's offset count and MI_MAX_OFFSETS offset codes
(medimg/region_body.mojo). Morphology kinds: 0 erosion, 1 dilation, 2 opening, 3 closing; iterations < 1 repeats
until nothing changes.

c0 is the first channel read (0, or 1 for include_background=False); the volumes read are (b, c) for c in [c0, C),
in that order, G = B (C - c0) of them. `kind` 0 is the Hausdorff distance (the maximum, or the `percentile` when it
is not negative), 1 the average surface distance. s0..s2 are the voxel spacings of the padded axes (1 on a padding
axis). The operation returns 0.
"""
from checks.numerics import identical_mul64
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
comptime MI_OP_REGISTER = 9
comptime MI_OP_DEMONS = 10
comptime MI_OP_AFFINE = 11
comptime MI_OP_WARP = 12
comptime MI_OP_COMPOSE = 13
comptime MI_OP_RATES = 14
comptime MI_OP_LABEL_ANY = 15
comptime MI_OP_FILL_ANY = 16
comptime MI_OPERATIONS = 17

comptime MEDIMG_NATIVE_ABI_NAME = "mojolearn.medimg.v1"

# op 1, overlap
comptime OW_B = 0
comptime OW_C = 1
comptime OW_C0 = 2
comptime OW_N = 3
#: the per-volume finish of the counts in the same operation (lane cov-nf-d, 2026-12-01; medimg/finish.mojo
#: MI_FIN_*): 0 none (get_confusion_matrix), else the metric written to the fourth address
comptime OW_FINISH = 4
comptime OW_LEN = 5
#: compute_dice's three words more: the bits OM_* (medimg/body.mojo) and each side's own channel count (MONAI reads each side by
#: its own; OW_C is one past the last class counted). A request without them has two one-hot sides of OW_C channels, each word
#: 0 or 1
comptime OW_MAPS = 5
comptime OW_PRED_C = 6
comptime OW_TRUE_C = 7
comptime OW_MAPS_LEN = 8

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
#: one word more: distance_metric (image/ndi_distance.mojo NDI_EUCLIDEAN, NDI_TAXICAB, NDI_CHESSBOARD). A request without it is
#: Euclidean; the other two count elements and read no spacing
comptime SW_METRIC = SW_LEN
comptime SW_METRIC_LEN = SW_METRIC + 1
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
#: op 3's word for scipy.ndimage.label (lane w912): every element that is not 0 joins its neighbours that are not, whatever
#: their values, and the labels are int32 (the entry made a mask on the host before the operation and narrowed after it)
comptime MI_LABEL_FEATURES = 2
#: where in an operation's word the device table reads which of its addresses are device memory (bit k: address k)
comptime MI_LENT_SHIFT = 8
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

#: The most pyramid levels of one registration.
comptime MI_MAX_LEVELS = 8
# op 9, register
comptime GR_RANK = 0
comptime GR_FIX = 1  # MI_MAX_RANK padded lengths
comptime GR_MOV = GR_FIX + MI_MAX_RANK
comptime GR_TRANSFORM = GR_MOV + MI_MAX_RANK
comptime GR_METRIC = GR_TRANSFORM + 1
comptime GR_LEVELS = GR_TRANSFORM + 2
comptime GR_ITERATIONS = GR_TRANSFORM + 3
comptime GR_SHRINK = GR_TRANSFORM + 4  # MI_MAX_LEVELS factors
comptime GR_LEN = GR_SHRINK + MI_MAX_LEVELS
comptime GF_LR = 0
comptime GF_SIGMA = 1  # MI_MAX_LEVELS sigmas
comptime GF_LEN = GF_SIGMA + MI_MAX_LEVELS
#: op 9's addresses, THE one definition the count check (medimg/words.mojo), both columns' bodies and every caller
#: read (lane w611, 2026-12-22: task T17 added the sixth address to the check and two callers by hand; the registration
#: checks were not moved and the check refused the public call's 0 for history not asked as a null address)
comptime RA_FIXED = 0
comptime RA_MOVING = 1
comptime RA_INIT = 2
comptime RA_RESULT = 3
comptime RA_VALUES = 4
#: optional (0: return_history not asked; nothing written): levels x iterations float32, every step's metric
comptime RA_HISTORY = 5
comptime RA_LEN = RA_HISTORY + 1
# op 10, demons
comptime DW_RANK = 0
comptime DW_DIMS = 1
comptime DW_ITERATIONS = DW_DIMS + MI_MAX_RANK
comptime DW_HAS_INIT = DW_ITERATIONS + 1
comptime DW_LEN = DW_HAS_INIT + 1
comptime DF_LEN = 1  # one sigma for every axis; a request may give one an axis, in the array's order (DW_RANK of them)
# ops 11, 12
comptime AW_RANK = 0
comptime AW_IN = 1
comptime AW_OUT = AW_IN + MI_MAX_RANK
comptime AW_ORDER = AW_OUT + MI_MAX_RANK
comptime AW_MODE = AW_ORDER + 1
comptime AW_PREFILTER = AW_MODE + 1
comptime AW_LEN = AW_PREFILTER + 1
comptime AF_CVAL = 0
comptime AF_LEN = 1
# op 13
comptime CW_RANK = 0
comptime CW_DIMS = 1
comptime CW_LEN = CW_DIMS + MI_MAX_RANK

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


#: The squared distances of a call stay below this (2^61; a rounded weight's half steps aside), so that no sum of
#: image/ndi_distance.mojo `ndi_envelope_line` leaves an int64.
comptime _SQUARES_REACH = Float64(2305843009213693952.0)


struct MiSquares(Movable):
    """The squared distances of one surface call as WHOLE NUMBERS: a step of k elements along axis a counts
    weights[a] k^2, and a distance is `root` times the square root of the sum. One spacing on every real axis: the
    weights are 1 and `root` is the spacing. Otherwise weights[a] = (spacing[a] / root)^2 with `root` the power of two
    that leaves them no fraction, or, where int64 words cannot hold that, the most bits they can (at least 59 for the
    array's own diagonal): rounded once, here, the same for every element and every column. Formed once per call."""
    var weights: List[Int]
    var root: Float32
    var wide: Bool  # the words are int64, not int32

    def __init__(out self, f: List[Float64], dims: List[Int]):
        """`f`: the call's floats (SF_SPACING); `dims`: the padded lengths."""
        self.weights = List[Int](length=MI_MAX_RANK, fill=1)
        var most = Float64(0)
        var least = Float64(0)
        for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK axes)
            if dims[a] > 1:
                least = f[SF_SPACING + a] if most == 0.0 else min(least, f[SF_SPACING + a])
                most = max(most, f[SF_SPACING + a])
        var root = most if most > 0.0 else Float64(1)
        if least != most and most - most == 0.0:
            root = Float64(1)
            while most >= 2.0 * root:  # small-loop(a power of two up to the largest spacing)
                root *= 2.0
            while most < root:  # small-loop(a power of two down to it)
                root *= 0.5
            var squares = List[Float64](length=MI_MAX_RANK, fill=Float64(0))
            var reach = Float64(0)
            for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK axes)
                if dims[a] > 1:
                    var share = f[SF_SPACING + a] / root
                    squares[a] = identical_mul64(share, share)
                    reach += identical_mul64(squares[a], identical_mul64(Float64(dims[a] - 1), Float64(dims[a] - 1)))
            var unit = Float64(1)
            while identical_mul64(reach, unit) >= _SQUARES_REACH:  # small-loop(a power of four)
                unit *= 0.25
                root *= 2.0
            while identical_mul64(reach, 4.0 * unit) < _SQUARES_REACH:  # small-loop(a power of four)
                unit *= 4.0
                root *= 0.5
            var spare = True
            for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK axes)
                if dims[a] > 1:
                    self.weights[a] = max(Int(identical_mul64(squares[a], unit) + 0.5), 1)
                    spare = spare and self.weights[a] % 4 == 0
            while spare:  # small-loop(the factors of four all the weights share: at most 30)
                root *= 2.0
                for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK axes)
                    if dims[a] > 1:
                        self.weights[a] = self.weights[a] // 4
                        spare = spare and self.weights[a] % 4 == 0
        self.root = Float32(root)
        var across = 0
        for a in range(MI_MAX_RANK):  # small-loop(MI_MAX_RANK axes)
            across += self.weights[a] * ((dims[a] - 1) * (dims[a] - 1))
        self.wide = across > 2147483647


struct MedimgRegion(Movable):
    """The region words of one call (ops 3, 6, 7, 8 above), the offsets as a host list. The one admission of the
    CPU column (medimg/host/region_host.mojo `_HostRegion`) and the device column (medimg/region_device.mojo
    `_Region`), which carried byte-identical `__init__` bodies until lane dedup-core (2026-12-10); both keep their
    old names as comptime names of this struct. Once per call."""
    var rank: Int
    var d0: Int
    var d1: Int
    var d2: Int
    var n: Int
    var n_off: Int
    var offs: List[Int32]

    def __init__(out self, p: List[Int]) raises:
        self.rank = p[RW_RANK]
        self.d0 = p[RW_DIMS]
        self.d1 = p[RW_DIMS + 1]
        self.d2 = p[RW_DIMS + 2]
        mi_check_dims(self.rank, self.d0, self.d1, self.d2)
        self.n = self.d0 * self.d1 * self.d2
        self.n_off = p[RW_NOFF]
        if self.n_off < 0 or self.n_off > 27:
            raise Error("medimg native ABI: invalid neighbourhood size " + String(self.n_off))
        self.offs = List[Int32](length=max(self.n_off, 1), fill=Int32(13))
        for k in range(self.n_off):  # small-loop(at most MI_MAX_OFFSETS codes)
            var code = p[RW_OFFS + k]
            if code < 0 or code > 26:
                raise Error("medimg native ABI: invalid offset code " + String(code))
            self.offs[k] = Int32(code)

    def offs_addr(self) -> Int:
        return Int(self.offs.unsafe_ptr())

# op 14, rates (compute_confusion_matrix_metric; lane cov-nf-d, 2026-12-01)
comptime KW_ROWS = 0
comptime KW_CODE = 1
comptime KW_LEN = 2
