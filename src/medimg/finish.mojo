# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The scalar finish of the segmentation metrics (lane nf-medimg, 2026-12-01): per volume, from the integer counts
and the per-volume words both columns produce (medimg/seg_device.mojo, medimg/host/seg_host.mojo). One body for every
column: a thread a volume on the device, a loop over the volumes on the host (lane w912: the surface distances finish on the
device too, where they were downloaded and finished on the CPU). Float32 throughout, every operation pinned (image/resample_body.mojo `img_*`): MONAI
computes these ratios in float32 torch arithmetic, and the words below are its formulas over the same counts. No
GPU import.

THE PINNED DECISIONS: Dice and IoU follow MONAI's empty rules (ignore_empty: NaN where the label is empty; else 1.0
when both are empty); a ratio with a zero denominator is NaN (MONAI `compute_confusion_matrix_metric`); the
percentile is torch.quantile's linear form in float32 (rank = q (n - 1) with q = float32(percentile / 100), the lower
index the rank's truncation, the upper its ceiling, the two-branch lerp at weight 0.5); a lower word of +inf gives
+inf; an empty side whose other side is not empty is +inf (MONAI `get_surface_distance` returns one +inf per
voxel of the other side's edges), both empty NaN; the undirected Hausdorff distance is the larger side, NaN when
either is NaN.
"""
from checks.numerics import ftz, identical_sqrt
from image.resample_body import img_add, img_sub, img_mul, img_div
from medimg.body import MiF32Ptr, MiI64Ptr, mi_inf, mi_nan, mi_is_inf
from medimg.plan import OC_TP, OC_FP, OC_TN, OC_FN, OC_WORDS

# compute_confusion_matrix_metric's metrics (MONAI's short names), the door's codes
comptime MI_CM_TPR = 0
comptime MI_CM_TNR = 1
comptime MI_CM_PPV = 2
comptime MI_CM_NPV = 3
comptime MI_CM_FNR = 4
comptime MI_CM_FPR = 5
comptime MI_CM_FDR = 6
comptime MI_CM_FOR = 7
comptime MI_CM_PT = 8
comptime MI_CM_TS = 9
comptime MI_CM_ACC = 10
comptime MI_CM_BA = 11
comptime MI_CM_F1 = 12
comptime MI_CM_MCC = 13
comptime MI_CM_FM = 14
comptime MI_CM_BM = 15
comptime MI_CM_MK = 16


@always_inline
def _mi_is_nan(x: Float32) -> Bool:
    return x != x


@always_inline
def mi_ratio(num: Float32, den: Float32) -> Float32:
    """num / den, NaN where den is 0 (MONAI's `torch.where(denominator != 0, ...)`)."""
    if den == Float32(0):
        return mi_nan()
    return img_div(num, den)


@always_inline
def mi_dice(tp: Int64, fp: Int64, fneg: Int64, ignore_empty: Bool) -> Float32:
    """MONAI DiceHelper.compute_channel: 2 tp / (|y| + |y_pred|) where the label is not empty."""
    var y_o = tp + fneg
    var p_o = tp + fp
    if y_o > 0:
        return img_div(Float32(2 * tp), Float32(y_o + p_o))
    if ignore_empty:
        return mi_nan()
    if y_o + p_o <= 0:
        return Float32(1)
    return Float32(0)


@always_inline
def mi_dice_raw(y_o: Float32, both: Float32, p_o: Int64, ignore_empty: Bool) -> Float32:
    """`mi_dice` where y holds other words than 0 and 1: the sum of y, its sum under the prediction, and the prediction's
    count."""
    var every = img_add(y_o, Float32(p_o))
    if y_o > 0:
        return img_div(img_mul(Float32(2), both), every)
    if ignore_empty:
        return mi_nan()
    return Float32(1) if every <= 0 else Float32(0)


@always_inline
def mi_iou(tp: Int64, fp: Int64, fneg: Int64, ignore_empty: Bool) -> Float32:
    """MONAI compute_iou: tp / (|y| + |y_pred| - tp)."""
    var y_o = tp + fneg
    var union = y_o + tp + fp - tp
    if ignore_empty:
        if y_o > 0:
            return img_div(Float32(tp), Float32(union))
        return mi_nan()
    if union > 0:
        return img_div(Float32(tp), Float32(union))
    return Float32(1)


@always_inline
def mi_volume_similarity(tp: Int64, fp: Int64, fneg: Int64) -> Float32:
    """SimpleITK LabelOverlapMeasures VolumeSimilarity with y_pred as the source: 2 (|P| - |Y|) / (|P| + |Y|);
    NaN when both are empty."""
    var p_o = tp + fp
    var y_o = tp + fneg
    return mi_ratio(img_mul(Float32(2), Float32(p_o - y_o)), Float32(p_o + y_o))


@always_inline
def _mi_rate(num: Float32, den: Float32) -> Float32:
    """MONAI's inner rates of pt / ba / fm / bm / mk: `torch.where(den > 0, num / den, nan)`."""
    if den > Float32(0):
        return img_div(num, den)
    return mi_nan()


@always_inline
def mi_confusion_metric(code: Int, tp: Float32, fp: Float32, tn: Float32, fneg: Float32) -> Float32:
    """MONAI compute_confusion_matrix_metric for one volume's [tp, fp, tn, fn] (float32 words)."""
    var p = img_add(tp, fneg)
    var n = img_add(fp, tn)
    if code == MI_CM_TPR:
        return mi_ratio(tp, p)
    if code == MI_CM_TNR:
        return mi_ratio(tn, n)
    if code == MI_CM_PPV:
        return mi_ratio(tp, img_add(tp, fp))
    if code == MI_CM_NPV:
        return mi_ratio(tn, img_add(tn, fneg))
    if code == MI_CM_FNR:
        return mi_ratio(fneg, p)
    if code == MI_CM_FPR:
        return mi_ratio(fp, n)
    if code == MI_CM_FDR:
        return mi_ratio(fp, img_add(fp, tp))
    if code == MI_CM_FOR:
        return mi_ratio(fneg, img_add(fneg, tn))
    if code == MI_CM_TS:
        return mi_ratio(tp, img_add(img_add(tp, fneg), fp))
    if code == MI_CM_ACC:
        return mi_ratio(img_add(tp, tn), img_add(p, n))
    if code == MI_CM_F1:
        var two_tp = img_mul(tp, Float32(2))
        return mi_ratio(two_tp, img_add(img_add(two_tp, fneg), fp))
    if code == MI_CM_MCC:
        var num = img_sub(img_mul(tp, tn), img_mul(fp, fneg))
        var prod = img_mul(img_mul(img_mul(img_add(tp, fp), img_add(tp, fneg)), img_add(tn, fp)), img_add(tn, fneg))
        return mi_ratio(num, ftz(identical_sqrt(ftz(prod))))
    var tpr = _mi_rate(tp, p)
    var tnr = _mi_rate(tn, n)
    if code == MI_CM_PT:
        var num = img_sub(img_add(ftz(identical_sqrt(ftz(img_mul(tpr, img_sub(Float32(1), tnr))))), tnr),
                          Float32(1))
        return mi_ratio(num, img_sub(img_add(tpr, tnr), Float32(1)))
    if code == MI_CM_BA:
        return mi_ratio(img_add(tpr, tnr), Float32(2))
    var ppv = _mi_rate(tp, img_add(tp, fp))
    if code == MI_CM_FM:
        return mi_ratio(ftz(identical_sqrt(ftz(img_mul(ppv, tpr)))), Float32(1))
    if code == MI_CM_BM:
        return mi_ratio(img_sub(img_add(tpr, tnr), Float32(1)), Float32(1))
    # MI_CM_MK
    var npv = _mi_rate(tn, img_add(tn, fneg))
    return mi_ratio(img_sub(img_add(ppv, npv), Float32(1)), Float32(1))


#: the overlap operation's per-volume finish codes (OW_FINISH; lane cov-nf-d, 2026-12-01)
comptime MI_FIN_NONE = 0
comptime MI_FIN_DICE = 1
comptime MI_FIN_DICE_ALL = 2
comptime MI_FIN_IOU = 3
comptime MI_FIN_IOU_ALL = 4
comptime MI_FIN_VOLSIM = 5
#: the counts themselves as float32 words, OC_WORDS a volume (get_confusion_matrix; lane w912: was a loop of the entry)
comptime MI_FIN_COUNTS = 6


@always_inline
def mi_finish_words(code: Int) -> Int:
    """The float32 words of one volume's finish."""
    return OC_WORDS if code == MI_FIN_COUNTS else 1


@always_inline
def mi_overlap_finish_row(g: Int, code: Int, counts: MiI64Ptr, dst: MiF32Ptr):
    """Volume g's Dice (ignore_empty, or not: _ALL), IoU or volume similarity from its [tp, fp, tn, fn] counts, or those
    counts (the one body of the device finish kernel and the host finish; was a door loop after the download)."""
    if code == MI_FIN_COUNTS:
        for k in range(OC_WORDS):  # small-loop(a volume's four counts)
            dst[unsafe_offset=OC_WORDS * g + k] = Float32(counts[unsafe_offset=OC_WORDS * g + k])
        return
    var tp = counts[unsafe_offset=OC_WORDS * g + OC_TP]
    var fp = counts[unsafe_offset=OC_WORDS * g + OC_FP]
    var fneg = counts[unsafe_offset=OC_WORDS * g + OC_FN]
    if code == MI_FIN_DICE or code == MI_FIN_DICE_ALL:
        dst[unsafe_offset=g] = mi_dice(tp, fp, fneg, code == MI_FIN_DICE)
    elif code == MI_FIN_IOU or code == MI_FIN_IOU_ALL:
        dst[unsafe_offset=g] = mi_iou(tp, fp, fneg, code == MI_FIN_IOU)
    else:
        dst[unsafe_offset=g] = mi_volume_similarity(tp, fp, fneg)


@always_inline
def mi_rates_row(r: Int, code: Int, src: MiF32Ptr, dst: MiF32Ptr):
    """Row r of compute_confusion_matrix_metric: the rate of the row's [tp, fp, tn, fn] words (the one body of the
    device kernel and the host task; lane cov-nf-d, 2026-12-01)."""
    var o = OC_WORDS * r
    dst[unsafe_offset=r] = mi_confusion_metric(code, src[unsafe_offset=o + OC_TP], src[unsafe_offset=o + OC_FP], src[unsafe_offset=o + OC_TN], src[unsafe_offset=o + OC_FN])


# ---------------------------------------------------------------------------------------------------- distances


@always_inline
def mi_percentile_rank(n: Int, q: Float32, mut lo: Int, mut hi: Int, mut w: Float32):
    """torch.quantile's ranks of an n-word sorted vector at q (float32): rank = q (n - 1), lo its truncation, hi its
    ceiling, w = rank - lo."""
    var rank = img_mul(q, Float32(n - 1))
    lo = Int(rank)
    w = img_sub(rank, Float32(lo))
    hi = lo if w == Float32(0) else min(lo + 1, n - 1)


@always_inline
def mi_lerp(below: Float32, above: Float32, w: Float32) -> Float32:
    """torch.lerp(below, above, w): below + w (above - below) for w < 0.5, else above - (above - below) (1 - w);
    +inf when the lower word is +inf (the pinned rule for a side whose distances are all infinite)."""
    if mi_is_inf(below):
        return below
    var diff = img_sub(above, below)
    if w < Float32(0.5):
        return img_add(below, img_mul(w, diff))
    return img_sub(above, img_mul(diff, img_sub(Float32(1), w)))


@always_inline
def mi_side_value(n_self: Int64, n_other: Int64, value: Float32) -> Float32:
    """One direction's distance: `value` (its maximum or percentile) when it has sampled voxels; +inf when only
    the other side has edges; NaN when neither has."""
    if n_self > 0:
        return value
    if n_other > 0:
        return mi_inf()
    return mi_nan()


@always_inline
def mi_hausdorff_finish(v0: Float32, v1: Float32, directed: Bool) -> Float32:
    if directed:
        return v0
    if _mi_is_nan(v0) or _mi_is_nan(v1):
        return mi_nan()
    if v1 > v0 or mi_is_inf(v1):
        return v1
    return v0


@always_inline
def mi_average_finish(n0: Int64, n1: Int64, s0: Float32, s1: Float32, symmetric: Bool) -> Float32:
    """MONAI's mean of the pred->label distances (and, when symmetric, the label->pred ones after them): the sums
    in side order over the counts; a side with no voxels but an other side with some counts the other's voxels at
    +inf."""
    var e0 = n0
    var t0 = s0
    if n0 == 0 and n1 > 0:
        e0 = n1
        t0 = mi_inf()
    var total_n = e0
    var total = t0
    if symmetric:
        var e1 = n1
        var t1 = s1
        if n1 == 0 and n0 > 0:
            e1 = n0
            t1 = mi_inf()
        total_n = e0 + e1
        total = t1 if e0 == 0 else (t0 if e1 == 0 else img_add(t0, t1))
    if total_n == 0:
        return mi_nan()
    return img_div(total, Float32(total_n))


@always_inline
def mi_surface_finish(hausdorff: Bool, flag: Bool, n0: Int64, n1: Int64, s0: Float32, s1: Float32, v0: Float32,
                      v1: Float32) -> Float32:
    """A volume's surface distance from its two sides' counts n, sums s and distances v: the Hausdorff distance (`flag`:
    directed) of the distances, or the average (`flag`: symmetric) of the sums over the counts. The one body of the device's
    finish kernel and the host's finish (lane w912)."""
    if hausdorff:
        return mi_hausdorff_finish(mi_side_value(n0, n1, v0), mi_side_value(n1, n0, v1), flag)
    return mi_average_finish(n0, n1, s0, s1, flag)
