#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the medical imaging family (`mojolearn.medimg.*`; lane oracle-G1, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_medimg.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/medimg/ differ from what it would write (exit 1 when
any does); with --write it rewrites them. Nothing here is imported by a test or by the product.

References: scipy.ndimage (the version on each file's `reference` line) for binary_erosion / dilation / opening /
closing / fill_holes; skimage.measure.label itself for label and the regions of region_sizes and
get_largest_connected_component_mask (lane oracle-G1b, 2026-12-04: scikit-image 0.26 is now in the oracle
environment; the symmetric Hausdorff cases are also checked against skimage.metrics.hausdorff_distance of the edge
sets); distance_transform_edt (MONAI's get_surface_distance), affine_transform and
map_coordinates. MONAI is not in the environment: compute_dice, compute_iou, get_confusion_matrix,
compute_confusion_matrix_metric, compute_hausdorff_distance, compute_average_surface_distance and
get_largest_connected_component_mask are the float32 numpy transcriptions of monai/metrics (1.4) and
monai/transforms/utils.py, the distances from scipy as MONAI computes them; compute_volume_similarity is SimpleITK's
LabelOverlapMeasures VolumeSimilarity, 2 (|P| - |Y|) / (|P| + |Y|).

The fixture's words (the check checks/native_tests/oracle_medimg.mojo hands them to the host operations table
medimg/host/native.mojo `medimg_native_operation`, the table the door calls for a CPU call, with the medimg/plan.mojo
layout): `op` the MI_OP_* operation; the `in` slots are the float32 inputs in address order; words NP, P0 .. P{NP-1}
the operation's integer words and NF, F0 .. the float64 scalars (as `float`); the outputs, in address order after the
inputs, are compared as float64 (Int64 counts and labels, uint8 masks, float32 values); for MI_OP_LABEL the last
output slot is the returned region count.
"""
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import scipy.ndimage as ndi
import skimage
import skimage.measure
import skimage.metrics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "medimg"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_medimg.py --write"
SCIPY = f"scipy {scipy.__version__}"
SKIMAGE = f"scikit-image {skimage.__version__}"
MONAI = f"numpy {np.__version__} float32 transcription of MONAI 1.4"
MAX_RANK, MAX_OFFSETS = 3, 27
FIN = {"none": 0, "dice": 1, "dice_all": 2, "iou": 3, "iou_all": 4, "volsim": 5}
CM = ["sensitivity", "specificity", "precision", "negative predictive value", "miss rate", "fall out",
      "false discovery rate", "false omission rate", "prevalence threshold", "threat score", "accuracy",
      "balanced accuracy", "f1 score", "matthews correlation coefficient", "fowlkes mallows index",
      "informedness", "markedness"]
MODE = {"nearest": 0, "wrap": 1, "reflect": 2, "mirror": 3, "constant": 4, "grid-wrap": 5, "grid-constant": 6}
EXACT_COUNTS = "integer counts and masks: exact"
F32 = np.float32


#: lane w641 (T12): SciPy's functions served as mojolearn.ndimage.* (moved from medimg; the fixtures stay in this
#: family's directory, the native ops they pin are medimg's)
NDIMAGE = ("binary_fill_holes", "binary_erosion", "binary_dilation", "binary_opening", "binary_closing",
           "affine_transform")


def fx(name, reference, call):
    module = "ndimage" if name in NDIMAGE else "medimg"
    if name in NDIMAGE:
        call = call.replace("medimg." + name, "ndimage." + name, 1)
    return Fixture(FAMILY, "mojolearn." + module + "." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def padded(shape):
    return [1] * (MAX_RANK - len(shape)) + list(shape)


def code(o):
    o = [0] * (MAX_RANK - len(o)) + list(o)
    return (o[0] + 1) * 9 + (o[1] + 1) * 3 + (o[2] + 1)


def conn_offsets(rank, connectivity):
    """skimage's neighbourhood (no centre), the door's order."""
    out = []
    for o0 in (-1, 0, 1):
        for o1 in (-1, 0, 1):
            for o2 in (-1, 0, 1):
                if (rank < 3 and o0 != 0) or (rank < 2 and o1 != 0):
                    continue
                nz = (o0 != 0) + (o1 != 0) + (o2 != 0)
                if 1 <= nz <= connectivity:
                    out.append((o0 + 1) * 9 + (o1 + 1) * 3 + (o2 + 1))
    return out


def structure_offsets(st):
    """scipy's structure (3 per axis) as the door's codes, C order."""
    rank = st.ndim
    out = []
    for idx in np.ndindex(*st.shape):
        if st[idx]:
            out.append(code([i - 1 for i in idx]))
    return out


def region_words(shape, offsets):
    return [len(shape)] + padded(shape) + [len(offsets)] + [offsets[k] if k < len(offsets) else 13
                                                            for k in range(MAX_OFFSETS)]


def call(c, op, ins, ints, floats=()):
    c.op(op)
    for a in ins:
        c.input(np.asarray(a, dtype=np.float32).ravel(), 1)
    c.word("NP", len(ints))
    for i, v in enumerate(ints):
        c.word(f"P{i}", int(v))
    c.word("NF", len(floats))
    for i, v in enumerate(floats):
        c.float(f"F{i}", float(v))
    return c


# ---------------------------------------------------------------- overlap metrics


def onehot_pair(r, b, ch, shape, empty=()):
    yp = (r.random((b, ch) + shape) < 0.4).astype(np.float32)
    y = (r.random((b, ch) + shape) < 0.4).astype(np.float32)
    for (bi, ci, which) in empty:
        (yp if which == "pred" else y)[bi, ci] = 0
        if which == "both":
            yp[bi, ci] = 0
    return yp, y


def counts_of(yp, y, c0):
    b, ch = yp.shape[:2]
    out = []
    for bi in range(b):
        for ci in range(c0, ch):
            p, t = yp[bi, ci].astype(bool), y[bi, ci].astype(bool)
            tp = int((p & t).sum())
            fp = int((p & ~t).sum())
            fn = int((~p & t).sum())
            tn = p.size - tp - fp - fn
            out.append((tp, fp, tn, fn))
    return out


def dice(tp, fp, fn, ignore_empty):
    y_o, p_o = tp + fn, tp + fp
    if y_o > 0:
        return F32(2 * tp) / F32(y_o + p_o)
    if ignore_empty:
        return np.nan
    return F32(1.0) if y_o + p_o <= 0 else F32(0.0)


def iou(tp, fp, fn, ignore_empty):
    y_o = tp + fn
    union = y_o + tp + fp - tp
    if ignore_empty:
        return F32(tp) / F32(union) if y_o > 0 else np.nan
    return F32(tp) / F32(union) if union > 0 else F32(1.0)


def volsim(tp, fp, fn):
    p_o, y_o = tp + fp, tp + fn
    return np.nan if p_o + y_o == 0 else F32(F32(2.0) * F32(p_o - y_o)) / F32(p_o + y_o)


def overlap_case(f, name, yp, y, c0, finish, metric):
    b, ch = yp.shape[:2]
    n = int(np.prod(yp.shape[2:]))
    cnt = counts_of(yp, y, c0)
    c = f.case(name).items(len(cnt))
    call(c, "MI_OP_OVERLAP", [yp, y], [b, ch, c0, n, FIN[finish]])
    c.output(np.array(cnt, dtype=np.float64), 4, 0.0, 0.0)
    if metric is not None:
        c.output([metric(*k) for k in cnt], 1, 0.0, 0.0)
        c.why(EXACT_COUNTS + "; each metric one float32 division of exact integer words, as MONAI's float32 tensors")
    else:
        c.outslot(len(cnt), 1)
        c.why(EXACT_COUNTS + " ([tp, fp, tn, fn] per (batch, channel), MONAI's order)")
    return c


def build_overlap():
    out = []
    r = rng("overlap")
    yp, y = onehot_pair(r, 2, 3, (5, 6), empty=[(0, 1, "truth"), (1, 2, "both")])
    yp3, y3 = onehot_pair(r, 1, 2, (3, 4, 5))
    for name, finish, mk, desc in [
            ("compute_dice", "dice", lambda tp, fp, tn, fn: dice(tp, fp, fn, True), "monai.metrics.compute_dice"),
            ("compute_iou", "iou", lambda tp, fp, tn, fn: iou(tp, fp, fn, True), "monai.metrics.compute_iou"),
            ("get_confusion_matrix", "none", None, "monai.metrics.get_confusion_matrix"),
            ("compute_volume_similarity", "volsim", lambda tp, fp, tn, fn: volsim(tp, fp, fn),
             "SimpleITK LabelOverlapMeasuresImageFilter VolumeSimilarity (y_pred the source)")]:
        ref = SCIPY if False else (MONAI if "monai" in desc else f"numpy {np.__version__} float32 transcription")
        f = fx(name, f"{ref} of {desc}", f"medimg.{name}(y_pred, y, include_background=...)")
        overlap_case(f, "with_background_empty_channels", yp, y, 0, finish, mk)
        overlap_case(f, "without_background", yp, y, 1, finish, mk)
        overlap_case(f, "three_d", yp3, y3, 0, finish, mk)
        if finish in ("dice", "iou"):
            alt = finish + "_all"
            mk_all = ((lambda tp, fp, tn, fn: dice(tp, fp, fn, False)) if finish == "dice"
                      else (lambda tp, fp, tn, fn: iou(tp, fp, fn, False)))
            cc = overlap_case(f, "ignore_empty_false", yp, y, 0, alt, mk_all)
        out.append(f)
    return out


def cm_metric(name, tp, fp, tn, fn):
    tp, fp, tn, fn = F32(tp), F32(fp), F32(tn), F32(fn)
    p, n = tp + fn, fp + tn

    def ratio(num, den):
        return np.nan if den == 0 else F32(num / den)

    def rate(num, den):
        return F32(num / den) if den > 0 else F32(np.nan)
    if name == "sensitivity":
        return ratio(tp, p)
    if name == "specificity":
        return ratio(tn, n)
    if name == "precision":
        return ratio(tp, tp + fp)
    if name == "negative predictive value":
        return ratio(tn, tn + fn)
    if name == "miss rate":
        return ratio(fn, p)
    if name == "fall out":
        return ratio(fp, n)
    if name == "false discovery rate":
        return ratio(fp, fp + tp)
    if name == "false omission rate":
        return ratio(fn, fn + tn)
    if name == "threat score":
        return ratio(tp, tp + fn + fp)
    if name == "accuracy":
        return ratio(tp + tn, p + n)
    if name == "f1 score":
        return ratio(tp * F32(2), tp * F32(2) + fn + fp)
    if name == "matthews correlation coefficient":
        return ratio(tp * tn - fp * fn, np.sqrt(F32((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))
    tpr, tnr = rate(tp, p), rate(tn, n)
    if name == "prevalence threshold":
        return ratio(np.sqrt(F32(tpr * (F32(1) - tnr))) + tnr - F32(1), tpr + tnr - F32(1))
    if name == "balanced accuracy":
        return ratio(tpr + tnr, F32(2))
    ppv = rate(tp, tp + fp)
    if name == "fowlkes mallows index":
        return F32(np.sqrt(F32(ppv * tpr)))
    if name == "informedness":
        return F32(tpr + tnr - F32(1))
    npv = rate(tn, tn + fn)
    return F32(ppv + npv - F32(1))


def build_rates():
    f = fx("compute_confusion_matrix_metric", f"{MONAI} of monai.metrics.compute_confusion_matrix_metric (the 17 "
           "metric names; denominator 0 gives NaN)", "medimg.compute_confusion_matrix_metric(metric_name, cm)")
    r = rng("rates")
    rows = [[int(v) for v in r.integers(0, 50, size=4)] for _ in range(6)]
    rows += [[0, 0, 7, 0], [5, 0, 0, 0], [0, 3, 0, 4], [0, 0, 0, 0]]
    with np.errstate(all="ignore"):
        for k, name in enumerate(CM):
            c = f.case(name.replace(" ", "_")).items(len(rows))
            call(c, "MI_OP_RATES", [np.array(rows, dtype=np.float32)], [len(rows), k])
            c.output([cm_metric(name, *row) for row in rows], 1, 1e-6, 0.0)
            c.why("float32 arithmetic in MONAI's order; the square roots are correctly rounded on both sides, the "
                  "1e-6 relative tolerance covers a product that numpy may evaluate with one rounding fewer; the "
                  "last four rows have zero denominators (NaN)")
    return f


# ---------------------------------------------------------------- surface distances


CROSS = None


def edges_of(mask):
    m = mask.astype(bool)
    return m ^ ndi.binary_erosion(m, structure=ndi.generate_binary_structure(m.ndim, 1), border_value=0)


def side(src_edges, dst_edges, spacing):
    """MONAI get_surface_distance(src, dst): the distances of src's edge voxels to dst's edges."""
    if not dst_edges.any():
        return np.full(int(src_edges.sum()), np.inf)
    if not src_edges.any():
        return np.full(int(dst_edges.sum()), np.inf)
    dis = ndi.distance_transform_edt(~dst_edges, sampling=spacing)
    return dis[src_edges]


def torch_quantile(v, q):
    v = np.sort(v.astype(np.float32))
    n = len(v)
    rank = F32(q) * F32(n - 1)
    lo = int(rank)
    w = F32(rank - F32(lo))
    hi = lo if w == 0 else min(lo + 1, n - 1)
    if np.isinf(v[lo]):
        return float(v[lo])
    d = F32(v[hi] - v[lo])
    return float(F32(v[lo] + w * d) if w < 0.5 else F32(v[hi] - d * F32(F32(1) - w)))


def hausdorff(p_e, t_e, spacing, pct, directed):
    def one(a, b):
        if not a.any() and not b.any():
            return np.nan
        d = side(a, b, spacing)
        if len(d) == 0:
            return np.nan
        return float(np.max(d)) if pct is None else torch_quantile(d, pct / 100.0)
    d0 = one(p_e, t_e)
    if directed:
        return d0
    d1 = one(t_e, p_e)
    if np.isnan(d0) or np.isnan(d1):
        return np.nan
    return max(d0, d1)


def asd(p_e, t_e, spacing, symmetric):
    if not p_e.any() and not t_e.any():
        return np.nan
    d = side(p_e, t_e, spacing)
    if symmetric:
        d = np.concatenate([d, side(t_e, p_e, spacing)])
    return np.nan if len(d) == 0 else float(np.mean(d))


def build_surface():
    out = []
    r = rng("surface")
    shape = (9, 10)
    b, ch = 2, 3
    yp = np.zeros((b, ch) + shape, np.float32)
    y = np.zeros((b, ch) + shape, np.float32)
    for bi in range(b):
        for ci in range(ch):
            for arr in (yp, y):
                cy, cx = r.integers(2, 7), r.integers(2, 8)
                ry, rx = r.integers(1, 4), r.integers(1, 4)
                arr[bi, ci, max(0, cy - ry):cy + ry, max(0, cx - rx):cx + rx] = 1
    y[0, 2] = 0  # truth empty: the pred side's distances are infinite
    yp[1, 1] = 0  # pred empty
    yp[1, 2] = 0
    y[1, 2] = 0  # both empty: NaN
    shape3 = (4, 5, 6)
    yp3 = np.zeros((1, 2) + shape3, np.float32)
    y3 = np.zeros((1, 2) + shape3, np.float32)
    yp3[0, 1, 1:3, 1:4, 2:5] = 1
    y3[0, 1, 0:3, 2:5, 1:4] = 1
    why = ("scipy's EDT in float64 against the native float32 distances (each a float32 square root of an exact sum "
           "of squared spacings): 2e-6 relative; MONAI's rules for empty edges (+inf one side, NaN both)")
    for kind, name, desc in [(0, "compute_hausdorff_distance", "compute_hausdorff_distance"),
                             (1, "compute_average_surface_distance", "compute_average_surface_distance")]:
        f = fx(name, f"{MONAI} of monai.metrics.{desc} with {SCIPY} scipy.ndimage.distance_transform_edt",
               f"medimg.{name}(y_pred, y, include_background=..., spacing=...)")
        variants = ([("max_symmetric", None, 0, 0, (1.0, 1.0)), ("directed", None, 1, 0, (1.0, 1.0)),
                     ("percentile_95_spacing", 95.0, 0, 0, (0.7, 1.3)), ("percentile_50", 50.0, 0, 0, (1.0, 1.0))]
                    if kind == 0 else
                    [("one_sided", None, 0, 0, (1.0, 1.0)), ("symmetric_spacing", None, 0, 1, (0.5, 2.0))])
        for vname, pct, directed, symmetric, sp in variants:
            for c0 in (0, 1):
                want = []
                for bi in range(b):
                    for ci in range(c0, ch):
                        pe, te = edges_of(yp[bi, ci]), edges_of(y[bi, ci])
                        want.append(hausdorff(pe, te, sp, pct, directed) if kind == 0 else
                                    asd(pe, te, sp, symmetric))
                        if kind == 0 and vname == "max_symmetric" and pe.any() and te.any():
                            # the symmetric max of the MONAI edges is skimage's Hausdorff distance of the edge sets
                            sk = skimage.metrics.hausdorff_distance(pe, te, method="standard")
                            assert abs(sk - want[-1]) <= 1e-12 * sk, (sk, want[-1])
                c = f.case(f"{vname}_c0_{c0}").items(len(want))
                spacing = [1.0] * (MAX_RANK - 2) + list(sp)
                call(c, "MI_OP_SURFACE", [yp, y], [b, ch, c0, 2] + padded(shape) + [kind, directed, symmetric],
                     spacing + [-1.0 if pct is None else pct])
                c.output(want, 1, 2e-6, 0.0)
                c.why(why + ("; every non-empty pair equals skimage.metrics.hausdorff_distance of the two edge sets"
                             f" ({SKIMAGE}), checked by the generator" if kind == 0 and vname == "max_symmetric"
                             else ""))
        want = []
        for ci in range(2):
            pe, te = edges_of(yp3[0, ci]), edges_of(y3[0, ci])
            want.append(hausdorff(pe, te, (1.0, 1.0, 1.0), None, 0) if kind == 0 else
                        asd(pe, te, (1.0, 1.0, 1.0), 1))
        c = f.case("three_d").items(2)
        call(c, "MI_OP_SURFACE", [yp3, y3], [1, 2, 0, 3] + padded(shape3) + [kind, 0, 1], [1.0, 1.0, 1.0, -1.0])
        c.output(want, 1, 2e-6, 0.0)
        c.why(why + "; channel 0 is empty on both sides")
        out.append(f)
    return out


# ---------------------------------------------------------------- regions


def skimage_label(img, background, connectivity):
    """skimage.measure.label itself (lane oracle-G1b: scikit-image is now in the oracle environment). The images
    hold small integer values, so they go in as int64 (skimage labels equal values, background excluded)."""
    lab, k = skimage.measure.label(img.astype(np.int64), background=int(background), return_num=True,
                                   connectivity=connectivity)
    return lab.astype(np.int64), int(k)


def blobs(r, shape, p=0.45, values=(1.0,)):
    img = np.zeros(shape, np.float32)
    mask = r.random(shape) < p
    img[mask] = r.choice(values, size=int(mask.sum()))
    return img


def build_label():
    f = fx("label", f"{SKIMAGE} skimage.measure.label(image, background, return_num=True, connectivity)",
           "medimg.label(label_image, background=None, return_num=True, connectivity=...)")
    r = rng("label")
    cases = [("binary_2d_full", blobs(r, (8, 9)), 0.0, 2), ("binary_2d_faces", blobs(r, (8, 9)), 0.0, 1),
             ("multivalue_2d", blobs(r, (7, 8), 0.7, (1.0, 2.0, 3.0)), 0.0, 2),
             ("background_two", blobs(r, (6, 7), 0.8, (1.0, 2.0)), 2.0, 2),
             ("three_d_faces", blobs(r, (4, 5, 6), 0.4), 0.0, 1), ("three_d_full", blobs(r, (4, 5, 6), 0.3), 0.0, 3),
             ("empty", np.zeros((3, 4), np.float32), 0.0, 2), ("one_d", blobs(r, (17,)), 0.0, 1)]
    for name, img, bg, conn in cases:
        lab, k = skimage_label(img, bg, conn)
        c = f.case(name).items(img.size)
        call(c, "MI_OP_LABEL", [img], region_words(img.shape, conn_offsets(img.ndim, conn)) + [1], [bg])
        c.output(lab.astype(np.float64), 1, 0.0, 0.0)
        c.output([float(k)], 1, 0.0, 0.0)
        c.why(EXACT_COUNTS + "; the last slot is the returned region count")
    out = [f]
    f = fx("region_sizes", f"numpy {np.__version__} numpy.bincount of the labels",
           "medimg.region_sizes(label_image)")
    for name, img, bg, conn in cases[:3]:
        lab, k = skimage_label(img, bg, conn)
        sizes = np.bincount(lab.ravel(), minlength=k + 1)
        c = f.case(name).items(img.size)
        call(c, "MI_OP_BINCOUNT", [lab.astype(np.float32)], [lab.size, k + 1])
        c.output(sizes.astype(np.float64), 1, 0.0, 0.0).why(EXACT_COUNTS)
    out.append(f)
    f = fx("get_largest_connected_component_mask", f"{MONAI} of monai.transforms.utils."
           f"get_largest_connected_component_mask (the foreground's {SKIMAGE} skimage.measure.label regions, the "
           "num_components largest)",
           "medimg.get_largest_connected_component_mask(img, connectivity=None, num_components=...)")
    for name, shape, p, conn, keep in [("two_d_one", (9, 10), 0.45, 2, 1), ("two_d_faces_two", (9, 10), 0.5, 1, 2),
                                       ("three_d", (4, 5, 6), 0.35, 3, 1)]:
        for attempt in range(50):
            img = blobs(r, shape, p)
            lab, k = skimage_label(img, 0.0, conn)
            sizes = np.bincount(lab.ravel())[1:]
            top = np.sort(sizes)[::-1]
            if k > keep and len(set(top[:keep + 1])) == keep + 1:  # no tie at the cut
                break
        keep_labels = np.argsort(-sizes, kind="stable")[:keep] + 1
        mask = np.isin(lab, keep_labels).astype(np.float64)
        c = f.case(name).items(img.size)
        call(c, "MI_OP_LARGEST", [img], region_words(shape, conn_offsets(len(shape), conn)) + [keep])
        c.output(mask, 1, 0.0, 0.0).why(EXACT_COUNTS + "; the inputs have no size tie at the cut")
    out.append(f)
    return out


def build_morph():
    out = []
    r = rng("morph")
    full2 = np.ones((3, 3), bool)
    diag = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], bool)
    for name, fn, kind in [("binary_erosion", ndi.binary_erosion, 0), ("binary_dilation", ndi.binary_dilation, 1),
                           ("binary_opening", ndi.binary_opening, 2), ("binary_closing", ndi.binary_closing, 3)]:
        f = fx(name, f"{SCIPY} scipy.ndimage.{name}", f"medimg.{name}(input, structure=..., iterations=..., "
               "border_value=...)")
        for cname, img, st, it, border in [
                ("cross_once", blobs(r, (9, 10), 0.6), None, 1, 0),
                ("full_twice", blobs(r, (9, 10), 0.6), full2, 2, 0),
                ("asymmetric_structure", blobs(r, (8, 9), 0.55), diag, 1, 0),
                ("border_one", blobs(r, (7, 8), 0.7), None, 1, 1),
                ("until_stable", blobs(r, (9, 10), 0.5), None, 0, 0),
                ("three_d", blobs(r, (4, 5, 6), 0.6), None, 1, 0),
                ("non_binary_words", blobs(r, (6, 7), 0.6, (0.5, -2.0, 3.0)), None, 1, 0)]:
            if kind in (2, 3) and border:
                continue  # opening / closing pass border_value to both steps (tested on erosion / dilation)
            structure = ndi.generate_binary_structure(img.ndim, 1) if st is None else st
            kw = {"structure": structure, "iterations": it}
            if kind in (0, 1):
                kw["border_value"] = border
            want = fn(img != 0, **kw).astype(np.float64)
            c = f.case(cname).items(img.size)
            call(c, "MI_OP_MORPH", [img], region_words(img.shape, structure_offsets(structure)) + [kind, it, border])
            c.output(want, 1, 0.0, 0.0).why(EXACT_COUNTS + "; iterations 0 repeats until nothing changes (scipy's "
                                            "iterations < 1); a non-zero word is foreground")
        out.append(f)
    f = fx("binary_fill_holes", f"{SCIPY} scipy.ndimage.binary_fill_holes", "medimg.binary_fill_holes(input, "
           "structure=...)")
    ring = np.zeros((9, 9), np.float32)
    ring[2:7, 2] = ring[2:7, 6] = ring[2, 2:7] = ring[6, 2:7] = 1
    ring[4, 4] = 1
    diag_ring = np.zeros((7, 7), np.float32)
    for k in range(7):
        diag_ring[k, 3 - abs(k - 3) if k <= 3 else k - 3] = 1
        diag_ring[k, 3 + abs(k - 3) if k <= 3 else 9 - k] = 1
    for cname, img, st in [("ring_with_island", ring, None), ("random", blobs(r, (10, 11), 0.55), None),
                           ("diagonal_ring_cross", diag_ring, None), ("diagonal_ring_full", diag_ring, full2),
                           ("three_d", blobs(r, (5, 5, 6), 0.65), None)]:
        structure = ndi.generate_binary_structure(img.ndim, 1) if st is None else st
        want = ndi.binary_fill_holes(img != 0, structure=structure).astype(np.float64)
        c = f.case(cname).items(img.size)
        call(c, "MI_OP_FILL_HOLES", [img], region_words(img.shape, structure_offsets(structure)))
        c.output(want, 1, 0.0, 0.0).why(EXACT_COUNTS)
    out.append(f)
    return out


# ---------------------------------------------------------------- resampling


def resample_words(rank, in_shape, out_shape, order, mode, prefilter):
    return [rank] + padded(in_shape) + padded(out_shape) + [order, MODE[mode], int(prefilter)]


def interp_why(order):
    if order == 0:
        return ("order 0 reads one input word (no coordinate falls on a half, so the rounding rule never decides): "
                "exact up to the float32 coordinate, 1e-6")
    return (f"order {order}: float32 coordinates and weights against scipy's float64: 2e-5 relative + 2e-5 absolute "
            "(values of order 1 to 10)")


def build_affine():
    f = fx("affine_transform", f"{SCIPY} scipy.ndimage.affine_transform (float64)", "medimg.affine_transform(input, "
           "matrix, offset=..., output_shape=..., order=..., mode=..., cval=...)")
    r = rng("affine")
    img = (r.random((9, 11)) * 9.0 + 1.0).astype(np.float32)
    img3 = (r.random((5, 6, 7)) * 9.0 + 1.0).astype(np.float32)
    th = 0.3
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    for name, src, mat, off, oshape, order, mode, cval in [
            ("rotate_linear_constant", img, rot, [1.3, -0.7], (9, 11), 1, "constant", 0.0),
            ("rotate_nearest", img, rot, [1.3, -0.7], (9, 11), 0, "nearest", 0.0),
            ("scale_linear_nearest_mode", img, np.diag([1.3, 0.8]), [-1.1, 0.6], (8, 12), 1, "nearest", 0.0),
            ("shear_linear_reflect", img, np.array([[1.0, 0.25], [0.1, 1.0]]), [-2.2, 1.4], (9, 11), 1, "reflect", 0.0),
            ("shift_linear_mirror", img, np.eye(2), [-2.6, 3.3], (9, 11), 1, "mirror", 0.0),
            ("shift_linear_wrap", img, np.eye(2), [-2.6, 3.3], (9, 11), 1, "grid-wrap", 0.0),
            ("cubic_constant_cval", img, rot, [0.9, -0.4], (9, 11), 3, "constant", 2.5),
            ("three_d_linear", img3, np.array([[1.0, 0.1, 0.0], [0.0, 0.9, 0.1], [0.05, 0.0, 1.1]]), [0.3, -0.4, 0.2],
             (5, 6, 7), 1, "constant", 0.0)]:
        want = ndi.affine_transform(src.astype(np.float64), mat, offset=off, output_shape=oshape, order=order,
                                    mode=mode, cval=cval, prefilter=True)
        rank = src.ndim
        words = np.concatenate([np.asarray(mat, np.float64).ravel(), np.asarray(off, np.float64)])
        c = f.case(name).items(int(np.prod(oshape)))
        call(c, "MI_OP_AFFINE", [src, words], resample_words(rank, src.shape, oshape, order, mode, True), [cval])
        tol = (1e-6, 1e-6) if order == 0 else (2e-5, 2e-5 if order == 1 else 2e-4)
        c.output(want, 1, tol[0], tol[1]).why(interp_why(order) + ("; cubic: the float32 spline prefilter, 2e-4"
                                                                     if order == 3 else ""))
    return f


def build_warp():
    out = []
    f = fx("warp", f"{SCIPY} scipy.ndimage.map_coordinates(image, grid + field) (float64)",
           "medimg.warp(image, displacement_field, order=..., mode=..., cval=...)")
    r = rng("warp")
    img = (r.random((8, 9)) * 9.0 + 1.0).astype(np.float32)
    grid = np.indices(img.shape).astype(np.float64)
    for name, order, mode, cval in [("linear_constant", 1, "constant", 0.0), ("nearest_order0", 0, "nearest", 0.0),
                                    ("linear_reflect", 1, "reflect", 0.0), ("cubic_cval", 3, "constant", 1.5)]:
        field = (r.random((2,) + img.shape) * 3.0 - 1.5)
        field = np.where(np.abs((field % 1.0) - 0.5) < 0.02, field + 0.1, field).astype(np.float32)
        want = ndi.map_coordinates(img.astype(np.float64), grid + field.astype(np.float64), order=order, mode=mode,
                                   cval=cval, prefilter=True)
        c = f.case(name).items(img.size)
        call(c, "MI_OP_WARP", [img, field], resample_words(2, img.shape, img.shape, order, mode, True), [cval])
        tol = (1e-6, 1e-6) if order == 0 else (2e-5, 2e-5 if order == 1 else 2e-4)
        c.output(want, 1, tol[0], tol[1]).why(interp_why(order))
    out.append(f)
    f = fx("compose_displacement_fields", f"{SCIPY} scipy.ndimage.map_coordinates(first, grid + second, order=1, "
           "mode='nearest') + second (the docstring's formula, float64)",
           "medimg.compose_displacement_fields(first, second)")
    for name, shape in [("two_d", (7, 8)), ("three_d", (4, 5, 6))]:
        rank = len(shape)
        first = (r.random((rank,) + shape) * 2.0 - 1.0).astype(np.float32)
        second = (r.random((rank,) + shape) * 4.0 - 2.0).astype(np.float32)
        g = np.indices(shape).astype(np.float64) + second.astype(np.float64)
        want = np.stack([ndi.map_coordinates(first[d].astype(np.float64), g, order=1, mode="nearest")
                         for d in range(rank)]) + second.astype(np.float64)
        c = f.case(name).items(int(np.prod(shape)))
        call(c, "MI_OP_COMPOSE", [first, second], [rank] + padded(shape))
        c.output(want, 1, 2e-5, 2e-5).why(interp_why(1) + "; samples past the edge read the edge value")
    out.append(f)
    return out


BUILDERS = ["overlap", "rates", "surface", "label", "morph", "affine", "warp"]


def build(name):
    got = globals()["build_" + name]()
    return got if isinstance(got, list) else [got]


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each builder is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = [f for group in pool.map(build, BUILDERS) for f in group]
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
