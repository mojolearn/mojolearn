# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nf-medimg's IDENTITY LANES (2026-12-01): mojolearn.medimg (medimg/body.mojo, the device column
# medimg/seg_device.mojo and the host column medimg/host/seg_host.mojo, through the table "mojolearn.medimg.v1").
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lanes are device-agnostic; they call the
# functions with no `device=` and the harness's view gives the side, so the same lane runs the host column and the
# device column and the two digests are compared with the reference. The inputs are this file's own small arrays
# from the hashed stream (`_hw`), not the fixture matrix: light dedicated fixtures (AGENTS.md "Verification has
# light fixtures"), every code path once at the smallest size that reaches it. Host inputs only (form "scalar").
# Reference OWED (recorded once, at the release's one verification).
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace after `functions`, whose
# `_functions_resident`, `_functions_d` and `_FUNCTIONS_BATCH_NA` this file calls; helpers here are prefixed
# `_medimg_`.


def _medimg_onehot(shape, classes, seed):
    """A one-hot float32 array (batch, classes, *spatial) from hashed-stream labels 0 .. classes - 1."""
    lab = np.floor(_hw(shape, seed, 0.0, float(classes) - 1e-3)).astype(np.int64)
    eye = np.eye(classes, dtype=np.float32)
    return np.ascontiguousarray(np.moveaxis(eye[lab], -1, 1))


def _medimg_blobs(shape, seed, lo, hi):
    """Two-channel one-hot (background, object) of a thresholded smooth-ish field: the object is the voxels whose
    hashed value lies in [lo, hi) after a box blur along the last axis, so it has surfaces with real extent."""
    u = _hw(shape, seed, 0.0, 1.0)
    u = (u + np.roll(u, 1, axis=-1) + np.roll(u, -1, axis=-1)) / np.float32(3.0)
    fg = ((u >= lo) & (u < hi)).astype(np.float32)
    return np.ascontiguousarray(np.stack([1.0 - fg, fg], axis=1).astype(np.float32))


def _medimg_seg_parts(ml):
    """{part: digest}, one part per code path, so a fault names the path it moves."""
    mi = ml.medimg
    d = _functions_d
    p2 = _medimg_onehot((2, 12, 10), 3, "mi-seg:p2")
    y2 = _medimg_onehot((2, 12, 10), 3, "mi-seg:y2")
    p3 = _medimg_blobs((1, 7, 6, 9), "mi-seg:p3", 0.35, 0.75)
    y3 = _medimg_blobs((1, 7, 6, 9), "mi-seg:y3", 0.3, 0.7)
    # an empty prediction channel (HD +inf, ASD +inf) and an all-empty one (NaN): channel 1 of item 0 cleared on one
    # side, channel 2 of item 1 cleared on both
    pe = p2.copy()
    ye = y2.copy()
    pe[0, 1] = 0.0
    pe[1, 2] = 0.0
    ye[1, 2] = 0.0
    cm = mi.get_confusion_matrix(p2, y2)
    return dict(
        # the overlap counts and every finish of them (MONAI's empty rules both ways)
        overlap=d(mi.compute_dice(p2, y2), mi.compute_dice(pe, ye, include_background=False, ignore_empty=False),
                  mi.compute_iou(p3, y3), mi.compute_volume_similarity(p2, y2), cm),
        rates=d(mi.compute_confusion_matrix_metric("sensitivity", cm),
                mi.compute_confusion_matrix_metric("mcc", cm),
                mi.compute_confusion_matrix_metric("prevalence threshold", cm)),
        # the distance transform on 2-D (anisotropic spacing) and 3-D, the maximum and the percentile's sort
        hausdorff=d(mi.compute_hausdorff_distance(p2, y2, spacing=(0.7, 1.3)),
                    mi.compute_hausdorff_distance(p3, y3, percentile=95, spacing=(2.0, 0.8, 0.8)),
                    mi.compute_hausdorff_distance(p3, y3, percentile=50, directed=True)),
        average=d(mi.compute_average_surface_distance(p3, y3, spacing=(1.5, 1.0, 1.0)),
                  mi.compute_average_surface_distance(p2, y2, symmetric=True)),
        empty=d(mi.compute_hausdorff_distance(pe, ye), mi.compute_average_surface_distance(pe, ye, symmetric=True)),
    )


@lane("fn-medimg-seg-metrics")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.medimg segmentation metrics (lane nf-medimg, 2026-12-01): the overlap counts (Dice, IoU, volume
    similarity, the confusion matrix and three of its rates) and the surface distances (Hausdorff maximum and
    percentile, directed, average surface distance, symmetric, the empty-mask rules), each code path once on small
    hashed-stream one-hot arrays (2-D (2, 3, 12, 10) and 3-D (1, 2, 7, 6, 9)). Parts: overlap, rates, hausdorff,
    average, empty. Arms coverage-medimg-overlap-tp-gpu (the device fold counts one true positive more: overlap and
    rates move on the device side), coverage-medimg-sample-scale-gpu (every sampled device distance scaled by 1.5:
    hausdorff, average and empty move on the device side), coverage-medimg-overlap-fp-cpu (the host fold counts one
    false positive more: overlap and rates move on the host side) and coverage-medimg-edt-weight-cpu (the host
    transform's axis weight doubled: hausdorff and average move on the host side)."""
    return _functions_resident(ml, "medimg", lambda put: _medimg_seg_parts(ml), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-medimg-seg-metrics")


def _medimg_region_parts(ml):
    """{part: digest} of the connected regions and the morphology, one part per code path."""
    mi = ml.medimg
    d = _functions_d
    lab2 = np.floor(_hw((13, 11), "mi-reg:lab2", 0.0, 2.999)).astype(np.int32)
    bin3 = (_hw((6, 7, 5), "mi-reg:bin3", 0.0, 1.0) > 0.55).astype(np.uint8)
    ring = np.ones((9, 9), np.uint8)
    ring[0, :] = 0
    ring[3:6, 3:6] = 0
    ring[4, 4] = 1
    cross3 = np.zeros((3, 3, 3), np.uint8)
    cross3[1, 1, :] = 1
    cross3[1, :, 1] = 1
    labels, num = mi.label(lab2, return_num=True, connectivity=1)
    return dict(
        # equal-valued neighbours, background 0 and another background, both connectivities
        label=d(labels, np.int64(num), mi.label(lab2, background=2), mi.label(bin3, connectivity=3)),
        sizes=d(mi.region_sizes(labels)),
        largest=d(mi.get_largest_connected_component_mask(bin3, num_components=2),
                  mi.get_largest_connected_component_mask(bin3, connectivity=1)),
        holes=d(mi.binary_fill_holes(ring), mi.binary_fill_holes(bin3)),
        # a fixed count, until nothing changes, a custom structure, the border value 1
        morph=d(mi.binary_erosion(bin3), mi.binary_dilation(lab2 > 1, iterations=2),
                mi.binary_opening(bin3, structure=cross3), mi.binary_closing(ring, iterations=-1),
                mi.binary_erosion(ring, border_value=1)),
    )


@lane("fn-medimg-regions")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.medimg connected regions and binary morphology (lane nf-medimg, 2026-12-01): label (connectivity 1
    and full, another background), region_sizes, get_largest_connected_component_mask (two regions, connectivity
    1), binary_fill_holes (2-D ring, 3-D noise), binary_erosion / dilation / opening / closing (a fixed count,
    until nothing changes, a custom structure, border value 1), each code path once on small hashed-stream
    images. Parts: label, sizes, largest, holes, morph. Arms coverage-medimg-relabel-gpu (every device region label
    one higher: label and sizes move on the device side), coverage-medimg-fill-gpu (the device fill leaves every hole
    open: holes moves on the device side), coverage-medimg-relabel-cpu (every host region label one higher: label
    and sizes move on the host side) and coverage-medimg-erode-border-cpu (the host morphology reads outside the
    image as foreground: morph moves on the host side)."""
    return _functions_resident(ml, "medimg", lambda put: _medimg_region_parts(ml), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-medimg-regions")
