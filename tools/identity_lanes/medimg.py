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


def _medimg_stair():
    """A 2-D one-hot pair (1, 2, 1, 30) built to a rule, not drawn (lane cov-nf-d, 2026-12-01): one row, so every
    foreground voxel is a surface voxel (medimg/body.mojo `mi_edge`: the first padded axis has length 1). y holds
    x = 0; y_pred holds x = 0, 2, 5, 9, 14, 20, 27, so its 7 surface distances to y are 0, 2, 5, 9, 14, 20, 27:
    distinct, with distinct gaps, and y's one distance to y_pred is 0."""
    fp = np.zeros((1, 1, 30), np.float32)
    fp[0, 0, [0, 2, 5, 9, 14, 20, 27]] = 1.0
    fy = np.zeros((1, 1, 30), np.float32)
    fy[0, 0, 0] = 1.0
    onehot = lambda fg: np.ascontiguousarray(np.stack([1.0 - fg, fg], axis=1).astype(np.float32))
    return onehot(fp), onehot(fy)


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
    stair_p, stair_y = _medimg_stair()
    return dict(
        # the overlap counts and every finish of them (MONAI's empty rules both ways)
        overlap=d(mi.compute_dice(p2, y2), mi.compute_dice(pe, ye, include_background=False, ignore_empty=False),
                  mi.compute_iou(p3, y3), mi.compute_volume_similarity(p2, y2), cm),
        rates=d(mi.compute_confusion_matrix_metric("sensitivity", cm),
                mi.compute_confusion_matrix_metric("mcc", cm),
                mi.compute_confusion_matrix_metric("prevalence threshold", cm)),
        # every other rate MONAI names, once each, on the same small matrix (operation 14 of the table: one row
        # per device thread or host task, medimg/finish.mojo `mi_rates_row`; lane cov-nf-d, 2026-12-01)
        rates_all=d(*[mi.compute_confusion_matrix_metric(name, cm) for name in (
            "specificity", "precision", "negative predictive value", "miss rate", "fall out", "false discovery rate",
            "false omission rate", "threat score", "accuracy", "balanced accuracy", "f1 score",
            "fowlkes mallows index", "informedness", "markedness")]),
        # the distance transform on 2-D (anisotropic spacing) and 3-D, the maximum and the percentile's sort
        hausdorff=d(mi.compute_hausdorff_distance(p2, y2, spacing=(0.7, 1.3)),
                    mi.compute_hausdorff_distance(p3, y3, percentile=95, spacing=(2.0, 0.8, 0.8)),
                    mi.compute_hausdorff_distance(p3, y3, percentile=50, directed=True)),
        average=d(mi.compute_average_surface_distance(p3, y3, spacing=(1.5, 1.0, 1.0)),
                  mi.compute_average_surface_distance(p2, y2, symmetric=True)),
        empty=d(mi.compute_hausdorff_distance(pe, ye), mi.compute_average_surface_distance(pe, ye, symmetric=True)),
        # the percentile ranks on distances that differ at every rank (lane cov-nf-d, 2026-12-01): see
        # `_medimg_stair`; q = 0.4 over 7 words is rank 2.4 (lo 2, hi 3, w 0.4), so the upper word is not the
        # largest, the word before each rank differs from it, and the undirected value's two sides differ (6.6 /
        # 0): pct-cpu, take-gpu and finish-hausdorff move whatever the hashed-stream data
        stair=d(mi.compute_hausdorff_distance(stair_p, stair_y, percentile=40, directed=True),
                mi.compute_hausdorff_distance(stair_p, stair_y, percentile=40)),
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
    transform's axis weight doubled: hausdorff and average move on the host side). Part rates_all (lane cov-nf-d,
    2026-12-01) reaches every other rate name of compute_confusion_matrix_metric once: operation 14 of the table,
    one row per device thread and per host task from one body (medimg/finish.mojo `mi_rates_row`), so the two sides
    run their own columns (arms finish-cm-rate cpu+gpu, rates-gpu and rates-cpu one column). Part stair (lane
    cov-nf-d) holds the percentile arms to distances that differ at every rank. Arms added by lane cov-nf-d on the one bodies both columns compile (cpu+gpu):
    finish-dice, finish-iou, finish-volsim, overlap-lane (overlap, rates), finish-cm-rate (rates),
    finish-percentile, finish-hausdorff, edge, edt-line (hausdorff), finish-average, surface-lane (average); one
    column only: take-gpu (the device percentile's word before each rank) and pct-cpu (the host percentile's upper
    word the largest): hausdorff."""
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
        label=d(labels, np.int64(num), mi.label(lab2, background=2), mi.label(bin3, connectivity=3),
                mi.label(bin3, connectivity=2)),
        sizes=d(mi.region_sizes(labels)),
        largest=d(mi.get_largest_connected_component_mask(bin3, num_components=2),
                  mi.get_largest_connected_component_mask(bin3, connectivity=1)),
        holes=d(mi.binary_fill_holes(ring), mi.binary_fill_holes(bin3),
                mi.binary_fill_holes(ring, structure=np.ones((3, 3), np.uint8))),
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
    image as foreground: morph moves on the host side). Lane cov-nf-d (2026-12-01) added label with connectivity 2
    in 3-D and binary_fill_holes with a full structure, and the arms prop (label, sizes, largest, holes), on-border
    (holes), region-key (largest), erode-border and dilate-border (morph) on the one bodies (cpu+gpu), bincount-gpu
    and bincount-cpu (sizes), keep-gpu and keep-cpu (largest) and fill-cpu (holes) on one column."""
    return _functions_resident(ml, "medimg", lambda put: _medimg_region_parts(ml), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-medimg-regions")


def _medimg_reg_parts(ml):
    """{part: digest} of the registration and the transforms, one part per code path."""
    mi = ml.medimg
    d = _functions_d
    yy, xx = np.mgrid[:20, :18].astype(np.float32)
    blob = np.exp(-((yy - 9.0) ** 2 + (xx - 8.5) ** 2) / np.float32(18.0)).astype(np.float32)
    fixed2 = np.ascontiguousarray(blob + _hw((20, 18), "mi-reg2:noise", 0.0, 0.05))
    moving2 = np.ascontiguousarray(np.roll(blob, (1, -2), axis=(0, 1)))
    zz, yy3, xx3 = np.mgrid[:10, :11, :9].astype(np.float32)
    vol = np.exp(-((zz - 4.5) ** 2 + (yy3 - 5.0) ** 2 + (xx3 - 4.0) ** 2) / np.float32(8.0)).astype(np.float32)
    moved = np.ascontiguousarray(np.roll(vol, 1, axis=2))
    field = np.ascontiguousarray(_hw((2, 20, 18), "mi-reg2:field", -1.5, 1.5))
    second = np.ascontiguousarray(_hw((2, 20, 18), "mi-reg2:second", -1.0, 1.0))
    rigid = mi.register_rigid(fixed2, moving2, learning_rate=4.0, number_of_iterations=6, shrink_factors=(2, 1),
                              smoothing_sigmas=(1.0, 0.0))
    return dict(
        # the two transforms, the two metrics, a two-level pyramid (one Gaussian level) in 2-D and 3-D
        rigid=d(*rigid),
        affine=d(*mi.register_affine(vol, moved, metric="correlation", learning_rate=0.5, number_of_iterations=4,
                                     shrink_factors=(2, 1), smoothing_sigmas=(0.8, 0.0))),
        rigid3=d(*mi.register_rigid(vol, moved, learning_rate=2.0, number_of_iterations=3, shrink_factors=(1,),
                                    smoothing_sigmas=(0.0,))),
        # standard_deviations=2.0: the smoothing radius is int(4.0 * 2.0 + 0.5) = 8 (image/image_plan.mojo
        # img_gauss_radius, scipy's truncate 4.0), so the smooth-gpu / smooth-cpu arms (one tap short) drop a tap of
        # weight exp(-8) / sum, not zero in float32, on a field that is not constant (lane cov-nf-d, 2026-12-01)
        demons=d(mi.demons_registration(fixed2, moving2, number_of_iterations=4, standard_deviations=2.0),
                 mi.demons_registration(fixed2, moving2, number_of_iterations=2, standard_deviations=0.0,
                                        initial_displacement_field=field)),
        # the linear gather in place, and a cubic spline through the image family's map_coordinates
        apply=d(mi.affine_transform(moving2, rigid[0], rigid[1], order=1),
                mi.affine_transform(vol, np.diag([1.0, 0.9, 1.1, 1.0]), order=3, mode="nearest"),
                mi.warp(fixed2, field), mi.warp(fixed2, field, order=0, mode="reflect")),
        # the other boundary modes of the linear gather, a cval, an output shape, and orders 2 without the prefilter
        modes=d(mi.warp(fixed2, field, mode="mirror"), mi.warp(fixed2, field, mode="wrap", cval=0.5),
                mi.affine_transform(moving2, np.eye(2), (0.5, -0.25), output_shape=(9, 7), order=1,
                                    mode="constant", cval=-1.0),
                mi.affine_transform(moving2, np.eye(2), (0.5, -0.25), order=2, prefilter=False)),
        # the metrics the parts above do not pair with a transform (2-D affine with mean squares, rigid with
        # correlation) and a 1-D rigid (no angle), a few steps on one level each
        metrics=d(*mi.register_affine(fixed2, moving2, learning_rate=0.5, number_of_iterations=2, shrink_factors=(1,),
                                      smoothing_sigmas=(0.0,)),
                  *mi.register_rigid(fixed2, moving2, metric="correlation", learning_rate=2.0, number_of_iterations=2,
                                     shrink_factors=(1,), smoothing_sigmas=(0.0,)),
                  *mi.register_rigid(np.ascontiguousarray(blob[9]), np.ascontiguousarray(moving2[9]),
                                     learning_rate=2.0, number_of_iterations=2, shrink_factors=(1,),
                                     smoothing_sigmas=(0.0,))),
        compose=d(mi.compose_displacement_fields(field, second)),
    )


@lane("fn-medimg-registration")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.medimg registration and transforms (lane nf-medimg, 2026-12-01): register_rigid (2-D mean squares
    over a two-level pyramid; 3-D one level), register_affine (3-D correlation), demons_registration (smoothed, and
    unsmoothed from an initial field), affine_transform (linear, and cubic through the image family), warp (linear,
    nearest) and compose_displacement_fields, each code path once on small hashed-stream images with a few steps.
    Parts: rigid, affine, rigid3, demons, apply, compose. Arms coverage-medimg-reg-tree-gpu (every device chunk sum
    takes its second lane twice: rigid, affine and rigid3 move on the device side), coverage-medimg-demons-step-gpu
    (the device demons normalizer halved: demons moves on the device side) and
    coverage-medimg-coords-cpu (every host mapped coordinate shifted by 0.25 along the first axis: rigid, affine,
    rigid3, apply move on the host side). Lane cov-nf-d (2026-12-01) added the parts modes (warp 'mirror' and 'wrap'
    with a cval, affine_transform with an output shape and a cval, order 2 without the prefilter) and metrics (2-D
    affine with mean squares, rigid with correlation, a 1-D rigid), and the arms affine-coord, grad, voxel-ms,
    voxel-corr, metric-ms, metric-corr, step-translation, rot2, level-shift, scipy-offset (rigid, affine, rigid3,
    metrics), field-coord and demons-speed (demons, apply), compose (compose) on the one bodies (cpu+gpu), and
    gather-gpu / gather-cpu (apply, modes), smooth-gpu / smooth-cpu (demons) on one column. The smoothed demons part
    uses standard_deviations 2.0, a smoothing radius of 8 taps for certain (lane cov-nf-d)."""
    return _functions_resident(ml, "medimg", lambda put: _medimg_reg_parts(ml), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-medimg-registration")
