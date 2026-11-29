# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE image-resample's IDENTITY LANE (2026-11-29): mojolearn.image (image/resample_body.mojo, the device column
# image/resample_device.mojo and the host column image/host/resample_host.mojo, through the table
# "mojolearn.image.v1").
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lane is device-agnostic; it calls the
# functions with no `device=` and the harness's view gives the side, so the same lane runs the host column and the
# device column and the two digests are compared with the reference. The inputs are this lane's own small arrays
# from the hashed stream (`_hw`), not the fixture matrix: a light dedicated fixture (AGENTS.md "Verification has
# light fixtures"), every code path once at the smallest size that reaches it. Host inputs only (form "scalar":
# the functions take no device-resident array). Reference OWED (recorded once, at the release's one verification).
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace after `functions`, whose
# `_functions_resident`, `_functions_d` and `_FUNCTIONS_BATCH_NA` this file calls; helpers here are prefixed
# `_image_resample_`.


def _image_resample_parts(ml):
    """{part: digest}, one part per code path, so a fault names the path it moves."""
    img = _hw((13, 11), "img-rs:img", -1.0, 1.0)
    vol = _hw((5, 6, 4), "img-rs:vol", 0.0, 2.0)
    u8 = np.ascontiguousarray((_hw((9, 7), "img-rs:u8", 0.0, 255.0)).astype(np.uint8))
    rgb = _hw((10, 9, 3), "img-rs:rgb", 0.0, 1.0)
    sig = _hw((17,), "img-rs:sig", -1.0, 1.0)
    pts = np.stack([_hw((4, 5), "img-rs:p0", -2.0, 14.0), _hw((4, 5), "img-rs:p1", -2.0, 12.0)])
    ct = _hw((1, 4, 10, 10), "img-rs:ct", -1.0, 1.0)
    seg = np.ascontiguousarray((_hw((1, 4, 10, 10), "img-rs:seg", 0.0, 3.0)).astype(np.int32))
    im = ml.image
    d = _functions_d
    return dict(
        # skimage: order 1 with the Gaussian anti-aliasing (downsampling) and 'constant' with cval outside the
        # input's range (the clip widened to cval); order 3 trilinear-free cubic upsampling in 'symmetric'
        sk_aa=d(im.resize(img, (6, 4), mode="constant", cval=1.5)),
        sk_cubic3d=d(im.resize(vol, (7, 9, 6), order=3, mode="symmetric")),
        sk_uint8=d(im.resize(u8, (4, 3)), im.resize(u8, (12, 10), order=0)),
        sk_rescale=d(im.rescale(rgb, 0.6, channel_axis=-1, anti_aliasing_sigma=(0.7, 0.4, 0.0))),
        # Pillow: bilinear down with a box, lanczos up; area
        pil=d(im.resize(img, (5, 7), convention="pil", resample="bilinear", box=(1, 2, 10, 12)),
              im.resize(img, (20, 15), convention="pil", resample="lanczos")),
        area=d(im.resize(rgb, (4, 6), convention="area")),
        # scipy: the padded prefilter ('nearest', 'grid-constant'), the periodic one ('grid-wrap'), legacy 'wrap',
        # aligned and grid coordinates
        zoom=d(im.zoom(img, (1.4, 0.7), order=3, mode="nearest"),
               im.zoom(img, 0.6, order=2, mode="grid-constant", cval=0.25, grid_mode=True),
               im.zoom(sig, 1.5, order=4, mode="grid-wrap", grid_mode=True),
               im.zoom(sig, 2.0, order=1, mode="wrap")),
        coords=d(im.map_coordinates(img, pts, order=5, mode="mirror"),
                 im.map_coordinates(img, pts, order=3, mode="reflect"),
                 im.map_coordinates(img, pts, order=1, mode="constant", cval=-2.0)),
        spline=d(im.spline_filter(img, order=4), im.spline_filter1d(vol, order=5, axis=0, mode="grid-wrap")),
        # nnU-Net: separate-z (in-plane cubic, clipped per channel and slice; out of plane nearest), labels
        spacing=d(im.resample_to_spacing(ct, (3.5, 1.0, 1.0), (1.0, 1.25, 1.25), channel_axis=0),
                  im.resample_to_spacing(ct, (1.0, 1.0, 1.0), (0.8, 1.3, 1.3), order=1, channel_axis=0)),
        labels=d(im.resample_to_spacing(seg, (3.5, 1.0, 1.0), (1.0, 0.8, 0.8), is_seg=True, order=1, order_z=1,
                                        channel_axis=0)),
        # lane ref-gaps-2: the label splines (orders 2..5 in plane, a spline out of plane) and Pillow's reducing_gap
        label_splines=d(im.resample_to_spacing(seg, (3.5, 1.0, 1.0), (1.0, 0.8, 0.8), is_seg=True, order=3,
                                               order_z=2, channel_axis=0),
                        im.resample_to_spacing(seg, (1.0, 1.0, 1.0), (1.0, 0.7, 1.3), is_seg=True, order=5,
                                               channel_axis=0)),
        pil_gap=d(im.resize(img, (4, 3), convention="pil", resample="bicubic", reducing_gap=1.5),
                  im.resize(img, (3, 5), convention="pil", resample="box", box=(1, 0, 11, 12), reducing_gap=1.0)),
    )


@lane("fn-image-resample")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.image (lane image-resample, 2026-11-29): resize (skimage, Pillow and area conventions), rescale,
    zoom, map_coordinates, spline_filter, spline_filter1d and resample_to_spacing, each code path once on a small
    hashed-stream array. Parts: sk_aa (Gaussian anti-aliasing and the 'constant' clip), sk_cubic3d, sk_uint8
    (integer scaling, order 0), sk_rescale (channel axis, per-axis sigma), pil (bilinear with a box, lanczos), area,
    zoom (padded, grid-wrap and wrap prefilters), coords (orders 5, 3, 1), spline, spacing (separate-z and
    together), labels (the label vote in both stages), label_splines (orders 3 / 2 separate-z and 5 together:
    per-label one-hot masks, lane ref-gaps-2), pil_gap (Pillow's reducing_gap: reduce, then the resize; lane
    ref-gaps-2). Arms coverage-image-label-pick-gpu (the pick takes the next label up, device only) and
    coverage-image-reduce-count-cpu (every reduced block mean scaled by 0.75, host only) move label_splines and
    pil_gap. Sabotage arms coverage-image-gather-neighbour-gpu (every
    gathered element takes its neighbour's value, device only: the gather parts move on the device side) and
    coverage-image-prefilter-pole-cpu (the cubic prefilter filtered again with the quadratic pole, host only:
    sk_cubic3d, zoom, coords, spline and spacing move on the host side)."""
    return _functions_resident(ml, "image", lambda put: _image_resample_parts(ml), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-image-resample")
