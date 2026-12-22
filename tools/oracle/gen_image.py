#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the scipy-convention image functions `mojolearn.ndimage.zoom`, `map_coordinates`,
`spline_filter` and `spline_filter1d` (lane oracle-G7, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_image.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/image/ differ from what it would write (exit 1
when any does); with --write it rewrites them. scipy.ndimage (the version on each file's `reference` line) is called
here, offline, once per regeneration, in float64 on the float32 words the door hands the native entry; nothing here
is imported by a test or by the product. `resize`, `rescale` and `resample_to_spacing` follow scikit-image and
nnU-Net, neither in the environment: their analytic cases are checks/native_tests/image_resample.mojo's.

The fixture's words (checks/native_tests/oracle_image.mojo maps them onto image/image_plan.mojo's request builders
`img_zoom_out_dims`, `img_zoom_ints`, `img_zoom_floats`, `img_map_ints`, `img_spline_ints` and the host table
image/host/image_native.mojo): op IMG_ZOOM, IMG_MAP, IMG_SPLINE; words RANK, D0..D{RANK-1} (the input's shape), ORDER,
MODE (an index into MODES below; the check names it to `img_scipy_mode_word`), GRID, PREFILTER, NPTS (map), MASK
(spline: the filtered axes); floats Z0..Z{RANK-1} (zoom), CVAL; input 0 the C-order image, input 1 the coordinates
(rank x npts, C order); output 0 the C-order result.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import scipy.ndimage as ndi

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "image"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_image.py --write"
SP = f"scipy {scipy.__version__} scipy.ndimage"
MODES = ["nearest", "wrap", "reflect", "grid-mirror", "mirror", "constant", "grid-wrap", "grid-constant"]


def fx(name, call):
    # lane w641 (T12): the four functions are served as mojolearn.ndimage.* (moved from image; the fixtures stay in
    # this family's directory, the native ops they pin are image's)
    return Fixture(FAMILY, "mojolearn.ndimage." + name, f"{SP}.{name} (float64 on the float32 input words)", call,
                   REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def tol(order, ref, x):
    """float32 body: an order 0 / 1 result is one or a few products of input words (rtol 1e-6 of the input's range);
    a prefiltered spline runs the causal and anti-causal recursions of up to two poles (orders 4, 5) whose gain on
    float32 rounding is a few units: 2e-5 of the larger of the input's and the result's range."""
    scale = max(float(np.max(np.abs(x))), float(np.max(np.abs(ref))) if ref.size else 0.0, 1e-30)
    if order <= 1:
        return 1e-6, 2e-6 * scale
    return 2e-5, 2e-5 * scale


WHY = ("float32 body against float64 scipy.ndimage: orders 0 and 1 within 2e-6 of the input's range; the spline orders"
       " (prefilter recursions) within 2e-5 of it")


def shape_words(c, x):
    c.word("RANK", x.ndim)
    for a, n in enumerate(x.shape):
        c.word(f"D{a}", n)


def gen_zoom():
    fix = fx("zoom", "mojolearn.ndimage.zoom(input, zoom, order=o, mode=m, cval=c, prefilter=p, grid_mode=g)")
    r = rng("zoom")
    x2 = f32(r.uniform(-1, 2, (5, 6)))
    # aligned zoom 5 -> 10 and 6 -> 9: the source coordinates i * 4/9 and i * 5/8 are never exact half ties
    for order in range(6):
        for mode in ("reflect", "mirror", "nearest", "constant", "grid-constant", "wrap", "grid-wrap"):
            for grid in (False, True):
                if grid and order not in (1, 3):
                    continue
                ref = ndi.zoom(x2, (2.0, 1.5), order=order, mode=mode, cval=0.75, prefilter=True, grid_mode=grid)
                c = fix.case(f"o{order}_{mode}{'_grid' if grid else ''}").op("IMG_ZOOM")
                shape_words(c, x2)
                c.word("ORDER", order).word("MODE", MODES.index(mode)).word("GRID", int(grid)).word("PREFILTER", 1)
                c.float("Z0", 2.0).float("Z1", 1.5).float("CVAL", 0.75).items(ref.size).input(x2, 0)
                rt, at = tol(order, ref, x2)
                c.output(ref, 1, rt, at).why(WHY)
    # downsampling, a 1-D and a 3-D input, no prefilter, a unit zoom on one axis, a zoom whose length rounds half to
    # even (2.5 -> 2), grid-mirror
    x1 = f32(r.uniform(0, 1, 17))
    x3 = f32(r.uniform(0, 1, (4, 3, 5)))
    rows = [("down_half_o3", x2, (0.5, 0.5), 3, "mirror", False, True),
            ("one_d_o2", x1, (1.7,), 2, "reflect", False, True),
            ("three_d_o1", x3, (1.5, 2.0, 0.6), 1, "nearest", False, True),
            ("three_d_o3_unit_axis", x3, (1.0, 2.0, 1.4), 3, "reflect", False, True),
            ("no_prefilter_o3", x2, (2.0, 1.5), 3, "mirror", False, False),
            ("round_half_even_o1", f32(r.uniform(0, 1, 5)), (0.5,), 1, "reflect", False, True),
            ("grid_mirror_o5", x2, (1.6, 0.7), 5, "grid-mirror", True, True)]
    for name, x, zoom, order, mode, grid, pre in rows:
        ref = ndi.zoom(x, zoom, order=order, mode=mode, prefilter=pre, grid_mode=grid)
        c = fix.case(name).op("IMG_ZOOM")
        shape_words(c, x)
        c.word("ORDER", order).word("MODE", MODES.index(mode)).word("GRID", int(grid)).word("PREFILTER", int(pre))
        for a, z in enumerate(zoom):
            c.float(f"Z{a}", z)
        c.float("CVAL", 0.0).items(ref.size).input(x, 0)
        rt, at = tol(order, ref, x)
        c.output(ref, 1, rt, at).why(WHY)
    c = fix.case("zero_zoom_refused").op("IMG_ZOOM")
    shape_words(c, x1)
    c.word("ORDER", 1).word("MODE", 2).word("GRID", 0).word("PREFILTER", 1).float("Z0", 0.0).float("CVAL", 0.0)
    c.items(1).input(x1, 0).outslot(1, 1).refuse("zoom must be positive")
    return fix


def gen_map_coordinates():
    fix = fx("map_coordinates", "mojolearn.ndimage.map_coordinates(input, coordinates, order=o, mode=m, cval=c,"
             " prefilter=p)")
    r = rng("map")
    x = f32(r.uniform(-1, 1, (6, 7)))
    pts = f32(np.stack([r.uniform(-1.5, 6.5, 30), r.uniform(-1.5, 7.5, 30)]))
    for order in range(6):
        for mode in MODES:
            ref = ndi.map_coordinates(x, pts, order=order, mode=mode, cval=-0.5, prefilter=True)
            c = fix.case(f"o{order}_{mode}").op("IMG_MAP")
            shape_words(c, x)
            c.word("ORDER", order).word("MODE", MODES.index(mode)).word("PREFILTER", 1).word("NPTS", pts.shape[1])
            c.float("CVAL", -0.5).items(pts.shape[1]).input(x, 0).input(pts, 0)
            rt, at = tol(order, ref, x)
            c.output(ref, 1, rt, at).why(WHY)
    x3 = f32(r.uniform(0, 1, (3, 4, 5)))
    p3 = f32(np.stack([r.uniform(0, 2, 12), r.uniform(0, 3, 12), r.uniform(0, 4, 12)]))
    for name, x_, p_, order, mode, pre in [("three_d_o3", x3, p3, 3, "mirror", True),
                                            ("no_prefilter_o2", x, pts, 2, "reflect", False),
                                            ("one_d_o4", f32(r.uniform(0, 1, 9)), f32(r.uniform(-1, 9, (1, 15))), 4,
                                             "nearest", True)]:
        ref = ndi.map_coordinates(x_, p_, order=order, mode=mode, prefilter=pre)
        c = fix.case(name).op("IMG_MAP")
        shape_words(c, x_)
        c.word("ORDER", order).word("MODE", MODES.index(mode)).word("PREFILTER", int(pre)).word("NPTS", p_.shape[1])
        c.float("CVAL", 0.0).items(p_.shape[1]).input(x_, 0).input(p_, 0)
        rt, at = tol(order, ref, x_)
        c.output(ref, 1, rt, at).why(WHY)
    return fix


def spline_cases(fix, one_axis, r):
    x = f32(r.uniform(-1, 1, (7, 8)))
    for order in range(6):
        for mode in ("mirror", "reflect", "nearest", "wrap", "grid-wrap", "constant", "grid-constant"):
            axes = [0, 1] if one_axis else [None]
            for axis in axes:
                if one_axis:
                    ref = ndi.spline_filter1d(x, order=order, axis=axis, mode=mode, output=np.float64)
                    mask = 1 << axis
                elif order < 2:
                    # DELIBERATE DIFFERENCE (documented in mojolearn.ndimage.spline_filter): scipy's spline_filter
                    # refuses orders 0 and 1 ("spline order not supported"); Mojolearn returns the input's values,
                    # as scipy's spline_filter1d does for them
                    ref = ndi.spline_filter1d(ndi.spline_filter1d(x, order=order, axis=0, mode=mode,
                                                                  output=np.float64),
                                              order=order, axis=1, mode=mode, output=np.float64)
                    mask = 3
                else:
                    ref = ndi.spline_filter(x, order=order, mode=mode, output=np.float64)
                    mask = 3
                c = fix.case(f"o{order}_{mode}" + (f"_axis{axis}" if one_axis else "")).op("IMG_SPLINE")
                shape_words(c, x)
                c.word("ORDER", order).word("MODE", MODES.index(mode)).word("MASK", mask).items(x.size).input(x, 0)
                rt, at = tol(order, ref, x)
                why = WHY
                if not one_axis and order < 2:
                    why = ("DELIBERATE DIFFERENCE: scipy's spline_filter refuses orders 0 and 1; Mojolearn returns the"
                           " input's values (documented), the reference is spline_filter1d's identity on each axis")
                c.output(ref, 1, rt, at).why(why)
    x3 = f32(r.uniform(0, 1, (4, 5, 6)))
    ref = (ndi.spline_filter1d(x3, order=3, axis=2, mode="mirror", output=np.float64) if one_axis
           else ndi.spline_filter(x3, order=3, mode="mirror", output=np.float64))
    c = fix.case("three_d_o3").op("IMG_SPLINE")
    shape_words(c, x3)
    c.word("ORDER", 3).word("MODE", MODES.index("mirror")).word("MASK", 4 if one_axis else 7).items(x3.size)
    c.input(x3, 0)
    rt, at = tol(3, ref, x3)
    c.output(ref, 1, rt, at).why(WHY)


def gen_spline_filter():
    fix = fx("spline_filter", "mojolearn.ndimage.spline_filter(input, order=o, mode=m)")
    spline_cases(fix, False, rng("spline"))
    return fix


def gen_spline_filter1d():
    fix = fx("spline_filter1d", "mojolearn.ndimage.spline_filter1d(input, order=o, axis=a, mode=m)")
    spline_cases(fix, True, rng("spline1d"))
    return fix


BUILDERS = [gen_zoom, gen_map_coordinates, gen_spline_filter, gen_spline_filter1d]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
