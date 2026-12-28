# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The registration and transform plans (lane nf-medimg, 2026-12-01): the words both columns hand to the image
family (its zoom operation for a pyramid level, its gather words for an interpolation), formed on the host from
lengths and parameters, never from data. Shared by medimg/reg_device.mojo and medimg/host/reg_host.mojo, so both
read the same plan. No GPU import.

A PYRAMID LEVEL with shrink factor s and smoothing sigma g is skimage's `resize(image, max(1, n // s) per axis,
order=1, mode='edge', anti_aliasing_sigma=g)` (the image family's zoom: the Gaussian along every axis, then the
linear gather on skimage's grid), for the fixed and the moving image alike; s = 1 with g = 0 is the image itself.
"""
from image.resample_body import (
    IMG_MAX_RANK, IMG_MODE_NEAREST, IMG_FMODE_NEAREST, IMG_RULE_GRID, IMG_RULE_COORDS,
)
from image.image_plan import ImgStage, img_gauss_radius, img_gauss_weights, img_stage


struct MiSmoothing(Movable):
    """The Gaussians that smooth a field after each demons step (operation 10's floats: one sigma for every axis, or one an
    axis in the array's order), formed once a call for both columns. One sigma is one set of weights."""
    var taps: List[List[Float32]]  # the weights of each sigma
    var radius: List[Int]  # and their radius; -1 for a sigma of 0, whose axis is not smoothed
    var widest: Int  # the largest radius; -1 where no axis is smoothed

    def __init__(out self, sigmas: List[Float64]) raises:
        self.taps = List[List[Float32]]()
        self.radius = List[Int]()
        self.widest = -1
        for k in range(len(sigmas)):  # small-loop(one sigma, or one an axis)
            if sigmas[k] > 1e-15:
                self.taps.append(img_gauss_weights(sigmas[k]))
                self.radius.append(img_gauss_radius(sigmas[k]))
            else:
                self.taps.append(List[Float32](length=1, fill=Float32(1)))
                self.radius.append(-1)
            self.widest = max(self.widest, self.radius[k])

    @always_inline
    def of(self, axis: Int) -> Int:
        """Which of the sigmas is that axis'."""
        return axis if len(self.radius) > 1 else 0


def mi_real_dims(rank: Int, d0: Int, d1: Int, d2: Int) -> List[Int]:
    """The real lengths (the last `rank` of the three padded ones), in axis order."""
    var y_out = List[Int]()
    if rank >= 3:
        y_out.append(d0)
    if rank >= 2:
        y_out.append(d1)
    y_out.append(d2)
    return y_out^


def mi_pad_front(real: List[Int]) -> List[Int]:
    """Three lengths, padded at the front with 1."""
    var y_out = List[Int](length=3, fill=1)
    var rank = len(real)
    for r in range(rank):  # small-loop(rank <= 3)
        y_out[3 - rank + r] = real[r]
    return y_out^


def mi_img5(real: List[Int]) -> List[Int]:
    """The image family's IMG_MAX_RANK lengths: the real ones, then 1."""
    var y_out = List[Int](length=IMG_MAX_RANK, fill=1)
    for r in range(len(real)):  # small-loop(rank <= 3)
        y_out[r] = real[r]
    return y_out^


def mi_count(real: List[Int]) -> Int:
    var n = 1
    for r in range(len(real)):  # small-loop(rank <= 3)
        n *= real[r]
    return n


def mi_level_dims(real: List[Int], shrink: Int) -> List[Int]:
    var y_out = List[Int]()
    for r in range(len(real)):  # small-loop(rank <= 3)
        y_out.append(max(1, real[r] // shrink))
    return y_out^


def mi_zoom_words(in_real: List[Int], out_real: List[Int], sigma: Float64, mut ints: List[Int],
                  mut floats: List[Float64]):
    """The image family's zoom words (image/image_plan.mojo ZW_*, ZF_*) of one pyramid level: skimage resize,
    order 1, mode 'edge', no clip, the Gaussian of `sigma` on every axis; an axis whose length is kept is the
    identity."""
    var rank = len(in_real)
    var in5 = mi_img5(in_real)
    var out5 = mi_img5(out_real)
    ints = List[Int]()
    ints.append(rank)
    ints.append(IMG_MODE_NEAREST)
    ints.append(IMG_RULE_GRID)
    ints.append(1)  # skimage's zoom prefilters (no filter runs at order 1)
    ints.append(0)  # no clip
    ints.append(0)
    ints.append(IMG_FMODE_NEAREST)
    ints.append(1)  # one stage
    ints.append(IMG_MODE_NEAREST)
    ints.append(0)  # one clip group
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(in5[a])
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): the intermediate lengths (one stage)
        ints.append(out5[a])
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(out5[a])
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): order 1, the identity where kept
        ints.append(1 if (a < rank and in5[a] != out5[a]) else -1)
    for _ in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): no stage 2
        ints.append(-1)
    floats = List[Float64]()
    floats.append(0.0)
    floats.append(1.0)
    floats.append(0.0)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        floats.append(sigma if a < rank else 0.0)


def mi_gather_stage(in_real: List[Int], out_real: List[Int], order: Int, mode: Int, cval: Float32) raises -> ImgStage:
    """The image family's gather words (image/image_plan.mojo `img_stage`) of a map_coordinates read of an image of
    lengths `in_real` at one coordinate per voxel of `out_real` (rule COORDS), order 0 or 1 (no prefilter)."""
    var orders = List[Int](length=IMG_MAX_RANK, fill=-1)
    for r in range(len(in_real)):  # small-loop(rank <= 3)
        orders[r] = order
    return img_stage(len(in_real), mi_img5(in_real), mi_img5(out_real), orders, mode, IMG_RULE_COORDS, False, cval)


def mi_map_words(in_real: List[Int], mode: Int, order: Int, prefilter: Bool, npts: Int) -> List[Int]:
    """The image family's map_coordinates words (image/image_plan.mojo MW_*): rank, mode, order, prefilter, the
    point count, the input's IMG_MAX_RANK lengths."""
    var ints = List[Int]()
    ints.append(len(in_real))
    ints.append(mode)
    ints.append(order)
    ints.append(1 if prefilter else 0)
    ints.append(npts)
    var in5 = mi_img5(in_real)
    for a in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        ints.append(in5[a])
    return ints^
