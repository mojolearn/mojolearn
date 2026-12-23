# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RULES OF AN EXTRACTION (lane w742, 2026-12-23), one place for `extract_patches_2d` (image/patches_entry.mojo)
and `PatchExtractor` (image/patches_member.mojo): scikit-learn 1.9.1's checks and words
(sklearn/feature_extraction/image.py `_compute_n_patches`, `extract_patches_2d`). No GPU import; once per call."""
from core.float_text import schema_float_repr
from image.patches_body import PatchPlan

#: max_patches as it was given: None, an int, a float
comptime MAX_PATCHES_NONE = 0
comptime MAX_PATCHES_INT = 1
comptime MAX_PATCHES_FLOAT = 2
#: The kernels index with 32-bit words (image/fn_entry.mojo `_MAX_ELEMENTS`).
comptime PATCHES_MAX_ELEMENTS = 2147483647


def max_patches_check(form: Int, count: Int, share: Float64, wanted: String) raises:
    """Refuses an int below 1 and a float outside (0, 1); `wanted` is the refusal up to the value."""
    if form == MAX_PATCHES_INT and count < 1:
        raise Error(wanted + " Got " + String(count) + " instead.")
    if form == MAX_PATCHES_FLOAT and not (share > 0.0 and share < 1.0):
        raise Error(wanted + " Got " + schema_float_repr(share) + " instead.")


def patch_plan(images: Int, h: Int, w: Int, c: Int, ph: Int, pw: Int, form: Int, count: Int, share: Float64,
               seed: UInt64) raises -> PatchPlan:
    """The plan of the ph x pw patches of `images` images; max_patches was checked (`max_patches_check`)."""
    if ph < 1 or pw < 1:
        raise Error("ValueError: patch_size must hold two positive integers, got (" + String(ph) + ", " + String(pw)
                    + ")")
    if ph > h:
        raise Error("ValueError: Height of the patch should be less than the height of the image.")
    if pw > w:
        raise Error("ValueError: Width of the patch should be less than the width of the image.")
    var every = (h - ph + 1) * (w - pw + 1)
    var taken = every
    if form == MAX_PATCHES_INT:
        taken = min(count, every)
    elif form == MAX_PATCHES_FLOAT:
        taken = Int(share * Float64(every))
    var plan = PatchPlan(images, h, w, c, ph, pw, taken, form != MAX_PATCHES_NONE, seed)
    if plan.patches() * plan.patch_words() > PATCHES_MAX_ELEMENTS:
        raise Error("ValueError: the patches would have " + String(plan.patches() * plan.patch_words())
                    + " elements; at most " + String(PATCHES_MAX_ELEMENTS) + " are supported")
    return plan


def patches_shape(p: PatchPlan) -> List[Int]:
    """(patches, ph, pw), with a last axis for the channels when there is more than one."""
    var shape: List[Int] = [p.patches(), p.ph, p.pw]
    if p.c != 1:
        shape.append(p.c)
    return shape^
