# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PATCHES OF IMAGES AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the
functions since lane w1110d, answered by image/rule_rows_image.mojo): one statement each (autograd/function_rule_state.mojo).

  feature_extraction.image.extract_patches_2d            every patch in order
  feature_extraction.image.reconstruct_from_patches_2d   the mean of what covers a pixel

REFUSED in words: max_patches (a random draw).

CARE: once per node and set of shapes; the loops are over a patch's places. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement

comptime PATCHES_FIRST = 21110

comptime _MOST_PLACES = 256


def patches_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var found = (name == "feature_extraction.image.extract_patches_2d"
                 or name == "feature_extraction.image.reconstruct_from_patches_2d")
    return PATCHES_FIRST if found else -1


def patches_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if patches_find(name) < 0:
        return String("")
    return String(". Its rule serves every patch in order (max_patches=None), of at most 256 places")


def patches_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula, -1 where these arguments have none here."""
    if call.complex or call.output != 0:
        return -1
    if not call.name.endswith("extract_patches_2d"):
        return _rebuilt(call, s)
    var image = s.arg(String("image"))
    if image < 0 or s.p.rank(image) < 2 or s.p.rank(image) > 3:
        return -1
    var dims: List[Int] = [1]
    for k in range(s.p.rank(image)):  # small-loop(two or three axes)
        dims.append(s.p.dim(image, k))
    return choices_patches(call, s, s.p.reshape(image, dims))


def choices_patches(call: RuleCall, mut s: RuleStatement, images: Int) raises -> Int:
    """Every patch of the images (n, h, w) or (n, h, w, channels), image after image, in row order. PatchExtractor.transform's too."""
    var size = call.whole_list("patch_size")
    if len(size) != 2 or call.at("max_patches") >= 0:
        return -1
    var n = s.p.dim(images, 0)
    var h = size[0]
    var w = size[1]
    var rows = s.p.dim(images, 1) - h + 1
    var columns = s.p.dim(images, 2) - w + 1
    var channels = s.p.dim(images, 3) if s.p.rank(images) == 4 else 1
    if h < 1 or w < 1 or rows < 1 or columns < 1 or h * w > _MOST_PLACES or call.out_shape.count() != n * rows * columns * h * w * channels:
        return -1
    var parts = List[Int]()  # place (i, j) of every patch: the images without their first i rows and j columns
    for i in range(h):  # small-loop(a patch's places: at most 256)
        for j in range(w):  # small-loop(as above)
            var piece = s.p.narrow(s.p.narrow(images, 1, i, rows), 2, j, columns)
            parts.append(s.p.reshape(piece, [n * rows * columns, 1, channels]))
    return s.p.join(parts, 1)


def _rebuilt(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var patches = s.arg(String("patches"))
    if patches < 0 or s.p.rank(patches) < 3 or s.p.rank(patches) > 4 or call.out_shape.ndim < 2:
        return -1
    var h = s.p.dim(patches, 1)
    var w = s.p.dim(patches, 2)
    var channels = s.p.dim(patches, 3) if s.p.rank(patches) == 4 else 1
    var rows = call.out_shape.d[0] - h + 1
    var columns = call.out_shape.d[1] - w + 1
    if (rows < 1 or columns < 1 or h * w > _MOST_PLACES or s.p.dim(patches, 0) != rows * columns
            or call.out_shape.count() != call.out_shape.d[0] * call.out_shape.d[1] * channels):
        return -1
    var wide = s.p.reshape(patches, [rows * columns, h * w, channels])
    var one = s.p.full([rows, columns, 1], Float32(1))
    var total = -1
    var covers = -1
    for place in range(h * w):  # small-loop(a patch's places: at most 256)
        var i = place // w
        var j = place % w
        var piece = s.p.reshape(s.p.narrow(wide, 1, place, 1), [rows, columns, channels])
        var laid = s.p.pad(s.p.pad(piece, 0, i, h - 1 - i), 1, j, w - 1 - j)
        var there = s.p.pad(s.p.pad(one, 0, i, h - 1 - i), 1, j, w - 1 - j)
        total = laid if total < 0 else s.p.add(total, laid)
        covers = there if covers < 0 else s.p.add(covers, there)
    return s.p.div(total, covers)
