# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IMAGE PATCHES AND PIXEL GRAPHS, THE BODIES (lane w742, 2026-12-23): scikit-learn 1.9.1's
sklearn/feature_extraction/image.py (`extract_patches_2d`, `reconstruct_from_patches_2d`, `PatchExtractor`,
`img_to_graph`, `grid_to_graph`), each element's arithmetic written once. The device kernels (image/patches_device.mojo)
and the host column (image/host/patches_host.mojo) call these per output unit, so the columns agree bit for bit. No
launch, no allocation.

PATCHES. A batch of `images` images of h x w x c float32 words (a grey image c = 1). An image has (h - ph + 1) x
(w - pw + 1) patches of ph x pw, numbered row by row. `patch_start_all` is patch k's first word when every patch is
taken. When a count is asked (max_patches), `patch_start_drawn` draws patch k of image m: scikit-learn draws a row and
a column with replacement (`rng.randint` twice); here the two are the counter-based Philox block at counter (k, m, 0, 0)
under the key (the seed's low and high words), so every patch is drawn on its own, on any column, whatever the count. The integer below n is the high word of
the 64-bit draw times n (no rejection loop: the bias is below n / 2^64).

RECONSTRUCTION. A pixel is the sum of the patches that cover it, in the patches' order (rows then columns, the order
scikit-learn adds them in), over their number: one fixed fold a pixel, float32.

GRAPHS. The voxels of an n_x x n_y x n_z grid are numbered in C order; a voxel's neighbours are the six along the axes.
The CSR row of a voxel holds, in ascending column order, its neighbours and itself. Without a mask a row's first entry
has a closed form (`grid_row_start`), so no scan is run. With one, the kept voxels are renumbered in order. A value is
1, or with an image the absolute difference of the two voxels, and the voxel itself on the diagonal."""
from core.philox import philox4x32_10
from image.resample_body import ImgF32Ptr, ImgI32Ptr, img_add, img_div, img_nan, img_sub

comptime ImgI64Ptr = MutPointer[Int64, MutAnyOrigin]

#: A voxel's stored entries: the neighbours at -plane, -row, -1, the voxel, +1, +row, +plane (ascending columns).
comptime GRID_SLOTS = 7
comptime GRID_SELF = 3


@fieldwise_init
struct PatchPlan(ImplicitlyCopyable, Movable):
    """One extraction: the batch (images x h x w x c), the patch (ph x pw), the patches taken of each image and
    whether they are drawn (from `seed`) or every one in order."""
    var images: Int
    var h: Int
    var w: Int
    var c: Int
    var ph: Int
    var pw: Int
    var per_image: Int
    var drawn: Bool
    var seed: UInt64

    def words_in(self) -> Int:
        return self.images * self.h * self.w * self.c

    def patches(self) -> Int:
        return self.images * self.per_image

    def patch_words(self) -> Int:
        return self.ph * self.pw * self.c


# ---------------------------------------------------------------------------------------------------- patches


@always_inline
def patch_start_all(q: Int, per_image: Int, h: Int, w: Int, c: Int, pw: Int) -> Int:
    """The first word of patch `q` of the batch when every patch is taken."""
    var m = q // per_image
    var k = q - m * per_image
    var across = w - pw + 1
    var i = k // across
    return ((m * h + i) * w + (k - i * across)) * c


@always_inline
def _below(low: UInt32, high: UInt32, n: Int) -> Int:
    """An integer in [0, n) from 64 random bits: the high word of their product with n (n below 2^31)."""
    var m = UInt64(n)
    var carry = ((low.cast[DType.uint64]() & 0xFFFFFFFF) * m) >> 32
    return Int(((high.cast[DType.uint64]() & 0xFFFFFFFF) * m + carry) >> 32)


@always_inline
def patch_start_drawn(q: Int, per_image: Int, h: Int, w: Int, c: Int, ph: Int, pw: Int, seed_low: UInt32,
                      seed_high: UInt32) -> Int:
    """The first word of patch `q` of the batch when `per_image` patches of each image are drawn."""
    var m = q // per_image
    var words = philox4x32_10(
        SIMD[DType.uint32, 4](UInt32(q - m * per_image), UInt32(m), UInt32(0), UInt32(0)),
        SIMD[DType.uint32, 2](seed_low, seed_high))
    var i = _below(words[0], words[1], h - ph + 1)
    var j = _below(words[2], words[3], w - pw + 1)
    return ((m * h + i) * w + j) * c


@always_inline
def patch_pixel(patches: ImgF32Ptr, given: Int, t: Int, h: Int, w: Int, c: Int, ph: Int, pw: Int) -> Float32:
    """Word `t` of the h x w x c image `given` patches of ph x pw x c make: the covering patches' values added in the
    patches' order, over the number of patches that cover the pixel in a full set (scikit-learn's divisor)."""
    var cell = t // c
    var ch = t - cell * c
    var i = cell // w
    var j = cell - i * w
    var down = h - ph + 1
    var across = w - pw + 1
    var top = max(i - ph + 1, 0)
    var bottom = min(i + 1, down)
    var left = max(j - pw + 1, 0)
    var right = min(j + 1, across)
    var total = Float32(0)
    for a in range(top, bottom):  # the rows of patches that cover the pixel
        for b in range(left, right):  # and their columns
            var k = a * across + b
            if k < given:
                total = img_add(total, patches[unsafe_offset=((k * ph + (i - a)) * pw + (j - b)) * c + ch])
    return img_div(total, Float32((bottom - top) * (right - left)))


# ---------------------------------------------------------------------------------------------------- graphs


@always_inline
def grid_has(v: Int, slot: Int, nx: Int, ny: Int, nz: Int) -> Bool:
    """Whether voxel `v` has the neighbour of `slot` inside the grid."""
    if slot == GRID_SELF:
        return True
    var plane = ny * nz
    if slot == 0:
        return v >= plane
    if slot == 6:
        return v < (nx - 1) * plane
    if slot == 1:
        return v % plane >= nz
    if slot == 5:
        return v % plane < plane - nz
    if slot == 2:
        return v % nz > 0
    return v % nz < nz - 1


@always_inline
def grid_step(slot: Int, ny: Int, nz: Int) -> Int:
    """The neighbour of `slot` less the voxel."""
    var step = 1 if (slot == 2 or slot == 4) else (nz if (slot == 1 or slot == 5) else ny * nz)
    if slot == GRID_SELF:
        return 0
    return step if slot > GRID_SELF else -step


@always_inline
def grid_row_start(v: Int, nx: Int, ny: Int, nz: Int) -> Int:
    """The entries stored before voxel `v`'s row when every voxel is kept (v = n_x n_y n_z: all of them): the voxels
    before it, and of those the ones that have each of the six neighbours."""
    var plane = ny * nz
    var row = v // nz
    var at = v - row * nz
    var sheet = v // plane
    var inside = v - sheet * plane
    var along = 2 * row * (nz - 1) + max(at - 1, 0) + at
    var over = 2 * sheet * (plane - nz) + max(inside - nz, 0) + min(inside, plane - nz)
    var across = max(v - plane, 0) + min(v, (nx - 1) * plane)
    return v + along + over + across


@always_inline
def grid_kept(rank: ImgI32Ptr, v: Int) -> Bool:
    """Whether the mask keeps voxel `v`: the running count of kept voxels rises across it."""
    return rank[unsafe_offset=v + 1] > rank[unsafe_offset=v]


@always_inline
def grid_row_count(mask: ImgF32Ptr, v: Int, nx: Int, ny: Int, nz: Int) -> Int32:
    """The entries of voxel `v`'s row under a mask (a word that is not 0 keeps its voxel); 0 for a voxel left out."""
    if mask[unsafe_offset=v] == Float32(0):
        return Int32(0)
    var found = Int32(0)
    for slot in range(GRID_SLOTS):  # small-loop(a voxel's seven entries)
        if grid_has(v, slot, nx, ny, nz) and mask[unsafe_offset=v + grid_step(slot, ny, nz)] != Float32(0):
            found += 1
    return found


@always_inline
def grid_value(img: ImgF32Ptr, weighted: Bool, v: Int, u: Int) -> Float32:
    """The entry (v, u): 1 without an image, else |img[v] - img[u]| and img[v] on the diagonal."""
    if not weighted:
        return Float32(1)
    if u == v:
        return img[unsafe_offset=v]
    var gap = img_sub(img[unsafe_offset=v], img[unsafe_offset=u])
    if gap != gap:
        return img_nan()
    return abs(gap)


@always_inline
def grid_fill(v: Int, nx: Int, ny: Int, nz: Int, img: ImgF32Ptr, weighted: Bool, rank: ImgI32Ptr, start: ImgI32Ptr,
              masked: Bool, side: Int, dense: Bool, indptr: ImgI64Ptr, indices: ImgI32Ptr, data: ImgF32Ptr):
    """Voxel `v`'s row: its offset, columns and values in the CSR arrays, or its cells of the zeroed side x side
    array (`dense`). v = n_x n_y n_z writes the last offset only."""
    var whole = nx * ny * nz
    if masked and v < whole and not grid_kept(rank, v):
        return
    var row = Int(rank[unsafe_offset=v]) if masked else v
    var at = Int(start[unsafe_offset=v]) if masked else grid_row_start(v, nx, ny, nz)
    if not dense:
        indptr[unsafe_offset=row] = Int64(at)
    if v >= whole:
        return
    for slot in range(GRID_SLOTS):  # small-loop(a voxel's seven entries)
        if not grid_has(v, slot, nx, ny, nz):
            continue
        var u = v + grid_step(slot, ny, nz)
        if masked and not grid_kept(rank, u):
            continue
        var col = Int(rank[unsafe_offset=u]) if masked else u
        var value = grid_value(img, weighted, v, u)
        if dense:
            data[unsafe_offset=row * side + col] = value
        else:
            indices[unsafe_offset=at] = Int32(col)
            data[unsafe_offset=at] = value
            at += 1
