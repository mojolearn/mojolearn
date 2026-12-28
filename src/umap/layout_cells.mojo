# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAYOUT OPTIMIZERS' CELL THAT BOTH COLUMNS CALL: the gradient clip (the `_clip` each optimizer file held), a body
that imports no device module. The Philox4x32-10 draw of the negative samples is core/philox4x32.mojo's.

No state, no allocation, no launch."""

#: the clip of one coordinate's move (umap-learn's `clip`: [-4, 4])
comptime UMAP_LAYOUT_GRAD_CLIP = Float32(4.0)


@always_inline
def umap_clip(value: Float32) -> Float32:
    """`value` held to [-4, 4] (a NaN passes through, as both compares are false)."""
    if value > UMAP_LAYOUT_GRAD_CLIP:
        return UMAP_LAYOUT_GRAD_CLIP
    if value < -UMAP_LAYOUT_GRAD_CLIP:
        return -UMAP_LAYOUT_GRAD_CLIP
    return value
