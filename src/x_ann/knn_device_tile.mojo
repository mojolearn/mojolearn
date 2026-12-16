# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The threadgroup width of the exact k-NN graph kernels: a leaf read by
`x_ann/knn_device.mojo` (every build) and by its fast-only chunked arm
(`x_ann/knn_device_fast.mojo`), so the arm does not import the module it
was cut from.
"""

#: rows per threadgroup (one thread each)
comptime KTB = 128
