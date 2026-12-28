# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE AREA UNDER A BINARY ROC CURVE FROM ITS PAIR COUNT: what the device kernel (metrics/impl/binary_ranking.mojo) and the
CPU column (metrics/host/classification_oracle.mojo) make of their exact integers. No accelerator import."""


def ranking_area(total: Int64, positives: Int64, negatives: Int64) -> Float64:
    """The share of the pairs of a positive and a negative row whose positive scores higher, a tie counting a half: `total` is
    twice that count. Host arithmetic on every column, in binary64: the count passes 2^24 at a few thousand rows."""
    return Float64(total) / Float64(2 * positives * negatives)
