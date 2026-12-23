# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The NMF native table's operation codes and their count (moved unchanged out of x_decomp/nmf_native_api.mojo,
which imports them back). A LEAF of the linalg stack: the decomposition rows read the count without importing the
solver. Kept apart from the init codes of x_decomp/nmf_words.mojo: one table, one module."""

comptime NMF_MODE = 0
comptime NMF_VENDOR = 1
comptime NMF_CAPABILITIES = 2
comptime NMF_FIT = 3
comptime NMF_INVERSE = 4
comptime NMF_BATCH = 5  # MiniBatchNMF (lane w736): fit, partial_fit and transform (x_decomp/nmf_batch_words.mojo)
comptime NMF_NATIVE_COUNT = 6
