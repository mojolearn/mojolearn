# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""INTERPOLATIVE DECOMPOSITIONS (lane w1236, 2026-12-31), scipy.linalg.interpolative: decompose.mojo chooses the columns of a matrix
or of a linear operator and writes the others in them, and makes singular values of that; norm_estimate.mojo has the power
iteration of a spectral norm; interpolative_fn_entry.mojo the public functions over both, rules_interpolative.mojo their gradients.
The factorizations are the column's own kit (x_decomp/linalg_ops_kit_run.mojo, decomposition/planar_kit.mojo)."""
