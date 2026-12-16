# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SpectralEmbedding's precomputed-graph admission in the core (lane fam1-d, 2026-12-06): the three shape checks the
public fit makes on affinity='precomputed' / 'precomputed_nearest_neighbors' input that lived only in the Python
adapter (bindings/cfb_spectral_admit_unpack.mojo:265 `_knn_admit`, :283 / :288 / :294), here byte for byte so the C,
R and Mojo callers of spectral/spectral_member.mojo are refused in the same words. Typed Mojo only. Each runs once per
fit, on the shapes the caller already holds (no data pass).

THE PYTHON ADAPTER KEEPS ITS COPY FOR NOW (fam1-common.md: nothing under bindings/ changes in this pass): the Python
pass makes `_knn_admit` call these and deletes its own lines (one body)."""


def spectral_check_graph_square(rows: Int, cols: Int) raises:
    """A sparse precomputed distance graph's declared shape is square."""
    if rows != cols:
        raise Error("mojolearn SpectralEmbedding: the precomputed distance graph must be square")


def spectral_check_graph_triples(row_count: Int, col_count: Int, value_count: Int) raises:
    """The graph's COO row, column and value arrays hold one entry each per edge."""
    if not (row_count == col_count and col_count == value_count):
        raise Error("mojolearn SpectralEmbedding: the precomputed graph's row, col and data differ in length")


def spectral_check_matrix_square(rows: Int, cols: Int) raises:
    """A dense precomputed distance matrix is square."""
    if cols != rows:
        raise Error("mojolearn SpectralEmbedding: the precomputed distance matrix must be square")
