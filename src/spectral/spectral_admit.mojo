# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SpectralEmbedding's precomputed-matrix admission in the core (lane fam1-d, 2026-12-06): the shape check the public
fit makes on affinity='precomputed' / 'precomputed_nearest_neighbors' input. Once per fit, on the shape the caller
already holds (no data pass). A sparse graph's triples are the core's own (one count) and its square shape is refused
by spectral/spectral_member.mojo `_given_x` / `_se_given_x`."""


def spectral_check_matrix_square(rows: Int, cols: Int) raises:
    """A dense precomputed distance matrix is square."""
    if cols != rows:
        raise Error("mojolearn SpectralEmbedding: the precomputed distance matrix must be square")
