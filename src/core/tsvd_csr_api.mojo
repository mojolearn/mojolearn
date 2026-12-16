# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse (CSR) routes of the decomposition image's TruncatedSVD ABI
(lane sc-sparse-pca-1, 2026-11-28; x_decomp/csr_pca.mojo), for TruncatedSVD
(uncentred) and PCA (implicitly centred) alike: the randomized fit (with its
projection when the block names an output) and the projection alone. Kept
out of core/tsvd_native_api.mojo so the bindings that import that ABI (the
estimator and fold images, the members) keep their source closure: only the
decomposition image and the CSR doors read these words.

The routes travel in `TSVDFitRequest.route`; for them `source` is the
address of the TSVD_CSR_WORDS block below, not of X. The image reports
TSVD_CAP_CSR in its capabilities word."""

comptime TSVD_CSR_FIT = 6
comptime TSVD_CSR_PROJECT = 7
#: PCA's exact sparse fit: the centred covariance accumulated from the CSR, then the dense covariance solver's
#: eigen-solve (the orchestrator's addition of 2026-11-28).
comptime TSVD_CSR_COV = 8
comptime TSVD_CAP_CSR = 64
#: The CSR block (Int words): the int32 offsets (rows + 1), int32 columns and float32 values (nnz each)
#: addresses, nnz, 1 to centre (PCA) or 0 (TruncatedSVD), the column means (fit: output, project: input, 0
#: for none), the projection output (0 for none), the noise variance output (one float64, 0 for none).
comptime TSVD_CSR_PTR = 0
comptime TSVD_CSR_IDX = 1
comptime TSVD_CSR_VAL = 2
comptime TSVD_CSR_NNZ = 3
comptime TSVD_CSR_CENTER = 4
comptime TSVD_CSR_MEAN = 5
comptime TSVD_CSR_PROJECTION = 6
comptime TSVD_CSR_NOISE = 7
comptime TSVD_CSR_WORDS = 8
