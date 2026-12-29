# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FAMILY WORDS OF THE SHARED SPARSE-X DOOR (lane split-seams-b, 2026-12-08): what core/member_host_sparse.mojo
reads of the decomposition member (PCA's kind and solver words, its CSR rule `pca_csr_plan` with `pca_csr_exact` and the
covariance bound), of the naive Bayes member (its CSR flag, route bit and densify answer) and of the clusterers that may read
X as distances (`sparse_reads_distances`), moved here unchanged so
that the shared door compiles neither member. core/decomposition_member.mojo and core/naive_bayes_member.mojo import
them back. Words and the CSR rule's compares only (core/pca_exact_run.mojo's refusal text); once per public call."""
from core.member_families import MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_XCLUSTER
from core.pca_exact_run import pca_too_small

comptime DECOMP_KIND_PCA = 0
#: 'auto' on a CSR X takes the exact covariance solver while d * d is at most this many words (2^26: a 256 MB
#: covariance workspace; d up to 8192). A memory bound on the d x d matrix, from the size of the input in
#: front of the door, never a dataset shape (moved here from bindings/pca_csr_fit_door.mojo, lane typed-core-L5).
comptime PCA_CSR_COV_AUTO_WORDS = 1 << 26
comptime DECOMP_SOLVER_AUTO = 3
#: PCA's svd_solver='arpack' and TruncatedSVD's algorithm='arpack' (word 4)
comptime DECOMP_SOLVER_ARPACK = 4


def pca_arpack_refuse(keep_mode: Int, fraction: Float64, count: Int, rows: Int, cols: Int) raises:
    """scikit-learn's `_fit_truncated`: the n_components svd_solver='arpack' takes, an integer from 1 to one less than the
    smaller side."""
    var most = min(rows, cols)
    if keep_mode == 2:
        raise Error("ValueError: n_components='mle' cannot be a string with svd_solver='arpack'")
    if keep_mode == 1 or count < 1 or count > most:
        raise Error("ValueError: n_components=" + (String(fraction) if keep_mode == 1 else String(count)) + " must be between "
            + "1 and min(n_samples, n_features)=" + String(most) + " with svd_solver='arpack'")
    if count == most:
        raise Error("ValueError: n_components=" + String(count) + " must be strictly less than min(n_samples, n_features)="
            + String(most) + " with svd_solver='arpack'")

# THE CSR ROUTE of MultinomialNB / ComplementNB (core/naive_bayes_member.mojo's notes): NB_ROUTE_CSR, the mode's image
# exports x_prep_nb_csr_fit / x_prep_nb_csr_jll; NB_X_CSR, the `call.flags` word (X is CSR, described by
# `call.column_index`); NB_CSR_DENSIFY, an IDENTICAL route's answer in `call.value` (the caller densifies X).
comptime NB_ROUTE_CSR = 256
comptime NB_X_CSR = 562949953421312
comptime NB_CSR_DENSIFY = 1.0


def sparse_reads_distances(family: Int, kind: Int, words: List[Float64]) -> Bool:
    """Whether the state reads X as a matrix of distances: metric='precomputed' in the NEW words of DBSCAN (density.json,
    kind 1, word 3: 3), HDBSCAN (hdbscan.json, word 6: 99) and OPTICS (xcluster.json, kind 3, word 9: 5). Asked only for a
    sparse X that is made dense, once per call."""
    if family == MEMBER_FAMILY_DENSITY:
        return kind == 1 and len(words) > 3 and words[3] == 3.0
    if family == MEMBER_FAMILY_HDBSCAN:
        return len(words) > 6 and words[6] == 99.0
    return family == MEMBER_FAMILY_XCLUSTER and kind == 3 and len(words) > 9 and words[9] == 5.0


def pca_csr_exact(solver: Int, cols: Int) -> Bool:
    """RUN: the CSR fit's path (bindings/pca_csr_fit_door.mojo's rule): the exact covariance solver unless
    'randomized' or 'arpack', or 'auto' past `PCA_CSR_COV_AUTO_WORDS`."""
    return solver != 2 and solver != DECOMP_SOLVER_ARPACK and (solver != DECOMP_SOLVER_AUTO or cols * cols <= PCA_CSR_COV_AUTO_WORDS)


def pca_csr_plan(solver: Int, whiten: Bool, keep_mode: Int, requested: Int, rows: Int, cols: Int) raises -> Int:
    """RUN, the CSR rule of the PCA door (lane sc-sparse-pca-1, moved here by lane typed-core-L5 wave 4d; the
    caller has already tested the CSR's rows ascending, `csr_rows_ascending`): the component count of a CSR fit,
    or 0 when the caller densifies as before (svd_solver 'full', whiten, a fraction or 'mle', or 'auto' past the
    covariance bound asked for min(n_samples, n_features) components or more). `solver` is NEW word [4] (3
    'auto'), `requested` NEW word [1] (-1 None). Refuses in the CSR door's words and order."""
    if whiten or keep_mode != 0 or solver == 1:
        return 0
    var exact = pca_csr_exact(solver, cols)
    if rows < 2 or (not exact and cols < 2):
        raise Error(pca_too_small(rows, cols))
    var count = min(rows, cols)
    if requested < 0:
        if solver == DECOMP_SOLVER_ARPACK or (solver == DECOMP_SOLVER_AUTO and not exact):
            count = min(rows, cols) - 1
    else:
        count = requested
        if solver == DECOMP_SOLVER_ARPACK:
            pca_arpack_refuse(keep_mode, 0.0, count, rows, cols)
        if count < 1 or count > cols:
            raise Error("mojolearn n_components must be in [1, " + String(cols) + "], got " + String(count))
    if exact:
        return count
    if count >= min(rows, cols):
        if solver == DECOMP_SOLVER_AUTO:
            return 0
        raise Error("svd_solver='randomized' needs n_components < min(n_samples, n_features)")
    return count
