/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_sparse.h: A SPARSE X THROUGH THE C LIBRARY (lane sparse, 2026-12-07; docs/plans/C_LIBRARY_SPARSE_INPUT.md,
 * the core's one admission core/sparse_admit.mojo and the host door's C60 rule core/member_host_sparse.mojo).
 * Included by capi_smoke.c (part `sparse`); uses its CHECK / OK / REFUSED / EXPECT_TEXT / last_error. One light
 * fixture: a 6 x 4 count matrix of 11 stored entries, given as CSR, as CSC and as COO. Expectations are the Python
 * behaviour's properties (file:line beside each), never this library's own output:
 *
 *   log1p      Log1pTransformer of a CSR X returns the input's structure with log1p of each stored value, the same
 *              bits as the dense transform at those places (x_prep/sc_prep.mojo:299, one unit for both forms;
 *              C_LIBRARY_SPARSE_INPUT.md 5 row 1); the same matrix as CSC gives the same values in CSC order (the
 *              core's transposition, 4 "CSC input vs CSR input ... must be the same bits"); the dst's pointers and
 *              indices, when named, receive the input's structure
 *   densify    PCA(whiten=True) takes the dense route (bindings/pca_csr_fit_door.mojo:26-30): a sparse fit gives the
 *              dense fit's components_ bits (core/host_sparse_impl.mojo:2-4, the densify is exact); a COO with a
 *              repeated entry is the dense matrix with the two values summed (SciPy's `toarray()`)
 *   pca csr    PCA() fits a canonical CSR on the sparse route and transforms within checks/native_tests/
 *              csr_pca_check.mojo's tolerance of the dense transform (1e-4 relative here, a different fold order:
 *              C_LIBRARY_SPARSE_INPUT.md 4)
 *   nb host    MultinomialNB on the CPU column densifies (core/naive_bayes_member.mojo:158-169: the host image has no
 *              CSR entry): feature_log_prob_ is the dense fit's bits, checked in `identical` mode only (lane sparse2)
 *   dense      KMeans makes a sparse X dense once: its centers are the dense fit's
 *   structure  a CSR column outside the shape is refused in core/csr_structure_check.mojo's words
 *
 * One small part, serial by nature (one library load, a handful of 6-row fits).
 */
#ifndef MOJOLEARN_SMOKE_SPARSE_H
#define MOJOLEARN_SMOKE_SPARSE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SPX_N = 6, SPX_D = 4, SPX_NNZ = 11 };

/* the fixture: row r's stored (column, value) pairs, columns ascending (canonical) */
static const int32_t SPX_PTR[SPX_N + 1] = {0, 2, 3, 5, 7, 8, 11};
static const int32_t SPX_IDX[SPX_NNZ] = {1, 3, 0, 1, 2, 0, 3, 2, 0, 1, 3};
static const float SPX_VAL[SPX_NNZ] = {1, 2, 3, 1, 4, 1, 1, 2, 1, 1, 5};
/* the same matrix as CSC: column c's stored (row, value) pairs, rows ascending */
static const int32_t SPX_CPTR[SPX_D + 1] = {0, 3, 6, 8, 11};
static const int32_t SPX_CIDX[SPX_NNZ] = {1, 3, 5, 0, 2, 5, 2, 4, 0, 3, 5};
static const float SPX_CVAL[SPX_NNZ] = {3, 1, 1, 1, 1, 1, 4, 2, 2, 1, 5};

static void spx_desc(int64_t *w, int64_t layout, int64_t nnz, const void *data, int64_t data_dtype,
                     const void *indices, int64_t index_dtype, const void *pointers, int64_t pointer_dtype,
                     int64_t flags) {
    w[0] = layout;
    w[1] = SPX_N;
    w[2] = SPX_D;
    w[3] = nnz;
    w[4] = (int64_t)(intptr_t)data;
    w[5] = data_dtype;
    w[6] = (int64_t)(intptr_t)indices;
    w[7] = index_dtype;
    w[8] = (int64_t)(intptr_t)pointers;
    w[9] = pointer_dtype;
    w[10] = flags;
    w[11] = 0;
}

static void spx_dense(float *x) {
    memset(x, 0, sizeof(float) * SPX_N * SPX_D);
    for (int r = 0; r < SPX_N; r++)
        for (int e = SPX_PTR[r]; e < SPX_PTR[r + 1]; e++) x[r * SPX_D + SPX_IDX[e]] += SPX_VAL[e];
}

static int64_t spx_new(const char *name, int n, const char **keys, const int64_t *kinds, const double *numbers,
                       const int64_t *integers, int64_t *family, int64_t *state) {
    return mojolearn_estimator_new_named(name, n, keys, kinds, numbers, integers, NULL, NULL, family, state);
}

static int64_t spx_fit(int64_t family, int64_t state, const void *x, int64_t x_dtype, const void *y, int64_t classes) {
    return mojolearn_member_fit(family, state, x, SPX_N, SPX_D, x_dtype, y, y ? SPX_N : 0, y ? 1 : 0,
                                MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, classes, 0, 0, NULL, 0, 0, 0, 0,
                                NULL, NULL, NULL, NULL, NULL, NULL);
}

static int64_t spx_transform(int64_t family, int64_t state, const void *x, int64_t x_dtype, void *dst,
                             int64_t dst_cols, int64_t dst_dtype) {
    return mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, SPX_N, SPX_D, x_dtype, NULL, 0, 0, 0, NULL,
                                 0, 0, dst, SPX_N, dst_cols, dst_dtype, 0, NULL);
}

static void spx_log1p_case(void) {
    int64_t family = -1, state = 0;
    OK(spx_new("Log1pTransformer", 0, NULL, NULL, NULL, NULL, &family, &state));
    float dense[SPX_N * SPX_D], want[SPX_N * SPX_D];
    spx_dense(dense);
    OK(spx_fit(family, state, dense, MOJOLEARN_DTYPE_F32, NULL, 0));
    OK(spx_transform(family, state, dense, MOJOLEARN_DTYPE_F32, want, SPX_D, MOJOLEARN_DTYPE_F32));
    /* CSR in, CSR out: nnz values in the input's order, the structure copied into the dst's own arrays */
    int64_t x[12], dst[12];
    float out[SPX_NNZ];
    int64_t out_ptr[SPX_N + 1];
    int32_t out_idx[SPX_NNZ];
    spx_desc(x, MOJOLEARN_SPARSE_CSR, SPX_NNZ, SPX_VAL, MOJOLEARN_DTYPE_F32, SPX_IDX, MOJOLEARN_DTYPE_I32, SPX_PTR,
             MOJOLEARN_DTYPE_I32, MOJOLEARN_SPARSE_CANONICAL);
    spx_desc(dst, MOJOLEARN_SPARSE_CSR, SPX_NNZ, out, MOJOLEARN_DTYPE_F32, out_idx, MOJOLEARN_DTYPE_I32, out_ptr,
             MOJOLEARN_DTYPE_I64, 0);
    OK(spx_fit(family, state, x, MOJOLEARN_LAYOUT_SPARSE, NULL, 0));
    OK(spx_transform(family, state, x, MOJOLEARN_LAYOUT_SPARSE, dst, SPX_D, MOJOLEARN_LAYOUT_SPARSE));
    for (int r = 0; r < SPX_N; r++) {
        CHECK(out_ptr[r] == SPX_PTR[r], "Log1pTransformer CSR result: indptr[%d] %lld, input %d", r,
              (long long)out_ptr[r], SPX_PTR[r]);
        for (int e = SPX_PTR[r]; e < SPX_PTR[r + 1]; e++) {
            CHECK(out_idx[e] == SPX_IDX[e], "Log1pTransformer CSR result: indices[%d] differs from the input's", e);
            CHECK(memcmp(&out[e], &want[r * SPX_D + SPX_IDX[e]], sizeof(float)) == 0,
                  "Log1pTransformer: CSR value %d is not the dense transform's bits", e);
        }
    }
    /* the same matrix as CSC (float64 values): the values come back in CSC order, the dense transform's bits */
    double cval[SPX_NNZ];
    for (int e = 0; e < SPX_NNZ; e++) cval[e] = (double)SPX_CVAL[e];
    double cout[SPX_NNZ];
    int64_t csc[12], cdst[12];
    spx_desc(csc, MOJOLEARN_SPARSE_CSC, SPX_NNZ, cval, MOJOLEARN_DTYPE_F64, SPX_CIDX, MOJOLEARN_DTYPE_I32, SPX_CPTR,
             MOJOLEARN_DTYPE_I32, MOJOLEARN_SPARSE_CANONICAL);
    spx_desc(cdst, MOJOLEARN_SPARSE_CSC, SPX_NNZ, cout, MOJOLEARN_DTYPE_F64, NULL, MOJOLEARN_DTYPE_I32, NULL,
             MOJOLEARN_DTYPE_I32, 0);
    OK(spx_transform(family, state, csc, MOJOLEARN_LAYOUT_SPARSE, cdst, SPX_D, MOJOLEARN_LAYOUT_SPARSE));
    for (int c = 0; c < SPX_D; c++)
        for (int e = SPX_CPTR[c]; e < SPX_CPTR[c + 1]; e++)
            CHECK(cout[e] == (double)want[SPX_CIDX[e] * SPX_D + c],
                  "Log1pTransformer: CSC value %d (row %d, column %d) is not the dense transform's", e, SPX_CIDX[e], c);
    /* a dense dst for a sparse result: refused in words (the result has X's structure) */
    float wrong[SPX_N * SPX_D];
    REFUSED(spx_transform(family, state, x, MOJOLEARN_LAYOUT_SPARSE, wrong, SPX_D, MOJOLEARN_DTYPE_F32),
            "a dense dst for Log1pTransformer's sparse result");
    /* a column outside the shape: core/csr_structure_check.mojo's words */
    int32_t bad_idx[SPX_NNZ];
    memcpy(bad_idx, SPX_IDX, sizeof bad_idx);
    bad_idx[4] = SPX_D;
    int64_t bad[12];
    spx_desc(bad, MOJOLEARN_SPARSE_CSR, SPX_NNZ, SPX_VAL, MOJOLEARN_DTYPE_F32, bad_idx, MOJOLEARN_DTYPE_I32, SPX_PTR,
             MOJOLEARN_DTYPE_I32, 0);
    REFUSED(spx_fit(family, state, bad, MOJOLEARN_LAYOUT_SPARSE, NULL, 0), "a CSR column outside the shape");
    EXPECT_TEXT("ValueError: Log1pTransformer: a CSR column index lies outside [0, 4)");
    OK(mojolearn_member_free(family, state));
}

static void spx_attr(const char *est, int64_t state, const char *name, float *dst, int64_t count) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, dst, count * (int64_t)sizeof(float), MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    CHECK(r * c == count, "%s.%s holds %lld values, expected %lld", est, name, (long long)(r * c), (long long)count);
}

static void spx_pca_case(void) {
    float dense[SPX_N * SPX_D];
    spx_dense(dense);
    int64_t x[12];
    spx_desc(x, MOJOLEARN_SPARSE_CSR, SPX_NNZ, SPX_VAL, MOJOLEARN_DTYPE_F32, SPX_IDX, MOJOLEARN_DTYPE_I32, SPX_PTR,
             MOJOLEARN_DTYPE_I32, 0);
    /* whiten=True: the dense route, the dense fit's bits; then a COO with one entry split in two (summed) */
    {
        const char *k[2] = {"whiten", "n_components"};
        int64_t kk[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
        double nn[2] = {1, 2};
        int64_t ii[2] = {1, 2};
        int64_t f1 = -1, s1 = 0, f2 = -1, s2 = 0;
        OK(spx_new("PCA", 2, k, kk, nn, ii, &f1, &s1));
        OK(spx_new("PCA", 2, k, kk, nn, ii, &f2, &s2));
        float a[2 * SPX_D], b[2 * SPX_D];
        OK(spx_fit(f1, s1, dense, MOJOLEARN_DTYPE_F32, NULL, 0));
        spx_attr("PCA", s1, "components_", a, 2 * SPX_D);
        OK(spx_fit(f2, s2, x, MOJOLEARN_LAYOUT_SPARSE, NULL, 0));
        spx_attr("PCA", s2, "components_", b, 2 * SPX_D);
        CHECK(memcmp(a, b, sizeof a) == 0, "PCA(whiten=True): the sparse fit is not the dense fit's bits");
        /* COO, int64 indices, row 5's value 5 at column 3 stored as 2 + 3 (out of order, repeated) */
        int64_t rr[SPX_NNZ + 1], cc[SPX_NNZ + 1];
        float vv[SPX_NNZ + 1];
        int at = 0;
        for (int r = SPX_N - 1; r >= 0; r--)
            for (int e = SPX_PTR[r]; e < SPX_PTR[r + 1]; e++) {
                rr[at] = r;
                cc[at] = SPX_IDX[e];
                vv[at] = SPX_VAL[e] == 5.0f ? 2.0f : SPX_VAL[e];
                at++;
            }
        rr[at] = 5;
        cc[at] = 3;
        vv[at] = 3.0f;
        at++;
        int64_t coo[12];
        spx_desc(coo, MOJOLEARN_SPARSE_COO, at, vv, MOJOLEARN_DTYPE_F32, cc, MOJOLEARN_DTYPE_I64, rr,
                 MOJOLEARN_DTYPE_I64, 0);
        OK(spx_fit(f2, s2, coo, MOJOLEARN_LAYOUT_SPARSE, NULL, 0));
        spx_attr("PCA", s2, "components_", b, 2 * SPX_D);
        CHECK(memcmp(a, b, sizeof a) == 0, "PCA(whiten=True): a COO with a repeated entry is not the dense fit");
        OK(mojolearn_member_free(f1, s1));
        OK(mojolearn_member_free(f2, s2));
    }
    /* the CSR route: fits, transforms close to the dense transform of the same model's dense twin */
    {
        const char *k[1] = {"n_components"};
        int64_t kk[1] = {MOJOLEARN_VALUE_INT};
        double nn[1] = {2};
        int64_t ii[1] = {2};
        int64_t f1 = -1, s1 = 0, f2 = -1, s2 = 0;
        OK(spx_new("PCA", 1, k, kk, nn, ii, &f1, &s1));
        OK(spx_new("PCA", 1, k, kk, nn, ii, &f2, &s2));
        OK(spx_fit(f1, s1, dense, MOJOLEARN_DTYPE_F32, NULL, 0));
        OK(spx_fit(f2, s2, x, MOJOLEARN_LAYOUT_SPARSE, NULL, 0));
        float td[SPX_N * 2], ts[SPX_N * 2];
        OK(spx_transform(f1, s1, dense, MOJOLEARN_DTYPE_F32, td, 2, MOJOLEARN_DTYPE_F32));
        OK(spx_transform(f2, s2, x, MOJOLEARN_LAYOUT_SPARSE, ts, 2, MOJOLEARN_DTYPE_F32));
        for (int i = 0; i < SPX_N * 2; i++)
            CHECK(fabsf(fabsf(td[i]) - fabsf(ts[i])) <= 1e-4f * (1.0f + fabsf(td[i])),
                  "PCA CSR transform %d: %g against the dense %g (component signs aside)", i, (double)ts[i],
                  (double)td[i]);
        OK(mojolearn_member_free(f1, s1));
        OK(mojolearn_member_free(f2, s2));
    }
}

static void spx_nb_refuse_case(void) {
    float dense[SPX_N * SPX_D];
    spx_dense(dense);
    int64_t x[12];
    spx_desc(x, MOJOLEARN_SPARSE_CSR, SPX_NNZ, SPX_VAL, MOJOLEARN_DTYPE_F32, SPX_IDX, MOJOLEARN_DTYPE_I32, SPX_PTR,
             MOJOLEARN_DTYPE_I32, 0);
    int32_t y[SPX_N] = {0, 1, 0, 1, 0, 1};
    int64_t f1 = -1, s1 = 0, f2 = -1, s2 = 0;
    OK(spx_new("MultinomialNB", 0, NULL, NULL, NULL, NULL, &f1, &s1));
    OK(spx_new("MultinomialNB", 0, NULL, NULL, NULL, NULL, &f2, &s2));
    OK(spx_fit(f1, s1, dense, MOJOLEARN_DTYPE_F32, y, 2));
    OK(spx_fit(f2, s2, x, MOJOLEARN_LAYOUT_SPARSE, y, 2));
    float a[2 * SPX_D], b[2 * SPX_D];
    spx_attr("MultinomialNB", s1, "feature_log_prob_", a, 2 * SPX_D);
    spx_attr("MultinomialNB", s2, "feature_log_prob_", b, 2 * SPX_D);
    /* the CPU column densifies (the same bits); a device column's CSR route is the dense program's words for integer
       counts below 2^24 (x_prep/fastnb_csr.mojo:50-65): the same bits on every column for this fixture, in
       `identical` mode only (lane sparse2: x_prep/fastnb_csr.mojo:27-30 promises nothing for `fast`, whose reduction
       order is free; the check reads the fit's own mode, numeric_mode_, and is skipped in `fast`) */
    char mode[32];
    memset(mode, 0, sizeof mode);
    int64_t mr = 0, mc = 0, mt = -1;
    OK(mojolearn_estimator_attribute("MultinomialNB", s2, "numeric_mode_", mode, (int64_t)sizeof mode, -1, &mr, &mc,
                                     &mt));
    if (!strcmp(mode, "identical")) {
        CHECK(memcmp(a, b, sizeof a) == 0, "MultinomialNB (identical): the sparse fit is not the dense fit's bits");
    }
    OK(mojolearn_member_free(f1, s1));
    OK(mojolearn_member_free(f2, s2));
    /* KMeans takes a sparse X and makes it dense once: the dense fit's centers */
    int64_t f3 = -1, s3 = 0;
    const char *k[1] = {"n_clusters"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {2};
    int64_t ii[1] = {2};
    OK(spx_new("KMeans", 1, k, kk, nn, ii, &f3, &s3));
    int64_t f4 = -1, s4 = 0;
    OK(spx_new("KMeans", 1, k, kk, nn, ii, &f4, &s4));
    OK(spx_fit(f3, s3, x, MOJOLEARN_LAYOUT_SPARSE, NULL, 0));
    OK(spx_fit(f4, s4, dense, MOJOLEARN_DTYPE_F32, NULL, 0));
    float sparse_centers[2 * SPX_D], dense_centers[2 * SPX_D];
    spx_attr("KMeans", s3, "cluster_centers_", sparse_centers, 2 * SPX_D);
    spx_attr("KMeans", s4, "cluster_centers_", dense_centers, 2 * SPX_D);
    if (!strcmp(mode, "identical"))
        CHECK(memcmp(sparse_centers, dense_centers, sizeof sparse_centers) == 0,
              "KMeans (identical): the sparse fit is not the dense fit's bits");
    OK(mojolearn_member_free(f3, s3));
    OK(mojolearn_member_free(f4, s4));
}

static void smoke_sparse(void) {
    spx_log1p_case();
    spx_pca_case();
    spx_nb_refuse_case();
}

#endif /* MOJOLEARN_SMOKE_SPARSE_H */
