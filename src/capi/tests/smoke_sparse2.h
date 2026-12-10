/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_sparse2.h: A SPARSE RESULT AND THE SPARSE KEYWORD ARRAYS THROUGH THE C LIBRARY (lane sparse2, 2026-12-07;
 * docs/plans/WIRE_WAVE1_CONTRACT.md A3.1(c) and A3.6). Included by capi_smoke.c after smoke_sparse.h and
 * smoke_p3mani.h (part `sparse2`); uses their fixture helpers (spx_*, p3m_*) and capi_smoke.c's CHECK / OK / REFUSED /
 * EXPECT_TEXT. Light fixtures only (the 6 x 4 count matrix of smoke_sparse.h, the 12 x 3 conformance X, a 6 x 8193
 * sparse matrix of 12 entries). Expectations are the Python behaviour's properties (file:line beside each), never this
 * library's own output:
 *
 *   hvg        HighlyVariableGenes.transform of a CSR X returns a CSR of the kept columns (bindings/
 *              prep_sc_hvg_public_door.mojo sc_hvg_public_transform: X's sparse class, k columns): the RESULT's data /
 *              indices / indptr / shape, densified, are the dense transform's bits (the selection copies values);
 *              fit_transform of the CSR gives the same; a dense dst for a sparse X is refused in words
 *   umap       UMAP.fit(X, graph=G) and fit(None, graph=G) (bindings/member_manifold_boundary_door.mojo
 *              _umap_public_fit_graph): G = a fitted model's own graph_ (a symmetric fuzzy CSR); with X the model
 *              transforms, without X transform is refused in Python's words; a CSC graph is refused in the unpack's
 *              words (bindings/umap_graph_input_unpack.mojo: CSR only); metric='precomputed' with X is refused
 *   agglo      AgglomerativeClustering with a sparse connectivity (bindings/hierarchy_connectivity_pyapi_door.mojo):
 *              the CSR and the COO of one matrix (same stored order) give the same labels; a chain over all rows has
 *              one connected component, two chains two (n_connected_components_); a shape other than X's is refused
 *              in Python's words
 *   pca auto   PCA() on a sparse X of 8193 columns takes the CSR rule's randomized 'auto' arm (decomposition_member.mojo
 *              pca_csr_plan: d * d past 2^26 words, n_components None -> min(n_samples, n_features) - 1 = 5)
 *
 * One small part, serial by nature (one library load, a handful of small fits).
 */
#ifndef MOJOLEARN_SMOKE_SPARSE2_H
#define MOJOLEARN_SMOKE_SPARSE2_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* mojolearn_member_call_named with X, an optional array block of one SPARSE entry (`desc`, n x n), no dst, flags and
   a result */
static int64_t sp2_call(int64_t family, int64_t state, int64_t op, const void *x, int64_t rows, int64_t cols,
                        int64_t x_dtype, const int64_t *desc, int64_t n, int64_t flags, int64_t *result) {
    const void *arrays[1] = {desc};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {n, n};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_LAYOUT_SPARSE};
    return mojolearn_member_call_named(family, state, op, x, rows, cols, x_dtype, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL,
                                       NULL, NULL, NULL, NULL, NULL, NULL, desc ? 1 : 0, NULL, desc ? arrays : NULL,
                                       desc ? ranks : NULL, desc ? shapes : NULL, desc ? dtypes : NULL, 0, NULL, NULL,
                                       NULL, NULL, flags, NULL, result);
}

/* a CSR RESULT (data, indices, indptr, shape) densified into `dense` (rows x cols); its result freed */
static void sp2_densify(int64_t result, int64_t rows, int64_t cols, float *dense) {
    int64_t shape[2] = {0, 0}, r = 0, c = 0, t = -1;
    OK(mojolearn_result_get(result, "shape", shape, (int64_t)sizeof shape, MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(shape[0] == rows && shape[1] == cols, "the sparse RESULT's shape is %lld x %lld, expected %lld x %lld",
          (long long)shape[0], (long long)shape[1], (long long)rows, (long long)cols);
    int64_t *indptr = (int64_t *)calloc((size_t)(rows + 1), sizeof(int64_t));
    OK(mojolearn_result_get(result, "indptr", indptr, (rows + 1) * 8, MOJOLEARN_DTYPE_I64, &r, &c, &t));
    int64_t nnz = indptr[rows];
    CHECK(indptr[0] == 0 && nnz >= 0 && nnz <= rows * cols, "the sparse RESULT's indptr [0] %lld, [n] %lld",
          (long long)indptr[0], (long long)nnz);
    int64_t *indices = (int64_t *)calloc((size_t)(nnz > 0 ? nnz : 1), sizeof(int64_t));
    float *data = (float *)calloc((size_t)(nnz > 0 ? nnz : 1), sizeof(float));
    if (nnz > 0) {
        OK(mojolearn_result_get(result, "indices", indices, nnz * 8, MOJOLEARN_DTYPE_I64, &r, &c, &t));
        OK(mojolearn_result_get(result, "data", data, nnz * 4, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    }
    memset(dense, 0, sizeof(float) * (size_t)(rows * cols));
    for (int64_t i = 0; i < rows; i++)
        for (int64_t e = indptr[i]; e < indptr[i + 1]; e++) {
            CHECK(indices[e] >= 0 && indices[e] < cols, "the sparse RESULT's column %lld outside [0, %lld)",
                  (long long)indices[e], (long long)cols);
            if (indices[e] >= 0 && indices[e] < cols) dense[i * cols + indices[e]] = data[e];
        }
    free(indptr);
    free(indices);
    free(data);
    OK(mojolearn_result_free(result));
}

static int64_t sp2_hvg(int64_t *family, int64_t *state) {
    const char *k[3] = {"flavor", "n_top_genes", "n_bins"};
    int64_t kk[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {0, 2, 1};
    int64_t ii[3] = {0, 2, 1};
    const char *tt[3] = {"seurat", NULL, NULL};
    return mojolearn_estimator_new_named("HighlyVariableGenes", 3, k, kk, nn, ii, tt, NULL, family, state);
}

static void sp2_hvg_case(void) {
    float dense[SPX_N * SPX_D], want[SPX_N * 2], got[SPX_N * 2];
    spx_dense(dense);
    int64_t x[12];
    spx_desc(x, MOJOLEARN_SPARSE_CSR, SPX_NNZ, SPX_VAL, MOJOLEARN_DTYPE_F32, SPX_IDX, MOJOLEARN_DTYPE_I32, SPX_PTR,
             MOJOLEARN_DTYPE_I32, MOJOLEARN_SPARSE_CANONICAL);
    int64_t f1 = -1, s1 = 0, f2 = -1, s2 = 0;
    OK(sp2_hvg(&f1, &s1));
    OK(spx_fit(f1, s1, dense, MOJOLEARN_DTYPE_F32, NULL, 0));
    OK(spx_transform(f1, s1, dense, MOJOLEARN_DTYPE_F32, want, 2, MOJOLEARN_DTYPE_F32));
    /* transform of the CSR: a RESULT of the kept columns, the dense transform's bits */
    int64_t result = 0;
    OK(sp2_call(f1, s1, MOJOLEARN_OP_TRANSFORM, x, SPX_N, SPX_D, MOJOLEARN_LAYOUT_SPARSE, NULL, 0, 0, &result));
    CHECK(result != 0, "HighlyVariableGenes.transform of a CSR X answered no RESULT");
    if (result != 0) {
        sp2_densify(result, SPX_N, 2, got);
        CHECK(memcmp(got, want, sizeof want) == 0, "HighlyVariableGenes: the CSR transform is not the dense transform");
    }
    /* a dense dst for the sparse result: refused in words */
    REFUSED(spx_transform(f1, s1, x, MOJOLEARN_LAYOUT_SPARSE, got, 2, MOJOLEARN_DTYPE_F32),
            "a dense dst for HighlyVariableGenes' sparse result");
    /* fit_transform of the CSR (the door's fit then transform): the same kept columns */
    OK(sp2_hvg(&f2, &s2));
    result = 0;
    OK(sp2_call(f2, s2, MOJOLEARN_OP_FIT, x, SPX_N, SPX_D, MOJOLEARN_LAYOUT_SPARSE, NULL, 0, MOJOLEARN_OP_TRANSFORM,
                &result));
    CHECK(result != 0, "HighlyVariableGenes.fit_transform of a CSR X answered no RESULT");
    if (result != 0) {
        sp2_densify(result, SPX_N, 2, got);
        CHECK(memcmp(got, want, sizeof want) == 0, "HighlyVariableGenes: the CSR fit_transform is not the dense one");
    }
    OK(mojolearn_member_free(f1, s1));
    OK(mojolearn_member_free(f2, s2));
}

static void sp2_umap_case(void) {
    int64_t f0 = -1, s0 = 0;
    OK(p3m_umap(0, NULL, NULL, NULL, NULL, NULL, NULL, &f0, &s0));
    OK(p3m_fit(f0, s0, NULL, MOJOLEARN_DTYPE_F32, 0));
    int64_t *gp = NULL;
    int32_t *gi = NULL;
    float *gd = NULL;
    int64_t nnz = p3m_graph(s0, P3M_N, &gp, &gi, &gd);
    if (nnz <= 0 || !gp) {
        CHECK(0, "UMAP.graph_ of the base fit is empty");
        OK(mojolearn_member_free(f0, s0));
        return;
    }
    int64_t g[12];
    p3m_sparse(g, MOJOLEARN_SPARSE_CSR, P3M_N, nnz, gd, MOJOLEARN_DTYPE_F32, gi, MOJOLEARN_DTYPE_I32, gp,
               MOJOLEARN_DTYPE_I64, 0);
    /* fit(X, graph=G): fitted at the layout, X kept, transform served */
    int64_t f1 = -1, s1 = 0;
    OK(p3m_umap(0, NULL, NULL, NULL, NULL, NULL, NULL, &f1, &s1));
    OK(sp2_call(f1, s1, MOJOLEARN_OP_FIT, MOJOLEARN_CONFORMANCE_X, P3M_N, P3M_D, MOJOLEARN_DTYPE_F32, g, P3M_N, 0,
                NULL));
    float e1[P3M_N * P3M_C];
    p3m_embedding("UMAP", s1, e1, P3M_N);
    for (int i = 0; i < P3M_N * P3M_C; i++) CHECK(isfinite(e1[i]), "UMAP fit(X, graph=G): embedding %d not finite", i);
    float out[P3M_N * P3M_C];
    OK(mojolearn_member_call(f1, s1, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CONFORMANCE_X, P3M_N, P3M_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, out, P3M_N, P3M_C,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
    /* fit(None, graph=G): no rows, transform refused in Python's words */
    int64_t f2 = -1, s2 = 0;
    OK(p3m_umap(0, NULL, NULL, NULL, NULL, NULL, NULL, &f2, &s2));
    OK(sp2_call(f2, s2, MOJOLEARN_OP_FIT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, g, P3M_N, 0, NULL));
    REFUSED(mojolearn_member_call(f2, s2, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CONFORMANCE_X, P3M_N, P3M_D,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, out, P3M_N, P3M_C,
                                  MOJOLEARN_DTYPE_F32, 0, NULL), "transform of a UMAP fitted from a graph alone");
    EXPECT_TEXT("ValueError: UMAP transform needs the training rows: this model was fitted from a graph without X; "
                "fit(X, graph=...) keeps X for transform");
    /* the same graph as CSC (it is symmetric): Python's unpack takes CSR only */
    int64_t csc[12];
    p3m_sparse(csc, MOJOLEARN_SPARSE_CSC, P3M_N, nnz, gd, MOJOLEARN_DTYPE_F32, gi, MOJOLEARN_DTYPE_I32, gp,
               MOJOLEARN_DTYPE_I64, 0);
    REFUSED(sp2_call(f2, s2, MOJOLEARN_OP_FIT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, csc, P3M_N, 0, NULL),
            "a CSC UMAP graph");
    EXPECT_TEXT("TypeError: UMAP graph must be a SciPy CSR matrix (csr_matrix or csr_array) or an (indptr, indices, "
                "data) tuple; got a CSC matrix (convert another sparse format with .tocsr() first)");
    /* metric='precomputed' with X: Python's refusal */
    int64_t f3 = -1, s3 = 0;
    const char *mk[1] = {"metric"};
    int64_t mkk[1] = {MOJOLEARN_VALUE_TEXT};
    const char *mt[1] = {"precomputed"};
    OK(p3m_umap(1, mk, mkk, NULL, NULL, mt, NULL, &f3, &s3));
    REFUSED(sp2_call(f3, s3, MOJOLEARN_OP_FIT, MOJOLEARN_CONFORMANCE_X, P3M_N, P3M_D, MOJOLEARN_DTYPE_F32, g, P3M_N, 0,
                     NULL), "UMAP metric='precomputed' with X and graph=");
    EXPECT_TEXT("ValueError: UMAP metric='precomputed' takes its distances from graph= and no X: call fit(None, graph=D)");
    free(gp);
    free(gi);
    free(gd);
    OK(mojolearn_member_free(f0, s0));
    OK(mojolearn_member_free(f1, s1));
    OK(mojolearn_member_free(f2, s2));
    OK(mojolearn_member_free(f3, s3));
}

enum { SP2_N = MOJOLEARN_CONFORMANCE_ROWS, SP2_D = MOJOLEARN_CONFORMANCE_COLS };

/* a symmetric chain connectivity over the rows (i ~ i + 1), split into two chains at `cut` (cut <= 0: one chain), as
   CSR (int32 pointers and indices, float32 ones) and as COO in the same stored order; returns nnz */
static int64_t sp2_chain(int cut, int32_t *ptr, int32_t *idx, float *val, int32_t *rows) {
    int64_t at = 0;
    for (int i = 0; i < SP2_N; i++) {
        ptr[i] = (int32_t)at;
        if (i > 0 && i != cut) {
            idx[at] = i - 1;
            rows[at] = i;
            val[at++] = 1.0f;
        }
        if (i + 1 < SP2_N && i + 1 != cut) {
            idx[at] = i + 1;
            rows[at] = i;
            val[at++] = 1.0f;
        }
    }
    ptr[SP2_N] = (int32_t)at;
    return at;
}

static void sp2_agglo_labels(int64_t family, int64_t state, int32_t *labels, double *components) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("AgglomerativeClustering", state, "labels_", labels,
                                     (int64_t)(SP2_N * sizeof(int32_t)), MOJOLEARN_DTYPE_I32, &r, &c, &t));
    OK(mojolearn_estimator_attribute("AgglomerativeClustering", state, "n_connected_components_", components,
                                     (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &r, &c, &t));
    (void)family;
}

static void sp2_agglo_case(void) {
    int32_t ptr[SP2_N + 1], idx[2 * SP2_N], rows[2 * SP2_N];
    float val[2 * SP2_N];
    int64_t nnz = sp2_chain(0, ptr, idx, val, rows);
    int64_t csr[12], coo[12];
    p3m_sparse(csr, MOJOLEARN_SPARSE_CSR, SP2_N, nnz, val, MOJOLEARN_DTYPE_F32, idx, MOJOLEARN_DTYPE_I32, ptr,
               MOJOLEARN_DTYPE_I32, 0);
    p3m_sparse(coo, MOJOLEARN_SPARSE_COO, SP2_N, nnz, val, MOJOLEARN_DTYPE_F32, idx, MOJOLEARN_DTYPE_I32, rows,
               MOJOLEARN_DTYPE_I32, 0);
    int64_t f1 = -1, s1 = 0, f2 = -1, s2 = 0;
    OK(spx_new("AgglomerativeClustering", 0, NULL, NULL, NULL, NULL, &f1, &s1));
    OK(spx_new("AgglomerativeClustering", 0, NULL, NULL, NULL, NULL, &f2, &s2));
    OK(sp2_call(f1, s1, MOJOLEARN_OP_FIT, MOJOLEARN_CONFORMANCE_X, SP2_N, SP2_D, MOJOLEARN_DTYPE_F32, csr, SP2_N, 0,
                NULL));
    OK(sp2_call(f2, s2, MOJOLEARN_OP_FIT, MOJOLEARN_CONFORMANCE_X, SP2_N, SP2_D, MOJOLEARN_DTYPE_F32, coo, SP2_N, 0,
                NULL));
    int32_t a[SP2_N], b[SP2_N];
    double ca = -1.0, cb = -1.0;
    sp2_agglo_labels(f1, s1, a, &ca);
    sp2_agglo_labels(f2, s2, b, &cb);
    CHECK(memcmp(a, b, sizeof a) == 0, "AgglomerativeClustering: the CSR and the COO connectivity give other labels");
    CHECK(ca == 1.0 && cb == 1.0, "AgglomerativeClustering: a chain connectivity has %g / %g components, expected 1",
          ca, cb);
    /* two chains (rows 0-5, 6-11): two connected components */
    nnz = sp2_chain(SP2_N / 2, ptr, idx, val, rows);
    p3m_sparse(csr, MOJOLEARN_SPARSE_CSR, SP2_N, nnz, val, MOJOLEARN_DTYPE_F32, idx, MOJOLEARN_DTYPE_I32, ptr,
               MOJOLEARN_DTYPE_I32, 0);
    OK(sp2_call(f1, s1, MOJOLEARN_OP_FIT, MOJOLEARN_CONFORMANCE_X, SP2_N, SP2_D, MOJOLEARN_DTYPE_F32, csr, SP2_N, 0,
                NULL));
    sp2_agglo_labels(f1, s1, a, &ca);
    CHECK(ca == 2.0, "AgglomerativeClustering: two chains have %g components, expected 2", ca);
    /* a connectivity of another side than X's rows: Python's words */
    int64_t small[12];
    p3m_sparse(small, MOJOLEARN_SPARSE_CSR, SP2_N - 1, 0, val, MOJOLEARN_DTYPE_F32, idx, MOJOLEARN_DTYPE_I32, ptr,
               MOJOLEARN_DTYPE_I32, 0);
    REFUSED(sp2_call(f2, s2, MOJOLEARN_OP_FIT, MOJOLEARN_CONFORMANCE_X, SP2_N, SP2_D, MOJOLEARN_DTYPE_F32, small,
                     SP2_N - 1, 0, NULL), "a connectivity of another shape");
    char want[96];
    snprintf(want, sizeof want, "ValueError: Wrong shape for connectivity matrix when X has %d samples", SP2_N);
    EXPECT_TEXT(want);
    OK(mojolearn_member_free(f1, s1));
    OK(mojolearn_member_free(f2, s2));
}

enum { SP2_WIDE = 8193 };

static void sp2_pca_auto_case(void) {
    int32_t ptr[SPX_N + 1], idx[2 * SPX_N];
    float val[2 * SPX_N];
    for (int r = 0; r < SPX_N; r++) {
        ptr[r] = 2 * r;
        idx[2 * r] = r;
        val[2 * r] = (float)(r + 1);
        idx[2 * r + 1] = 8000 + r;
        val[2 * r + 1] = 2.0f;
    }
    ptr[SPX_N] = 2 * SPX_N;
    int64_t w[12] = {MOJOLEARN_SPARSE_CSR, SPX_N, SP2_WIDE, 2 * SPX_N, (int64_t)(intptr_t)val, MOJOLEARN_DTYPE_F32,
                     (int64_t)(intptr_t)idx, MOJOLEARN_DTYPE_I32, (int64_t)(intptr_t)ptr, MOJOLEARN_DTYPE_I32,
                     MOJOLEARN_SPARSE_CANONICAL, 0};
    int64_t family = -1, state = 0;
    OK(spx_new("PCA", 0, NULL, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, w, SPX_N, SP2_WIDE, MOJOLEARN_LAYOUT_SPARSE, NULL, 0, 0, MOJOLEARN_DTYPE_I32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                            NULL));
    double kept = -1.0;
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("PCA", state, "n_components_", &kept, (int64_t)sizeof kept, MOJOLEARN_DTYPE_F64,
                                     &r, &c, &t));
    CHECK(kept == (double)(SPX_N - 1), "PCA('auto') of a 6 x %d CSR kept %g components; the randomized arm keeps %d",
          SP2_WIDE, kept, SPX_N - 1);
    OK(mojolearn_member_free(family, state));
}

static void smoke_sparse2(void) {
    sp2_hvg_case();
    sp2_umap_case();
    sp2_agglo_case();
    sp2_pca_auto_case();
}

#endif /* MOJOLEARN_SMOKE_SPARSE2_H */
