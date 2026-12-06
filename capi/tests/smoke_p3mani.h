/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3mani.h: UMAP AND TSNE, WHAT PASS 3 BROUGHT INTO THE C LIBRARY (lane M-MANI, 2026-12-06;
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-MANI). Included by capi_smoke.c (part `p3mani`); uses its CHECK / OK /
 * REFUSED / EXPECT_TEXT / last_error and the conformance fixture of conformance.h (the shared 12 x 3 X). Expectations
 * come from the Python behaviour's source (file:line beside each) or are properties the Python docstrings state,
 * never this library's own output:
 *
 *   categorical  UMAP(target_metric='categorical', the default) fitted with numeric labels {3, 7, -1} (float64) and
 *                with {0, 1, -1} (int64) gives the SAME embedding bits, and TEXT labels {"b", "c"} the same bits as
 *                {0, 1}: the Python door codes labels other than -1 as 0.. in ascending order and keeps -1 as the
 *                unknown label (bindings/mani_umap_native_door.mojo :191-199 `_umap_codes`, :160-188; strs coded by
 *                their order, :233-241), so equal codes are equal fits (one seed, one column)
 *   graph_       a list of three items (indptr int64 n + 1, indices int32 nnz, data float32 nnz), CSR with columns
 *                ascending within a row, the graph SYMMETRIC with weights in (0, 1] (bindings/mojolearn/_umap_impl.py
 *                :164-173, the fuzzy simplicial set's membership strengths), and kept: a second read is the same
 *                bytes (:171-172 "kept until the next fit")
 *   input_copied_ False on the C path (C_LIBRARY_PASS3_SPEC.md 2.3: C26 constant)
 *   metric_kwds  minkowski with {'p': 3} fits; the door's three refusals at construction, word for word
 *                (bindings/umap_parameters_native_door.mojo :210-221)
 *   precomputed  a dense X is refused in words; a k-NN distance CSR X (MOJOLEARN_LAYOUT_SPARSE with the
 *                mojolearn_sparse descriptor of docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1, 4 neighbors a row, as
 *                _umap_impl.py :269-274 asks for n_neighbors=5) fits, its one-based int32 / int64 / float64 form to
 *                the same bits, a bad last offset and a CSC layout are refused, graph_ is read, transform is refused in Python's
 *                words (bindings/mani_umap_native_door.mojo :372-373) and n_features_in_ is n (Python's d = n,
 *                bindings/member_manifold_boundary_door.mojo :886, :972); a CSR X with another metric is refused in
 *                Python's sparse-X words (bindings/admitted_input_unpack.mojo `classical_refuse_sparse`)
 *   tsne         TSNE.fit_loop_ is (n_iter_, milliseconds >= 0) (bindings/mani_tsne_native_unpack.mojo :265-267);
 *                TSNE(init=<array>) fits twice to the same bits, and a wrong-shaped array is refused at the fit in the
 *                door's words (x_ann/mani_tsne_run.mojo :85-87 `tsne_init_shape_refusal`)
 *
 * One small part, serial by nature (its cases share one library load and fit 12 rows).
 */
#ifndef MOJOLEARN_SMOKE_P3MANI_H
#define MOJOLEARN_SMOKE_P3MANI_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { P3M_N = MOJOLEARN_CONFORMANCE_ROWS, P3M_D = MOJOLEARN_CONFORMANCE_COLS, P3M_C = 2 };

/* the sparse X form of docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1: capi/mojolearn_core.h's mojolearn_sparse and
   MOJOLEARN_LAYOUT_SPARSE / MOJOLEARN_SPARSE_* (ABI 10, wired by W1C-CAPI); the case builds the descriptor as its twelve
   int64 words (the same layout, MOJOLEARN_SPARSE_WORDS) */
_Static_assert(sizeof(mojolearn_sparse) == MOJOLEARN_SPARSE_WORDS * sizeof(int64_t), "mojolearn_sparse is 12 words");

/* a mojolearn_sparse descriptor as its twelve int64 words (layout, rows, cols, nnz, data, data dtype, indices, index
   dtype, pointers, pointer dtype, flags, reserved) */
static void p3m_sparse(int64_t *w, int64_t layout, int64_t n, int64_t nnz, const void *data, int64_t data_dtype,
                       const void *indices, int64_t index_dtype, const void *pointers, int64_t pointer_dtype,
                       int64_t flags) {
    w[0] = layout;
    w[1] = n;
    w[2] = n;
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

/* a fit of a sparse X (the descriptor `w`, n x n) with no y */
static int64_t p3m_fit_sparse(int64_t family, int64_t state, const int64_t *w, int64_t n) {
    return mojolearn_member_fit(family, state, w, n, n, MOJOLEARN_LAYOUT_SPARSE, NULL, 0, 0, 0, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* a UMAP made by name with n_neighbors=5, n_epochs=30, random_state=7 and up to three more values */
static int64_t p3m_umap(int n_more, const char **more_keys, const int64_t *more_kinds, const double *more_numbers,
                        const int64_t *more_integers, const char **more_texts, const double *const *more_tuples,
                        int64_t *family, int64_t *state) {
    const char *k[6] = {"n_neighbors", "n_epochs", "random_state", NULL, NULL, NULL};
    int64_t kk[6] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, 0, 0, 0};
    double nn[6] = {5, 30, 7, 0, 0, 0};
    int64_t ii[6] = {5, 30, 7, 0, 0, 0};
    const char *tt[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    const double *uu[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    for (int i = 0; i < n_more && i < 3; i++) {
        k[3 + i] = more_keys[i];
        kk[3 + i] = more_kinds[i];
        nn[3 + i] = more_numbers ? more_numbers[i] : 0.0;
        ii[3 + i] = more_integers ? more_integers[i] : 0;
        tt[3 + i] = more_texts ? more_texts[i] : NULL;
        uu[3 + i] = more_tuples ? more_tuples[i] : NULL;
    }
    return mojolearn_estimator_new_named("UMAP", 3 + n_more, k, kk, nn, ii, tt, uu, family, state);
}

/* fit X (the shared fixture) with y of y_dtype (NULL: none), classes as the C call takes them */
static int64_t p3m_fit(int64_t family, int64_t state, const void *y, int64_t y_dtype, int64_t classes) {
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3M_N, P3M_D, MOJOLEARN_DTYPE_F32, y,
                                y ? P3M_N : 0, y ? 1 : 0, y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, classes, 0, 0, NULL, 0,
                                0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static void p3m_embedding(const char *est, int64_t state, float *dst, int64_t rows) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, "embedding_", dst, rows * P3M_C * (int64_t)sizeof(float),
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r == rows && c == P3M_C, "%s.embedding_ is %lld x %lld, expected %lld x %d", est, (long long)r, (long long)c,
          (long long)rows, P3M_C);
}

/* graph_ read whole (three items) and checked against Python's documented form (header); the arrays are returned */
static int64_t p3m_graph(int64_t state, int64_t n, int64_t **indptr_out, int32_t **indices_out, float **data_out) {
    int64_t items = -1, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute_items("UMAP", state, "graph_", &items));
    CHECK(items == 3, "UMAP.graph_ has %lld items, expected 3 (indptr, indices, data)", (long long)items);
    if (items != 3) return -1;
    int64_t *indptr = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    OK(mojolearn_estimator_attribute_item("UMAP", state, "graph_", 0, indptr, (n + 1) * 8, -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_I64 && r * c == n + 1, "graph_[0] (indptr): dtype %lld, %lld values", (long long)t,
          (long long)(r * c));
    int64_t nnz = indptr[n];
    CHECK(indptr[0] == 0 && nnz > 0, "graph_ indptr[0] %lld, nnz %lld", (long long)indptr[0], (long long)nnz);
    int32_t *indices = (int32_t *)calloc((size_t)(nnz > 0 ? nnz : 1), sizeof(int32_t));
    float *data = (float *)calloc((size_t)(nnz > 0 ? nnz : 1), sizeof(float));
    OK(mojolearn_estimator_attribute_item("UMAP", state, "graph_", 1, indices, nnz * 4, -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_I32 && r * c == nnz, "graph_[1] (indices): dtype %lld, %lld values for nnz %lld",
          (long long)t, (long long)(r * c), (long long)nnz);
    OK(mojolearn_estimator_attribute_item("UMAP", state, "graph_", 2, data, nnz * 4, -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_F32 && r * c == nnz, "graph_[2] (data): dtype %lld, %lld values for nnz %lld",
          (long long)t, (long long)(r * c), (long long)nnz);
    for (int64_t i = 0; i < n; i++) {
        CHECK(indptr[i] <= indptr[i + 1], "graph_ indptr decreases at row %lld", (long long)i);
        for (int64_t e = indptr[i]; e < indptr[i + 1]; e++) {
            CHECK(indices[e] >= 0 && indices[e] < n, "graph_ column %d out of range", indices[e]);
            if (e > indptr[i]) CHECK(indices[e] > indices[e - 1], "graph_ row %lld: columns not ascending", (long long)i);
            CHECK(isfinite(data[e]) && data[e] > 0.0f && data[e] <= 1.0f, "graph_ weight %g outside (0, 1]",
                  (double)data[e]);
            /* symmetric: (j, i) is stored with the same weight */
            int found = 0;
            int64_t j = indices[e];
            for (int64_t f = indptr[j]; f < indptr[j + 1]; f++)
                if (indices[f] == (int32_t)i) found = (data[f] == data[e]);
            CHECK(found, "graph_ is not symmetric at (%lld, %lld)", (long long)i, (long long)j);
        }
    }
    *indptr_out = indptr;
    *indices_out = indices;
    *data_out = data;
    return nnz;
}

static void p3m_categorical_case(void) {
    const char *est = "UMAP";
    const double y_num[P3M_N] = {3, 3, 3, 3, 3, 3, 7, 7, 7, 7, -1, -1};
    const int64_t y_int[P3M_N] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1};
    float e1[P3M_N * P3M_C], e2[P3M_N * P3M_C], e3[P3M_N * P3M_C], e4[P3M_N * P3M_C];
    int64_t family = -1, state = 0;
    OK(p3m_umap(0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    /* classes 0: target_metric='categorical' takes y as labels (the schema's y_by_param, spec C41) */
    OK(p3m_fit(family, state, y_num, MOJOLEARN_DTYPE_F64, 0));
    p3m_embedding(est, state, e1, P3M_N);
    OK(p3m_fit(family, state, y_int, MOJOLEARN_DTYPE_I64, 0));
    p3m_embedding(est, state, e2, P3M_N);
    CHECK(memcmp(e1, e2, sizeof e1) == 0, "UMAP categorical: labels {3, 7, -1} and {0, 1, -1} fit differently");
    /* every label -1 (no class): Python fits it, every code -1 (bindings/mani_umap_native_door.mojo `_umap_target`,
       the -1 rows coded -1; audit-p3-m-mani: the C member refused a class count of 0) */
    {
        int64_t y_unknown[P3M_N];
        for (int i = 0; i < P3M_N; i++) y_unknown[i] = -1;
        float e0[P3M_N * P3M_C];
        OK(p3m_fit(family, state, y_unknown, MOJOLEARN_DTYPE_I64, 0));
        p3m_embedding(est, state, e0, P3M_N);
        for (int i = 0; i < P3M_N * P3M_C; i++) CHECK(isfinite(e0[i]), "UMAP categorical all -1: embedding not finite");
    }
    /* TEXT labels against their order's codes, all labelled */
    const int64_t y_two[P3M_N] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
    static const char y_text[] = "b\0b\0b\0b\0b\0b\0c\0c\0c\0c\0c\0c";
    OK(p3m_fit(family, state, y_two, MOJOLEARN_DTYPE_I64, 0));
    p3m_embedding(est, state, e3, P3M_N);
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3M_N, P3M_D, MOJOLEARN_DTYPE_F32, y_text, P3M_N, 1,
                            MOJOLEARN_DTYPE_TEXT, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0,
                            0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    p3m_embedding(est, state, e4, P3M_N);
    CHECK(memcmp(e3, e4, sizeof e3) == 0, "UMAP categorical: TEXT labels {b, c} and {0, 1} fit differently");
    /* graph_ of the supervised fit, then read again: the same bytes (kept until the next fit) */
    int64_t *p1 = NULL, *p2 = NULL;
    int32_t *i1 = NULL, *i2 = NULL;
    float *d1 = NULL, *d2 = NULL;
    int64_t nnz1 = p3m_graph(state, P3M_N, &p1, &i1, &d1);
    int64_t nnz2 = p3m_graph(state, P3M_N, &p2, &i2, &d2);
    if (nnz1 > 0 && nnz1 == nnz2) {
        CHECK(memcmp(p1, p2, (size_t)(P3M_N + 1) * 8) == 0 && memcmp(i1, i2, (size_t)nnz1 * 4) == 0
              && memcmp(d1, d2, (size_t)nnz1 * 4) == 0, "UMAP.graph_ read twice differs");
    }
    free(p1); free(p2); free(i1); free(i2); free(d1); free(d2);
    /* input_copied_: False on the C path (a float32 row-major X is not cast). A BYTE attribute (MOJOLEARN_DTYPE_U8, a
     * Python bool) is copied AS STORED only, one byte (capi/mojolearn_core.h, mojolearn_estimator_attribute: "a
     * converted dtype is refused in the converter's words"), so it is read with dst_dtype -1 */
    uint8_t copied = 2;
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, "input_copied_", &copied, (int64_t)sizeof copied, -1, &r, &c, &t));
    CHECK(r * c == 1 && t == MOJOLEARN_DTYPE_U8, "UMAP.input_copied_ is %lld x %lld of dtype %lld, not one byte",
          (long long)r, (long long)c, (long long)t);
    CHECK(copied == 0, "UMAP.input_copied_ is %d on the C path, expected False", (int)copied);
    OK(mojolearn_member_free(family, state));
    /* an unsupervised fit's graph_ too */
    family = -1;
    state = 0;
    OK(p3m_umap(0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    int64_t nnz = p3m_graph(state, P3M_N, &p1, &i1, &d1);
    CHECK(nnz > 0, "UMAP.graph_ of an unsupervised fit is empty");
    free(p1); free(i1); free(d1);
    OK(mojolearn_member_free(family, state));
}

static void p3m_metric_kwds_case(void) {
    int64_t family = -1, state = 0;
    const char *keys[2] = {"metric", "metric_kwds"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_DICT};
    double numbers[2] = {0, 0};
    int64_t integers[2] = {0, 1};
    const double p3[1] = {3.0};
    const double *tuples[2] = {NULL, p3};
    const char *mink_p[2] = {"minkowski", "p"};
    OK(p3m_umap(2, keys, kinds, numbers, integers, mink_p, tuples, &family, &state));
    OK(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    float e[P3M_N * P3M_C];
    p3m_embedding("UMAP", state, e, P3M_N);
    OK(mojolearn_member_free(family, state));
    /* p is read as the door's `umap_scalar` answers it, rounded to float32 (bindings/umap_parameters_native_door.mojo
       :128): p = 3.3 and p = (float)3.3 fit to the same bits (audit-p3-m-mani: the lane packed the float64) */
    {
        const double p33[1] = {3.3};
        const double p33f[1] = {(double)(float)3.3};
        const double *t33[2] = {NULL, p33};
        const double *t33f[2] = {NULL, p33f};
        float a[P3M_N * P3M_C], b[P3M_N * P3M_C];
        family = -1;
        state = 0;
        OK(p3m_umap(2, keys, kinds, numbers, integers, mink_p, t33, &family, &state));
        OK(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
        p3m_embedding("UMAP", state, a, P3M_N);
        OK(mojolearn_member_free(family, state));
        family = -1;
        state = 0;
        OK(p3m_umap(2, keys, kinds, numbers, integers, mink_p, t33f, &family, &state));
        OK(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
        p3m_embedding("UMAP", state, b, P3M_N);
        OK(mojolearn_member_free(family, state));
        CHECK(memcmp(a, b, sizeof a) == 0, "UMAP minkowski p = 3.3 and p = float32(3.3) fit differently");
    }
    /* the door's refusals (bindings/umap_parameters_native_door.mojo :211-221), at construction */
    const char *mink_q[2] = {"minkowski", "q"};
    REFUSED(p3m_umap(2, keys, kinds, numbers, integers, mink_q, tuples, &family, &state), "metric_kwds {'q': 3}");
    EXPECT_TEXT("ValueError: UMAP metric_kwds ['q'] are not used by metric='minkowski'");
    const char *eucl_p[2] = {"euclidean", "p"};
    REFUSED(p3m_umap(2, keys, kinds, numbers, integers, eucl_p, tuples, &family, &state), "metric_kwds with euclidean");
    EXPECT_TEXT("ValueError: UMAP metric_kwds ['p'] are not used by metric='euclidean'");
    const double negative[1] = {-1.0};
    const double *neg_tuples[2] = {NULL, negative};
    REFUSED(p3m_umap(2, keys, kinds, numbers, integers, mink_p, neg_tuples, &family, &state), "minkowski p = -1");
    EXPECT_TEXT("ValueError: UMAP minkowski p must be positive");
}

/* the k-NN distance graph of the fixture: each row's 4 nearest other rows (ties by index), columns ascending */
static void p3m_knn_csr(int64_t *indptr, int32_t *indices, float *data) {
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t at = 0;
    for (int i = 0; i < P3M_N; i++) {
        indptr[i] = at;
        int chosen[P3M_N] = {0};
        for (int k = 0; k < 4; k++) {
            int best = -1;
            float best_d = 0.0f;
            for (int j = 0; j < P3M_N; j++) {
                if (j == i || chosen[j]) continue;
                float s = 0.0f;
                for (int f = 0; f < P3M_D; f++) {
                    float u = x[i * P3M_D + f] - x[j * P3M_D + f];
                    s += u * u;
                }
                float d = sqrtf(s);
                if (best < 0 || d < best_d) {
                    best = j;
                    best_d = d;
                }
            }
            chosen[best] = 1;
        }
        for (int j = 0; j < P3M_N; j++) {
            if (!chosen[j]) continue;
            float s = 0.0f;
            for (int f = 0; f < P3M_D; f++) {
                float u = x[i * P3M_D + f] - x[j * P3M_D + f];
                s += u * u;
            }
            indices[at] = j;
            data[at] = sqrtf(s);
            at++;
        }
    }
    indptr[P3M_N] = at;
}

static void p3m_precomputed_case(void) {
    int64_t family = -1, state = 0;
    const char *keys[1] = {"metric"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    const char *pre[1] = {"precomputed"};
    OK(p3m_umap(1, keys, kinds, NULL, NULL, pre, NULL, &family, &state));
    /* dense rows with metric='precomputed': refused in words (the k-NN distances are a CSR X) */
    REFUSED(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0), "a dense X with metric='precomputed'");
    int64_t indptr[P3M_N + 1];
    int32_t indices[P3M_N * 4];
    float data[P3M_N * 4];
    p3m_knn_csr(indptr, indices, data);
    const int64_t nnz = indptr[P3M_N];
    /* the borrowed form: zero-based int64 pointers, int32 indices, float32 data */
    int64_t csr[12];
    p3m_sparse(csr, MOJOLEARN_SPARSE_CSR, P3M_N, nnz, data, MOJOLEARN_DTYPE_F32, indices, MOJOLEARN_DTYPE_I32, indptr,
               MOJOLEARN_DTYPE_I64, 0);
    OK(p3m_fit_sparse(family, state, csr, P3M_N));
    float e[P3M_N * P3M_C];
    p3m_embedding("UMAP", state, e, P3M_N);
    for (int i = 0; i < P3M_N * P3M_C; i++) CHECK(isfinite(e[i]), "UMAP precomputed embedding not finite");
    /* the converted forms give the SAME bits (audit-p3-m-mani; property: the same matrix, exactly representable in
       every dtype here, so the admitted int64 / int32 / float32 words are equal): one-based int32 pointers, int64
       indices and float64 data */
    {
        int32_t p32[P3M_N + 1];
        int64_t i64[P3M_N * 4];
        double d64[P3M_N * 4];
        for (int i = 0; i <= P3M_N; i++) p32[i] = (int32_t)indptr[i] + 1;
        for (int64_t k = 0; k < nnz; k++) {
            i64[k] = (int64_t)indices[k] + 1;
            d64[k] = (double)data[k];
        }
        int64_t one[12];
        p3m_sparse(one, MOJOLEARN_SPARSE_CSR, P3M_N, nnz, d64, MOJOLEARN_DTYPE_F64, i64, MOJOLEARN_DTYPE_I64, p32,
                   MOJOLEARN_DTYPE_I32, MOJOLEARN_SPARSE_ONE_BASED);
        float e2[P3M_N * P3M_C];
        OK(p3m_fit_sparse(family, state, one, P3M_N));
        p3m_embedding("UMAP", state, e2, P3M_N);
        CHECK(memcmp(e, e2, sizeof e) == 0, "UMAP precomputed: the one-based int32 / int64 / float64 CSR fits other "
              "bits than the borrowed zero-based form");
        /* the offsets' last word against nnz: the Python unpack's words (bindings/umap_graph_input_unpack.mojo
           :80-82) */
        int64_t bad[12];
        p3m_sparse(bad, MOJOLEARN_SPARSE_CSR, P3M_N, nnz - 1, data, MOJOLEARN_DTYPE_F32, indices, MOJOLEARN_DTYPE_I32,
                   indptr, MOJOLEARN_DTYPE_I64, 0);
        REFUSED(p3m_fit_sparse(family, state, bad, P3M_N), "a CSR whose last offset is not nnz");
        EXPECT_TEXT("ValueError: UMAP graph offsets must start at 0 and end at the stored entry count");
        /* a CSC descriptor: refused in words until the core's sparse admission converts it */
        int64_t csc[12];
        p3m_sparse(csc, MOJOLEARN_SPARSE_CSC, P3M_N, nnz, data, MOJOLEARN_DTYPE_F32, indices, MOJOLEARN_DTYPE_I32,
                   indptr, MOJOLEARN_DTYPE_I64, 0);
        REFUSED(p3m_fit_sparse(family, state, csc, P3M_N), "a CSC graph");
        /* the refusals above left the fitted state as it was: the embedding is the first fit's */
        p3m_embedding("UMAP", state, e2, P3M_N);
        CHECK(memcmp(e, e2, sizeof e) == 0, "UMAP precomputed: a refused refit changed the fitted embedding");
    }
    int64_t *gp = NULL;
    int32_t *gi = NULL;
    float *gd = NULL;
    (void)p3m_graph(state, P3M_N, &gp, &gi, &gd);
    free(gp); free(gi); free(gd);
    double features = -1.0;
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("UMAP", state, "n_features_in_", &features, (int64_t)sizeof features,
                                     MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(features == (double)P3M_N, "UMAP precomputed n_features_in_ %g, expected n = %d", features, P3M_N);
    float out[P3M_N * P3M_C];
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_CONFORMANCE_X, P3M_N, P3M_D,
                                  MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, out, P3M_N, P3M_C,
                                  MOJOLEARN_DTYPE_F32, 0, NULL), "transform of a model fitted from a graph alone");
    EXPECT_TEXT("ValueError: UMAP transform needs the training rows: this model was fitted from a graph without X; "
                "fit(X, graph=...) keeps X for transform");
    OK(mojolearn_member_free(family, state));
    /* a CSR X with another metric: Python's words for a sparse X (bindings/admitted_input_unpack.mojo
       `classical_refuse_sparse`) */
    family = -1;
    state = 0;
    OK(p3m_umap(0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    REFUSED(p3m_fit_sparse(family, state, csr, P3M_N), "a CSR X with metric='euclidean'");
    EXPECT_TEXT("TypeError: Sparse data was passed for X, but dense data is required. Use '.toarray()' to convert to "
                "a dense numpy array. (UMAP takes dense X only.)");
    OK(mojolearn_member_free(family, state));
}

static int64_t p3m_tsne(int with_init, const double *init, int64_t init_cols, int64_t *family, int64_t *state) {
    const char *k[3] = {"perplexity", "max_iter", "init"};
    int64_t kk[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_ARRAY};
    double nn[3] = {3.0, 250, (double)init_cols};
    int64_t ii[3] = {0, 250, P3M_N * init_cols};
    const double *uu[3] = {NULL, NULL, init};
    return mojolearn_estimator_new_named("TSNE", with_init ? 3 : 2, k, kk, nn, ii, NULL, uu, family, state);
}

static void p3m_tsne_case(void) {
    int64_t family = -1, state = 0;
    /* fit_loop_: (n_iter_, milliseconds) */
    OK(p3m_tsne(0, NULL, 0, &family, &state));
    OK(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    double loop[2] = {-1.0, -1.0};
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("TSNE", state, "fit_loop_", loop, (int64_t)sizeof loop, MOJOLEARN_DTYPE_F64, &r,
                                     &c, &t));
    CHECK(r * c == 2 && loop[0] == 250.0 && loop[1] >= 0.0 && isfinite(loop[1]),
          "TSNE.fit_loop_ (%g, %g), expected (250, milliseconds >= 0)", loop[0], loop[1]);
    OK(mojolearn_member_free(family, state));
    /* init as an array: the row number and its square root, twice to the same bits */
    double init[P3M_N * 2];
    for (int i = 0; i < P3M_N; i++) {
        init[2 * i] = 1e-4 * i;
        init[2 * i + 1] = 1e-4 * sqrt((double)i);
    }
    float e1[P3M_N * P3M_C], e2[P3M_N * P3M_C];
    family = -1;
    state = 0;
    OK(p3m_tsne(1, init, 2, &family, &state));
    OK(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    p3m_embedding("TSNE", state, e1, P3M_N);
    OK(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0));
    p3m_embedding("TSNE", state, e2, P3M_N);
    CHECK(memcmp(e1, e2, sizeof e1) == 0, "TSNE(init=<array>) fitted twice differs");
    for (int i = 0; i < P3M_N * P3M_C; i++) CHECK(isfinite(e1[i]), "TSNE(init=<array>) embedding not finite");
    OK(mojolearn_member_free(family, state));
    /* a 12 x 3 start for n_components=2: the door's words, at the fit */
    double wide[P3M_N * 3];
    for (int i = 0; i < P3M_N * 3; i++) wide[i] = 1e-4 * i;
    family = -1;
    state = 0;
    OK(p3m_tsne(1, wide, 3, &family, &state));
    REFUSED(p3m_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0), "TSNE init array of 3 columns");
    EXPECT_TEXT("mojolearn TSNE: an init array must have shape (12, 2), got (12, 3)");
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3mani(void) {
    p3m_categorical_case();
    p3m_metric_kwds_case();
    p3m_precomputed_case();
    p3m_tsne_case();
}

#endif /* MOJOLEARN_SMOKE_P3MANI_H */
