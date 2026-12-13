/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3svm.h: THE KERNEL SVM ROW OF PASS 3 FROM PLAIN C (lane M-SVM, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
 * 7.1 row M-SVM). Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error,
 * digest_or_refused) and the generated conformance.h, run from main() as smoke_p3svm() (part `p3svm`). Every state
 * is made BY NAME on MOJOLEARN_DEVICE_DEFAULT. Expectations are properties or the Python source's words (file:line
 * beside each), never this library's output:
 *
 *   log_proba  SVC(kernel='linear', C=10, probability=True, random_state=0) on the conformance fixture:
 *              predict_log_proba is named by its schema query (PREDICT_PROBA, query 4), sized as predict_proba
 *              (classes columns, float64), and is the natural log of predict_proba (bindings/mojolearn/_svm_impl.py:677
 *              "Natural log of `predict_proba(X)`"); SVC(probability=False).predict_log_proba and .predict_proba are
 *              refused in the words a Python caller meets first, available_if's, fitted or not (lane
 *              audit-p3-m-svm: bindings/mojolearn/_mode.py:349)
 *   tanimoto   SVC(kernel='tanimoto', C=10) on twelve 4-byte packed fingerprints (two classes whose rows share no
 *              bit, so their cross-class similarity is 0): the fit reads a copy of the rows that is overwritten and
 *              freed before any query (the state owns its rows); its decision_function equals that of
 *              SVC(kernel='precomputed', C=10) fitted on the Tanimoto Gram matrix computed here, |a & b| / |a | b|
 *              with 1 for two empty rows (bindings/mojolearn/_svm_impl.py:376-381, and :88-91: the solver runs the
 *              Gram matrix as the precomputed kernel), and so do its predictions; support_vectors_ are the fitted
 *              rows at support_ (bindings/svm_fp_kernel_door.mojo `_svm_fp_support_vectors`; here float32 byte
 *              values); n_features_in_ is the 4 packed bytes (`svm_fp_publish`: the fingerprint column count); score
 *              is the accuracy of its own predict; a query of 3 bytes is refused in the door's words
 *              (neighbors/fp_words.mojo:54-60 `fp_fitted_width_check`, called by bindings/svm_fp_kernel_door.mojo:268);
 *              two equal fits give equal digests (served or refused as SVC's case says); the C SAVE walk exports
 *              every block and its RESTORE is refused at DONE (`svm_fp_save_walk`, lane audit-p3-m-svm)
 *   tanimoto3  three classes: predictions as kernel='precomputed' on the Gram matrix, support_vectors_ the rows at
 *              support_, the SAVE walk (lane audit-p3-m-svm)
 *   minmax     SVR(kernel='minmax', C=10, epsilon=0.01) on twelve rows of five float32 counts predicts as
 *              SVR(kernel='precomputed', C=10, epsilon=0.01) on the MinMax Gram matrix computed here,
 *              sum(min(a, b)) / sum(max(a, b)) (bindings/mojolearn/_svm_impl.py:381); a negative count is refused
 *              in the door's words (neighbors/fp_run.mojo:57 `_fp_counts_check`, the fit's `fp_admit_run`,
 *              bindings/kernel_svm_member_public_door.mojo:820), also with a y of another length (the counts are
 *              admitted first, as Python does) and for a NaN count (the MinMax words, not the float32 scan's): both
 *              after SHARED NEED 2 of audit-p3-m-svm-RESULT.md is wired (lane audit-p3-m-svm)
 *
 * One small part, serial by nature (its cases share one library load and fit a few dozen rows).
 */
#ifndef MOJOLEARN_SMOKE_P3SVM_H
#define MOJOLEARN_SMOKE_P3SVM_H

enum { SVM_N = 12, SVM_B = 4, SVM_Q = 3, SVM_M = 5,
       SVM_R = MOJOLEARN_CONFORMANCE_ROWS, SVM_C = MOJOLEARN_CONFORMANCE_COLS, SVM_K = MOJOLEARN_CONFORMANCE_CLASSES };

/* twelve packed fingerprints of 4 bytes: rows 0-5 (class 0) set bits in bytes 0-1 only, rows 6-11 (class 1) in
 * bytes 2-3 only; every row distinct and non-empty */
static const uint8_t SVM_FP[SVM_N * SVM_B] = {
    0x0F, 0x01, 0x00, 0x00,   0x07, 0x03, 0x00, 0x00,   0x1F, 0x00, 0x00, 0x00,
    0x0E, 0x11, 0x00, 0x00,   0x3C, 0x02, 0x00, 0x00,   0x0B, 0x05, 0x00, 0x00,
    0x00, 0x00, 0xF0, 0x10,   0x00, 0x00, 0x70, 0x30,   0x00, 0x00, 0xF8, 0x00,
    0x00, 0x00, 0xE0, 0x11,   0x00, 0x00, 0xC3, 0x20,   0x00, 0x00, 0xB0, 0x50,
};
static const int32_t SVM_FP_CODES[SVM_N] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
/* three query fingerprints: near class 0, near class 1, and one sharing bits with both */
static const uint8_t SVM_FPQ[SVM_Q * SVM_B] = {
    0x0F, 0x03, 0x00, 0x00,   0x00, 0x00, 0xF0, 0x30,   0x0F, 0x00, 0xF0, 0x00,
};

/* twelve rows of five non-negative counts and a target (class-like groups: rows 0-5 low in the first columns) */
static const float SVM_COUNTS[SVM_N * SVM_M] = {
    3, 1, 0, 0, 2,   4, 2, 0, 1, 1,   2, 2, 1, 0, 3,   5, 1, 0, 0, 2,   3, 3, 1, 1, 1,   4, 0, 0, 2, 2,
    0, 0, 4, 3, 1,   1, 0, 5, 2, 2,   0, 1, 3, 4, 1,   0, 0, 4, 5, 3,   1, 1, 2, 3, 2,   0, 2, 5, 3, 0,
};
static const float SVM_COUNTS_Y[SVM_N] = {1.0f, 1.5f, 1.25f, 1.75f, 1.5f, 1.0f, 3.0f, 3.5f, 3.25f, 3.75f, 3.0f, 3.5f};
static const float SVM_COUNTSQ[SVM_Q * SVM_M] = {
    3, 2, 0, 1, 2,   0, 1, 4, 4, 2,   2, 1, 2, 2, 1,
};

static int svm_popcount8(uint8_t b) {
    int c = 0;
    while (b) {
        c += b & 1;
        b >>= 1;
    }
    return c;
}

/* the Tanimoto similarity of two packed rows: |a & b| / |a | b|, 1 for two empty rows (_svm_impl.py:376-381); the
 * quotient of two integers rounded once to float32 */
static float svm_tanimoto(const uint8_t *a, const uint8_t *b, int width) {
    int both = 0, either = 0;
    for (int j = 0; j < width; j++) {
        both += svm_popcount8((uint8_t)(a[j] & b[j]));
        either += svm_popcount8((uint8_t)(a[j] | b[j]));
    }
    return either == 0 ? 1.0f : (float)((double)both / (double)either);
}

/* the MinMax similarity of two count rows: sum(min) / sum(max), 1 for two empty rows (_svm_impl.py:381) */
static float svm_minmax(const float *a, const float *b, int width) {
    double lo = 0, hi = 0;
    for (int j = 0; j < width; j++) {
        lo += a[j] < b[j] ? a[j] : b[j];
        hi += a[j] < b[j] ? b[j] : a[j];
    }
    return hi == 0 ? 1.0f : (float)(lo / hi);
}

/* NEW by name with (kernel, C) and an optional third number parameter (key3 NULL: none) */
static void svm_new(const char *est, const char *kernel, double c, const char *key3, double v3, int64_t *family,
                    int64_t *state) {
    const char *k[3] = {"kernel", "C", key3};
    int64_t kk[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT};
    double nn[3] = {0, c, v3};
    const char *tt[3] = {kernel, NULL, NULL};
    OK(mojolearn_estimator_new_named(est, key3 ? 3 : 2, k, kk, nn, NULL, tt, NULL, family, state));
}

/* a fit whose y has y_rows entries (rows: as X) */
static int64_t svm_fit_y(int64_t family, int64_t state, const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                         const void *y, int64_t y_rows, int64_t y_dtype, int64_t classes) {
    return mojolearn_member_fit(family, state, x, rows, cols, x_dtype, y, y_rows, 1, y_dtype, NULL, 0,
                                MOJOLEARN_DTYPE_F32, classes, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                NULL);
}

static int64_t svm_fit(int64_t family, int64_t state, const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                       const void *y, int64_t y_dtype, int64_t classes) {
    return svm_fit_y(family, state, x, rows, cols, x_dtype, y, rows, y_dtype, classes);
}

static int64_t svm_call(int64_t family, int64_t state, int64_t op, const void *x, int64_t rows, int64_t cols,
                        int64_t x_dtype, void *dst, int64_t dst_cols, int64_t dst_dtype, int64_t flags) {
    return mojolearn_member_call(family, state, op, x, rows, cols, x_dtype, NULL, 0, 0, 0, NULL, 0, 0, dst, rows,
                                 dst_cols, dst_dtype, flags, NULL);
}

/* ---- predict_log_proba */

static void svm_log_proba_case(void) {
    const char *svc = MOJOLEARN_EST_SVC;
    const float *x = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0, op = -1, query = -1, oc = -1, od = -1;
    double p[SVM_R * SVM_K], lp[SVM_R * SVM_K];
    OK(mojolearn_estimator_method(svc, "predict_log_proba", 0, NULL, 0, NULL, &op, NULL, NULL, NULL, NULL, NULL,
                                  &query));
    CHECK(op == MOJOLEARN_OP_PREDICT_PROBA && query == 4, "SVC.predict_log_proba op %lld query %lld (PREDICT_PROBA, 4)",
          (long long)op, (long long)query);
    if (op != MOJOLEARN_OP_PREDICT_PROBA || query < 0) return;
    {
        const char *k[4] = {"kernel", "C", "probability", "random_state"};
        int64_t kk[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
        double nn[4] = {0, 10.0, 1, 0};
        int64_t ii[4] = {0, 0, 1, 0};
        const char *tt[4] = {"linear", NULL, NULL, NULL};
        OK(mojolearn_estimator_new_named(svc, 4, k, kk, nn, ii, tt, NULL, &family, &state));
    }
    OK(svm_fit(family, state, x, SVM_R, SVM_C, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y_CODES, MOJOLEARN_DTYPE_I32,
               SVM_K));
    /* sized as predict_proba: the class count, float64 (the two-call protocol's query rule) */
    OK(mojolearn_member_outputs(family, state, op, query + 1, SVM_R, SVM_C, 0, NULL, &oc, &od));
    CHECK(oc == SVM_K && od == MOJOLEARN_DTYPE_F64, "SVC.predict_log_proba outputs %lld, dtype %lld (classes, float64)",
          (long long)oc, (long long)od);
    OK(svm_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, SVM_R, SVM_C, MOJOLEARN_DTYPE_F32, p, SVM_K,
                MOJOLEARN_DTYPE_F64, 0));
    OK(svm_call(family, state, op, x, SVM_R, SVM_C, MOJOLEARN_DTYPE_F32, lp, SVM_K, MOJOLEARN_DTYPE_F64, query + 1));
    for (int i = 0; i < SVM_R * SVM_K; i++)
        CHECK(lp[i] <= 0.0 && fabs(exp(lp[i]) - p[i]) <= 1e-12 * (1.0 + p[i]),
              "SVC predict_log_proba [%d] %.17g, log of predict_proba %.17g", i, lp[i], p[i]);
    OK(mojolearn_member_free(family, state));
    /* probability=False: the words a Python caller meets first, @available_if(_check_proba) on the PARAMETER, before
     * the fitted test and X (bindings/mojolearn/_svm_impl.py:338-342, :647, :675; bindings/mojolearn/_mode.py:349:
     * "This 'SVC' has no attribute '<method>'"); core/schema/kernel_svm.json available_when (lane audit-p3-m-svm: the
     * C path gave the door's inner words, bindings/kernel_svm_member_public_door.mojo:995-998, after X's admission).
     * Unfitted and with an X of the wrong width it is the same refusal: nothing of the call is read first. */
    svm_new(svc, "linear", 10.0, NULL, 0, &family, &state);
    REFUSED(svm_call(family, state, op, x, SVM_R, SVM_C - 1, MOJOLEARN_DTYPE_F32, lp, SVM_K, MOJOLEARN_DTYPE_F64,
                     query + 1), "unfitted SVC(probability=False).predict_log_proba");
    EXPECT_TEXT("AttributeError: This 'SVC' has no attribute 'predict_log_proba'");
    OK(svm_fit(family, state, x, SVM_R, SVM_C, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y_CODES, MOJOLEARN_DTYPE_I32,
               SVM_K));
    REFUSED(svm_call(family, state, op, x, SVM_R, SVM_C, MOJOLEARN_DTYPE_F32, lp, SVM_K, MOJOLEARN_DTYPE_F64,
                     query + 1), "SVC(probability=False).predict_log_proba");
    EXPECT_TEXT("AttributeError: This 'SVC' has no attribute 'predict_log_proba'");
    REFUSED(svm_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, SVM_R, SVM_C, MOJOLEARN_DTYPE_F32, p, SVM_K,
                     MOJOLEARN_DTYPE_F64, 0), "SVC(probability=False).predict_proba");
    EXPECT_TEXT("AttributeError: This 'SVC' has no attribute 'predict_proba'");
    OK(mojolearn_member_free(family, state));
}

/* ---- the C SAVE walk of a fingerprint state (lane audit-p3-m-svm)
 *
 * mojolearn_core.h "SAVE = for i in 0 .. count-1: export by index": every block of a fitted fingerprint SVC exports
 * (the one machine's support-rows block is EMPTY, rows 0: the state keeps no Gram rows; it was a view of n x n floats
 * over address 0); RESTORE into a fresh SVC(kernel='tanimoto') of every non-empty block is refused at
 * MOJOLEARN_IMPORT_DONE, because the walk holds no fitted fingerprint rows (Python's save refuses such a model:
 * bindings/mojolearn/_svm_impl.py:1225-1228; svm/kernel_svm_member.mojo `_import`). */
static void svm_fp_save_walk(const char *est, int64_t family, int64_t state, int64_t classes) {
    int64_t rows = 0, cols = 0, dtype = -1, name = 0, count = 0, last = -1;
    OK(mojolearn_member_export(family, state, 0, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &rows, &cols, &dtype, &name,
                               &count));
    CHECK(count > 0, "%s(kernel='tanimoto') exports %lld blocks", est, (long long)count);
    for (int64_t i = 0; i < count; i++) {
        OK(mojolearn_member_export(family, state, i, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &rows, &cols, &dtype, &name,
                                   NULL));
        if (rows * cols > 0) last = i;
    }
    int64_t fresh_family = -1, fresh = 0;
    svm_new(est, "tanimoto", 10.0, NULL, 0, &fresh_family, &fresh);
    for (int64_t i = 0; i < count && last >= 0; i++) {
        OK(mojolearn_member_export(family, state, i, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &rows, &cols, &dtype, &name,
                                   NULL));
        if (rows * cols == 0) continue;
        int64_t bytes = rows * cols * 8; /* room for the widest element */
        void *buf = malloc((size_t)bytes);
        CHECK(buf != NULL, "malloc of block %lld", (long long)i);
        if (buf == NULL) break;
        OK(mojolearn_member_export(family, state, i, MOJOLEARN_BLOCK_BY_INDEX, buf, bytes, &rows, &cols, &dtype, &name,
                                   NULL));
        int64_t rc = mojolearn_member_import(fresh_family, fresh, name, i == last ? MOJOLEARN_IMPORT_DONE : 0, buf, rows,
                                             cols, dtype, classes);
        if (i == last) {
            REFUSED(rc, "the RESTORE of a fingerprint state without its fitted rows");
            EXPECT_TEXT("member ABI: a fingerprint-kernel SVC state imports its fitted fingerprint rows (block "
                        "FAMILY+7, by name) before MEMBER_IMPORT_DONE; save does not store a model fitted with "
                        "kernel='tanimoto' or 'minmax': keep the fingerprints and call fit again");
        } else {
            CHECK(rc == 0, "import of block %lld (name %lld) returned %lld: %s", (long long)i, (long long)name,
                  (long long)rc, last_error());
        }
        free(buf);
    }
    OK(mojolearn_member_free(fresh_family, fresh));
}

/* ---- kernel='tanimoto' */

static void svm_tanimoto_case(void) {
    const char *svc = MOJOLEARN_EST_SVC;
    int64_t family = -1, state = 0, pf = -1, ps = 0, rows = 0, cols = 0, t = -1;
    float gram[SVM_N * SVM_N], cross[SVM_Q * SVM_N];
    double d_fp[SVM_Q], d_pre[SVM_Q], support[SVM_N], vectors[SVM_N * SVM_B], nfeat[1], score = -1;
    int32_t c_fp[SVM_N], c_pre[SVM_N];
    char digest[65] = {0}, again[65] = {0};
    for (int i = 0; i < SVM_N; i++)
        for (int j = 0; j < SVM_N; j++) gram[i * SVM_N + j] = svm_tanimoto(SVM_FP + i * SVM_B, SVM_FP + j * SVM_B, SVM_B);
    for (int i = 0; i < SVM_Q; i++)
        for (int j = 0; j < SVM_N; j++)
            cross[i * SVM_N + j] = svm_tanimoto(SVM_FPQ + i * SVM_B, SVM_FP + j * SVM_B, SVM_B);
    /* the fit reads a copy that is overwritten and freed before any query: the state owns its rows */
    uint8_t *copy = (uint8_t *)malloc(sizeof SVM_FP);
    CHECK(copy != NULL, "malloc of the fingerprint rows");
    if (copy == NULL) return;
    memcpy(copy, SVM_FP, sizeof SVM_FP);
    svm_new(svc, "tanimoto", 10.0, NULL, 0, &family, &state);
    CHECK(family == MOJOLEARN_FAMILY_KERNEL_SVM, "SVC(kernel='tanimoto') family %lld", (long long)family);
    OK(svm_fit(family, state, copy, SVM_N, SVM_B, MOJOLEARN_DTYPE_U8, SVM_FP_CODES, MOJOLEARN_DTYPE_I32, 2));
    memset(copy, 0xFF, sizeof SVM_FP);
    free(copy);
    svm_new(svc, "precomputed", 10.0, NULL, 0, &pf, &ps);
    OK(svm_fit(pf, ps, gram, SVM_N, SVM_N, MOJOLEARN_DTYPE_F32, SVM_FP_CODES, MOJOLEARN_DTYPE_I32, 2));
    /* the same model: decision_function on the queries, predictions on the training rows */
    OK(svm_call(family, state, MOJOLEARN_OP_DECISION, SVM_FPQ, SVM_Q, SVM_B, MOJOLEARN_DTYPE_U8, d_fp, 1,
                MOJOLEARN_DTYPE_F64, 0));
    OK(svm_call(pf, ps, MOJOLEARN_OP_DECISION, cross, SVM_Q, SVM_N, MOJOLEARN_DTYPE_F32, d_pre, 1, MOJOLEARN_DTYPE_F64,
                0));
    for (int i = 0; i < SVM_Q; i++)
        CHECK(fabs(d_fp[i] - d_pre[i]) <= 1e-5 * (1.0 + fabs(d_pre[i])),
              "SVC(kernel='tanimoto') decision_function row %d %.9g, precomputed on its Gram matrix %.9g", i, d_fp[i],
              d_pre[i]);
    OK(svm_call(family, state, MOJOLEARN_OP_PREDICT, SVM_FP, SVM_N, SVM_B, MOJOLEARN_DTYPE_U8, c_fp, 1,
                MOJOLEARN_DTYPE_I32, 0));
    OK(svm_call(pf, ps, MOJOLEARN_OP_PREDICT, gram, SVM_N, SVM_N, MOJOLEARN_DTYPE_F32, c_pre, 1, MOJOLEARN_DTYPE_I32, 0));
    int hits = 0;
    for (int i = 0; i < SVM_N; i++) {
        CHECK(c_fp[i] == c_pre[i], "SVC(kernel='tanimoto') predict row %d code %d, precomputed %d", i, c_fp[i], c_pre[i]);
        hits += c_fp[i] == SVM_FP_CODES[i];
    }
    /* score: the accuracy of its own predict (Python: the classifier's score over its predicted codes) */
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, SVM_FP, SVM_N, SVM_B, MOJOLEARN_DTYPE_U8, SVM_FP_CODES,
                             SVM_N, 1, MOJOLEARN_DTYPE_I32, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    CHECK(fabs(score - (double)hits / SVM_N) <= 1e-12, "SVC(kernel='tanimoto').score %g, its own accuracy %g", score,
          (double)hits / SVM_N);
    /* support_vectors_: the fitted rows at support_ (their byte values) */
    OK(mojolearn_estimator_attribute(svc, state, "support_", support, (int64_t)sizeof support, MOJOLEARN_DTYPE_F64,
                                     &rows, &cols, &t));
    int64_t n_sv = rows * cols;
    CHECK(n_sv > 0 && n_sv <= SVM_N, "SVC(kernel='tanimoto') support_ holds %lld indices", (long long)n_sv);
    OK(mojolearn_estimator_attribute(svc, state, "support_vectors_", vectors, (int64_t)sizeof vectors,
                                     MOJOLEARN_DTYPE_F64, &rows, &cols, &t));
    CHECK(rows == n_sv && cols == SVM_B, "SVC(kernel='tanimoto') support_vectors_ %lld x %lld, expected %lld x %d",
          (long long)rows, (long long)cols, (long long)n_sv, SVM_B);
    for (int64_t s = 0; s < n_sv && rows == n_sv && cols == SVM_B; s++) {
        int at = (int)support[s];
        for (int j = 0; j < SVM_B && at >= 0 && at < SVM_N; j++)
            CHECK(vectors[s * SVM_B + j] == (double)SVM_FP[at * SVM_B + j],
                  "SVC(kernel='tanimoto') support_vectors_[%lld][%d] %g, X[%d][%d] %d", (long long)s, j,
                  vectors[s * SVM_B + j], at, j, SVM_FP[at * SVM_B + j]);
    }
    OK(mojolearn_estimator_attribute(svc, state, "n_features_in_", nfeat, (int64_t)sizeof nfeat, MOJOLEARN_DTYPE_F64,
                                     &rows, &cols, &t));
    CHECK(rows * cols == 1 && nfeat[0] == SVM_B, "SVC(kernel='tanimoto') n_features_in_ %g, the %d packed bytes",
          nfeat[0], SVM_B);
    /* a query of another width: the door's words (neighbors/fp_words.mojo:54-60) */
    REFUSED(svm_call(family, state, MOJOLEARN_OP_PREDICT, SVM_FPQ, 4, 3, MOJOLEARN_DTYPE_U8, c_fp, 1,
                     MOJOLEARN_DTYPE_I32, 0), "SVC(kernel='tanimoto') predict on 3-byte rows");
    EXPECT_TEXT("ValueError: SVC: X has 3 packed bytes per row, but the model was fitted on 4 packed bytes per row");
    (void)digest_or_refused(svc, family, state, digest);
    svm_fp_save_walk(svc, family, state, 2);
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(pf, ps));
    svm_new(svc, "tanimoto", 10.0, NULL, 0, &family, &state);
    OK(svm_fit(family, state, SVM_FP, SVM_N, SVM_B, MOJOLEARN_DTYPE_U8, SVM_FP_CODES, MOJOLEARN_DTYPE_I32, 2));
    (void)digest_or_refused(svc, family, state, again);
    CHECK(strcmp(digest, again) == 0, "SVC(kernel='tanimoto'): two equal fits give two digests");
    OK(mojolearn_member_free(family, state));
}

/* ---- kernel='tanimoto', three classes (lane audit-p3-m-svm)
 *
 * SVC(kernel='tanimoto', C=10) on nine 3-byte fingerprints in three classes whose rows share no bit across classes
 * predicts its training rows as SVC(kernel='precomputed', C=10) on the Tanimoto Gram matrix computed here (the pair
 * machines' path, `_fit_svc` classes > 2); support_vectors_ are the fitted rows at support_ (the union support of
 * the pairs: svm/kernel_svm_member.mojo `_fp_support_rows`, bindings/svm_fp_kernel_door.mojo
 * `_svm_fp_support_vectors`). */
enum { SVM_N3 = 9, SVM_B3 = 3 };
static const uint8_t SVM_FP3[SVM_N3 * SVM_B3] = {
    0x0F, 0x00, 0x00,   0x07, 0x00, 0x00,   0x1E, 0x00, 0x00,
    0x00, 0xF0, 0x00,   0x00, 0x70, 0x00,   0x00, 0xB0, 0x00,
    0x00, 0x00, 0x33,   0x00, 0x00, 0x13,   0x00, 0x00, 0x31,
};
static const int32_t SVM_FP3_CODES[SVM_N3] = {0, 0, 0, 1, 1, 1, 2, 2, 2};

static void svm_tanimoto_multiclass_case(void) {
    const char *svc = MOJOLEARN_EST_SVC;
    int64_t family = -1, state = 0, pf = -1, ps = 0, rows = 0, cols = 0, t = -1;
    float gram[SVM_N3 * SVM_N3];
    int32_t c_fp[SVM_N3], c_pre[SVM_N3];
    double support[SVM_N3], vectors[SVM_N3 * SVM_B3];
    for (int i = 0; i < SVM_N3; i++)
        for (int j = 0; j < SVM_N3; j++)
            gram[i * SVM_N3 + j] = svm_tanimoto(SVM_FP3 + i * SVM_B3, SVM_FP3 + j * SVM_B3, SVM_B3);
    svm_new(svc, "tanimoto", 10.0, NULL, 0, &family, &state);
    OK(svm_fit(family, state, SVM_FP3, SVM_N3, SVM_B3, MOJOLEARN_DTYPE_U8, SVM_FP3_CODES, MOJOLEARN_DTYPE_I32, 3));
    svm_new(svc, "precomputed", 10.0, NULL, 0, &pf, &ps);
    OK(svm_fit(pf, ps, gram, SVM_N3, SVM_N3, MOJOLEARN_DTYPE_F32, SVM_FP3_CODES, MOJOLEARN_DTYPE_I32, 3));
    OK(svm_call(family, state, MOJOLEARN_OP_PREDICT, SVM_FP3, SVM_N3, SVM_B3, MOJOLEARN_DTYPE_U8, c_fp, 1,
                MOJOLEARN_DTYPE_I32, 0));
    OK(svm_call(pf, ps, MOJOLEARN_OP_PREDICT, gram, SVM_N3, SVM_N3, MOJOLEARN_DTYPE_F32, c_pre, 1, MOJOLEARN_DTYPE_I32,
                0));
    for (int i = 0; i < SVM_N3; i++)
        CHECK(c_fp[i] == c_pre[i], "SVC(kernel='tanimoto'), three classes: predict row %d code %d, precomputed %d", i,
              c_fp[i], c_pre[i]);
    OK(mojolearn_estimator_attribute(svc, state, "support_", support, (int64_t)sizeof support, MOJOLEARN_DTYPE_F64,
                                     &rows, &cols, &t));
    int64_t n_sv = rows * cols;
    CHECK(n_sv > 0 && n_sv <= SVM_N3, "SVC(kernel='tanimoto'), three classes: support_ holds %lld indices",
          (long long)n_sv);
    OK(mojolearn_estimator_attribute(svc, state, "support_vectors_", vectors, (int64_t)sizeof vectors,
                                     MOJOLEARN_DTYPE_F64, &rows, &cols, &t));
    CHECK(rows == n_sv && cols == SVM_B3, "SVC(kernel='tanimoto'), three classes: support_vectors_ %lld x %lld",
          (long long)rows, (long long)cols);
    for (int64_t s = 0; s < n_sv && rows == n_sv && cols == SVM_B3; s++) {
        int at = (int)support[s];
        for (int j = 0; j < SVM_B3 && at >= 0 && at < SVM_N3; j++)
            CHECK(vectors[s * SVM_B3 + j] == (double)SVM_FP3[at * SVM_B3 + j],
                  "SVC(kernel='tanimoto'), three classes: support_vectors_[%lld][%d] %g, X[%d][%d] %d", (long long)s,
                  j, vectors[s * SVM_B3 + j], at, j, SVM_FP3[at * SVM_B3 + j]);
    }
    svm_fp_save_walk(svc, family, state, 3);
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(pf, ps));
}

/* ---- kernel='minmax' */

static void svm_minmax_case(void) {
    const char *svr = MOJOLEARN_EST_SVR;
    int64_t family = -1, state = 0, pf = -1, ps = 0;
    float gram[SVM_N * SVM_N], cross[SVM_Q * SVM_N];
    float p_fp[SVM_Q], p_pre[SVM_Q], bad[SVM_N * SVM_M];
    for (int i = 0; i < SVM_N; i++)
        for (int j = 0; j < SVM_N; j++)
            gram[i * SVM_N + j] = svm_minmax(SVM_COUNTS + i * SVM_M, SVM_COUNTS + j * SVM_M, SVM_M);
    for (int i = 0; i < SVM_Q; i++)
        for (int j = 0; j < SVM_N; j++)
            cross[i * SVM_N + j] = svm_minmax(SVM_COUNTSQ + i * SVM_M, SVM_COUNTS + j * SVM_M, SVM_M);
    svm_new(svr, "minmax", 10.0, "epsilon", 0.01, &family, &state);
    OK(svm_fit(family, state, SVM_COUNTS, SVM_N, SVM_M, MOJOLEARN_DTYPE_F32, SVM_COUNTS_Y, MOJOLEARN_DTYPE_F32, 0));
    svm_new(svr, "precomputed", 10.0, "epsilon", 0.01, &pf, &ps);
    OK(svm_fit(pf, ps, gram, SVM_N, SVM_N, MOJOLEARN_DTYPE_F32, SVM_COUNTS_Y, MOJOLEARN_DTYPE_F32, 0));
    OK(svm_call(family, state, MOJOLEARN_OP_PREDICT, SVM_COUNTSQ, SVM_Q, SVM_M, MOJOLEARN_DTYPE_F32, p_fp, 1,
                MOJOLEARN_DTYPE_F32, 0));
    OK(svm_call(pf, ps, MOJOLEARN_OP_PREDICT, cross, SVM_Q, SVM_N, MOJOLEARN_DTYPE_F32, p_pre, 1, MOJOLEARN_DTYPE_F32,
                0));
    /* the Gram matrices agree to float32 rounding of the sums (another order): the solves to its propagation */
    for (int i = 0; i < SVM_Q; i++)
        CHECK(isfinite(p_fp[i]) && fabs(p_fp[i] - p_pre[i]) <= 1e-4 * (1.0 + fabs(p_pre[i])),
              "SVR(kernel='minmax') predict row %d %.9g, precomputed on its Gram matrix %.9g", i, p_fp[i], p_pre[i]);
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(pf, ps));
    /* a negative count: the door's words (neighbors/fp_run.mojo:57, the fit's fp_admit_run) */
    memcpy(bad, SVM_COUNTS, sizeof bad);
    bad[7] = -1.0f;
    svm_new(svr, "minmax", 10.0, NULL, 0, &family, &state);
    REFUSED(svm_fit(family, state, bad, SVM_N, SVM_M, MOJOLEARN_DTYPE_F32, SVM_COUNTS_Y, MOJOLEARN_DTYPE_F32, 0),
            "SVR(kernel='minmax') fit on a negative count");
    EXPECT_TEXT("ValueError: SVR: X must hold finite non-negative counts for the MinMax index");
    /* the counts are admitted BEFORE y (lane audit-p3-m-svm; Python: bindings/kernel_svm_member_public_door.mojo
     * :812-822, then y's rows at :838-847): a negative count with a y of another length is refused for the counts */
    REFUSED(svm_fit_y(family, state, bad, SVM_N, SVM_M, MOJOLEARN_DTYPE_F32, SVM_COUNTS_Y, SVM_N - 1,
                      MOJOLEARN_DTYPE_F32, 0), "SVR(kernel='minmax') fit on a negative count and a short y");
    EXPECT_TEXT("ValueError: SVR: X must hold finite non-negative counts for the MinMax index");
    /* a NaN count: the MinMax words, never the float32 feature scan's (the counts are fingerprint rows) */
    memcpy(bad, SVM_COUNTS, sizeof bad);
    bad[3] = NAN;
    REFUSED(svm_fit(family, state, bad, SVM_N, SVM_M, MOJOLEARN_DTYPE_F32, SVM_COUNTS_Y, MOJOLEARN_DTYPE_F32, 0),
            "SVR(kernel='minmax') fit on a NaN count");
    EXPECT_TEXT("ValueError: SVR: X must hold finite non-negative counts for the MinMax index");
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3svm(void) {
    svm_log_proba_case();
    svm_tanimoto_case();
    svm_tanimoto_multiclass_case();
    svm_minmax_case();
}

#endif /* MOJOLEARN_SMOKE_P3SVM_H */
