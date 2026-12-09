/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3w1b.h: the C interface changes the language adapters need (lane P3-W1B, 2026-12-06), included
 * by capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "w1b".
 *
 *   TEXT LABELS: a classifier fitted on text labels (MOJOLEARN_CLASSES_LABELS with a TEXT y, packed NUL-ended UTF-8)
 *     has classes_ sorted as Python sorts str (by code point: scikit-learn's classes_ is np.unique(y), and
 *     sorted(["b", "a", "B"]) is ["B", "a", "b"]); classes_ reads whole (TEXT, rows 1, cols its byte count) and item by
 *     item; PREDICT writes the class index, which maps through classes_ to the right text; SCORE takes TEXT y (an
 *     unseen label is a miss: sklearn.metrics.accuracy_score counts it wrong); restore takes TEXT back; the refusals.
 *   THE LENGTH PROTOCOL: mojolearn_estimator_get_param's *text_length always written, a short buffer refused.
 *   THE TWO-CALL PROTOCOL: mojolearn_member_outputs answers rows; a fit output asked of the unfitted state (KMeans
 *     fit_transform: n_clusters columns, sklearn.cluster.KMeans.fit_transform returns X in cluster-distance space).
 *   A MISSING REQUIRED y: Python's words.
 */
#ifndef MOJOLEARN_SMOKE_P3W1B_H
#define MOJOLEARN_SMOKE_P3W1B_H

#include <string.h>

enum { W1B_N = 20, W1B_D = 2 };

static void w1b_rows(float *x) {
    for (int i = 0; i < W1B_N; i++) {
        x[i * W1B_D] = (float)i;
        x[i * W1B_D + 1] = (float)((i * 7) % 5);
    }
}

/* n NUL-ended texts packed one after the other into buf (cap bytes); the packed length */
static int64_t w1b_pack(const char *const *texts, int n, char *buf, size_t cap) {
    size_t at = 0;
    for (int i = 0; i < n; i++) {
        size_t len = strlen(texts[i]) + 1;
        CHECK(at + len <= cap, "w1b_pack: %d texts overflow %zu bytes", n, cap);
        if (at + len > cap) return -1;
        memcpy(buf + at, texts[i], len);
        at += len;
    }
    return (int64_t)at;
}

static void w1b_text_labels(void) {
    float x[W1B_N * W1B_D];
    w1b_rows(x);
    /* rows 0 .. 9 are "b", rows 10 .. 19 "a": the first label seen is "b", the sorted classes ["a", "b"] */
    const char *labels[W1B_N];
    for (int i = 0; i < W1B_N; i++) labels[i] = i >= 10 ? "a" : "b";
    char y[W1B_N * 2];
    OK(w1b_pack(labels, W1B_N, y, sizeof y) == W1B_N * 2 ? 0 : 1);
    const char *k[1] = {"n_estimators"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT}, ii[1] = {10};
    double nn[1] = {0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 1, k, kk, nn, ii, NULL, NULL, &family,
                                     &state));
    /* a TEXT y needs classes = MOJOLEARN_CLASSES_LABELS (the core encodes it; no adapter does) */
    REFUSED(mojolearn_member_fit(family, state, x, W1B_N, W1B_D, MOJOLEARN_DTYPE_F32, y, W1B_N, 1, MOJOLEARN_DTYPE_TEXT,
                                 NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                 NULL),
            "a TEXT y with a class count");
    CHECK(strstr(last_error(), "a TEXT y (MOJOLEARN_DTYPE_TEXT)") != NULL, "TEXT y refusal words: %s", last_error());
    OK(mojolearn_member_fit(family, state, x, W1B_N, W1B_D, MOJOLEARN_DTYPE_F32, y, W1B_N, 1, MOJOLEARN_DTYPE_TEXT, NULL,
                            0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                            NULL, NULL, NULL));
    /* classes_ whole: "a\0b\0", TEXT, rows 1, cols 4 (its byte count) */
    int64_t r = -1, c = -1, t = -1;
    char classes[16];
    memset(classes, 0x7f, sizeof classes);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "classes_", NULL, 0, -1, &r, &c, &t));
    CHECK(r == 1 && c == 4 && t == MOJOLEARN_DTYPE_TEXT, "TEXT classes_ is %lld x %lld of dtype %lld (expected 1 x 4 "
          "TEXT)", (long long)r, (long long)c, (long long)t);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "classes_", classes,
                                     (int64_t)sizeof classes, -1, &r, &c, &t));
    CHECK(memcmp(classes, "a\0b\0", 4) == 0, "TEXT classes_ bytes are not \"a\\0b\\0\"");
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "classes_", classes,
                                          (int64_t)sizeof classes, MOJOLEARN_DTYPE_F64, &r, &c, &t),
            "a TEXT classes_ copied as float64");
    /* classes_ item by item: 2 items, "a" then "b" */
    int64_t items = -1;
    OK(mojolearn_estimator_attribute_items(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "classes_", &items));
    CHECK(items == 2, "TEXT classes_ has %lld items (expected 2)", (long long)items);
    char item[8];
    OK(mojolearn_estimator_attribute_item(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "classes_", 1, item,
                                          (int64_t)sizeof item, -1, &r, &c, &t));
    CHECK(r == 1 && c == 2 && t == MOJOLEARN_DTYPE_TEXT && !strcmp(item, "b"), "classes_[1] is %lld x %lld dtype %lld "
          "'%s' (expected 1 x 2 TEXT 'b')", (long long)r, (long long)c, (long long)t, item);
    /* PREDICT answers the class index (int32), which maps through classes_ */
    int64_t orows = -1, oc = -1, od = -2;
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT, 0, 2, W1B_D, 0, &orows, &oc, &od));
    CHECK(orows == 2 && oc == 1 && od == MOJOLEARN_DTYPE_I32, "TEXT-labelled predict sized %lld x %lld dtype %lld "
          "(expected 2 x 1 int32)", (long long)orows, (long long)oc, (long long)od);
    float q[4] = {1.0f, 2.0f, 18.0f, 2.0f}; /* a row of the "b" rows, a row of the "a" rows */
    int32_t index[2] = {-1, -1};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, W1B_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, 0, index, 2, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    const char *table[2] = {classes, classes + 2}; /* classes_ split at its NULs */
    CHECK(index[0] >= 0 && index[0] < 2 && index[1] >= 0 && index[1] < 2 && !strcmp(table[index[0]], "b")
          && !strcmp(table[index[1]], "a"), "TEXT-labelled predict indices %d, %d (expected the texts 'b', 'a')",
          (int)index[0], (int)index[1]);
    char text_dst[8];
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, q, 2, W1B_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                  NULL, 0, 0, text_dst, 2, 1, MOJOLEARN_DTYPE_TEXT, 0, NULL),
            "a TEXT predict dst");
    /* SCORE with TEXT y: the accuracy of the state's own predict (ClassifierMixin.score); an unseen label is a miss */
    int32_t fitted[W1B_N];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, x, W1B_N, W1B_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, 0, fitted, W1B_N, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    int hits = 0;
    for (int i = 0; i < W1B_N; i++) hits += fitted[i] >= 0 && fitted[i] < 2 && !strcmp(table[fitted[i]], labels[i]);
    double score = -1;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, x, W1B_N, W1B_D, MOJOLEARN_DTYPE_F32, y, W1B_N, 1,
                             MOJOLEARN_DTYPE_TEXT, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    CHECK(score == (double)hits / W1B_N, "TEXT score %g (predict matches %d of %d)", score, hits, (int)W1B_N);
    const char *unseen_labels[2] = {"b", "zz"};
    char unseen[8];
    OK(w1b_pack(unseen_labels, 2, unseen, sizeof unseen) == 5 ? 0 : 1);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, q, 2, W1B_D, MOJOLEARN_DTYPE_F32, unseen, 2, 1,
                             MOJOLEARN_DTYPE_TEXT, NULL, 0, 0, NULL, 0, 0, 0, 0, &score));
    CHECK(score == 0.5, "TEXT score with an unseen label %g (expected 0.5)", score);
    /* digest_ of a TEXT fit (lane M-DIGEST: the core's digest hashes classes_ as its text; it was refused while the C
       digest copied Python's save-schema fields): served, 64 lowercase hex digits */
    char digest[72];
    int64_t digest_length = 0;
    OK(mojolearn_member_digest(family, state, digest, (int64_t)sizeof digest, &digest_length));
    CHECK(is_hex64(digest, digest_length), "TEXT-labelled digest '%s' is not 64 lowercase hex digits", digest);
    /* restore: TEXT classes given back in code-point order; a wrong order is refused */
    OK(mojolearn_member_labels_restore(family, state, "a\0b\0", 2, MOJOLEARN_DTYPE_TEXT));
    REFUSED(mojolearn_member_labels_restore(family, state, "b\0a\0", 2, MOJOLEARN_DTYPE_TEXT),
            "TEXT classes out of order");
    /* THE LENGTH PROTOCOL: criterion's default 'gini' (sklearn RandomForestClassifier(criterion='gini')) */
    int64_t kind = -1, text_length = -1;
    char small[2], whole[8];
    REFUSED(mojolearn_estimator_get_param(state, "criterion", &kind, NULL, NULL, small, (int64_t)sizeof small,
                                          &text_length, NULL),
            "get_param into a short buffer");
    CHECK(text_length == 4, "get_param's text_length after a short buffer %lld (expected 4)", (long long)text_length);
    OK(mojolearn_estimator_get_param(state, "criterion", &kind, NULL, NULL, whole, text_length + 1, &text_length, NULL));
    CHECK(kind == MOJOLEARN_VALUE_TEXT && !strcmp(whole, "gini"), "get_param criterion: kind %lld '%s'", (long long)kind,
          whole);
    OK(mojolearn_member_free(family, state));

    /* code-point order, not a locale's: sorted(["b", "a", "B"]) == ["B", "a", "b"] (Python's str order) */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, 1, k, kk, nn, ii, NULL, NULL, &family,
                                     &state));
    const char *three[W1B_N];
    for (int i = 0; i < W1B_N; i++) three[i] = i < 7 ? "b" : (i < 14 ? "a" : "B");
    char y3[W1B_N * 2];
    OK(w1b_pack(three, W1B_N, y3, sizeof y3) == W1B_N * 2 ? 0 : 1);
    OK(mojolearn_member_fit(family, state, x, W1B_N, W1B_D, MOJOLEARN_DTYPE_F32, y3, W1B_N, 1, MOJOLEARN_DTYPE_TEXT,
                            NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    memset(classes, 0, sizeof classes);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RANDOMFORESTCLASSIFIER, state, "classes_", classes,
                                     (int64_t)sizeof classes, -1, &r, &c, &t));
    CHECK(c == 6 && memcmp(classes, "B\0a\0b\0", 6) == 0, "classes_ of [b, a, B] is not B, a, b (code-point order)");
    OK(mojolearn_member_free(family, state));
}

static void w1b_sizing(void) {
    /* KMeans fit_transform: the unfitted state answers n_clusters columns (KMeans.fit_transform returns the
       distances to the n_clusters centers), the call's rows, float32 */
    const char *k[1] = {"n_clusters"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT}, ii[1] = {3};
    double nn[1] = {3.0};
    int64_t family = -1, state = 0, orows = -1, oc = -1, od = -2;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_KMEANS, 1, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_TRANSFORM, 0, W1B_N, W1B_D, 0, &orows, &oc, &od));
    CHECK(orows == W1B_N && oc == 3, "unfitted KMeans(n_clusters=3) fit_transform sized %lld x %lld (expected %d x 3)",
          (long long)orows, (long long)oc, (int)W1B_N);
    REFUSED(mojolearn_member_outputs(family, state, MOJOLEARN_OP_TRANSFORM, -1, W1B_N, W1B_D, 0, &orows, &oc, &od),
            "outputs with negative flags");
    OK(mojolearn_member_free(family, state));
}

static void w1b_missing_y(void) {
    /* LinearRegression.fit(X, y): y is required (scikit-learn); the core refuses its absence in Python's words */
    float x[W1B_N * W1B_D];
    w1b_rows(x);
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_LINEARREGRESSION, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    REFUSED(mojolearn_member_fit(family, state, x, W1B_N, W1B_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                 NULL),
            "LinearRegression.fit without y");
    EXPECT_TEXT("TypeError: LinearRegression.fit() missing 1 required positional argument: 'y'");
    OK(mojolearn_member_free(family, state));
    /* lane AUDIT-W1B: an INHERITED fit is named by its defining class, as Python's TypeError names it
       (PoissonRegressor.fit is bindings/mojolearn/_linear_glm.py _GLMBase.fit(self, X, y, sample_weight=None)) */
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_POISSONREGRESSOR, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    REFUSED(mojolearn_member_fit(family, state, x, W1B_N, W1B_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                 NULL),
            "PoissonRegressor.fit without y");
    EXPECT_TEXT("TypeError: _GLMBase.fit() missing 1 required positional argument: 'y'");
    OK(mojolearn_member_free(family, state));
}

static void w1b_query_sizing(void) {
    /* lane AUDIT-W1B: GaussianNB.predict_log_proba (op PREDICT, query 1) is sized as predict_proba: rows x n_classes
       (scikit-learn: predict_log_proba returns (n_samples, n_classes)), not predict's one column */
    float x[W1B_N * W1B_D];
    w1b_rows(x);
    int32_t y[W1B_N];
    for (int i = 0; i < W1B_N; i++) y[i] = i % 3; /* three classes */
    int64_t family = -1, state = 0, orows = -1, oc = -1, od = -2;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_GAUSSIANNB, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, x, W1B_N, W1B_D, MOJOLEARN_DTYPE_F32, y, W1B_N, 1, MOJOLEARN_DTYPE_I32, NULL,
                            0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                            NULL, NULL, NULL));
    OK(mojolearn_member_outputs(family, state, MOJOLEARN_OP_PREDICT, 1 + 1, 2, W1B_D, 0, &orows, &oc, &od));
    CHECK(orows == 2 && oc == 3, "GaussianNB predict_log_proba sized %lld x %lld (expected 2 x 3)", (long long)orows,
          (long long)oc);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3w1b(void) {
    w1b_text_labels();
    w1b_sizing();
    w1b_missing_y();
    w1b_query_sizing();
}

#endif /* MOJOLEARN_SMOKE_P3W1B_H */
