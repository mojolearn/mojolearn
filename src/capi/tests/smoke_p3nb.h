/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nb.h: lane M-NB (C_LIBRARY_PASS3_SPEC.md 7.1, 2.2 / 2.3), included by capi_smoke.c after its
 * helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3nb".
 *
 * Lane csmoke2-b (2026-12-09) and lane conv-a (2026-12-09): every member check moved to member cases
 * (member_cases_csmoke_b.json p3nb_*; member_cases_conv_a.json p3nb_*: the five naive Bayes' two partial_fit batches
 * against one fit, classes_ and predict, the classes= refusals, TEXT classes, the 2**53 classes refusal, a refused
 * first call's classes standing, predict_log_proba = log(predict_proba); C recoverable at 5962180d95). What stays here
 * (C interface: list-attribute items and the dst sizing entry):
 *   - CategoricalNB's category_count_ items of two partial_fit batches equal one fit's (the second batch grows feature
 *     0's categories);
 *   - CATEGORICALNB'S TWO LIST ATTRIBUTES (category_count_, feature_log_prob_; scikit-learn: lists of n_features arrays
 *     of shape (n_classes, n_categories_[i])): item count, each item's shape, category_count_[i][k, c] = the rows of
 *     class k whose feature i is c (sklearn CategoricalNB._count), each row of exp(feature_log_prob_[i]) sums to 1, an
 *     item past n_features and a whole-list read refused;
 *   - LogisticRegression.predict_log_proba's output sizing (mojolearn_member_outputs: 12 x 2 float64).
 */
#ifndef MOJOLEARN_SMOKE_P3NB_H
#define MOJOLEARN_SMOKE_P3NB_H

#include <math.h>
#include <string.h>

enum { P3NB_N = 12, P3NB_D = 3, P3NB_K = 3, P3NB_HALF = 6 };

/* category-coded rows (whole numbers 0 .. 2): feature 0 holds only 0 / 1 in the first six rows and a 2 after, so a
   CategoricalNB partial fit GROWS that feature's category count on its second batch */
static void p3nb_rows(float *x) {
    for (int i = 0; i < P3NB_N; i++) {
        x[i * P3NB_D] = (float)(i < P3NB_HALF ? i % 2 : (i % 3));
        x[i * P3NB_D + 1] = (float)((i * 2) % 3);
        x[i * P3NB_D + 2] = (float)((i / 4) % 3);
    }
}

/* the labels 10, 20, 30, every one in both halves */
static void p3nb_labels(int64_t *y) {
    for (int i = 0; i < P3NB_N; i++) y[i] = 10 * (1 + i % P3NB_K);
}

/* fit (flags 0) or partial_fit (MOJOLEARN_OP_PARTIAL_FIT) of `n` rows from row `first`, on int64 labels, with the
   partial_fit keyword classes = {10, 20, 30} when `with_classes` */
static int64_t p3nb_fit(int64_t family, int64_t state, const float *x, const int64_t *y, int first, int n,
                        int64_t flags, int with_classes) {
    static const double classes[P3NB_K] = {10.0, 20.0, 30.0};
    const char *keys[1] = {"classes"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_ARRAY}, counts[1] = {P3NB_K};
    double cols[1] = {0.0}; /* a vector */
    const double *tuples[1] = {classes};
    return mojolearn_member_fit(family, state, x + first * P3NB_D, n, P3NB_D, MOJOLEARN_DTYPE_F32, y + first, n, 1,
                                MOJOLEARN_DTYPE_I64, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, flags, 0,
                                NULL, 0, 0, 0, with_classes ? 1 : 0, with_classes ? keys : NULL,
                                with_classes ? kinds : NULL, with_classes ? cols : NULL, with_classes ? counts : NULL,
                                NULL, with_classes ? tuples : NULL);
}

/* KEPT (list-attribute items): CategoricalNB's category_count_ items after two partial_fit batches equal one fit's */
static void p3nb_categorical_items(void) {
    const char *est = MOJOLEARN_EST_CATEGORICALNB;
    float x[P3NB_N * P3NB_D];
    int64_t y[P3NB_N];
    p3nb_rows(x);
    p3nb_labels(y);
    int64_t fam_a = -1, whole = 0, fam_b = -1, parts = 0;
    OK(mojolearn_estimator_new_named(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &fam_a, &whole));
    OK(mojolearn_estimator_new_named(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &fam_b, &parts));
    OK(p3nb_fit(fam_a, whole, x, y, 0, P3NB_N, 0, 0));
    OK(p3nb_fit(fam_b, parts, x, y, 0, P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 1));
    OK(p3nb_fit(fam_b, parts, x, y, P3NB_HALF, P3NB_N - P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 0));
    float a[64], b[64];
    for (int j = 0; j < P3NB_D; j++) {
        int64_t ra = -1, ca = -1, rb = -1, cb = -1, ta = -1, tb = -1;
        OK(mojolearn_estimator_attribute_item(est, whole, "category_count_", j, a, (int64_t)sizeof a,
                                              MOJOLEARN_DTYPE_F32, &ra, &ca, &ta));
        OK(mojolearn_estimator_attribute_item(est, parts, "category_count_", j, b, (int64_t)sizeof b,
                                              MOJOLEARN_DTYPE_F32, &rb, &cb, &tb));
        CHECK(ra == rb && ca == cb && ra * ca > 0 && !memcmp(a, b, sizeof(float) * (size_t)(ra * ca)),
              "CategoricalNB category_count_[%d] of two partial_fit batches (%lld x %lld) differs from one fit's "
              "(%lld x %lld)", j, (long long)rb, (long long)cb, (long long)ra, (long long)ca);
    }
    OK(mojolearn_member_free(fam_a, whole));
    OK(mojolearn_member_free(fam_b, parts));
}

static void p3nb_category_lists(void) {
    float x[P3NB_N * P3NB_D];
    int64_t y[P3NB_N];
    p3nb_rows(x);
    p3nb_labels(y);
    /* non-default alpha (scikit-learn CategoricalNB(alpha=0.5)) */
    const char *k[1] = {"alpha"};
    int64_t kk[1] = {MOJOLEARN_VALUE_FLOAT}, ii[1] = {0};
    double nn[1] = {0.5};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_CATEGORICALNB, 1, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(p3nb_fit(family, state, x, y, 0, P3NB_N, 0, 0));
    int64_t items = -1;
    OK(mojolearn_estimator_attribute_items(MOJOLEARN_EST_CATEGORICALNB, state, "category_count_", &items));
    CHECK(items == P3NB_D, "category_count_ has %lld items (expected n_features %d)", (long long)items, (int)P3NB_D);
    OK(mojolearn_estimator_attribute_items(MOJOLEARN_EST_CATEGORICALNB, state, "feature_log_prob_", &items));
    CHECK(items == P3NB_D, "feature_log_prob_ has %lld items (expected n_features %d)", (long long)items, (int)P3NB_D);
    int64_t ncat[P3NB_D];
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_CATEGORICALNB, state, "n_categories_", ncat, (int64_t)sizeof ncat,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    for (int j = 0; j < P3NB_D; j++) {
        /* (n_categories_ = (3, 3, 3), the largest category seen plus one: the member case
           csmoke_b.p3nb_category_lists_n_categories; lane csmoke2-b) */
        float cc[P3NB_K * 4], flp[P3NB_K * 4];
        OK(mojolearn_estimator_attribute_item(MOJOLEARN_EST_CATEGORICALNB, state, "category_count_", j, cc,
                                              (int64_t)sizeof cc, MOJOLEARN_DTYPE_F32, &r, &c, &t));
        CHECK(r == P3NB_K && c == ncat[j], "category_count_[%d] is %lld x %lld (expected %d x %lld)", j, (long long)r,
              (long long)c, (int)P3NB_K, (long long)ncat[j]);
        for (int kc = 0; kc < P3NB_K && r == P3NB_K && c == ncat[j]; kc++) {
            for (int v = 0; v < ncat[j]; v++) {
                int count = 0;
                for (int i = 0; i < P3NB_N; i++) count += y[i] == 10 * (1 + kc) && (int)x[i * P3NB_D + j] == v;
                CHECK(cc[kc * ncat[j] + v] == (float)count, "category_count_[%d][%d, %d] = %g (expected %d rows)", j,
                      kc, v, (double)cc[kc * ncat[j] + v], count);
            }
        }
        OK(mojolearn_estimator_attribute_item(MOJOLEARN_EST_CATEGORICALNB, state, "feature_log_prob_", j, flp,
                                              (int64_t)sizeof flp, MOJOLEARN_DTYPE_F32, &r, &c, &t));
        CHECK(r == P3NB_K && c == ncat[j], "feature_log_prob_[%d] is %lld x %lld", j, (long long)r, (long long)c);
        for (int kc = 0; kc < P3NB_K && r == P3NB_K && c == ncat[j]; kc++) {
            double total = 0.0;
            for (int v = 0; v < ncat[j]; v++) total += exp((double)flp[kc * ncat[j] + v]);
            CHECK(fabs(total - 1.0) <= 1e-5, "exp(feature_log_prob_[%d]) row %d sums to %.9g, not 1", j, kc, total);
        }
    }
    /* item n_features: IndexError in the reader's words */
    float spare[16];
    REFUSED(mojolearn_estimator_attribute_item(MOJOLEARN_EST_CATEGORICALNB, state, "category_count_", P3NB_D, spare,
                                               (int64_t)sizeof spare, MOJOLEARN_DTYPE_F32, &r, &c, &t),
            "category_count_ item past n_features");
    /* the whole attribute is a list: the reader names the two calls */
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_CATEGORICALNB, state, "category_count_", spare,
                                          (int64_t)sizeof spare, MOJOLEARN_DTYPE_F32, &r, &c, &t),
            "category_count_ read whole");
    OK(mojolearn_member_free(family, state));
}

/* KEPT (dst sizing entry): LogisticRegression.predict_log_proba (query 1, flags 2) is sized 12 x 2 float64 */
static void p3nb_log_proba_sizing(void) {
    float x[P3NB_N * P3NB_D];
    p3nb_rows(x);
    int32_t codes[P3NB_N];
    for (int i = 0; i < P3NB_N; i++) codes[i] = (int32_t)(x[i * P3NB_D] + x[i * P3NB_D + 1] > 1.5f);
    int64_t lf = -1, logistic = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_LOGISTICREGRESSION, 0, NULL, NULL, NULL, NULL, NULL, NULL, &lf,
                                     &logistic));
    OK(mojolearn_member_fit(lf, logistic, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, codes, P3NB_N, 1, MOJOLEARN_DTYPE_I32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t orow = -1, ocol = -1, odt = -1;
    OK(mojolearn_member_outputs(lf, logistic, MOJOLEARN_OP_PREDICT_PROBA, 2, P3NB_N, P3NB_D, 0, &orow, &ocol, &odt));
    CHECK(orow == P3NB_N && ocol == 2 && odt == MOJOLEARN_DTYPE_F64,
          "predict_log_proba is sized %lld x %lld of dtype %lld (expected %d x 2 float64)", (long long)orow,
          (long long)ocol, (long long)odt, (int)P3NB_N);
    OK(mojolearn_member_free(lf, logistic));
}

static void smoke_p3nb(void) {
    p3nb_categorical_items();
    p3nb_category_lists();
    p3nb_log_proba_sizing();
}

#endif /* MOJOLEARN_SMOKE_P3NB_H */
