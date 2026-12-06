/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nb.h: lane M-NB (C_LIBRARY_PASS3_SPEC.md 7.1, 2.2 / 2.3), included by capi_smoke.c after its
 * helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3nb".
 *
 *   PARTIAL_FIT OF THE FIVE NAIVE BAYES through C, with scikit-learn's classes= (the partial_fit keyword `classes`,
 *     core/member_partial_classes.mojo) and y the caller's labels (MOJOLEARN_CLASSES_LABELS):
 *     - scikit-learn's property (sklearn/naive_bayes.py `partial_fit` "is equivalent to fit when called once on the
 *       whole data": the discrete kinds ADD the batch's class and feature counts, `_update_class_log_prior` /
 *       `_count`; GaussianNB updates theta_ by `_update_mean_variance`): two batches equal one fit on the same rows.
 *       The counts are sums of small whole numbers, exact in float32, so class_count_ / feature_count_ /
 *       category_count_ are compared EQUAL; GaussianNB's theta_ is compared to 1e-5 (another summation order);
 *     - classes_ of a partial fit on int64 labels given as numeric classes are those classes (np.unique(classes));
 *       predict answers them;
 *     - TEXT labels: classes as one TEXT value joined by "\x1f";
 *     - the Python door's three refusals in its words (bindings/prep_classify_common_door.mojo:663, :667, :619).
 *   CATEGORICALNB'S TWO LIST ATTRIBUTES (category_count_, feature_log_prob_; scikit-learn: lists of n_features arrays
 *     of shape (n_classes, n_categories_[i])): item count, each item's shape, category_count_[i][k, c] = the rows of
 *     class k whose feature i is c (sklearn CategoricalNB._count), and each row of exp(feature_log_prob_[i]) sums to 1
 *     (sklearn `_update_feature_log_prob`: log of the smoothed counts over their row sum).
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

/* attribute `name` as float32 into dst (cap floats); its element count */
static int64_t p3nb_attr(const char *est, int64_t state, const char *name, float *dst, int64_t cap) {
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, dst, cap * (int64_t)sizeof(float), MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    return r * c;
}

/* one estimator: two partial_fit batches against one fit; `exact` compares `name` equal, else to 1e-5 */
static void p3nb_equivalent(const char *est, const char *name, int exact) {
    float x[P3NB_N * P3NB_D];
    int64_t y[P3NB_N];
    p3nb_rows(x);
    p3nb_labels(y);
    int64_t fam_a = -1, whole = 0, fam_b = -1, parts = 0;
    OK(mojolearn_estimator_new_named(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &fam_a, &whole));
    OK(mojolearn_estimator_new_named(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &fam_b, &parts));
    OK(p3nb_fit(fam_a, whole, x, y, 0, P3NB_N, 0, 0));
    OK(p3nb_fit(fam_b, parts, x, y, 0, P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 1));
    /* the second batch without classes (scikit-learn: classes may be omitted after the first call) */
    OK(p3nb_fit(fam_b, parts, x, y, P3NB_HALF, P3NB_N - P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 0));
    float a[64], b[64];
    int64_t na = p3nb_attr(est, whole, "class_count_", a, 64), nb = p3nb_attr(est, parts, "class_count_", b, 64);
    CHECK(na == P3NB_K && nb == P3NB_K && !memcmp(a, b, sizeof(float) * P3NB_K),
          "%s class_count_ of two partial_fit batches differs from one fit", est);
    na = p3nb_attr(est, whole, name, a, 64);
    nb = p3nb_attr(est, parts, name, b, 64);
    CHECK(na == nb && na > 0, "%s %s: %lld elements after fit, %lld after partial_fit", est, name, (long long)na,
          (long long)nb);
    for (int64_t i = 0; i < na && i < nb; i++) {
        double diff = fabs((double)a[i] - (double)b[i]);
        CHECK(exact ? a[i] == b[i] : diff <= 1e-5 * (1.0 + fabs((double)a[i])),
              "%s %s[%lld]: fit %.9g, two partial_fit batches %.9g", est, name, (long long)i, (double)a[i],
              (double)b[i]);
    }
    if (!strcmp(est, MOJOLEARN_EST_CATEGORICALNB)) {
        /* the second batch grew feature 0's categories (p3nb_rows): its category_count_ items equal one fit's */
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
    }
    /* classes_ are the given classes, int64 (np.unique of an int classes), and predict answers them */
    int64_t r = -1, c = -1, t = -1, classes[4] = {0, 0, 0, 0};
    OK(mojolearn_estimator_attribute(est, parts, "classes_", classes, (int64_t)sizeof classes, -1, &r, &c, &t));
    CHECK(r * c == P3NB_K && t == MOJOLEARN_DTYPE_I64 && classes[0] == 10 && classes[1] == 20 && classes[2] == 30,
          "%s classes_ after partial_fit: %lld values of dtype %lld (%lld, %lld, %lld; expected int64 10, 20, 30)", est,
          (long long)(r * c), (long long)t, (long long)classes[0], (long long)classes[1], (long long)classes[2]);
    int64_t pa[P3NB_N], pb[P3NB_N];
    OK(mojolearn_member_call(fam_a, whole, MOJOLEARN_OP_PREDICT, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, 0, pa, P3NB_N, 1, MOJOLEARN_DTYPE_I64, 0, NULL));
    OK(mojolearn_member_call(fam_b, parts, MOJOLEARN_OP_PREDICT, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, 0, pb, P3NB_N, 1, MOJOLEARN_DTYPE_I64, 0, NULL));
    for (int i = 0; i < P3NB_N; i++) {
        CHECK(pb[i] == 10 || pb[i] == 20 || pb[i] == 30, "%s predict after partial_fit row %d: %lld is no class", est,
              i, (long long)pb[i]);
        if (exact) CHECK(pa[i] == pb[i], "%s predict row %d: fit %lld, partial_fit %lld", est, i, (long long)pa[i],
                         (long long)pb[i]);
    }
    OK(mojolearn_member_free(fam_a, whole));
    OK(mojolearn_member_free(fam_b, parts));
}

static void p3nb_refusals(void) {
    float x[P3NB_N * P3NB_D];
    int64_t y[P3NB_N];
    p3nb_rows(x);
    p3nb_labels(y);
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MULTINOMIALNB, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    /* bindings/prep_classify_common_door.mojo:663 */
    REFUSED(p3nb_fit(family, state, x, y, 0, P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 0), "first partial_fit, no classes");
    EXPECT_TEXT("mojolearn: classes must be passed on the first call to partial_fit.");
    OK(p3nb_fit(family, state, x, y, 0, P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 1));
    /* bindings/prep_classify_common_door.mojo:667: classes differ from the first call's (str of the door's lists) */
    static const double other[2] = {10.0, 20.0};
    const char *keys[1] = {"classes"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_ARRAY}, counts[1] = {2};
    double cols[1] = {0.0};
    const double *tuples[1] = {other};
    REFUSED(mojolearn_member_fit(family, state, x, P3NB_HALF, P3NB_D, MOJOLEARN_DTYPE_F32, y, P3NB_HALF, 1,
                                 MOJOLEARN_DTYPE_I64, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS,
                                 MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, 0, 0, 0, 1, keys, kinds, cols, counts, NULL, tuples),
            "partial_fit with other classes");
    EXPECT_TEXT("mojolearn: `classes=[10, 20]` is not the same as on last call to partial_fit, was: [10, 20, 30]");
    /* bindings/prep_classify_common_door.mojo:619: a batch label outside the classes, named by its repr */
    int64_t bad[P3NB_HALF] = {10, 20, 40, 30, 50, 40};
    REFUSED(mojolearn_member_fit(family, state, x, P3NB_HALF, P3NB_D, MOJOLEARN_DTYPE_F32, bad, P3NB_HALF, 1,
                                 MOJOLEARN_DTYPE_I64, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS,
                                 MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "partial_fit with labels outside the classes");
    EXPECT_TEXT("mojolearn: The target label(s) ['40', '50'] in y do not exist in the initial classes [10, 20, 30]");
    /* a refused batch leaves the state as it was: the same counts as after the one good batch */
    float counts_after[P3NB_K];
    CHECK(p3nb_attr(MOJOLEARN_EST_MULTINOMIALNB, state, "class_count_", counts_after, P3NB_K) == P3NB_K
              && counts_after[0] + counts_after[1] + counts_after[2] == (float)P3NB_HALF,
          "MultinomialNB class_count_ after refused batches does not sum to the first batch's %d rows", (int)P3NB_HALF);
    OK(mojolearn_member_free(family, state));
}

static void p3nb_text_classes(void) {
    /* TEXT labels: classes given as one TEXT value joined by the unit separator, y packed NUL-ended (lane P3-W1B) */
    float x[P3NB_N * P3NB_D];
    p3nb_rows(x);
    char y[P3NB_N * 4];
    size_t at = 0;
    for (int i = 0; i < P3NB_N; i++) {
        const char *label = i % 2 ? "ham" : "egg";
        memcpy(y + at, label, 4);
        at += 4;
    }
    const char *keys[1] = {"classes"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT}, ints[1] = {0};
    double nums[1] = {0.0};
    const char *texts[1] = {"spam\x1fham\x1f" "egg"};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_BERNOULLINB, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    OK(mojolearn_member_fit(family, state, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, y, P3NB_N, 1, MOJOLEARN_DTYPE_TEXT,
                            NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL,
                            0, 0, 0, 1, keys, kinds, nums, ints, texts, NULL));
    /* classes_ = sorted(classes) by code point: egg, ham, spam (three classes, one never seen in y) */
    char classes[16];
    int64_t r = -1, c = -1, t = -1;
    memset(classes, 0, sizeof classes);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_BERNOULLINB, state, "classes_", classes, (int64_t)sizeof classes, -1,
                                     &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT && c == 13 && !memcmp(classes, "egg\0ham\0spam\0", 13),
          "BernoulliNB TEXT classes_ after partial_fit: %lld bytes of dtype %lld (expected egg, ham, spam)",
          (long long)c, (long long)t);
    float counts[P3NB_K];
    CHECK(p3nb_attr(MOJOLEARN_EST_BERNOULLINB, state, "class_count_", counts, P3NB_K) == P3NB_K && counts[0] == 6.0f
              && counts[1] == 6.0f && counts[2] == 0.0f,
          "BernoulliNB class_count_ after a TEXT partial_fit: %g %g %g (expected 6 6 0)", (double)counts[0],
          (double)counts[1], (double)counts[2]);
    OK(mojolearn_member_free(family, state));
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
        /* n_categories_ = the largest category seen plus one (min_categories=None) */
        int64_t largest = 0;
        for (int i = 0; i < P3NB_N; i++)
            if ((int64_t)x[i * P3NB_D + j] > largest) largest = (int64_t)x[i * P3NB_D + j];
        CHECK(ncat[j] == largest + 1, "n_categories_[%d] = %lld (expected %lld)", j, (long long)ncat[j],
              (long long)(largest + 1));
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

/* AUDIT M-NB: an integer y's class of magnitude 2**53 or more has no exact float64 classes value (2**53 + 1 arrives
   as 2**53). Before the audit it was kept as a float64 class and the label 2**53 + 1 was coded as the class 2**53 (the
   lookup narrowed the int64 label, core/member_labels.mojo `_code_at`): the batch was ACCEPTED with a wrong class.
   Python's classes= is an exact int array, so the C form refuses it in words (core/member_partial_classes.mojo
   `_given_view`). */
static void p3nb_large_classes(void) {
    float x[P3NB_N * P3NB_D];
    p3nb_rows(x);
    int64_t y[P3NB_HALF];
    for (int i = 0; i < P3NB_HALF; i++) y[i] = i % 2 ? (int64_t)9007199254740993LL : (int64_t)1;
    static const double big[2] = {1.0, 9007199254740992.0};
    const char *keys[1] = {"classes"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_ARRAY}, counts[1] = {2};
    double cols[1] = {0.0};
    const double *tuples[1] = {big};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MULTINOMIALNB, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    REFUSED(mojolearn_member_fit(family, state, x, P3NB_HALF, P3NB_D, MOJOLEARN_DTYPE_F32, y, P3NB_HALF, 1,
                                 MOJOLEARN_DTYPE_I64, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS,
                                 MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, 0, 0, 0, 1, keys, kinds, cols, counts, NULL, tuples),
            "partial_fit with an int64 class beyond 2**53 given as a float64 classes value");
    CHECK(strstr(last_error(), "2**53") != NULL && strstr(last_error(), "classes") != NULL,
          "the 2**53 classes refusal names neither: %s", last_error());
    OK(mojolearn_member_free(family, state));
}

/* AUDIT M-NB: the classes of a FIRST call stand when that call is then refused (a label outside them): the Python
   door sets classes_ before it codes the batch (bindings/prep_classify_common_door.mojo:668-669, scikit-learn's
   `_check_partial_fit_first_call` likewise), so the next call may omit classes= and is coded against them, and a
   different classes= is refused against them. Needs the audit's amended SHARED NEED 1 (the table kept on BOTH
   paths). */
static void p3nb_first_call_refused(void) {
    float x[P3NB_N * P3NB_D];
    int64_t y[P3NB_N];
    p3nb_rows(x);
    p3nb_labels(y);
    int64_t bad[P3NB_HALF] = {10, 20, 40, 30, 10, 20};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MULTINOMIALNB, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    REFUSED(p3nb_fit(family, state, x, bad, 0, P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 1),
            "a first partial_fit whose batch holds a label outside its classes");
    EXPECT_TEXT("mojolearn: The target label(s) ['40'] in y do not exist in the initial classes [10, 20, 30]");
    /* the classes stand: no classes= now, and the batch is coded against them */
    OK(p3nb_fit(family, state, x, y, 0, P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 0));
    int64_t r = -1, c = -1, t = -1, classes[4] = {0, 0, 0, 0};
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_MULTINOMIALNB, state, "classes_", classes, (int64_t)sizeof classes,
                                     -1, &r, &c, &t));
    CHECK(r * c == P3NB_K && t == MOJOLEARN_DTYPE_I64 && classes[0] == 10 && classes[1] == 20 && classes[2] == 30,
          "MultinomialNB classes_ after a refused first call and a batch without classes=: %lld values of dtype %lld",
          (long long)(r * c), (long long)t);
    float counts_after[P3NB_K];
    CHECK(p3nb_attr(MOJOLEARN_EST_MULTINOMIALNB, state, "class_count_", counts_after, P3NB_K) == P3NB_K
              && counts_after[0] == 2.0f && counts_after[1] == 2.0f && counts_after[2] == 2.0f,
          "MultinomialNB class_count_ after the refused first call: %g %g %g (expected the good batch's 2 2 2)",
          (double)counts_after[0], (double)counts_after[1], (double)counts_after[2]);
    /* the same classes repeated on every batch (scikit-learn's common use): accepted, judged against the table */
    OK(p3nb_fit(family, state, x, y, P3NB_HALF, P3NB_N - P3NB_HALF, MOJOLEARN_OP_PARTIAL_FIT, 1));
    OK(mojolearn_member_free(family, state));
}

/* AUDIT M-NB: the parity items of the lane beside naive Bayes, each against its Python source. */
static void p3nb_parity_items(void) {
    float x[P3NB_N * P3NB_D];
    p3nb_rows(x);
    int64_t r = -1, c = -1, t = -1;
    /* Ridge.solver_ (bindings/mojolearn/linear_model.py:474-475 "always 'eig'"): a FITTED attribute, none before
       fit (Python: AttributeError); after fit the TEXT 'eig' */
    float yr[P3NB_N];
    for (int i = 0; i < P3NB_N; i++) yr[i] = x[i * P3NB_D] + 2.0f * x[i * P3NB_D + 1] + 0.5f;
    int64_t rf = -1, ridge = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RIDGE, 0, NULL, NULL, NULL, NULL, NULL, NULL, &rf, &ridge));
    char text[16];
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_RIDGE, ridge, "solver_", text, (int64_t)sizeof text, -1, &r,
                                          &c, &t),
            "Ridge.solver_ before fit");
    OK(mojolearn_member_fit(rf, ridge, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, yr, P3NB_N, 1, MOJOLEARN_DTYPE_F32, NULL,
                            0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    memset(text, 0, sizeof text);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RIDGE, ridge, "solver_", text, (int64_t)sizeof text, -1, &r, &c,
                                     &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT && c == 4 && !memcmp(text, "eig\0", 4),
          "Ridge.solver_: %lld bytes of dtype %lld (expected the TEXT 'eig')", (long long)c, (long long)t);
    OK(mojolearn_member_free(rf, ridge));

    /* LogisticRegression.predict_log_proba (linear_model.py:913: log of predict_proba, from the same fused entry):
       query 1 (flags 2) into a float64 dst, as the schema sizes it; each value is log(p) of predict_proba's p */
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
    double p[P3NB_N * 2], lp[P3NB_N * 2];
    OK(mojolearn_member_call(lf, logistic, MOJOLEARN_OP_PREDICT_PROBA, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, NULL, 0,
                             0, 0, NULL, 0, 0, p, P3NB_N, 2, MOJOLEARN_DTYPE_F64, 0, NULL));
    OK(mojolearn_member_call(lf, logistic, MOJOLEARN_OP_PREDICT_PROBA, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, NULL, 0,
                             0, 0, NULL, 0, 0, lp, P3NB_N, 2, MOJOLEARN_DTYPE_F64, 2, NULL));
    for (int k = 0; k < P3NB_N * 2; k++) {
        if (p[k] == 0.0)
            CHECK(isinf(lp[k]) && lp[k] < 0, "predict_log_proba[%d] = %.17g where predict_proba is 0", k, lp[k]);
        else
            CHECK(fabs(lp[k] - log(p[k])) <= 1e-9 * (1.0 + fabs(lp[k])),
                  "predict_log_proba[%d] = %.17g, log(predict_proba) = %.17g", k, lp[k], log(p[k]));
    }
    OK(mojolearn_member_free(lf, logistic));

    /* MinMaxScaler feature_range_ (the feature_range as rounded to float32: (-1, 2.5) is exact) and numeric_mode_
       (TEXT 'identical' or 'fast'); StandardScaler n_samples_seen_ (an int for an unweighted fit without NaN) */
    static const double range[2] = {-1.0, 2.5};
    const char *mk[1] = {"feature_range"};
    int64_t mkind[1] = {MOJOLEARN_VALUE_NUMBERS}, mcount[1] = {2};
    double mnum[1] = {0.0};
    const double *mtuple[1] = {range};
    int64_t mf = -1, minmax = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MINMAXSCALER, 1, mk, mkind, mnum, mcount, NULL, mtuple, &mf,
                                     &minmax));
    OK(mojolearn_member_fit(mf, minmax, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    double fr[2] = {0.0, 0.0};
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_MINMAXSCALER, minmax, "feature_range_", fr, (int64_t)sizeof fr,
                                     MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r * c == 2 && fr[0] == -1.0 && fr[1] == 2.5, "MinMaxScaler feature_range_ = (%g, %g), expected (-1, 2.5)",
          fr[0], fr[1]);
    memset(text, 0, sizeof text);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_MINMAXSCALER, minmax, "numeric_mode_", text, (int64_t)sizeof text,
                                     -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT && (!strcmp(text, "identical") || !strcmp(text, "fast")),
          "MinMaxScaler numeric_mode_ = '%s' of dtype %lld", text, (long long)t);
    OK(mojolearn_member_free(mf, minmax));
    int64_t sf = -1, standard = 0, seen = -1;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &sf,
                                     &standard));
    OK(mojolearn_member_fit(sf, standard, x, P3NB_N, P3NB_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_STANDARDSCALER, standard, "n_samples_seen_", &seen,
                                     (int64_t)sizeof seen, MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(seen == P3NB_N, "StandardScaler n_samples_seen_ = %lld, expected %d", (long long)seen, (int)P3NB_N);
    OK(mojolearn_member_free(sf, standard));
}

static void smoke_p3nb(void) {
    p3nb_equivalent(MOJOLEARN_EST_GAUSSIANNB, "theta_", 0);
    p3nb_equivalent(MOJOLEARN_EST_MULTINOMIALNB, "feature_count_", 1);
    p3nb_equivalent(MOJOLEARN_EST_BERNOULLINB, "feature_count_", 1);
    p3nb_equivalent(MOJOLEARN_EST_COMPLEMENTNB, "feature_count_", 1);
    p3nb_equivalent(MOJOLEARN_EST_CATEGORICALNB, "class_log_prior_", 0);
    p3nb_refusals();
    p3nb_text_classes();
    p3nb_category_lists();
    p3nb_large_classes();
    p3nb_first_call_refused();
    p3nb_parity_items();
}

#endif /* MOJOLEARN_SMOKE_P3NB_H */
