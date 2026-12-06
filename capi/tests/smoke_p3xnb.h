/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3xnb.h: lane M-XNB of pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-XNB), included by
 * capi_smoke.c after its helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error / digest_or_refused). Part "p3xnb".
 *
 * On the shared fixture (capi/tests/conformance.h: 12 rows x 3, two groups of six around 0 and 10):
 *   LabelPropagation(kernel='knn', n_neighbors=6, max_iter=200, tol=1e-4) and LabelSpreading(gamma=0.5, alpha=0.3,
 *     max_iter=50) fitted on numeric labels with the unlabeled -1 (two labeled rows per group, labels 3 and 7):
 *     classes_ leaves -1 out (scikit-learn: classes = np.unique(y); classes = classes[classes != -1]); every
 *     unlabeled row takes its group's label (transduction_ and predict: the groups lie 17 apart, so the graph has no
 *     edge between them: n_neighbors 6 is each group itself, the rbf affinity across is exp(-0.5 * 300) = 0 in
 *     float32); predict_proba and label_distributions_ rows sum to one; fit_loop_[0] is n_iter_; X_ is X; the
 *     digest of two equal fits; refusals: kernel='poly' (bindings/xneighbors_public_door.mojo `_lp_public_fit`),
 *     alpha=1.5 (neighbors/neighbors_semi_run.mojo `xn_lp_alpha_check`), an all-unlabeled y (the door's
 *     transduction_ decode through the empty classes_: IndexError).
 *   LocalOutlierFactor(n_neighbors=4, novelty=True): predict (+1 / -1), decision_function = score_samples - offset_
 *     (bindings/mojolearn/_neighbors_local_outlier.py:165), fit_predict refused; novelty=False: fit_predict (+1 /
 *     -1), predict / decision_function / score_samples refused (bindings/mojolearn/_mode.py:349 `available_if`).
 *   SVGP(inducing_points=<rows 0, 5, 7 of X>, noise_variance=0.5) on y = the row numbers: Z_ is the given array;
 *     predict_f's mean is predict's (the class doc: "the mean of predict_f"); predict_y's variance is predict_f's plus
 *     noise_variance (bindings/mojolearn/_neighbors_svgp.py:138-152); refusal: an inducing array of 2 columns
 *     (core/xneighbors_member.mojo `_sv_fit`, the door's words). Lane AUDIT-P3-M-XNB: an empty inducing array
 *     refused in the door's words; lengthscale +-0.8 predict the same bytes (gamma = 1 / (2 ls^2)); lengthscale 0
 *     refused; LabelPropagation / LabelSpreading score on the fit's y with -1 is 4 / 12 (the -1 rows are misses).
 *   LogisticRegressionCV.Cs_: refused in its c_pending words until the reader's "new_words" attribute form lands
 *     (p3-m-xnb-RESULT.md SHARED NEED 1 gives the case that replaces this one).
 */
#ifndef MOJOLEARN_SMOKE_P3XNB_H
#define MOJOLEARN_SMOKE_P3XNB_H

#include <math.h>
#include <string.h>

#define XNB_N MOJOLEARN_CONFORMANCE_ROWS
#define XNB_D MOJOLEARN_CONFORMANCE_COLS

static int64_t xnb_mode = -1;

/* the semi-supervised labels: rows 0, 1 label 3; rows 6, 7 label 7; every other row -1 (unlabeled) */
static void xnb_semi_labels(double *y) {
    for (int i = 0; i < XNB_N; i++) y[i] = -1.0;
    y[0] = y[1] = 3.0;
    y[6] = y[7] = 7.0;
}

static int64_t xnb_fit_labels(int64_t family, int64_t state, const double *y) {
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, XNB_N, XNB_D, MOJOLEARN_DTYPE_F32, y, XNB_N, 1,
                                MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL,
                                0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* attribute `name` of `est`'s state copied as stored into dst (bytes), its shape into *r x *c, its dtype *t */
static int64_t xnb_attr(const char *est, int64_t state, const char *name, void *dst, int64_t bytes, int64_t *r,
                        int64_t *c, int64_t *t) {
    return mojolearn_estimator_attribute(est, state, name, dst, bytes, -1, r, c, t);
}

/* the digest of two equal fits of `est` made by `make` / fitted by `fit` (identical library only) */
static void xnb_digest_pair(const char *est, int64_t family, int64_t state, int64_t family2, int64_t state2) {
    if (xnb_mode != MOJOLEARN_MODE_IDENTICAL) return;
    char a[65], b[65];
    int served = digest_or_refused(est, family, state, a);
    (void)digest_or_refused(est, family2, state2, b);
    if (served) {
        CHECK(strcmp(a, b) == 0, "%s: two equal fits gave digests %s and %s", est, a, b);
        printf("capi_smoke: digest %s %s\n", est, a);
    }
}

/* LabelPropagation / LabelSpreading made with (n, keys, kinds, numbers, integers, texts), fitted on the labels with
 * -1, then every method and attribute checked as the header says */
static void xnb_semi_case(const char *est, int64_t n, const char *const *keys, const int64_t *kinds,
                          const double *numbers, const int64_t *integers, const char *const *texts) {
    int64_t family = -1, state = 0, f2 = -1, s2 = 0;
    double y[XNB_N];
    xnb_semi_labels(y);
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, NULL, &family, &state));
    if (state == 0) return;
    OK(xnb_fit_labels(family, state, y));
    /* classes_: [3, 7], -1 left out */
    double classes[4] = {0};
    int64_t r = -1, c = -1, t = -1;
    OK(xnb_attr(est, state, "classes_", classes, (int64_t)sizeof classes, &r, &c, &t));
    CHECK(r * c == 2 && t == MOJOLEARN_DTYPE_F64 && classes[0] == 3.0 && classes[1] == 7.0,
          "%s.classes_ is %lld x %lld of dtype %lld: %g %g (want 3 7, float64)", est, (long long)r, (long long)c,
          (long long)t, classes[0], classes[1]);
    /* transduction_ and predict: each group's label */
    double trans[XNB_N], pred[XNB_N];
    OK(xnb_attr(est, state, "transduction_", trans, (int64_t)sizeof trans, &r, &c, &t));
    CHECK(r * c == XNB_N && t == MOJOLEARN_DTYPE_F64, "%s.transduction_ is %lld x %lld of dtype %lld", est,
          (long long)r, (long long)c, (long long)t);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, XNB_N, XNB_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, pred, XNB_N, 1, MOJOLEARN_DTYPE_F64, 0,
                             NULL));
    for (int i = 0; i < XNB_N; i++) {
        double want = i < 6 ? 3.0 : 7.0;
        CHECK(trans[i] == want, "%s.transduction_[%d] = %g (its group's label %g)", est, i, trans[i], want);
        CHECK(pred[i] == want, "%s.predict[%d] = %g (its group's label %g)", est, i, pred[i], want);
    }
    /* predict_proba: rows x 2, each row sums to one, the group's column the larger */
    float proba[XNB_N * 2];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_CONFORMANCE_X, XNB_N, XNB_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, proba, XNB_N, 2, MOJOLEARN_DTYPE_F32, 0,
                             NULL));
    for (int i = 0; i < XNB_N; i++) {
        float s = proba[2 * i] + proba[2 * i + 1];
        CHECK(fabsf(s - 1.0f) <= 1e-5f, "%s.predict_proba row %d sums to %g", est, i, (double)s);
        CHECK((i < 6) == (proba[2 * i] > proba[2 * i + 1]), "%s.predict_proba row %d: %g %g", est, i,
              (double)proba[2 * i], (double)proba[2 * i + 1]);
    }
    /* label_distributions_: rows x 2 float32, rows sum to one */
    float dist[XNB_N * 2];
    OK(xnb_attr(est, state, "label_distributions_", dist, (int64_t)sizeof dist, &r, &c, &t));
    CHECK(r == XNB_N && c == 2 && t == MOJOLEARN_DTYPE_F32, "%s.label_distributions_ is %lld x %lld of dtype %lld",
          est, (long long)r, (long long)c, (long long)t);
    for (int i = 0; i < XNB_N; i++)
        CHECK(fabsf(dist[2 * i] + dist[2 * i + 1] - 1.0f) <= 1e-5f, "%s.label_distributions_ row %d", est, i);
    /* n_iter_ and fit_loop_ = (n_iter_, milliseconds) */
    int64_t iters = -1;
    double loop[2] = {-1.0, -1.0};
    OK(xnb_attr(est, state, "n_iter_", &iters, (int64_t)sizeof iters, &r, &c, &t));
    OK(xnb_attr(est, state, "fit_loop_", loop, (int64_t)sizeof loop, &r, &c, &t));
    CHECK(iters >= 1 && loop[0] == (double)iters && loop[1] >= 0.0, "%s: n_iter_ %lld, fit_loop_ (%g, %g)", est,
          (long long)iters, loop[0], loop[1]);
    /* X_ is X; n_features_in_ */
    float xs[XNB_N * XNB_D];
    OK(xnb_attr(est, state, "X_", xs, (int64_t)sizeof xs, &r, &c, &t));
    CHECK(r == XNB_N && c == XNB_D && memcmp(xs, MOJOLEARN_CONFORMANCE_X, sizeof xs) == 0, "%s.X_ is not X", est);
    int64_t features = -1;
    OK(xnb_attr(est, state, "n_features_in_", &features, (int64_t)sizeof features, &r, &c, &t));
    CHECK(features == XNB_D, "%s.n_features_in_ %lld", est, (long long)features);
    /* score: the accuracy of predict on the group labels (scikit-learn ClassifierMixin.score) */
    double groups[XNB_N], score = -1.0;
    for (int i = 0; i < XNB_N; i++) groups[i] = i < 6 ? 3.0 : 7.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, XNB_N, XNB_D,
                             MOJOLEARN_DTYPE_F32, groups, XNB_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, 0, NULL, 0, 0, 0, 0,
                             &score));
    CHECK(score == 1.0, "%s.score %g (its predict is every group label)", est, score);
    /* score on the fit's y with -1 (lane AUDIT-P3-M-XNB): scikit-learn's ClassifierMixin.score is accuracy_score(y,
     * predict(X)); predict never answers -1, so the 8 unlabeled rows are misses and the 4 labeled rows hits: 4 / 12
     * (core/member_host_door.mojo `_score_composed`: a label the fit did not see is a miss) */
    double semi_score = -1.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, XNB_N, XNB_D,
                             MOJOLEARN_DTYPE_F32, y, XNB_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, 0, NULL, 0, 0, 0, 0,
                             &semi_score));
    CHECK(semi_score == 4.0 / 12.0, "%s.score on the fit's y with -1: %g (want 4 / 12: the -1 rows are misses)", est,
          semi_score);
    /* the digest of two equal fits */
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, NULL, &f2, &s2));
    if (s2 != 0) {
        OK(xnb_fit_labels(f2, s2, y));
        xnb_digest_pair(est, family, state, f2, s2);
        OK(mojolearn_member_free(f2, s2));
    }
    /* an all-unlabeled y: the door's run, then its transduction_ decode through the empty classes_ */
    double none[XNB_N];
    for (int i = 0; i < XNB_N; i++) none[i] = -1.0;
    REFUSED(xnb_fit_labels(family, state, none), "an all-unlabeled y");
    EXPECT_TEXT("IndexError: list index out of range");
    OK(mojolearn_member_free(family, state));
}

static void xnb_label_propagation(void) {
    const char *keys[4] = {"kernel", "n_neighbors", "max_iter", "tol"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double numbers[4] = {0, 6, 200, 1e-4};
    int64_t integers[4] = {0, 6, 200, 0};
    const char *texts[4] = {"knn", NULL, NULL, NULL};
    xnb_semi_case("LabelPropagation", 4, keys, kinds, numbers, integers, texts);
    /* kernel='poly': NotImplementedError in the door's words, at fit (the kernel's stage) */
    const char *pk[1] = {"kernel"};
    int64_t pkind[1] = {MOJOLEARN_VALUE_TEXT}, pint[1] = {0};
    double pnum[1] = {0};
    const char *ptext[1] = {"poly"};
    int64_t family = -1, state = 0;
    double y[XNB_N];
    xnb_semi_labels(y);
    OK(mojolearn_estimator_new_named("LabelPropagation", 1, pk, pkind, pnum, pint, ptext, NULL, &family, &state));
    if (state != 0) {
        REFUSED(xnb_fit_labels(family, state, y), "kernel='poly'");
        EXPECT_TEXT("NotImplementedError: LabelPropagation: kernel='poly' is not implemented ('rbf' or 'knn')");
        OK(mojolearn_member_free(family, state));
    }
}

static void xnb_label_spreading(void) {
    const char *keys[3] = {"gamma", "alpha", "max_iter"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT};
    double numbers[3] = {0.5, 0.3, 50};
    int64_t integers[3] = {0, 0, 50};
    xnb_semi_case("LabelSpreading", 3, keys, kinds, numbers, integers, NULL);
    /* alpha=1.5: refused at fit, first (bindings/xneighbors_public_door.mojo `_lp_public_fit`) */
    const char *ak[1] = {"alpha"};
    int64_t akind[1] = {MOJOLEARN_VALUE_FLOAT}, aint[1] = {0};
    double anum[1] = {1.5};
    int64_t family = -1, state = 0;
    double y[XNB_N];
    xnb_semi_labels(y);
    OK(mojolearn_estimator_new_named("LabelSpreading", 1, ak, akind, anum, aint, NULL, NULL, &family, &state));
    if (state != 0) {
        REFUSED(xnb_fit_labels(family, state, y), "alpha=1.5");
        EXPECT_TEXT("alpha must be in (0, 1)");
        OK(mojolearn_member_free(family, state));
    }
}

static int64_t xnb_x_fit(int64_t family, int64_t state, const float *y, int64_t fit_output, void *dst,
                         int64_t dst_dtype) {
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, XNB_N, XNB_D, MOJOLEARN_DTYPE_F32, y,
                                y ? XNB_N : 0, y ? 1 : 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                fit_output, dst, dst ? XNB_N : 0, dst ? 1 : 0, dst_dtype, 0, NULL, NULL, NULL, NULL,
                                NULL, NULL);
}

static int64_t xnb_query(int64_t family, int64_t state, int64_t op, void *dst, int64_t dtype) {
    return mojolearn_member_call(family, state, op, MOJOLEARN_CONFORMANCE_X, XNB_N, XNB_D, MOJOLEARN_DTYPE_F32, NULL,
                                 0, 0, 0, NULL, 0, 0, dst, XNB_N, 1, dtype, 0, NULL);
}

static void xnb_lof(void) {
    const char *keys[2] = {"n_neighbors", "novelty"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
    double numbers[2] = {4, 1};
    int64_t integers[2] = {4, 1};
    int64_t family = -1, state = 0;
    /* novelty=True: predict, decision_function, score_samples; fit_predict does not exist */
    OK(mojolearn_estimator_new_named("LocalOutlierFactor", 2, keys, kinds, numbers, integers, NULL, NULL, &family,
                                     &state));
    if (state != 0) {
        int64_t labels[XNB_N];
        REFUSED(xnb_x_fit(family, state, NULL, MOJOLEARN_OP_PREDICT, labels, MOJOLEARN_DTYPE_I64),
                "fit_predict with novelty=True");
        EXPECT_TEXT("AttributeError: This 'LocalOutlierFactor' has no attribute 'fit_predict'");
        OK(xnb_x_fit(family, state, NULL, 0, NULL, 0));
        OK(xnb_query(family, state, MOJOLEARN_OP_PREDICT, labels, MOJOLEARN_DTYPE_I64));
        for (int i = 0; i < XNB_N; i++)
            CHECK(labels[i] == 1 || labels[i] == -1, "LocalOutlierFactor.predict[%d] = %lld", i, (long long)labels[i]);
        float decision[XNB_N], samples[XNB_N];
        double offset = NAN;
        int64_t r = -1, c = -1, t = -1;
        OK(xnb_query(family, state, MOJOLEARN_OP_DECISION, decision, MOJOLEARN_DTYPE_F32));
        OK(xnb_query(family, state, MOJOLEARN_OP_SCORE_SAMPLES, samples, MOJOLEARN_DTYPE_F32));
        OK(xnb_attr("LocalOutlierFactor", state, "offset_", &offset, (int64_t)sizeof offset, &r, &c, &t));
        for (int i = 0; i < XNB_N; i++)
            CHECK(isfinite(samples[i]) && fabs((double)decision[i] - ((double)samples[i] - offset)) <= 1e-5,
                  "LocalOutlierFactor row %d: decision_function %g, score_samples %g, offset_ %g", i,
                  (double)decision[i], (double)samples[i], offset);
        OK(mojolearn_member_free(family, state));
    }
    /* novelty=False: fit_predict; predict, decision_function, score_samples do not exist */
    numbers[1] = 0;
    integers[1] = 0;
    OK(mojolearn_estimator_new_named("LocalOutlierFactor", 2, keys, kinds, numbers, integers, NULL, NULL, &family,
                                     &state));
    if (state != 0) {
        int64_t labels[XNB_N];
        float values[XNB_N];
        OK(xnb_x_fit(family, state, NULL, MOJOLEARN_OP_PREDICT, labels, MOJOLEARN_DTYPE_I64));
        int inliers = 0;
        for (int i = 0; i < XNB_N; i++) {
            CHECK(labels[i] == 1 || labels[i] == -1, "LocalOutlierFactor.fit_predict[%d] = %lld", i,
                  (long long)labels[i]);
            inliers += labels[i] == 1;
        }
        CHECK(inliers > 0, "LocalOutlierFactor.fit_predict: no inlier");
        REFUSED(xnb_query(family, state, MOJOLEARN_OP_PREDICT, labels, MOJOLEARN_DTYPE_I64), "predict, novelty=False");
        EXPECT_TEXT("AttributeError: This 'LocalOutlierFactor' has no attribute 'predict'");
        REFUSED(xnb_query(family, state, MOJOLEARN_OP_DECISION, values, MOJOLEARN_DTYPE_F32),
                "decision_function, novelty=False");
        EXPECT_TEXT("AttributeError: This 'LocalOutlierFactor' has no attribute 'decision_function'");
        REFUSED(xnb_query(family, state, MOJOLEARN_OP_SCORE_SAMPLES, values, MOJOLEARN_DTYPE_F32),
                "score_samples, novelty=False");
        EXPECT_TEXT("AttributeError: This 'LocalOutlierFactor' has no attribute 'score_samples'");
        OK(mojolearn_member_free(family, state));
    }
}

/* SVGP predict_f / predict_y (query 104 / 105, flags query + 1): mean into mean, variance into var */
static int64_t xnb_svgp_two(int64_t family, int64_t state, int64_t query, float *mean, float *var) {
    int64_t extent = XNB_N;
    const int64_t *shapes[2] = {&extent, &extent};
    void *dsts[2] = {mean, var};
    int64_t ranks[2] = {1, 1}, dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32}, result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, XNB_N, XNB_D,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                       NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes,
                                       query + 1, NULL, &result);
}

static void xnb_svgp(void) {
    /* the inducing points: rows 0, 5 and 7 of X (3 x 3, row-major) */
    double z[9];
    const int rows[3] = {0, 5, 7};
    for (int k = 0; k < 3; k++)
        for (int j = 0; j < XNB_D; j++) z[k * XNB_D + j] = (double)MOJOLEARN_CONFORMANCE_X[rows[k] * XNB_D + j];
    const char *keys[2] = {"inducing_points", "noise_variance"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_FLOAT};
    double numbers[2] = {3, 0.5};      /* ARRAY: numbers[i] its columns */
    int64_t integers[2] = {9, 0};      /* ARRAY: integers[i] its element count */
    const double *tuples[2] = {z, NULL};
    int64_t family = -1, state = 0, f2 = -1, s2 = 0;
    OK(mojolearn_estimator_new_named("SVGP", 2, keys, kinds, numbers, integers, NULL, tuples, &family, &state));
    if (state == 0) return;
    OK(xnb_x_fit(family, state, MOJOLEARN_CONFORMANCE_Y, 0, NULL, 0));
    /* Z_ is the given array (as float32) */
    float zs[9];
    int64_t r = -1, c = -1, t = -1;
    OK(xnb_attr("SVGP", state, "Z_", zs, (int64_t)sizeof zs, &r, &c, &t));
    CHECK(r == 3 && c == XNB_D, "SVGP.Z_ is %lld x %lld (the given 3 x 3)", (long long)r, (long long)c);
    for (int k = 0; k < 9; k++) CHECK(zs[k] == (float)z[k], "SVGP.Z_[%d] = %g, given %g", k, (double)zs[k], z[k]);
    /* predict; predict_f's mean is predict's; predict_y's variance is predict_f's plus noise_variance */
    float mean[XNB_N], fmean[XNB_N], fvar[XNB_N], ymean[XNB_N], yvar[XNB_N];
    OK(xnb_query(family, state, MOJOLEARN_OP_PREDICT, mean, MOJOLEARN_DTYPE_F32));
    OK(xnb_svgp_two(family, state, 104, fmean, fvar));
    OK(xnb_svgp_two(family, state, 105, ymean, yvar));
    for (int i = 0; i < XNB_N; i++) {
        CHECK(isfinite(mean[i]) && fmean[i] == mean[i] && ymean[i] == mean[i],
              "SVGP row %d: predict %g, predict_f mean %g, predict_y mean %g", i, (double)mean[i], (double)fmean[i],
              (double)ymean[i]);
        CHECK(isfinite(fvar[i]) && fvar[i] >= 0.0f && fabsf(yvar[i] - (fvar[i] + 0.5f)) <= 1e-5f * (1.0f + yvar[i]),
              "SVGP row %d: predict_f variance %g, predict_y variance %g (noise_variance 0.5)", i, (double)fvar[i],
              (double)yvar[i]);
    }
    OK(mojolearn_estimator_new_named("SVGP", 2, keys, kinds, numbers, integers, NULL, tuples, &f2, &s2));
    if (s2 != 0) {
        OK(xnb_x_fit(f2, s2, MOJOLEARN_CONFORMANCE_Y, 0, NULL, 0));
        xnb_digest_pair("SVGP", family, state, f2, s2);
        OK(mojolearn_member_free(f2, s2));
    }
    OK(mojolearn_member_free(family, state));
    /* an inducing array of 2 columns against X's 3: the member's refusal at fit, the door's words */
    double narrow[4] = {0.0, 0.0, 10.0, 10.0};
    const double *ntuples[1] = {narrow};
    int64_t nkinds[1] = {MOJOLEARN_VALUE_ARRAY}, nint[1] = {4};
    double nnum[1] = {2};
    OK(mojolearn_estimator_new_named("SVGP", 1, keys, nkinds, nnum, nint, NULL, ntuples, &family, &state));
    if (state != 0) {
        REFUSED(xnb_x_fit(family, state, MOJOLEARN_CONFORMANCE_Y, 0, NULL, 0), "inducing_points of 2 columns");
        EXPECT_TEXT("ValueError: inducing_points has 2 features, but X has 3 features");
        OK(mojolearn_member_free(family, state));
    }
    /* an EMPTY inducing array of 3 columns (lane AUDIT-P3-M-XNB): Python's admission refuses it at fit
     * (bindings/admitted_family_door.mojo:134-142 `admit_family_refuse_empty`); the C path had lent nothing and fitted
     * rows picked from X */
    double unused[1] = {0.0};
    const double *etuples[1] = {unused};
    int64_t eint[1] = {0};
    double enumb[1] = {3};
    OK(mojolearn_estimator_new_named("SVGP", 1, keys, nkinds, enumb, eint, NULL, etuples, &family, &state));
    if (state != 0) {
        REFUSED(xnb_x_fit(family, state, MOJOLEARN_CONFORMANCE_Y, 0, NULL, 0), "an empty inducing_points");
        EXPECT_TEXT("mojolearn: inducing_points is empty, shape (0, 3): Found array with 0 sample(s) (shape=(0, 3)) "
                    "while a minimum of 1 is required.");
        OK(mojolearn_member_free(family, state));
    }
    /* lengthscale is read as the door reads it, gamma = 1 / (2 lengthscale^2) (bindings/neighbors_graph_native_door.mojo
     * `_svgp_gamma`; lane AUDIT-P3-M-XNB: the C path had run gamma = lengthscale): lengthscale 0.8 and -0.8 give one
     * gamma, so their predictions are the same bytes; lengthscale 0 is refused at fit in the division's words */
    const char *lk[1] = {"lengthscale"};
    int64_t lkind[1] = {MOJOLEARN_VALUE_FLOAT}, lint[1] = {0};
    double lnum[1] = {0.8};
    float plus[XNB_N], minus[XNB_N];
    int64_t fp = -1, sp = 0, fm = -1, sm = 0;
    OK(mojolearn_estimator_new_named("SVGP", 1, lk, lkind, lnum, lint, NULL, NULL, &fp, &sp));
    lnum[0] = -0.8;
    OK(mojolearn_estimator_new_named("SVGP", 1, lk, lkind, lnum, lint, NULL, NULL, &fm, &sm));
    if (sp != 0 && sm != 0) {
        OK(xnb_x_fit(fp, sp, MOJOLEARN_CONFORMANCE_Y, 0, NULL, 0));
        OK(xnb_x_fit(fm, sm, MOJOLEARN_CONFORMANCE_Y, 0, NULL, 0));
        OK(xnb_query(fp, sp, MOJOLEARN_OP_PREDICT, plus, MOJOLEARN_DTYPE_F32));
        OK(xnb_query(fm, sm, MOJOLEARN_OP_PREDICT, minus, MOJOLEARN_DTYPE_F32));
        CHECK(memcmp(plus, minus, sizeof plus) == 0,
              "SVGP: lengthscale 0.8 and -0.8 predict differently (gamma is not 1 / (2 lengthscale^2))");
    }
    if (sp != 0) OK(mojolearn_member_free(fp, sp));
    if (sm != 0) OK(mojolearn_member_free(fm, sm));
    lnum[0] = 0.0;
    OK(mojolearn_estimator_new_named("SVGP", 1, lk, lkind, lnum, lint, NULL, NULL, &family, &state));
    if (state != 0) {
        REFUSED(xnb_x_fit(family, state, MOJOLEARN_CONFORMANCE_Y, 0, NULL, 0), "lengthscale=0");
        EXPECT_TEXT("ZeroDivisionError: float division by zero");
        OK(mojolearn_member_free(family, state));
    }
}

static void xnb_logistic_cv(void) {
    /* Cs_: the grid the state's NEW words hold (core/xlinear_schema.mojo `xlinear_cs_grid`), served since M-XNB SN1
     * (core/member_schema_run.mojo SCHEMA_ATTR_NEW_WORDS; core/schema/xlinear.json "new_words"). Python publishes it
     * at fit: an unfitted state has no Cs_ (AttributeError, scikit-learn's absent attribute); after a fit the default
     * Cs=10 is scikit-learn's np.logspace(-4, 4, 10): ten values from 1e-4 to 1e4 */
    int64_t family = -1, state = 0, r = -1, c = -1, t = -1;
    double cs[10];
    OK(mojolearn_estimator_new_named("LogisticRegressionCV", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    if (state == 0) return;
    REFUSED(xnb_attr("LogisticRegressionCV", state, "Cs_", cs, (int64_t)sizeof cs, &r, &c, &t), "Cs_ before fit");
    EXPECT_TEXT("AttributeError: 'LogisticRegressionCV' object has no attribute 'Cs_'");
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, MOJOLEARN_CONFORMANCE_ROWS,
                            MOJOLEARN_CONFORMANCE_COLS, MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y_CODES, MOJOLEARN_CONFORMANCE_ROWS, 1,
                            MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    OK(xnb_attr("LogisticRegressionCV", state, "Cs_", cs, (int64_t)sizeof cs, &r, &c, &t));
    CHECK(r * c == 10 && t == MOJOLEARN_DTYPE_F64 && fabs(cs[0] - 1e-4) <= 1e-12 && fabs(cs[9] - 1e4) <= 1e-8,
          "LogisticRegressionCV.Cs_ %lld x %lld dtype %lld, [0] %g [9] %g (want 10 values 1e-4 .. 1e4)", (long long)r,
          (long long)c, (long long)t, cs[0], cs[9]);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3xnb(void) {
    int64_t device = -1, vendor = -1;
    OK(mojolearn_core_column(&device, &vendor, &xnb_mode));
    xnb_label_propagation();
    xnb_label_spreading();
    xnb_lof();
    xnb_svgp();
    xnb_logistic_cv();
}

#endif /* MOJOLEARN_SMOKE_P3XNB_H */
