/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3select.h: RFE AND ITERATIVEIMPUTER FROM PLAIN C (lane p3-e1d META-SELECT, 2026-12-06;
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row E1d). Included by capi_smoke.c (part `p3select`, wired by W1); uses its
 * CHECK / OK / REFUSED / last_error. Each nested estimator is made by name and its handle FREED BEFORE the fit (the
 * meta-estimator holds a clone: spec 3.3). Expectations come from the Python behaviour's source (file:line beside
 * each) or from a property of the fixture, never from this library's output:
 *
 *   rfe_regressor   RFE(LinearRegression(), n_features_to_select=2) on y = 3 x0 - 2 x1 + 1 EXACTLY (the 12 x 4 fixture
 *                   below, a full-rank design): the least-squares coefficients of x2 and x3 are 0, those of x0 and x1
 *                   3 and -2, so the squared-coefficient importances (bindings/mojolearn/_prep_encode.py:1677 RFE
 *                   docstring) eliminate x2 and x3 first: support_ [1, 1, 0, 0], ranking_ 1 for the kept columns and
 *                   {2, 3} for the others (scikit-learn's ranking: the last removed ranks 2), n_features_ 2,
 *                   n_features_in_ 4; transform is the kept columns bit for bit (`_SelectorMixin.transform`: a
 *                   gather); predict reproduces y (the final LinearRegression fits it exactly; float32 tolerance) and
 *                   score is R^2 1 (float32 tolerance); a second fit of the same values gives the same bits
 *   rfe_classifier  RFE(LogisticRegression(), n_features_to_select=2) over the two well-separated groups of 8 rows x 3
 *                   (every column separates them): predict returns the classes (a classifier on separable groups)
 *   rfe_refusals    estimator=None constructs and its FIT refuses (audit-p3-e1d: Python's timing) "TypeError:
 *                   mojolearn: RFE requires a mojolearn estimator; got NoneType" (bindings/prep_native_estimator_door.mojo
 *                   :83); n_features_to_select='two' constructs and its fit refuses with CPython int()'s words
 *                   "ValueError: invalid literal for int() with base 10: 'two'"; step=0: the fit refuses "mojolearn: step
 *                   must be > 0" (core/prep_select_run.mojo:346, before any round: bindings/prep_select_native_door.mojo
 *                   :653); GaussianNB (no coef_, no feature_importances_) with a round to run: the first round refuses
 *                   "mojolearn: RFE needs an estimator with coef_ or feature_importances_" (core/prep_select_run.mojo
 *                   :455) and with n_features_to_select = n_features (no round) the fit runs (scikit-learn reads no
 *                   importance then: bindings/member_rfe_boundary_door.mojo:139-140)
 *   iterimp         IterativeImputer() (the built-in Bayesian ridge) on 10 x 3 with NaN in columns 0 and 2: the output
 *                   holds no NaN, every observed entry is the input's word (an imputer writes missing entries only:
 *                   bindings/mojolearn/_prep_encode.py:1039-1043), n_features_in_ 3, n_features_with_missing_ 2,
 *                   1 <= n_iter_ <= max_iter (10); with add_indicator=True the output gains one column per feature
 *                   with a missing value in fit (0 then 2), 1.0 exactly where that feature is missing
 *                   (`MissingIndicator`, _prep_encode.py:1090-1091); transform of a 2-column X is refused "mojolearn:
 *                   X has 2 features, IterativeImputer was fitted with 3" (bindings/prep_encode_cats_unpack.mojo:73)
 *   iterimp_member  IterativeImputer(estimator=BayesianRidge()) (a supplied member, its handle freed first): no NaN, the
 *                   observed words kept; sample_posterior=True over LinearRegression (no return_std) is refused at
 *                   the fit with "mojolearn: If 'sample_posterior' is True, the estimator must support 'return_std' in
 *                   its 'predict' method." (bindings/prep_iterimp_native_door.mojo:169, :211-215);
 *                   imputation_order='bogus' is refused "mojolearn: invalid imputation_order 'bogus'" (:204-207);
 *                   (audit-p3-e1d) two transforms of one fit give the same bits; estimator=5 is refused at the fit
 *                   "TypeError: mojolearn: IterativeImputer requires a mojolearn estimator; got int"; a splitter='random'
 *                   DecisionTreeRegressor is refused at construction in the C_PENDING words
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3SELECT_H
#define MOJOLEARN_SMOKE_P3SELECT_H

#include <math.h>

enum { SELN = 12, SELD = 4, SELCN = 8, SELCD = 3, IIN = 10, IID = 3 };

/* y = 3 x0 - 2 x1 + 1 exactly; x2, x3 are not in y (a full-rank design with the intercept) */
static const float SEL_X[SELN * SELD] = {
    1, 3, 2, 6,   2, 1, 7, 2,   3, 4, 1, 8,   4, 1, 8, 3,   5, 5, 2, 1,   6, 9, 8, 8,
    7, 2, 1, 5,   8, 6, 8, 3,   9, 5, 2, 0,   10, 3, 8, 7,  11, 5, 4, 1,  12, 8, 5, 7,
};

static void sel_target(float *y) {
    for (int i = 0; i < SELN; i++)
        y[i] = 3.0f * SEL_X[i * SELD] - 2.0f * SEL_X[i * SELD + 1] + 1.0f;
}

/* two groups of 4 rows, every column separating them */
static const float SELC_X[SELCN * SELCD] = {
    0.0f, 1.0f, 2.0f,   0.5f, 1.5f, 2.5f,   1.0f, 0.0f, 1.0f,   0.25f, 2.0f, 0.5f,
    10.0f, 11.0f, 12.0f, 10.5f, 11.5f, 12.5f, 11.0f, 10.0f, 11.0f, 10.25f, 12.0f, 10.5f,
};
static const int32_t SELC_Y[SELCN] = {0, 0, 0, 0, 1, 1, 1, 1};

static int64_t sel_make(const char *name, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(name, 0, NULL, NULL, NULL, NULL, NULL, NULL, family, &state));
    return state;
}

#ifdef MOJOLEARN_EST_RFE
/* RFE(<estimator handle>, n_features_to_select=nsel, step=step) */
static int64_t sel_rfe(int64_t nested, double nsel, double step, int64_t *family) {
    const char *k[3] = {"estimator", "n_features_to_select", "step"};
    int64_t kk[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {0.0, nsel, step};
    int64_t ii[3] = {nested, (int64_t)nsel, (int64_t)step};
    int64_t state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_RFE, 3, k, kk, nn, ii, NULL, NULL, NULL, family, &state));
    return state;
}

static void sel_rfe_regressor_fit(float *kept, int64_t *ranking) {
    int64_t lf = -1, family = -1;
    int64_t lr = sel_make(MOJOLEARN_EST_LINEARREGRESSION, &lf);
    int64_t state = sel_rfe(lr, 2, 1, &family);
    CHECK(family == MOJOLEARN_FAMILY_ENSEMBLE, "RFE family %lld", (long long)family);
    OK(mojolearn_member_free(lf, lr)); /* the RFE holds a clone */
    float y[SELN];
    sel_target(y);
    OK(mojolearn_member_fit(family, state, SEL_X, SELN, SELD, MOJOLEARN_DTYPE_F32, y, SELN, 1, MOJOLEARN_DTYPE_F32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                            NULL));
    int64_t rows = -1, cols = -1, dtype = -1;
    int64_t count = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RFE, state, "n_features_", &count, (int64_t)sizeof count, -1,
                                     &rows, &cols, &dtype));
    CHECK(count == 2, "RFE n_features_ %lld, expected 2", (long long)count);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RFE, state, "n_features_in_", &count, (int64_t)sizeof count, -1,
                                     &rows, &cols, &dtype));
    CHECK(count == SELD, "RFE n_features_in_ %lld, expected %d", (long long)count, SELD);
    unsigned char support[SELD];
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RFE, state, "support_", support, (int64_t)sizeof support, -1, &rows,
                                     &cols, &dtype));
    CHECK(support[0] && support[1] && !support[2] && !support[3], "RFE support_ %d %d %d %d, expected 1 1 0 0",
          support[0], support[1], support[2], support[3]);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RFE, state, "ranking_", ranking, (int64_t)(SELD * sizeof *ranking),
                                     -1, &rows, &cols, &dtype));
    CHECK(ranking[0] == 1 && ranking[1] == 1 && ranking[2] + ranking[3] == 5 && ranking[2] != ranking[3],
          "RFE ranking_ %lld %lld %lld %lld, expected 1 1 and {2, 3}", (long long)ranking[0], (long long)ranking[1],
          (long long)ranking[2], (long long)ranking[3]);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, SEL_X, SELN, SELD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, MOJOLEARN_DTYPE_F32, kept, SELN, 2, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < SELN; i++)
        CHECK(kept[2 * i] == SEL_X[i * SELD] && kept[2 * i + 1] == SEL_X[i * SELD + 1],
              "RFE transform row %d is not the kept columns", i);
    float pred[SELN];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, SEL_X, SELN, SELD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, MOJOLEARN_DTYPE_F32, pred, SELN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < SELN; i++)
        CHECK(fabsf(pred[i] - y[i]) <= 1e-3f * (1.0f + fabsf(y[i])), "RFE predict row %d: %g, expected %g", i,
              (double)pred[i], (double)y[i]);
    double r2 = -1.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, SEL_X, SELN, SELD, MOJOLEARN_DTYPE_F32, y, SELN, 1,
                             MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F64, 0,
                             &r2));
    CHECK(r2 > 0.9999, "RFE score (R^2 of an exact fit) %g", r2);
    /* lane p3-e0b: estimator_ is a RESULT (a NEW state the caller owns): the estimator fitted on the kept columns,
     * so its predict on transform(X) is RFE's predict (RFE.predict = estimator_.predict(transform(X))), after RFE
     * is freed */
    int64_t result = 0, est = 0, est_family = -1;
    OK(mojolearn_estimator_result(state, "estimator_", &result));
    OK(mojolearn_result_get(result, "estimator_", &est, sizeof est, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    OK(mojolearn_result_get(result, "family", &est_family, sizeof est_family, MOJOLEARN_DTYPE_I64, &rows, &cols,
                            &dtype));
    mojolearn_result_free(result);
    OK(mojolearn_member_free(family, state));
    float own[SELN];
    OK(mojolearn_member_call(est_family, est, MOJOLEARN_OP_PREDICT, kept, SELN, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, own, SELN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(own, pred, sizeof own) == 0, "RFE.estimator_ on the kept columns predicts other bits than RFE");
    OK(mojolearn_member_free(est_family, est));
}

static void sel_rfe_regressor_case(void) {
    float first[SELN * 2], second[SELN * 2];
    int64_t rank1[SELD], rank2[SELD];
    sel_rfe_regressor_fit(first, rank1);
    sel_rfe_regressor_fit(second, rank2);
    CHECK(memcmp(first, second, sizeof first) == 0 && memcmp(rank1, rank2, sizeof rank1) == 0,
          "two RFE fits of the same values differ");
}

static void sel_rfe_classifier_case(void) {
    int64_t lf = -1, family = -1;
    int64_t lr = sel_make(MOJOLEARN_EST_LOGISTICREGRESSION, &lf);
    int64_t state = sel_rfe(lr, 2, 1, &family);
    OK(mojolearn_member_free(lf, lr));
    OK(mojolearn_member_fit(family, state, SELC_X, SELCN, SELCD, MOJOLEARN_DTYPE_F32, SELC_Y, SELCN, 1,
                            MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    /* lane sfix-meta: int64 codes, as StackingClassifier's LogisticRegression final estimator is read (smoke_p3vote.h
     * pv_stack_case): RFE.predict is its estimator's own predict (core/ensemble_member.mojo `_call_rfe` hands the
     * caller's dst to it), and a LogisticRegression member writes its class codes as int64 (glm/logistic_member.mojo
     * `_dense(call[].dst, MEMBER_I64, ...)`); the door converts only a wide request (core/member_host_door.mojo
     * `_out_open`: an int32 dst is the member's own view), so an int32 dst was refused in the member's words */
    int64_t pred[SELCN];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, SELC_X, SELCN, SELCD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, MOJOLEARN_DTYPE_F32, pred, SELCN, 1, MOJOLEARN_DTYPE_I64, 0, NULL));
    for (int i = 0; i < SELCN; i++)
        CHECK(pred[i] == SELC_Y[i], "RFE(LogisticRegression) predict row %d: %lld, expected %d", i, (long long)pred[i],
              SELC_Y[i]);
    OK(mojolearn_member_free(family, state));
}

static void sel_rfe_refusals_case(void) {
    int64_t family = -1, state = 0;
    const char *k[1] = {"estimator"};
    int64_t none[1] = {MOJOLEARN_VALUE_NONE};
    double nn[1] = {0.0};
    int64_t ii[1] = {0};
    /* audit-p3-e1d: Python raises it at FIT (bindings/prep_select_native_door.mojo:596 `prep_estimator_admit`, before
     * X), never at construction: RFE(None) constructs, its fit refuses */
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_RFE, 1, k, none, nn, ii, NULL, NULL, NULL, &family, &state));
    float y[SELN];
    sel_target(y);
    REFUSED(mojolearn_member_fit(family, state, SEL_X, SELN, SELD, MOJOLEARN_DTYPE_F32, y, SELN, 1,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL,
                                 NULL, NULL, NULL, NULL, NULL), "RFE(estimator=None).fit");
    CHECK(strstr(last_error(), "TypeError: mojolearn: RFE requires a mojolearn estimator; got NoneType") != NULL,
          "RFE(None) words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    int64_t lf = -1;
    int64_t lr = sel_make(MOJOLEARN_EST_LINEARREGRESSION, &lf);
    /* audit-p3-e1d: n_features_to_select='two' constructs (Python stores it); the fit refuses with int()'s words
     * after X (bindings/member_rfe_boundary_door.mojo:422 `rfe_count_words`, called at
     * bindings/prep_select_native_door.mojo:651; CPython's int('two')) */
    {
        const char *kt[2] = {"estimator", "n_features_to_select"};
        int64_t kkt[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT};
        double nnt[2] = {0.0, 0.0};
        int64_t iit[2] = {lr, 0};
        const char *tt[2] = {NULL, "two"};
        state = 0;
        OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_RFE, 2, kt, kkt, nnt, iit, tt, NULL, NULL, &family,
                                                &state));
        REFUSED(mojolearn_member_fit(family, state, SEL_X, SELN, SELD, MOJOLEARN_DTYPE_F32, y, SELN, 1,
                                     MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL,
                                     NULL, NULL, NULL, NULL, NULL), "RFE(n_features_to_select='two').fit");
        CHECK(strstr(last_error(), "ValueError: invalid literal for int() with base 10: 'two'") != NULL,
              "RFE n_features_to_select='two' words: %s", last_error());
        OK(mojolearn_member_free(family, state));
    }
    state = sel_rfe(lr, 2, 0, &family);
    REFUSED(mojolearn_member_fit(family, state, SEL_X, SELN, SELD, MOJOLEARN_DTYPE_F32, y, SELN, 1,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL,
                                 NULL, NULL, NULL, NULL, NULL), "RFE(step=0).fit");
    CHECK(strstr(last_error(), "mojolearn: step must be > 0") != NULL, "RFE step=0 words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(lf, lr));
    int64_t gf = -1;
    int64_t nb = sel_make(MOJOLEARN_EST_GAUSSIANNB, &gf);
    state = sel_rfe(nb, 1, 1, &family);
    REFUSED(mojolearn_member_fit(family, state, SELC_X, SELCN, SELCD, MOJOLEARN_DTYPE_F32, SELC_Y, SELCN, 1,
                                 MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL,
                                 NULL, NULL, NULL, NULL, NULL), "RFE(GaussianNB) with an elimination round");
    CHECK(strstr(last_error(), "mojolearn: RFE needs an estimator with coef_ or feature_importances_") != NULL,
          "RFE(GaussianNB) words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    state = sel_rfe(nb, SELCD, 1, &family); /* n_features_to_select = n_features: no round, the final fit runs */
    OK(mojolearn_member_fit(family, state, SELC_X, SELCN, SELCD, MOJOLEARN_DTYPE_F32, SELC_Y, SELCN, 1,
                            MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(gf, nb));
}
#endif

#ifdef MOJOLEARN_EST_ITERATIVEIMPUTER
/* 10 x 3: x2 = x0 + x1, NaN at (1, 0), (4, 2), (7, 2) */
static void ii_fixture(float *x) {
    for (int i = 0; i < IIN; i++) {
        x[i * IID] = (float)(i + 1);
        x[i * IID + 1] = (float)((i * 7) % 5);
        x[i * IID + 2] = x[i * IID] + x[i * IID + 1];
    }
    x[1 * IID] = NAN;
    x[4 * IID + 2] = NAN;
    x[7 * IID + 2] = NAN;
}

/* the output's first IID columns: no NaN, every observed entry the input's word */
static void ii_check(const float *x, const float *xt, int64_t width, const char *what) {
    for (int i = 0; i < IIN; i++)
        for (int j = 0; j < IID; j++) {
            float v = xt[i * width + j];
            CHECK(!isnan(v), "%s: row %d column %d is still NaN", what, i, j);
            if (!isnan(x[i * IID + j]))
                CHECK(memcmp(&v, &x[i * IID + j], sizeof v) == 0, "%s: observed entry (%d, %d) changed", what, i, j);
        }
}

static void sel_iterimp_case(void) {
    float x[IIN * IID], xt[IIN * IID];
    ii_fixture(x);
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_ITERATIVEIMPUTER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    OK(mojolearn_member_fit(family, state, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM, xt, IIN, IID, MOJOLEARN_DTYPE_F32, 0,
                            NULL, NULL, NULL, NULL, NULL, NULL));
    ii_check(x, xt, IID, "IterativeImputer fit_transform");
    int64_t rows = -1, cols = -1, dtype = -1, value = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ITERATIVEIMPUTER, state, "n_features_in_", &value,
                                     (int64_t)sizeof value, -1, &rows, &cols, &dtype));
    CHECK(value == IID, "IterativeImputer n_features_in_ %lld", (long long)value);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ITERATIVEIMPUTER, state, "n_features_with_missing_", &value,
                                     (int64_t)sizeof value, -1, &rows, &cols, &dtype));
    /* lane sfix-meta: scikit-learn sets n_features_with_missing_ = len(self._get_ordered_idx(mask)), and with the default
     * skip_complete=False that order is every feature (`np.arange(n_features)`), not only the 2 with a NaN: 3 here
     * (x_prep/iterimp_run.mojo `fitted.n_missing = ln[0]`, the first round's order length, answers it) */
    CHECK(value == IID, "IterativeImputer n_features_with_missing_ %lld, expected %d (skip_complete=False: every "
          "feature)", (long long)value, IID);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_ITERATIVEIMPUTER, state, "n_iter_", &value, (int64_t)sizeof value,
                                     -1, &rows, &cols, &dtype));
    CHECK(value >= 1 && value <= 10, "IterativeImputer n_iter_ %lld, expected 1 .. 10", (long long)value);
    float again[IIN * IID];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, again, IIN, IID, MOJOLEARN_DTYPE_F32, 0, NULL));
    ii_check(x, again, IID, "IterativeImputer transform");
    float narrow[IIN * 2];
    for (int i = 0; i < IIN; i++) {
        narrow[2 * i] = 1.0f;
        narrow[2 * i + 1] = 2.0f;
    }
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, narrow, IIN, 2, MOJOLEARN_DTYPE_F32, NULL, 0,
                                  0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, again, IIN, IID, MOJOLEARN_DTYPE_F32, 0, NULL),
            "IterativeImputer transform of 2 columns");
    CHECK(strstr(last_error(), "mojolearn: X has 2 features, IterativeImputer was fitted with 3") != NULL,
          "IterativeImputer width words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    /* add_indicator: one column per feature with a missing value in fit (0, then 2), 1.0 where it is missing */
    const char *k[1] = {"add_indicator"};
    int64_t kk[1] = {MOJOLEARN_VALUE_BOOL};
    double nn[1] = {1.0};
    int64_t ii[1] = {1};
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_ITERATIVEIMPUTER, 1, k, kk, nn, ii, NULL, NULL, &family, &state));
    float wide[IIN * (IID + 2)];
    OK(mojolearn_member_fit(family, state, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM, wide, IIN, IID + 2, MOJOLEARN_DTYPE_F32,
                            0, NULL, NULL, NULL, NULL, NULL, NULL));
    ii_check(x, wide, IID + 2, "IterativeImputer(add_indicator=True)");
    for (int i = 0; i < IIN; i++) {
        float m0 = isnan(x[i * IID]) ? 1.0f : 0.0f;
        float m2 = isnan(x[i * IID + 2]) ? 1.0f : 0.0f;
        CHECK(wide[i * (IID + 2) + IID] == m0 && wide[i * (IID + 2) + IID + 1] == m2,
              "IterativeImputer indicator row %d: %g %g, expected %g %g", i, (double)wide[i * (IID + 2) + IID],
              (double)wide[i * (IID + 2) + IID + 1], (double)m0, (double)m2);
    }
    OK(mojolearn_member_free(family, state));
}

static int64_t ii_with(int64_t nested, const char *key, int64_t kind, double number, const char *text,
                       int64_t *family) {
    const char *k[2] = {"estimator", key};
    int64_t kk[2] = {MOJOLEARN_VALUE_ESTIMATOR, kind};
    double nn[2] = {0.0, number};
    int64_t ii[2] = {nested, (int64_t)number};
    const char *tt[2] = {NULL, text};
    int64_t state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_ITERATIVEIMPUTER, key ? 2 : 1, k, kk, nn, ii, tt, NULL, NULL,
                                            family, &state));
    return state;
}

static void sel_iterimp_member_case(void) {
    float x[IIN * IID], xt[IIN * IID];
    ii_fixture(x);
    int64_t bf = -1, family = -1;
    int64_t br = sel_make(MOJOLEARN_EST_BAYESIANRIDGE, &bf);
    int64_t state = ii_with(br, NULL, 0, 0.0, NULL, &family);
    OK(mojolearn_member_free(bf, br)); /* the imputer holds a clone */
    OK(mojolearn_member_fit(family, state, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM, xt, IIN, IID, MOJOLEARN_DTYPE_F32, 0,
                            NULL, NULL, NULL, NULL, NULL, NULL));
    ii_check(x, xt, IID, "IterativeImputer(BayesianRidge()) fit_transform");
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, xt, IIN, IID, MOJOLEARN_DTYPE_F32, 0, NULL));
    ii_check(x, xt, IID, "IterativeImputer(BayesianRidge()) transform");
    /* audit-p3-e1d: the fitted steps are lent to the kind's state ONCE per fit; a second transform reads the same
     * steps and gives the same bits (sample_posterior False: no draw advances anything) */
    float xt2[IIN * IID];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, xt2, IIN, IID, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(xt, xt2, sizeof xt) == 0, "IterativeImputer(BayesianRidge()): two transforms differ");
    OK(mojolearn_member_free(family, state));
    /* audit-p3-e1d: a value that is not an estimator is refused at FIT, before X (bindings/prep_iterimp_native_door.mojo
     * :183-190 `_refuse` -> bindings/prep_native_estimator_door.mojo:83 `prep_estimator_admit`) */
    {
        const char *k5[1] = {"estimator"};
        int64_t kk5[1] = {MOJOLEARN_VALUE_INT};
        double nn5[1] = {5.0};
        int64_t ii5[1] = {5};
        state = 0;
        OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_ITERATIVEIMPUTER, 1, k5, kk5, nn5, ii5, NULL, NULL, NULL,
                                                &family, &state));
        REFUSED(mojolearn_member_fit(family, state, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                     MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "IterativeImputer(estimator=5)");
        CHECK(strstr(last_error(), "TypeError: mojolearn: IterativeImputer requires a mojolearn estimator; got int")
              != NULL, "IterativeImputer(estimator=5) words: %s", last_error());
        OK(mojolearn_member_free(family, state));
    }
#ifdef MOJOLEARN_EST_DECISIONTREEREGRESSOR
    /* audit-p3-e1d C_PENDING: a splitter='random' tree is refused at construction in words (core/meta_admit_select.mojo
     * `_iterimp_pending`), never stepped on a member other than the Python route's inner ExtraTrees forest */
    {
        const char *kd[1] = {"splitter"};
        int64_t kkd[1] = {MOJOLEARN_VALUE_TEXT};
        double nnd[1] = {0.0};
        int64_t iid[1] = {0};
        const char *ttd[1] = {"random"};
        int64_t tf = -1, tree = 0;
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_DECISIONTREEREGRESSOR, 1, kd, kkd, nnd, iid, ttd, NULL, &tf,
                                         &tree));
        const char *kr[1] = {"estimator"};
        int64_t kkr[1] = {MOJOLEARN_VALUE_ESTIMATOR};
        double nnr[1] = {0.0};
        int64_t iir[1] = {tree};
        state = 0;
        REFUSED(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_ITERATIVEIMPUTER, 1, kr, kkr, nnr, iir, NULL, NULL,
                                                     NULL, &family, &state), "IterativeImputer(DecisionTree random)");
        CHECK(strstr(last_error(), "with splitter='random' (c_pending") != NULL, "splitter='random' words: %s",
              last_error());
        OK(mojolearn_member_free(tf, tree));
    }
#endif
    int64_t lf = -1;
    int64_t lr = sel_make(MOJOLEARN_EST_LINEARREGRESSION, &lf);
    state = ii_with(lr, "sample_posterior", MOJOLEARN_VALUE_BOOL, 1.0, NULL, &family);
    REFUSED(mojolearn_member_fit(family, state, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                 MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "IterativeImputer(LinearRegression(), sample_posterior=True)");
    CHECK(strstr(last_error(), "mojolearn: If 'sample_posterior' is True, the estimator must support 'return_std' in "
                 "its 'predict' method.") != NULL, "sample_posterior words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    state = ii_with(lr, "imputation_order", MOJOLEARN_VALUE_TEXT, 0.0, "bogus", &family);
    REFUSED(mojolearn_member_fit(family, state, x, IIN, IID, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                                 MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "IterativeImputer(imputation_order='bogus')");
    CHECK(strstr(last_error(), "mojolearn: invalid imputation_order 'bogus'") != NULL, "imputation_order words: %s",
          last_error());
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(lf, lr));
}
#endif

static void smoke_p3select(void) {
#ifdef MOJOLEARN_EST_RFE
    sel_rfe_regressor_case();
    sel_rfe_classifier_case();
    sel_rfe_refusals_case();
#else
    /* lane AUDIT-W2-CAPI: core/schema/ensemble_select.json is in the tree, so a header without it is stale: a FAIL */
    CHECK(0, "p3select: no RFE in capi/mojolearn_estimators.h: regenerate (tools/ops/gen_member_schema.py)");
#endif
#ifdef MOJOLEARN_EST_ITERATIVEIMPUTER
    sel_iterimp_case();
    sel_iterimp_member_case();
#else
    CHECK(0, "p3select: no IterativeImputer in capi/mojolearn_estimators.h: regenerate (tools/ops/gen_member_schema.py)");
#endif
}

#endif /* MOJOLEARN_SMOKE_P3SELECT_H */
