/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3boost.h: BaggingClassifier, BaggingRegressor, AdaBoostClassifier and AdaBoostRegressor made by name from
 * plain C (lane p3-e1b META-BOOST, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.5, 7.1 row E1b; the admission is
 * core/meta_admit_boost.mojo). Included by capi_smoke.c (part `p3boost`); uses its CHECK / OK / REFUSED. Every
 * expectation is a property of the definition or a reference's source (file:line beside it), never this library's
 * output:
 *
 *   bag_cls     BaggingClassifier(n_estimators=5, bootstrap=False, random_state=3) over the default tree: with
 *               bootstrap=False and max_samples=None every member sees every row (sklearn/ensemble/_bagging.py
 *               `_generate_bagging_indices`: no bootstrap, n of n rows), and a decision tree separates the two
 *               well-separated groups of the fixture, so the mean probability favours each row's own class: predict
 *               equals y; each predict_proba row sums to 1 (a mean of probability rows); n_classes_ 2, n_features_in_
 *               3; a second fit of the same estimator gives the same bits (one seed, one route)
 *   bag_nested  the same over a DecisionTreeClassifier(max_depth=2) HANDLE freed before the fit (the meta-estimator
 *               cloned it, spec 3.3), with oob_score=True: oob_score_ is an accuracy, in [0, 1]; the out-of-bag rows
 *               of oob_decision_function_ sum to 1 or are the uniform 1 / n_classes (bindings/mojolearn/
 *               _trees_bagging.py:120-123, the class's documented deviation)
 *   bag_reg     BaggingRegressor() fitted on y = x0: score equals the R^2 of its own predict (scikit-learn's
 *               RegressorMixin.score, the definition), and a second fit gives the same bits
 *   ada_cls     AdaBoostClassifier() (stumps, n_estimators=50) on the two groups: the first stump separates them,
 *               its weighted error is 0, so boosting keeps it with weight 1 and error 0 and stops
 *               (sklearn/ensemble/_weight_boosting.py `_boost_discrete`: "if estimator_error <= 0: return
 *               sample_weight, 1.0, 0.0", then `fit` breaks; xtrees/ops.mojo:466-471 the same rule): predict equals y,
 *               estimator_weights_ == [1.0], estimator_errors_ == [0.0]; the predict_proba argmax is predict
 *   ada_reg     AdaBoostRegressor(random_state=5) fitted on y = x0: score equals the R^2 of its own predict
 *   refusals    at FIT, in the Python class's words, where the Python class raises them (its fit validates):
 *               BaggingClassifier(oob_score=True, bootstrap=False) "Out of bag estimation only available if
 *               bootstrap=True" (xtrees/trees_boost_run.mojo:33-34); AdaBoostRegressor(loss='huber') "loss must be
 *               one of ('linear', 'square', 'exponential'), got 'huber'" (bindings/trees_meta_validate_unpack.mojo:
 *               218-221); AdaBoostClassifier(algorithm='SAMME.R') (:213-216); a BaggingClassifier over a
 *               StandardScaler handle, `meta_require_tree`'s words (:272-278)
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3BOOST_H
#define MOJOLEARN_SMOKE_P3BOOST_H

#if defined(MOJOLEARN_EST_BAGGINGCLASSIFIER) || defined(MOJOLEARN_EST_ADABOOSTCLASSIFIER)

enum { BSTN = 16, BSTD = 3 };

/* 16 rows x 3 features: two groups of 8 (x0 in [0, 1.75], x0 in [10, 11.75]), distinct rows */
static const float BST_X[BSTN * BSTD] = {
    0.00f, 1.0f, 2.0f,   0.25f, 1.5f, 2.5f,   0.50f, 0.0f, 1.0f,   0.75f, 2.0f, 0.5f,
    1.00f, 0.5f, 1.5f,   1.25f, 2.5f, 0.0f,   1.50f, 1.0f, 2.5f,   1.75f, 0.0f, 0.5f,
    10.00f, 11.0f, 12.0f, 10.25f, 11.5f, 12.5f, 10.50f, 10.0f, 11.0f, 10.75f, 12.0f, 10.5f,
    11.00f, 10.5f, 11.5f, 11.25f, 12.5f, 10.0f, 11.50f, 11.0f, 12.5f, 11.75f, 10.0f, 10.5f,
};
static const int32_t BST_Y[BSTN] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};

static void bst_target(float *y) {
    for (int i = 0; i < BSTN; i++) y[i] = BST_X[i * BSTD];
}

static void bst_fit_codes(int64_t family, int64_t state) {
    OK(mojolearn_member_fit(family, state, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, BST_Y, BSTN, 1, MOJOLEARN_DTYPE_I32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
}

static int64_t bst_fit_codes_rc(int64_t family, int64_t state) {
    return mojolearn_member_fit(family, state, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, BST_Y, BSTN, 1,
                                MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                NULL, NULL, NULL, NULL);
}

static void bst_fit_values(int64_t family, int64_t state, const float *y) {
    OK(mojolearn_member_fit(family, state, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, y, BSTN, 1, MOJOLEARN_DTYPE_F32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
}

static int64_t bst_fit_values_rc(int64_t family, int64_t state, const float *y) {
    return mojolearn_member_fit(family, state, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, y, BSTN, 1, MOJOLEARN_DTYPE_F32,
                                NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                NULL);
}

static void bst_predict_codes(int64_t family, int64_t state, int32_t *pred) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, pred, BSTN, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
}

static void bst_proba(int64_t family, int64_t state, double *proba) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, NULL,
                             0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, proba, BSTN, 2, MOJOLEARN_DTYPE_F64, 0, NULL));
}

/* a scalar int64 attribute (n_classes_, n_features_in_) */
static int64_t bst_attr_i64(const char *est, int64_t state, const char *name) {
    int64_t v = -1, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, MOJOLEARN_DTYPE_I64, &r, &c, &t));
    return v;
}

/* a float64 attribute into dst (at most cap words); its word count */
static int64_t bst_attr_f64(const char *est, int64_t state, const char *name, double *dst, int64_t cap) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t));
    if (r * c > cap) {
        CHECK(0, "%s.%s: %lld x %lld words, more than %lld", est, name, (long long)r, (long long)c, (long long)cap);
        return 0;
    }
    OK(mojolearn_estimator_attribute(est, state, name, dst, cap * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &r,
                                     &c, &t));
    return r * c;
}

/* score == the R^2 of the state's own predict (scikit-learn's RegressorMixin.score), predict in `dtype` */
static void bst_score_is_r2(const char *est, int64_t family, int64_t state, const float *y, int64_t dtype) {
    double pred64[BSTN];
    float pred32[BSTN];
    void *dst = dtype == MOJOLEARN_DTYPE_F64 ? (void *)pred64 : (void *)pred32;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, MOJOLEARN_DTYPE_F32, dst, BSTN, 1, dtype, 0, NULL));
    double mean = 0.0, ss_res = 0.0, ss_tot = 0.0, value = -1.0;
    for (int i = 0; i < BSTN; i++) mean += y[i];
    mean /= BSTN;
    for (int i = 0; i < BSTN; i++) {
        double p = dtype == MOJOLEARN_DTYPE_F64 ? pred64[i] : (double)pred32[i];
        ss_res += (y[i] - p) * (y[i] - p);
        ss_tot += (y[i] - mean) * (y[i] - mean);
    }
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, y, BSTN, 1,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, 0, 0, &value));
    double r2 = 1.0 - ss_res / ss_tot;
    CHECK(fabs(value - r2) <= 1e-9 * (1.0 + fabs(r2)), "%s.score %.17g, the R^2 of its own predict %.17g", est, value,
          r2);
}

#endif

#ifdef MOJOLEARN_EST_BAGGINGCLASSIFIER
static void bst_bag_cls_case(void) {
    const char *k[3] = {"n_estimators", "bootstrap", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
    double nn[3] = {5, 0, 3};
    int64_t ii[3] = {5, 0, 3};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_BAGGINGCLASSIFIER, 3, k, kk, nn, ii, NULL, NULL, NULL, &family,
                                            &state));
    CHECK(family == MOJOLEARN_FAMILY_ENSEMBLE, "BaggingClassifier family %lld", (long long)family);
    bst_fit_codes(family, state);
    int32_t pred[BSTN];
    bst_predict_codes(family, state, pred);
    for (int i = 0; i < BSTN; i++)
        CHECK(pred[i] == BST_Y[i], "BaggingClassifier(bootstrap=False) predict row %d: %d, expected %d", i, pred[i],
              BST_Y[i]);
    double proba[BSTN * 2], again[BSTN * 2];
    bst_proba(family, state, proba);
    for (int i = 0; i < BSTN; i++)
        CHECK(fabs(proba[2 * i] + proba[2 * i + 1] - 1.0) <= 1e-9, "BaggingClassifier predict_proba row %d sums to %g",
              i, proba[2 * i] + proba[2 * i + 1]);
    CHECK(bst_attr_i64(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "n_classes_") == 2, "BaggingClassifier n_classes_");
    CHECK(bst_attr_i64(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "n_features_in_") == BSTD,
          "BaggingClassifier n_features_in_");
    int64_t r = 0, c = 0, t = -1;
    REFUSED(mojolearn_estimator_attribute(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "estimators_", NULL, 0, -1, &r, &c,
                                          &t), "estimators_ (c_pending: nested states as handles)");
    /* a second fit of the same state: the same bits (one seed, one route) */
    bst_fit_codes(family, state);
    bst_proba(family, state, again);
    CHECK(memcmp(proba, again, sizeof proba) == 0, "BaggingClassifier: two fits gave different predict_proba bits");
    OK(mojolearn_member_free(family, state));
}

static void bst_bag_nested_case(void) {
#ifdef MOJOLEARN_EST_DECISIONTREECLASSIFIER
    const char *tk[1] = {"max_depth"};
    int64_t tkk[1] = {MOJOLEARN_VALUE_INT};
    double tnn[1] = {2};
    int64_t tii[1] = {2};
    int64_t tf = -1, tree = 0, family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_DECISIONTREECLASSIFIER, 1, tk, tkk, tnn, tii, NULL, NULL, &tf,
                                     &tree));
    const char *k[4] = {"estimator", "n_estimators", "oob_score", "random_state"};
    int64_t kk[4] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_INT};
    double nn[4] = {0, 8, 1, 11};
    int64_t ii[4] = {tree, 8, 1, 11};
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_BAGGINGCLASSIFIER, 4, k, kk, nn, ii, NULL, NULL, NULL, &family,
                                            &state));
    OK(mojolearn_member_free(tf, tree)); /* the meta-estimator holds a clone (spec 3.3) */
    bst_fit_codes(family, state);
    double score = -1.0;
    bst_attr_f64(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "oob_score_", &score, 1);
    CHECK(score >= 0.0 && score <= 1.0, "BaggingClassifier oob_score_ %g is no accuracy", score);
    double oob[BSTN * 2];
    int64_t words = bst_attr_f64(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "oob_decision_function_", oob, BSTN * 2);
    CHECK(words == BSTN * 2, "oob_decision_function_ has %lld words, expected %d", (long long)words, BSTN * 2);
    for (int i = 0; i < BSTN && words == BSTN * 2; i++)
        CHECK(fabs(oob[2 * i] + oob[2 * i + 1] - 1.0) <= 1e-9, "oob_decision_function_ row %d sums to %g", i,
              oob[2 * i] + oob[2 * i + 1]);
    OK(mojolearn_member_free(family, state));
#endif
}

static void bst_refusal_cases(void) {
    /* oob_score without bootstrap: refused by the FIT, in the class's words (its fit validates) */
    const char *k[2] = {"oob_score", "bootstrap"};
    int64_t kk[2] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_BOOL};
    double nn[2] = {1, 0};
    int64_t ii[2] = {1, 0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_BAGGINGCLASSIFIER, 2, k, kk, nn, ii, NULL, NULL, NULL, &family,
                                            &state));
    REFUSED(bst_fit_codes_rc(family, state), "oob_score=True with bootstrap=False");
    CHECK(strstr(last_error(), "Out of bag estimation only available if bootstrap=True") != NULL,
          "oob_score without bootstrap words: %s", last_error());
    OK(mojolearn_member_free(family, state));
#ifdef MOJOLEARN_EST_STANDARDSCALER
    /* a base that is no tree: `meta_require_tree`'s words at the FIT */
    int64_t sf = -1, scaler = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_STANDARDSCALER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &sf, &scaler));
    const char *ek[1] = {"estimator"};
    int64_t ekk[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double enn[1] = {0};
    int64_t eii[1] = {scaler};
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_BAGGINGCLASSIFIER, 1, ek, ekk, enn, eii, NULL, NULL, NULL,
                                            &family, &state));
    REFUSED(bst_fit_codes_rc(family, state), "a StandardScaler base");
    CHECK(strstr(last_error(), "is not a mojolearn DecisionTree*, RandomForest* or ExtraTrees* estimator") != NULL,
          "a non-tree base's words: %s", last_error());
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(sf, scaler));
#endif
}
#endif

#ifdef MOJOLEARN_EST_BAGGINGREGRESSOR
static void bst_bag_reg_case(void) {
    float y[BSTN];
    bst_target(y);
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_BAGGINGREGRESSOR, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                            &family, &state));
    bst_fit_values(family, state, y);
    bst_score_is_r2(MOJOLEARN_EST_BAGGINGREGRESSOR, family, state, y, MOJOLEARN_DTYPE_F64);
    double first[BSTN], again[BSTN];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, first, BSTN, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    bst_fit_values(family, state, y);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, again, BSTN, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    CHECK(memcmp(first, again, sizeof first) == 0, "BaggingRegressor: two fits gave different predict bits");
    OK(mojolearn_member_free(family, state));
}
#endif

#ifdef MOJOLEARN_EST_ADABOOSTCLASSIFIER
static void bst_ada_cls_case(void) {
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_ADABOOSTCLASSIFIER, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                            NULL, &family, &state));
    bst_fit_codes(family, state);
    int32_t pred[BSTN];
    bst_predict_codes(family, state, pred);
    for (int i = 0; i < BSTN; i++)
        CHECK(pred[i] == BST_Y[i], "AdaBoostClassifier predict row %d: %d, expected %d", i, pred[i], BST_Y[i]);
    double proba[BSTN * 2];
    bst_proba(family, state, proba);
    for (int i = 0; i < BSTN; i++)
        CHECK((proba[2 * i + 1] > proba[2 * i]) == (pred[i] == 1), "AdaBoostClassifier row %d: argmax of "
              "predict_proba (%g, %g) is not predict %d", i, proba[2 * i], proba[2 * i + 1], pred[i]);
    double weights[64], errors[64];
    int64_t nw = bst_attr_f64(MOJOLEARN_EST_ADABOOSTCLASSIFIER, state, "estimator_weights_", weights, 64);
    int64_t ne = bst_attr_f64(MOJOLEARN_EST_ADABOOSTCLASSIFIER, state, "estimator_errors_", errors, 64);
    CHECK(nw == 1 && ne == 1, "a perfect first stump stops boosting: %lld weights, %lld errors, expected 1 and 1",
          (long long)nw, (long long)ne);
    if (nw >= 1 && ne >= 1)
        CHECK(weights[0] == 1.0 && errors[0] == 0.0, "a perfect stump's weight %g and error %g, expected 1 and 0",
              weights[0], errors[0]);
    OK(mojolearn_member_free(family, state));
    /* algorithm='SAMME.R': refused by the FIT in the class's words */
    const char *k[1] = {"algorithm"};
    int64_t kk[1] = {MOJOLEARN_VALUE_TEXT};
    double nn[1] = {0};
    const char *tt[1] = {"SAMME.R"};
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_ADABOOSTCLASSIFIER, 1, k, kk, nn, NULL, tt, NULL, NULL,
                                            &family, &state));
    REFUSED(bst_fit_codes_rc(family, state), "algorithm='SAMME.R'");
    CHECK(strstr(last_error(), "NotImplementedError: algorithm='SAMME.R' is not implemented: SAMME.R was removed from "
                 "the reference (sklearn 1.6); SAMME is the algorithm.") != NULL, "SAMME.R words: %s", last_error());
    OK(mojolearn_member_free(family, state));
}
#endif

#ifdef MOJOLEARN_EST_ADABOOSTREGRESSOR
static void bst_ada_reg_case(void) {
    float y[BSTN];
    bst_target(y);
    const char *k[1] = {"random_state"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {5};
    int64_t ii[1] = {5};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_ADABOOSTREGRESSOR, 1, k, kk, nn, ii, NULL, NULL, NULL, &family,
                                            &state));
    bst_fit_values(family, state, y);
    bst_score_is_r2(MOJOLEARN_EST_ADABOOSTREGRESSOR, family, state, y, MOJOLEARN_DTYPE_F32);
    OK(mojolearn_member_free(family, state));
    /* loss='huber': refused by the FIT in the class's words */
    const char *lk[1] = {"loss"};
    int64_t lkk[1] = {MOJOLEARN_VALUE_TEXT};
    double lnn[1] = {0};
    const char *lt[1] = {"huber"};
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_ADABOOSTREGRESSOR, 1, lk, lkk, lnn, NULL, lt, NULL, NULL,
                                            &family, &state));
    REFUSED(bst_fit_values_rc(family, state, y), "loss='huber'");
    CHECK(strstr(last_error(), "loss must be one of ('linear', 'square', 'exponential'), got 'huber'") != NULL,
          "loss words: %s", last_error());
    OK(mojolearn_member_free(family, state));
}
#endif

static void smoke_p3boost(void) {
#ifdef MOJOLEARN_EST_BAGGINGCLASSIFIER
    bst_bag_cls_case();
    bst_bag_nested_case();
    bst_refusal_cases();
#else
    printf("capi_smoke: p3boost: no BaggingClassifier in this schema (core/schema/ensemble_boost.json not generated)\n");
#endif
#ifdef MOJOLEARN_EST_BAGGINGREGRESSOR
    bst_bag_reg_case();
#endif
#ifdef MOJOLEARN_EST_ADABOOSTCLASSIFIER
    bst_ada_cls_case();
#endif
#ifdef MOJOLEARN_EST_ADABOOSTREGRESSOR
    bst_ada_reg_case();
#endif
}

#endif /* MOJOLEARN_SMOKE_P3BOOST_H */
