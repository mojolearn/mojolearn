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
 *   settings    (audit p3-e1b) each Bagging / AdaBoost settings refusal is accepted at construction and raised by the
 *               FIT, in its words and in the Python check order (oob before n_estimators, algorithm before
 *               n_estimators; n_estimators=0 / 'abc', n_jobs=0, random_state=-1, max_samples=1.5,
 *               max_features=None, learning_rate=0.0: file:line beside each case)
 *   unserved    (audit p3-e1b) a base the C path does not serve is refused at CONSTRUCTION in the C library's words
 *               (a DecisionTreeRegressor under BaggingClassifier); (lane p3-e0b) criterion='poisson' under
 *               BaggingRegressor is served: a negative target refused at fit in the forest door's words; the member
 *               route's estimators_ (states the caller owns), estimators_features_ and fit_loop_; THE BATCHED ROUTE's
 *               estimators_ refused in words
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

static void bst_predict_codes(int64_t family, int64_t state, int32_t *pred) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, pred, BSTN, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
}

static void bst_proba(int64_t family, int64_t state, double *proba) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, NULL,
                             0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, proba, BSTN, 2, MOJOLEARN_DTYPE_F64, 0, NULL));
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
    /* lane sfix-meta: the score is the FLOAT32 R^2 program of the prediction (the Python door's `_regressor_score`,
     * bindings/trees_public_meta_door.mojo:5058 "the float32 R^2 of the prediction"; the C path's
     * core/member_host_door.mojo `_score_composed` -> core/member_score.mojo `member_score_r2`, a float64 predict
     * rounded to float32 once), so its value is a float32 word: the AdaBoostRegressor run answered 0.99979865550994873
     * (= 16773838 / 2^24) beside this double R^2 0.99979864979421074. The check allows four float32 ulps
     * (FLT_EPSILON = 2^-23 = 1.1920928955078125e-07), not 1e-9 */
    CHECK(fabs(value - r2) <= 4.0 * 1.1920928955078125e-07 * (1.0 + fabs(r2)),
          "%s.score %.17g, the R^2 of its own predict %.17g", est, value, r2);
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
    /* lane csmoke2-b: predict == y, predict_proba rows sum to 1, n_classes_, n_features_in_ and the second fit's same
       bits are the member case csmoke_b.p3boost_bag_cls_case_predict (src/capi/tests/member_cases_csmoke_b.json) */
    int64_t r = 0, c = 0, t = -1;
    /* lane p3-e0b: THE BATCHED ROUTE (every feature, bootstrap=False: one forest of 5 trees) hands out no member
     * states yet (refused in words); estimators_features_ is one all-columns list per tree (the Python PACK's
     * `shared` list); fit_loop_ is (5 trees, milliseconds) */
    int64_t result = 0;
    REFUSED(mojolearn_estimator_result(state, "estimators_", &result), "estimators_ of THE BATCHED ROUTE");
    CHECK(strstr(last_error(), "THE BATCHED ROUTE") != NULL, "batched estimators_ words: %s", last_error());
    int64_t items = -1;
    OK(mojolearn_estimator_attribute_items(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "estimators_features_", &items));
    CHECK(items == 5, "BaggingClassifier estimators_features_ has %lld items, 5 trees", (long long)items);
    int32_t cols[BSTD];
    OK(mojolearn_estimator_attribute_item(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "estimators_features_", 4, cols,
                                          (int64_t)sizeof cols, MOJOLEARN_DTYPE_I32, &r, &c, &t));
    CHECK(r * c == BSTD, "estimators_features_[4] has %lld columns", (long long)(r * c));
    for (int j = 0; j < BSTD; j++) CHECK(cols[j] == j, "estimators_features_[4][%d] = %d", j, cols[j]);
    double loop[2] = {-1.0, -1.0};
    CHECK(bst_attr_f64(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "fit_loop_", loop, 2) == 2, "fit_loop_ is two words");
    CHECK(loop[0] == 5.0 && loop[1] >= 0.0, "BaggingClassifier fit_loop_ (%g, %g)", loop[0], loop[1]);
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
    /* lane p3-e0b: the member route's estimators_ (8 DecisionTreeClassifier states the caller owns, each fitted on
     * the encoded y: its classes are the codes 0 and 1, the Python PACK's `_codes_list`), still predicting after the
     * meta-estimator is freed; fit_loop_ counts the 8 members; estimators_features_ one list per member over every
     * feature (max_features=1.0, bootstrap_features=False) */
    double loop[2] = {-1.0, -1.0};
    bst_attr_f64(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "fit_loop_", loop, 2);
    CHECK(loop[0] == 8.0, "BaggingClassifier fit_loop_ members %g, expected 8", loop[0]);
    int64_t items = -1;
    OK(mojolearn_estimator_attribute_items(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "estimators_features_", &items));
    CHECK(items == 8, "estimators_features_ has %lld items, expected 8", (long long)items);
    int64_t result = 0, rows = 0, cols = 0, dtype = 0;
    /* zeroed, and walked only over the handles read (lane sfix-meta: a refused result left them uninitialized and the
     * loop below called and freed made-up handles, "state 3 is not a live unknown state") */
    int64_t members[8] = {0}, member_families[8] = {0};
    OK(mojolearn_estimator_result(state, "estimators_", &result));
    OK(mojolearn_result_get(result, "estimators_", members, sizeof members, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    CHECK(rows == 8, "BaggingClassifier estimators_ has %lld handles, expected 8", (long long)rows);
    int64_t handed = rows >= 0 && rows <= 8 ? rows : 0;
    OK(mojolearn_result_get(result, "family", member_families, sizeof member_families, MOJOLEARN_DTYPE_I64, &rows,
                            &cols, &dtype));
    mojolearn_result_free(result);
    OK(mojolearn_member_free(family, state));
    for (int u = 0; u < handed && members[u] != 0; u++) {
        double p[BSTN * 2];
        OK(mojolearn_member_call(member_families[u], members[u], MOJOLEARN_OP_PREDICT_PROBA, BST_X, BSTN, BSTD,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, p, BSTN, 2,
                                 MOJOLEARN_DTYPE_F64, 0, NULL));
        for (int i = 0; i < BSTN; i++)
            CHECK(fabs(p[2 * i] + p[2 * i + 1] - 1.0) <= 1e-6, "estimators_[%d] predict_proba row %d sums to %g", u, i,
                  p[2 * i] + p[2 * i + 1]);
        OK(mojolearn_member_free(member_families[u], members[u]));
    }
#endif
}

static void bst_refusal_cases(void) {
    /* lane csmoke2-b: oob_score without bootstrap is the member case csmoke_b.p3boost_refusal_cases_oob_without_bootstrap */
#ifdef MOJOLEARN_EST_STANDARDSCALER
    int64_t family = -1, state = 0;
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

/* lane csmoke2-b: the settings refusals (audit p3-e1b: oob before n_estimators, n_estimators=0 / 'abc', n_jobs=0,
   random_state=-1, max_samples=1.5, max_features=None) are the member cases csmoke_b.p3boost_bag_settings_cases_* */

/* audit p3-e1b: a base the C path does not serve (core/meta_admit_boost.mojo C_PENDING) is refused at CONSTRUCTION
 * in the C library's words, never fitted otherwise (Python falls back to its class's own door here, which C does not
 * have: spec 3.2 item 4) */
static void bst_bag_unserved_cases(void) {
#ifdef MOJOLEARN_EST_DECISIONTREEREGRESSOR
    int64_t tf = -1, tree = 0, family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_DECISIONTREEREGRESSOR, 0, NULL, NULL, NULL, NULL, NULL, NULL, &tf,
                                     &tree));
    const char *ek[1] = {"estimator"};
    int64_t ekk[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double enn[1] = {0};
    int64_t eii[1] = {tree};
    /* a regressor tree under BaggingClassifier: the class type is not the META's (`_admit_nested` False) */
    int64_t rc = mojolearn_estimator_new_with_handles(MOJOLEARN_EST_BAGGINGCLASSIFIER, 1, ek, ekk, enn, eii, NULL, NULL,
                                                      NULL, &family, &state);
    CHECK(rc != 0, "BaggingClassifier over a DecisionTreeRegressor was not refused at construction");
    if (rc != 0)
        CHECK(strstr(last_error(), "is not served by the C path yet") != NULL, "a regressor base's words: %s",
              last_error());
    else
        OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(tf, tree));
#ifdef MOJOLEARN_EST_BAGGINGREGRESSOR
    /* a deviance criterion under BaggingRegressor (lane p3-e0b: served): a non-negative target fits; a negative one
     * is refused by the members' target check in the forest door's words (core/forest_config_run.mojo
     * `forest_target_check`, as the Python door checks each member's y) */
    const char *pk[1] = {"criterion"};
    int64_t pkk[1] = {MOJOLEARN_VALUE_TEXT};
    double pnn[1] = {0};
    const char *ptt[1] = {"poisson"};
    tree = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_DECISIONTREEREGRESSOR, 1, pk, pkk, pnn, NULL, ptt, NULL, &tf, &tree));
    eii[0] = tree;
    family = -1;
    state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_BAGGINGREGRESSOR, 1, ek, ekk, enn, eii, NULL, NULL, NULL,
                                            &family, &state));
    OK(mojolearn_member_free(tf, tree));
    float y[BSTN];
    for (int i = 0; i < BSTN; i++) y[i] = (float)(1 + BST_Y[i]);
    bst_fit_values(family, state, y);
    y[3] = -1.0f;
    REFUSED(mojolearn_member_fit(family, state, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, y, BSTN, 1, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                 NULL), "a negative target under criterion='poisson'");
    CHECK(strstr(last_error(), "criterion='poisson' requires y >= 0 with a positive sum") != NULL,
          "the poisson target words: %s", last_error());
    OK(mojolearn_member_free(family, state));
#endif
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
    /* lane csmoke2-b: two fits' same predict bits are the member case csmoke_b.p3boost_bag_reg_case_two_fits */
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
    double proba[BSTN * 2];
    bst_proba(family, state, proba);
    for (int i = 0; i < BSTN; i++)
        CHECK((proba[2 * i + 1] > proba[2 * i]) == (pred[i] == 1), "AdaBoostClassifier row %d: argmax of "
              "predict_proba (%g, %g) is not predict %d", i, proba[2 * i], proba[2 * i + 1], pred[i]);
    /* lane csmoke2-b: predict == y and the perfect stump's estimator_weights_ [1.0] / estimator_errors_ [0.0] are the
       member case csmoke_b.p3boost_ada_cls_case_perfect_stump; the SAMME.R, SAMME.R-before-n_estimators and
       learning_rate=0.0 fit refusals are csmoke_b.p3boost_ada_cls_case_samme_r, _samme_r_before_n_estimators and
       _learning_rate_zero */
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
    /* lane csmoke2-b: loss='huber' refused by the fit is the member case csmoke_b.p3boost_ada_reg_case_loss_huber */
}
#endif

static void smoke_p3boost(void) {
#ifdef MOJOLEARN_EST_BAGGINGCLASSIFIER
    bst_bag_cls_case();
    bst_bag_nested_case();
    bst_refusal_cases();
    bst_bag_unserved_cases();
#else
    /* lane AUDIT-W2-CAPI: core/schema/ensemble_boost.json is in the tree, so a header without it is stale: a FAIL (the
       part never passes having run nothing) */
    CHECK(0, "p3boost: no BaggingClassifier in capi/mojolearn_estimators.h: regenerate (tools/ops/gen_member_schema.py)");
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
