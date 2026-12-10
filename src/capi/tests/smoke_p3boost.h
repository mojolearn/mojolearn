/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3boost.h: BaggingClassifier, BaggingRegressor, AdaBoostClassifier and AdaBoostRegressor made by name from
 * plain C (lane p3-e1b META-BOOST, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.5, 7.1 row E1b; the admission is
 * core/meta_admit_boost.mojo). Included by capi_smoke.c (part `p3boost`); uses its CHECK / OK / REFUSED.
 *
 * The member checks are member cases now (member_cases_csmoke_b.json): csmoke_b.p3boost_* (lane csmoke2-b: predict,
 * probabilities, the settings and fit refusals, two fits' bits, the perfect stump) and csmoke_b.cases2_p3boost_* (lane
 * cases2, form version 2: THE BATCHED ROUTE's estimators_ refusal and fit_loop_, the nested tree's oob_score_ /
 * oob_decision_function_ / fit_loop_, a StandardScaler base refused at fit, a regressor base refused at construction,
 * the poisson target refusal, score = the R^2 of the own predict for BaggingRegressor and AdaBoostRegressor, the
 * argmax of predict_proba = predict). C recoverable at 7346f9a9e9. What stays here (KEPT, the C interface's own):
 *
 *   bag_cls     the family code mojolearn_estimator_new_with_handles answers (ENSEMBLE); estimators_features_ as a
 *               LIST attribute read item by item (mojolearn_estimator_attribute_items / _item): 5 items, the last
 *               one every column 0, 1, 2 (the Python PACK's `shared` list)
 *   bag_nested  the member route's estimators_: 8 DecisionTreeClassifier states the CALLER OWNS (the RESULT's handles
 *               and families), each still predicting after the meta-estimator is freed (probability rows summing to 1
 *               within 1e-6) and freed by the caller; estimators_features_ 8 items (handle lifetimes, list items)
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3BOOST_H
#define MOJOLEARN_SMOKE_P3BOOST_H

#if defined(MOJOLEARN_EST_BAGGINGCLASSIFIER)

enum { BSTN = 16, BSTD = 3 };

/* 16 rows x 3 features: two groups of 8 (x0 in [0, 1.75], x0 in [10, 11.75]), distinct rows */
static const float BST_X[BSTN * BSTD] = {
    0.00f, 1.0f, 2.0f,   0.25f, 1.5f, 2.5f,   0.50f, 0.0f, 1.0f,   0.75f, 2.0f, 0.5f,
    1.00f, 0.5f, 1.5f,   1.25f, 2.5f, 0.0f,   1.50f, 1.0f, 2.5f,   1.75f, 0.0f, 0.5f,
    10.00f, 11.0f, 12.0f, 10.25f, 11.5f, 12.5f, 10.50f, 10.0f, 11.0f, 10.75f, 12.0f, 10.5f,
    11.00f, 10.5f, 11.5f, 11.25f, 12.5f, 10.0f, 11.50f, 11.0f, 12.5f, 11.75f, 10.0f, 10.5f,
};
static const int32_t BST_Y[BSTN] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};

static void bst_fit_codes(int64_t family, int64_t state) {
    OK(mojolearn_member_fit(family, state, BST_X, BSTN, BSTD, MOJOLEARN_DTYPE_F32, BST_Y, BSTN, 1, MOJOLEARN_DTYPE_I32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 2, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
}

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
    int64_t r = 0, c = 0, t = -1;
    int64_t items = -1;
    OK(mojolearn_estimator_attribute_items(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "estimators_features_", &items));
    CHECK(items == 5, "BaggingClassifier estimators_features_ has %lld items, 5 trees", (long long)items);
    int32_t cols[BSTD];
    OK(mojolearn_estimator_attribute_item(MOJOLEARN_EST_BAGGINGCLASSIFIER, state, "estimators_features_", 4, cols,
                                          (int64_t)sizeof cols, MOJOLEARN_DTYPE_I32, &r, &c, &t));
    CHECK(r * c == BSTD, "estimators_features_[4] has %lld columns", (long long)(r * c));
    for (int j = 0; j < BSTD; j++) CHECK(cols[j] == j, "estimators_features_[4][%d] = %d", j, cols[j]);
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
    /* lane p3-e0b: the member route's estimators_ (8 DecisionTreeClassifier states the caller owns, each fitted on
     * the encoded y: its classes are the codes 0 and 1, the Python PACK's `_codes_list`), still predicting after the
     * meta-estimator is freed; estimators_features_ one list per member over every feature (max_features=1.0,
     * bootstrap_features=False) */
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

#endif

static void smoke_p3boost(void) {
#ifdef MOJOLEARN_EST_BAGGINGCLASSIFIER
    bst_bag_cls_case();
    bst_bag_nested_case();
#else
    /* lane AUDIT-W2-CAPI: core/schema/ensemble_boost.json is in the tree, so a header without it is stale: a FAIL (the
       part never passes having run nothing) */
    CHECK(0, "p3boost: no BaggingClassifier in capi/mojolearn_estimators.h: regenerate (tools/ops/gen_member_schema.py)");
#endif
}

#endif /* MOJOLEARN_SMOKE_P3BOOST_H */
