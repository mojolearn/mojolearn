/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3search.h: GridSearchCV and RandomizedSearchCV FROM PLAIN C (lane p3-e1c META-SEARCH, 2026-12-06;
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3, 7.1 row E1c). Included by capi_smoke.c (part `p3search`); uses its CHECK /
 * OK / REFUSED / last_error. Expectations come from the Python behaviour's source (file:line beside each), from
 * scikit-learn's definitions (properties), or from the stored fixture the orchestrator writes once from Python
 * (RUN OWED in the lane's RESULT); never from this library's own output:
 *
 *   grid        GridSearchCV(Ridge(), {'alpha': [0.1, 1.0, 10.0]}, cv=3): the candidates in ParameterGrid's order
 *               (params_grid [0, 0, 0], param_alpha [0.1, 1.0, 10.0]: the values given), n_splits_ 3,
 *               multimetric_ 0, each mean_test_score the mean of its three split scores, rank_test_score 1 at the
 *               best mean, best_index_ its index (the first among ties: scikit-learn's `rankdata(-means, 'min')`),
 *               best_score_ its mean (bindings/member_ensemble_boundary_door.mojo `_search_pack` :6266-6323);
 *               predict equals a Ridge(alpha=<best>) fitted on every row, bit for bit (refit=True fits the best
 *               candidate on all the data: the same member, the same body); a second fit of the same search gives
 *               the same cv_results_ bits; with the stored fixture (capi/tests/fixtures/p3search_cv_results.h, written
 *               once by the orchestrator from the Python package), cv_results_ equals Python's bit for bit
 *   folds       explicit folds through mojolearn_estimator_folds: n_splits_ is their count
 *   multi       scoring 'r2' and 'neg_mean_squared_error' (one text, chr(31)-joined) with refit='r2': cv_results_ keys
 *               suffixed '_<name>', multimetric_ 1; with refit=True refused in scikit-learn's words
 *               (bindings/member_ensemble_boundary_door.mojo:4171)
 *   refusals    an unknown scorer name (bindings/msel_common_door.mojo:899), cv=1 (KFold's n_splits words,
 *               core/msel_refusal_words.mojo `msel_kfold_words`), n_jobs=0 (joblib's words, msel_cv_door.mojo:523);
 *               groups with an int cv ignored (the same tables bit for bit); with GroupKFold (lane N-SPLIT) a groups
 *               of another length in MselGroups' words and two folds (audit p3-e1c)
 *   best        best_estimator_ as a new state: predicts as the search, bit for bit, after the search is freed;
 *               refit=False: Python's AttributeError words (audit p3-e1c)
 *   randomized  RandomizedSearchCV(Ridge(), {'alpha': [0.1, 1, 10, 100]}, n_iter=2, random_state=0): 2 candidates,
 *               two distinct values, the same candidates and scores at a second fit (the counter RNG of a fixed seed);
 *               n_iter=10: four candidates and the sampler's UserWarning, read twice (audit p3-e1c)
 *   meta grid   (audit-p3-e0b) GridSearchCV(BaggingRegressor(DecisionTreeRegressor(max_depth=2), random_state=0),
 *               {'n_estimators': [2, 3]}) (lane sfix-meta: was over Ridge(), which Bagging refuses at its fit):
 *               served; refit predicts as the best candidate fitted on every row, bit for bit; a nested a__b key and
 *               a freed nested handle refused in words
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3SEARCH_H
#define MOJOLEARN_SMOKE_P3SEARCH_H

#ifdef MOJOLEARN_EST_GRIDSEARCHCV

enum { PSN = 12, PSD = 2 };

/* 12 rows x 2 features; y = 2 x0 - x1 + 0.5 plus a small fixed perturbation (no two rows alike) */
static const float PS_X[PSN * PSD] = {
    0.0f, 1.0f,  1.0f, 0.5f,  2.0f, 1.5f,  3.0f, 0.0f,  4.0f, 2.0f,  5.0f, 1.0f,
    6.0f, 2.5f,  7.0f, 0.5f,  8.0f, 3.0f,  9.0f, 1.5f,  10.0f, 2.0f,  11.0f, 0.0f,
};
static const float PS_Y[PSN] = {
    -0.4f, 2.1f, 2.4f, 6.6f, 6.4f, 9.6f, 10.0f, 14.1f, 13.4f, 17.0f, 18.6f, 22.4f,
};

static int64_t ps_ridge(double alpha, int with_alpha) {
    const char *k[1] = {"alpha"};
    int64_t kk[1] = {MOJOLEARN_VALUE_FLOAT};
    double nn[1] = {alpha};
    int64_t ii[1] = {0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RIDGE, with_alpha ? 1 : 0, k, kk, nn, ii, NULL, NULL, &family,
                                     &state));
    return state;
}

/* a search over `base` with its named values (the estimator first), made from the handle */
static int64_t ps_search(const char *name, int64_t base, int64_t n, const char **keys, const int64_t *kinds,
                         const double *numbers, const int64_t *integers, const char **texts, int64_t *family) {
    const char *k[8];
    int64_t kk[8];
    double nn[8];
    int64_t ii[8];
    const char *tt[8];
    k[0] = "estimator";
    kk[0] = MOJOLEARN_VALUE_ESTIMATOR;
    nn[0] = 0.0;
    ii[0] = base;
    tt[0] = NULL;
    for (int64_t i = 0; i < n && i < 7; i++) {
        k[i + 1] = keys[i];
        kk[i + 1] = kinds[i];
        nn[i + 1] = numbers[i];
        ii[i + 1] = integers[i];
        tt[i + 1] = texts ? texts[i] : NULL;
    }
    int64_t state = 0;
    OK(mojolearn_estimator_new_with_handles(name, n + 1, k, kk, nn, ii, tt, NULL, NULL, family, &state));
    return state;
}

static void ps_grid_alpha(int64_t state, int64_t count, const double *alphas) {
    int64_t kinds[4] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT};
    int64_t ints[4] = {0, 0, 0, 0};
    OK(mojolearn_estimator_grid(state, 0, "alpha", count, kinds, alphas, ints, NULL, NULL, NULL));
}

static int64_t ps_fit(int64_t family, int64_t state) {
    return mojolearn_member_fit(family, state, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, PS_Y, PSN, 1, MOJOLEARN_DTYPE_F32,
                                NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                NULL);
}

/* field `field` of the RESULT attribute `attr` as float64 (n values at most); answers the count, -1 on a refusal */
static int64_t ps_read(int64_t state, const char *attr, const char *field, double *dst, int64_t n) {
    int64_t result = 0, rows = 0, cols = 0, dtype = 0;
    if (mojolearn_estimator_result(state, attr, &result) != 0)
        return -1;
    int64_t rc = mojolearn_result_get(result, field, dst, n * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &rows,
                                      &cols, &dtype);
    mojolearn_result_free(result);
    return rc == 0 ? (rows > 0 ? rows : 1) : -1;
}

static void ps_grid_case(void) {
    const double alphas[3] = {0.1, 1.0, 10.0};
    int64_t base = ps_ridge(0.0, 0);
    const char *keys[1] = {"cv"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double nums[1] = {3.0};
    int64_t ints[1] = {3};
    int64_t family = -1;
    int64_t search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, base, 1, keys, kinds, nums, ints, NULL, &family);
    CHECK(family == MOJOLEARN_FAMILY_ENSEMBLE, "GridSearchCV family %lld", (long long)family);
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, base)); /* the search holds a clone (spec 3.3) */
    ps_grid_alpha(search, 3, alphas);
    OK(ps_fit(family, search));
    double split[3][3], means[3], ranks[3], grid[3], alpha_at[3], value[1];
    for (int f = 0; f < 3; f++) {
        char name[32];
        snprintf(name, sizeof name, "split%d_test_score", f);
        CHECK(ps_read(search, "cv_results_", name, split[f], 3) == 3, "cv_results_[%s]: %s", name, last_error());
    }
    CHECK(ps_read(search, "cv_results_", "mean_test_score", means, 3) == 3, "mean_test_score: %s", last_error());
    CHECK(ps_read(search, "cv_results_", "rank_test_score", ranks, 3) == 3, "rank_test_score: %s", last_error());
    CHECK(ps_read(search, "cv_results_", "params_grid", grid, 3) == 3, "params_grid: %s", last_error());
    CHECK(ps_read(search, "cv_results_", "param_alpha", alpha_at, 3) == 3, "param_alpha: %s", last_error());
    int best = 0;
    for (int c = 0; c < 3; c++) {
        CHECK(grid[c] == 0.0, "candidate %d's dict %g, expected 0 (one dict)", c, grid[c]);
        /* lane w6-core: param_<key> answers scikit-learn's values (was each value's index among those given) */
        CHECK(alpha_at[c] == alphas[c], "candidate %d's alpha %g, expected %g (ParameterGrid order)", c, alpha_at[c],
              alphas[c]);
        double mean = (split[0][c] + split[1][c] + split[2][c]) / 3.0;
        double gap = mean - means[c], size = mean < 0.0 ? -mean : mean;
        gap = gap < 0.0 ? -gap : gap;
        CHECK(gap <= 1e-12 * (1.0 + size), "candidate %d's mean %.17g, its splits' %.17g", c, means[c], mean);
        if (means[c] > means[best])
            best = c;
    }
    CHECK(ranks[best] == 1.0, "the best mean's rank %g, expected 1", ranks[best]);
    CHECK(ps_read(search, "best_index_", "best_index_", value, 1) == 1 && value[0] == (double)best,
          "best_index_ %g, expected %d", value[0], best);
    CHECK(ps_read(search, "best_score_", "best_score_", value, 1) == 1 && value[0] == means[best],
          "best_score_ %.17g, expected %.17g", value[0], means[best]);
    CHECK(ps_read(search, "n_splits_", "n_splits_", value, 1) == 1 && value[0] == 3.0, "n_splits_ %g", value[0]);
    CHECK(ps_read(search, "multimetric_", "multimetric_", value, 1) == 1 && value[0] == 0.0, "multimetric_ %g",
          value[0]);
    /* refit=True: predict is the best candidate's fit on every row, bit for bit */
    int64_t lone = ps_ridge(alphas[best], 1);
    OK(ps_fit(MOJOLEARN_EST_RIDGE_FAMILY, lone));
    float a[PSN], b[PSN];
    OK(mojolearn_member_call(family, search, MOJOLEARN_OP_PREDICT, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, a, PSN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_member_call(MOJOLEARN_EST_RIDGE_FAMILY, lone, MOJOLEARN_OP_PREDICT, PS_X, PSN, PSD,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, b, PSN, 1,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(a, b, sizeof a) == 0, "the search's predict differs from Ridge(alpha=%g) fitted on every row",
          alphas[best]);
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, lone));
    /* a second fit of the same search: the same tables, bit for bit */
    double again[3];
    OK(ps_fit(family, search));
    CHECK(ps_read(search, "cv_results_", "mean_test_score", again, 3) == 3
          && memcmp(again, means, sizeof means) == 0, "a second fit's mean_test_score differs");
#if defined(__has_include)
#if __has_include("fixtures/p3search_cv_results.h")
#include "fixtures/p3search_cv_results.h"
    /* Python's cv_results_ of this search (P3SEARCH_PY_SPLIT[f][c], P3SEARCH_PY_MEAN[c], P3SEARCH_PY_STD[c],
     * P3SEARCH_PY_RANK[c]), written once by the orchestrator from the Python package on this column */
    double stds[3];
    CHECK(ps_read(search, "cv_results_", "std_test_score", stds, 3) == 3, "std_test_score: %s", last_error());
    for (int c = 0; c < 3; c++) {
        for (int f = 0; f < 3; f++)
            CHECK(memcmp(&split[f][c], &P3SEARCH_PY_SPLIT[f][c], sizeof(double)) == 0,
                  "split%d_test_score[%d] %.17g, Python %.17g", f, c, split[f][c], P3SEARCH_PY_SPLIT[f][c]);
        CHECK(memcmp(&means[c], &P3SEARCH_PY_MEAN[c], sizeof(double)) == 0, "mean_test_score[%d] %.17g, Python %.17g",
              c, means[c], P3SEARCH_PY_MEAN[c]);
        CHECK(memcmp(&stds[c], &P3SEARCH_PY_STD[c], sizeof(double)) == 0, "std_test_score[%d] %.17g, Python %.17g",
              c, stds[c], P3SEARCH_PY_STD[c]);
        CHECK(ranks[c] == (double)P3SEARCH_PY_RANK[c], "rank_test_score[%d] %g, Python %d", c, ranks[c],
              P3SEARCH_PY_RANK[c]);
    }
#define P3SEARCH_HAVE_PY_ROWS 1
#endif
#endif
#ifndef P3SEARCH_HAVE_PY_ROWS
    /* lane W2-CAPI: the stored rows are the orchestrator's to generate; until then the comparison SKIPS, saying why */
    printf("capi_smoke: p3search SKIP: Python's cv_results_ rows (capi/tests/fixtures/p3search_cv_results.h) are not "
           "generated yet (RUN OWED); the properties above ran\n");
#endif
    OK(mojolearn_member_free(family, search));
}

static void ps_folds_case(void) {
    const double alphas[2] = {0.1, 1.0};
    int64_t base = ps_ridge(0.0, 0);
    int64_t family = -1;
    int64_t search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, base, 0, NULL, NULL, NULL, NULL, NULL, &family);
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, base));
    ps_grid_alpha(search, 2, alphas);
    const int64_t train0[6] = {0, 1, 2, 3, 4, 5}, test0[6] = {6, 7, 8, 9, 10, 11};
    const int64_t train1[6] = {6, 7, 8, 9, 10, 11}, test1[6] = {0, 1, 2, 3, 4, 5};
    OK(mojolearn_estimator_folds(search, 0, train0, 6, test0, 6));
    OK(mojolearn_estimator_folds(search, 1, train1, 6, test1, 6));
    OK(ps_fit(family, search));
    double value[1];
    CHECK(ps_read(search, "n_splits_", "n_splits_", value, 1) == 1 && value[0] == 2.0,
          "n_splits_ %g, expected the 2 folds given", value[0]);
    OK(mojolearn_member_free(family, search));
}

static void ps_multi_case(void) {
    const double alphas[2] = {0.1, 10.0};
    int64_t base = ps_ridge(0.0, 0);
    const char *keys[2] = {"scoring", "refit"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double nums[2] = {0.0, 0.0};
    int64_t ints[2] = {0, 0};
    const char *texts[2] = {"r2\x1fneg_mean_squared_error", "r2"};
    int64_t family = -1;
    int64_t search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, base, 2, keys, kinds, nums, ints, texts, &family);
    ps_grid_alpha(search, 2, alphas);
    OK(ps_fit(family, search));
    double means[2], value[1];
    CHECK(ps_read(search, "cv_results_", "mean_test_score_r2", means, 2) == 2, "mean_test_score_r2: %s",
          last_error());
    CHECK(ps_read(search, "cv_results_", "mean_test_score_neg_mean_squared_error", means, 2) == 2,
          "mean_test_score_neg_mean_squared_error: %s", last_error());
    CHECK(ps_read(search, "multimetric_", "multimetric_", value, 1) == 1 && value[0] == 1.0, "multimetric_ %g",
          value[0]);
    OK(mojolearn_member_free(family, search));
    /* refit=True with several metrics (bindings/member_ensemble_boundary_door.mojo:4171) */
    int64_t kinds_true[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_BOOL};
    double nums_true[2] = {0.0, 1.0};
    int64_t ints_true[2] = {0, 1};
    search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, base, 2, keys, kinds_true, nums_true, ints_true, texts, &family);
    ps_grid_alpha(search, 2, alphas);
    REFUSED(ps_fit(family, search), "refit=True with several metrics");
    CHECK(strstr(last_error(), "For multi-metric scoring, refit must be False or a scorer key.") != NULL,
          "the multi-metric refit words: %s", last_error());
    OK(mojolearn_member_free(family, search));
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, base));
}

static void ps_refusal_case(void) {
    int64_t base = ps_ridge(0.0, 0);
    int64_t family = -1, search = 0;
    /* lane conv-b: an unknown scorer name, cv=1 and n_jobs=0 refused at the fit (no grid set) are the member case
       conv_b.p3search_refusal_case_no_grid */
    /* groups with an int cv: KFold ignores them (scikit-learn; bindings/msel_split_door.mojo:1220 reads groups for
     * the group splitters only), so the fit equals the fit without them, bit for bit (audit p3-e1c: refused before) */
    const double alphas[2] = {0.1, 1.0};
    search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, base, 0, NULL, NULL, NULL, NULL, NULL, &family);
    ps_grid_alpha(search, 2, alphas);
    OK(ps_fit(family, search));
    double plain[2], grouped[2];
    CHECK(ps_read(search, "cv_results_", "mean_test_score", plain, 2) == 2, "mean_test_score: %s", last_error());
    const double ids[PSN] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
    const char *g_key[1] = {"groups"};
    int64_t g_kind[1] = {MOJOLEARN_VALUE_NUMBERS};
    double g_num[1] = {0.0};
    int64_t g_int[1] = {PSN};
    const double *g_tuples[1] = {ids};
    OK(mojolearn_member_fit(family, search, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, PS_Y, PSN, 1, MOJOLEARN_DTYPE_F32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 1, g_key, g_kind, g_num, g_int, NULL,
                            g_tuples));
    CHECK(ps_read(search, "cv_results_", "mean_test_score", grouped, 2) == 2 && memcmp(plain, grouped, sizeof plain) == 0,
          "groups changed a KFold search: %.17g %.17g vs %.17g %.17g", grouped[0], grouped[1], plain[0], plain[1]);
    OK(mojolearn_member_free(family, search));
#ifdef MOJOLEARN_EST_GROUPKFOLD
    /* a group splitter as cv (a SPLIT state handle, lane N-SPLIT): groups of another length refused in MselGroups'
     * words (bindings/msel_common_door.mojo:607); six groups of two rows: two folds */
    const char *s_key[1] = {"n_splits"};
    int64_t s_kind[1] = {MOJOLEARN_VALUE_INT};
    double s_num[1] = {2.0};
    int64_t s_int[1] = {2};
    int64_t s_family = -1, splitter = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_GROUPKFOLD, 1, s_key, s_kind, s_num, s_int, NULL, NULL, &s_family,
                                     &splitter));
    const char *c_key[1] = {"cv"};
    int64_t c_kind[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    double c_num[1] = {0.0};
    int64_t c_int[1] = {splitter};
    search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, base, 1, c_key, c_kind, c_num, c_int, NULL, &family);
    OK(mojolearn_member_free(s_family, splitter)); /* the search holds what it read of it */
    ps_grid_alpha(search, 2, alphas);
    int64_t short_n[1] = {3};
    REFUSED(mojolearn_member_fit(family, search, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, PS_Y, PSN, 1,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 1, g_key,
                                 g_kind, g_num, short_n, NULL, g_tuples), "groups of 3 for 12 rows");
    CHECK(strstr(last_error(), "groups has 3 labels for 12 samples") != NULL, "MselGroups' words: %s", last_error());
    OK(mojolearn_member_fit(family, search, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, PS_Y, PSN, 1, MOJOLEARN_DTYPE_F32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 1, g_key, g_kind, g_num, g_int, NULL,
                            g_tuples));
    double n_splits[1];
    CHECK(ps_read(search, "n_splits_", "n_splits_", n_splits, 1) == 1 && n_splits[0] == 2.0,
          "GroupKFold(n_splits=2)'s n_splits_ %g", n_splits[0]);
    OK(mojolearn_member_free(family, search));
#endif
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, base));
}

/* best_estimator_ (audit p3-e1c: refused before): a NEW state of the base's class holding the refit, the caller's to
 * free; it predicts as the search does, bit for bit (the search's predict IS best_estimator_'s, `_forward_best`), and
 * outlives the search */
static void ps_best_case(void) {
    const double alphas[3] = {0.1, 1.0, 10.0};
    int64_t base = ps_ridge(0.0, 0);
    int64_t family = -1;
    int64_t search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, base, 0, NULL, NULL, NULL, NULL, NULL, &family);
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, base));
    ps_grid_alpha(search, 3, alphas);
    OK(ps_fit(family, search));
    int64_t result = 0, handle = 0, best_family = -1, rows = 0, cols = 0, dtype = 0;
    OK(mojolearn_estimator_result(search, "best_estimator_", &result));
    OK(mojolearn_result_get(result, "best_estimator_", &handle, sizeof handle, MOJOLEARN_DTYPE_I64, &rows, &cols,
                            &dtype));
    OK(mojolearn_result_get(result, "family", &best_family, sizeof best_family, MOJOLEARN_DTYPE_I64, &rows, &cols,
                            &dtype));
    mojolearn_result_free(result);
    CHECK(handle != 0 && best_family == MOJOLEARN_EST_RIDGE_FAMILY, "best_estimator_ %lld of family %lld",
          (long long)handle, (long long)best_family);
    float a[PSN], b[PSN];
    OK(mojolearn_member_call(family, search, MOJOLEARN_OP_PREDICT, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, a, PSN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    OK(mojolearn_member_free(family, search)); /* best_estimator_ is independent of the search */
    OK(mojolearn_member_call(best_family, handle, MOJOLEARN_OP_PREDICT, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, NULL, 0,
                             0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, b, PSN, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(a, b, sizeof a) == 0, "best_estimator_'s predict differs from the search's");
    OK(mojolearn_member_free(best_family, handle));
    /* refit=False: the attribute does not exist (Python's AttributeError) */
    base = ps_ridge(0.0, 0);
    const char *keys[1] = {"refit"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
    double nums[1] = {0.0};
    int64_t ints[1] = {0};
    search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, base, 1, keys, kinds, nums, ints, NULL, &family);
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, base));
    ps_grid_alpha(search, 3, alphas);
    OK(ps_fit(family, search));
    REFUSED(mojolearn_estimator_result(search, "best_estimator_", &result), "best_estimator_ with refit=False");
    CHECK(strstr(last_error(), "object has no attribute 'best_estimator_'") != NULL, "the refit=False words: %s",
          last_error());
    OK(mojolearn_member_free(family, search));
}

#if defined(MOJOLEARN_EST_BAGGINGREGRESSOR) && defined(MOJOLEARN_EST_DECISIONTREEREGRESSOR)
/* lane sfix-meta: the base is DecisionTreeRegressor(max_depth=2), not Ridge(): a Bagging member must be a mojolearn
 * DecisionTree*, RandomForest* or ExtraTrees* estimator (core/schema/ensemble_boost.json `estimator`, the Python
 * class's `meta_require_tree`; core/meta_admit_boost.mojo `_require_tree` refuses Ridge at the fit, as the Python
 * class does), so the case over Ridge() failed every candidate and never reached what it checks */
static int64_t ps_tree(int64_t *family) {
    const char *k[1] = {"max_depth"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {2.0};
    int64_t ii[1] = {2};
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_DECISIONTREEREGRESSOR, 1, k, kk, nn, ii, NULL, NULL, family,
                                     &state));
    return state;
}

/* BaggingRegressor(DecisionTreeRegressor(max_depth=2), random_state=0[, n_estimators=n]) from the tree handle */
static int64_t ps_bagging(int64_t tree, int64_t n_estimators, int with_n, int64_t *family) {
    const char *k[3] = {"estimator", "random_state", "n_estimators"};
    int64_t kk[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {0.0, 0.0, (double)n_estimators};
    int64_t ii[3] = {tree, 0, n_estimators};
    int64_t state = 0;
    OK(mojolearn_estimator_new_with_handles(MOJOLEARN_EST_BAGGINGREGRESSOR, with_n ? 3 : 2, k, kk, nn, ii, NULL, NULL,
                                            NULL, family, &state));
    return state;
}

static void ps_grid_n_estimators(int64_t state) {
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nums[2] = {2.0, 3.0};
    int64_t ints[2] = {2, 3};
    OK(mojolearn_estimator_grid(state, 0, "n_estimators", 2, kinds, nums, ints, NULL, NULL, NULL));
}

/* audit-p3-e0b: a grid over a META base's OWN parameters (was refused whole in words):
 * GridSearchCV(BaggingRegressor(Ridge(), random_state=0), {'n_estimators': [2, 3]}, cv=3) gives two candidates in
 * ParameterGrid's order (param_n_estimators [2, 3]: the values given), best_index_ at the larger mean
 * (the first among ties), and refit=True predicts as BaggingRegressor(Ridge(), n_estimators=<best>, random_state=0)
 * fitted on every row, bit for bit (scikit-learn's refit fits the best candidate's clone on all the data: the same
 * admission, the same member, the same seed). A nested 'estimator__max_depth' key is served (lane parity-large-c G17;
 * test updated by lane rt2); a nested handle
 * freed before the search's fit is served (lane w50-core: the search owns copies of the base's nested settings). */
static void ps_meta_grid_case(void) {
    int64_t tree_family = -1;
    int64_t tree = ps_tree(&tree_family);
    int64_t bag_family = -1, family = -1;
    int64_t bag = ps_bagging(tree, 0, 0, &bag_family);
    const char *keys[1] = {"cv"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double nums[1] = {3.0};
    int64_t ints[1] = {3};
    int64_t search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, bag, 1, keys, kinds, nums, ints, NULL, &family);
    OK(mojolearn_member_free(bag_family, bag)); /* the search holds a clone; the tree handle stays live */
    ps_grid_n_estimators(search);
    OK(ps_fit(family, search));
    double at[2], means[2], value[1];
    CHECK(ps_read(search, "cv_results_", "param_n_estimators", at, 2) == 2 && at[0] == 2.0 && at[1] == 3.0,
          "param_n_estimators [%g %g], expected [2 3] (the values given): %s", at[0], at[1], last_error());
    CHECK(ps_read(search, "cv_results_", "mean_test_score", means, 2) == 2, "mean_test_score: %s", last_error());
    int best = means[1] > means[0] ? 1 : 0;
    CHECK(ps_read(search, "best_index_", "best_index_", value, 1) == 1 && value[0] == (double)best,
          "best_index_ %g, expected %d", value[0], best);
    int64_t lone_family = -1;
    int64_t lone = ps_bagging(tree, best ? 3 : 2, 1, &lone_family);
    OK(ps_fit(lone_family, lone));
    double a[PSN], b[PSN];
    OK(mojolearn_member_call(family, search, MOJOLEARN_OP_PREDICT, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, a, PSN, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    OK(mojolearn_member_call(lone_family, lone, MOJOLEARN_OP_PREDICT, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             0, NULL, 0, MOJOLEARN_DTYPE_F32, b, PSN, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
    CHECK(memcmp(a, b, sizeof a) == 0, "the search's predict differs from BaggingRegressor(n_estimators=%d) fitted on "
          "every row", best ? 3 : 2);
    OK(mojolearn_member_free(lone_family, lone));
    OK(mojolearn_member_free(family, search));
    /* a nested 'a__b' key: SERVED (scikit-learn's GridSearchCV(BaggingRegressor(DecisionTreeRegressor()),
       {'estimator__max_depth': [1, 2]}) clones the base and set_params the nested key per candidate; lane
       parity-large-c G17 restored it in core/meta_admit_search.mojo `_nested_set`, verify lane
       GridSearchCV.meta_base_nested). Lane rt2: was asserted refused (the stale words of audit-p3-e0b); the fit
       passes, best_estimator_ is a whole META state and its nested max_depth is the best candidate's value. */
    bag = ps_bagging(tree, 0, 0, &bag_family);
    search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, bag, 0, NULL, NULL, NULL, NULL, NULL, &family);
    OK(mojolearn_member_free(bag_family, bag));
    const double depths[2] = {1.0, 2.0};
    int64_t fk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    int64_t fi[2] = {1, 2};
    OK(mojolearn_estimator_grid(search, 0, "estimator__max_depth", 2, fk, depths, fi, NULL, NULL, NULL));
    OK(ps_fit(family, search));
    double nested_at[2] = {-1.0, -1.0}, nested_best[1] = {0.0};
    CHECK(ps_read(search, "cv_results_", "param_estimator__max_depth", nested_at, 2) == 2 && nested_at[0] == 1.0
              && nested_at[1] == 2.0,
          "param_estimator__max_depth [%g %g], expected [1 2] (the values given): %s", nested_at[0], nested_at[1],
          last_error());
    CHECK(ps_read(search, "best_index_", "best_index_", nested_best, 1) == 1
              && (nested_best[0] == 0.0 || nested_best[0] == 1.0),
          "best_index_ of the nested grid: %s", last_error());
    {
        int64_t result = 0, best_handle = 0, best_family = -1, rows = 0, cols = 0, dtype = 0;
        OK(mojolearn_estimator_result(search, "best_estimator_", &result));
        OK(mojolearn_result_get(result, "best_estimator_", &best_handle, sizeof best_handle, MOJOLEARN_DTYPE_I64,
                                &rows, &cols, &dtype));
        OK(mojolearn_result_get(result, "family", &best_family, sizeof best_family, MOJOLEARN_DTYPE_I64, &rows, &cols,
                                &dtype));
        mojolearn_result_free(result);
        CHECK(best_handle != 0 && best_family == bag_family, "best_estimator_ %lld of family %lld (BaggingRegressor's "
              "%lld)", (long long)best_handle, (long long)best_family, (long long)bag_family);
        if (best_handle != 0) {
            int64_t kind = -1;
            double depth = -1.0;
            OK(mojolearn_estimator_get_param(best_handle, "estimator__max_depth", &kind, &depth, NULL, NULL, 0, NULL,
                                             NULL));
            int bi = nested_best[0] == 1.0 ? 1 : 0;
            CHECK(depth == depths[bi], "best_estimator_.estimator.max_depth %g, expected %g (the nested key applied)",
                  depth, depths[bi]);
            OK(mojolearn_member_free(best_family, best_handle));
        }
    }
    OK(mojolearn_member_free(family, search));
    /* the nested handle freed before the fit: SERVED (lane w50-core: the search owns copies of its base's nested
       settings, as scikit-learn's GridSearchCV holds the estimator object itself; w51-native, job 0105 c smoke :480
       still asserted the refusal of before). By hand: param_n_estimators is [2 3] (the values given), best_index_ the
       larger mean (the first among ties), and refit predicts as BaggingRegressor(DecisionTreeRegressor(),
       n_estimators=<best>) fitted on every row from a fresh tree of the same parameters, bit for bit (the refit is
       independent of cv). */
    bag = ps_bagging(tree, 0, 0, &bag_family);
    search = ps_search(MOJOLEARN_EST_GRIDSEARCHCV, bag, 0, NULL, NULL, NULL, NULL, NULL, &family);
    OK(mojolearn_member_free(bag_family, bag));
    OK(mojolearn_member_free(tree_family, tree));
    ps_grid_n_estimators(search);
    OK(ps_fit(family, search));
    {
        double freed_at[2] = {-1.0, -1.0}, freed_means[2] = {0.0, 0.0}, freed_best[1] = {-1.0};
        CHECK(ps_read(search, "cv_results_", "param_n_estimators", freed_at, 2) == 2 && freed_at[0] == 2.0
                  && freed_at[1] == 3.0,
              "freed nested handle: param_n_estimators [%g %g], expected [2 3]: %s", freed_at[0], freed_at[1],
              last_error());
        CHECK(ps_read(search, "cv_results_", "mean_test_score", freed_means, 2) == 2, "freed nested handle: "
              "mean_test_score: %s", last_error());
        int freed_pick = freed_means[1] > freed_means[0] ? 1 : 0;
        CHECK(ps_read(search, "best_index_", "best_index_", freed_best, 1) == 1 && freed_best[0] == (double)freed_pick,
              "freed nested handle: best_index_ %g, expected %d", freed_best[0], freed_pick);
        int64_t fresh_family = -1, again_family = -1;
        int64_t fresh = ps_tree(&fresh_family);
        int64_t again = ps_bagging(fresh, freed_pick ? 3 : 2, 1, &again_family);
        OK(ps_fit(again_family, again));
        double fa[PSN], fb[PSN];
        OK(mojolearn_member_call(family, search, MOJOLEARN_OP_PREDICT, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                 0, NULL, 0, MOJOLEARN_DTYPE_F32, fa, PSN, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
        OK(mojolearn_member_call(again_family, again, MOJOLEARN_OP_PREDICT, PS_X, PSN, PSD, MOJOLEARN_DTYPE_F32, NULL,
                                 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, fb, PSN, 1, MOJOLEARN_DTYPE_F64, 0, NULL));
        CHECK(memcmp(fa, fb, sizeof fa) == 0, "freed nested handle: the search's predict differs from "
              "BaggingRegressor(n_estimators=%d) fitted on every row", freed_pick ? 3 : 2);
        OK(mojolearn_member_free(again_family, again));
        OK(mojolearn_member_free(fresh_family, fresh));
    }
    OK(mojolearn_member_free(family, search));
}
#endif

#ifdef MOJOLEARN_EST_RANDOMIZEDSEARCHCV
static void ps_randomized_case(void) {
    const double alphas[4] = {0.1, 1.0, 10.0, 100.0};
    int64_t base = ps_ridge(0.0, 0);
    const char *keys[2] = {"n_iter", "random_state"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nums[2] = {2.0, 0.0};
    int64_t ints[2] = {2, 0};
    int64_t family = -1;
    int64_t search = ps_search(MOJOLEARN_EST_RANDOMIZEDSEARCHCV, base, 2, keys, kinds, nums, ints, NULL, &family);
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, base));
    ps_grid_alpha(search, 4, alphas);
    OK(ps_fit(family, search));
    double picked[2], means[2], again_picked[2], again_means[2];
    CHECK(ps_read(search, "cv_results_", "param_alpha", picked, 2) == 2, "param_alpha: %s", last_error());
    CHECK(ps_read(search, "cv_results_", "mean_test_score", means, 2) == 2, "mean_test_score: %s", last_error());
    int given0 = 0, given1 = 0;
    for (int k = 0; k < 4; k++) {
        given0 |= picked[0] == alphas[k];
        given1 |= picked[1] == alphas[k];
    }
    CHECK(picked[0] != picked[1] && given0 && given1, "two distinct sampled values among those given: %g, %g",
          picked[0], picked[1]);
    OK(ps_fit(family, search));
    CHECK(ps_read(search, "cv_results_", "param_alpha", again_picked, 2) == 2
          && memcmp(again_picked, picked, sizeof picked) == 0, "random_state=0 drew other candidates");
    CHECK(ps_read(search, "cv_results_", "mean_test_score", again_means, 2) == 2
          && memcmp(again_means, means, sizeof means) == 0, "random_state=0 scored differently");
    OK(mojolearn_member_free(family, search));
    /* n_iter=10 over 4 combinations: every combination, and the sampler's UserWarning first (bindings/
     * msel_candidates_door.mojo:133-137; audit p3-e1c: silent before), read by the count-then-index protocol twice */
    base = ps_ridge(0.0, 0);
    ints[0] = 10;
    nums[0] = 10.0;
    search = ps_search(MOJOLEARN_EST_RANDOMIZEDSEARCHCV, base, 2, keys, kinds, nums, ints, NULL, &family);
    OK(mojolearn_member_free(MOJOLEARN_EST_RIDGE_FAMILY, base));
    ps_grid_alpha(search, 4, alphas);
    OK(ps_fit(family, search));
    double all[4];
    CHECK(ps_read(search, "cv_results_", "param_alpha", all, 4) == 4, "four candidates: %s", last_error());
    const char *expected = "The total space of parameters 4 is smaller than n_iter=10. Running 4 iterations. For "
                           "exhaustive searches, use GridSearchCV.";
    for (int read = 0; read < 2; read++) {
        int64_t count = 0, length = 0, category = 0;
        char text[256];
        OK(mojolearn_estimator_notice(family, search, -1, NULL, 0, NULL, NULL, &count));
        CHECK(count >= 1, "read %d: %lld warnings, expected the sampler's", read, (long long)count);
        OK(mojolearn_estimator_notice(family, search, 0, text, sizeof text, &length, &category, NULL));
        CHECK(strcmp(text, expected) == 0 && category == MOJOLEARN_NOTICE_CATEGORY_USER,
              "read %d: the sampler's warning: %s (category %lld)", read, text, (long long)category);
    }
    OK(mojolearn_member_free(family, search));
}
#endif

static void smoke_p3search(void) {
    ps_grid_case();
    ps_folds_case();
    ps_multi_case();
    ps_refusal_case();
    ps_best_case();
#if defined(MOJOLEARN_EST_BAGGINGREGRESSOR) && defined(MOJOLEARN_EST_DECISIONTREEREGRESSOR)
    ps_meta_grid_case();
#endif
#ifdef MOJOLEARN_EST_RANDOMIZEDSEARCHCV
    ps_randomized_case();
#endif
}

#else
static void smoke_p3search(void) {
    /* lane AUDIT-W2-CAPI: core/schema/ensemble_search.json is in the tree, so a header without it is stale: a FAIL */
    CHECK(0, "p3search: capi/mojolearn_estimators.h has no MOJOLEARN_EST_GRIDSEARCHCV: regenerate with "
          "tools/ops/gen_member_schema.py");
}
#endif /* MOJOLEARN_EST_GRIDSEARCHCV */

#endif /* MOJOLEARN_SMOKE_P3SEARCH_H */
